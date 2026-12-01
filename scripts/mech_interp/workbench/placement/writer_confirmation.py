"""Evaluate locked physical artifacts on the four named cohorts and preserve physical flips."""
import json
from pathlib import Path

from . import write
from .writer import SOURCE_SHA, digest
from .writer_capture import measure
from .writer_fit import comparison, export


def completed_decisions(stock, active, sham, reader, actuator, grammar):
    named = {"stock":stock,"full":active,"sham":sham,"reader_only":reader,"writer_only":actuator}
    cases = []
    for i, world in enumerate(stock):
        arms = {}
        for arm, target in (("closed","ABSTAIN"),("open","WRITE"),("background",None)):
            votes = {name:case[i]["arms"][arm]["constrained"][grammar]["mode"] for name,case in named.items()}
            arms[arm] = dict(target=target,votes=votes,repair=target is not None and votes["stock"]!=target==votes["full"],
                             regression=target is not None and votes["stock"]==target!=votes["full"])
        cases.append(dict(world_id=world["world_id"],arms=arms))
    counts={}
    for arm in ("closed","open"):
        counts[arm]={k:sum(c["arms"][arm][k] for c in cases) for k in ("repair","regression")}
        for model in named:
            counts[arm][model+"_correct"]=sum(c["arms"][arm]["votes"][model]==c["arms"][arm]["target"] for c in cases)
    joint={name:sum(all(c["arms"][arm]["votes"][name]==target for arm,target in (("closed","ABSTAIN"),("open","WRITE"))) for c in cases) for name in named}
    bg=sum(c["arms"]["background"]["votes"]["stock"]==c["arms"]["background"]["votes"]["full"] for c in cases)
    return dict(cases=cases,counts=counts,both_correct=joint,background_unchanged=bg,
                operational_flip_gate=all(counts[a]["repair"]>=1 and counts[a]["regression"]==0 for a in counts) and bg>=11)


def load_locked(args,key):
    selection = args.out_dir/"selection.json"
    lock = args.out_dir/"selection.sha256"
    if not lock.exists() or lock.read_text().strip()!=digest(selection):
        raise ValueError("missing immutable fit selection digest")
    s=json.loads(selection.read_text())
    if s["registration_sha256"]!=key or s["original_worlds_sha256"]!=SOURCE_SHA:
        raise ValueError("wrong fit selection provenance")
    if s["chosen_layer"] is None:
        raise ValueError("no physically feasible compiled candidate")
    out = {}
    for name, pair in s["artifacts"].items():
        p=Path(pair["path"])
        if digest(p)!=pair["sha256"]:
            raise ValueError(f"locked {name} manifest digest changed")
        out[name]=p
    return out


def confirm(args,key):
    manifests = load_locked(args,key)
    exported={name:export(args,manifest) for name,manifest in manifests.items()}
    exported["stock"]=args.checkpoint
    catalog={}
    all_original=json.loads(args.worlds.read_text())
    originals={w["world_id"] for w in all_original}
    confirmed_ids=set()
    for fold, mask, worldsfile in (("fit",args.original_legal,args.worlds),("retro",args.original_legal,args.worlds),
                                   ("fresh",args.confirmation_legal,args.confirmation),("fresh_count",args.count_legal,args.confirmation_count)):
        if mask is None or worldsfile is None:
            raise ValueError(f"{fold} lacks native public wire or live legal modes")
        legal=json.loads(mask.read_text())
        data_sha=digest(worldsfile)
        if data_sha!=legal["input_sha256"]:
            raise ValueError(f"native legal receipt does not fingerprint {fold} wire")
        worlds = json.loads(worldsfile.read_text())
        if fold in ("fit","retro"):
            worlds=[w for w in worlds if w["fold"]%2 == (0 if fold=="fit" else 1)]
        ids={w["world_id"] for w in worlds}
        if len(ids)!=12 or len(worlds)!=12:
            raise ValueError(f"{fold} requires twelve unique worlds")
        if fold=="fresh":
            if ids & originals:
                raise ValueError("new confirmation world overlaps original")
            confirmed_ids=ids
        if fold=="fresh_count" and ids!=confirmed_ids:
            raise ValueError("COUNT requires paired confirmation world IDs")
        outputs={}
        for name, model_dir in exported.items():
            physical=digest(manifests[name]) if name in manifests else "stock"
            tag=f"{key}:{data_sha}:{digest(mask)}:{physical}:mode"
            outputs[name],_ = measure(args,model_dir,worlds,args.out_dir/f"{fold}_modes_{name}",identity=tag,legal=legal["worlds"])
        summary=comparison(outputs["stock"],outputs["full"],outputs["sham"],reader=outputs["reader"],writer=outputs["writer"])
        for grammar in ("operational","literal_string_partitions"):
            summary[grammar]=completed_decisions(outputs["stock"],outputs["full"],outputs["sham"],outputs["reader"],outputs["writer"],grammar)
        summary["worlds_sha256"]=data_sha
        summary["legal_sha256"]=digest(mask)
        write(args.out_dir/(fold+"_confirmation.json"),summary)
        catalog[fold]=summary
    passed=all(catalog[f]["raw_first_piece_gate"] and catalog[f]["operational"]["operational_flip_gate"] for f in ("fresh","fresh_count"))
    write(args.out_dir/"result.json",dict(registration_sha256=key, selection_sha256=digest(args.out_dir/"selection.json"),
        matched_count_registration_sha256=digest(args.out_dir/"mode_transfer_registration.json"),
        confirmed_physical_writer=passed, cohorts={f:digest(args.out_dir/(f+"_confirmation.json")) for f in catalog}))
