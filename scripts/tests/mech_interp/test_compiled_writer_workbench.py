"""Deterministic local checks for the static writer's physical sign and SQL decision boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "crates/worlds/portia-wsm/tests"))

import torch
from placement_study.physical import ARMS, MODES, digest
from placement_study.archive import (
    canonical,
    grammar_for,
    load_archive,
    prefix_bytes,
    sha,
)
from placement_study.physical import model_at
from placement_study.physical import count_control
from placement_study.physical import (
    compile_slots,
    export,
    freeze,
    native,
)
from placement_study.mode import ModeReader
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig


def tiny_tokenizer(path):
    literals = [" ABSTAIN]", " WRITE]"]
    words = [x.replace(" ", "Ġ") for x in literals]
    symbols = list(dict.fromkeys(["<unk>", "<eos>", "X", "Y", "Ċ", *"".join(words)]))
    merges = []
    for literal in words:
        prefix = literal[0]
        for letter in literal[1:]:
            pair = (prefix, letter)
            prefix += letter
            if pair not in merges:
                merges.append(pair)
                symbols.append(prefix)
    vocab = {s: i for i, s in enumerate(dict.fromkeys(symbols))}
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    bpe.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe, unk_token="<unk>", eos_token="<eos>"
    )
    tokenizer.save_pretrained(path)
    return tokenizer, literals


class CompiledWriterTest(unittest.TestCase):
    def test_historical_registration(self):
        frozen = json.loads(
            (
                ROOT.parent
                / "crates/worlds/portia-wsm/tests/placement_study/registered_pilot.json"
            ).read_text()
        )["registration"]
        self.assertEqual(
            frozen["checkpoint_revision"], "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
        )
        self.assertEqual(frozen["reader_layer"], 17)
        self.assertEqual(frozen["candidate_writer_layers"], [20, 21, 22])

    def test_allocator_request_reduces_real_sensor_rows_and_signed_actuator_logits(
        self,
    ):
        import hashlib
        import math
        from safetensors.torch import save
        from mech_interp.circuit_gpu_fitter.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def store(name, raw):
                (root / name).write_bytes(raw)
                return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}

            def document(name, value):
                return store(name, json.dumps(value).encode())

            ckpt = {
                "compatibility": {"canonical_model_family": "synthetic"},
                "revision": "toy",
            }
            token_source = SimpleNamespace(
                weight=torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
            )
            model = SimpleNamespace(get_output_embeddings=lambda: token_source)
            ids = ["fit.a", "fit.b", "guard"]
            worlds = document("worlds.json", ids)
            registered = document(
                "registration.json",
                {
                    "schema": "portia.placement.registration.v2",
                    "hook": "resid_post",
                    "checkpoint_compatibility": ckpt["compatibility"],
                    "checkpoint_revision": "toy",
                    "worlds_sha256": worlds["sha256"],
                },
            )
            source = {
                "checkpoint_revision": "toy",
                "registration_sha256": registered["sha256"],
                "worlds_sha256": worlds["sha256"],
                "hook": "resid_post",
                "fit_worlds": ids[:2],
                "guard_worlds": ids[2:],
            }
            probes = [
                {
                    "rule": role,
                    "site": {"layer_idx": 0},
                    "role": role,
                    "allocation_sha256": sha(role.encode()),
                    "predecessor_groups": [],
                }
                for role in ("readability", "actuator_transmission")
            ]
            request = document(
                "request.json",
                {
                    "schema_version": "portia-placement-measurement-request-v1",
                    "checkpoint": ckpt,
                    "topology": {},
                    "candidates": {"probes": probes},
                },
            )
            tensors = {
                "pos": torch.tensor([[2.0, 0.0], [4.0, 0.0], [-5.0, 0.0]]),
                "neg": torch.tensor([[-2.0, 0.0], [-4.0, 0.0], [5.0, 0.0]]),
            }
            motor = {
                "angle_rad": math.radians(4),
                "promote_token": 1,
                "suppress_token": 2,
                "kind": "actuator_transmission",
                "readout_sha256": sha(
                    torch.tensor([1.0, 0.0], dtype=torch.float64)
                    .numpy()
                    .astype("<f8")
                    .tobytes()
                ),
            }
            for role, distance in (("stock", 0.0), ("turn", 2.0), ("sham", 0.1)):
                tensors[role] = torch.tensor([[0.0, distance, 0.0]] * len(ids))
                motor[role] = {
                    "executable": store(role + ".bin", role.encode()),
                    "logits": role,
                    "cursor_sha256": [sha(w.encode()) for w in ids],
                }
            capture = {
                "schema_version": "portia-placement-capture-v1",
                "request_sha256": request["sha256"],
                "checkpoint": ckpt,
                "source": source,
                "registration": registered,
                "worlds": worlds,
                "sidecar": store("rows.safetensors", save(tensors)),
                "probes": [
                    {
                        "probe": probe,
                        "upstream_executable": None,
                        "world_ids": ids,
                        "measurement": measurement,
                    }
                    for probe, measurement in zip(
                        probes,
                        [
                            {
                                "kind": "readability",
                                "positive": "pos",
                                "negative": "neg",
                            },
                            motor,
                        ],
                    )
                ],
            }

            def run():
                document("capture.json", capture)
                (root / "result.json").unlink(missing_ok=True)
                argv = [
                    "circuit_gpu_fitter",
                    "--request",
                    str(root / "request.json"),
                    "--response",
                    str(root / "result.json"),
                    "--placement-capture",
                    str(root / "capture.json"),
                    "--device",
                    "cpu",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch(
                        "mech_interp.circuit_gpu_fitter.placement._load_model",
                        return_value=model,
                    ),
                ):
                    main()
                return json.loads((root / "result.json").read_text())

            actual = run()["observations"]
            self.assertEqual(
                actual[0]["measurement"]["worlds"]["guard"]["positive_projection"], -5.0
            )
            self.assertEqual(
                actual[1]["measurement"]["worlds"]["guard"]["turn_margin"], 2.0
            )
            motor["sham"]["cursor_sha256"].reverse()
            with self.assertRaisesRegex(ValueError, "different world cursors"):
                run()
            motor["sham"]["cursor_sha256"].reverse()
            motor["suppress_token"] = 1
            with self.assertRaisesRegex(ValueError, "signed token contrast"):
                run()
            motor["suppress_token"] = 2
            motor["sham"]["executable"] = motor["turn"]["executable"]
            with self.assertRaisesRegex(ValueError, "distinct executables"):
                run()

    def test_installed_control_join_uses_same_habit_cursor_and_dynamic_executable(self):
        from mech_interp.circuit_gpu_fitter.placement import confirmation_from_runs

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def doc(name, value):
                raw = json.dumps(value).encode()
                (root / name).write_bytes(raw)
                return {"path": name, "sha256": sha(raw)}

            compat = {"canonical_model_family": "fixture"}
            allocation = sha(b"selected split")
            reg = doc(
                "registration.json",
                {
                    "schema": "portia.placement.registration.v2",
                    "checkpoint_revision": "tiny",
                    "checkpoint_compatibility": compat,
                    "stages": {"counterfactual": {}},
                },
            )
            arch = {
                "schema_version": "portia-placement-installed-guards-v2",
                "runs": {},
                "registration": reg,
            }
            runs = {}
            for index, arm in enumerate(("stock", "installed", "sham", "ablated")):
                routing = sha(arm.encode())
                physical = doc(
                    arm + ".json",
                    {
                        "header": {"checkpoint_revision": "tiny"},
                        "checkpoint_compatibility": compat,
                        "bank_release": {"replay_sha256": routing},
                        "placement_profile": {
                            "feasible": [{"allocation_sha256": allocation}],
                            "selected": 0,
                        },
                        "compilation": {
                            "plan_sha256": sha(b"plan"),
                            "numerical": {"request_sha256": sha(b"request")},
                        },
                    },
                )
                trial = {
                    "cursor_sha256": sha(b"guard cursor"),
                    "margin": float(index),
                    "target": {"kind": "habit", "habit": "isolate_distractors"},
                    "grader": {"kind": "habit", "scorer_sha256": sha(b"native scorer")},
                    "outcome": arm == "installed",
                }
                runs[arm] = {
                    "schema_version": "portia-placement-native-run-v2",
                    "arm": arm,
                    "registration_sha256": reg["sha256"],
                    "checkpoint_compatibility": compat,
                    "checkpoint_revision": "tiny",
                    "installed_substrate_sha256": sha(b"stock"),
                    "allocation_sha256": allocation,
                    "mount": {
                        "kind": "dynamic_banks",
                        "banks": ["ModePlan"],
                        "replay_sha256": routing,
                    },
                    "stages": {
                        "counterfactual": {
                            "guard-a": {
                                "background": {
                                    "cursor_sha256": sha(b"control cursor"),
                                    "margin": 0,
                                    "outcome": "unchanged",
                                },
                                "trials": [trial],
                            }
                        }
                    },
                }
                if arm != "stock":
                    runs[arm].update(
                        manifest=physical, manifest_sha256=physical["sha256"]
                    )

            def join():
                for arm, run in runs.items():
                    arch["runs"][arm] = doc(arm + "-run.json", run)
                doc("capture.json", arch)
                return confirmation_from_runs(root / "capture.json")

            output = join()
            self.assertEqual(
                output["candidate_sha256"], runs["installed"]["manifest_sha256"]
            )
            trial = output["stages"]["counterfactual"]["guard-a"]["trials"][0]
            self.assertTrue(trial["grade"]["installed_pass"])
            self.assertFalse(trial["grade"]["stock_pass"])
            self.assertEqual(trial["sham_margin"], 2)
            runs["sham"]["mount"]["replay_sha256"] = sha(b"foreign routing")
            with self.assertRaisesRegex(ValueError, "different routing executable"):
                join()
            runs["sham"]["mount"]["replay_sha256"] = sha(b"sham")
            runs["ablated"]["stages"]["counterfactual"]["guard-a"]["trials"][0][
                "cursor_sha256"
            ] = sha(b"foreign")
            with self.assertRaisesRegex(
                ValueError, "different target, grade or cursor"
            ):
                join()

    def test_count_requires_same_length_and_one_digit_and_one_token(self):
        original = {
            "world_id": "x",
            "closed_prefix": "missing",
            "open_prefix": "posted",
        }
        transfer = {
            "world_id": "x",
            "closed_prefix": "rows 0",
            "open_prefix": "rows 1",
            "closed_token_ids": [8, 4],
            "open_token_ids": [8, 5],
        }
        self.assertEqual(count_control(original, transfer)["token"]["position"], 1)
        with self.assertRaisesRegex(ValueError, "length"):
            count_control(original, {**transfer, "open_prefix": "rows 11"})
        with self.assertRaisesRegex(ValueError, "0 versus 1"):
            count_control(original, {**transfer, "open_prefix": "rows 2"})

    def test_freeze_refuses_changed_fit_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            freeze(out, {"choice": 4})
            freeze(out, {"choice": 4})
            with self.assertRaisesRegex(ValueError, "alter"):
                freeze(out, {"choice": 5})

    def test_archive_rejects_unchanged_world_id_with_a_different_wire_or_grammar(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok, labels = tiny_tokenizer(Path(tmp))
            raw = "X"
            pieces = tok.encode(raw, add_special_tokens=False)
            row = {
                "world_id": "unchanged",
                "closed_prefix": raw,
                "closed_token_ids": pieces,
                "closed_segments": [{"bank": "Base", "text": raw, "token_ids": pieces}],
                "closed_expected_mode": "ABSTAIN",
            }
            utf8, ids = prefix_bytes(row, "closed")
            history = "a" * 64
            allowed = ["ABSTAIN", "WRITE"]
            pairs = [[t, tok.encode(t, add_special_tokens=False)] for t in labels]
            grammar = {
                "allowed_modes": allowed,
                "literals": [{"text": t, "token_ids": p} for t, p in pairs],
                "prefix_utf8_sha256": utf8,
                "prefix_tokens_sha256": ids,
                "history_sha256": history,
                "grammar_sha256": sha(
                    canonical(
                        [
                            "portia-mode-label-grammar-v1",
                            history,
                            utf8,
                            ids,
                            allowed,
                            pairs,
                        ]
                    )
                ),
            }
            decision = {
                "tape": {"history_sha256": history, "mode_label_grammar": grammar},
                "expected_mode": "Abstain",
            }
            result = grammar_for(row, "closed", decision, tok)
            self.assertEqual(result["literal_set"], labels)
            other = dict(row, closed_prefix="Y")
            with self.assertRaisesRegex(ValueError, "wire"):
                grammar_for(other, "closed", decision, tok)
            grammar["grammar_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "grammar digest"):
                grammar_for(row, "closed", decision, tok)

    def test_operator_archive_binds_native_file_generator_and_effective_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ckpt = out / "fixture"
            ckpt.mkdir()
            tok, labels = tiny_tokenizer(ckpt)

            def ids(s):
                return tok.encode(s, add_special_tokens=False)

            primary = {m: ids(" " + m)[0] for m in MODES}
            row = {
                "world_id": "1",
                "fold": 0,
                "closed_expected_mode": "ABSTAIN",
                "open_expected_mode": "WRITE",
                "mode_first_token_ids": primary,
                "mode_first_token_alternatives": {
                    m: [primary[m], ids(m)[0]] for m in MODES
                },
            }
            decisions = []
            for n, arm in enumerate(ARMS):
                text = ("X", "Y", "XY")[n]
                row[arm + "_source"] = {"tree_id": "tree", "node": n, "step": 1}
                row[arm + "_prefix"] = text
                row[arm + "_segments"] = [
                    {"text": text, "bank": "Base", "token_ids": ids(text)}
                ]
                row[arm + "_token_ids"] = ids(text)
                utf8, tokens = prefix_bytes(row, arm)
                allowed = ["ABSTAIN", "WRITE"]
                history = str(n) * 64
                pairs = [[lit, ids(lit)] for lit in labels]
                g = {
                    "allowed_modes": allowed,
                    "literals": [{"text": s, "token_ids": t} for s, t in pairs],
                    "prefix_utf8_sha256": utf8,
                    "prefix_tokens_sha256": tokens,
                    "history_sha256": history,
                    "grammar_sha256": sha(
                        canonical(
                            [
                                "portia-mode-label-grammar-v1",
                                history,
                                utf8,
                                tokens,
                                allowed,
                                pairs,
                            ]
                        )
                    ),
                }
                decisions.append(
                    {
                        "tree_id": "tree",
                        "node_id": n,
                        "reference_step": 1,
                        "expected_mode": ("ABSTAIN", "WRITE", "WRITE")[n],
                        "tape": {"history_sha256": history, "mode_label_grammar": g},
                    }
                )
            worlds = out / "worlds.json"
            worlds.write_text(json.dumps([row]))
            source = ckpt / "capture.json"
            key = {
                "canonical_model_family": "fixture",
                "checkpoint_config_sha256": "c" * 64,
                "tokenizer_sha256": "d" * 64,
                "compute_dtype": "bfloat16",
            }
            source.write_text(
                json.dumps(
                    {
                        "checkpoint_revision": "fixture",
                        "effective_tokenizer": "tokenizer.json",
                        "effective_tokenizer_sha256": digest(ckpt / "tokenizer.json"),
                        "oracle_decisions": decisions,
                        "lowered_circuit_plan": {"topology": {"compatibility": key}},
                    }
                )
            )
            custody = out / "operator.json"
            meta = {
                "schema": "portia.sql.writer.archive.v1",
                "checkpoint_revision": "fixture",
                "cohorts": {
                    "original": {
                        "worlds_sha256": digest(worlds),
                        "generator_revision": "a" * 40,
                        "captures": [
                            {
                                "path": "fixture/capture.json",
                                "sha256": digest(source),
                                "generator_revision": "a" * 40,
                            }
                        ],
                    }
                },
            }
            custody.write_text(json.dumps(meta))
            args = SimpleNamespace(
                out_dir=out,
                portia_cli="fixture",
                checkpoint=ckpt,
                custody=custody,
                custody_sha256=digest(custody),
            )
            with patch("placement_study.physical.native", return_value=key):
                bound = load_archive(args, "original", worlds, [row])
                self.assertEqual(bound.worlds["1"]["open"]["literal_set"], labels)
                meta["cohorts"]["original"]["captures"][0]["generator_revision"] = (
                    "b" * 40
                )
                custody.write_text(json.dumps(meta))
                args.custody_sha256 = digest(custody)
                with self.assertRaisesRegex(ValueError, "Git revision"):
                    load_archive(args, "original", worlds, [row])

    @unittest.skipUnless(
        os.environ.get("PORTIA_CLI"), "set PORTIA_CLI to a built Rust compiler/surgeon"
    )
    @torch.inference_mode()
    def test_rust_static_slots_flip_both_completed_modes_on_reloaded_tiny_hf(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ckpt = (
                out / "models--Qwen--Qwen3.5-0.8B-Base" / "snapshots" / "tiny-fixture"
            )
            ckpt.mkdir(parents=True)
            tokenizer, literals = tiny_tokenizer(ckpt)
            ids = {
                s: tokenizer.encode(s, add_special_tokens=False)[0]
                for s in [*literals, "X", "Y"]
            }
            for label in literals:
                self.assertEqual(tokenizer.decode([ids[label]]), label)
            cfg = Qwen3_5TextConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                layer_types=["full_attention", "full_attention"],
                tie_word_embeddings=True,
                dtype="bfloat16",
            )
            model = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).eval()
            for par in model.parameters():
                par.zero_()
            emb = model.get_input_embeddings().weight
            for token, sign in (("X", 1), ("Y", -1)):
                emb[ids[token], 0] = sign
                emb[ids[token], 1] = -0.001 * sign
                emb[ids[token], 2] = 1.0
            emb[ids[literals[0]], 1] = 1.0
            emb[ids[literals[1]], 1] = -1.0
            model.save_pretrained(ckpt)
            args = SimpleNamespace(
                checkpoint=ckpt, out_dir=out, portia_cli=Path(os.environ["PORTIA_CLI"])
            )
            topology = native(
                args.portia_cli,
                ["fingerprint", "--model", ckpt, "--topology"],
                out / "fingerprint.log",
            )
            decoder = ModeReader(tokenizer)

            def invoke(checkpoint):
                loaded = model_at(checkpoint)
                scores = {}
                states = {}

                def record(_, inputs, output):
                    states["x"] = output[0, -1].tolist()
                    states["norm"] = float(inputs[0][0, -1].norm())

                original = {}
                for token in ("X", "Y"):
                    with loaded.model.layers[
                        1
                    ].post_attention_layernorm.register_forward_hook(record):
                        forward = loaded(
                            input_ids=torch.tensor([[ids[token]]]),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    original[token] = dict(states)
                    logits = forward.logits[0, -1]
                    result = decoder.complete(
                        loaded,
                        forward.past_key_values,
                        logits,
                        literals + [l + "\n" for l in literals],
                        False,
                    )
                    all_partitions = decoder.complete(
                        loaded,
                        forward.past_key_values,
                        logits,
                        literals + [l + "\n" for l in literals],
                        True,
                    )
                    scores[token] = (
                        result["mode"],
                        float(logits[ids[literals[0]]] - logits[ids[literals[1]]]),
                        all_partitions["mode"],
                    )
                return original, scores

            stock, s0 = invoke(ckpt)
            target = torch.zeros(32)
            target[1] = 1
            rules = []
            for arm, opposite, sign in (("X", "Y", 1), ("Y", "X", -1)):
                rules.append(
                    {
                        "obligation_id": arm,
                        "layer_idx": 1,
                        "positive_activations": [stock[arm]["x"]],
                        "negative_activations": [stock[opposite]["x"]],
                        "target_readout_vector": (target * sign).tolist(),
                        "write_scale": 0.07,
                        "unnormalized_residual_norm": stock[arm]["norm"],
                        "require_exact_bf16_zero": True,
                    }
                )
            manifest = compile_slots(
                args, "static", rules, {1: torch.zeros(32)}, topology
            )
            edited = export(args, manifest)
            _, s1 = invoke(edited)
            self.assertEqual((s0["X"][0], s0["Y"][0]), ("WRITE", "ABSTAIN"))
            self.assertEqual((s1["X"][0], s1["Y"][0]), ("ABSTAIN", "WRITE"))
            self.assertGreater(s1["X"][1], s0["X"][1])
            self.assertLess(s1["Y"][1], s0["Y"][1])
            self.assertEqual((s1["X"][2], s1["Y"][2]), ("ABSTAIN", "WRITE"))


if __name__ == "__main__":
    unittest.main()
