"""Test-only CPU Qwen transport for the SQL nursery. Decisions are public script entries.
Hugging Face supplies tokenization; the production worker's grammar cache supplies the matcher.
No checkpoint weights, hidden activations or model predictions are used.
"""
import hashlib
import json
import sys
from collections import deque
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import llguidance
import llguidance.hf
from tokenizers import Tokenizer
from transformers import AutoTokenizer


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def store_blob(directory, extension, data):
    digest = sha(data)
    path = directory / (digest + extension)
    if not path.exists():
        path.write_bytes(data)
    return digest


def slot_name(name):
    return (name or "").strip() or "default"


class Slot:
    def __init__(self, epoch, ids=(), byte_cursor=0):
        self.epoch = epoch
        self.ids = list(ids)
        self.byte_cursor = byte_cursor
        self.reset_span()

    def reset_span(self):
        self.span = None
        self.decoder = IncrementalUtf8Decoder()
        self.matcher = None
        self.grammar_digest = None
        self.lark_digest = None
        self.target = deque()
        self.last_sample = None
        self.target_finishes_turn = False
        self.teacher_header = deque()
        self.teacher_payload = deque()
        self.last_sampler_mask = None
        self.require_boundary = False


class CheckpointWorker:
    def __init__(self, path):
        self.root = path.parent
        self.cfg = json.loads(path.read_bytes())
        snapshot = Path(self.cfg["snapshot"])
        self.snapshot = snapshot
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.ll = llguidance.hf.from_tokenizer(self.tokenizer)
        self.width = int(self.ll.vocab_size)
        self.limit = min(self.width, len(self.tokenizer))
        self.mask_bytes = (self.width + 7) // 8
        self.cache = GrammarCache(max_entries=64, ll_tokenizer=self.ll, tokenizer=self.tokenizer,
                                  natural_vocab_limit=self.width)
        for dirname in ("grammars", "masks", "native_masks", "sampler_masks"):
            (self.root / dirname).mkdir(exist_ok=True)
        self.turns = self.cfg["turns"]
        self.turn_index = 0
        self.next_epoch = 0
        self.slots = {}
        self.seq = 0
        self.witness = (self.root / "worker-events.jsonl").open("w", encoding="utf-8")
        self.identity(snapshot)
        torch.set_num_threads(1)
        self.mask_engine = CpuMaskEngine(self.tokenizer, self.ll)
        self.shape_logits = torch.zeros(self.logits_width, dtype=torch.float32, device="cpu")

    def identity(self, snapshot):
        raw = (snapshot / "tokenizer.json").read_bytes()
        raw_tokenizer = Tokenizer.from_str(raw.decode())
        backend = self.tokenizer.backend_tokenizer.to_str().encode()
        self.effective_tokenizer_bytes = backend
        self.effective_tokenizer_sha256 = sha(backend)
        (self.root / "effective-tokenizer.json").write_bytes(backend)
        added = self.tokenizer.get_added_vocab()
        added_bytes = compact(added)
        (self.root / "effective-added-tokens.json").write_bytes(added_bytes)
        config = json.loads((snapshot / "config.json").read_bytes())
        text_config = config.get("text_config", config)
        self.logits_width = int(text_config["vocab_size"])
        self.capture_width = int(text_config["hidden_size"])
        self.sampling_vocabulary = QwenSamplingVocabulary.from_tokenizer(self.tokenizer)
        controls = {}
        for word in ["<|im_start|>", "<|im_end|>", "<tool_response>", "<think>", "</think>", " ASK]", "⚖️"]:
            controls[word] = {"raw": raw_tokenizer.encode(word, add_special_tokens=False).ids,
                              "effective": self.encode(word),
                              "literal_split_special": self.encode(word, split=True)}
        identity = {
            "model_id": self.cfg["model"], "snapshot_revision": snapshot.name,
            "versions": {pkg: version(pkg) for pkg in ("transformers", "tokenizers", "llguidance")},
            "tokenizer_json_sha256": sha(raw), "effective_tokenizer_sha256": sha(backend),
            "effective_added_tokens_sha256": sha(added_bytes),
            "source_sha256": {file: sha((snapshot / file).read_bytes()) for file in
                ("config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
                if (snapshot / file).is_file()},
            "raw_vocab_size": max(raw_tokenizer.get_vocab().values()) + 1,
            "effective_vocab_size": len(self.tokenizer), "ll_vocab_size": self.width,
            "model_logits_width": text_config.get("vocab_size"),
            "sampler_mask_bytes": (self.logits_width + 7) // 8, "semantic_mask_bytes": self.mask_bytes,
            "ll_eos_id": self.ll.eos_token, "hf_special_ids": sorted(self.tokenizer.all_special_ids),
            "mask_encoding": "least significant bit first by token id",
            "tokenization_controls": controls, "advertised_protocol_banks": self.cfg["banks"],
            "tensor_bank_mounted": False, "model_logits_executed": False, "capture_values": "synthetic_fixture_only",
        }
        (self.root / "worker-identity.json").write_bytes(compact(identity))

    def encode(self, text, split=False):
        return list(self.tokenizer.encode(text, add_special_tokens=False, split_special_tokens=split))

    def bytes_for(self, ids):
        return bytes(self.ll.decode_bytes(ids))

    def new_slot(self, ids=(), byte_cursor=0):
        self.next_epoch += 1
        return Slot(self.next_epoch, ids, byte_cursor)

    def decision(self):
        if self.turn_index >= len(self.turns):
            raise ValueError(f"public decision script exhausted at {self.turn_index}")
        return self.turns[self.turn_index]

    def record_mask(self, slot, req, event, tid):
        allowed_ids = req.get("allowed_token_ids")
        if slot.matcher is not None:
            if slot.matcher.is_error():
                raise ValueError(f"grammar error before sample: {slot.matcher.get_error()}")
            native = slot.matcher.compute_bitmask()
            if slot.matcher.is_error():
                raise ValueError(f"grammar error computing mask: {slot.matcher.get_error()}")
            if len(native) < self.mask_bytes:
                raise ValueError("native mask shorter than checkpoint grammar domain")
            event["mask_native_sha256"] = store_blob(self.root / "native_masks", ".bin", native)
            event["mask_native_bytes"] = len(native)
            event["matcher_stopped"] = slot.matcher.is_stopped()
            event["matcher_accepting"] = slot.matcher.is_accepting()
            event["matcher_stop_reason"] = str(slot.matcher.stop_reason())
            mask = bytearray(native[:self.mask_bytes])
            event["mask_kind"] = "llguidance"
        elif allowed_ids is not None:
            mask = bytearray(self.mask_bytes)
            for n in allowed_ids:
                if 0 <= n < self.limit:
                    mask[n // 8] |= 1 << (n % 8)
            event["mask_kind"] = "allowlist"
        else:
            mask = bytearray(b"\xff" * self.mask_bytes)
            event["mask_kind"] = "unconstrained"
        # Keep native padding independently. The semantic set excludes every ID beyond the
        # actual sampler domain, including holes above vocabulary width in the final byte.
        for n in range(self.limit, len(mask) * 8):
            mask[n // 8] &= ~(1 << (n % 8))
        event.update(mask_sha256=store_blob(self.root / "masks", ".bin", mask),
                     admitted_count=int.from_bytes(mask, "little").bit_count(),
                     chosen_allowed=0 <= tid < self.limit and bool(mask[tid // 8] & (1 << (tid % 8))))
        if slot.matcher is not None:
            # Supply finite, shape-only CPU logits to the actual worker operation, including
            # its special/EOS exclusions, matcher state and padding to the model's logits width.
            scores = self.mask_engine._apply_ll_bitmask(slot.matcher, self.shape_logits)
        elif allowed_ids is not None:
            scores = torch.full_like(self.shape_logits, -torch.inf)
            legal = [n for n in allowed_ids if 0 <= n < self.logits_width]
            if not legal:
                raise ValueError("empty native sampler allowlist")
            scores[legal] = 0
        else:
            scores = self.shape_logits
        scores = self.sampling_vocabulary.mask_logits(scores, phase=req.get("phase"))
        sampler_mask = np.packbits(torch.isfinite(scores).numpy(), bitorder="little").tobytes()
        slot.last_sampler_mask = sampler_mask
        event.update(sampler_mask_sha256=store_blob(self.root / "sampler_masks", ".bin", sampler_mask),
                     sampler_admitted_count=int.from_bytes(sampler_mask, "little").bit_count(),
                     sampler_chosen_allowed=bool(sampler_mask[tid // 8] & (1 << (tid % 8))),
                     sampler_vocab_size=self.logits_width, legal_stop_token_ids=[])
        if not event["chosen_allowed"] or not event["sampler_chosen_allowed"]:
            raise ValueError(f"{event['phase']} script token {tid} {self.bytes_for([tid])!r} is outside mounted mask")

    def mount(self, slot, req):
        spec = req.get("grammar_spec")
        slot.matcher = None
        slot.grammar_digest = None
        slot.lark_digest = None
        if spec is not None:
            slot.grammar_digest = store_blob(self.root / "grammars", ".json", compact(spec))
            lark = _grammar_to_lark(spec, self.tokenizer)
            if lark is not None:
                slot.lark_digest = store_blob(self.root / "grammars", ".lark", lark.encode())
                slot.matcher = self.cache.acquire_matcher(lark, ll_tokenizer=self.ll, tokenizer=self.tokenizer)

    def target(self, req):
        turn = self.decision()
        phase = req["phase"]
        if phase == "ModeLabel":
            # The actual mode grammar is a LiteralSet of checkpoint token sequences.
            return self.encode(" " + turn["mode"] + "]", split=True), False
        if phase == "PlanBody":
            return self.encode(" " + turn["plan"].strip() + "\n"), False
        if phase == "ThinkingBody":
            return self.encode(turn["plan"]) + self.encode("</think>"), False
        if phase != "PayloadBody":
            raise ValueError(f"unexpected sample phase {phase}")
        body, close = turn["payload"], "\n" + turn["close"]
        spec = req.get("grammar_spec") or {}
        if spec.get("kind") == "literal_set" and len(spec.get("spec", [])) == 1:
            literal = spec["spec"][0]
            if literal == body:
                return self.encode(body, split=True), False
            if literal == close:
                return self.encode(close, split=True), True
        # A generated trajectory may choose this BPE partition. Its legality still depends on
        # the actual dynamically mounted grammar. The capture teacher also separates the close.
        return self.encode(body, split=True) + self.encode(close, split=True), True

    def sample(self, slot, req, event):
        key = (req["bank"], req["phase"])
        if slot.last_sample:
            raise ValueError("sample before prior token acknowledgment")
        if slot.require_boundary and slot.span == key and req.get("grammar_spec") is None:
            raise ValueError("continued prior grammar after a healed protocol boundary")
        if slot.span != key or req.get("grammar_spec") is not None:
            slot.require_boundary = False
            slot.span = key
            self.mount(slot, req)
            ids, slot.target_finishes_turn = self.target(req)
            slot.target = deque(ids)
        if not slot.target:
            raise ValueError(f"no remaining script token in {key} at turn {self.turn_index}")
        tid = slot.target.popleft()
        raw = self.bytes_for([tid])
        event.update(chosen_id=tid, raw_hex=raw.hex(), grammar_spec_sha256=slot.grammar_digest,
                     lark_sha256=slot.lark_digest, allowed_token_ids=req.get("allowed_token_ids"),
                     grammar_supplied=req.get("grammar_spec") is not None)
        self.record_mask(slot, req, event, tid)
        if slot.matcher is not None:
            if not slot.matcher.consume_token(tid) or slot.matcher.is_error():
                raise ValueError(f"llguidance failed while consuming {tid}: {slot.matcher.get_error()}")
        slot.last_sample = (self.seq, tid, not slot.target and slot.target_finishes_turn)
        piece = slot.decoder.push_token_bytes(raw)
        event["piece"] = piece
        return {"status": "sampled_token", "token_id": tid, "token_ids": [tid], "token_piece": piece,
                "top_token_ids": [tid]}

    def acknowledge(self, slot, req, event):
        op = req["op"]
        event["replay"] = bool(req.get("token_batches"))
        if op == "consume_token":
            batches = [[int(req["token_id"])]]
            sampled = slot.last_sample
            if sampled:
                event["sample_seq"], event["sampled_id"], completed = sampled
                phase = slot.span[1]
                consumed = batches[0][0]
                event["phase"] = phase
                event["sample_bank"] = slot.span[0]
                event["consume_kind"] = "sample_ack"
                if consumed != event["sampled_id"]:
                    original = self.bytes_for([event["sampled_id"]])
                    healed = self.bytes_for([consumed])
                    # This fixture proposes only the explicit public decision. Its supported
                    # ID substitution is the relay's PlanBody double-newline boundary repair.
                    if not (phase == "PlanBody" and original == b"\n\n" and healed == b"\n"):
                        raise ValueError(f"sample/consume substitution {event['sampled_id']} -> {consumed} in {phase}")
                    if not (slot.last_sampler_mask[consumed // 8] & (1 << (consumed % 8))):
                        raise ValueError("healed newline was outside the pre-sample mask")
                    event["consume_kind"] = "healed_plan_newline"
                    slot.require_boundary = True
                if completed:
                    self.turn_index += 1
            else:
                if req.get("pen") == "RouterPen":
                    queue, label, phase = slot.teacher_header, "teacher_header", "ModeLabel"
                elif req.get("pen") == "PayloadPen":
                    queue, label, phase = slot.teacher_payload, "teacher_payload", "PayloadBody"
                else:
                    raise ValueError(f"unexpected pen for teacher token: {req['pen']}")
                if not queue or queue.popleft() != batches[0][0]:
                    raise ValueError(f"teacher ID differs from public {label} at {batches}")
                if label == "teacher_payload" and not queue:
                    self.turn_index += 1
                event.update(teacher_forced=True, consume_kind=label, phase=phase, observed_mask=None)
            slot.last_sample = None
        else:
            if slot.last_sample:
                raise ValueError("prefill before acknowledging sampled token")
            slot.reset_span()
            text = req.get("text", "")
            event["text"] = text
            batches = req["token_batches"] if event["replay"] else [self.encode(text)]
        ids = [tid for batch in batches for tid in batch]
        raw = self.bytes_for(ids)
        slot.ids.extend(ids)
        slot.byte_cursor += len(raw)
        event.update(token_batches=batches, raw_hex=raw.hex())
        top = list(slot.target)[:1]
        if self.turn_index < len(self.turns):
            turn = self.decision()
            if op == "prefill" and req.get("text", "").endswith("[MODE:"):
                top = turn["header_ids"][:1]
                slot.teacher_header = deque(turn["header_ids"])
            elif op == "prefill" and req.get("text", "").endswith(("<sql>\n", "<to_user>\n", "<result>\n")):
                slot.teacher_payload = deque(self.encode(turn["payload"]) + self.encode("\n" + turn["close"]))
                top = list(slot.teacher_payload)[:1]
            elif slot.teacher_payload:
                top = list(slot.teacher_payload)[:1]
        # Ranks and numerical hook rows only satisfy the real capture protocol. Their values
        # are never represented as neural predictions or measurements.
        alternates = self.encode(" No", split=True) + self.encode(" Yes", split=True)
        top = list(dict.fromkeys(top + alternates))
        layers = {}
        if req.get("capture_layers"):
            # Distinct physical prefixes receive distinct deterministic fixture rows.
            fingerprint = hashlib.sha256(np.asarray(slot.ids, dtype="<u4").tobytes()).digest()
            row = [int.from_bytes(fingerprint[:3], "big") / (1 << 24)] + [0.0] * (self.capture_width - 1)
            layers = {str(i): {"pre_mlp": row, "residual": row} for i in req["capture_layers"]}
        event.update(capture_layers=list(layers), fixture_rank_ids=top)
        return {"status": "consumed_token" if op == "consume_token" else "prefilled",
                "token_ids": ids, "captured_layers": layers, "top_token_ids": top}

    def request(self, req):
        name = slot_name(req.get("kv_slot"))
        op = req["op"]
        if name not in self.slots or op == "reset_session" or req.get("reset_kv"):
            self.slots[name] = self.new_slot()
        slot = self.slots[name]
        event = {"seq": self.seq, "op": op, "slot": name, "epoch": slot.epoch,
                 "bank": req.get("bank"), "pen": req.get("pen"), "phase": req.get("phase"),
                 "token_start": len(slot.ids), "byte_start": slot.byte_cursor,
                 "decision_index": self.turn_index, "tensor_bank_mounted": False,
                 "reset_kv": req.get("reset_kv", False)}
        try:
            if op == "effective_tokenizer_chunk":
                return effective_tokenizer_chunk(self.effective_tokenizer_bytes, req["offset"])
            if op == "runtime_metadata":
                return {"status": "runtime_metadata", "executable_ready": True,
                        "available_banks": self.cfg["banks"], "provenance": {
                            "requested_model": self.cfg["model"], "cartridge_mounted": False,
                            "actual_model_loaded": False, "checkpoint_revision": self.snapshot.name,
                            "effective_tokenizer_sha256": self.effective_tokenizer_sha256,
                            "resolved_model_path": str(self.snapshot), "device": "cpu", "dtype": "float32"}}
            if op in ("begin_task", "reset_task_state", "reset_session"):
                slot.reset_span()
                return {"status": "prefilled", "token_ids": []}
            if op == "clone_kv_slot":
                if req.get("reprefill_spans") or req.get("dst_role_bank"):
                    raise ValueError("this SQL test driver only clones unchanged token histories")
                src, dst = slot_name(req.get("src_kv_slot")), slot_name(req.get("dst_kv_slot"))
                existed = src in self.slots
                original = self.slots.get(src)
                if original and original.last_sample:
                    raise ValueError("cannot clone a scripted slot with an unacknowledged sample")
                self.slots[dst] = self.new_slot(original.ids if original else (), original.byte_cursor if original else 0)
                event.update(src_slot=src, dst_slot=dst, dst_epoch=self.slots[dst].epoch, existed=existed,
                             cloned_tokens=len(self.slots[dst].ids), cloned_bytes=self.slots[dst].byte_cursor)
                return {"status":"kv_slot_cloned", "src_kv_slot":src, "dst_kv_slot":dst,
                        "existed":existed, "seq_len":len(self.slots[dst].ids)}
            if op == "drop_kv_slot":
                dst = slot_name(req.get("kv_slot"))
                existed = self.slots.pop(dst, None) is not None
                return {"status":"kv_slot_dropped", "kv_slot":dst, "existed":existed}
            if op == "sample_token":
                return self.sample(slot, req, event)
            if op in ("prefill", "consume_token"):
                return self.acknowledge(slot, req, event)
            # The production relay handles UnknownOp for optional fast paths by reverting to
            # the same unconstrained token-stepped ThinkingBody protocol.
            return {"status":"unknown_op", "op":op}
        except Exception as exc:
            event["error"] = str(exc)
            return {"status":"error", "message":str(exc)}
        finally:
            event.update(token_end=len(slot.ids), byte_end=slot.byte_cursor)
            self.witness.write(compact(event).decode() + "\n")
            self.witness.flush()
            self.seq += 1


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    sys.path.insert(0, json.loads(config_path.read_bytes())["scripts"])
    from worker_common.grammar import GrammarCache, _grammar_to_lark
    from worker_common.utf8_stream import IncrementalUtf8Decoder
    from qwen_worker.engine.generation import _TokenGeneration
    from qwen_worker.kv_slot import _KvSlotState
    from qwen_worker.protocol import effective_tokenizer_chunk
    from worker_common.sampling import QwenSamplingVocabulary

    class CpuMaskEngine(_TokenGeneration):
        def __init__(self, tokenizer, ll_tokenizer):
            self.tokenizer = tokenizer
            self.ll_tokenizer = ll_tokenizer
            self.torch = torch
            self.slot = _KvSlotState()

        def _ensure_ll_tokenizer(self):
            return self.ll_tokenizer

        def _current_slot(self):
            return self.slot

    worker = CheckpointWorker(config_path)
    for line in sys.stdin:
        print(json.dumps(worker.request(json.loads(line))), flush=True)
