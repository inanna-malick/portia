"""CPU token transport for public-policy decisions through the mounted production grammar."""
from collections import deque
import hashlib
import struct
from pathlib import Path
import sys

import llguidance.hf
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "scripts"))
from worker_common.grammar import GrammarCache
from worker_common.utf8_stream import IncrementalUtf8Decoder


class Checkpoint:
    def __init__(self, snapshot):
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.ll = llguidance.hf.from_tokenizer(self.tokenizer)
        self.sha256 = hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        self.width = len(self.tokenizer)
        if self.width != 248077 or self.ll.vocab_size != self.width:
            raise ValueError(f"expected the effective Qwen3.5 tokenizer, got {self.width}/{self.ll.vocab_size}")
        self.cache = GrammarCache(max_entries=64, ll_tokenizer=self.ll, tokenizer=self.tokenizer,
                                  natural_vocab_limit=self.width)

    def encode(self, text, *, literal=False):
        return self.tokenizer.encode(text, add_special_tokens=False, split_special_tokens=literal)

    def decode(self, ids):
        if any(tid < 0 or tid >= self.width for tid in ids):
            raise ValueError("replay token outside checkpoint vocabulary")
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


class SampleSpan:
    """Each proposal and acknowledgment advances exactly one real token."""
    def __init__(self, checkpoint, req, text, grammar_digest):
        self.phase = req["phase"]
        self.text = text
        self.grammar_digest = grammar_digest
        self.matcher = checkpoint.cache.acquire_matcher(req.get("grammar_spec"))
        if self.phase != "ThinkingBody" and self.matcher is None:
            raise ValueError(f"missing live grammar for {self.phase}")
        self.checkpoint = checkpoint
        self.ids = checkpoint.encode(text, literal=self.phase != "ThinkingBody")
        if checkpoint.decode(self.ids) != text:
            raise ValueError("tokenizer did not preserve proposed bytes")
        self.remaining = deque(self.ids)
        self.decoder = IncrementalUtf8Decoder()
        self.pending = None
        self.mask_chain = hashlib.sha256()

    def matcher_error(self, index, token):
        # Native diagnostics can include the entire multi-megabyte grammar. The
        # receipt archive already contains it, and stdio retains only a stderr tail.
        detail = (self.matcher.get_error() or "matcher rejected the token").splitlines()[0]
        return ValueError(f"{self.phase} grammar {self.grammar_digest} at token {index} (ID {token}): {detail}")

    def sample(self, req):
        if self.pending is not None or not self.remaining or req["phase"] != self.phase:
            raise ValueError(f"out-of-order sample at {self.phase}")
        token = self.remaining.popleft()
        if req.get("allowed_token_ids") is not None and token not in req["allowed_token_ids"]:
            raise ValueError(f"{self.phase}: token {token} outside live allowlist")
        if self.matcher is not None:
            mask = self.matcher.compute_bitmask()
            index = len(self.ids) - len(self.remaining) - 1
            if self.matcher.is_error():
                raise self.matcher_error(index, token)
            if not mask[token // 8] & (1 << (token % 8)):
                raise ValueError(f"{self.phase} at token {index}, id {token}, "
                                 f"prefix {self.checkpoint.decode(self.ids[:index])!r}, "
                                 f"next {self.checkpoint.decode([token])!r}")
            self.mask_chain.update(struct.pack("<I", token))
            self.mask_chain.update(hashlib.sha256(mask).digest())
            if not self.matcher.consume_token(token) or self.matcher.is_error():
                raise self.matcher_error(index, token)
            if not self.remaining and not self.matcher.is_accepting():
                raise ValueError(f"incomplete {self.phase} closure: {self.text!r}")
        if token in self.checkpoint.tokenizer.all_special_ids:
            piece = self.checkpoint.decode([token])
        else:
            piece = self.decoder.push_token_bytes(bytes(self.checkpoint.ll.decode_bytes([token])))
        self.pending = (token, piece)
        return {"status": "sampled_token", "token_id": token, "token_ids": [token], "token_piece": piece}

    def acknowledge(self, token):
        if self.pending is None or token != self.pending[0]:
            raise ValueError(f"acknowledged different token {token} at {self.phase}")
        _, piece = self.pending
        self.pending = None
        return piece
