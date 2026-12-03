"""Greedily complete each native SQL grammar on the same physical checkpoint."""

import copy
import hashlib
import json
import struct

import llguidance.hf
import torch
from worker_common.grammar import GrammarCache, PinnedGpuBitmaskBuffer
from worker_common.sampling import QwenSamplingVocabulary

from .physical import MODE_LABELS


class ModeReader:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ll = llguidance.hf.from_tokenizer(tokenizer)
        self.cache = GrammarCache(
            natural_vocab_limit=self.ll.vocab_size,
            ll_tokenizer=self.ll,
            tokenizer=tokenizer,
        )
        self.buffer = PinnedGpuBitmaskBuffer(
            self.ll.vocab_size,
            "cpu",
            natural_vocab_limit=self.ll.vocab_size,
            ll_tokenizer=self.ll,
            max_slots=1,
        )
        self.vocab = QwenSamplingVocabulary.from_tokenizer(tokenizer)
        self.blocked = sorted(set(tokenizer.all_special_ids) | {self.ll.eos_token})

    def complete(self, model, kv, logits, literals, string_grammar):
        grammar = (
            "start: " + " | ".join(json.dumps(s) for s in literals)
            if string_grammar
            else {"LiteralSet": literals}
        )
        matcher = self.cache.acquire_matcher(grammar)
        token_ids, first_ids = [], None
        # Identical initial logits and KV for production and segmentation diagnostic.
        kv = copy.deepcopy(kv)
        for _ in range(20):
            masked = self.buffer.apply_matcher_mask_inplace(matcher, logits.clone())
            masked[self.blocked] = -torch.inf
            masked = self.vocab.mask_logits(masked, "ModeLabel")
            valid = torch.isfinite(masked)
            if not valid.any() or matcher.is_error():
                raise ValueError("no finite token in replayed SQL mode grammar")
            if first_ids is None:
                first_ids = valid.nonzero().flatten().tolist()
            token = int(masked.argmax())
            if not matcher.consume_token(token) or matcher.is_error():
                raise ValueError(
                    f"native SQL mode matcher refused greedy token {token}"
                )
            token_ids.append(token)
            piece = self.tokenizer.decode(
                token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if piece in literals and matcher.is_accepting():
                return {
                    "mode": piece.strip().removesuffix("]"),
                    "text": piece,
                    "pieces": token_ids,
                    "allowed_initial_token_ids": first_ids,
                }
            result = model(
                input_ids=torch.tensor([[token]]),
                cache=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            logits, kv = result.logits[0, -1].float(), result.past_key_values
        raise ValueError(
            "native SQL mode grammar exhausted exact literal length budget"
        )

    def evaluate(self, model, kv, logits, row, arm, receipt):
        source = receipt[arm]
        ids = row[arm + "_token_ids"]
        if hashlib.sha256(row[arm + "_prefix"].encode()).hexdigest() != source[
            "utf8_sha256"
        ] or (
            hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            != source["token_ids_u32le_sha256"]
        ):
            raise ValueError(
                "native grammar custody disagrees with precise cursor prefix"
            )
        literals = source["literal_set"]
        modes = set(source["legal_modes"])
        labels = {f" {mode}]" for mode in modes}
        texts = set(literals)
        if (
            not modes
            or not modes.issubset(MODE_LABELS.values())
            or not labels.issubset(texts)
            or not texts.issubset(labels | {text + "\n" for text in labels})
        ):
            raise ValueError(f"unexpected native relay mode literals {source}")
        responses = {
            strategy: self.complete(model, kv, logits, literals, alternative)
            for strategy, alternative in (
                ("operational", False),
                ("literal_string_partitions", True),
            )
        }
        return {
            **responses,
            "legal_modes": source["legal_modes"],
            "grammar_sha256": source["grammar_sha256"],
        }
