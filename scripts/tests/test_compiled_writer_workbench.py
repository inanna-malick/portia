"""Deterministic local checks for the static writer's physical sign and SQL decision boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from mech_interp.workbench.placement.writer import ARMS, MODES, digest
from mech_interp.workbench.placement.writer_archive import (
    canonical,
    grammar_for,
    load_archive,
    prefix_bytes,
    sha,
)
from mech_interp.workbench.placement.writer_capture import model_at
from mech_interp.workbench.placement.writer_confirmation import count_control
from mech_interp.workbench.placement.writer_fit import (
    compile_slots,
    export,
    freeze,
    native,
)
from mech_interp.workbench.placement.writer_mode import ModeReader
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
            with patch(
                "mech_interp.workbench.placement.writer_fit.native", return_value=key
            ):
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
