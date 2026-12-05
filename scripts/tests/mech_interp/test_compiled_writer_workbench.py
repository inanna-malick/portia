"""Deterministic local checks for the static writer's physical sign and SQL decision boundary."""

import json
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
from placement_study.physical import ARMS, MODE_LABELS, digest
from placement_study.archive import (
    canonical,
    grammar_for,
    load_archive,
    prefix_bytes,
    sha,
)
from placement_study.physical import count_control, freeze
from placement_study.mode import ModeReader
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig


def tiny_tokenizer(path):
    literals = [" Hold]", " Write]"]
    words = [*(f"Ġ{label}" for label in MODE_LABELS.values()), *MODE_LABELS.values()]
    symbols = list(dict.fromkeys(["<unk>", "<eos>", "X", "Y", "Ċ", "]", *"".join(words)]))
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
                "closed_expected_mode": "Abstain",
            }
            utf8, ids = prefix_bytes(row, "closed")
            history = "a" * 64
            allowed = ["Hold", "Write"]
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

            primary = {mode: ids(" " + label)[0] for mode, label in MODE_LABELS.items()}
            row = {
                "world_id": "1",
                "fold": 0,
                "closed_expected_mode": "Abstain",
                "open_expected_mode": "Write",
                "mode_first_token_ids": primary,
                "mode_first_token_alternatives": {
                    mode: [primary[mode], ids(label)[0]] for mode, label in MODE_LABELS.items()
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
                allowed = ["Hold", "Write"]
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
                        "expected_mode": ("Abstain", "Write", "Write")[n],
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



@torch.inference_mode()
def signed_mode_fixture(checkpoint, output, prepare):
    """Stock tensor observations and complete masked labels for the Rust fit_publication test."""
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    if prepare:
        checkpoint.mkdir(parents=True)
        tokenizer, _ = tiny_tokenizer(checkpoint)
        torch.manual_seed(411)
        config = Qwen3_5TextConfig(
            vocab_size=len(tokenizer), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
            layer_types=["full_attention"], tie_word_embeddings=True, dtype="bfloat16",
        )
        model = Qwen3_5ForCausalLM(config).to(torch.bfloat16).eval()
        # Keep a seeded dense attention and MLP. Paired inputs begin just on opposite
        # sides of the tied output-head contrast, with room for a four-degree rotation.
        embedding = model.get_input_embeddings().weight
        def row(symbol):
            token, = tokenizer.encode(symbol, add_special_tokens=False)
            return embedding[token]
        for symbol, sign in [("X", 1), ("Y", -1)]:
            row(symbol)[0] = 3.0 * sign
            row(symbol)[1] = -0.036 * sign
            row(symbol)[2] = 3.0
        # Both standalone mode pieces outrank partial spellings on the common input coordinate.
        row(" Write")[2] = 0.25
        center = row(" Write").clone()
        row(" Hold").copy_(center)
        row(" Hold")[1] = 1.
        row(" Write")[1] = -1.
        model.save_pretrained(checkpoint)
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"unexpected checkpoint loading info: {info}")
    model.eval()
    if model.lm_head.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
        raise ValueError("mode contrast must use the physically tied output head")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    literals = [" Hold]", " Write]"]
    decoder = ModeReader(tokenizer)
    relay_literals = literals + [label + "\n" for label in literals]
    ids = [tokenizer.encode(literal, add_special_tokens=False)[0] for literal in literals]
    direction = model.lm_head.weight[ids[0]].float() - model.lm_head.weight[ids[1]].float()
    captures, residuals, results = [], [], []
    def observe(_, inputs, activation):
        captures.append(activation[0, -1].to(torch.float64))
        residuals.append(inputs[0][0, -1].to(torch.float64))
    for cohort in range(2 if prepare else 1):
        # The second cohort measures fresh forwards with the same inputs. Its rows are
        # numerically identical but occupy independently observed physical source addresses.
        for symbol in ["X", "Y"]:
            token, = tokenizer.encode(symbol, add_special_tokens=False)
            with model.model.layers[0].post_attention_layernorm.register_forward_hook(observe):
                forward = model(input_ids=torch.tensor([[token]]), use_cache=True, logits_to_keep=1)
            if cohort == 0:
                logits = forward.logits[0, -1].float()
                labels = [
                    decoder.complete(model, forward.cache, logits, relay_literals, alternative)["mode"]
                    for alternative in (False, True)
                ]
                results.append({"labels": labels, "abstain_minus_write": (logits[ids[0]] - logits[ids[1]]).item()})
    if prepare:
        for rows in (captures, residuals):
            torch.testing.assert_close(torch.stack(rows[:2]), torch.stack(rows[2:]), atol=0, rtol=0)
        save_file({"activations.0": torch.stack(captures), "residuals.0": torch.stack(residuals)},
                  str(output.parent / "capture.safetensors"))
    output.write_text(json.dumps({"direction": direction.tolist(), "results": results}))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in ("--prepare-mode-fixture", "--observe-mode-fixture"):
        signed_mode_fixture(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[1] == "--prepare-mode-fixture")
    else:
        unittest.main()
