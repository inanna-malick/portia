"""Offline unit tests for PostThinkDirect schedules, wire segmentation, and Fisher readout resolution."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch
import torch.nn as nn

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mech_interp.branch_tree_xray.span_forward import _segment_wire_text_into_spans
from tests.mech_interp.fixtures import wire
from tests.mech_interp.test_sql_organs import fixture_tokenizer


class PostThinkScheduleAndCompilerTests(unittest.TestCase):
    def test_postthink_fixture_thinks_at_each_router_decision(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        style = wire.POST_THINK_WIRE_STYLE
        user = '<|im_start|>user\nQuote <tool_response> literally.<|im_end|>\n'
        cold = wire.sql_turn('Read', 'Inspect the catalog.', 'SELECT 1', wire_style=style, settled=True)
        for path, _, _ in wire.machine1_paths(0, wire.CAL_JOIN_SYNTH_SCHEMAS[0], wire_style=style):
            ids, schedule = wire._token_schedule(tokenizer, path + wire.router_turn_open_prefill(style), fixture='postthink')
            think, = [span for span in schedule if span.role == 'think']
            decoded = tokenizer.decode(ids[think.start:think.stop])
            self.assertTrue(decoded.startswith(wire.POST_THINK_TURN_OPEN_PREFILL))
            self.assertTrue(decoded.endswith('</think>'))
            self.assertTrue(decoded[len(wire.POST_THINK_TURN_OPEN_PREFILL):-len('</think>')].strip())
        history = user + cold + wire.tool_response('1')
        thought = '[MODE: Write] is not the route.'
        for turn in (wire.sql_turn('Read', thought, 'SELECT 2', wire_style=style), wire.router_turn_open_prefill(style, short_thought=thought)):
            ids, spans = wire._token_schedule(tokenizer, history + turn, fixture='header in thought', allow_completed_turn=True)
            think = [span for span in spans if span.role == 'think'][-1]
            self.assertIn(thought, tokenizer.decode(ids[think.start:think.stop]))
        for thought in ('', '\n', '  '):
            with self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.sql_turn('Read', thought, 'SELECT 1', wire_style=style)
        for marker in ('<|im_start|>', '<|endoftext|>', '<|im_end|>'):
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.router_turn_open_prefill(style, short_thought='Seen ' + marker)
            bad = wire.router_turn_open_prefill(style, short_thought='Seen marker').replace('Seen marker', 'Seen ' + marker)
            with self.assertRaisesRegex(ValueError, 'raw stop marker'):
                wire._token_schedule(tokenizer, history + bad, fixture='raw stop marker')

    def test_synthetic_xray_segments_active_and_settled_wire_bytes(self):
        from mech_interp.branch_tree_xray.span_forward import _segment_wire_text_into_spans

        tail = " Read]\nPlan: Inspect.\n<sql>\nSELECT 1;\n</sql><|im_end|>\n"
        active = wire.POST_THINK_TURN_OPEN_PREFILL + "Inspect.\n</think>\n\n[MODE:" + tail
        settled = "<|im_start|>assistant\n[MODE:" + tail
        for text, first in ((active, "think"), (settled, "settled_open")):
            with self.subTest(first=first):
                spans = _segment_wire_text_into_spans(text)
                self.assertEqual([span.span_role for span in spans], [first, "orient", "plan", "payload", "close"])
                self.assertEqual(spans[2].requested_bank, "ModePlan:Read")
                self.assertEqual("".join(span.text for span in spans), text)

    def test_partial_result_body_cannot_consume_detach(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        full = '<|im_start|>user\nInspect.<|im_end|>\n' + wire.assistant_turn(
            'Result', 'Summarize the result.', 'result', 'RETURN rows\nSummary: Done.', wire_style=wire.POST_THINK_WIRE_STYLE)
        def schedule(text):
            return wire._token_schedule(tokenizer, text, fixture='result detach', allow_completed_turn=True, cursor_bank='ModePayload:Result')
        body = full.split('\n</result>')[0]
        self.assertEqual(schedule(body)[1][-1].bank, 'ModePayload:Result')
        self.assertEqual(schedule(body.split('RETURN')[0] + 'RETURN')[1][-1].bank, 'ModePayload:Result')
        for marker in ('<|im_start|>', '<|endoftext|>', '<|im_end|>', '<tool_response>', '\0', '|>', '<sql>'):
            for text in (body, full):
                unsafe = text.replace('Done.', 'Seen ' + marker + ' here.')
                with self.assertRaisesRegex(ValueError, f'result detach: .*character {unsafe.index(marker, unsafe.index("Seen"))}'):
                    schedule(unsafe)
        unfinished = body + '<|im_start|>user\nUnfinished'
        with self.assertRaisesRegex(ValueError, f'result detach: .*character {len(body)}'):
            schedule(unfinished)
        for tag in ('</sql>', '</result>', '</to_user>'):
            for text in (body, full):
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    schedule(text.replace('Done.', 'Done.' + tag + 'more'))
            sql = full.replace('Result]', 'Read]').replace('<result>', '<sql>').replace('</result>', '</sql>').replace('RETURN rows\nSummary: Done.', "SELECT '" + tag + "';")
            for text in (sql, sql.split('\n</sql>')[0]):
                wire._token_schedule(tokenizer, text, fixture='quoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                wire._token_schedule(tokenizer, text.replace("'", '"'), fixture='quoted name', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    wire._token_schedule(tokenizer, text.replace("'" + tag + "'", '1 /* ' + tag + ' */'),
                                             fixture='SQL comment', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    wire._token_schedule(tokenizer, text.replace("'", ''), fixture='unquoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
        for suffix in ('', '<|im_end|>'):
            with self.assertRaisesRegex(wire.Machine1ReplayError, 'complete ChatML turn suffix'):
                schedule(body + '\n</result>' + suffix)
        ids, spans = schedule(full)
        self.assertEqual(spans[-1].bank, 'Base')
        self.assertEqual(ids[spans[-1].start], tokenizer.encode('\n</result>', add_special_tokens=False)[-1])

    def test_shadow_and_scrub_forward_exact_postthink_ids(self):
        from mech_interp.workbench.payload import probe_result_and_abstain_cursor_shadowing

        from tests.mech_interp.test_operational_replay import ByteTokenizer, observation_capture
        tokenizer = ByteTokenizer()
        class RecordingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(1))
                self.inputs = []
                self.layers = [SimpleNamespace(mlp=nn.Identity()), SimpleNamespace(input_layernorm=None, linear_attn=
                    SimpleNamespace(in_proj_a=SimpleNamespace(weight=torch.ones(1, 1)), in_proj_b=SimpleNamespace(weight=torch.zeros(1, 1)),
                                    A_log=torch.zeros(1), dt_bias=torch.zeros(1), out_proj=SimpleNamespace(weight=torch.ones(1, 1))))]

            def forward(self, input_ids, use_cache, past_key_values=None, **kwargs):
                self.inputs.append(input_ids[0].tolist())
                self.layers[0].mlp(input_ids.unsqueeze(-1).float())
                return SimpleNamespace(logits=torch.zeros(1, 1, 259), past_key_values=(past_key_values or 0) + input_ids.numel())

        model = RecordingModel()
        meta = observation_capture(True)
        meta.update(wire_style=wire.POST_THINK_WIRE_STYLE, row_trajectory_ids=[0]*4)
        legacy = probe_result_and_abstain_cursor_shadowing(model, tokenizer, {}, capture_meta=meta)
        self.assertIn('skipped', legacy)
        self.assertFalse(model.inputs)
    def test_postthink_wire_style_detection_and_token_schedule(self) -> None:
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        pieces = ["\n</s", "ql", ">"]
        tokenizer.add_tokens([*pieces, "]", "]\n", ": Read", ": Probe", ";\n"])

        path = next(
            p
            for p, labels, _ in wire.machine1_paths(2, wire.CAL_JOIN_SYNTH_SCHEMAS[2], wire_style="post_think_direct")
            if labels[-2:] == ("ambig_cand", "ambig_cand")
        )
        self.assertNotIn("<think>", path)
        self.assertIn("<|im_start|>assistant\n[MODE: Probe]\nPlan:", path)

        open_cur = wire.router_turn_open_prefill("post_think_direct", short_thought="Evaluate observations.")
        full_chat = path + open_cur
        spans_raw = _segment_wire_text_into_spans(full_chat)
        self.assertEqual(sum(s.span_role == "plan" for s in spans_raw), 4)
        self.assertEqual(spans_raw[-2].requested_bank, "ThinkingStance")
        self.assertEqual(spans_raw[-2].span_role, "think")
        self.assertEqual(spans_raw[-1].requested_bank, "OrientTrunk")
        self.assertEqual(spans_raw[-1].span_role, "cursor")
        self.assertEqual(spans_raw[-1].text, "\n\n[MODE:")

        ids, schedule = wire._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink")
        self.assertEqual(sum(sp.role == "plan" for sp in schedule), 4)

        # The inferred Post schedule requests ThinkingStance until the OrientTrunk mode fork.
        think_cur, orient_cur = schedule[-2], schedule[-1]
        self.assertEqual((think_cur.bank, think_cur.role, think_cur.marker), ("ThinkingStance", "think", None))
        self.assertEqual((orient_cur.bank, orient_cur.role), ("OrientTrunk", "cursor"))
        self.assertEqual(orient_cur.marker, orient_cur.stop - 1)
        self.assertEqual(tokenizer.decode([ids[orient_cur.marker]]), ":")
        self.assertEqual(
            ids[orient_cur.start : orient_cur.stop],
            tokenizer.encode("\n\n[MODE:", add_special_tokens=False),
        )

        # Prior assistant turns must never merge across ']\n', ': Read', ': Probe', or ';\n'
        for merged_piece in ("]\n", ": Read", ": Probe", ";\n"):
            merged_tid = tokenizer.convert_tokens_to_ids(merged_piece)
            for sp in schedule:
                if sp.role in ("think", "orient", "payload", "close", "cursor"):
                    self.assertNotIn(merged_tid, ids[sp.start : sp.stop])

        for sp, mode in zip((s for s in schedule if s.role == "orient"), ("Probe", "Probe", "Read", "Read"), strict=True):
            self.assertEqual(ids[sp.start:sp.stop], tokenizer.convert_tokens_to_ids([" " + mode, "]"]))
        for sp in (s for s in schedule if s.role == "settled_open"):
            self.assertEqual(tokenizer.decode(ids[sp.start:sp.stop]), "<|im_start|>assistant\n[MODE:")

        # Observation-to-assistant boundary check must also guard PostThinkDirect <think> opener
        tokenizer.add_tokens(["\n<|im_start|>assistant"])
        with self.assertRaisesRegex(wire.Machine1ReplayError, r"observation-to-assistant"):
            wire._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink_boundary")

    def test_typed_abstain_fisher_obligation_reads_the_wire_named_hold_row(self):
        from mech_interp.circuit_gpu_fitter.fisher.induction import resolve_obligation_readout_unit

        # Rust checkpoint geometry names the rows by wire spelling, but the
        # obligation and its explicit mixture keys are serialized Mode variants.
        geom = {"norm_weight": [1., 1.], "named_token_unembeddings": {"Hold": [1., 0.], "Read": [0., 1.]}}
        meta = {"model_family": "Qwen/Qwen3-0.6B"}
        row = resolve_obligation_readout_unit(
            {"expected_mode": "Abstain"}, geom,
            {"Abstain": {"explicit_neg_weights": {"Read": 1.}}}, meta=meta,
        )
        torch.testing.assert_close(row, torch.tensor([1., -1.]) / 2**0.5)


if __name__ == "__main__":
    unittest.main()
