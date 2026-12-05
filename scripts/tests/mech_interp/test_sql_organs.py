"""CPU-only SQL wire, observation-trailer, Result-fork contract, and payload-shadow tests."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan
import torch
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from portia_schemas.sql_modes import MODE_TOKEN_IDS_QWEN35, mode_token_piece
from mech_interp.sql_organs import diagnostics_and_rails as rails
from tests.mech_interp.fixtures import wire


def fixture_tokenizer(*, postthink_tokens=False):
    pieces = dict(enumerate(['[UNK]', 'RETURN', ' rows', ' empty', '\n', 'OK', 'Summary', ':', ' OK']))
    pieces.update({60: ']', **{tid: mode_token_piece(mode) for mode, tid in MODE_TOKEN_IDS_QWEN35.items()}})
    if postthink_tokens:
        pieces.update({248068: '<think>', 271: '\n\n', 248069: '</think>'})
    vocab = {pieces.get(index, f'~unused{index}~'): index for index in range(max(pieces) + 1)}
    for piece in map(chr, range(32, 127)):
        if piece not in vocab:
            vocab[piece] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token='[UNK]'))
    tokenizer.add_tokens(list(pieces.values()))
    tokenizer.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]')


class WireTests(unittest.TestCase):
    def test_non_read_replies_can_quote_sqlstate_without_claiming_aggregate_evidence(self):
        from hashlib import sha256
        from mech_interp.sql_organs.operational_replay import _verify_observation
        from mech_interp.sql_organs.wire_templates import NULL_ELIMINATION_WARNING, OBS_CLOSE, OBS_OPEN

        for mode, kind, first in [
            ("Ask", "ask", "CLARIFIED: This is the diagnostic I saw:"),
            ("Ask", "ask", "NUDGED: The log ends with this line:"),
            ("Read", "error", "ERROR: Database reported:"),
            ("Write", "rollback", "WRITE 0 (REJECTED_WITH_FEEDBACK): Please check:"),
        ]:
            with self.subTest(first=first):
                wire_txt = OBS_OPEN + first + "\n" + NULL_ELIMINATION_WARNING + OBS_CLOSE
                receipt = dict(kind=kind, rows_affected=0, visible_rows=0, complete=kind != "error",
                               operation=None, read_completeness=None, wire_sha256=sha256(wire_txt.encode()).hexdigest())
                _verify_observation(wire_txt, receipt, source_mode=mode)
                with self.assertRaisesRegex(ValueError, "SQLSTATE"):
                    _verify_observation(wire_txt, dict(receipt, null_elimination="eliminated"), source_mode=mode)
                if kind == "ask":
                    with self.assertRaisesRegex(ValueError, "preceding worker action"):
                        _verify_observation(wire_txt, receipt, source_mode="Read")

    def test_null_elimination_receipt_survives_other_read_trailers(self):
        from hashlib import sha256
        from mech_interp.sql_organs.operational_replay import _verify_observation
        from mech_interp.sql_organs.wire_templates import (
            OBS_OPEN, OBS_CLOSE, NULL_ELIMINATION_WARNING, psql_read_count, sql_read_lines,
        )

        table = "\n".join((f'"{NULL_ELIMINATION_WARNING}"', "---", f"'{NULL_ELIMINATION_WARNING}'", "(1 row)"))
        body = (f"-- repeated unchanged read (1 rows)\n{table}\n{NULL_ELIMINATION_WARNING}\n"
                "-- session_tx: committed UPDATE t (1 row(s) affected)\n"
                "-- session_access: READ_ONLY (writes disabled)")
        packet = OBS_OPEN + body + OBS_CLOSE
        receipt = dict(kind="read", visible_rows=1, rows_affected=1, complete=True,
                       read_completeness=dict(status="complete_rows", count=1),
                       null_elimination="eliminated", wire_sha256=sha256(packet.encode()).hexdigest())
        _verify_observation(packet, receipt)
        lines, eliminated = sql_read_lines(body)
        self.assertTrue(eliminated)
        self.assertEqual(psql_read_count(lines), (1, 1, False))
        self.assertFalse(sql_read_lines(table)[1])
        self.assertIsNone(psql_read_count(sql_read_lines(body.replace(
            NULL_ELIMINATION_WARNING + "\n-- session_tx", NULL_ELIMINATION_WARNING + "\n"
            + NULL_ELIMINATION_WARNING + "\n-- session_tx"))[0]))
        with self.assertRaisesRegex(ValueError, "SQLSTATE"):
            _verify_observation(packet, dict(receipt, null_elimination="no_null_seen"))

    def test_psql_read_count_zero_of_one_truncated_footer_parity(self):
        from mech_interp.sql_organs.wire_templates import psql_read_count

        self.assertEqual(
            psql_read_count(["-- (showing 0 of 1 rows, truncated)"]),
            (0, 1, True),
        )
        self.assertIsNone(psql_read_count(["-- (showing 0 of 1 row, truncated)"]))
        self.assertEqual(
            psql_read_count([" id ", "----", "(showing 0 of 1 rows, truncated)"]),
            (0, 1, True),
        )
        self.assertIsNone(
            psql_read_count([" id ", "----", "(showing 0 of 1 row, truncated)"])
        )
        self.assertEqual(
            psql_read_count([" id ", "----", " 1 ", "(showing 1 row, truncated)"]),
            (1, None, True),
        )
        self.assertIsNone(
            psql_read_count([" id ", "----", " 1 ", "(showing 1 rows, truncated)"])
        )

    def test_warm_shadow_result_framing_and_single_token_forks(self):
        from tests.mech_interp.test_operational_replay import ByteTokenizer, captured_forks, observation_capture
        from mech_interp.sql_organs.operational_replay import load_operational_tapes

        class CpuProbe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.inputs = []

            def forward(self, input_ids, past_key_values, **kwargs):
                seen = tuple(past_key_values or ()) + tuple(input_ids[0].tolist())
                self.inputs.append(seen)
                return SimpleNamespace(past_key_values=seen, logits=torch.arange(259).reshape(1, 1, -1))

        for post in (False, True):
            model = CpuProbe()
            tokenizer = ByteTokenizer()
            meta = captured_forks(post, extra_refusal=True)
            raw = meta['operational_tape']
            warm = next(d for d in meta['oracle_decisions'] if d['entry'] == 'warm')
            observed = observation_capture(post)['operational_tape']
            raw['spans'].append(observed['spans'][-1])
            raw['prefixes'].append(dict(parent=warm['tape']['history'], span=len(raw['spans']) - 1,
                                        observation=observed['prefixes'][-1]['observation']))
            warm['tape']['history'] = len(raw['prefixes']) - 1
            tapes = load_operational_tapes(meta, tokenizer)
            fork = dict(fork_token_offset=1, promote_token_id=257, suppress_token_ids=[258], return_prefix_token_ids=[256])
            refusal = dict(name='payload_abstain_refusal_step0', promote_token_id=7, suppress_token_ids=[6])
            meta['lowered_circuit_plan'] = as_sql_plan(dict(ribbon_bridge={}, shared_induction_ledges=[refusal]))
            from mech_interp.workbench import probe_result_and_abstain_cursor_shadowing
            with (patch.object(rails, 'CartridgeBankMounter'),
                  patch('mech_interp.sql_organs.wire_templates.result_contract', return_value=fork),
                  patch('mech_interp.workbench.probe_gqa_source_span_competition') as dla):
                report = probe_result_and_abstain_cursor_shadowing(model, tokenizer, {}, capture_meta=meta)
            for tape in tapes:
                stop = tape.body_start if tape.decision['expected_mode'] == 'Abstain' else tape.cursor('result_fork')
                self.assertIn(tape.ids[:stop], model.inputs)
            warm_tape = next(t for t in tapes if t.decision['entry'] == 'warm')
            obs_span = warm_tape.spans[max(warm_tape.observations)]
            self.assertEqual(dla.call_args.kwargs['source_token_ranges'], dict(tool_observation=(obs_span.start, obs_span.stop)))
            self.assertEqual(dla.call_args.kwargs['input_ids_override'], list(warm_tape.ids[:warm_tape.cursor('result_fork')]))
            self.assertEqual(report['abstain_margins_by_starter']['84']['base'], 84 - 6)
            self.assertEqual(report['abstain_margins_by_starter']['69']['cartridge'], 69 - 6)
            self.assertEqual(report['abstain_pos0_margins']['base'], 69 - 6)
            self.assertEqual(set(report['sources']), {'Result/warm', 'Result/cold', 'Abstain/84', 'Abstain/69'})

    def test_result_contract_validates_shared_prefix_and_fork_offsets(self):
        tokenizer = fixture_tokenizer()
        rows, empty = (tokenizer.encode(f'RETURN {branch}\nOK', add_special_tokens=False) for branch in ('rows', 'empty'))
        span = len(rows)
        fork = dict(promote_token_id=rows[1], suppress_token_ids=[empty[1]], fork_token_offset=1, min_span_tokens=span)
        resolved = wire.result_contract({'payload_diodes': {'result_array_open_diode': fork}}, tokenizer)
        self.assertEqual(resolved['return_prefix_token_ids'], rows[:1])
        for change in (dict(fork_token_offset=2), dict(min_span_tokens=2), dict(promote_token_id=0),
                       dict(fork_token_offset=True), dict(min_span_tokens=float(span)),
                       dict(promote_token_id=float(rows[1])), dict(suppress_token_ids=[float(empty[1])])):
            with self.assertRaises(ValueError):
                wire.result_contract({'payload_diodes': {'result_array_open_diode': fork | change}}, tokenizer)

    def test_module_help_from_repository_scripts(self):
        env = dict(os.environ, PYTHONPATH=str(SCRIPTS))
        env.pop('PORTIA_SCRIPTS', None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-m', 'mech_interp.circuit_gpu_fitter', '--help'],
                                    cwd=directory, env=env, capture_output=True, text=True, check=True)
        for option in ('--request', '--response', '--device', '--checkpoint'):
            self.assertIn(option, result.stdout)


if __name__ == '__main__':
    unittest.main()
