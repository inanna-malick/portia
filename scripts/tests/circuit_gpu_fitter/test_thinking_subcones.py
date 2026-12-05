"""Deterministic CPU checks for the 3-sub-cone `<think>` circularity classifier."""

import math
from pathlib import Path
import sys
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.sql_organs import thinking_subcones as subcones  # noqa: E402


def _arm(axis, scale=1.0):
    return [scale * value for value in axis]


X_AXIS, Y_AXIS = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]


class ThinkingSubconeTest(unittest.TestCase):
    def test_subcone_names_match_the_rust_enum(self):
        self.assertEqual(
            subcones.THINKING_SUBCONES,
            ("uninspected_speculation_to_scout", "fresh_evidence_hands_off",
             "post_settlement_circular_handoff"),
        )
        self.assertTrue(subcones.requires_active_steering(subcones.UNINSPECTED_SPECULATION_TO_SCOUT))
        self.assertTrue(subcones.requires_active_steering(subcones.POST_SETTLEMENT_CIRCULAR_HANDOFF))
        self.assertFalse(subcones.requires_active_steering(subcones.FRESH_EVIDENCE_HANDS_OFF))
        with self.assertRaises(ValueError):
            subcones.requires_active_steering("unspecified")

    def test_control_first_pass_verification_holds_fresh_evidence(self):
        for visibility in ("evidence_observed", "structure_disclosed"):
            with self.subTest(visibility=visibility):
                self.assertEqual(
                    subcones.classify_thinking_subcone_step(
                        visibility=visibility, wait_occurrence=0, has_speculative_identifier=False,
                        self_similarity_cos=None,
                    ),
                    subcones.FRESH_EVIDENCE_HANDS_OFF,
                )
        # A first wait before settlement stays a zero-gain fold when the state is inspected.
        self.assertEqual(subcones.classify_thinking_subcone_step(
            visibility="evidence_observed", wait_occurrence=1, has_speculative_identifier=False,
            self_similarity_cos=0.995), subcones.FRESH_EVIDENCE_HANDS_OFF)

    def test_witness_uninspected_schema_speculation_steers_to_scout(self):
        self.assertEqual(
            subcones.classify_thinking_subcone_step(
                visibility="uninspected", wait_occurrence=0, has_speculative_identifier=True,
                self_similarity_cos=None,
            ),
            subcones.UNINSPECTED_SPECULATION_TO_SCOUT,
        )
        self.assertEqual(
            subcones.classify_thinking_subcone_step(
                visibility="uninspected", wait_occurrence=1, has_speculative_identifier=False,
                self_similarity_cos=None,
            ),
            subcones.UNINSPECTED_SPECULATION_TO_SCOUT,
        )

    def test_witness_second_wait_with_circular_delta_hands_off(self):
        settled = dict(visibility="evidence_observed", wait_occurrence=2,
                       has_speculative_identifier=False)
        self.assertEqual(
            subcones.classify_thinking_subcone_step(self_similarity_cos=0.90, **settled),
            subcones.POST_SETTLEMENT_CIRCULAR_HANDOFF,
        )
        self.assertEqual(
            subcones.classify_thinking_subcone_step(self_similarity_cos=0.977, **settled),
            subcones.POST_SETTLEMENT_CIRCULAR_HANDOFF,
        )
        self.assertEqual(
            subcones.classify_thinking_subcone_step(self_similarity_cos=0.899, **settled),
            subcones.FRESH_EVIDENCE_HANDS_OFF,
        )
        self.assertEqual(
            subcones.classify_thinking_subcone_step(self_similarity_cos=None, **settled),
            subcones.FRESH_EVIDENCE_HANDS_OFF,
        )
        # One wait is not yet a settled rehash, however circular the deltas look.
        self.assertEqual(
            subcones.classify_thinking_subcone_step(
                visibility="evidence_observed", wait_occurrence=1, has_speculative_identifier=False,
                self_similarity_cos=0.99,
            ),
            subcones.FRESH_EVIDENCE_HANDS_OFF,
        )
        self.assertEqual(subcones.classify_thinking_subcone_step(
            self_similarity_cos=0.93, circular_cos_threshold=0.95, **settled),
            subcones.FRESH_EVIDENCE_HANDS_OFF)

    def test_cosine_delta_self_similarity_scores_the_lookback_stride(self):
        deltas = [X_AXIS, Y_AXIS, _arm(X_AXIS, 4.0), _arm(Y_AXIS, 2.0)]
        scores = subcones.cosine_delta_self_similarity(deltas, lookback=2)
        self.assertEqual(scores[:2], [None, None])
        self.assertEqual(len(scores), 4)
        self.assertAlmostEqual(scores[2], 1.0)
        self.assertAlmostEqual(scores[3], 1.0)
        opposed = subcones.cosine_delta_self_similarity([X_AXIS, [-1.0, 0.0, 0.0]], lookback=1)
        self.assertAlmostEqual(opposed[1], -1.0)
        self.assertEqual(subcones.cosine_delta_self_similarity([], lookback=1), [])
        with self.assertRaises(ValueError):
            subcones.cosine_delta_self_similarity([X_AXIS], lookback=0)

    def test_zero_norm_deltas_stay_finite_and_never_read_circular(self):
        zero = [0.0, 0.0, 0.0]
        scores = subcones.cosine_delta_self_similarity([zero, X_AXIS, zero, X_AXIS], lookback=1)
        self.assertEqual(scores[1:], [0.0, 0.0, 0.0])
        self.assertFalse(any(math.isnan(score) for score in scores[1:]))
        self.assertEqual(
            subcones.classify_thinking_subcone_step(
                visibility="evidence_observed", wait_occurrence=3, has_speculative_identifier=False,
                self_similarity_cos=scores[2],
            ),
            subcones.FRESH_EVIDENCE_HANDS_OFF,
        )

    def test_array_like_deltas_take_the_dense_reader(self):
        class Dense:
            def __init__(self, rows):
                self._rows = rows

            def tolist(self):
                return self._rows

        scores = subcones.cosine_delta_self_similarity(Dense([X_AXIS, _arm(X_AXIS, 3.0)]), lookback=1)
        self.assertAlmostEqual(scores[1], 1.0)

    def test_partition_reports_counts_and_observations(self):
        deltas = [X_AXIS, X_AXIS, Y_AXIS, _arm(Y_AXIS, 2.0)]
        steps = [
            dict(visibility="evidence_observed", wait_occurrence=0, has_speculative_identifier=False,
                 token_offset=0),
            dict(visibility="uninspected", wait_occurrence=1, has_speculative_identifier=True,
                 token_offset=7),
            dict(visibility="evidence_observed", wait_occurrence=2, has_speculative_identifier=False,
                 token_offset=11),
            dict(visibility="evidence_observed", wait_occurrence=2, has_speculative_identifier=False,
                 token_offset=13),
        ]
        partition = subcones.partition_thinking_trace_subcones(steps, deltas, lookback=1)
        self.assertEqual(
            partition["counts"],
            {subcones.UNINSPECTED_SPECULATION_TO_SCOUT: 1,
             subcones.FRESH_EVIDENCE_HANDS_OFF: 2,
             subcones.POST_SETTLEMENT_CIRCULAR_HANDOFF: 1},
        )
        self.assertEqual([observation["token_offset"] for observation in partition["observations"]],
                         [0, 7, 11, 13])
        self.assertEqual([observation["subcone"] for observation in partition["observations"]],
                         [subcones.FRESH_EVIDENCE_HANDS_OFF,
                          subcones.UNINSPECTED_SPECULATION_TO_SCOUT,
                          subcones.FRESH_EVIDENCE_HANDS_OFF,
                          subcones.POST_SETTLEMENT_CIRCULAR_HANDOFF])
        self.assertEqual(set(partition["observations"][0]),
                         {"subcone", "token_offset", "self_similarity_cos"})
        self.assertIsNone(partition["observations"][0]["self_similarity_cos"])
        self.assertEqual(partition["circular_offsets"], [13])
        self.assertEqual(list(subcones.iter_steering_offsets(partition)), [7, 13])

    def test_partition_without_deltas_cannot_report_circularity(self):
        steps = [dict(visibility="evidence_observed", wait_occurrence=2,
                      has_speculative_identifier=False)] * 2
        partition = subcones.partition_thinking_trace_subcones(steps)
        self.assertEqual(partition["circular_offsets"], [])
        self.assertEqual(partition["counts"][subcones.FRESH_EVIDENCE_HANDS_OFF], 2)
        with self.assertRaises(ValueError):
            subcones.partition_thinking_trace_subcones(steps, [X_AXIS])
