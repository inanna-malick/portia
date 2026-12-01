//! Finite quotient of the reference layout and postscript counters. Counts
//! saturate once all remaining suffixes have the same lower-bound verdict.
use super::{invalid, OUTPUT_BITS};
use crate::automaton::{
    CompiledMealyTables, ConstraintSpec, CounterIndex, DynamicLaneConstraints,
    BASE_LAYOUT_COUNTERS, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER, LATCH_BAN_COMMAS,
    LATCH_POSTSCRIPT_PPS, LATCH_REQUIRE_POSTSCRIPT, NUM_AUX_COUNTERS, NUM_LAYOUT_COUNTERS,
    TOK_BIT_EMOJI_OR_SUPERSCRIPT, TOK_BIT_IS_STOP,
};
use crate::TensorVmError;

pub(super) const POSTSCRIPT: u8 = 8;
pub(super) const PPS: u8 = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LayoutState {
    layout: usize,
    aux: usize,
    words: i32,
    sentences: i32,
    postscripts: i32,
    ps: i32,
    pps: i32,
}
impl LayoutState {
    pub fn step(
        &mut self,
        t: &CompiledMealyTables,
        cfg: &ConstraintSpec,
        flags: u8,
        minima: [i32; 2],
        l_class: usize,
        a_class: usize,
    ) {
        let words = cfg.min_words_before_stop.unwrap_or(0).max(minima[0]);
        let sentences = cfg.min_sentences_before_stop.unwrap_or(0).max(minima[1]);
        let need_ps = flags & POSTSCRIPT != 0 && self.postscript_hits(flags) == 0;
        if self.words >= words && self.sentences >= sentences && !need_ps {
            self.layout = 0;
            self.aux = 0;
            return;
        }
        let l = self.layout * t.num_layout_classes + l_class;
        let ldelta = |i: CounterIndex| t.layout_deltas[l * BASE_LAYOUT_COUNTERS + i.idx()];
        self.words = (self.words + ldelta(CounterIndex::Words)).min(words);
        self.sentences = (self.sentences + ldelta(CounterIndex::Sentences)).min(sentences);
        self.layout = t.layout_next_state[l] as usize;
        if need_ps {
            self.postscripts = (self.postscripts + ldelta(CounterIndex::Postscripts)).min(1);
            let a = self.aux * t.num_aux_classes + a_class;
            self.ps = (self.ps + t.aux_deltas[a * NUM_AUX_COUNTERS]).min(1);
            self.pps = (self.pps + t.aux_deltas[a * NUM_AUX_COUNTERS + 1]).min(1);
            self.aux = t.aux_next_state[a] as usize;
        } else {
            self.aux = 0;
        }
    }
    fn postscript_hits(&self, flags: u8) -> i32 {
        if flags & PPS != 0 {
            self.pps
        } else {
            self.ps + self.pps + self.postscripts
        }
    }
    fn reference_state(
        self,
        flags: u8,
        minima: [i32; 2],
    ) -> ([i32; NUM_LAYOUT_COUNTERS], DynamicLaneConstraints) {
        let mut counts = [0; NUM_LAYOUT_COUNTERS];
        for (i, v) in [
            (CounterIndex::Words, self.words),
            (CounterIndex::Sentences, self.sentences),
            (CounterIndex::Postscripts, self.postscripts),
            (CounterIndex::PsCount, self.ps),
            (CounterIndex::PpsCount, self.pps),
        ] {
            counts[i.idx()] = v;
        }
        let mut latch_flags = 0;
        for (bit, flag) in [
            (1, LATCH_BAN_COMMAS),
            (2, LATCH_BAN_ASCII_UPPER),
            (4, LATCH_BAN_ASCII_LOWER),
            (POSTSCRIPT, LATCH_REQUIRE_POSTSCRIPT),
            (PPS, LATCH_POSTSCRIPT_PPS),
        ] {
            if flags & bit != 0 {
                latch_flags |= flag;
            }
        }
        let dyn_c = DynamicLaneConstraints {
            aux_state: self.aux as i32,
            dyn_min_words: minima[0],
            dyn_min_sentences: minima[1],
            latch_flags,
            ..Default::default()
        };
        (counts, dyn_c)
    }

    pub fn rescue(
        self,
        t: &CompiledMealyTables,
        cfg: &ConstraintSpec,
        flags: u8,
        minima: [i32; 2],
    ) -> Option<usize> {
        let (counts, dyn_c) = self.reference_state(flags, minima);
        usize::try_from(t.evaluate_lane_eos_rescue_row(
            self.layout as i32,
            &counts,
            &[],
            cfg,
            &dyn_c,
        ))
        .ok()
    }

    pub fn mask(
        self,
        t: &CompiledMealyTables,
        cfg: &ConstraintSpec,
        flags: u8,
        minima: [i32; 2],
    ) -> Result<u8, TensorVmError> {
        let mut out = (flags & 7) | u8::from(cfg.ban_commas);
        if minima == [0, 0]
            && flags & POSTSCRIPT == 0
            && cfg.min_words_before_stop.is_none()
            && cfg.min_sentences_before_stop.is_none()
        {
            return Ok(out);
        }
        let (counts, dyn_c) = self.reference_state(flags, minima);
        let allowed = t.evaluate_lane_constraint_mask_with_latches(
            self.layout as i32,
            &counts,
            &[],
            cfg,
            &dyn_c,
        );
        let deny = |b: i32, mask: u8| {
            OUTPUT_BITS
                .iter()
                .enumerate()
                .any(|(i, &set)| mask & (1 << i) != 0 && b & set != 0)
        };
        if allowed.iter().zip(&t.tok_constraint_bits).any(|(&ok, &b)| {
            !ok && !deny(b, out) && b & (TOK_BIT_IS_STOP | TOK_BIT_EMOJI_OR_SUPERSCRIPT) != 0
        }) {
            out |= 8;
        }
        if allowed
            .iter()
            .zip(&t.tok_constraint_bits)
            .any(|(&ok, &b)| ok == deny(b, out))
        {
            return Err(invalid(
                "native vocabulary diodes cannot represent this reference layout-state mask",
            ));
        }
        Ok(out)
    }
}
