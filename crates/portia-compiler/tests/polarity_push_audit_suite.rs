//! Polarity-Conditioned Chordal Push Audit (`SignedTernaryFork` `+1 / 0 / -1`) invariant suite.
//!
//! The lowering-level push audit must credit every on-cursor row against the push *its polarity*
//! intends: `PlusOne` -> `+target_hat`, `MinusOne` -> `-target_hat`, `ZeroNeutral` -> the neutral
//! leg (when supplied) or orthogonal fork suppression (an `SO(d)` 2-frame has no neutral axis).

use portia_compiler::lowering::min_positive_chordal_push_cosine;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::swiglu::ternary::CursorPolarity;
use portia_compiler::wire::WireSlotEntryJson;

const D: usize = 8;

fn e0_target() -> Vec<f64> {
    let mut t = vec![0.0_f64; D];
    t[0] = 1.0;
    t
}

/// One gate slot whose realized `Δh` push is `+c·e0` (`c = SiLU(g)·u > 0`) on every row.
fn e0_push_entry() -> WireSlotEntryJson {
    let gate_up = vec![1.0_f32; D];
    WireSlotEntryJson {
        slot_lo: 0,
        slot_hi: 1,
        w_gate: vec![gate_up.clone()],
        w_up: vec![gate_up],
        w_down: (0..D)
            .map(|r| vec![if r == 0 { 1.0_f32 } else { 0.0 }])
            .collect(),
        ..Default::default()
    }
}

fn unit_rows(name: &'static str, n: usize) -> StateMatrix {
    StateMatrix::from_rows(name, &vec![vec![1.0_f64; D]; n]).unwrap()
}

#[test]
fn same_realized_push_passes_fork_and_fails_the_inverted_inline_mapping() {
    let (entry, target, rows) = (e0_push_entry(), e0_target(), unit_rows("ternary", 2));
    // The `-1` row is measured against `-t`, so this `+t` push is a *wrong* inline push.
    let signed = [CursorPolarity::PlusOne, CursorPolarity::MinusOne];
    assert!(min_positive_chordal_push_cosine(&entry, &signed, &rows, &target, None) < -0.99);
    let fork_only = [CursorPolarity::PlusOne, CursorPolarity::PlusOne];
    assert!(min_positive_chordal_push_cosine(&entry, &fork_only, &rows, &target, None) > 0.99);
    // A `-1` push (`-c·e0`) with `-1` labels is the same measurement with the opposite sign.
    let mut inline_entry = e0_push_entry();
    inline_entry.w_down = (0..D)
        .map(|r| vec![if r == 0 { -1.0_f32 } else { 0.0 }])
        .collect();
    let inline = [CursorPolarity::MinusOne, CursorPolarity::MinusOne];
    assert!(min_positive_chordal_push_cosine(&entry, &[CursorPolarity::MinusOne; 2], &rows, &target, None) < -0.99);
    assert!(min_positive_chordal_push_cosine(&inline_entry, &inline, &rows, &target, None) > 0.99);
}

#[test]
fn unlabelled_polarity_vector_is_never_credited() {
    let (entry, target, one) = (e0_push_entry(), e0_target(), unit_rows("ask", 1));
    let signed = [CursorPolarity::PlusOne, CursorPolarity::MinusOne];
    // Two labels for one row would silently shift every polarity: credit nothing.
    assert_eq!(
        min_positive_chordal_push_cosine(&entry, &signed, &one, &target, None),
        0.0
    );
}

#[test]
fn neutral_row_is_scored_by_fork_suppression_and_rejects_a_fully_forked_push() {
    let (entry, target, one) = (e0_push_entry(), e0_target(), unit_rows("ask", 1));
    let ask = [CursorPolarity::ZeroNeutral];
    // The realized push is parallel to `+target_hat`: an `ASK` row that has become a `FORK`, so
    // `1 - |cos| = 0` fails the `>= 0.5` push gate instead of being credited as neutral.
    let suppressed = min_positive_chordal_push_cosine(&entry, &ask, &one, &target, None);
    assert!(suppressed < 1e-9, "forked ASK row credited: {suppressed}");
    // Supplying the neutral leg re-scores the row against that leg instead.
    let along_neutral =
        min_positive_chordal_push_cosine(&entry, &ask, &one, &target, Some(&target));
    assert!(along_neutral > 0.99, "neutral leg ignored: {along_neutral}");
    // Zero-norm and wrong-arity neutral legs are ignored, never credited.
    for bad in [vec![0.0_f64; D], vec![1.0_f64; 3]] {
        assert_eq!(
            min_positive_chordal_push_cosine(&entry, &ask, &one, &target, Some(&bad)),
            suppressed
        );
    }
}

#[test]
fn orthogonal_neutral_push_is_fully_credited_without_a_neutral_leg() {
    // Row `x = e1`, all-ones gate/up, `w_down = e1`: the push is `0.731·e1`, orthogonal to
    // `target_hat = e0`, i.e. exactly the neutral leg the `ASK` row is supposed to keep.
    let mut ask_x = vec![0.0_f64; D];
    ask_x[1] = 1.0;
    let gate_up = vec![1.0_f32; D];
    let orth = WireSlotEntryJson {
        slot_lo: 0,
        slot_hi: 1,
        w_gate: vec![gate_up.clone()],
        w_up: vec![gate_up],
        w_down: (0..D)
            .map(|r| vec![if r == 1 { 1.0_f32 } else { 0.0 }])
            .collect(),
        ..Default::default()
    };
    let rows = StateMatrix::from_rows("ask_orth", &[ask_x]).unwrap();
    let target = e0_target();
    let credited =
        min_positive_chordal_push_cosine(&orth, &[CursorPolarity::ZeroNeutral], &rows, &target, None);
    assert!(credited > 0.99, "orthogonal neutral push not credited: {credited}");
    // The same orthogonal leg is *not* an acceptable `+1` fork push.
    let pos = [CursorPolarity::PlusOne];
    assert!(min_positive_chordal_push_cosine(&orth, &pos, &rows, &target, None) < 0.01);
}

#[test]
fn zero_push_row_satisfies_neutral_intent_but_never_an_active_leg() {
    // `x ⟂ w_gate` gives `SiLU(0)·0 = 0`: the row writes nothing at all.
    let mut x_row = vec![0.0_f64; D];
    x_row[5] = 1.0;
    let mut gate = vec![0.0_f32; D];
    gate[6] = 1.0;
    let entry = WireSlotEntryJson {
        slot_lo: 0,
        slot_hi: 1,
        w_gate: vec![gate.clone()],
        w_up: vec![gate],
        w_down: (0..D)
            .map(|r| vec![if r == 0 { 1.0_f32 } else { 0.0 }])
            .collect(),
        ..Default::default()
    };
    let rows = StateMatrix::from_rows("silent", &[x_row]).unwrap();
    let target = e0_target();
    let neutral = [CursorPolarity::ZeroNeutral];
    assert_eq!(
        min_positive_chordal_push_cosine(&entry, &neutral, &rows, &target, None),
        1.0
    );
    for pol in [CursorPolarity::PlusOne, CursorPolarity::MinusOne] {
        assert_eq!(
            min_positive_chordal_push_cosine(&entry, &[pol], &rows, &target, None),
            0.0
        );
    }
}
