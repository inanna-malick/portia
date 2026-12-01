//! Match each numerical label to the physical hook and exact prefix of its declared slot.
use super::*;
use crate::lowering::{
    PinCapturePort, ReceiverInput, StageEvidenceArchive, StagedFitRows, StagedNativeRow,
};
use portia_arch::ir_id::ClipboardSlotId;

pub(super) struct BoundSlot<'a> {
    pub slot: ClipboardSlotId,
    pub archive: &'a StageEvidenceArchive,
    pub staged: &'a StagedFitRows,
    pub rows: &'a [EvidenceRow],
    pub history_indices: Option<&'a [usize]>,
}

impl BoundSlot<'_> {
    pub(super) fn verify(
        &self,
        x: &[&[f64]],
        y: &[&[f64]],
        twins: &[i64],
        readout: &[f64],
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        let mut captures = BTreeMap::<usize, (&[f64], BTreeSet<PinCapturePort>)>::new();
        let mut residuals = None;
        for (key, rows) in &self.staged.native {
            let ReceiverInput::Pin(pin) = key else {
                continue;
            };
            match pin.port {
                PinCapturePort::Readout(s) if s == self.slot => {
                    residuals = Some(rows);
                    continue;
                }
                PinCapturePort::SpanClose => (),
                PinCapturePort::Latch(s)
                | PinCapturePort::Discharge(s)
                | PinCapturePort::Read(s)
                    if s == self.slot => {}
                _ => continue,
            }
            for r in rows {
                let (value, ports) = captures
                    .entry(r.history_index)
                    .or_insert_with(|| (&r.values, BTreeSet::new()));
                ensure!(**value==r.values && ports.insert(pin.port),"duplicate or inconsistent native-input measurement at the same semantic history");
            }
        }
        let mut used = BTreeSet::new();
        let mut folded_cursors = BTreeMap::new();
        let mut events = BTreeMap::<EvidenceFold, BTreeSet<PinCapturePort>>::new();
        let mut roots = BTreeMap::new();
        let mut fit = vec![];
        let mut guard = vec![];
        for e in self.rows {
            let i = e.row;
            ensure!(
                i < x.len(),
                "semantic supervision exceeds native receiver rows"
            );
            let mut matched = captures.iter().filter(|(id, (value, _))| {
                let h = &self.archive.histories[**id];
                self.history_indices.is_none_or(|ids| ids.get(i)==Some(*id))
                    && h.fold == e.fold
                    && h.pack == e.pack
                    && h.world_id == e.world_id
                    && h.role == e.role
                    && *value == x[i]
            });
            let (&id,(_,ports))=matched.next().context("semantic control row differs from its physical role, history or post-input-RMSNorm activation")?;
            ensure!(
                matched.next().is_none() && used.insert(id),
                "ambiguous or repeated semantic control cursor"
            );
            ensure!(
                folded_cursors
                    .insert(&self.archive.histories[id].spans, e.fold)
                    .is_none_or(|prior| prior == e.fold),
                "the same physical semantic control prefix appears in fit and holdout"
            );
            let positive = e.role == EvidenceRole::Positive;
            let set = positive && ports.contains(&PinCapturePort::Latch(self.slot));
            let clear = positive
                && (ports.contains(&PinCapturePort::Discharge(self.slot))
                    || ports.contains(&PinCapturePort::SpanClose));
            let read = positive && ports.contains(&PinCapturePort::Read(self.slot));
            ensure!(
                !(set && clear),
                "clipboard latch and clear share one asserted cursor"
            );
            let expected = [
                if set || clear { 1. } else { -1. },
                if set {
                    1.
                } else if clear {
                    -1.
                } else {
                    0.
                },
                if read { 1. } else { -1. },
                1.,
            ];
            ensure!(
                y[i] == expected,
                "native write/latch/read/rail targets differ from their physical declared port"
            );
            if positive {
                events.entry(e.fold).or_default().extend(ports);
            }
            ensure!(
                roots
                    .insert(twins[i], (&e.pack, &e.world_id, e.fold))
                    .is_none_or(|p| p == (&e.pack, &e.world_id, e.fold)),
                "semantic twin arms belong to different physical worlds or folds"
            );
            match e.fold {
                EvidenceFold::Fit => fit.push(i),
                EvidenceFold::Guard => guard.push(i),
            }
        }
        let ports = BTreeSet::from([
            PinCapturePort::SpanClose,
            PinCapturePort::Latch(self.slot),
            PinCapturePort::Discharge(self.slot),
            PinCapturePort::Read(self.slot),
        ]);
        for fold in [
            Some(EvidenceFold::Fit),
            (!guard.is_empty()).then_some(EvidenceFold::Guard),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                events.get(&fold) == Some(&ports),
                "native clipboard fold lacks a declared positive event"
            );
        }
        self.readout(
            residuals.context("missing residual-after-attention readout")?,
            readout,
            !guard.is_empty(),
        )?;
        Ok((fit, guard))
    }

    fn readout(&self, rows: &[StagedNativeRow], direction: &[f64], held_out: bool) -> Result<()> {
        let n = direction.len();
        let mut seen = BTreeSet::new();
        let mut terms = BTreeMap::<(EvidenceFold, bool), (Vec<f64>, usize)>::new();
        for row in rows {
            ensure!(
                row.values.len() == n && seen.insert(row.history_index),
                "invalid semantic readout cursor or width"
            );
            let h = &self.archive.histories[row.history_index];
            ensure!(
                self.rows
                    .iter()
                    .any(|r| r.pack == h.pack && r.world_id == h.world_id && r.fold == h.fold),
                "semantic readout row outside the slot's declared physical worlds"
            );
            if h.role == EvidenceRole::Background {
                continue;
            }
            let (sum, count) = terms
                .entry((h.fold, h.role == EvidenceRole::Positive))
                .or_insert_with(|| (vec![0.; n], 0));
            for (s, &x) in sum.iter_mut().zip(&row.values) {
                *s += x;
            }
            *count += 1;
        }
        for fold in [
            Some(EvidenceFold::Fit),
            held_out.then_some(EvidenceFold::Guard),
        ]
        .into_iter()
        .flatten()
        {
            let (on, np) = terms
                .get(&(fold, true))
                .context("missing positive residual readout")?;
            let (off, nn) = terms
                .get(&(fold, false))
                .context("missing negative residual readout")?;
            let delta: Vec<_> = on
                .iter()
                .zip(off)
                .map(|(a, b)| a / (*np as f64) - b / (*nn as f64))
                .collect();
            let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
            ensure!(
                norm.is_finite() && norm > 0.,
                "empty signed physical readout contrast"
            );
            if fold == EvidenceFold::Fit {
                ensure!(
                    delta
                        .iter()
                        .zip(direction)
                        .all(|(x, v)| (x / norm - v).abs() <= 1e-5),
                    "published semantic readout differs from the normalized fit residual contrast"
                );
            } else {
                ensure!(
                    delta.iter().zip(direction).map(|(x, v)| x * v).sum::<f64>() > 0.,
                    "semantic readout reverses on held-out physical residuals"
                );
            }
        }
        Ok(())
    }
}
