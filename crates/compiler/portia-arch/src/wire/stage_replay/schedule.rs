//! Causal execution order shared by layer-indexed and visit-indexed stage drivers.
use crate::error::V2CompilerError;
use std::collections::BTreeSet;

pub struct PhysicalStageBatch<T> {
    pub stages: T,
    pub predecessors: BTreeSet<usize>,
    pub receivers: BTreeSet<usize>,
}

/// Validate the complete order before opening a checkpoint, then fit each atomic
/// receiver batch only after its physical predecessors have been installed.
pub struct CausalFitSchedule<T>(Vec<PhysicalStageBatch<T>>);
impl<T> CausalFitSchedule<T> {
    pub fn new(batches: Vec<PhysicalStageBatch<T>>) -> Result<Self, V2CompilerError> {
        let mut available = BTreeSet::new();
        for batch in &batches {
            if batch.receivers.is_empty()
                || !batch.predecessors.is_subset(&available)
                || !batch.receivers.is_disjoint(&available)
            {
                return Err(V2CompilerError::WireIntegrity(
                    "repeated receiver, empty batch or forward dependency in causal stage schedule"
                        .into(),
                ));
            }
            available.extend(&batch.receivers);
        }
        Ok(Self(batches))
    }
    pub fn execute<E>(
        self,
        mut fit: impl FnMut(usize, T, &BTreeSet<usize>, &BTreeSet<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        for (ordinal, batch) in self.0.into_iter().enumerate() {
            fit(ordinal, batch.stages, &batch.predecessors, &batch.receivers)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(receiver: usize, predecessors: &[usize]) -> PhysicalStageBatch<usize> {
        PhysicalStageBatch {
            stages: receiver,
            predecessors: predecessors.iter().copied().collect(),
            receivers: BTreeSet::from([receiver]),
        }
    }

    #[test]
    fn validate_all_physical_dependencies_before_running_the_first_stage() {
        assert!(CausalFitSchedule::new(vec![stage(1, &[]), stage(2, &[3])]).is_err());
        assert!(CausalFitSchedule::new(vec![stage(1, &[]), stage(1, &[1])]).is_err());
        let mut trace = vec![];
        CausalFitSchedule::new(vec![stage(3, &[]), stage(8, &[3])])
            .unwrap()
            .execute(|ordinal, key, predecessors, receivers| {
                trace.push((ordinal, key, predecessors.clone(), receivers.clone()));
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(
            trace,
            vec![
                (0, 3, BTreeSet::new(), BTreeSet::from([3])),
                (1, 8, BTreeSet::from([3]), BTreeSet::from([8]))
            ]
        );
    }
}
