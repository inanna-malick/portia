//! Script the Post relay at the same sample/consume boundary as a checkpoint worker.
use std::collections::VecDeque;

use portia_core::{
    bpe::{TOKEN_CLOSE_BRACKET, TOKEN_NEWLINE, TOKEN_THINK_CLOSE},
    relay::{BankResolutionPolicy, RelayPhase},
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
};
use portia_nursery::procedural_sql::ScenarioBranchTree;
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, PrefillOutcome, Result, RuntimeProvenance,
    SampledTokenOutcome, WorkerTransport,
};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum TransportFault {
    None,
    AncestorSample,
    TargetRestore,
}

pub(super) struct ScriptedWorker {
    tokens: VecDeque<(RelayPhase, u32, String)>,
    slots: std::collections::BTreeSet<String>,
    pub(super) fault: TransportFault,
}

impl ScriptedWorker {
    pub fn lineage(
        tree: &ScenarioBranchTree,
        target: usize,
        fail_target: bool,
    ) -> anyhow::Result<Self> {
        let mut worker = Self {
            tokens: VecDeque::new(),
            slots: std::collections::BTreeSet::from(["default".to_owned()]),
            fault: TransportFault::None,
        };
        let lineage = tree.lineage_to(target)?;
        let opening = lineage[0];
        for node in lineage {
            for step in &node.reference_steps {
                // On the failing arm, answer the previous ticket. Both the query and the
                // resulting rows are genuine SQL evidence, but for a different commission.
                let payload = if fail_target
                    && node.node_id() == target
                    && matches!(step.mode, Mode::Read | Mode::Result)
                {
                    &opening
                        .reference_steps
                        .iter()
                        .rev()
                        .find(|turn| turn.mode == step.mode)
                        .expect("opening queried the database and returned its result")
                        .payload
                } else {
                    &step.payload
                };
                worker.push_turn(step.mode, &step.grounded_plan_line(), payload);
            }
        }
        Ok(worker)
    }

    fn push_turn(&mut self, mode: Mode, plan: &str, payload: &str) {
        use RelayPhase::{ModeLabel, PayloadBody, PlanBody};
        let label = format!(" {}", mode.as_str());
        self.tokens.extend([
            (ModeLabel, 3000, label),
            (ModeLabel, TOKEN_CLOSE_BRACKET, "]".into()),
            (PlanBody, 3500, format!(" {plan}")),
            (PlanBody, TOKEN_NEWLINE, "\n".into()),
            (PayloadBody, 4001, payload.to_owned()),
            (PayloadBody, TOKEN_NEWLINE, "\n".into()),
            (PayloadBody, 5001, mode.route_tag().close_tag().into()),
        ]);
    }
}

impl WorkerTransport for ScriptedWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::UnpatchedBaseTrunk
    }

    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance {
            requested_model: super::MODEL.into(),
            ..Default::default()
        }
    }

    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }

    fn clone_kv_slot(&mut self, src: &str, dst: &str) -> Result<bool> {
        let existed = self.slots.contains(src);
        if existed {
            self.slots.insert(dst.to_owned());
        }
        Ok(existed)
    }

    fn drop_kv_slot(&mut self, slot: &str) -> Result<bool> {
        Ok(self.slots.remove(slot))
    }

    fn prefill_token_batches(
        &mut self,
        _: CartridgeBank,
        _: PenOwner,
        _: &[Vec<u32>],
        disp: KvPrefillDisposition,
    ) -> Result<()> {
        if self.fault == TransportFault::TargetRestore && disp == KvPrefillDisposition::ResetSessionKv {
            return Err(portia_runtime::RuntimeError::SlotPoisoned {
                message: "scripted restore failure".into(),
            });
        }
        Ok(())
    }

    fn prefill(
        &mut self,
        _: CartridgeBank,
        _: PenOwner,
        chunk: NormalizedWireChunk,
        _: KvPrefillDisposition,
        _: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        Ok(PrefillOutcome {
            token_ids: match chunk.as_str() {
                portia_core::relay::POST_THINK_TURN_OPEN_PREFILL => vec![100, TOKEN_NEWLINE],
                "</think>" => vec![TOKEN_THINK_CLOSE],
                _ => chunk.into_inner().bytes().map(u32::from).collect(),
            },
            ..Default::default()
        })
    }

    fn sample_token(
        &mut self,
        _: CartridgeBank,
        _: PenOwner,
        phase: RelayPhase,
        _: Option<Vec<u32>>,
        _: Option<GrammarCartridgeSpec>,
        _: Option<portia_runtime::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        if self.fault == TransportFault::AncestorSample {
            return Err(portia_runtime::RuntimeError::SlotPoisoned {
                message: "scripted sample failure".into(),
            });
        }
        let (token_id, token_piece) = if phase == RelayPhase::ThinkingBody {
            (TOKEN_THINK_CLOSE, "</think>".to_owned())
        } else {
            let (expected, id, piece) = self.tokens.pop_front().expect("unexpected extra sample");
            assert_eq!(phase, expected, "scripted next piece {piece:?}");
            (id, piece)
        };
        Ok(SampledTokenOutcome {
            token_id,
            token_piece,
            token_ids: vec![token_id],
            top_token_ids: vec![token_id],
        })
    }

    fn consume_token(
        &mut self,
        _: CartridgeBank,
        _: PenOwner,
        token_id: u32,
        _: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            ..Default::default()
        })
    }
}
