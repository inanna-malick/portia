use super::*;

impl HarvestCapture<'_> {
    pub(super) fn collect_twin_fallback(
        &self,
        worker: &mut StdioQwenWorkerClient,
        rows: &mut HarvestRows,
    ) -> Result<()> {
        let renderer = PrimaryCategoryRenderer;
        let mut prompt_end = |prompt: &str| -> Result<GateActivation> {
            let text = self.prompt_style.render_prompt(prompt, "")?;
            let req = WorkerRequest::Prefill {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                text: NormalizedWireChunk::from_user_prompt_envelope(&text),
                token_batches: Vec::new(),
                reset_kv: true,
                capture_layers: vec![self.inspect_layer],
                capture_sites: Vec::new(),
                capture_residual: true,
            };
            let WorkerResponse::Prefilled {
                token_ids,
                mut captured_layers,
                ..
            } = worker.query_stdio_worker_on_slot(Some("default"), &req)?
            else {
                bail!("unexpected stock twin prefill response")
            };
            ensure!(
                !token_ids.is_empty(),
                "stock twin prefill has no measured tokens"
            );
            let state = captured_layers
                .remove(&LayerIndex::new(self.inspect_layer))
                .context("stock twin prefill omitted measured site")?;
            Ok(GateActivation {
                pre_mlp: state.pre_mlp,
                residual: state
                    .residual
                    .context("stock twin prefill omitted residual")?,
                stock_prefix: Some(token_ids),
            })
        };
        for pair in std::mem::take(&mut rows.twin_fallback_candidates) {
            if !pair.supports_label_permutation() {
                continue;
            }
            let rendered = renderer.render_twin(
                &pair,
                &mut pair.left_tape.reset_for_replay(),
                &mut pair.right_tape.reset_for_replay(),
            );
            let (target, lookalike) = if matches!(pair.target_side(), Some(TwinTargetSide::Right)) {
                (&rendered.right, &rendered.left)
            } else {
                (&rendered.left, &rendered.right)
            };
            let on = prompt_end(&target.user_prompt)?;
            let off = prompt_end(&lookalike.user_prompt)?;
            let distinct = if self.exact_bf16_zero {
                rows_bf16_separable(&on.pre_mlp, &off.pre_mlp)
            } else {
                rows_l2_distinct(&on.pre_mlp, &off.pre_mlp)
            };
            if distinct && on.stock_prefix != off.stock_prefix {
                rows.groups
                    .entry(HarvestSupervisionMode::TargetLookalike)
                    .or_default()
                    .push(
                        on,
                        off,
                        &pair.root_id,
                        HarvestPack::of(&pair),
                        HarvestFitWitness::LabelPermutation,
                        CorrectionObservation::Incoming,
                    );
            }
        }
        Ok(())
    }
}
