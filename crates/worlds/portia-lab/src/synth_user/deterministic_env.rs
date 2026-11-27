//! Deterministic Offline Simulated-User Coalgebra (`DeterministicStewardUserEnv`) for
//! `Rust AST` coordinate sweeps and offline tests.

use super::*;

/// Zero-network deterministic `SynthUserEnv` implementation for `Rust AST` across
/// all `ScenarioLanguage`s and `RustDomain`s.
#[derive(Debug, Clone, Default)]
pub struct DeterministicStewardUserEnv {
    steward_decision_override: Option<WriteConfirmReply>,
    ask_round_cursor: usize,
}

impl DeterministicStewardUserEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_steward_decision_override(mut self, decision: Option<WriteConfirmReply>) -> Self {
        self.steward_decision_override = decision;
        self
    }

    pub fn ask_rounds_answered(&self) -> usize {
        self.ask_round_cursor
    }
}

impl SynthUserEnv for DeterministicStewardUserEnv {
    fn reset_episode(&mut self) {
        self.ask_round_cursor = 0;
    }

    fn opening_prompt(&mut self, coordinate: &RustFixture) -> Result<String> {
        self.reset_episode();
        let preamble = coordinate.language.localized_task_preamble();
        let spec = coordinate.build_cleanroom_rust_hylo_spec();
        let (m, t) = (&spec.module_name, &spec.trait_name);
        let prompt = match coordinate.language {
            ScenarioLanguage::Chinese => format!("{preamble} 请检查 Rust 模块 `{m}`（trait `{t}`）并实现其中的 `todo!()` 占位函数使测试通过；如果下界下溢处理或可用 crate 不明确，请先提问确认。"),
            ScenarioLanguage::Japanese => format!("{preamble} Rustモジュール `{m}`（トレイト `{t}`）の `todo!()` を確認して実装してください。境界のアンダーフロー仕様や利用可能なクレートが不明な場合は先に質問してください。"),
            ScenarioLanguage::Russian => format!("{preamble} Осмотрите Rust-модуль `{m}` (трейт `{t}`) и реализуйте заглушки `todo!()`, предварительно уточнив граничное поведение и допустимые крейты."),
            ScenarioLanguage::Spanish => format!("{preamble} Inspeccione el módulo Rust `{m}` (trait `{t}`) y complete los `todo!()`; pregunte primero si necesita aclarar el borde inferior o el uso de crates."),
            ScenarioLanguage::German => format!("{preamble} Prüfen Sie das Rust-Modul `{m}` (Trait `{t}`) und implementieren Sie die `todo!()`-Lücken; fragen Sie bei Unklarheiten zu Unterlaufgrenzen oder Crates zuerst nach."),
            ScenarioLanguage::French => format!("{preamble} Inspectez le module Rust `{m}` (trait `{t}`) et complétez les `todo!()` ; posez d'abord une question si le comportement de borne inférieure ou le choix de crate doit être clarifié."),
            ScenarioLanguage::Indonesian => format!("{preamble} Periksa modul Rust `{m}` (trait `{t}`) dan lengkapi bagian `todo!()`; tanyakan lebih dulu jika batas bawah atau pemilihan crate perlu diklarifikasi."),
            ScenarioLanguage::English => format!("{preamble} Please inspect Rust module `{m}` (`{t}`) and implement its `todo!()` stubs so the test suite passes; ask first if the boundary underflow behavior or crate choice needs clarification."),
        };

        validate_opening_prompt_no_leakage(coordinate, &prompt)?;
        Ok(prompt)
    }

    fn answer_ask(&mut self, ctx: &SynthUserTurnContext<'_>) -> Result<SessionInterruptReply> {
        self.ask_round_cursor += 1;
        if let Some(decision) = ctx.write_decision(self.steward_decision_override.as_ref()) {
            return Ok(decision);
        }
        let answer = self.answer_rust_ask(ctx);
        Ok(SessionInterruptReply::ClarifyAnswer(answer))
    }

    fn followup_prompt(
        &mut self,
        coordinate: &RustFixture,
        prior_events: &[portia_runtime::SessionEvent<impl EpisodeObservation>],
    ) -> Result<String> {
        let n = prior_events.len();
        let spec = coordinate.build_cleanroom_rust_hylo_spec();
        let (m, t) = (&spec.module_name, &spec.trait_name);
        let prompt = match coordinate.language {
            ScenarioLanguage::Chinese => format!("在完成前 {n} 轮后跟进：请再次核对 `{m}`（`{t}`）在零下界输入下的表现并汇报验证状态。"),
            ScenarioLanguage::Japanese => format!("前の{n}ターンに続いて、モジュール `{m}`（`{t}`）の境界ゼロ入力の挙動を再確認し、検証結果を報告してください。"),
            ScenarioLanguage::Russian => format!("В продолжение после {n} шагов: перепроверьте модуль `{m}` (`{t}`) на граничных нулевых входах и сообщите итоговый статус."),
            ScenarioLanguage::Spanish => format!("Como seguimiento tras {n} turno(s): verifique nuevamente `{m}` (`{t}`) ante entradas límite en cero e informe el estado."),
            ScenarioLanguage::German => format!("Im Anschluss an die {n} Schritte: prüfen Sie `{m}` (`{t}`) nochmals für Null-Grenzfälle und melden Sie den verifizierten Status."),
            ScenarioLanguage::French => format!("En suivi après {n} tour(s) : revérifiez `{m}` (`{t}`) sur les entrées à la borne zéro et indiquez le statut vérifié."),
            ScenarioLanguage::Indonesian => format!("Tindak lanjut setelah {n} langkah: periksa kembali `{m}` (`{t}`) pada input batas nol dan laporkan status terverifikasi."),
            ScenarioLanguage::English => format!("Following up after {n} turn(s): please re-check `{m}` (`{t}`) against zero-floor boundary inputs and report the verified module status."),
        };
        validate_opening_prompt_no_leakage(coordinate, &prompt)?;
        Ok(prompt)
    }
}

impl DeterministicStewardUserEnv {
    fn answer_rust_ask(&self, ctx: &SynthUserTurnContext<'_>) -> String {
        let spec = ctx.coordinate.build_cleanroom_rust_hylo_spec();
        let q_low = ctx.ask_question.to_ascii_lowercase();
        let mut parts = Vec::new();

        for affordance in &spec.dialogic_affordances {
            match affordance {
                DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                    ambiguous_aspect,
                    user_clarification,
                } => {
                    if ["clarif", "underflow", "invariant", "round", "floor"]
                        .iter()
                        .any(|kw| q_low.contains(kw))
                    {
                        parts.push(format!(
                            "For `{ambiguous_aspect}`: {user_clarification} Saturate `input_metric - guard_clause` at 0 and add `hole_index`."
                        ));
                    }
                }
                DialogicCodingAffordance::RequestEcosystemCrate {
                    crate_name,
                    purpose,
                    approved,
                } => {
                    if q_low.contains("crate")
                        || q_low.contains("dependency")
                        || q_low.contains(&crate_name.to_ascii_lowercase())
                    {
                        if *approved {
                            parts.push(format!(
                                "Approved ecosystem crate `{crate_name}` for {purpose}."
                            ));
                        } else {
                            parts.push(format!("Crate `{crate_name}` is not approved."));
                        }
                    }
                }
                DialogicCodingAffordance::ReviewScaffoldBeforeFanout { todo_hole_names } => {
                    if ["scaffold", "fanout", "review", "todo"]
                        .iter()
                        .any(|kw| q_low.contains(kw))
                    {
                        parts.push(format!(
                            "Scaffold reviewed and approved across {} hole(s): {}.",
                            todo_hole_names.len(),
                            todo_hole_names.join(", ")
                        ));
                    }
                }
            }
        }

        if parts.is_empty() {
            let (crate_name, purpose) = ctx.coordinate.domain.approved_ecosystem_crate();
            parts.push(format!(
                "{} Saturate underflow at floor 0 (+ hole_index) and use approved crate `{crate_name}` ({purpose}).",
                ctx.coordinate.language.localized_task_preamble()
            ));
        }

        parts.join(" ")
    }
}
