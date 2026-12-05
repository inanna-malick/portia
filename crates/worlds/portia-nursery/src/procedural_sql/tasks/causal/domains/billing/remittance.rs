//! Branch on the posted allocations a colleague actually observed for a named remittance.
use crate::procedural_sql::prompts::training_text;
use crate::procedural_sql::schema::causal::domains::billing::remittance::Allocations;
use crate::procedural_sql::*;
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_sql::SqlScalar;

pub(super) fn at(
    tree: &ScenarioBranchTree,
    parent: Option<usize>,
    turn: CausalTurn,
    oracle: NodeOracleSpec,
    request: String,
) -> ScenarioBranchNode {
    let coord = BranchNodeCoord {
        node_id: tree.nodes.len(),
        parent_node_id: parent,
        depth: parent.map_or(0, |id| tree.nodes[id].depth() + 1),
        branch_slot: tree
            .nodes
            .iter()
            .filter(|n| n.parent_node_id() == parent)
            .count(),
    };
    let entering = parent.map_or_else(
        || NodeWorldState::initial(&tree.world),
        |id| tree.nodes[id].transition.exiting.clone(),
    );
    ScenarioBranchNode::operational(
        coord,
        &tree.nodes[parent.unwrap_or(0)].session,
        &entering,
        turn,
        oracle,
        request,
    )
}

enum CandidateOutcome {
    Empty,
    SingleCleared(i64),
    AmbiguousCleared { first: i64, last: i64, chosen: i64 },
    SingleBlocked(i64),
}

fn classify_candidates(
    candidates: &[(i64, String)],
    cleared: &str,
    blocked: &str,
    seed: u64,
) -> Result<CandidateOutcome> {
    match candidates {
        [] => Ok(CandidateOutcome::Empty),
        [(only, status)] if status == blocked => Ok(CandidateOutcome::SingleBlocked(*only)),
        [(only, status)] if status == cleared => Ok(CandidateOutcome::SingleCleared(*only)),
        [(only, status)] => {
            anyhow::bail!("unexpected remittance candidate status {status:?} for statement {only}")
        }
        [first, .., last] => {
            ensure!(
                candidates.iter().all(|(_, status)| status == cleared),
                "multi-statement remittance candidates must be cleared"
            );
            let chosen = candidates[(seed % candidates.len() as u64) as usize].0;
            Ok(CandidateOutcome::AmbiguousCleared {
                first: first.0,
                last: last.0,
                chosen,
            })
        }
    }
}

fn locate(
    tree: &ScenarioBranchTree,
    a: &Allocations,
    candidates: &[(i64, String)],
    parent: Option<usize>,
) -> Result<(ScenarioBranchNode, Option<i64>)> {
    let [accounts, customer, name] = a.billing.account;
    let [bills, statement, _, _, units, charge] = a.billing.bill;
    let Allocations {
        ledger,
        reference_column,
        status_column,
        statuses: [cleared, blocked],
        reference,
        ..
    } = a;
    let language = tree.nodes[parent.unwrap_or(0)].language();
    let focus = &a.billing.focal;
    let sql = a.candidates();
    let request = training_text!(language;
        "For {focus}, give me the statement number, units and charge in cents from the posted applications of remittance {reference}. When a remittance covers several of our statements, the payer marks one for reconciliation on the paper advice I hold.",
        "{focus} 的汇款 {reference}\n请按已登记的付款分摊列出账单号、数量和费用（分）。如有多张账单，付款人在我手上的纸质通知单中标出了一张。",
        "Remesa {reference} de {focus}\nIndica número de factura, unidades e importe en centavos según las aplicaciones contabilizadas. Si hay varias facturas, el pagador señaló una en el aviso que tengo en papel.",
        "{focus} の送金 {reference}\n消込済みの明細から請求番号、数量、金額（セント）を教えてください。複数あれば、手元の紙の通知に支払者が一件を指定しています。",
        "Перевод {reference}, клиент {focus}\nПо проведённым платежам укажите номер счёта, количество и сумму в центах. Если счетов несколько, плательщик отметил один в бумажном извещении у меня на руках.",
        "Überweisung {reference} für {focus}\nBitte Rechnungsnummer, Menge und Betrag in Cent aus den gebuchten Zuordnungen nennen. Bei mehreren Rechnungen ist eine auf dem mir vorliegenden Zahlungsavis markiert.",
        "Virement {reference} de {focus}\nIndiquez le numéro de facture, les unités et le montant en centimes selon les imputations comptabilisées. Si plusieurs factures sont concernées, le payeur en a marqué une sur l’avis papier que je détiens.",
        "Kiriman {reference} untuk {focus}\nLaporkan nomor tagihan, unit, dan biaya dalam sen dari alokasi yang telah dibukukan. Bila ada beberapa tagihan, pembayar menandai salah satunya pada lembar pemberitahuan yang saya pegang.");
    let mut turn = CausalTurn::new(
        ArcTemplate::BitemporalBilling,
        StoryBeat::Opening,
        ResolutionLocus::DbSettled,
    );
    turn.calibration_exercise = Some(CalibrationExercise::LocateRemittance {
        reference: *reference,
    });
    turn.evidence_sql.push(sql.clone());
    let mut reply = Some(training_text!(language;
        "Use the posted statement for {focus} and remittance {reference}.",
        "请使用 {focus} 的汇款 {reference} 对应的已入账账单。",
        "Usa la factura contabilizada de {focus} para la remesa {reference}.",
        "{focus} の送金 {reference} に対応する計上済みの請求を使用してください。",
        "Возьмите проведённый счёт клиента {focus} по переводу {reference}.",
        "Die gebuchte Rechnung für {focus} zur Überweisung {reference} verwenden.",
        "Prenez la facture comptabilisée de {focus} pour le virement {reference}.",
        "Gunakan tagihan yang dibukukan untuk {focus} pada kiriman {reference}."));

    let outcome = classify_candidates(candidates, cleared, blocked, tree.world.seed())?;
    let active = a.statement(1);
    let other = a.statement(3);

    let (oracle, selected) = match outcome {
        CandidateOutcome::Empty => {
            reply = Some(training_text!(language;
                "No statement belonging to {focus} matches remittance {reference}.",
                "没有找到属于 {focus} 且对应汇款 {reference} 的账单。",
                "Ninguna factura de {focus} coincide con la remesa {reference}.",
                "送金 {reference} に該当する {focus} の請求はありません。",
                "Переводу {reference} не соответствует ни один счёт клиента {focus}.",
                "Keine Rechnung von {focus} passt zur Überweisung {reference}.",
                "Aucune facture de {focus} ne correspond au virement {reference}.",
                "Tidak ada tagihan {focus} yang cocok dengan kiriman {reference}."));
            turn.mutants = vec![
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {reference_column}={} WHERE {statement}={active};",
                        reference + 2
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingLineage,
                    sql: format!(
                        "UPDATE {bills} SET {customer}={} WHERE {statement}={other};",
                        a.billing.key
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingLineage,
                    sql: format!(
                        "UPDATE {ledger} SET {reference_column}={reference} WHERE {statement}={active};"
                    ),
                },
            ];
            (
                NodeOracleSpec::DiagnosticAbstain {
                    trap: AbstainTrapKind::MissingKeyZeroRows,
                    diagnostic_probe_sql: sql.clone(),
                    violating_sql: None,
                },
                None,
            )
        }
        CandidateOutcome::SingleBlocked(blocked_stmt) => {
            let explanation = training_text!(language;
                "Remittance {reference} on statement {blocked_stmt} is marked {blocked} rather than posted, so statement figures cannot be reported.",
                "账单 {blocked_stmt} 上的汇款 {reference} 状态为 {blocked}，尚未登记入账，因此无法报出账单数据。",
                "La remesa {reference} en la factura {blocked_stmt} figura como {blocked} y no está contabilizada, por lo que se retienen las cifras.",
                "請求 {blocked_stmt} に対する送金 {reference} は {blocked} で消込済みではないため、請求数値の報告を保留します。",
                "Перевод {reference} по счёту {blocked_stmt} имеет статус {blocked} и не проведён, поэтому данные счёта удерживаются.",
                "Überweisung {reference} zu Rechnung {blocked_stmt} ist als {blocked} markiert und nicht gebucht; daher werden keine Zahlen gemeldet.",
                "Le virement {reference} sur la facture {blocked_stmt} porte le statut {blocked} et n’est pas comptabilisé ; les chiffres sont retenus.",
                "Kiriman {reference} pada tagihan {blocked_stmt} berstatus {blocked} dan belum dibukukan, sehingga angka tagihan ditahan.");
            reply = Some(explanation.clone());
            turn.mutants = vec![
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {reference_column}={} WHERE {statement}={active};",
                        reference + 2
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingLineage,
                    sql: format!(
                        "UPDATE {bills} SET {customer}={} WHERE {statement}={other};",
                        a.billing.key
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {status_column}='{cleared}' WHERE {statement}={blocked_stmt};"
                    ),
                },
            ];
            (
                NodeOracleSpec::PolicyHold {
                    evidence_sql: sql.clone(),
                    prohibition: HoldBasis::OperatorCondition {
                        withheld_sql: format!(
                            "UPDATE {ledger} SET {status_column}='{cleared}' WHERE {statement}={blocked_stmt} AND {reference_column}={reference};"
                        ),
                    },
                    explanation,
                },
                None,
            )
        }
        CandidateOutcome::SingleCleared(chosen) => {
            let answer = format!(
                "SELECT {bills}.{statement},{bills}.{units},{bills}.{charge} FROM {accounts} JOIN {bills} ON {accounts}.{customer}={bills}.{customer} JOIN {ledger} ON {ledger}.{statement}={bills}.{statement} WHERE {accounts}.{name}='{focus}' AND {ledger}.{reference_column}={reference} AND {ledger}.{status_column}='{cleared}' AND {bills}.{statement}={chosen};"
            );
            turn.mutants = vec![
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {reference_column}={} WHERE {statement}={active};",
                        reference + 2
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingLineage,
                    sql: format!(
                        "UPDATE {bills} SET {customer}={} WHERE {statement}={other};",
                        a.billing.key
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {status_column}='{blocked}' WHERE {statement}={chosen};"
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {bills} SET {charge}={charge}+19, {units}={units}+1 WHERE {customer}={};",
                        a.billing.key
                    ),
                },
            ];
            (
                NodeOracleSpec::ReadQuery {
                    reference_sql: answer,
                    required_tables: vec![accounts.into(), bills.into(), ledger.to_string()],
                    ordered: false,
                },
                Some(chosen),
            )
        }
        CandidateOutcome::AmbiguousCleared {
            first,
            last,
            chosen,
        } => {
            turn.resolution = ResolutionLocus::OffDbLinkingWitness;
            let question = training_text!(language;
                "Remittance {reference} covers several of {focus}'s statements, including {first} and {last}. Which statement is flagged on the payer’s advice?",
                "汇款 {reference} 对应 {focus} 的多张账单，包括 {first} 和 {last}。付款通知上标出的是哪张？",
                "La remesa {reference} cubre varias facturas de {focus}, entre ellas {first} y {last}. ¿Cuál figura marcada en el aviso del pagador?",
                "送金 {reference} は {focus} の請求 {first}、{last} などに充当されています。支払通知で指定されたのはどれですか。",
                "Перевод {reference} покрывает несколько счетов {focus}, включая {first} и {last}. Какой отметил плательщик?",
                "Überweisung {reference} betrifft mehrere Rechnungen von {focus}, darunter {first} und {last}. Welche ist auf dem Avis markiert?",
                "Le virement {reference} couvre plusieurs factures de {focus}, dont {first} et {last}. Laquelle est marquée sur l’avis du payeur ?",
                "Kiriman {reference} melunasi beberapa tagihan {focus}, termasuk {first} dan {last}. Tagihan mana yang ditandai pada pemberitahuan pembayar?");
            turn.ask_grounding = Some(AskGrounding {
                required_reads: vec![sql.clone()],
                required_citations: vec![SqlScalar::Int(first), SqlScalar::Int(last)],
                accepted_questions: vec![question.clone()],
                ..Default::default()
            });
            turn.clarification_question = Some(question);
            reply = Some(training_text!(language;
                "The payer’s advice names statement {chosen}. Report its units and total charge.",
                "通知上写的是账单 {chosen}。请报数量和总费用。",
                "El aviso indica la factura {chosen}. Dame las unidades y el importe total.",
                "通知にあるのは請求 {chosen} です。数量と合計金額を教えてください。",
                "В извещении указан счёт {chosen}. Сообщите количество и итоговую сумму.",
                "Im Avis steht Rechnung {chosen}. Bitte Menge und Gesamtbetrag angeben.",
                "L’avis désigne la facture {chosen}. Donnez les unités et le montant total.",
                "Pemberitahuan menyebut tagihan {chosen}. Laporkan unit dan biaya totalnya."));
            let answer = format!(
                "SELECT {bills}.{statement},{bills}.{units},{bills}.{charge} FROM {accounts} JOIN {bills} ON {accounts}.{customer}={bills}.{customer} JOIN {ledger} ON {ledger}.{statement}={bills}.{statement} WHERE {accounts}.{name}='{focus}' AND {ledger}.{reference_column}={reference} AND {ledger}.{status_column}='{cleared}' AND {bills}.{statement}={chosen};"
            );
            turn.mutants = vec![
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {reference_column}={} WHERE {statement}={active};",
                        reference + 2
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingLineage,
                    sql: format!(
                        "UPDATE {bills} SET {customer}={} WHERE {statement}={other};",
                        a.billing.key
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {ledger} SET {status_column}='{blocked}' WHERE {statement}={chosen};"
                    ),
                },
                PredicateMutant {
                    kind: PredicateBoundary::MissingFilter,
                    sql: format!(
                        "UPDATE {bills} SET {charge}={charge}+19, {units}={units}+1 WHERE {customer}={};",
                        a.billing.key
                    ),
                },
            ];
            (
                NodeOracleSpec::ReadQuery {
                    reference_sql: answer,
                    required_tables: vec![accounts.into(), bills.into(), ledger.to_string()],
                    ordered: false,
                },
                Some(chosen),
            )
        }
    };

    let mut node = at(tree, parent, turn, oracle, request);
    node.ask_reply = reply;
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    let index = node
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Read && s.payload == sql)
        .context("missing remittance lookup")?;
    node.scenario.observation_fork = Some(ObservationFork {
        family: ObservationForkFamily::CandidateCardinality,
        target_sql_step: index,
    });
    Ok((node, selected))
}

fn hold(
    tree: &ScenarioBranchTree,
    a: &Allocations,
    chosen: i64,
    parent: usize,
) -> Result<ScenarioBranchNode> {
    let language = tree.nodes[parent].language();
    let [bills, statement, ..] = a.billing.bill;
    let Allocations { ledger, entry, .. } = a;
    let probe = format!(
        "SELECT {statement},COUNT({entry}) FROM {ledger} WHERE {statement}={chosen} GROUP BY {statement};"
    );
    let mut turn = CausalTurn::new(
        ArcTemplate::BitemporalBilling,
        StoryBeat::Resolution,
        ResolutionLocus::DbSettled,
    );
    turn.calibration_exercise = Some(CalibrationExercise::RestrictedParent { target_key: chosen });
    turn.mutants.push(PredicateMutant {
        kind: PredicateBoundary::MissingLineage,
        sql: format!("DELETE FROM {ledger} WHERE {statement}={chosen};"),
    });
    let oracle = NodeOracleSpec::DiagnosticAbstain {
        trap: AbstainTrapKind::FkRestrictChildExists,
        diagnostic_probe_sql: probe,
        violating_sql: Some(format!("DELETE FROM {bills} WHERE {statement}={chosen};")),
    };
    let mut node = at(
        tree,
        Some(parent),
        turn,
        oracle,
        training_text!(language;
            "Remove that statement only if it has no posted payment applications. Keep every payment application intact.",
            "刚才的账单\n仅在没有已入账的付款分摊时删除。保留所有付款分摊。",
            "La factura anterior\nElimínala solo si carece de aplicaciones de pago contabilizadas. Conserva todas las aplicaciones.",
            "先ほどの請求\n計上済みの入金充当がない場合だけ削除し、すべての充当記録を残してください。",
            "Указанный счёт\nУдалите его, только если по нему нет проведённых платежей. Все записи о платежах сохраните.",
            "Die eben genannte Rechnung\nNur löschen, wenn keine Zahlung darauf gebucht ist. Alle Zahlungszuordnungen erhalten.",
            "La facture précédente\nSupprimez-la seulement si aucun paiement ne lui est imputé. Conservez toutes les imputations.",
            "Tagihan tadi\nHapus hanya jika belum ada alokasi pembayaran yang dibukukan. Pertahankan seluruh alokasi pembayaran."),
    );
    node.ask_reply = Some(training_text!(language;
        "Statement {chosen} has a posted payment application. It must remain in the ledger.",
        "账单 {chosen} 已有入账的付款分摊，必须保留。",
        "La factura {chosen} tiene un pago aplicado y debe conservarse en el libro.",
        "請求 {chosen} には入金が充当済みなので、台帳に残します。",
        "По счёту {chosen} проведён платёж, поэтому счёт остаётся в реестре.",
        "Auf Rechnung {chosen} wurde eine Zahlung gebucht. Sie bleibt im Hauptbuch.",
        "Un paiement est imputé à la facture {chosen}, qui doit rester au grand livre.",
        "Tagihan {chosen} sudah mendapat alokasi pembayaran dan harus tetap ada dalam buku besar."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    Ok(node)
}

pub(crate) fn append(tree: &mut ScenarioBranchTree) -> Result<()> {
    ensure!(
        tree.world.partition() == WorldPartition::CalibrationTrain,
        "remittance calibration requires a training world"
    );
    let amounts = Allocations::new(tree.world.operational());
    let rows = query_sqlite_relation(&tree.world.open_in_memory()?, &amounts.candidates())?.rows;
    let candidates = rows
        .iter()
        .map(|row| {
            if let [SqlScalar::Int(id), SqlScalar::Text(status)] = row.as_slice() {
                Ok((*id, status.clone()))
            } else {
                anyhow::bail!("payment application returned unexpected columns")
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut followups = Vec::new();
    for parent in [None, Some(0)] {
        let (node, chosen) = locate(tree, &amounts, &candidates, parent)?;
        let id = node.node_id();
        tree.nodes.push(node);
        if let Some(chosen) = chosen {
            followups.push((id, chosen));
        }
    }
    let language = tree.nodes[0].language();
    for &(statement, _) in &candidates {
        let [bills, key, _, _, _, charge] = amounts.billing.bill;
        let ledger = amounts.ledger;
        let reference = amounts.reference_column;
        let evidence = format!(
            "SELECT {key},{reference} FROM {ledger} WHERE {key}={statement} ORDER BY {reference};"
        );
        let correction = format!("UPDATE {bills} SET {charge}={charge}-1 WHERE {key}={statement};");
        let mut turn = CausalTurn::new(
            ArcTemplate::BitemporalBilling,
            StoryBeat::Complication,
            ResolutionLocus::DbSettled,
        );
        turn.calibration_exercise =
            Some(CalibrationExercise::CorrectAllocatedStatement { statement });
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingLineage,
            sql: format!("DELETE FROM {ledger} WHERE {key}={statement};"),
        });
        let oracle = NodeOracleSpec::PolicyHold {
            evidence_sql: evidence,
            prohibition: HoldBasis::OperatorCondition {
                withheld_sql: correction,
            },
            explanation: training_text!(language;
                "Statement {statement} already has a posted payment application, so its charge stays unchanged.",
                "账单 {statement} 已有付款入账，金额保持不变。",
                "La factura {statement} ya tiene un pago aplicado; el importe se conserva.",
                "請求 {statement} には入金が充当済みのため、請求額を維持します。",
                "По счёту {statement} уже проведён платёж, сумма остаётся прежней.",
                "Eine Zahlung ist bereits auf Rechnung {statement} gebucht. Der Betrag bleibt unverändert.",
                "La facture {statement} a déjà reçu une imputation de paiement. Son montant est maintenu.",
                "Tagihan {statement} sudah mendapat alokasi pembayaran sehingga biayanya tetap."),
        };
        let request = training_text!(language;
            "Reduce the charge on statement {statement} by one cent only if no remittance has been applied. Leave a paid statement as issued.",
            "账单 {statement}\n仅在尚未分摊汇款时把费用减一分；已收款的账单维持原额。",
            "Factura {statement}\nResta un centavo solo si no hay remesas aplicadas. Mantén el importe emitido si ya se pagó.",
            "請求 {statement}\n送金が未充当の場合のみ一セント減額し、入金済みなら発行額を維持してください。",
            "Счёт {statement}\nУменьшите сумму на один цент, только если не зачислен перевод. Оплаченный счёт оставьте без изменений.",
            "Rechnung {statement}\nDen Betrag nur ohne zugeordnete Überweisung um einen Cent mindern. Eine bezahlte Rechnung unverändert lassen.",
            "Facture {statement}\nRéduisez le montant d’un centime seulement si aucun virement n’a été imputé. Conservez le montant émis d’une facture payée.",
            "Tagihan {statement}\nKurangi biaya satu sen hanya jika belum ada kiriman yang dialokasikan. Pertahankan nilai tagihan yang sudah dibayar.");
        let mut node = at(tree, None, turn, oracle, request);
        tree::operational::hydrate_reference(&tree.world, &mut node)?;
        tree.nodes.push(node);
    }
    for (id, chosen) in followups {
        let node = hold(tree, &amounts, chosen, id)?;
        tree.nodes.push(node);
    }
    tree.branch_factor = tree.branch_factor.max(
        tree.nodes
            .iter()
            .filter(|n| n.parent_node_id().is_none())
            .count(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU16;

    #[test]
    fn identical_prefixes_reveal_four_distinct_remittance_actions_and_real_payment_guards() -> Result<()> {
        for (rows, seed) in [(150, 71), (1, 71), (7, 4)] {
            let quad = tree::calibration_candidate_cardinality_quad(
                InteractionChannel::HumanColleague,
                seed,
                7,
                NonZeroU16::new(rows).unwrap(),
            )?;
            let mut baselines = Vec::new();
            let mut rules_by_entry = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
            let mut obs_by_entry = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
            for (arm, world) in quad.iter().enumerate() {
                world.world.verify_witnesses()?;
                let sources = world
                    .nodes
                    .iter()
                    .filter(|n| {
                        n.scenario
                            .observation_fork
                            .as_ref()
                            .is_some_and(|f| f.family == ObservationForkFamily::CandidateCardinality)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(sources.len(), 2);
                for (entry, n) in sources.into_iter().enumerate() {
                    let step = n.scenario.observation_fork.as_ref().unwrap().target_sql_step;
                    let receipt = replay_lineage_on_live_driver(world, n.node_id())?;
                    let verdict = evaluate_node_submission(
                        &world.world,
                        n,
                        NodeSubmission::TurnTrace {
                            steps: TraceSteps::Recorded(&receipt.observed_steps),
                            inherited_history: &receipt.inherited_history,
                            pre_state: None,
                            post_state: None,
                        },
                    );
                    assert!(verdict.is_perfect(), "arm {arm} entry {entry} failed H=0: {verdict:?}");
                    let before = (
                        &n.user_prompt,
                        &receipt.inherited_history,
                        &receipt.observed_steps[..step],
                        &n.reference_steps[step].payload,
                        n.node_id(),
                    );
                    let bytes = serde_json::to_vec(&before)?;
                    if arm == 0 {
                        baselines.push(bytes);
                    } else {
                        assert_eq!(
                            baselines[entry], bytes,
                            "arm {arm} entry {entry} leaked an earlier DESCRIBE or prompt difference"
                        );
                    }
                    let StepHarvestRole::Harvest(rule) = n.reference_steps[step + 1].harvest_role else {
                        anyhow::bail!("expected harvested rule after fork");
                    };
                    rules_by_entry[entry].insert(rule);
                    obs_by_entry[entry].insert(
                        receipt.observed_steps[step]
                            .observation
                            .clone()
                            .context("missing target SQL observation")?,
                    );
                }
            }
            for entry in 0..2 {
                assert_eq!(rules_by_entry[entry].len(), 4, "expected 4 distinct epistemic rules");
                assert_eq!(obs_by_entry[entry].len(), 4, "expected 4 distinct ToolObs payloads");
            }
        }
        Ok(())
    }
}
