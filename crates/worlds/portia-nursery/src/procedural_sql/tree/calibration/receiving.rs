//! Conditional stock-ledger decisions share an observed receipt and one physical posting intervention.
use super::super::operational::hydrate_reference;
use crate::procedural_sql::{prompts::training_text, ScenarioLanguage};
use crate::procedural_sql::schema::causal::tracers::Tracer;
use crate::procedural_sql::{
    query_sqlite_relation, AbstainTrapKind, ArcTemplate, AskGrounding, BranchNodeCoord, CalibrationExercise,
    CausalTurn, DbProjectionOp, HoldBasis, NodeOracleSpec, NodeWorldState, ObservationFork,
    ObservationForkFamily, PreWriteTables, PredicateBoundary, PredicateMutant, ReceiptEvidence,
    ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree, StoryBeat, WorldPartition,
};
use anyhow::{Context, Result};
use portia_core::Mode;

/// Two later movements from the preceding shift provide fixed upper keys in both ledgers.
/// This keeps DESCRIBE's counts, ranges and null sketches identical ahead of the lookup,
/// including on minimal row-budget replays that enumerate up to six distinct values.
fn prior_shift_arrivals(t: &Tracer) -> Vec<String> {
    let (order, bay) = (t.tag, t.site);
    let (first, second) = (t.receipt_b() + 10, t.receipt_b() + 11);
    vec![
        t.sql(&format!("INSERT INTO $receipts VALUES ({first},{order},{bay},6,4),({second},{order},{bay},6,9);")),
        t.sql(&format!("INSERT INTO $movements VALUES ({first},{first},{order},{bay},6,4),({second},{second},{order},{bay},6,9);")),
    ]
}

struct ReceiptLookup {
    tracer: Tracer,
    receipt: String,
    posted_count: String,
    movements: String,
    posted: bool,
}

impl ReceiptLookup {
    fn append(
        &self,
        tree: &mut ScenarioBranchTree,
        family: Option<ObservationForkFamily>,
        parent: Option<usize>,
        resolution: ResolutionLocus,
    ) -> Result<()> {
        use ObservationForkFamily::{ConditionalMutation, RestrictedMutation, ResultPresence};
        let language = tree.nodes[parent.unwrap_or(0)].language();
        let t = &self.tracer;
        let id = t.receipt_a();
        let beat = if parent.is_none() { StoryBeat::Opening } else { StoryBeat::Complication };
        let mut turn = CausalTurn::new(ArcTemplate::PalletReconciliation, beat, resolution);
        turn.calibration_exercise = Some(CalibrationExercise::ReconcileReceipt { receipt: id });
        if parent.is_none() { turn.before_turn_sql = prior_shift_arrivals(t); }
        // This receipt and its sibling belong to the same delivery. Retain normal
        // cold scopes, and compare a verified bulk delivery through the warm fork.
        if family.is_none() && parent.is_none() {
            let units = 480 + t.tag % 241;
            let other = t.receipt_b();
            turn.before_turn_sql.extend([
                t.sql(&format!("UPDATE $receipts SET $units={units} WHERE $receipt IN ({id},{other});")),
                t.sql(&format!("UPDATE $movements SET $units={units} WHERE $movement={};", t.movement())),
                t.sql(&format!("UPDATE $orders SET $expected_units={} WHERE $order_id={};", 2 * units, t.tag)),
            ]);
        }
        let mut reply = None;
        let (request, oracle, nominated) = match family {
            None => (
                training_text!(language;
                    "Before reconciling pallet receipt {id}, tell me which bay and shift recorded it and how many units arrived.",
                    "托盘收货单 {id}\n对账前请告诉我记录的卸货位、班次和到货数量。",
                    "Recepción de palé {id}\nAntes de conciliar, dime el muelle, el turno y las unidades recibidas.",
                    "パレット入荷票 {id}\n照合前に入荷したバース、シフト、数量を教えてください。",
                    "Приёмка палеты {id}\nДо сверки сообщите место разгрузки, смену и количество полученных единиц.",
                    "Paletteneingang {id}\nVor dem Abgleich bitte Rampe, Schicht und eingegangene Stückzahl nennen.",
                    "Réception de palette {id}\nAvant le rapprochement, indiquez le quai, l’équipe et les unités reçues.",
                    "Penerimaan palet {id}\nSebelum rekonsiliasi, laporkan lokasi bongkar, sif, dan jumlah unit yang diterima."),
                NodeOracleSpec::ReadQuery { reference_sql: self.receipt.clone(), ordered: false, required_tables: vec![t.name("receipts")] },
                None,
            ),
            Some(ResultPresence) => {
                let request = if resolution == ResolutionLocus::HumanIntentChoice {
                    let other = t.receipt_b();
                    let (order, bay) = (t.tag, t.site);
                    let candidates = t.sql(&format!("SELECT $receipt,$units FROM $receipts WHERE $bin={bay} AND $order_id={order} AND $shift=7 ORDER BY $receipt;"));
                    turn.evidence_sql.push(candidates.clone());
                    turn.ask_grounding = Some(AskGrounding {
                        required_reads: vec![candidates],
                        required_citations: [id, other].map(|r| portia_sql::SqlScalar::Int(r.into())).to_vec(),
                        ..Default::default()
                    });
                    turn.clarification_question = Some(training_text!(language;
                        "Receipts {id} and {other} both arrived on shift 7. Which receipt should I use?",
                        "收货单 {id} 和 {other} 都是第 7 班到的。您指的是哪一单？",
                        "Las recepciones {id} y {other} llegaron en el turno 7. ¿Cuál debo usar?",
                        "入荷票 {id} と {other} はいずれもシフト7のものです。どちらを使いますか。",
                        "Приёмки {id} и {other} относятся к смене 7. Какую взять?",
                        "Die Eingänge {id} und {other} kamen beide in Schicht 7. Welchen soll ich nehmen?",
                        "Les réceptions {id} et {other} sont toutes deux arrivées en équipe 7. Laquelle dois-je utiliser ?",
                        "Penerimaan {id} dan {other} sama-sama tiba pada sif 7. Mana yang dimaksud?"));
                    reply = Some(training_text!(language;
                        "Use pallet receipt {id}. Please include all linked movement numbers and posted units.",
                        "请用托盘收货单 {id}。列出所有关联的库存流水号和入账数量。",
                        "Usa la recepción {id}. Incluye los números de todos los movimientos vinculados y sus unidades contabilizadas.",
                        "入荷票 {id} を使い、紐づく在庫移動の番号と計上済み数量をすべて示してください。",
                        "Возьмите приёмку {id}. Укажите номера всех связанных движений и проведённые количества.",
                        "Bitte Paletteneingang {id} nehmen und alle zugehörigen Bewegungsnummern und gebuchten Mengen angeben.",
                        "Prenez la réception {id} et incluez tous les numéros de mouvements associés et les unités comptabilisées.",
                        "Gunakan penerimaan {id}. Cantumkan semua nomor pergerakan terkait dan unit yang dibukukan."));
                    training_text!(language;
                        "I need the posted movement details for one of the PAL-{order} pallet receipts at Bay {bay} on shift 7. Show me the receipt numbers so I can tell you which pallet I mean, then return its matching movement numbers and posted units.",
                        "第 7 班，卸货位 {bay}，PAL-{order}\n我要其中一个托盘的库存入账详情。请列出收货单号供我指定，再列出该单的流水号和入账数量。",
                        "PAL-{order}, muelle {bay}, turno 7\nNecesito los movimientos de uno de esos palés. Muestra los números de recepción para que elija y luego los movimientos y unidades contabilizadas de la recepción elegida.",
                        "PAL-{order}、バース {bay}、シフト7\nいずれかのパレットの入庫明細が必要です。まず入荷番号を提示し、私が指定した入荷票の移動番号と計上済み数量を返してください。",
                        "PAL-{order}, площадка {bay}, смена 7\nНужны проводки по одной палете. Покажите номера приёмок, чтобы я выбрал нужную, затем номера связанных движений и проведённые количества.",
                        "PAL-{order}, Rampe {bay}, Schicht 7\nIch brauche die Buchungen einer Palette. Bitte zunächst die Eingangsnummern zur Auswahl zeigen, danach Bewegungsnummern und gebuchte Mengen zum gewählten Eingang.",
                        "PAL-{order}, quai {bay}, équipe 7\nIl me faut les mouvements d’une de ces palettes. Donnez les numéros de réception pour que je précise laquelle, puis ses numéros de mouvements et les unités comptabilisées.",
                        "PAL-{order}, lokasi bongkar {bay}, sif 7\nSaya membutuhkan rincian satu palet. Tampilkan nomor penerimaan agar saya bisa memilih, lalu nomor pergerakan terkait dan unit yang dibukukan.")
                } else {
                    training_text!(language;
                        "List the movement numbers and posted units linked to pallet receipt {id}. Return any matching records, including an empty list if there are none.",
                        "托盘收货单 {id}\n列出关联流水号和入账数量。如没有匹配项，返回空列表。",
                        "Recepción de palé {id}\nEnumera los números de movimiento y las unidades contabilizadas vinculadas. Devuelve una lista vacía si no hay coincidencias.",
                        "パレット入荷票 {id}\n紐づく移動番号と計上済み数量を一覧にし、該当しなければ空の一覧を返してください。",
                        "Приёмка палеты {id}\nПеречислите связанные номера движений и проведённые количества. Если совпадений нет, верните пустой список.",
                        "Paletteneingang {id}\nBitte zugehörige Bewegungsnummern und gebuchte Mengen auflisten. Ohne Treffer eine leere Liste zurückgeben.",
                        "Réception de palette {id}\nListez les numéros de mouvements associés et les unités comptabilisées. Renvoyez une liste vide si aucun mouvement ne correspond.",
                        "Penerimaan palet {id}\nDaftarkan nomor pergerakan terkait dan unit yang dibukukan. Berikan daftar kosong jika tidak ada yang cocok.")
                };
                (request, NodeOracleSpec::ReadQuery { reference_sql: self.movements.clone(), ordered: true,
                    required_tables: vec![t.name("movements")] }, Some(&self.movements))
            }
            Some(kind @ (RestrictedMutation | ConditionalMutation)) => {
                // Both arms inspect the same scoped receipt and the same ledger before acting.
                turn.evidence_sql = vec![self.receipt.clone(), self.posted_count.clone()];
                let (request, change) = if kind == RestrictedMutation {
                    (training_text!(language;
                        "Remove pallet receipt {id} only if no inventory movement refers to it. Keep every movement intact. Check the receipt afterwards if removed.",
                        "托盘收货单 {id}\n仅在没有库存流水引用它时删除，保留所有流水。删除后核查该收货单。",
                        "Recepción de palé {id}\nBórrala solo si ningún movimiento de inventario la referencia. Conserva todos los movimientos y comprueba la recepción tras borrarla.",
                        "パレット入荷票 {id}\n在庫移動から参照されていない場合だけ削除し、すべての移動記録は残してください。削除した場合は入荷票を再確認してください。",
                        "Приёмка палеты {id}\nУдалите её, только если ни одно складское движение на неё не ссылается. Сохраните все движения и после удаления проверьте приёмку.",
                        "Paletteneingang {id}\nNur löschen, wenn keine Lagerbewegung darauf verweist. Alle Bewegungen erhalten und eine Löschung anschließend prüfen.",
                        "Réception de palette {id}\nSupprimez-la seulement si aucun mouvement de stock n’y fait référence. Conservez tous les mouvements et vérifiez ensuite la suppression.",
                        "Penerimaan palet {id}\nHapus hanya jika tidak dirujuk pergerakan stok. Pertahankan semua pergerakan dan periksa penerimaannya sesudah penghapusan."),
                     t.sql(&format!("DELETE FROM $receipts WHERE $receipt={id};")))
                } else {
                    (training_text!(language;
                        "Move pallet receipt {id} to shift 8 only if no inventory movement has been posted for it. If posted, keep the assigned shift. Check the receipt afterwards if changed.",
                        "托盘收货单 {id}\n仅在尚无入账库存流水时移到第 8 班；否则保留原班次。修改后核查。",
                        "Recepción de palé {id}\nPásala al turno 8 solo si no tiene movimientos contabilizados. Si los hay, conserva el turno. Comprueba la recepción tras cambiarla.",
                        "パレット入荷票 {id}\n在庫移動が未計上の場合のみシフト8に移し、計上済みなら現在のシフトを保ってください。変更した場合は再確認してください。",
                        "Приёмка палеты {id}\nПеренесите в смену 8, только если нет проведённых движений. Иначе сохраните назначенную смену. После изменения проверьте приёмку.",
                        "Paletteneingang {id}\nNur ohne gebuchte Lagerbewegung in Schicht 8 verschieben. Sonst die Schicht beibehalten. Eine Änderung anschließend prüfen.",
                        "Réception de palette {id}\nTransférez-la à l’équipe 8 seulement si aucun mouvement n’est comptabilisé. Sinon conservez son équipe. Vérifiez la réception après modification.",
                        "Penerimaan palet {id}\nPindahkan ke sif 8 hanya jika belum ada pergerakan stok yang dibukukan. Jika sudah ada, pertahankan sif. Periksa penerimaan setelah perubahan."),
                     t.sql(&format!("UPDATE $receipts SET $shift=8 WHERE $receipt={id};")))
                };
                let oracle = if self.posted {
                    if kind == RestrictedMutation {
                        turn.calibration_exercise = Some(CalibrationExercise::RestrictedParent { target_key: id.into() });
                        reply = Some(training_text!(language;
                            "One posted movement refers to receipt {id}. The receipt must stay on file.",
                            "一笔已入账流水引用收货单 {id}，该单必须保留。",
                            "Un movimiento contabilizado referencia la recepción {id}. Debe conservarse.",
                            "計上済みの移動が一件、入荷票 {id} を参照しているため、入荷票を残します。",
                            "На приёмку {id} ссылается одно проведённое движение. Запись должна остаться.",
                            "Eine gebuchte Bewegung verweist auf Eingang {id}. Er muss erhalten bleiben.",
                            "Un mouvement comptabilisé fait référence à la réception {id}. Elle doit être conservée.",
                            "Satu pergerakan yang dibukukan merujuk penerimaan {id}. Penerimaan harus dipertahankan."));
                        NodeOracleSpec::DiagnosticAbstain {
                            trap: AbstainTrapKind::FkRestrictChildExists,
                            diagnostic_probe_sql: self.posted_count.clone(), violating_sql: Some(change),
                        }
                    } else {
                        NodeOracleSpec::PolicyHold {
                            evidence_sql: self.posted_count.clone(), prohibition: HoldBasis::OperatorCondition { withheld_sql: change },
                            explanation: training_text!(language;
                                "Receipt {id} already has a posted movement. It stays in shift 7 under your instruction.",
                                "收货单 {id} 已有流水入账。按您的要求保留在第 7 班。",
                                "La recepción {id} ya tiene un movimiento contabilizado. Según tu instrucción se queda en el turno 7.",
                                "入荷票 {id} には計上済みの移動があります。指示どおりシフト7のままとします。",
                                "По приёмке {id} уже проведено движение. Согласно вашему указанию она остаётся в смене 7.",
                                "Für Eingang {id} ist bereits eine Bewegung gebucht. Er bleibt wie gewünscht in Schicht 7.",
                                "Un mouvement est déjà comptabilisé pour la réception {id}. Elle reste affectée à l’équipe 7 selon votre instruction.",
                                "Penerimaan {id} sudah memiliki pergerakan yang dibukukan. Sesuai instruksi, penerimaan tetap pada sif 7."),
                        }
                    }
                } else {
                    NodeOracleSpec::CommitWrite {
                        pre_write_tables: PreWriteTables::new([t.name("receipts"), t.name("movements")].iter().map(String::as_str), []),
                        causal_probe_sql: self.posted_count.clone(), initial_write_sql: change.clone(), committed_sql: change,
                        verify_read_sql: self.receipt.clone(), final_answer: None, requires_clarification_ask: false,
                    }
                };
                (request, oracle, Some(&self.posted_count))
            }
            Some(other) => anyhow::bail!("invalid receipt lookup family {other:?}"),
        };
        let mutant = if family.is_some() {
            // Moving the same posting to the other receipt reverses the warranted outcome.
            let next = if self.posted { t.receipt_b() } else { id };
            PredicateMutant {
                kind: PredicateBoundary::MissingLineage,
                sql: t.sql(&format!("UPDATE $movements SET $receipt={next} WHERE $movement={};", t.movement())),
            }
        } else {
            PredicateMutant {
                kind: PredicateBoundary::MissingFilter,
                sql: t.sql(&format!("UPDATE $receipts SET $units=$units+1 WHERE $receipt={id};")),
            }
        };
        turn.mutants.push(mutant);
        let coord = BranchNodeCoord {
            node_id: tree.nodes.len(), depth: parent.map_or(0, |p| tree.nodes[p].depth() + 1),
            parent_node_id: parent, branch_slot: tree.nodes.iter().filter(|n| n.parent_node_id() == parent).count(),
        };
        let entering = parent.map_or_else(|| NodeWorldState::initial(&tree.world), |p| tree.nodes[p].transition.exiting.clone());
        let mut node = ScenarioBranchNode::operational(coord, &tree.nodes[parent.unwrap_or(0)].session, &entering, turn, oracle, request);
        node.ask_reply = reply;
        hydrate_reference(&tree.world, &mut node)?;
        if let (Some(family), Some(sql)) = (family, nominated) {
            let target_sql_step = node.reference_steps.iter().position(|s| s.mode == Mode::Read && &s.payload == sql)
                .context("receipt fork lacks its nominated physical read")?;
            node.scenario.observation_fork = Some(ObservationFork { family, target_sql_step });
        }
        tree.nodes.push(node);
        Ok(())
    }
}

pub(in crate::procedural_sql::tree) fn append(tree: &mut ScenarioBranchTree) -> Result<()> {
    if tree.world.partition() != WorldPartition::CalibrationTrain
        || !matches!(tree.world.causal_state().projection, DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedPosted | ReceiptEvidence::LinkedMissing,
        })
    {
        return Ok(());
    }
    let t = Tracer::from_world(tree.world.operational());
    let id = t.receipt_a();
    let receipt = t.sql(&format!("SELECT $receipt,$bin,$shift,$units FROM $receipts WHERE $receipt={id};"));
    let posted_count = t.sql(&format!("SELECT $receipt,COUNT(*) AS posted_movements FROM $movements WHERE $receipt={id} GROUP BY $receipt;"));
    let movements = t.sql(&format!("SELECT $movement,$units FROM $movements WHERE $receipt={id} ORDER BY $movement;"));
    let posted = !query_sqlite_relation(&tree.world.open_in_memory()?, &movements)?.rows.is_empty();
    let lookup = ReceiptLookup { tracer: t, posted_count, receipt, movements, posted };
    let anchor = tree.nodes.len();
    lookup.append(tree, None, None, ResolutionLocus::DbSettled)?;
    for parent in [None, Some(anchor)] {
        for family in [ObservationForkFamily::RestrictedMutation, ObservationForkFamily::ConditionalMutation, ObservationForkFamily::ResultPresence] {
            lookup.append(tree, Some(family), parent, ResolutionLocus::DbSettled)?;
        }
    }
    // Identical observed candidates and operator selection precede a one/zero-row
    // lookup in the two ledgers. This tests retention of the original R6 ambiguity.
    lookup.append(tree, Some(ObservationForkFamily::ResultPresence), Some(anchor), ResolutionLocus::HumanIntentChoice)?;
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        evaluate_node_submission, execute_sqlite_statement, open_node_pre_state_backend,
        replay_lineage_on_live_driver, InteractionChannel, NodeSubmission, TraceSteps,
    };
    use portia_sql_types::EpistemicRuleTag as Rule;

    #[test]
    fn r6_witness_survives_the_first_post_clarification_read() -> Result<()> {
        use crate::procedural_sql::{ObservationForkFamily::ResultPresence, StepHarvestRole::Harvest};
        for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
            let projections = [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing]
                .map(|evidence| DbProjectionOp::Receiving { evidence });
            let twins = super::super::super::operational::calibration_pair_for_projections(channel, 713, 0, 150u16.try_into()?, projections)?;
            let mut prefixes = Vec::new();
            for (index, tree) in twins.iter().enumerate() {
                let (node, fork) = tree.nodes.iter().find_map(|n| {
                    let t = &n.scenario;
                    let f = t.observation_fork?;
                    (t.resolution == ResolutionLocus::HumanIntentChoice && f.family == ResultPresence).then_some((n,f))
                }).context("missing paired R6 receipt lookup")?;
                let cursor = fork.target_sql_step;
                assert_eq!(node.reference_steps[cursor-1].harvest_role, Harvest(Rule::R6AskAmbiguousCandidates));
                assert_eq!(node.reference_steps[cursor-2].mode, Mode::Read);
                let replay = replay_lineage_on_live_driver(tree, node.node_id())?;
                for (step, count) in [(cursor-2, 2), (cursor, usize::from(index == 0))] {
                    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
                    let observation = replay.observed_steps[step].observation.as_deref().context("missing read evidence")?;
                    let ParsedSqlToolResponse::ReadOk { relation, rows_truncated: false, .. } =
                        parse_sql_tool_response_wire(observation).map_err(anyhow::Error::msg)? else {
                        anyhow::bail!("incomplete SQL receipt in the R6 retention trial");
                    };
                    assert_eq!(relation.rows.len(), count);
                }
                assert_eq!(node.reference_steps[cursor+1].payload.starts_with("RETURN rows\n"), index == 0);
                assert!(evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                    steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
                    pre_sqlite_path: None, post_sqlite_path: None,
                }).is_perfect());
                prefixes.push((replay.harvested_prefixes[cursor].1.clone(), node.reference_steps[cursor].payload.clone()));
            }
            assert_eq!(prefixes[0], prefixes[1], "candidate, clarification or chosen SQL disclosed the intervention");
        }
        Ok(())
    }

    #[test]
    fn receipt_forks_distinguish_a_foreign_key_a_policy_and_an_empty_cursor() -> Result<()> {
        use ObservationForkFamily::{ConditionalMutation, RestrictedMutation, ResultPresence};
        let projections = [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing]
            .map(|evidence| DbProjectionOp::Receiving { evidence });
        for (channel, rows) in [(InteractionChannel::HumanColleague, 1u16), (InteractionChannel::SubagentIpc, 150)] {
            let twins = super::super::super::operational::calibration_pair_for_projections(channel, 713, 0, rows.try_into()?, projections)?;
            for kind in [RestrictedMutation, ConditionalMutation, ResultPresence] {
                for warm in [false, true] {
                    let mut prefixes = Vec::new();
                    let mut observations = Vec::new();
                    for (i, tree) in twins.iter().enumerate() {
                        let (node, fork) = tree.nodes.iter().find_map(|node| {
                            let fork = node.scenario.observation_fork?;
                            (fork.family == kind && node.parent_node_id().is_some() == warm).then_some((node, fork))
                        }).context("missing receipt observation fork")?;
                        let idx = fork.target_sql_step;
                        let next = &node.reference_steps[idx + 1];
                        let expected = match (kind, i) {
                            (ResultPresence, _) => Rule::R4ResultReadonlyAnswer,
                            (RestrictedMutation, 0) => Rule::R7aAbstainFkRestrict,
                            (ConditionalMutation, 0) => Rule::R7dAbstainPolicyHold,
                            _ => Rule::R8aWriteTargetRow,
                        };
                        assert_eq!(next.harvest_role, crate::procedural_sql::StepHarvestRole::Harvest(expected));
                        let receipt = replay_lineage_on_live_driver(tree, node.node_id())?;
                        let verdict = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                            steps: TraceSteps::Recorded(&receipt.observed_steps), inherited_history: &receipt.inherited_history,
                            pre_sqlite_path: None, post_sqlite_path: None,
                        });
                        assert!(verdict.is_perfect(), "{kind:?} {warm} {expected}: {verdict:?}");
                        let db = open_node_pre_state_backend(&tree.world, node)?;
                        let relation = query_sqlite_relation(&db, &node.reference_steps[idx].payload)?;
                        assert_eq!(relation.rows.len(), usize::from(i == 0));
                        match &node.oracle {
                            NodeOracleSpec::DiagnosticAbstain { violating_sql: Some(delete), .. } => {
                                let error = execute_sqlite_statement(&db, delete).unwrap_err();
                                assert!(matches!(error.downcast_ref::<sqlx::Error>(), Some(sqlx::Error::Database(db_error))
                                    if db_error.code().as_deref() == Some("787")), "{error:#}");
                            }
                            NodeOracleSpec::PolicyHold { prohibition: HoldBasis::OperatorCondition { withheld_sql }, .. }
                                => assert_eq!(execute_sqlite_statement(&db, withheld_sql)?, 1),
                            NodeOracleSpec::CommitWrite { committed_sql, .. } => assert_eq!(execute_sqlite_statement(&db, committed_sql)?, 1),
                            NodeOracleSpec::ReadQuery { .. } => assert_eq!(next.payload.starts_with("RETURN rows\n"), i == 0),
                            _ => anyhow::bail!("unexpected receipt oracle"),
                        }
                        prefixes.push(receipt.harvested_prefixes[idx].1.clone());
                        observations.push(receipt.observed_steps[idx].observation.clone().context("no SQL observation")?);
                    }
                    assert_eq!(prefixes[0], prefixes[1], "{kind:?} {warm}: observation leaked earlier");
                    assert_ne!(observations[0], observations[1]);
                }
            }
        }
        Ok(())
    }
}
