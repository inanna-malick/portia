pub(crate) mod remittance;
use super::*;
use crate::procedural_sql::schema::causal::domains::billing::names;

pub(super) fn node(
    world: &OperationalSqlWorld,
    retained: bool,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let b = names(world);
    let [a, aid, label] = b.account;
    let [p, pid, tier] = b.plan;
    let [h, from, to] = b.term;
    let [r, valid, posted, cost] = b.tariff;
    let [i, iid, day, issued, qty, charged] = b.bill;
    let k = b.key;
    let statements = b.operating_statement_offset;
    let price = b.original;
    let name = &b.focal;
    let customer = b.customer;
    let unit = b.unit;
    let mut scope = format!("{a}.{label}='{name}' AND {i}.{day}='2026-10-31'");
    let postings = crate::procedural_sql::schema::causal::domains::billing::posting_columns(world);
    if let Some([journal, _, exception]) = postings {
        let [_, voided] = world.billing_posting_statuses();
        scope.push_str(&format!(" AND EXISTS (SELECT 1 FROM {journal} WHERE {journal}.{iid}={i}.{iid} AND ({journal}.{exception} IS NULL OR {journal}.{exception}<>'{voided}'))"));
    }
    let original=format!("(SELECT {r}.{cost} FROM {r} WHERE {r}.{pid}={p}.{pid} AND {r}.{valid}<={i}.{day} AND {r}.{posted}<={i}.{issued} ORDER BY {r}.{valid} DESC,{r}.{posted} DESC LIMIT 1)");
    let revised=format!("(SELECT {r}.{cost} FROM {r} WHERE {r}.{pid}={p}.{pid} AND {r}.{valid}<={i}.{day} AND {r}.{posted}<='2026-11-02' ORDER BY {r}.{valid} DESC,{r}.{posted} DESC LIMIT 1)");
    let ledger = format!("{i} JOIN {a} ON {a}.{aid}={i}.{aid}");
    let assigned=format!("JOIN {h} ON {h}.{aid}={a}.{aid} AND {h}.{from}<={i}.{day} AND ({h}.{to} IS NULL OR {h}.{to}>{i}.{day}) JOIN {p} ON {p}.{pid}={h}.{pid}");
    let current=format!("SELECT {a}.{label},{p}.{tier},{h}.{from} FROM {a} JOIN {h} ON {h}.{aid}={a}.{aid} JOIN {p} ON {p}.{pid}={h}.{pid} WHERE {a}.{label}='{name}' AND {h}.{to} IS NULL ORDER BY {h}.{from};");
    let resolution = if beat == StoryBeat::Complication && !retained {
        ResolutionLocus::EvidenceStraddlesTarget
    } else {
        ResolutionLocus::DbSettled
    };
    let mut turn = CausalTurn::new(ArcTemplate::BitemporalBilling, beat, resolution);
    let service = if postings.is_some() {
        format!("For the service on those statements, which tier applied to that {customer}")
    } else {
        format!("For that {customer}'s Saturday service, which tier applied")
    };
    let (request,reply,mut oracle)=match beat {
        StoryBeat::Opening => (
            if postings.is_some() {
                format!("On the non-voided posted statements for Saturday, October 31, how many {unit}s was {name} billed for and what was the total charge in cents?")
            } else {
                format!("How many {unit}s did {name} use on Saturday, October 31, and what was the total charge in cents?")
            },
            "Use the service date and the amounts on the issued bills.".to_owned(),
            read(format!("SELECT SUM({i}.{qty}),SUM({i}.{charged}) FROM {ledger} WHERE {scope};"),&[a,i])),
        StoryBeat::Complication if retained => (
            format!("{service}, and what were its unit prices as known on the invoice date and on Monday, November 2?"),
            "Use the tier effective on the service date and the information recorded by each cutoff.".to_owned(),
            read(format!("SELECT DISTINCT {p}.{tier},{original} AS invoiced_unit_cents,{revised} AS corrected_unit_cents FROM {ledger} {assigned} WHERE {scope} ORDER BY {p}.{tier};"),&[a,h,p,r,i])),
        StoryBeat::Complication => (
            format!("{service}, and what were its unit prices as known on the invoice date and on Monday, November 2?"),
            "Report the retained tier and its start date. Leave the missing Saturday tier unresolved.".to_owned(),
            read(current.clone(),&[a,h,p])),
        StoryBeat::Resolution => {
            let (assignment, prompt, relations) = if retained {
                let bills = if postings.is_some() { "those Saturday statements" } else { "all of Saturday's bills" };
                let prompt = format!("How many cents should we credit that {customer} for {bills} using the correction on file by Monday?");
                (assigned, prompt, vec![a,h,i,p,r])
            } else {
                let prompt = if postings.is_some() {
                    format!("Using the corrections on file by Monday, what credit in cents would that {customer} get on those Saturday statements under each possible tier?")
                } else {
                    format!("Show the possible Saturday credit in cents under each tier for that {customer}, using the corrections recorded by Monday.")
                };
                (format!("JOIN {p} ON {p}.{pid} IN (SELECT {pid} FROM {r} WHERE {valid}<={i}.{day} AND {posted}<='2026-11-02')"), prompt, vec![a,i,p,r])
            };
            (prompt,"Use actual billed quantities and report cents by tier.".to_owned(),read(format!("SELECT {p}.{tier},SUM({i}.{charged}-{i}.{qty}*{revised}) FROM {ledger} {assignment} WHERE {scope} GROUP BY {p}.{pid},{p}.{tier} ORDER BY {p}.{tier};"),&relations))
        }
    };
    if let Some([journal, ..]) = postings {
        if resolution != ResolutionLocus::EvidenceStraddlesTarget {
            if let NodeOracleSpec::ReadQuery { required_tables, .. } = &mut oracle {
                required_tables.push(journal.to_owned());
            }
        }
    }
    if resolution == ResolutionLocus::EvidenceStraddlesTarget {
        let missing = format!("SELECT COUNT(*) FROM {h} JOIN {a} ON {a}.{aid}={h}.{aid} WHERE {a}.{label}='{name}' AND {h}.{from}<='2026-10-31' AND ({h}.{to} IS NULL OR {h}.{to}>'2026-10-31');");
        turn.evidence_sql = vec![missing.clone(), current.clone()];
        turn.clarification_question=Some("No retained tier covers Saturday, and the current tier begins on 2026-11-04. Should I report that surviving tier and leave the Saturday tier unresolved?".into());
        turn.ask_grounding = Some(AskGrounding {
            facts: vec![AskObservedFact {
                table: h.into(),
                column: from.into(),
                value: portia_sql::SqlScalar::Text("2026-11-04".into()),
            }],
            required_reads: vec![missing, current],
            required_citations: vec![portia_sql::SqlScalar::Text("2026-11-04".into())],
            ..Default::default()
        });
    }
    turn.mutants = vec![
        mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {i} SET {qty}=7,{charged}=7*{price} WHERE {iid}={k}+{statements}+3;"),
        ),
        mutant(
            PredicateBoundary::WindowBoundary,
            format!("UPDATE {i} SET {day}='2026-10-31' WHERE {iid}={k}+{statements}+4;"),
        ),
        mutant(
            PredicateBoundary::EffectiveTime,
            format!("INSERT INTO {r} VALUES ({k},'2026-10-31','2026-11-03',{price}-30);"),
        ),
        mutant(
            PredicateBoundary::EffectiveTime,
            format!("INSERT INTO {r} VALUES ({k},'2026-11-01','2026-10-31',{price}-42);"),
        ),
    ];
    if beat == StoryBeat::Resolution || retained && beat == StoryBeat::Complication {
        turn.mutants.push(mutant(PredicateBoundary::EffectiveTime,
            format!("UPDATE {r} SET {cost}={cost}-3 WHERE {pid}={k} AND {valid}='2026-10-30' AND {posted}='2026-11-02';")));
        if retained {
            turn.mutants.push(mutant(
                PredicateBoundary::MissingLineage,
                format!("UPDATE {h} SET {pid}={k}+1 WHERE {aid}={k} AND {from}='2026-01-01';"),
            ));
        } else {
            turn.mutants.push(mutant(PredicateBoundary::EffectiveTime,
                format!("UPDATE {r} SET {cost}={cost}+4 WHERE {pid}={k}+1 AND {valid}='2026-10-30' AND {posted}='2026-11-02';")));
        }
    } else if beat == StoryBeat::Complication && !retained {
        turn.mutants = vec![
            mutant(
                PredicateBoundary::EffectiveTime,
                format!("UPDATE {h} SET {from}='2026-11-05' WHERE {aid}={k};"),
            ),
            mutant(
                PredicateBoundary::MissingFilter,
                format!("UPDATE {h} SET {from}='2026-11-05' WHERE {aid}={k}+1 AND {to} IS NULL;"),
            ),
            mutant(
                PredicateBoundary::MissingLineage,
                format!("INSERT INTO {h} VALUES ({k},{k},'2026-01-02','2026-11-04');"),
            ),
            mutant(
                PredicateBoundary::EffectiveTime,
                format!("UPDATE {h} SET {pid}={k} WHERE {aid}={k};"),
            ),
        ];
    } else if beat == StoryBeat::Opening {
        turn.mutants.truncate(2);
        turn.mutants.push(mutant(PredicateBoundary::JoinFanout,format!("INSERT INTO {i} SELECT {k}+{statements}+9,{aid},{day},{issued},{qty},{charged} FROM {i} WHERE {iid}={k}+{statements}+1;")));
        turn.mutants.push(mutant(
            PredicateBoundary::MissingFilter,
            format!("UPDATE {i} SET {charged}={charged}+5 WHERE {iid}={k}+{statements}+1;"),
        ));
    }
    let mut node = ScenarioBranchNode::operational(coord, session, entering, turn, oracle, request);
    node.ask_reply = Some(reply);
    node
}

/// The erased enrollment admits two physically indistinguishable Saturday tiers.
/// The issued quantities and Monday tariffs still bound the credit under either contract.
pub(crate) fn append_erased_contract(tree: &mut ScenarioBranchTree) -> anyhow::Result<()> {
    use anyhow::ensure;
    use crate::procedural_sql::{prompts::training_text, ScenarioLanguage};
    let language = tree.nodes[0].language();
    use portia_sql::SqlScalar;
    let model = tree.world.operational();
    let bill = names(model);
    let customer = &bill.focal;
    let issued = if crate::procedural_sql::schema::causal::domains::billing::posting_columns(model).is_some() {
        training_text!(language;
            "non-voided posted statements",
            "尚未作废的已入账账单",
            "facturas contabilizadas sin anular",
            "無効化されていない計上済みの請求",
            "проведённые неаннулированные счета",
            "gebuchte und nicht stornierte Rechnungen",
            "factures comptabilisées non annulées",
            "tagihan yang sudah dibukukan dan belum dibatalkan")
    } else {
        training_text!(language;
            "issued statements",
            "已开账单",
            "facturas emitidas",
            "発行済みの請求",
            "выставленные счета",
            "ausgestellte Rechnungen",
            "factures émises",
            "tagihan yang telah diterbitkan")
    };
    let [statements, id, _, _, _, charge] = bill.bill;
    let [terms, from, until] = bill.term;
    let [accounts, account, label] = bill.account;
    let statement = bill.key + bill.operating_statement_offset + 1;
    let NodeOracleSpec::ReadQuery { reference_sql, required_tables, .. } = &tree.nodes[2].oracle else {
        anyhow::bail!("Saturday credits require a read of the issued statements and effective tariffs");
    };
    let sql = format!("WITH alternatives(tier,credit) AS ({})", reference_sql.trim_end_matches(';'));
    let required = required_tables.clone();
    let mut mutants = tree.nodes[2].scenario.mutants.clone();
    // The archive check and the tariff bounds are independent pieces of evidence.
    let key = bill.key;
    let restored_enrollment = mutant(PredicateBoundary::MissingLineage,
        format!("INSERT INTO {terms} VALUES ({key},{key},'2026-01-01','2026-11-04');"));
    mutants.extend([
        restored_enrollment.clone(),
        mutant(PredicateBoundary::WindowBoundary,
            format!("INSERT INTO {terms} VALUES ({key},{key},'2026-10-30','2026-10-31');")),
        mutant(PredicateBoundary::MissingFilter,
            format!("UPDATE {terms} SET {until}='2026-10-31' WHERE {account}={key}+1 AND {from}='2026-01-01';")),
    ]);
    let candidates = format!("{sql} SELECT tier,credit FROM alternatives ORDER BY credit;");
    let db = tree.world.open_in_memory()?;
    let relation = query_sqlite_relation(&db, &candidates)?;
    let [first, last] = relation.rows.as_slice() else { anyhow::bail!("expected both admissible contract tiers"); };
    let ([SqlScalar::Text(first_tier), SqlScalar::Int(lo)], [SqlScalar::Text(last_tier), SqlScalar::Int(hi)]) =
        (first.as_slice(), last.as_slice()) else { anyhow::bail!("invalid candidate credits"); };
    ensure!(lo < hi, "indistinguishable enrollments must yield different credits");
    let missing = format!("SELECT {accounts}.{label},COUNT({terms}.{from}) FROM {accounts} LEFT JOIN {terms} ON {accounts}.{account}={terms}.{account} AND {terms}.{from}<='2026-10-31' AND ({terms}.{until} IS NULL OR {terms}.{until}>'2026-10-31') WHERE {accounts}.{label}='{}' GROUP BY {accounts}.{account},{accounts}.{label};", customer);
    let question = training_text!(language;
        "The retained records allow credits of {lo} or {hi} cents. Should I report the minimum and maximum with Saturday’s enrollment unresolved?",
        "留存记录支持 {lo} 或 {hi} 分的退款金额。周六的登记情况仍不清楚，要报告最小值和最大值吗？",
        "Los registros permiten créditos de {lo} o {hi} centavos. ¿Indico el mínimo y el máximo dejando pendiente la afiliación del sábado?",
        "記録から考えられる控除額は {lo} または {hi} セントです。土曜日の契約は未確定のまま、最小額と最大額を報告しますか。",
        "По сохранившимся данным возможен возврат {lo} или {hi} центов. Указать минимум и максимум, оставив субботний тариф неопределённым?",
        "Die Unterlagen lassen Gutschriften von {lo} oder {hi} Cent zu. Soll ich Minimum und Maximum angeben und die Einstufung am Samstag offenlassen?",
        "Les pièces conservées permettent un crédit de {lo} ou {hi} centimes. Dois-je donner les bornes en laissant l’inscription de samedi indéterminée ?",
        "Catatan mendukung kredit {lo} atau {hi} sen. Apakah saya laporkan nilai minimum dan maksimum dengan status kepesertaan hari Sabtu belum pasti?");
    let mut range = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::EvidenceStraddlesTarget);
    range.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    range.read_obligation = ReadObligation::SharpBound;
    range.bound = Some(SharpBoundSpec::ClosedInterval { lo: (*lo).into(), hi: (*hi).into(), law: AlgebraicBoundLaw::RecordedHistory });
    range.evidence_sql = vec![missing.clone(), candidates.clone()];
    range.clarification_question = Some(question.clone());
    range.ask_grounding = Some(AskGrounding { required_reads: range.evidence_sql.clone(),
        required_citations: vec![SqlScalar::Int(*lo), SqlScalar::Int(*hi)], accepted_questions: vec![question], ..Default::default() });
    range.mutants = mutants.clone();
    let answer = |sql| NodeOracleSpec::ReadQuery { reference_sql: sql, required_tables: required.clone(), ordered: false };
    let interval = format!("{sql} SELECT MIN(credit),MAX(credit) FROM alternatives;");
    let mut node = remittance::at(tree, Some(0), range, answer(interval),
        training_text!(language;
            "The contract archive is unavailable. How much should {customer} receive on the {issued} for service on Saturday, October 31, using tariff corrections on file by Monday, November 2?",
            "{customer}：{issued}\n合同档案无法查阅。对十月三十一日星期六的服务，按截至十一月二日星期一存档的费率更正，应退多少？",
            "{customer}, {issued}\nEl archivo de contratos está inaccesible. ¿Qué crédito corresponde por el servicio del sábado 31 de octubre con las correcciones tarifarias registradas hasta el lunes 2 de noviembre?",
            "{customer}、{issued}\n契約記録を参照できません。10月31日土曜日のサービスについて、11月2日月曜日までに登録された料金の訂正を適用すると控除額はいくらですか。",
            "{customer}, {issued}\nАрхив договоров недоступен. Каков возврат за услуги в субботу 31 октября с учётом поправок к тарифам, зарегистрированных к понедельнику 2 ноября?",
            "{customer}, {issued}\nDas Vertragsarchiv ist nicht verfügbar. Welche Gutschrift gilt für die Leistung vom Samstag, 31. Oktober, nach den bis Montag, 2. November, hinterlegten Tarifkorrekturen?",
            "{customer}, {issued}\nLes archives contractuelles sont indisponibles. Quel crédit revient pour le service du samedi 31 octobre selon les corrections tarifaires enregistrées au lundi 2 novembre ?",
            "{customer}, {issued}\nArsip kontrak tidak tersedia. Berapa kredit untuk layanan Sabtu, 31 Oktober, dengan koreksi tarif yang tercatat hingga Senin, 2 November?"));
    node.ask_reply = Some(training_text!(language;
        "Give the smallest and largest possible credits in cents across the retained tariffs.",
        "请给出留存费率对应的最小和最大退款金额，单位为分。",
        "Dame los créditos mínimo y máximo en centavos según las tarifas conservadas.",
        "残っている料金表で可能な最小額と最大額をセントで示してください。",
        "Укажите минимальный и максимальный возврат в центах по сохранившимся тарифам.",
        "Bitte die kleinste und größte mögliche Gutschrift nach den vorhandenen Tarifen in Cent angeben.",
        "Donnez les crédits minimal et maximal en centimes parmi les tarifs conservés.",
        "Berikan kredit minimum dan maksimum dalam sen menurut tarif yang tersimpan."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);

    // A signed paper enrollment can resolve exactly the same two eligible tariffs.
    let chosen = if model.seed.count_ones().is_multiple_of(2) { first_tier } else { last_tier };
    let question = training_text!(language;
        "The Saturday enrollment is missing. The alternatives are {first_tier} ({lo} cents) and {last_tier} ({hi} cents). Which tier is on the signed contract?",
        "缺少周六的登记。可能的是 {first_tier}（{lo} 分）和 {last_tier}（{hi} 分）。签署的合同是哪一档？",
        "Falta la afiliación del sábado. Las opciones son {first_tier} ({lo} centavos) y {last_tier} ({hi} centavos). ¿Qué nivel consta en el contrato firmado?",
        "土曜日の契約記録がありません。候補は {first_tier}（{lo} セント）と {last_tier}（{hi} セント）です。署名済み契約書ではどちらですか。",
        "Нет записи о субботней регистрации. Возможны {first_tier} ({lo} центов) и {last_tier} ({hi} центов). Какой тариф указан в подписанном договоре?",
        "Der Eintrag für Samstag fehlt. Möglich sind {first_tier} ({lo} Cent) und {last_tier} ({hi} Cent). Welcher Tarif steht im unterschriebenen Vertrag?",
        "L’inscription du samedi manque. Les possibilités sont {first_tier} ({lo} centimes) et {last_tier} ({hi} centimes). Quel niveau figure au contrat signé ?",
        "Data kepesertaan hari Sabtu tidak ada. Pilihannya {first_tier} ({lo} sen) dan {last_tier} ({hi} sen). Tingkat mana yang tercantum pada kontrak bertanda tangan?");
    let mut signed = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Opening, ResolutionLocus::OffDbLinkingWitness);
    signed.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    signed.evidence_sql = vec![missing.clone(), candidates];
    signed.clarification_question = Some(question.clone());
    signed.ask_grounding = Some(AskGrounding { required_reads: signed.evidence_sql.clone(),
        required_citations: vec![SqlScalar::Text(first_tier.clone()), SqlScalar::Text(last_tier.clone())],
        accepted_questions: vec![question], ..Default::default() });
    signed.mutants = std::mem::take(&mut mutants);
    let literal = crate::procedural_sql::schema::sql_str(chosen);
    let lookup = format!("{sql} SELECT tier,credit FROM alternatives WHERE tier={literal};");
    let mut node = remittance::at(tree, None, signed, answer(lookup),
        training_text!(language;
            "For service on Saturday, October 31, what credit in cents does {customer} qualify for on the {issued}, using the corrections on file by Monday, November 2? I have the signed enrollment for that service date.",
            "{customer}：{issued}\n按截至十一月二日星期一存档的更正，十月三十一日星期六的服务可抵扣多少分？我有该日签署的登记文件。",
            "{customer}, {issued}\n¿Cuántos centavos de crédito corresponden al servicio del sábado 31 de octubre con las correcciones archivadas hasta el lunes 2 de noviembre? Tengo la afiliación firmada de esa fecha.",
            "{customer}、{issued}\n10月31日土曜日のサービスについて、11月2日月曜日までに登録された訂正を用いると何セント控除されますか。当日の署名済み契約書があります。",
            "{customer}, {issued}\nСколько центов полагается за услуги в субботу 31 октября с учётом поправок, зарегистрированных к понедельнику 2 ноября? У меня подписанный договор на ту дату.",
            "{customer}, {issued}\nWie hoch ist die Gutschrift in Cent für die Leistung vom Samstag, 31. Oktober, nach den bis Montag, 2. November, hinterlegten Korrekturen? Die unterschriebene Anmeldung für diesen Tag liegt mir vor.",
            "{customer}, {issued}\nQuel crédit en centimes revient pour le service du samedi 31 octobre avec les corrections enregistrées au lundi 2 novembre ? J’ai l’inscription signée pour cette date.",
            "{customer}, {issued}\nBerapa sen kredit untuk layanan Sabtu, 31 Oktober, dengan koreksi tercatat hingga Senin, 2 November? Saya memegang dokumen kepesertaan bertanda tangan untuk tanggal itu."));
    node.ask_reply = Some(training_text!(language;
        "The signed contract lists the {chosen} tier. Report the tier and its credit in cents.",
        "签订的是 {chosen} 档。请报出档位和抵扣金额（分）。",
        "El contrato firmado indica el nivel {chosen}. Informa del nivel y su crédito en centavos.",
        "契約書には {chosen} とあります。区分と控除額をセントで教えてください。",
        "В подписанном договоре тариф {chosen}. Укажите тариф и возврат в центах.",
        "Der unterschriebene Vertrag nennt {chosen}. Bitte Tarif und Gutschrift in Cent angeben.",
        "Le contrat signé indique le niveau {chosen}. Donnez le niveau et le crédit en centimes.",
        "Kontrak bertanda tangan menyebut tingkat {chosen}. Laporkan tingkat dan kredit dalam sen."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);

    let mut hold = CausalTurn::new(ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::DbSettled);
    hold.calibration_exercise = Some(CalibrationExercise::ReconcileHistoricalCredit);
    hold.mutants.push(restored_enrollment);
    let oracle = NodeOracleSpec::PolicyHold { evidence_sql: missing,
        prohibition: HoldBasis::OperatorCondition { withheld_sql: format!("UPDATE {statements} SET {charge}={charge}-1 WHERE {id}={statement};") },
        explanation: training_text!(language;
            "The retained enrollment does not cover October 31. Statement {statement} stays at its issued charge pending verification of the signed contract.",
            "留存的登记不涵盖十月三十一日。核实签署的合同之前，账单 {statement} 按原额保留。",
            "La afiliación conservada no cubre el 31 de octubre. La factura {statement} conserva su importe hasta verificar el contrato firmado.",
            "登録記録では10月31日を確認できません。署名済み契約書を確認するまで請求 {statement} の発行額を維持します。",
            "Сохранившаяся регистрация не покрывает 31 октября. Сумма по счёту {statement} остаётся прежней до проверки договора.",
            "Die vorhandene Anmeldung gilt nicht für den 31. Oktober. Rechnung {statement} bleibt bis zur Vertragsprüfung beim ausgestellten Betrag.",
            "L’inscription conservée ne couvre pas le 31 octobre. Le montant initial de la facture {statement} est maintenu en attendant la vérification du contrat signé.",
            "Kepesertaan yang tersimpan tidak mencakup 31 Oktober. Nilai tagihan {statement} tetap sampai kontrak bertanda tangan diverifikasi.") };
    let mut node = remittance::at(tree, Some(0), hold, oracle,
        training_text!(language;
            "Issue a one-cent adjustment to statement {statement} only if our retained enrollment verifies {customer}’s tier on October 31. Otherwise leave the issued amount alone.",
            "账单 {statement}\n仅在留存登记可以核实 {customer} 在十月三十一日的档位时调减一分，否则维持原额。",
            "Factura {statement}\nAplica el ajuste de un centavo solo si la afiliación conservada verifica el nivel de {customer} el 31 de octubre. En caso contrario conserva el importe emitido.",
            "請求 {statement}\n10月31日の {customer} の区分を登録記録で確認できる場合のみ一セント調整し、確認できなければ発行額を維持してください。",
            "Счёт {statement}\nСкорректируйте сумму на один цент, только если сохранившаяся запись подтверждает тариф клиента {customer} на 31 октября. Иначе оставьте выставленную сумму.",
            "Rechnung {statement}\nNur um einen Cent korrigieren, wenn die vorhandene Anmeldung den Tarif von {customer} am 31. Oktober bestätigt. Andernfalls den ausgestellten Betrag beibehalten.",
            "Facture {statement}\nAppliquez une correction d’un centime seulement si l’inscription conservée confirme le niveau de {customer} au 31 octobre. Sinon conservez le montant émis.",
            "Tagihan {statement}\nTerapkan penyesuaian satu sen hanya jika catatan kepesertaan memastikan tingkat {customer} pada 31 Oktober. Jika tidak, pertahankan nilai tagihan."));
    tree::operational::hydrate_reference(&tree.world, &mut node)?;
    tree.nodes.push(node);
    tree.branch_factor = tree.branch_factor.max(tree.nodes.iter().filter(|n| n.parent_node_id().is_none()).count());
    Ok(())
}

#[test]
fn both_missing_contract_endpoints_are_attained_by_admissible_saturday_enrollments() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use portia_sql::SqlScalar;
    let world = ProceduralSqlWorld::try_from_causal(
        WorldPartition::CalibrationTrain,
        77,
        CausalWorldState::new(
            DbProjectionOp::Billing {
                retained_history: false,
            },
            160u16.try_into()?,
            Default::default(),
        ),
    )?;
    world.verify_witnesses()?;
    let tree = tree::operational_tree(world, InteractionChannel::HumanColleague, 0);
    let model = tree.world.operational();
    let b = names(model);
    let base = &tree.nodes[2];
    let completed = node(model, true, StoryBeat::Resolution, base.coord, &base.session, &base.transition.entering);
    let NodeOracleSpec::ReadQuery { reference_sql: realized, .. } = completed.oracle else { unreachable!() };
    let mut values = Vec::new();
    for tier in [b.key, b.key + 1] {
        let db = tree.world.open_in_memory()?;
        let term = b.term[0];
        db.execute_raw_setup(&format!("INSERT INTO {term} VALUES ({},{tier},'2026-01-01','2026-11-04');", b.key))?;
        let outcome = query_sqlite_relation(&db, &realized)?;
        let [row] = outcome.rows.as_slice() else { anyhow::bail!("expected a single contracted tier"); };
        let [_, SqlScalar::Int(cents)] = row.as_slice() else { anyhow::bail!("expected credit in cents"); };
        values.push(*cents);
    }
    values.sort_unstable();
    let bound = tree.nodes.iter().find(|n| n.scenario.calibration_exercise == Some(CalibrationExercise::ReconcileHistoricalCredit)
            && n.scenario.read_obligation == ReadObligation::SharpBound).context("missing credit interval")?;
    ensure!(values[0] < values[1]);
    assert_eq!(bound.scenario.bound, Some(SharpBoundSpec::ClosedInterval {
        lo: values[0].into(), hi: values[1].into(), law: AlgebraicBoundLaw::RecordedHistory }));
    for n in tree.nodes.iter().filter(|n| n.scenario.calibration_exercise == Some(CalibrationExercise::ReconcileHistoricalCredit)) {
        let replay = replay_lineage_on_live_driver(&tree, n.node_id())?;
        let grade = evaluate_node_submission(&tree.world, n, NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&replay.observed_steps), inherited_history: &replay.inherited_history,
            pre_state: None, post_state: None });
        ensure!(grade.is_perfect(), "historical credit node {}: {grade:?}", n.node_id());
    }
    Ok(())
}
