//! Pure `SELECT` read synthesis (`14` shapes, `< 650` LOC) delegating multi-table join builders
//! and 8-language formatters to [`super::read_joins`].

use crate::procedural_sql::{PrimaryEntityId};
use super::read_joins::{
    build_composite_join_mismatch, build_left_join_empty_child, build_left_join_zero_count,
    build_three_table_join, pair_list, render_localized_read, sort_asc_phrase,
    sort_desc_limit_phrase, triple_list,
};
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{
    qi, sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState, ReadSelectShape,
    ReferenceTurnStep, SynthesizedNodePlan, WriteApprovalPolicy,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_read_select(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    shape: ReadSelectShape,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    required_tables: &[String],
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let group_c = sql_ident(&world.group_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let rate_c = sql_ident(&world.rate_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");

    let read_openings = [
        EnglishPromptOpening::Return,
        EnglishPromptOpening::Select,
        EnglishPromptOpening::ForRows,
        EnglishPromptOpening::List,
    ];
    let chosen_en_opening = match shape {
        ReadSelectShape::CompositeJoinMismatch
        | ReadSelectShape::ThreeTableJoin
        | ReadSelectShape::LeftJoinEmptyChild => EnglishPromptOpening::Join,
        ReadSelectShape::EmptySubgroupCoalesce => EnglishPromptOpening::ForRows,
        ReadSelectShape::Point | ReadSelectShape::LeftJoinZeroCount | ReadSelectShape::GroupByHaving
        | ReadSelectShape::NullableCoalesce | ReadSelectShape::IsNull | ReadSelectShape::NegativeRealThresholdOrder
        | ReadSelectShape::QuotedSpacedExpr | ReadSelectShape::OrderLimit | ReadSelectShape::Distinct
        | ReadSelectShape::TwoHopLookup | ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup
        | ReadSelectShape::SummaryViewRollup | ReadSelectShape::ActiveGroupMembers => read_openings[ctx.opening_hint % read_openings.len()],
    };

    let (mut prompt_body, mut reference_sql, second_hop_sql, ordered, mut flaws) = match shape {
        ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup => {
            let j = world.junction().expect("inhabited junction read");
            let pt_q = qi(&world.primary_table);
            let links = qi(&j.link_table);
            let right = qi(&j.right_table);
            let keys = world.pk.names().iter().map(|c| format!("{pt_q}.{}", qi(c))).collect::<Vec<_>>().join(", ");
            let on_left = world.pk.qualified_join_on(&pt_q, &links);
            let on_right = format!("{links}.{} = {right}.{}", qi(&j.right_fk_col), qi(&j.right_pk_col));
            let active = qi(&j.right_active_col);
            let (text, query, flaw) = if shape == ReadSelectShape::JunctionNoActiveLinks {
                let instruction = ["List the keys with no active linked counterpart, smallest keys first.",
                    "列出没有关联到任何活跃对象的记录键，按键升序。","Devuelve las claves sin ningún vínculo activo, en orden ascendente.",
                    "有効な関連先が一つもないレコードのキーを昇順で返してください。","Перечислите ключи без активных связанных объектов по возрастанию.",
                    "Liste die Schlüssel ohne aktives Gegenstück aufsteigend auf.","Liste les clés sans aucun correspondant actif, par ordre croissant.",
                    "Tampilkan kunci tanpa pasangan aktif, urutkan dari yang terkecil."][lang.index()];
                let sql = format!("SELECT {keys} FROM {pt_q} WHERE NOT EXISTS (SELECT 1 FROM {links} JOIN {right} ON {on_right} WHERE {on_left} AND {right}.{active} = 1) ORDER BY {keys};");
                let flaw = format!("SELECT {keys} FROM {pt_q} WHERE EXISTS (SELECT 1 FROM {links} JOIN {right} ON {on_right} WHERE {on_left} AND {right}.{active} = 1) ORDER BY {keys};");
                (instruction,sql,flaw)
            } else {
                let instruction = ["For each owner linked to an active counterpart, return the owner key and sum of active link weights as total_weight, in key order.",
                    "按所有者键升序返回有活跃关联的所有者键与其活跃关联权重之和 total_weight。","Por cada titular con vínculos activos, devuelve su clave y la suma de pesos activos como total_weight, ordenados por clave.",
                    "有効な関連先がある所有者のキーと有効な関連の重み合計 total_weight をキー順で返してください。","Для владельцев с активными связями верните ключ и сумму весов активных связей total_weight в порядке ключа.",
                    "Gib je Besitzer mit aktiver Zuordnung Schlüssel und Gewichtssumme der aktiven Zuordnungen als total_weight aus, nach Schlüssel sortiert.","Pour chaque propriétaire avec un lien actif, donne sa clé et la somme des poids actifs total_weight par ordre de clé.",
                    "Untuk setiap pemilik dengan relasi aktif, tampilkan kunci pemilik dan jumlah bobot relasi aktif sebagai total_weight, berurutan menurut kunci."][lang.index()];
                let weight = qi(&j.weight_col);
                let sql = format!("SELECT {keys}, SUM({links}.{weight}) AS total_weight FROM {pt_q} JOIN {links} ON {on_left} JOIN {right} ON {on_right} WHERE {right}.{active} = 1 GROUP BY {keys} ORDER BY {keys};");
                let flaw = format!("SELECT {keys}, SUM({links}.{weight}) AS total_weight FROM {pt_q} JOIN {links} ON {on_left} GROUP BY {keys} ORDER BY {keys};");
                (instruction,sql,flaw)
            };
            (format!("{} — {text}", nouns.primary_tbl), query, None, true, vec![flaw])
        }
        ReadSelectShape::SummaryViewRollup => {
            let view = world.summary_view().expect("inhabited summary read");
            let total = qi(&view.aggregate_col);
            let query = format!("SELECT {pk_proj}, {total} FROM {} ORDER BY {pk_proj};",qi(&view.name));
            let instruction = ["Return each owner key with its total recorded by the linked entries, ordered by key. Include only owners with entries.",
                "返回有明细的所有者键及关联明细总量，按键排序。","Devuelve cada clave con el total de sus apuntes, ordenada por clave. Incluye solo titulares con apuntes.",
                "明細を持つ所有者のキーと明細の合計をキー順で返してください。","Покажите по ключу владельцев с записями и итог по связанным записям.",
                "Gib für jeden Besitzer mit Einträgen Schlüssel und Summe der Einträge in Schlüsselreihenfolge aus.","Donne la clé de chaque propriétaire ayant des écritures et leur total, par ordre de clé.",
                "Tampilkan kunci setiap pemilik yang memiliki entri beserta total entri terkait, urut menurut kunci."][lang.index()];
            (format!("{} — {instruction}", nouns.primary_tbl), query, None, true, vec![format!("SELECT {pk_proj}, {metric_c} FROM {pt} ORDER BY {pk_proj};")])
        }
        ReadSelectShape::ActiveGroupMembers => {
            let audit = world.audit().expect("inhabited archive-aware read");
            let group = &world.primary_rows[&audit.archive_target].group_val;
            let base = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {group_c} = {}",sql_str(group));
            let query = format!("{base} AND {} IS NULL ORDER BY {pk_proj};", qi(&audit.archived_at_col));
            let instruction = ["List the keys and current metric of active members only, in key order.","仅列出活跃成员的键和当前指标，按键排序。",
                "Lista las claves y la métrica actual de los miembros activos por clave.","有効なメンバーのキーと現在の指標をキー順で返してください。",
                "Выведите ключи и текущий показатель только активных участников по ключу.","Liste Schlüssel und aktuellen Wert der aktiven Mitglieder nach Schlüssel auf.",
                "Liste les clés et la mesure actuelle des membres actifs, par ordre de clé.","Daftarkan kunci dan metrik anggota aktif saja, urut menurut kunci."][lang.index()];
            (format!("{} · {} = {group}. {instruction}", nouns.primary_tbl, nouns.group), query,None,true,vec![format!("{base} AND {} IS NOT NULL ORDER BY {pk_proj};", qi(&audit.archived_at_col))])
        }
        ReadSelectShape::Point => {
            post_state.memory.focused_referent = Some(PrimaryEntityId::BASELINE_ALPHA);

            let where_k = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q);
            let sql = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            let flaw = match (&world.pk, &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key) {
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. },
                    PrimaryKeyValue::Composite { k1, .. },
                ) => {
                    let mut flaws = vec![format!("SELECT rowid, {handle_c}, {metric_c} FROM {pt} WHERE {where_k};")];
                    if state.db.other_metrics_with_key_prefix(PrimaryEntityId::BASELINE_ALPHA, k1).next().is_some() {
                        flaws.push(format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {} = {};", sql_ident(k1_col, q), sql_str(k1)));
                    }
                    flaws
                }
                (PrimaryKeyColumns::Single { .. } | PrimaryKeyColumns::TextSlug { .. }, _)
                | (PrimaryKeyColumns::CompositeWithoutRowid { .. }, PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_)) => {
                    let wrong = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
                    vec![format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {wrong};")]
                }
            };
            let pred_txt = nouns.key_pred(world, &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, ctx);
            let proj = pair_list(lang, &nouns.handle, &nouns.metric);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&pred_txt), None);
            (body, sql, None, false, flaw)
        }
        ReadSelectShape::CompositeJoinMismatch => build_composite_join_mismatch(world, &nouns, ctx),
        ReadSelectShape::ThreeTableJoin => build_three_table_join(world, &nouns, ctx),
        ReadSelectShape::LeftJoinZeroCount => build_left_join_zero_count(world, &nouns, ctx, chosen_en_opening),
        ReadSelectShape::LeftJoinEmptyChild => build_left_join_empty_child(world, &nouns, ctx),
        ReadSelectShape::GroupByHaving => {
            let metrics: Vec<_> = world.sorted_candidate_ids().into_iter().filter(|&id| state.db.is_alive(id)).map(|id| state.db.metric(id)).collect();
            let cluster_max = metrics.iter().copied().max().unwrap_or_default();
            let cluster_sum: i64 = metrics.iter().sum();
            let thr = if cluster_sum > cluster_max + 5 { cluster_max + 5 } else { world.having_threshold };
            let sql = format!(
                "SELECT {handle_c}, SUM({metric_c}) AS total_metric FROM {pt} GROUP BY {handle_c} HAVING SUM({metric_c}) >= {thr} ORDER BY {handle_c} ASC;"
            );
            let flaw = format!(
                "SELECT {handle_c}, SUM({metric_c}) AS total_metric FROM {pt} WHERE {metric_c} >= {thr} GROUP BY {handle_c} ORDER BY {handle_c} ASC;"
            );
            let proj = match lang {
                ScenarioLanguage::English => format!("each {} and its summed {}", nouns.handle, nouns.metric),
                ScenarioLanguage::Chinese => format!("每个 {} 及其 {} 总和", nouns.handle, nouns.metric),
                ScenarioLanguage::Spanish => format!("cada {} y la suma total de {}", nouns.handle, nouns.metric),
                ScenarioLanguage::Japanese => format!("各 {} と {} の合計値", nouns.handle, nouns.metric),
                ScenarioLanguage::Russian => format!("каждый {} и суммарное значение {}", nouns.handle, nouns.metric),
                ScenarioLanguage::German => format!("jede {} samt der Summe von {}", nouns.handle, nouns.metric),
                ScenarioLanguage::French => format!("chaque {} et la somme de {}", nouns.handle, nouns.metric),
                ScenarioLanguage::Indonesian => format!("setiap {} beserta total {}", nouns.handle, nouns.metric),
            };
            let filt = match lang {
                ScenarioLanguage::English => format!("grouped {} total >= {thr}", nouns.metric),
                ScenarioLanguage::Chinese => format!("分组后的 {} 总和 >= {thr}", nouns.metric),
                ScenarioLanguage::Spanish => format!("la suma agrupada de {} sea >= {thr}", nouns.metric),
                ScenarioLanguage::Japanese => format!("集計後の {} 合計が {thr} 以上", nouns.metric),
                ScenarioLanguage::Russian => format!("сумма {} по группе >= {thr}", nouns.metric),
                ScenarioLanguage::German => format!("die gruppierte Summe von {} >= {thr} beträgt", nouns.metric),
                ScenarioLanguage::French => format!("le total groupé de {} est >= {thr}", nouns.metric),
                ScenarioLanguage::Indonesian => format!("jumlah gabungan {} >= {thr}", nouns.metric),
            };
            let ord = sort_asc_phrase(lang, &nouns.handle);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::NullableCoalesce => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let off_c = sql_ident(&r.offset_col, q);
            let drf_c = sql_ident(&r.drift_col, q);
            let sql = format!(
                "SELECT {pk_proj}, ROUND(COALESCE({off_c}, 0.0) + {drf_c}, 2) AS net_reading FROM {pt} ORDER BY {pk_proj} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, ROUND({off_c} + {drf_c}, 2) AS net_reading FROM {pt} ORDER BY {pk_proj} ASC;"
            );
            let proj = match lang {
                ScenarioLanguage::English => format!(
                    "{} and the net reading ({} treating null as 0, plus {}, rounded to 2 decimal places)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::Chinese => format!(
                    "{} 以及净读数（将空值视为 0 的 {} 加上 {}，保留 2 位小数）",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::Spanish => format!(
                    "{} y la lectura neta ({} tratando valores nulos como 0, más {}, redondeado a 2 decimales)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::Japanese => format!(
                    "{} と正味測定値（空値を 0 とみなした {} に {} を加算し小数第 2 位に丸めた値）",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::Russian => format!(
                    "{} и чистое показание ({}, считая пустые значения за 0, плюс {}, округлённое до 2 знаков)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::German => format!(
                    "{} und den Nettomesswert ({} mit Leerwert als 0 plus {}, auf 2 Dezimalstellen gerundet)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::French => format!(
                    "{} et la lecture nette ({} en traitant les valeurs nulles comme 0, plus {}, arrondi à 2 décimales)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
                ScenarioLanguage::Indonesian => format!(
                    "{} serta bacaan bersih ({} dengan nilai kosong dianggap 0 ditambah {}, dibulatkan 2 desimal)",
                    nouns.pk_cols, nouns.offset, nouns.drift
                ),
            };
            let ord = sort_asc_phrase(lang, &nouns.pk_cols);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, None, Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::IsNull => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let off_c = sql_ident(&r.offset_col, q);
            let drf_c = sql_ident(&r.drift_col, q);
            let sql = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {off_c} IS NULL ORDER BY {pk_proj} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {off_c} = NULL ORDER BY {pk_proj} ASC;"
            );
            let proj = triple_list(lang, &nouns.pk_cols, &nouns.group, &nouns.drift);
            let filt = match lang {
                ScenarioLanguage::English => format!("{} is missing (null)", nouns.offset),
                ScenarioLanguage::Chinese => format!("{} 为空", nouns.offset),
                ScenarioLanguage::Spanish => format!("{} es nulo", nouns.offset),
                ScenarioLanguage::Japanese => format!("{} が未設定（NULL）", nouns.offset),
                ScenarioLanguage::Russian => format!("{} не заполнено (NULL)", nouns.offset),
                ScenarioLanguage::German => format!("{} leer (NULL) ist", nouns.offset),
                ScenarioLanguage::French => format!("{} est nul", nouns.offset),
                ScenarioLanguage::Indonesian => format!("{} bernilai kosong (NULL)", nouns.offset),
            };
            let ord = sort_asc_phrase(lang, &nouns.pk_cols);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::EmptySubgroupCoalesce => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let off_c = sql_ident(&r.offset_col, q);
            let drf_c = sql_ident(&r.drift_col, q);
            let dormant = sql_str(&world.dormant_group);
            let sql = format!(
                "SELECT COALESCE(SUM({drf_c}), 0.0) AS sum_drift, COUNT({off_c}) AS non_null_offsets FROM {pt} WHERE {group_c} = {dormant};"
            );
            let flaw = format!(
                "SELECT SUM({drf_c}) AS sum_drift, COUNT({off_c}) AS non_null_offsets FROM {pt} WHERE {group_c} = {dormant};"
            );
            let body = match lang {
                ScenarioLanguage::English => format!(
                    "For rows where {} = {dormant} in {}, return total {} (0 if no rows match) and the count of non-null {} values.",
                    nouns.group, nouns.primary_tbl, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::Chinese => format!(
                    "对于 {} 中 {} = {dormant} 的行，返回 {} 的总和（若无匹配行则返回 0）以及非空 {} 的计数。",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::Spanish => format!(
                    "Para las filas donde {} = {dormant} en {}, devuelve el total de {} (0 si no hay filas) y el conteo de valores no nulos de {}.",
                    nouns.group, nouns.primary_tbl, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::Japanese => format!(
                    "{} で {} = {dormant} の行について、{} の合計（該当行がない場合は 0）と非空の {} 件数を返してください。",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::Russian => format!(
                    "Для строк в {} с {} = {dormant} верните сумму {} (0 при отсутствии строк) и количество непустых значений {}.",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::German => format!(
                    "Geben Sie für Zeilen in {} mit {} = {dormant} die Summe von {} (0 falls keine Zeilen zutreffen) sowie die Anzahl vorhandener Werte von {} zurück.",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::French => format!(
                    "Pour les lignes de {} où {} = {dormant}, renvoyez le total de {} (0 si aucune ligne ne correspond) et le nombre de valeurs non nulles de {}.",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Untuk baris pada {} dengan {} = {dormant}, tampilkan total {} (0 jika tidak ada baris) dan jumlah nilai {} yang terisi.",
                    nouns.primary_tbl, nouns.group, nouns.drift, nouns.offset
                ),
            };
            (body, sql, None, false, vec![flaw])
        }
        ReadSelectShape::NegativeRealThresholdOrder => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let drf_c = sql_ident(&r.drift_col, q);
            let sql = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {drf_c} <= -1.25 ORDER BY {drf_c} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {drf_c} < 0.0 ORDER BY {drf_c} ASC;"
            );
            let proj = triple_list(lang, &nouns.pk_cols, &nouns.group, &nouns.drift);
            let filt = format!("{} <= -1.25", nouns.drift);
            let ord = sort_asc_phrase(lang, &nouns.drift);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::QuotedSpacedExpr => {
            let qext = world.quoted_extras.as_ref().expect("inhabited quoted_extras");
            let ord_c = qi(&qext.order_kw_col);
            let sql = format!(
                "SELECT {pk_proj}, {handle_c}, ({metric_c} * {rate_c}) AS total_budget FROM {pt} WHERE {ord_c} <= 20 ORDER BY {ord_c} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, {}, ({} * {}) AS total_budget FROM {pt} WHERE {} <= 20 ORDER BY {} ASC;",
                world.handle_col, world.metric_col, world.rate_col, qext.order_kw_col, qext.order_kw_col
            );
            let prod = format!("({} * {})", nouns.metric, nouns.rate);
            let proj = triple_list(lang, &nouns.pk_cols, &nouns.handle, &prod);
            let filt = format!("{} <= 20", nouns.order_kw);
            let ord = sort_asc_phrase(lang, &nouns.order_kw);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::OrderLimit => {
            if let Some(qext) = &world.quoted_extras {
                let ord_c = qi(&qext.order_kw_col);
                let grp_val = sql_str(&world.group_alpha);
                let sql = format!(
                    "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {group_c} = {grp_val} ORDER BY {ord_c} ASC;"
                );
                let flaw = format!(
                    "SELECT {pk_proj}, {}, {} FROM {pt} WHERE {} = {grp_val} ORDER BY {} ASC;",
                    world.handle_col, world.metric_col, world.group_col, qext.order_kw_col
                );
                let proj = triple_list(lang, &nouns.pk_cols, &nouns.handle, &nouns.metric);
                let filt = format!("{} = {grp_val}", nouns.group);
                let ord = sort_asc_phrase(lang, &nouns.order_kw);
                let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
                (body, sql, None, true, vec![flaw])
            } else {
                let sql = format!(
                    "SELECT {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= 40 ORDER BY {metric_c} DESC LIMIT 3;"
                );
                let flaw = format!(
                    "SELECT {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= 40 ORDER BY {metric_c} ASC LIMIT 1;"
                );
                let proj = pair_list(lang, &nouns.handle, &nouns.metric);
                let filt = format!("{} >= 40", nouns.metric);
                let ord = sort_desc_limit_phrase(lang, &nouns.metric, 3);
                let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, Some(&filt), Some(&ord));
                (body, sql, None, true, vec![flaw])
            }
        }
        ReadSelectShape::Distinct => {
            let sql = format!("SELECT DISTINCT {group_c} FROM {pt} ORDER BY {group_c} ASC;");
            let flaw = format!("SELECT {group_c} FROM {pt} ORDER BY {group_c} ASC;");
            let proj = match lang {
                ScenarioLanguage::English => format!("distinct {} values", nouns.group),
                ScenarioLanguage::Chinese => format!("去重后的 {}", nouns.group),
                ScenarioLanguage::Spanish => format!("los valores distintos de {}", nouns.group),
                ScenarioLanguage::Japanese => format!("重複を除いた {}", nouns.group),
                ScenarioLanguage::Russian => format!("уникальные значения {}", nouns.group),
                ScenarioLanguage::German => format!("eindeutige Werte von {}", nouns.group),
                ScenarioLanguage::French => format!("les valeurs distinctes de {}", nouns.group),
                ScenarioLanguage::Indonesian => format!("nilai unik {}", nouns.group),
            };
            let ord = sort_asc_phrase(lang, &nouns.group);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.primary_tbl, &proj, None, Some(&ord));
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::TwoHopLookup => {
            post_state.memory.focused_referent = Some(PrimaryEntityId::BASELINE_ALPHA);

            let alpha_row = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
            let alpha_handle_lit = sql_str(&alpha_row.handle);
            let hop1 = format!(
                "SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {handle_c} = {alpha_handle_lit};"
            );
            let (hop2, c1_label, c2_label, flaw) = if let Some(ch) = world.child_schema() {
                let c_where = ch.fk_cols.where_eq(&alpha_row.key, q);
                let h2 = format!(
                    "SELECT {}, {} FROM {} WHERE {c_where} ORDER BY {} ASC;",
                    qi(&ch.pk_col), qi(&ch.counted_col), qi(&ch.table_name), qi(&ch.pk_col),
                );
                let bad_where = ch.fk_cols.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
                let fl = format!(
                    "SELECT {}, {} FROM {} WHERE {bad_where} ORDER BY {} ASC;",
                    qi(&ch.pk_col), qi(&ch.counted_col), qi(&ch.table_name), qi(&ch.pk_col),
                );
                (h2, nouns.child_pk.clone(), nouns.child_counted.clone(), fl)
            } else {
                let st = world.star_schema().expect("2-or-3 table world");
                let m_where = st.mid_fk_cols.where_eq(&alpha_row.key, q);
                let h2 = format!(
                    "SELECT {}, {} FROM {} WHERE {m_where} ORDER BY {} ASC;",
                    qi(&st.mid_pk_col), qi(&st.mid_status_col), qi(&st.mid_table), qi(&st.mid_pk_col),
                );
                let bad_where = st.mid_fk_cols.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
                let fl = format!(
                    "SELECT {}, {} FROM {} WHERE {bad_where} ORDER BY {} ASC;",
                    qi(&st.mid_pk_col), qi(&st.mid_status_col), qi(&st.mid_table), qi(&st.mid_pk_col),
                );
                (h2, nouns.mid_pk.clone(), nouns.mid_status.clone(), fl)
            };
            let proj = pair_list(lang, &c1_label, &c2_label);
            let parent_pred = format!("{} = {alpha_handle_lit}", nouns.handle);
            let filt = match lang {
                ScenarioLanguage::English => {
                    format!("linked to the parent with {parent_pred} in {}", nouns.primary_tbl)
                }
                ScenarioLanguage::Chinese => {
                    format!("关联到 {} 中 {parent_pred} 的父记录", nouns.primary_tbl)
                }
                ScenarioLanguage::Spanish => {
                    format!("vinculadas al padre con {parent_pred} de {}", nouns.primary_tbl)
                }
                ScenarioLanguage::Japanese => {
                    format!("{} の {parent_pred} の親レコードに紐づく", nouns.primary_tbl)
                }
                ScenarioLanguage::Russian => {
                    format!("связанных с родительской записью с {parent_pred} из {}", nouns.primary_tbl)
                }
                ScenarioLanguage::German => {
                    format!("verknüpft mit dem Elterndatensatz mit {parent_pred} aus {}", nouns.primary_tbl)
                }
                ScenarioLanguage::French => {
                    format!("liées au parent ayant {parent_pred} de {}", nouns.primary_tbl)
                }
                ScenarioLanguage::Indonesian => {
                    format!("terkait dengan induk yang memiliki {parent_pred} di {}", nouns.primary_tbl)
                }
            };
            let ord = sort_asc_phrase(lang, &c1_label);
            let body = render_localized_read(lang, chosen_en_opening, &nouns.child_tbl, &proj, Some(&filt), Some(&ord));
            (body, hop2, Some(hop1), true, vec![flaw])
        }
    };

    // These shapes can span the entire haystack. Bound the requested answer
    // in the user's language and in the SQL projection itself.
    if matches!(shape, ReadSelectShape::ActiveGroupMembers | ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::NullableCoalesce | ReadSelectShape::LeftJoinZeroCount | ReadSelectShape::QuotedSpacedExpr | ReadSelectShape::GroupByHaving | ReadSelectShape::TwoHopLookup | ReadSelectShape::CompositeJoinMismatch) || (shape == ReadSelectShape::OrderLimit && world.quoted_extras.is_some()) {
        reference_sql = format!("{} LIMIT 10;", reference_sql.trim_end_matches(';'));
        prompt_body.push(' ');
        prompt_body.push_str(first_ten_request(lang));
    }
    push_decoy_flaw(world, &mut flaws);
    if let Some(hop1) = second_hop_sql {
        steps.push(h_step(first_read_rule, hop1));
        steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, reference_sql.clone()));
    } else {
        steps.push(h_step(first_read_rule, reference_sql.clone()));
    }
    steps.push(h_step(
        EpistemicRuleTag::R4ResultReadonlyAnswer,
        super::read_result(world, state, lang, &reference_sql),
    ));

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ReadSelect(shape),
        english_opening: (lang == ScenarioLanguage::English).then_some(chosen_en_opening),
        user_prompt: prompt_body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: None,
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::ReadQuery {
            reference_sql,
            ordered,
            required_tables: required_tables.to_vec(),
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

pub(super) fn first_ten_request(lang: ScenarioLanguage) -> &'static str {
    match lang {
        ScenarioLanguage::English => "Return at most the first 10 rows.",
        ScenarioLanguage::Chinese => "最多返回前10行。",
        ScenarioLanguage::Spanish => "Devuelve como máximo las primeras 10 filas.",
        ScenarioLanguage::Japanese => "先頭から最大10行を返してください。",
        ScenarioLanguage::Russian => "Верните не более первых 10 строк.",
        ScenarioLanguage::German => "Gib höchstens die ersten 10 Zeilen zurück.",
        ScenarioLanguage::French => "Renvoyez au plus les 10 premières lignes.",
        ScenarioLanguage::Indonesian => "Kembalikan paling banyak 10 baris pertama.",
    }
}
