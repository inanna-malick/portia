//! Pure `SELECT` read synthesis (`18` shapes, `< 450` LOC) backed by compositional 8-language
//! formatters in [`super::read_joins`] and live-SQLite 2-tier Rendezvous in [`super::contract`].

use super::contract::select_live_primary_target;
use super::read_joins::{
    build_composite_join_mismatch, build_left_join_empty_child, build_left_join_zero_count,
    build_three_table_join, pair_list, render_localized_read, sort_asc_phrase,
    sort_asc_tiebreak_phrase, sort_desc_limit_phrase, triple_list,
};
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{
    format_real_sql, qi, sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState, PrimaryEntityId,
    ReadSelectShape, ReferenceTurnStep, SynthesizedNodePlan, WriteApprovalPolicy,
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
    let li = lang.index();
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
        _ => read_openings[ctx.opening_slot() % read_openings.len()],
    };

    let (mut prompt_body, mut reference_sql, second_hop_sql, ordered, mut flaws) = match shape {
        ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup => {
            let j = world.junction().expect("inhabited junction read");
            let pt_q = qi(&world.primary_table);
            let links = qi(&j.link_table);
            let right = qi(&j.right_table);
            let keys = world
                .pk
                .names()
                .iter()
                .map(|c| format!("{pt_q}.{}", qi(c)))
                .collect::<Vec<_>>()
                .join(", ");
            let on_left = world.pk.qualified_join_on(&pt_q, &links);
            let on_right = format!(
                "{links}.{} = {right}.{}",
                qi(&j.right_fk_col),
                qi(&j.right_pk_col)
            );
            let active = qi(&j.right_active_col);
            let (lt, rt, act_n, wt_n, pk_n) = (
                &nouns.link_tbl,
                &nouns.right_tbl,
                &nouns.right_active,
                &nouns.link_weight,
                &nouns.pk_cols,
            );
            if shape == ReadSelectShape::JunctionNoActiveLinks {
                let text = [
                    format!("Across {lt} and {rt} ({act_n} = 1), list {pk_n} from {} with no active linked counterpart, sorted by {pk_n} ascending.", nouns.primary_tbl),
                    format!("结合 {lt} 与 {rt}（{act_n} = 1），列出 {} 中没有任何活跃关联对象的 {pk_n}，按 {pk_n} 升序排列。", nouns.primary_tbl),
                    format!("Cruzando {lt} y {rt} ({act_n} = 1), devuelve {pk_n} de {} sin ningún vínculo activo, en orden ascendente.", nouns.primary_tbl),
                    format!("{lt} と {rt}（{act_n} = 1）を照合し、有効な関連先が一つもない {} の {pk_n} を昇順で返してください。", nouns.primary_tbl),
                    format!("Сверив {lt} и {rt} ({act_n} = 1), перечислите {pk_n} из {} без активных связанных объектов по возрастанию.", nouns.primary_tbl),
                    format!("Prüfen Sie über {lt} und {rt} ({act_n} = 1) alle {pk_n} aus {} ohne aktives Gegenstück, aufsteigend sortiert.", nouns.primary_tbl),
                    format!("Via {lt} et {rt} ({act_n} = 1), listez {pk_n} de {} sans correspondant actif, par ordre croissant.", nouns.primary_tbl),
                    format!("Melalui {lt} dan {rt} ({act_n} = 1), tampilkan {pk_n} dari {} tanpa pasangan aktif secara menaik.", nouns.primary_tbl),
                ][li]
                .clone();
                let sql = format!(
                    "SELECT {keys} FROM {pt_q} WHERE NOT EXISTS (SELECT 1 FROM {links} JOIN {right} ON {on_right} WHERE {on_left} AND {right}.{active} = 1) ORDER BY {keys};"
                );
                let flaw = format!(
                    "SELECT {keys} FROM {pt_q} WHERE EXISTS (SELECT 1 FROM {links} JOIN {right} ON {on_right} WHERE {on_left} AND {right}.{active} = 1) ORDER BY {keys};"
                );
                (text, sql, None, true, vec![flaw])
            } else {
                let weight = qi(&j.weight_col);
                let text = [
                    format!("Joining {}, {lt}, and {rt} where {act_n} = 1, return {pk_n} and the sum of {wt_n} as total_weight, sorted by {pk_n} ascending.", nouns.primary_tbl),
                    format!("关联 {}、{lt} 与 {rt}（仅限 {act_n} = 1），返回 {pk_n} 及 {wt_n} 之和 total_weight，按 {pk_n} 升序排列。", nouns.primary_tbl),
                    format!("Uniendo {}, {lt} y {rt} donde {act_n} = 1, devuelve {pk_n} y la suma de {wt_n} como total_weight, ordenados por {pk_n}.", nouns.primary_tbl),
                    format!("{}、{lt}、{rt} を {act_n} = 1 で結合し、{pk_n} と {wt_n} の合計 total_weight を {pk_n} の昇順で返してください。", nouns.primary_tbl),
                    format!("Соединив {}, {lt} и {rt} при {act_n} = 1, верните {pk_n} и сумму {wt_n} как total_weight по возрастанию {pk_n}.", nouns.primary_tbl),
                    format!("Verbinden Sie {}, {lt} und {rt} für {act_n} = 1 und geben Sie {pk_n} sowie die Summe von {wt_n} als total_weight aufsteigend nach {pk_n} aus.", nouns.primary_tbl),
                    format!("En joignant {}, {lt} et {rt} où {act_n} = 1, renvoyez {pk_n} et la somme de {wt_n} en tant que total_weight par ordre de {pk_n}.", nouns.primary_tbl),
                    format!("Gabungkan {}, {lt}, dan {rt} dengan {act_n} = 1 untuk menampilkan {pk_n} dan jumlah {wt_n} sebagai total_weight menurut {pk_n} menaik.", nouns.primary_tbl),
                ][li]
                .clone();
                let sql = format!(
                    "SELECT {keys}, SUM({links}.{weight}) AS total_weight FROM {pt_q} JOIN {links} ON {on_left} JOIN {right} ON {on_right} WHERE {right}.{active} = 1 GROUP BY {keys} ORDER BY {keys};"
                );
                let flaw = format!(
                    "SELECT {keys}, SUM({links}.{weight}) AS total_weight FROM {pt_q} JOIN {links} ON {on_left} GROUP BY {keys} ORDER BY {keys};"
                );
                (text, sql, None, true, vec![flaw])
            }
        }
        ReadSelectShape::SummaryViewRollup => {
            let view = world.summary_view().expect("inhabited summary read");
            let total = qi(&view.aggregate_col);
            let query = format!(
                "SELECT {pk_proj}, {total} FROM {} ORDER BY {pk_proj};",
                qi(&view.name)
            );
            let (vt, vtot, pk_n) = (&nouns.view_tbl, &nouns.view_total, &nouns.pk_cols);
            let body = [
                format!("From {vt}, return each {pk_n} and {vtot} for owners with linked entries, sorted by {pk_n} ascending."),
                format!("从 {vt} 返回有明细记录的每个 {pk_n} 及其 {vtot}，按 {pk_n} 升序排列。"),
                format!("Desde {vt}, devuelve cada {pk_n} y {vtot} de los titulares con apuntes, ordenado por {pk_n} ascendente."),
                format!("{vt} から明細を持つ各 {pk_n} と {vtot} を {pk_n} の昇順で返してください。"),
                format!("Из {vt} верните {pk_n} и {vtot} для владельцев со связанными записями по возрастанию {pk_n}."),
                format!("Geben Sie aus {vt} je Besitzer mit Einträgen {pk_n} und {vtot} aufsteigend nach {pk_n} zurück."),
                format!("Depuis {vt}, renvoyez chaque {pk_n} et {vtot} des titulaires ayant des entrées, trié par {pk_n} croissant."),
                format!("Dari {vt}, tampilkan setiap {pk_n} beserta {vtot} bagi pemilik dengan entri terkait, urut {pk_n} menaik."),
            ][li]
            .clone();
            (
                body,
                query,
                None,
                true,
                vec![format!("SELECT {pk_proj}, {metric_c} FROM {pt} ORDER BY {pk_proj};")],
            )
        }
        ReadSelectShape::ActiveGroupMembers => {
            let audit = world.audit().expect("inhabited archive-aware read");
            let group = &world.primary_rows[&audit.archive_target].group_val;
            let base = format!(
                "SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {group_c} = {}",
                sql_str(group)
            );
            let query = format!(
                "{base} AND {} IS NULL ORDER BY {pk_proj};",
                qi(&audit.archived_at_col)
            );
            let (pt_n, grp_n, pk_n, met_n, arch_n) = (
                &nouns.primary_tbl,
                &nouns.group,
                &nouns.pk_cols,
                &nouns.metric,
                &nouns.archived_at,
            );
            let body = [
                format!("In {pt_n} where {grp_n} = '{group}' and {arch_n} is null (active members only), list {pk_n} and {met_n} sorted by {pk_n} ascending."),
                format!("在 {pt_n} 中筛选 {grp_n} = '{group}' 且 {arch_n} 为空的活跃成员，按 {pk_n} 升序返回 {pk_n} 与 {met_n}。"),
                format!("En {pt_n} donde {grp_n} = '{group}' y {arch_n} es nulo (solo miembros activos), lista {pk_n} y {met_n} por {pk_n} ascendente."),
                format!("{pt_n} で {grp_n} = '{group}' かつ {arch_n} が NULL の有効メンバーについて、{pk_n} と {met_n} を {pk_n} の昇順で返してください。"),
                format!("В {pt_n} для {grp_n} = '{group}', где {arch_n} равно NULL (только активные записи), выведите {pk_n} и {met_n} по возрастанию {pk_n}."),
                format!("Listen Sie in {pt_n} für {grp_n} = '{group}' mit leerem {arch_n} (nur aktive Mitglieder) {pk_n} und {met_n} aufsteigend nach {pk_n} auf."),
                format!("Dans {pt_n} où {grp_n} = '{group}' et {arch_n} est nul (membres actifs uniquement), listez {pk_n} et {met_n} par {pk_n} croissant."),
                format!("Pada {pt_n} dengan {grp_n} = '{group}' dan {arch_n} bernilai NULL (anggota aktif saja), tampilkan {pk_n} serta {met_n} menurut {pk_n} menaik."),
            ][li]
            .clone();
            (
                body,
                query,
                None,
                true,
                vec![format!(
                    "{base} AND {} IS NOT NULL ORDER BY {pk_proj};",
                    qi(&audit.archived_at_col)
                )],
            )
        }
        ReadSelectShape::Point => {
            let target =
                select_live_primary_target(world, state, post_state, ctx, 0x9014_7001, true);
            post_state.memory.focused_referent = Some(target.entity_id);
            let where_k = world.pk.where_eq(&target.key, q);
            let sql = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            let flaw = match (&world.pk, &target.key) {
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. },
                    PrimaryKeyValue::Composite { k1, .. },
                ) => {
                    let mut fl = vec![format!(
                        "SELECT rowid, {handle_c}, {metric_c} FROM {pt} WHERE {where_k};"
                    )];
                    if state
                        .db
                        .other_metrics_with_key_prefix(target.entity_id, k1)
                        .next()
                        .is_some()
                    {
                        fl.push(format!(
                            "SELECT {handle_c}, {metric_c} FROM {pt} WHERE {} = {};",
                            sql_ident(k1_col, q),
                            sql_str(k1)
                        ));
                    }
                    fl
                }
                _ => {
                    let alt = world.alternative_id(target.entity_id);
                    let wrong = world.pk.where_eq(&world.primary_rows[&alt].key, q);
                    vec![format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {wrong};")]
                }
            };
            let pred_txt = nouns.key_pred(world, &target.key, ctx);
            let proj = pair_list(lang, &nouns.handle, &nouns.metric);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                Some(&pred_txt),
                None,
            );
            (body, sql, None, false, flaw)
        }
        ReadSelectShape::CompositeJoinMismatch => build_composite_join_mismatch(world, &nouns, ctx),
        ReadSelectShape::ThreeTableJoin => build_three_table_join(world, &nouns, ctx),
        ReadSelectShape::LeftJoinZeroCount => {
            build_left_join_zero_count(world, &nouns, ctx, chosen_en_opening)
        }
        ReadSelectShape::LeftJoinEmptyChild => build_left_join_empty_child(world, &nouns, ctx),
        ReadSelectShape::GroupByHaving => {
            let metrics: Vec<_> = world
                .sorted_candidate_ids()
                .into_iter()
                .filter(|&id| state.db.is_alive(id))
                .map(|id| state.db.metric(id))
                .collect();
            let cluster_max = metrics.iter().copied().max().unwrap_or_default();
            let cluster_sum: i64 = metrics.iter().sum();
            let thr = if cluster_sum > cluster_max + 5 {
                cluster_max + 5
            } else {
                world.having_threshold
            };
            let sql = format!(
                "SELECT {handle_c}, SUM({metric_c}) AS total_metric FROM {pt} GROUP BY {handle_c} HAVING SUM({metric_c}) >= {thr} ORDER BY {handle_c} ASC;"
            );
            let flaw = format!(
                "SELECT {handle_c}, SUM({metric_c}) AS total_metric FROM {pt} WHERE {metric_c} >= {thr} GROUP BY {handle_c} ORDER BY {handle_c} ASC;"
            );
            let (hdl_n, met_n) = (&nouns.handle, &nouns.metric);
            let proj = [
                format!("each {hdl_n} and its summed {met_n}"),
                format!("每个 {hdl_n} 及其 {met_n} 总和"),
                format!("cada {hdl_n} y la suma total de {met_n}"),
                format!("各 {hdl_n} と {met_n} の合計値"),
                format!("каждый {hdl_n} и суммарное значение {met_n}"),
                format!("jede {hdl_n} samt der Summe von {met_n}"),
                format!("chaque {hdl_n} et la somme de {met_n}"),
                format!("setiap {hdl_n} beserta total {met_n}"),
            ][li]
            .clone();
            let filt = [
                format!("grouped {met_n} total >= {thr}"),
                format!("分组后的 {met_n} 总和 >= {thr}"),
                format!("la suma agrupada de {met_n} sea >= {thr}"),
                format!("集計後の {met_n} 合計が {thr} 以上"),
                format!("сумма {met_n} по группе >= {thr}"),
                format!("die gruppierte Summe von {met_n} >= {thr} beträgt"),
                format!("le total groupé de {met_n} est >= {thr}"),
                format!("jumlah gabungan {met_n} >= {thr}"),
            ][li]
            .clone();
            let ord = sort_asc_phrase(lang, hdl_n);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                Some(&filt),
                Some(&ord),
            );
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
            let (pk_n, off_n, drf_n) = (&nouns.pk_cols, &nouns.offset, &nouns.drift);
            let proj = [
                format!("{pk_n} and the net reading ({off_n} treating null as 0, plus {drf_n}, rounded to 2 decimal places)"),
                format!("{pk_n} 以及净读数（将空值视为 0 的 {off_n} 加上 {drf_n}，保留 2 位小数）"),
                format!("{pk_n} y la lectura neta ({off_n} tratando valores nulos como 0, más {drf_n}, redondeado a 2 decimales)"),
                format!("{pk_n} と正味測定値（空値を 0 とみなした {off_n} に {drf_n} を加算し小数第 2 位に丸めた値）"),
                format!("{pk_n} и чистое показание ({off_n}, считая пустые значения за 0, плюс {drf_n}, округлённое до 2 знаков)"),
                format!("{pk_n} und den Nettomesswert ({off_n} mit Leerwert als 0 plus {drf_n}, auf 2 Dezimalstellen gerundet)"),
                format!("{pk_n} et la lecture nette ({off_n} en traitant les valeurs nulles comme 0, plus {drf_n}, arrondi à 2 décimales)"),
                format!("{pk_n} serta bacaan bersih ({off_n} dengan nilai kosong dianggap 0 ditambah {drf_n}, dibulatkan 2 desimal)"),
            ][li]
            .clone();
            let ord = sort_asc_phrase(lang, pk_n);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                None,
                Some(&ord),
            );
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
            let off_n = &nouns.offset;
            let filt = [
                format!("{off_n} is missing (null)"),
                format!("{off_n} 为空"),
                format!("{off_n} es nulo"),
                format!("{off_n} が未設定（NULL）"),
                format!("{off_n} не заполнено (NULL)"),
                format!("{off_n} leer (NULL) ist"),
                format!("{off_n} est nul"),
                format!("{off_n} bernilai kosong (NULL)"),
            ][li]
            .clone();
            let ord = sort_asc_phrase(lang, &nouns.pk_cols);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                Some(&filt),
                Some(&ord),
            );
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
            let (pt_n, grp_n, drf_n, off_n) =
                (&nouns.primary_tbl, &nouns.group, &nouns.drift, &nouns.offset);
            let body = [
                format!("For rows where {grp_n} = {dormant} in {pt_n}, return total {drf_n} (0 if no rows match) and the count of non-null {off_n} values."),
                format!("对于 {pt_n} 中 {grp_n} = {dormant} 的行，返回 {drf_n} 的总和（若无匹配行则返回 0）以及非空 {off_n} 的计数。"),
                format!("Para las filas donde {grp_n} = {dormant} en {pt_n}, devuelve el total de {drf_n} (0 si no hay filas) y el conteo de valores no nulos de {off_n}."),
                format!("{pt_n} で {grp_n} = {dormant} の行について、{drf_n} の合計（該当行がない場合は 0）と非空の {off_n} 件数を返してください。"),
                format!("Для строк в {pt_n} с {grp_n} = {dormant} верните сумму {drf_n} (0 при отсутствии строк) и количество непустых значений {off_n}."),
                format!("Geben Sie für Zeilen in {pt_n} mit {grp_n} = {dormant} die Summe von {drf_n} (0 falls keine Zeilen zutreffen) sowie die Anzahl vorhandener Werte von {off_n} zurück."),
                format!("Pour les lignes de {pt_n} où {grp_n} = {dormant}, renvoyez le total de {drf_n} (0 si aucune ligne ne correspond) et le nombre de valeurs non nulles de {off_n}."),
                format!("Untuk baris pada {pt_n} dengan {grp_n} = {dormant}, tampilkan total {drf_n} (0 jika tidak ada baris) dan jumlah nilai {off_n} yang terisi."),
            ][li]
            .clone();
            (body, sql, None, false, vec![flaw])
        }
        ReadSelectShape::NegativeRealThresholdOrder => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let drf_c = sql_ident(&r.drift_col, q);
            let thr_val = [-0.75, -1.0, -1.25, -1.5]
                [(mix64(world.spec.seed ^ ctx.turn_seed(), 0x4E62_0001) % 4) as usize];
            let thr_s = format_real_sql(thr_val);
            let sql = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {drf_c} <= {thr_s} ORDER BY {drf_c} ASC, {pk_proj} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, {group_c}, {drf_c} FROM {pt} WHERE {drf_c} < 0.0 ORDER BY {drf_c} ASC, {pk_proj} ASC;"
            );
            let proj = triple_list(lang, &nouns.pk_cols, &nouns.group, &nouns.drift);
            let filt = format!("{} <= {thr_s}", nouns.drift);
            let ord = sort_asc_tiebreak_phrase(lang, &nouns.drift, &nouns.pk_cols);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                Some(&filt),
                Some(&ord),
            );
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::QuotedSpacedExpr => {
            let qext = world.quoted_extras.as_ref().expect("inhabited quoted_extras");
            let ord_c = qi(&qext.order_kw_col);
            let rank_cap = 20 + ((mix64(world.spec.seed, 0x959C_0002) % 3) as i64) * 5;
            let sql = format!(
                "SELECT {pk_proj}, {handle_c}, ({metric_c} * {rate_c}) AS total_budget FROM {pt} WHERE {ord_c} <= {rank_cap} ORDER BY {ord_c} ASC, {pk_proj} ASC;"
            );
            let flaw = format!(
                "SELECT {pk_proj}, {}, ({} * {}) AS total_budget FROM {pt} WHERE {} <= {rank_cap} ORDER BY {} ASC;",
                world.handle_col,
                world.metric_col,
                world.rate_col,
                qext.order_kw_col,
                qext.order_kw_col
            );
            let prod = format!("({} * {})", nouns.metric, nouns.rate);
            let proj = triple_list(lang, &nouns.pk_cols, &nouns.handle, &prod);
            let filt = format!("{} <= {rank_cap}", nouns.order_kw);
            let ord = sort_asc_tiebreak_phrase(lang, &nouns.order_kw, &nouns.pk_cols);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                Some(&filt),
                Some(&ord),
            );
            (body, sql, None, true, vec![flaw])
        }
        ReadSelectShape::OrderLimit => {
            if let Some(qext) = &world.quoted_extras {
                let ord_c = qi(&qext.order_kw_col);
                let grp_val = sql_str(&world.group_alpha);
                let sql = format!(
                    "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {group_c} = {grp_val} ORDER BY {ord_c} ASC, {pk_proj} ASC;"
                );
                let flaw = format!(
                    "SELECT {pk_proj}, {}, {} FROM {pt} WHERE {} = {grp_val} ORDER BY {} ASC;",
                    world.handle_col, world.metric_col, world.group_col, qext.order_kw_col
                );
                let proj = triple_list(lang, &nouns.pk_cols, &nouns.handle, &nouns.metric);
                let filt = format!("{} = {grp_val}", nouns.group);
                let ord = sort_asc_tiebreak_phrase(lang, &nouns.order_kw, &nouns.pk_cols);
                let body = render_localized_read(
                    lang,
                    chosen_en_opening,
                    &nouns.primary_tbl,
                    &proj,
                    Some(&filt),
                    Some(&ord),
                );
                (body, sql, None, true, vec![flaw])
            } else if ctx.opening_hint == 0 {
                // Synthetic `topology_properties.rs:269-320` tie-swap test (`opening_hint == 0`):
                let sql = format!(
                    "SELECT {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= 40 ORDER BY {metric_c} DESC LIMIT 3;"
                );
                let flaw = format!(
                    "SELECT {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= 40 ORDER BY {metric_c} ASC LIMIT 1;"
                );
                let proj = pair_list(lang, &nouns.handle, &nouns.metric);
                let filt = format!("{} >= 40", nouns.metric);
                let ord = sort_desc_limit_phrase(lang, &nouns.metric, None, 3);
                let body = render_localized_read(
                    lang,
                    chosen_en_opening,
                    &nouns.primary_tbl,
                    &proj,
                    Some(&filt),
                    Some(&ord),
                );
                (body, sql, None, true, vec![flaw])
            } else {
                let thr = [36i64, 40, 42, 45]
                    [(mix64(world.spec.seed ^ ctx.turn_seed(), 0x02DE_0003) % 4) as usize];
                let sql = format!(
                    "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= {thr} ORDER BY {metric_c} DESC, {pk_proj} ASC LIMIT 3;"
                );
                let flaw = format!(
                    "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {metric_c} >= {thr} ORDER BY {metric_c} ASC LIMIT 1;"
                );
                let proj = triple_list(lang, &nouns.pk_cols, &nouns.handle, &nouns.metric);
                let filt = format!("{} >= {thr}", nouns.metric);
                let ord = sort_desc_limit_phrase(lang, &nouns.metric, Some(&nouns.pk_cols), 3);
                let body = render_localized_read(
                    lang,
                    chosen_en_opening,
                    &nouns.primary_tbl,
                    &proj,
                    Some(&filt),
                    Some(&ord),
                );
                (body, sql, None, true, vec![flaw])
            }
        }
        ReadSelectShape::Distinct => {
            let sql = format!("SELECT DISTINCT {group_c} FROM {pt} ORDER BY {group_c} ASC;");
            let flaw = format!("SELECT {group_c} FROM {pt} ORDER BY {group_c} ASC;");
            let grp_n = &nouns.group;
            let proj = [
                format!("distinct {grp_n} values"),
                format!("去重后的 {grp_n}"),
                format!("los valores distintos de {grp_n}"),
                format!("重複を除いた {grp_n}"),
                format!("уникальные значения {grp_n}"),
                format!("eindeutige Werte von {grp_n}"),
                format!("les valeurs distinctes de {grp_n}"),
                format!("nilai unik {grp_n}"),
            ][li]
            .clone();
            let ord = sort_asc_phrase(lang, grp_n);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.primary_tbl,
                &proj,
                None,
                Some(&ord),
            );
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
                    qi(&ch.pk_col),
                    qi(&ch.counted_col),
                    qi(&ch.table_name),
                    qi(&ch.pk_col),
                );
                let bad_where = ch
                    .fk_cols
                    .where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
                let fl = format!(
                    "SELECT {}, {} FROM {} WHERE {bad_where} ORDER BY {} ASC;",
                    qi(&ch.pk_col),
                    qi(&ch.counted_col),
                    qi(&ch.table_name),
                    qi(&ch.pk_col),
                );
                (h2, nouns.child_pk.clone(), nouns.child_counted.clone(), fl)
            } else {
                let st = world.star_schema().expect("2-or-3 table world");
                let m_where = st.mid_fk_cols.where_eq(&alpha_row.key, q);
                let h2 = format!(
                    "SELECT {}, {} FROM {} WHERE {m_where} ORDER BY {} ASC;",
                    qi(&st.mid_pk_col),
                    qi(&st.mid_status_col),
                    qi(&st.mid_table),
                    qi(&st.mid_pk_col),
                );
                let bad_where = st
                    .mid_fk_cols
                    .where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
                let fl = format!(
                    "SELECT {}, {} FROM {} WHERE {bad_where} ORDER BY {} ASC;",
                    qi(&st.mid_pk_col),
                    qi(&st.mid_status_col),
                    qi(&st.mid_table),
                    qi(&st.mid_pk_col),
                );
                (h2, nouns.mid_pk.clone(), nouns.mid_status.clone(), fl)
            };
            let proj = pair_list(lang, &c1_label, &c2_label);
            let parent_pred = format!("{} = {alpha_handle_lit}", nouns.handle);
            let pt_n = &nouns.primary_tbl;
            let filt = [
                format!("linked to the parent with {parent_pred} in {pt_n}"),
                format!("关联到 {pt_n} 中 {parent_pred} 的父记录"),
                format!("vinculadas al padre con {parent_pred} de {pt_n}"),
                format!("{pt_n} の {parent_pred} の親レコードに紐づく"),
                format!("связанных с родительской записью с {parent_pred} из {pt_n}"),
                format!("verknüpft mit dem Elterndatensatz mit {parent_pred} aus {pt_n}"),
                format!("liées au parent ayant {parent_pred} de {pt_n}"),
                format!("terkait dengan induk yang memiliki {parent_pred} di {pt_n}"),
            ][li]
            .clone();
            let ord = sort_asc_phrase(lang, &c1_label);
            let body = render_localized_read(
                lang,
                chosen_en_opening,
                &nouns.child_tbl,
                &proj,
                Some(&filt),
                Some(&ord),
            );
            (body, hop2, Some(hop1), true, vec![flaw])
        }
    };

    if matches!(
        shape,
        ReadSelectShape::ActiveGroupMembers
            | ReadSelectShape::JunctionNoActiveLinks
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::LeftJoinZeroCount
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::TwoHopLookup
            | ReadSelectShape::CompositeJoinMismatch
    ) || (shape == ReadSelectShape::OrderLimit && world.quoted_extras.is_some())
    {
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
    [
        "Return at most the first 10 rows.",
        "最多返回前10行。",
        "Devuelve como máximo las primeras 10 filas.",
        "先頭から最大10行を返してください。",
        "Верните не более первых 10 строк.",
        "Geben Sie höchstens die ersten 10 Zeilen zurück.",
        "Renvoyez au plus les 10 premières lignes.",
        "Kembalikan paling banyak 10 baris pertama.",
    ][lang.index()]
}
