//! Multi-table join & 2-hop read helpers + compositional 8-language read prompt formatters.

use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{
    qi, sql_ident, sql_str, PrimaryKeyColumns, ProceduralSqlWorld,
};
use crate::procedural_sql::task_sql::nouns::PromptNouns;
use crate::procedural_sql::task_sql::TurnSynthCtx;

pub(super) fn build_composite_join_mismatch(
    world: &ProceduralSqlWorld,
    nouns: &PromptNouns,
    ctx: TurnSynthCtx<'_>,
) -> (String, String, Option<String>, bool, Vec<String>) {
    let q = world.spec.quoting;
    let ch = world.child_schema().expect("inhabited child_schema");
    let pt_q = qi(&world.primary_table);
    let ct_q = qi(&ch.table_name);
    let c_pk = sql_ident(&ch.pk_col, q);
    let c_cnt = sql_ident(&ch.counted_col, q);
    let join_on = world.pk.qualified_join_on(&pt_q, &ct_q);
    let p_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("{pt_q}.{}", qi(k)))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT {p_keys}, {pt_q}.{}, {ct_q}.{c_cnt} FROM {pt_q} JOIN {ct_q} ON {join_on} WHERE {pt_q}.{} <> {ct_q}.{c_cnt} ORDER BY {ct_q}.{c_pk} ASC;",
        qi(&world.metric_col),
        qi(&world.metric_col),
    );
    let flaw = match &world.pk {
        PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. } => format!(
            "SELECT {p_keys}, {pt_q}.{}, {ct_q}.{c_cnt} FROM {pt_q} JOIN {ct_q} ON {pt_q}.{} = {ct_q}.{} WHERE {pt_q}.{} <> {ct_q}.{c_cnt} ORDER BY {ct_q}.{c_pk} ASC;",
            qi(&world.metric_col),
            qi(k1_col),
            qi(k1_col),
            qi(&world.metric_col),
        ),
        PrimaryKeyColumns::Single { .. } | PrimaryKeyColumns::TextSlug { .. } => format!(
            "SELECT {p_keys}, {pt_q}.{}, {ct_q}.{c_cnt} FROM {pt_q} JOIN {ct_q} ON {join_on} ORDER BY {ct_q}.{c_pk} ASC;",
            qi(&world.metric_col),
        ),
    };
    let (pt, ct, pk, met, ccnt, cpk) = (
        &nouns.primary_tbl,
        &nouns.child_tbl,
        &nouns.pk_cols,
        &nouns.metric,
        &nouns.child_counted,
        &nouns.child_pk,
    );
    let li = ctx.language().index();
    // Never coach `"on the full composite key"` in `BlindDomainConcepts` mode!
    let body = if ctx.is_blind() {
        [
            format!("Join {pt} and {ct} to return {pk}, {met}, and {ccnt} where {met} differs from {ccnt}, sorted by {cpk} ascending."),
            format!("关联 {pt} 与 {ct}，返回 {met} 不等于 {ccnt} 的记录的 {pk}、{met} 与 {ccnt}，按 {cpk} 升序排列。"),
            format!("Une {pt} y {ct} para devolver {pk}, {met} y {ccnt} donde {met} sea distinto de {ccnt}, ordenado por {cpk} ascendente."),
            format!("{pt} と {ct} を結合し、{met} と {ccnt} が異なる行の {pk}、{met}、{ccnt} を {cpk} の昇順で返してください。"),
            format!("Соедините {pt} и {ct}, и верните {pk}, {met} и {ccnt}, где {met} отличается от {ccnt}, по возрастанию {cpk}."),
            format!("Verbinden Sie {pt} und {ct} und geben Sie {pk}, {met} und {ccnt} zurück, wo {met} von {ccnt} abweicht, aufsteigend nach {cpk}."),
            format!("Joignez {pt} et {ct} pour renvoyer {pk}, {met} et {ccnt} lorsque {met} diffère de {ccnt}, trié par {cpk} croissant."),
            format!("Gabungkan {pt} dan {ct} untuk menampilkan {pk}, {met}, serta {ccnt} saat {met} berbeda dari {ccnt}, diurutkan menurut {cpk} menaik."),
        ][li]
        .clone()
    } else {
        [
            format!("Join {pt} and {ct} on the full composite key to return {pk}, {met}, and {ccnt} where {met} differs from {ccnt}, sorted by {cpk} ascending."),
            format!("按完整复合键关联 {pt} 与 {ct}，返回 {met} 不等于 {ccnt} 的记录的 {pk}、{met} 与 {ccnt}，按 {cpk} 升序排列。"),
            format!("Une {pt} y {ct} por la clave compuesta completa para devolver {pk}, {met} y {ccnt} donde {met} sea distinto de {ccnt}, ordenado por {cpk} ascendente."),
            format!("複合キー全体で {pt} と {ct} を結合し、{met} と {ccnt} が異なる行の {pk}、{met}、{ccnt} を {cpk} の昇順で返してください。"),
            format!("Соедините {pt} и {ct} по полному составному ключу и верните {pk}, {met} и {ccnt}, где {met} отличается от {ccnt}, по возрастанию {cpk}."),
            format!("Verbinden Sie {pt} und {ct} über den vollständigen zusammengesetzten Schlüssel und geben Sie {pk}, {met} und {ccnt} zurück, wo {met} von {ccnt} abweicht, aufsteigend nach {cpk}."),
            format!("Joignez {pt} et {ct} sur la clé composite complète pour renvoyer {pk}, {met} et {ccnt} lorsque {met} diffère de {ccnt}, trié par {cpk} croissant."),
            format!("Gabungkan {pt} dan {ct} pada kunci komposit lengkap untuk menampilkan {pk}, {met}, serta {ccnt} saat {met} berbeda dari {ccnt}, diurutkan menurut {cpk} menaik."),
        ][li]
        .clone()
    };
    (body, sql, None, true, vec![flaw])
}

pub(super) fn build_three_table_join(
    world: &ProceduralSqlWorld,
    nouns: &PromptNouns,
    ctx: TurnSynthCtx<'_>,
) -> (String, String, Option<String>, bool, Vec<String>) {
    let st = world.star_schema().expect("inhabited star_schema");
    let pt_q = qi(&world.primary_table);
    let mid_q = qi(&st.mid_table);
    let leaf_q = qi(&st.leaf_table);
    let join_pm = world.pk.qualified_join_on(&pt_q, &mid_q);
    let p_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("{pt_q}.{}", qi(k)))
        .collect::<Vec<_>>()
        .join(", ");
    let hdl_q = format!("{pt_q}.{}", qi(&world.handle_col));
    let sql = format!(
        "SELECT {p_keys}, {hdl_q}, SUM({leaf_q}.{} * {leaf_q}.{}) AS open_total FROM {pt_q} JOIN {mid_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {mid_q}.{} = {} GROUP BY {p_keys}, {hdl_q} ORDER BY {p_keys} ASC;",
        qi(&st.leaf_qty_col),
        qi(&st.leaf_unit_col),
        qi(&st.leaf_mid_fk_col),
        qi(&st.mid_pk_col),
        qi(&st.mid_status_col),
        sql_str(&st.mid_open_val),
    );
    let flaw = format!(
        "SELECT {p_keys}, {hdl_q}, SUM({leaf_q}.{}) AS open_total FROM {pt_q} JOIN {mid_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {mid_q}.{} = {} GROUP BY {p_keys}, {hdl_q} ORDER BY {p_keys} ASC;",
        qi(&st.leaf_unit_col),
        qi(&st.leaf_mid_fk_col),
        qi(&st.mid_pk_col),
        qi(&st.mid_status_col),
        sql_str(&st.mid_open_val),
    );
    let open_v = &st.mid_open_val;
    let (pt, mt, lt, pk, hdl, lq, lu, ms) = (
        &nouns.primary_tbl,
        &nouns.child_tbl,
        &nouns.leaf_tbl,
        &nouns.pk_cols,
        &nouns.handle,
        &nouns.leaf_qty,
        &nouns.leaf_unit,
        &nouns.mid_status,
    );
    let body = [
        format!("Join {pt}, {mt}, and {lt}: per record in {pt}, return {pk}, {hdl}, and the sum of ({lq} * {lu}) across entries where {ms} = '{open_v}', sorted by {pk} ascending."),
        format!("关联 {pt}、{mt} 与 {lt}：按 {pt} 的每条主记录汇总 {ms} = '{open_v}' 时 ({lq} * {lu}) 之和，返回 {pk}、{hdl} 与该总和，按 {pk} 升序排列。"),
        format!("Une {pt}, {mt} y {lt}: por cada registro de {pt}, devuelve {pk}, {hdl} y la suma de ({lq} * {lu}) donde {ms} = '{open_v}', ordenado por {pk} ascendente."),
        format!("{pt}、{mt}、{lt} を結合し、{ms} = '{open_v}' の項目について {pt} のレコードごとに {pk}、{hdl}、および ({lq} * {lu}) の合計を {pk} の昇順で返してください。"),
        format!("Соедините {pt}, {mt} и {lt}: для каждой записи в {pt} верните {pk}, {hdl} и сумму ({lq} * {lu}) при {ms} = '{open_v}', по возрастанию {pk}."),
        format!("Verbinden Sie {pt}, {mt} und {lt}: Geben Sie je Datensatz in {pt} {pk}, {hdl} sowie die Summe aus ({lq} * {lu}) für {ms} = '{open_v}' aufsteigend nach {pk} zurück."),
        format!("Joignez {pt}, {mt} et {lt} : pour chaque enregistrement de {pt}, renvoyez {pk}, {hdl} et la somme de ({lq} * {lu}) où {ms} = '{open_v}', trié par {pk} croissant."),
        format!("Gabungkan {pt}, {mt}, dan {lt}: untuk setiap catatan di {pt}, tampilkan {pk}, {hdl}, serta jumlah ({lq} * {lu}) saat {ms} = '{open_v}', diurutkan menurut {pk} menaik."),
    ][ctx.language().index()]
    .clone();
    (body, sql, None, true, vec![flaw])
}

pub(super) fn build_left_join_zero_count(
    world: &ProceduralSqlWorld,
    nouns: &PromptNouns,
    ctx: TurnSynthCtx<'_>,
    en_opening: EnglishPromptOpening,
) -> (String, String, Option<String>, bool, Vec<String>) {
    let (child_tbl, child_pk) = if let Some(ch) = world.child_schema() {
        (&ch.table_name, &ch.pk_col)
    } else {
        let st = world.star_schema().expect("2-or-3 table world");
        (&st.mid_table, &st.mid_pk_col)
    };
    let pt_q = qi(&world.primary_table);
    let ct_q = qi(child_tbl);
    let join_on = world.pk.qualified_join_on(&pt_q, &ct_q);
    let p_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("{pt_q}.{}", qi(k)))
        .collect::<Vec<_>>()
        .join(", ");
    let hdl_q = format!("{pt_q}.{}", qi(&world.handle_col));
    let sql = format!(
        "SELECT {p_keys}, {hdl_q}, COUNT({ct_q}.{}) AS child_count FROM {pt_q} LEFT JOIN {ct_q} ON {join_on} GROUP BY {p_keys}, {hdl_q} ORDER BY {p_keys} ASC;",
        qi(child_pk),
    );
    let flaw = format!(
        "SELECT {p_keys}, {hdl_q}, COUNT(*) AS child_count FROM {pt_q} LEFT JOIN {ct_q} ON {join_on} GROUP BY {p_keys}, {hdl_q} ORDER BY {p_keys} ASC;",
    );
    let (pk, hdl, ct) = (&nouns.pk_cols, &nouns.handle, &nouns.child_tbl);
    let proj = [
        format!("{pk}, {hdl}, and the count of linked rows in {ct} (including 0 when unreferenced)"),
        format!("{pk}、{hdl} 以及在 {ct} 中的关联记录数（无关联时计为 0）"),
        format!("{pk}, {hdl} y el conteo de filas asociadas en {ct} (incluyendo 0 si no tiene)"),
        format!("{pk}、{hdl}、および {ct} 内の関連行数（0 件の親も含む）"),
        format!("{pk}, {hdl} и количество связанных строк в {ct} (включая 0 при отсутствии)"),
        format!("{pk}, {hdl} und die Anzahl verknüpfter Zeilen in {ct} (einschließlich 0 ohne Treffer)"),
        format!("{pk}, {hdl} et le nombre de lignes liées dans {ct} (y compris 0 sans enfant)"),
        format!("{pk}, {hdl}, beserta jumlah baris terkait pada {ct} (termasuk 0 jika kosong)"),
    ][ctx.language().index()]
    .clone();
    let ord = sort_asc_phrase(ctx.language(), pk);
    let body = render_localized_read(
        ctx.language(),
        en_opening,
        &nouns.primary_tbl,
        &proj,
        None,
        Some(&ord),
    );
    (body, sql, None, true, vec![flaw])
}

pub(super) fn build_left_join_empty_child(
    world: &ProceduralSqlWorld,
    nouns: &PromptNouns,
    ctx: TurnSynthCtx<'_>,
) -> (String, String, Option<String>, bool, Vec<String>) {
    let st = world.star_schema().expect("inhabited star_schema");
    let pt_q = qi(&world.primary_table);
    let mid_q = qi(&st.mid_table);
    let leaf_q = qi(&st.leaf_table);
    let join_pm = world.pk.qualified_join_on(&pt_q, &mid_q);
    let sql = format!(
        "SELECT {mid_q}.{}, {pt_q}.{} FROM {mid_q} JOIN {pt_q} ON {join_pm} LEFT JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {leaf_q}.{} IS NULL ORDER BY {mid_q}.{} ASC;",
        qi(&st.mid_pk_col),
        qi(&world.handle_col),
        qi(&st.leaf_mid_fk_col),
        qi(&st.mid_pk_col),
        qi(&st.leaf_pk_col),
        qi(&st.mid_pk_col),
    );
    let flaw = format!(
        "SELECT {mid_q}.{}, {pt_q}.{} FROM {mid_q} JOIN {pt_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} ORDER BY {mid_q}.{} ASC;",
        qi(&st.mid_pk_col),
        qi(&world.handle_col),
        qi(&st.leaf_mid_fk_col),
        qi(&st.mid_pk_col),
        qi(&st.mid_pk_col),
    );
    let (mt, pt, lt, mpk, hdl) = (
        &nouns.child_tbl,
        &nouns.primary_tbl,
        &nouns.leaf_tbl,
        &nouns.mid_pk,
        &nouns.handle,
    );
    let body = [
        format!("Join {mt} and {pt} to return {mpk} and {hdl} for records in {mt} that have zero child entries in {lt}, sorted by {mpk} ascending."),
        format!("关联 {mt} 与 {pt}，找出在 {lt} 中没有任何子条目的记录，返回 {mpk} 与 {hdl}，按 {mpk} 升序排列。"),
        format!("Une {mt} y {pt} para devolver {mpk} y {hdl} de los registros en {mt} sin entradas hijas en {lt}, ordenado por {mpk} ascendente."),
        format!("{mt} と {pt} を結合し、{lt} に子項目が 0 件のレコードについて {mpk} と {hdl} を {mpk} の昇順で返してください。"),
        format!("Соедините {mt} и {pt}, чтобы вернуть {mpk} и {hdl} для записей в {mt}, не имеющих строк в {lt}, по возрастанию {mpk}."),
        format!("Verbinden Sie {mt} und {pt}, um {mpk} und {hdl} für Einträge in {mt} ohne Positionen in {lt} aufsteigend nach {mpk} auszugeben."),
        format!("Joignez {mt} et {pt} pour renvoyer {mpk} et {hdl} des enregistrements de {mt} sans aucune ligne dans {lt}, trié par {mpk} croissant."),
        format!("Gabungkan {mt} dan {pt} untuk menampilkan {mpk} serta {hdl} bagi catatan di {mt} yang tidak memiliki baris di {lt}, diurutkan menurut {mpk} menaik."),
    ][ctx.language().index()]
    .clone();
    (body, sql, None, true, vec![flaw])
}

/// Complete-clause 8-language renderer for `TwoHopLookup` (`0` preposition+participle splices).
pub(super) fn render_two_hop_lookup_read(
    lang: ScenarioLanguage,
    en_opening: EnglishPromptOpening,
    child_tbl: &str,
    parent_tbl: &str,
    proj: &str,
    parent_pred: &str,
    ord: &str,
) -> String {
    match lang {
        ScenarioLanguage::English => match en_opening {
            EnglishPromptOpening::Select => format!(
                "Select {proj} from {child_tbl} for rows linked to the parent in {parent_tbl} with {parent_pred}, {ord}."
            ),
            EnglishPromptOpening::List => format!(
                "List {proj} in {child_tbl} for rows linked to the parent in {parent_tbl} with {parent_pred}, {ord}."
            ),
            EnglishPromptOpening::ForRows => format!(
                "For rows in {child_tbl} linked to the parent in {parent_tbl} with {parent_pred}, return {proj}, {ord}."
            ),
            EnglishPromptOpening::Return
            | EnglishPromptOpening::Join
            | EnglishPromptOpening::Reconcile
            | EnglishPromptOpening::Update
            | EnglishPromptOpening::Insert
            | EnglishPromptOpening::DeleteOrAbstain => format!(
                "Return {proj} from {child_tbl} for rows linked to the parent in {parent_tbl} with {parent_pred}, {ord}."
            ),
        },
        ScenarioLanguage::Chinese => format!(
            "从 {child_tbl} 查询关联到 {parent_tbl} 中 {parent_pred} 的父记录的所有行，返回 {proj}，{ord}。"
        ),
        ScenarioLanguage::Spanish => format!(
            "Consulta {child_tbl} para las filas vinculadas al registro padre de {parent_tbl} con {parent_pred}, y devuelve {proj}, {ord}."
        ),
        ScenarioLanguage::Japanese => format!(
            "{parent_tbl} で {parent_pred} の親レコードに紐づく {child_tbl} の行について、{ord} {proj} を返してください。"
        ),
        ScenarioLanguage::Russian => format!(
            "Из {child_tbl} выберите строки, которые связаны с родительской записью в {parent_tbl} при {parent_pred}, и верните {proj}, {ord}."
        ),
        ScenarioLanguage::German => format!(
            "Geben Sie aus {child_tbl} {proj} für alle Zeilen zurück, die mit dem Elterndatensatz in {parent_tbl} mit {parent_pred} verknüpft sind, {ord}."
        ),
        ScenarioLanguage::French => format!(
            "Depuis {child_tbl}, renvoyez {proj} pour les lignes liées à l'enregistrement parent dans {parent_tbl} ayant {parent_pred}, {ord}."
        ),
        ScenarioLanguage::Indonesian => format!(
            "Dari {child_tbl}, tampilkan {proj} untuk baris yang terhubung ke catatan induk di {parent_tbl} dengan {parent_pred}, {ord}."
        ),
    }
}

pub(super) fn pair_list(lang: ScenarioLanguage, a: &str, b: &str) -> String {
    [
        format!("{a} and {b}"),
        format!("{a} 与 {b}"),
        format!("{a} y {b}"),
        format!("{a} と {b}"),
        format!("{a} и {b}"),
        format!("{a} und {b}"),
        format!("{a} et {b}"),
        format!("{a} dan {b}"),
    ][lang.index()]
    .clone()
}

pub(super) fn triple_list(lang: ScenarioLanguage, a: &str, b: &str, c: &str) -> String {
    [
        format!("{a}, {b}, and {c}"),
        format!("{a}、{b} 与 {c}"),
        format!("{a}, {b} y {c}"),
        format!("{a}、{b}、{c}"),
        format!("{a}, {b} и {c}"),
        format!("{a}, {b} und {c}"),
        format!("{a}, {b} et {c}"),
        format!("{a}, {b}, serta {c}"),
    ][lang.index()]
    .clone()
}

pub(super) fn sort_asc_phrase(lang: ScenarioLanguage, col: &str) -> String {
    [
        format!("sorted by {col} ascending"),
        format!("按 {col} 升序排列"),
        format!("ordenado por {col} ascendente"),
        format!("{col} の昇順で"),
        format!("по возрастанию {col}"),
        format!("aufsteigend nach {col}"),
        format!("trié par {col} croissant"),
        format!("diurutkan menurut {col} menaik"),
    ][lang.index()]
    .clone()
}

pub(super) fn sort_asc_tiebreak_phrase(lang: ScenarioLanguage, col: &str, tie_pk: &str) -> String {
    [
        format!("sorted by {col} ascending (breaking ties by {tie_pk} ascending)"),
        format!("按 {col} 升序排列（并列时按 {tie_pk} 升序）"),
        format!("ordenado por {col} ascendente (desempatando por {tie_pk} ascendente)"),
        format!("{col} の昇順（同値時は {tie_pk} の昇順）で"),
        format!("по возрастанию {col} (при равенстве по возрастанию {tie_pk})"),
        format!("aufsteigend nach {col} (bei Gleichstand nach {tie_pk} aufsteigend)"),
        format!("trié par {col} croissant (puis {tie_pk} croissant en cas d'égalité)"),
        format!("diurutkan menurut {col} menaik (seri diurutkan menurut {tie_pk} menaik)"),
    ][lang.index()]
    .clone()
}

pub(super) fn sort_desc_limit_phrase(
    lang: ScenarioLanguage,
    col: &str,
    tie_pk: Option<&str>,
    k: usize,
) -> String {
    match tie_pk {
        None => [
            format!("sorted by {col} descending, at most {k} rows"),
            format!("按 {col} 降序排列，最多 {k} 行"),
            format!("ordenado por {col} descendente, máximo {k} filas"),
            format!("{col} の降順で最大 {k} 行まで"),
            format!("по убыванию {col}, не более {k} строк"),
            format!("absteigend nach {col}, höchstens {k} Zeilen"),
            format!("trié par {col} décroissant, au plus {k} lignes"),
            format!("diurutkan menurut {col} menurun, paling banyak {k} baris"),
        ][lang.index()]
        .clone(),
        Some(pk) => [
            format!("sorted by {col} descending (then {pk} ascending), at most {k} rows"),
            format!("按 {col} 降序排列（并列时按 {pk} 升序），最多 {k} 行"),
            format!("ordenado por {col} descendente (y {pk} ascendente en empate), máximo {k} filas"),
            format!("{col} の降順（同値時は {pk} の昇順）で最大 {k} 行まで"),
            format!("по убыванию {col} (затем {pk} по возрастанию), не более {k} строк"),
            format!("absteigend nach {col} (dann {pk} aufsteigend), höchstens {k} Zeilen"),
            format!("trié par {col} décroissant (puis {pk} croissant), au plus {k} lignes"),
            format!("diurutkan menurut {col} menurun (lalu {pk} menaik), paling banyak {k} baris"),
        ][lang.index()]
        .clone(),
    }
}

pub(super) fn render_localized_read(
    lang: ScenarioLanguage,
    en_opening: EnglishPromptOpening,
    tbl: &str,
    proj: &str,
    filter: Option<&str>,
    order: Option<&str>,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            let tail = match (filter, order) {
                (Some(f), Some(o)) => format!(" matching {f}, {o}"),
                (Some(f), None) => format!(" matching {f}"),
                (None, Some(o)) => format!(", {o}"),
                (None, None) => String::new(),
            };
            match en_opening {
                EnglishPromptOpening::Select => format!("Select {proj} from {tbl}{tail}."),
                EnglishPromptOpening::List => format!("List {proj} in {tbl}{tail}."),
                EnglishPromptOpening::ForRows => match (filter, order) {
                    (Some(f), Some(o)) => {
                        format!("For rows matching {f} in {tbl}, return {proj}, {o}.")
                    }
                    (Some(f), None) => format!("For rows matching {f} in {tbl}, return {proj}."),
                    (None, Some(o)) => format!("For rows in {tbl}, return {proj}, {o}."),
                    (None, None) => format!("For rows in {tbl}, return {proj}."),
                },
                EnglishPromptOpening::Return
                | EnglishPromptOpening::Join
                | EnglishPromptOpening::Reconcile
                | EnglishPromptOpening::Update
                | EnglishPromptOpening::Insert
                | EnglishPromptOpening::DeleteOrAbstain => {
                    format!("Return {proj} from {tbl}{tail}.")
                }
            }
        }
        ScenarioLanguage::Chinese => match (filter, order) {
            (Some(f), Some(o)) => format!("从 {tbl} 查询满足 {f} 的记录，返回 {proj}，{o}。"),
            (Some(f), None) => format!("从 {tbl} 查询满足 {f} 的记录，返回 {proj}。"),
            (None, Some(o)) => format!("从 {tbl} 返回所有记录的 {proj}，{o}。"),
            (None, None) => format!("从 {tbl} 返回 {proj}。"),
        },
        ScenarioLanguage::Spanish => match (filter, order) {
            (Some(f), Some(o)) => format!("Consulta {tbl} donde {f} y devuelve {proj}, {o}."),
            (Some(f), None) => format!("Consulta {tbl} donde {f} y devuelve {proj}."),
            (None, Some(o)) => format!("Devuelve {proj} de {tbl}, {o}."),
            (None, None) => format!("Devuelve {proj} de {tbl}."),
        },
        ScenarioLanguage::Japanese => match (filter, order) {
            (Some(f), Some(o)) => {
                format!("{tbl} のうち {f} を満たす行について、{o} {proj} を返してください。")
            }
            (Some(f), None) => {
                format!("{tbl} のうち {f} を満たす行について {proj} を返してください。")
            }
            (None, Some(o)) => format!("{tbl} から {o} {proj} を返してください。"),
            (None, None) => format!("{tbl} から {proj} を返してください。"),
        },
        ScenarioLanguage::Russian => match (filter, order) {
            (Some(f), Some(o)) => {
                format!("Из {tbl} выберите строки при условии {f} и верните {proj}, {o}.")
            }
            (Some(f), None) => {
                format!("Из {tbl} выберите строки при условии {f} и верните {proj}.")
            }
            (None, Some(o)) => format!("Из {tbl} верните {proj}, {o}."),
            (None, None) => format!("Из {tbl} верните {proj}."),
        },
        ScenarioLanguage::German => match (filter, order) {
            (Some(f), Some(o)) => {
                format!("Geben Sie aus {tbl} für Zeilen mit {f} {proj} zurück, {o}.")
            }
            (Some(f), None) => format!("Geben Sie aus {tbl} für Zeilen mit {f} {proj} zurück."),
            (None, Some(o)) => format!("Geben Sie aus {tbl} {proj} zurück, {o}."),
            (None, None) => format!("Geben Sie aus {tbl} {proj} zurück."),
        },
        ScenarioLanguage::French => match (filter, order) {
            (Some(f), Some(o)) => {
                format!("Depuis {tbl}, renvoyez {proj} pour les lignes vérifiant {f}, {o}.")
            }
            (Some(f), None) => {
                format!("Depuis {tbl}, renvoyez {proj} pour les lignes vérifiant {f}.")
            }
            (None, Some(o)) => format!("Depuis {tbl}, renvoyez {proj}, {o}."),
            (None, None) => format!("Depuis {tbl}, renvoyez {proj}."),
        },
        ScenarioLanguage::Indonesian => match (filter, order) {
            (Some(f), Some(o)) => {
                format!("Dari {tbl}, tampilkan {proj} untuk baris dengan {f}, {o}.")
            }
            (Some(f), None) => format!("Dari {tbl}, tampilkan {proj} untuk baris dengan {f}."),
            (None, Some(o)) => format!("Dari {tbl}, tampilkan {proj}, {o}."),
            (None, None) => format!("Dari {tbl}, tampilkan {proj}."),
        },
    }
}

pub(in crate::procedural_sql::task_sql) fn first_ten_request(
    lang: ScenarioLanguage,
) -> &'static str {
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
