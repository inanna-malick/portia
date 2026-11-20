//! Multi-table join & 2-hop read helpers + native 8-language read prompt formatters for [`super::read_select`].

use super::{PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{qi, sql_ident, sql_str, PrimaryKeyColumns, ProceduralSqlWorld};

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
    let body = match ctx.language() {
        ScenarioLanguage::English => format!(
            "Join {} and {} to return {}, {}, and {} where {} differs from {}, sorted by {} ascending.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::Chinese => format!(
            "关联 {} 与 {}，返回 {} 不等于 {} 的记录的 {}、{} 与 {}，并按 {} 升序排列。",
            nouns.primary_tbl, nouns.child_tbl, nouns.metric, nouns.child_counted, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::Spanish => format!(
            "Une {} y {} para devolver {}, {} y {} donde {} sea distinto de {}, ordenado por {} ascendente.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::Japanese => format!(
            "{} と {} を結合し、{} と {} が異なる行の {}、{}、{} を {} の昇順で返してください。",
            nouns.primary_tbl, nouns.child_tbl, nouns.metric, nouns.child_counted, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::Russian => format!(
            "Соедините {} и {}, чтобы вернуть {}, {} и {}, где {} отличается от {}, по возрастанию {}.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::German => format!(
            "Verbinden Sie {} und {}, um {}, {} und {} zurückzugeben, wobei {} von {} abweicht, aufsteigend nach {}.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::French => format!(
            "Joignez {} et {} pour renvoyer {}, {} et {} lorsque {} diffère de {}, trié par {} croissant.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
        ScenarioLanguage::Indonesian => format!(
            "Gabungkan {} dan {} untuk menampilkan {}, {}, serta {} yang {} berbeda dari {}, diurutkan menurut {} menaik.",
            nouns.primary_tbl, nouns.child_tbl, nouns.pk_cols, nouns.metric, nouns.child_counted, nouns.metric, nouns.child_counted, nouns.child_pk
        ),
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
    let group_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("{pt_q}.{}", qi(k)))
        .chain(std::iter::once(format!("{pt_q}.{}", qi(&world.handle_col))))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT {pt_q}.{}, SUM({leaf_q}.{} * {leaf_q}.{}) AS open_total FROM {pt_q} JOIN {mid_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {mid_q}.{} = {} GROUP BY {group_keys} ORDER BY {pt_q}.{} ASC;",
        qi(&world.handle_col), qi(&st.leaf_qty_col), qi(&st.leaf_unit_col),
        qi(&st.leaf_mid_fk_col), qi(&st.mid_pk_col),
        qi(&st.mid_status_col), sql_str(&st.mid_open_val), qi(&world.handle_col),
    );
    let flaw = format!(
        "SELECT {pt_q}.{}, SUM({leaf_q}.{}) AS open_total FROM {pt_q} JOIN {mid_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {mid_q}.{} = {} GROUP BY {group_keys} ORDER BY {pt_q}.{} ASC;",
        qi(&world.handle_col), qi(&st.leaf_unit_col),
        qi(&st.leaf_mid_fk_col), qi(&st.mid_pk_col),
        qi(&st.mid_status_col), sql_str(&st.mid_open_val), qi(&world.handle_col),
    );
    let open_v = &st.mid_open_val;
    let body = match ctx.language() {
        ScenarioLanguage::English => format!(
            "Join {}, {}, and {} to return {} and the sum of ({} * {}) for records where {} = '{open_v}', sorted by {} ascending.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
        ScenarioLanguage::Chinese => format!(
            "关联 {}、{} 与 {}，对 {} = '{open_v}' 的单据按主记录汇总 ({} * {}) 之和并返回 {}，按 {} 升序排列。",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_status, nouns.leaf_qty, nouns.leaf_unit, nouns.handle, nouns.handle
        ),
        ScenarioLanguage::Spanish => format!(
            "Une {}, {} y {} para devolver {} y la suma de ({} * {}) donde {} = '{open_v}', ordenado por {} ascendente.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
        ScenarioLanguage::Japanese => format!(
            "{}、{}、{} を結合し、{} = '{open_v}' の行について {} ごとの ({} * {}) の合計を {} の昇順で返してください。",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_status, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.handle
        ),
        ScenarioLanguage::Russian => format!(
            "Соедините {}, {} и {}, чтобы вернуть {} и сумму ({} * {}) при {} = '{open_v}' по возрастанию {}.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
        ScenarioLanguage::German => format!(
            "Verbinden Sie {}, {} und {}, um {} sowie die Summe aus ({} * {}) für {} = '{open_v}' aufsteigend nach {} zurückzugeben.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
        ScenarioLanguage::French => format!(
            "Joignez {}, {} et {} pour renvoyer {} et la somme de ({} * {}) où {} = '{open_v}', trié par {} croissant.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
        ScenarioLanguage::Indonesian => format!(
            "Gabungkan {}, {}, dan {} untuk menampilkan {} serta jumlah ({} * {}) saat {} = '{open_v}', diurutkan menurut {} menaik.",
            nouns.primary_tbl, nouns.child_tbl, nouns.leaf_tbl, nouns.handle, nouns.leaf_qty, nouns.leaf_unit, nouns.mid_status, nouns.handle
        ),
    };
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
    let sql = format!(
        "SELECT {pt_q}.{}, COUNT({ct_q}.{}) AS child_count FROM {pt_q} LEFT JOIN {ct_q} ON {join_on} GROUP BY {p_keys}, {pt_q}.{} ORDER BY {pt_q}.{} ASC;",
        qi(&world.handle_col), qi(child_pk), qi(&world.handle_col), qi(&world.handle_col),
    );
    let flaw = format!(
        "SELECT {pt_q}.{}, COUNT(*) AS child_count FROM {pt_q} LEFT JOIN {ct_q} ON {join_on} GROUP BY {p_keys}, {pt_q}.{} ORDER BY {pt_q}.{} ASC;",
        qi(&world.handle_col), qi(&world.handle_col), qi(&world.handle_col),
    );
    let proj = match ctx.language() {
        ScenarioLanguage::English => format!("{} and the count of linked rows in {} (including 0 when unreferenced)", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::Chinese => format!("{} 以及在 {} 中的关联记录数（无关联时计为 0）", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::Spanish => format!("{} y el conteo de filas asociadas en {} (incluyendo 0 si no tiene)", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::Japanese => format!("{} と {} 内の関連行数（0 件の親も含む）", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::Russian => format!("{} и количество связанных строк в {} (включая 0 при отсутствии)", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::German => format!("{} und die Anzahl verknüpfter Zeilen in {} (einschließlich 0 ohne Treffer)", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::French => format!("{} et le nombre de lignes liées dans {} (y compris 0 sans enfant)", nouns.handle, nouns.child_tbl),
        ScenarioLanguage::Indonesian => format!("{} beserta jumlah baris terkait pada {} (termasuk 0 jika kosong)", nouns.handle, nouns.child_tbl),
    };
    let ord = sort_asc_phrase(ctx.language(), &nouns.handle);
    let body = render_localized_read(ctx.language(), en_opening, &nouns.primary_tbl, &proj, None, Some(&ord));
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
        qi(&st.mid_pk_col), qi(&world.handle_col),
        qi(&st.leaf_mid_fk_col), qi(&st.mid_pk_col), qi(&st.leaf_pk_col), qi(&st.mid_pk_col),
    );
    let flaw = format!(
        "SELECT {mid_q}.{}, {pt_q}.{} FROM {mid_q} JOIN {pt_q} ON {join_pm} JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} ORDER BY {mid_q}.{} ASC;",
        qi(&st.mid_pk_col), qi(&world.handle_col),
        qi(&st.leaf_mid_fk_col), qi(&st.mid_pk_col), qi(&st.mid_pk_col),
    );
    let body = match ctx.language() {
        ScenarioLanguage::English => format!(
            "Join {} and {} to return {} and {} for records in {} that have zero child entries in {}, sorted by {} ascending.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
        ScenarioLanguage::Chinese => format!(
            "关联 {} 与 {}，找出在 {} 中没有任何子条目的单据，返回 {} 与 {}，并按 {} 升序排列。",
            nouns.child_tbl, nouns.primary_tbl, nouns.leaf_tbl, nouns.mid_pk, nouns.handle, nouns.mid_pk
        ),
        ScenarioLanguage::Spanish => format!(
            "Une {} y {} para devolver {} y {} de los registros en {} sin entradas hijas en {}, ordenado por {} ascendente.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
        ScenarioLanguage::Japanese => format!(
            "{} と {} を結合し、{} に子明細が 0 件のレコードについて {} と {} を {} の昇順で返してください。",
            nouns.child_tbl, nouns.primary_tbl, nouns.leaf_tbl, nouns.mid_pk, nouns.handle, nouns.mid_pk
        ),
        ScenarioLanguage::Russian => format!(
            "Соедините {} и {}, чтобы вернуть {} и {} для записей в {}, не имеющих строк в {}, по возрастанию {}.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
        ScenarioLanguage::German => format!(
            "Verbinden Sie {} und {}, um {} und {} für Einträge in {} ohne Positionen in {} aufsteigend nach {} auszugeben.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
        ScenarioLanguage::French => format!(
            "Joignez {} et {} pour renvoyer {} et {} des enregistrements de {} sans aucune ligne dans {}, trié par {} croissant.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
        ScenarioLanguage::Indonesian => format!(
            "Gabungkan {} dan {} untuk menampilkan {} serta {} bagi catatan di {} yang tidak memiliki baris di {}, diurutkan menurut {} menaik.",
            nouns.child_tbl, nouns.primary_tbl, nouns.mid_pk, nouns.handle, nouns.child_tbl, nouns.leaf_tbl, nouns.mid_pk
        ),
    };
    (body, sql, None, true, vec![flaw])
}

pub(super) fn pair_list(lang: ScenarioLanguage, a: &str, b: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("{a} and {b}"),
        ScenarioLanguage::Chinese => format!("{a} 与 {b}"),
        ScenarioLanguage::Spanish => format!("{a} y {b}"),
        ScenarioLanguage::Japanese => format!("{a} と {b}"),
        ScenarioLanguage::Russian => format!("{a} и {b}"),
        ScenarioLanguage::German => format!("{a} und {b}"),
        ScenarioLanguage::French => format!("{a} et {b}"),
        ScenarioLanguage::Indonesian => format!("{a} dan {b}"),
    }
}

pub(super) fn triple_list(lang: ScenarioLanguage, a: &str, b: &str, c: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("{a}, {b}, and {c}"),
        ScenarioLanguage::Chinese => format!("{a}、{b} 与 {c}"),
        ScenarioLanguage::Spanish => format!("{a}, {b} y {c}"),
        ScenarioLanguage::Japanese => format!("{a}、{b}、{c}"),
        ScenarioLanguage::Russian => format!("{a}, {b} и {c}"),
        ScenarioLanguage::German => format!("{a}, {b} und {c}"),
        ScenarioLanguage::French => format!("{a}, {b} et {c}"),
        ScenarioLanguage::Indonesian => format!("{a}, {b}, serta {c}"),
    }
}

pub(super) fn sort_asc_phrase(lang: ScenarioLanguage, col: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("sorted by {col} ascending"),
        ScenarioLanguage::Chinese => format!("按 {col} 升序排列"),
        ScenarioLanguage::Spanish => format!("ordenado por {col} ascendente"),
        ScenarioLanguage::Japanese => format!("{col} の昇順で"),
        ScenarioLanguage::Russian => format!("по возрастанию {col}"),
        ScenarioLanguage::German => format!("aufsteigend nach {col}"),
        ScenarioLanguage::French => format!("trié par {col} croissant"),
        ScenarioLanguage::Indonesian => format!("diurutkan menurut {col} menaik"),
    }
}

pub(super) fn sort_desc_limit_phrase(lang: ScenarioLanguage, col: &str, k: usize) -> String {
    match lang {
        ScenarioLanguage::English => format!("sorted by {col} descending, at most {k} rows"),
        ScenarioLanguage::Chinese => format!("按 {col} 降序排列，最多 {k} 行"),
        ScenarioLanguage::Spanish => format!("ordenado por {col} descendente, máximo {k} filas"),
        ScenarioLanguage::Japanese => format!("{col} の降順で最大 {k} 行まで"),
        ScenarioLanguage::Russian => format!("по убыванию {col}, не более {k} строк"),
        ScenarioLanguage::German => format!("absteigend nach {col}, höchstens {k} Zeilen"),
        ScenarioLanguage::French => format!("trié par {col} décroissant, au plus {k} lignes"),
        ScenarioLanguage::Indonesian => format!("diurutkan menurut {col} menurun, paling banyak {k} baris"),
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
                    (Some(f), Some(o)) => format!("For rows matching {f} in {tbl}, return {proj}, {o}."),
                    (Some(f), None) => format!("For rows matching {f} in {tbl}, return {proj}."),
                    (None, Some(o)) => format!("For rows in {tbl}, return {proj}, {o}."),
                    (None, None) => format!("For rows in {tbl}, return {proj}."),
                },
                EnglishPromptOpening::Return | EnglishPromptOpening::Join | EnglishPromptOpening::Reconcile
                | EnglishPromptOpening::Update | EnglishPromptOpening::Insert | EnglishPromptOpening::DeleteOrAbstain =>
                    format!("Return {proj} from {tbl}{tail}."),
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
            (Some(f), Some(o)) => format!("{tbl} のうち {f} を満たす行について、{o} {proj} を返してください。"),
            (Some(f), None) => format!("{tbl} のうち {f} を満たす行について {proj} を返してください。"),
            (None, Some(o)) => format!("{tbl} から {o} {proj} を返してください。"),
            (None, None) => format!("{tbl} から {proj} を返してください。"),
        },
        ScenarioLanguage::Russian => match (filter, order) {
            (Some(f), Some(o)) => format!("Из {tbl} выберите строки при условии {f} и верните {proj}, {o}."),
            (Some(f), None) => format!("Из {tbl} выберите строки при условии {f} и верните {proj}."),
            (None, Some(o)) => format!("Из {tbl} верните {proj}, {o}."),
            (None, None) => format!("Из {tbl} верните {proj}."),
        },
        ScenarioLanguage::German => match (filter, order) {
            (Some(f), Some(o)) => format!("Geben Sie aus {tbl} für Zeilen mit {f} {proj} zurück, {o}."),
            (Some(f), None) => format!("Geben Sie aus {tbl} für Zeilen mit {f} {proj} zurück."),
            (None, Some(o)) => format!("Geben Sie aus {tbl} {proj} zurück, {o}."),
            (None, None) => format!("Geben Sie aus {tbl} {proj} zurück."),
        },
        ScenarioLanguage::French => match (filter, order) {
            (Some(f), Some(o)) => format!("Depuis {tbl}, renvoyez {proj} pour les lignes vérifiant {f}, {o}."),
            (Some(f), None) => format!("Depuis {tbl}, renvoyez {proj} pour les lignes vérifiant {f}."),
            (None, Some(o)) => format!("Depuis {tbl}, renvoyez {proj}, {o}."),
            (None, None) => format!("Depuis {tbl}, renvoyez {proj}."),
        },
        ScenarioLanguage::Indonesian => match (filter, order) {
            (Some(f), Some(o)) => format!("Dari {tbl}, tampilkan {proj} untuk baris dengan {f}, {o}."),
            (Some(f), None) => format!("Dari {tbl}, tampilkan {proj} untuk baris dengan {f}."),
            (None, Some(o)) => format!("Dari {tbl}, tampilkan {proj}, {o}."),
            (None, None) => format!("Dari {tbl}, tampilkan {proj}."),
        },
    }
}
