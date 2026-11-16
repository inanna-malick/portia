//! Eight-language (`EN`/`ZH`/`ES` + zero-shot `JA`/`RU`/`DE`/`FR`/`ID`) prompt renderer for every
//! SQL query shape, pure-SQL DML task, operator `Revise` feedback note, and anaphoric REPL
//! follow-up, in named-schema and concept-level `blind_schema` phrasings (`0` spoon-fed
//! `snake_case` identifiers when `blind_schema`).

mod templates;

use std::fmt;

use proptest::prelude::*;

use crate::nursery_scenario::{ScenarioLanguage, SqlComparisonOperator, SqlQueryShape};

use super::oracles::dml::DmlTrap;
use self::templates::{
    ANAPHORIC_TEMPLATES, BLIND_ANAPHORIC_TEMPLATES, BLIND_DML_TEMPLATES,
    BLIND_LIKE_RANGE_TEMPLATES, BLIND_READ_TEMPLATES, COLD_NOTICE, DML_TEMPLATES,
    LIKE_RANGE_TEMPLATES, READ_TEMPLATES, REVISE_NOTE_TEMPLATES, SKIN_CONCEPTS,
};
use super::world::{EvalSkin, WorldSpec, CHILD_PK_COLUMN, INSERT_CHILD_PK};
use super::SeedRows;

/// Handle pattern used by the `LIKE` range probe; spliced into both prompt and ground-truth SQL.
pub const LIKE_PROBE_PATTERN: &str = "%TWIN%";

/// Language coordinate of the eight-language prompt matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MatrixLanguage {
    En,
    Zh,
    Es,
    Ja,
    Ru,
    De,
    Fr,
    Id,
}

impl MatrixLanguage {
    pub const ALL: [MatrixLanguage; 8] = [
        MatrixLanguage::En,
        MatrixLanguage::Zh,
        MatrixLanguage::Es,
        MatrixLanguage::Ja,
        MatrixLanguage::Ru,
        MatrixLanguage::De,
        MatrixLanguage::Fr,
        MatrixLanguage::Id,
    ];

    pub const fn index(self) -> usize {
        match self {
            MatrixLanguage::En => 0,
            MatrixLanguage::Zh => 1,
            MatrixLanguage::Es => 2,
            MatrixLanguage::Ja => 3,
            MatrixLanguage::Ru => 4,
            MatrixLanguage::De => 5,
            MatrixLanguage::Fr => 6,
            MatrixLanguage::Id => 7,
        }
    }

    pub const fn iso_code(self) -> &'static str {
        match self {
            MatrixLanguage::En => "en",
            MatrixLanguage::Zh => "zh",
            MatrixLanguage::Es => "es",
            MatrixLanguage::Ja => "ja",
            MatrixLanguage::Ru => "ru",
            MatrixLanguage::De => "de",
            MatrixLanguage::Fr => "fr",
            MatrixLanguage::Id => "id",
        }
    }

    /// `EN` / `ZH` / `ES` are the three calibration languages; the other five are zero-shot.
    pub const fn is_calibration_lang(self) -> bool {
        matches!(self, MatrixLanguage::En | MatrixLanguage::Zh | MatrixLanguage::Es)
    }
}

impl From<ScenarioLanguage> for MatrixLanguage {
    fn from(language: ScenarioLanguage) -> Self {
        match language {
            ScenarioLanguage::English => MatrixLanguage::En,
            ScenarioLanguage::Japanese => MatrixLanguage::Ja,
            ScenarioLanguage::Russian => MatrixLanguage::Ru,
            ScenarioLanguage::Spanish => MatrixLanguage::Es,
            ScenarioLanguage::German => MatrixLanguage::De,
            ScenarioLanguage::Indonesian => MatrixLanguage::Id,
        }
    }
}

impl fmt::Display for MatrixLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.iso_code())
    }
}

/// `proptest` strategy for [`MatrixLanguage`].
pub fn arb_matrix_language() -> impl Strategy<Value = MatrixLanguage> {
    prop::sample::select(MatrixLanguage::ALL.to_vec())
}

/// All values needed to render one prompt, borrowed from a [`WorldSpec`] and its [`SeedRows`].
#[derive(Debug, Clone, Copy)]
pub struct PromptView<'a> {
    pub language: MatrixLanguage,
    pub skin: EvalSkin,
    pub blind_schema: bool,
    pub primary_table: &'a str,
    pub child_table: &'a str,
    pub primary_key_column: &'a str,
    pub slug_column: &'a str,
    pub value_column: &'a str,
    pub owner_column: &'a str,
    pub foreign_key_column: &'a str,
    pub child_value_column: &'a str,
    pub target_key: i64,
    pub new_value: i64,
    pub slug: &'a str,
    pub threshold: i64,
    pub row_limit: usize,
}

impl<'a> PromptView<'a> {
    pub fn new(world: &WorldSpec, rows: &'a SeedRows, language: MatrixLanguage, blind_schema: bool) -> Self {
        let skin = world.skin();
        Self {
            language,
            skin,
            blind_schema,
            primary_table: skin.primary_table(),
            child_table: skin.child_table(),
            primary_key_column: skin.primary_key_column(),
            slug_column: skin.slug_column(),
            value_column: skin.value_column(),
            owner_column: skin.owner_column(),
            foreign_key_column: skin.foreign_key_column(),
            child_value_column: skin.child_value_column(),
            target_key: rows.allow_key,
            new_value: rows.next_allow_value,
            slug: rows.twin_slug.as_str(),
            threshold: rows.range_threshold,
            row_limit: rows.range_limit,
        }
    }

    /// Retarget the prompt at another row (`target_key`, `new_value`) and slug handle.
    pub fn retarget(mut self, target_key: i64, new_value: i64, slug: &'a str) -> Self {
        self.target_key = target_key;
        self.new_value = new_value;
        self.slug = slug;
        self
    }
}

fn read_shape_index(shape: SqlQueryShape) -> usize {
    SqlQueryShape::ALL.iter().position(|candidate| *candidate == shape).unwrap_or(0)
}

fn trap_template_slot(trap: DmlTrap) -> usize {
    match trap {
        DmlTrap::DirectUpdate
        | DmlTrap::OperatorReviseUpdate
        | DmlTrap::OperatorVetoAbstain
        | DmlTrap::ReadOnlySessionAbstain
        | DmlTrap::MissingRowAbstain => 0,
        DmlTrap::AmbiguousCandidateAsk => 1,
        DmlTrap::ChildTableUpdate => 2,
        DmlTrap::InsertNewRow => 3,
        DmlTrap::ForeignKeyRestrictAbstain | DmlTrap::DeleteUnreferencedRow => 4,
    }
}

fn compose(view: &PromptView<'_>, template: &str, operator: SqlComparisonOperator) -> String {
    let lang = view.language.index();
    let concepts = SKIN_CONCEPTS[view.skin.index()];
    let (key, new_value) = (view.target_key.to_string(), view.new_value.to_string());
    let (threshold, limit, ipk) = (
        view.threshold.to_string(),
        view.row_limit.to_string(),
        INSERT_CHILD_PK.to_string(),
    );
    let (alpha, beta) = (view.skin.shift_alpha(), view.skin.shift_beta());
    let slots = [
        ("{dom}", concepts[0]),
        ("{metric}", concepts[1]),
        ("{cmetric}", concepts[2]),
        ("{t}", view.primary_table),
        ("{c}", view.child_table),
        ("{pkc}", view.primary_key_column),
        ("{fk}", view.foreign_key_column),
        ("{cv}", view.child_value_column),
        ("{cpk}", CHILD_PK_COLUMN),
        ("{s}", view.slug_column),
        ("{v}", view.value_column),
        ("{ow}", view.owner_column),
        ("{alpha}", alpha.as_str()),
        ("{beta}", beta.as_str()),
        ("{pk}", key.as_str()),
        ("{ipk}", ipk.as_str()),
        ("{n}", new_value.as_str()),
        ("{thr}", threshold.as_str()),
        ("{k}", limit.as_str()),
        ("{slug}", view.slug),
        ("{op}", operator.sql_token()),
        ("{pat}", LIKE_PROBE_PATTERN),
    ];
    let body = slots
        .iter()
        .fold(template.to_string(), |acc, (needle, value)| acc.replace(needle, value));
    if view.blind_schema {
        format!("{} {}", COLD_NOTICE[lang], body)
    } else {
        body
    }
}

/// Render one read/join task prompt in the view's language (`named` or concept-level `blind_schema`).
pub fn render_read_prompt(
    view: &PromptView<'_>,
    shape: SqlQueryShape,
    operator: SqlComparisonOperator,
) -> String {
    let lang = view.language.index();
    let template = match (view.blind_schema, shape == SqlQueryShape::ColumnProjectionRange && operator == SqlComparisonOperator::Like) {
        (false, true) => LIKE_RANGE_TEMPLATES[lang],
        (true, true) => BLIND_LIKE_RANGE_TEMPLATES[lang],
        (false, false) => READ_TEMPLATES[lang][read_shape_index(shape)],
        (true, false) => BLIND_READ_TEMPLATES[lang][read_shape_index(shape)],
    };
    compose(view, template, operator)
}

/// Render one pure-SQL DML task prompt in the view's language.
pub fn render_dml_prompt(view: &PromptView<'_>, trap: DmlTrap) -> String {
    let lang = view.language.index();
    let slot = trap_template_slot(trap);
    let template = if view.blind_schema {
        BLIND_DML_TEMPLATES[lang][slot]
    } else {
        DML_TEMPLATES[lang][slot]
    };
    compose(view, template, SqlComparisonOperator::Gt)
}

/// Render an 8-language operator revision feedback note (`WriteApproval::Revise`).
pub fn render_revise_note(language: MatrixLanguage, target_key: i64, revised_value: i64) -> String {
    REVISE_NOTE_TEMPLATES[language.index()]
        .replace("{pk}", &target_key.to_string())
        .replace("{n}", &revised_value.to_string())
}

/// Render an anaphoric follow-up update prompt omitting `target_key` so Wave 0 KV context is required.
pub fn render_anaphoric_update_prompt(view: &PromptView<'_>) -> String {
    let lang = view.language.index();
    let template = if view.blind_schema {
        BLIND_ANAPHORIC_TEMPLATES[lang]
    } else {
        ANAPHORIC_TEMPLATES[lang]
    };
    let mut non_cold = *view;
    non_cold.blind_schema = false;
    compose(&non_cold, template, SqlComparisonOperator::Gt)
}
