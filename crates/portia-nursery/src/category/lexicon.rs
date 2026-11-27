//! Strictly disjoint three-partition entity, specimen, keyword, and code-identifier lexicons
//! (`CalibrationFit ⊥ InternalDev ⊥ InternalFresh`), plus normalized word/n-gram and entity
//! overlap verification helpers.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::tape::{CategoryPartition, ChoiceTape, ShrinkStage};
use super::world::{EntityAtom, EntityId, EntityRole};

struct PartitionLexicon {
    agents: &'static [&'static str],
    artifacts: &'static [&'static str],
    locations: &'static [&'static str],
    events: &'static [&'static str],
    metrics: &'static [&'static str],
    specimens: &'static [&'static str],
    qualifiers: &'static [&'static str],
    keywords: &'static [&'static str],
    postscript_markers: &'static [&'static str],
}

const FIT_LEXICON: PartitionLexicon = PartitionLexicon {
    agents: &[
        "alden", "bramwell", "calliope", "dorian", "elowen", "faraday", "galen", "halcyon",
        "isadora", "juniper", "kestrel", "lysander", "marigold", "navarre", "orpheus", "peregrine",
        "quentin", "rosalind", "sylvan", "tamsin", "ulric", "verity", "waverly", "ximena",
    ],
    artifacts: &[
        "astrolabe", "bellows", "chronometer", "dynamo", "escarpment", "flywheel", "galvanometer",
        "heliostat", "inclinometer", "jardinet", "kymograph", "lodestone", "manometer", "nebulizer",
        "orrery", "planimeter", "quadrant", "reticle", "seismograph", "theodolite", "umbilical",
        "vernier", "windlass", "zenithal",
    ],
    locations: &[
        "ambervale", "briarcliff", "cinderford", "dunhollow", "eldermere", "frostwick",
        "glenbarrow", "hartswood", "ironhaven", "jaspergate", "kestrelmoor", "larkspur",
        "mistbourne", "northwatch", "oakenshield", "pinecrest", "quarryside", "ravenscroft",
        "silverbrook", "thornfield",
    ],
    events: &[
        "apogee_window", "beacon_sweep", "calibration_pass", "docking_slot", "equinox_shift",
        "foundry_cycle", "gantry_lift", "harbor_tide", "ignition_hold", "junction_lock",
        "kiln_soak", "lantern_watch", "meridian_check", "nozzle_purge", "orbit_trim",
        "pendulum_beat",
    ],
    metrics: &[
        "aperture_span", "ballast_load", "camber_index", "draft_gauge", "emissivity_band",
        "flux_quota", "gimbal_step", "headroom_mark", "impulse_tally", "journal_count",
        "keel_clearance", "lumen_yield", "modulus_score", "nozzle_thrust", "octave_span",
        "plumb_offset",
    ],
    specimens: &[
        "aconite", "bergamot", "celadine", "delphinium", "edelweiss", "foxglove", "gentian",
        "hawthorn", "imperatoria", "jonquil", "knapweed", "lovage", "marjoram", "nigella",
        "oleander", "pennyroyal", "quassia", "rosemary", "saxifrage", "tarragon",
    ],
    qualifiers: &[
        "amber", "brisk", "cobalt", "dusk", "ember", "flint", "gilded", "hollow", "ivory",
        "jade", "keen", "lunar", "matte", "noble", "ochre", "prime",
    ],
    keywords: &[
        "astrolabe", "chronometer", "flywheel", "heliostat", "lodestone", "orrery", "reticle",
        "theodolite", "vernier", "ambervale", "eldermere", "silverbrook",
    ],
    postscript_markers: &["P.S.", "Postscript:"],
};

const DEV_LEXICON: PartitionLexicon = PartitionLexicon {
    agents: &[
        "ansel", "beatrix", "cassian", "delphine", "evander", "fiora", "gideon", "helena",
        "ignatius", "juliet", "korbin", "leocadia", "malachi", "nerissa", "octavian", "paloma",
        "rafferty", "seraphina", "thaddeus", "ursula", "valerian", "winifred", "yorick", "zinnia",
    ],
    artifacts: &[
        "anemometer", "barograph", "cathetometer", "diffractometer", "electrometer", "fluoroscope",
        "goniometer", "hygrometer", "interferometer", "joulemeter", "katharometer", "lactometer",
        "magnetometer", "nephelometer", "osmometer", "polarimeter", "pyranometer", "refractometer",
        "saccharimeter", "tensiometer", "udometer", "viscometer", "wattmeter", "zymometer",
    ],
    locations: &[
        "aldergrove", "blackthorne", "copperhill", "driftwood", "eastmarch", "fernleigh",
        "greystone", "hazelbrook", "ivybridge", "junipershade", "kingswell", "longmeadow",
        "maplecroft", "nightingale", "otterburn", "pebbleford", "quicksilver", "redwillow",
        "stonehaven", "timberline",
    ],
    events: &[
        "airlock_seal", "bulkhead_test", "conduit_flush", "damper_reset", "exhaust_vent",
        "flyby_track", "gearbox_mesh", "hatch_unlatch", "intake_strobe", "jet_align",
        "keystone_drop", "latch_verify", "manifold_bleed", "nexus_sync", "outfall_gate",
        "piston_dwell",
    ],
    metrics: &[
        "azimuth_tick", "bearing_play", "chord_length", "detent_force", "eddy_factor",
        "filament_draw", "groove_pitch", "helix_angle", "inertia_load", "jolt_margin",
        "kerf_width", "latch_travel", "miter_bevel", "notch_depth", "orifice_bore",
        "pinion_ratio",
    ],
    specimens: &[
        "amaranth", "borage", "chamomile", "dandelion", "echinacea", "fennel", "geranium",
        "hibiscus", "iris", "jasmine", "kalmia", "lavender", "melissa", "nasturtium",
        "origanum", "primula", "quince", "ranunculus", "scabiosa", "trifolium",
    ],
    qualifiers: &[
        "argent", "bronze", "crimson", "dappled", "ebon", "frosted", "garnet", "harbor",
        "indigo", "jet", "velvet", "linen", "mossy", "nacre", "onyx", "pewter",
    ],
    keywords: &[
        "anemometer", "barograph", "goniometer", "hygrometer", "polarimeter", "viscometer",
        "aldergrove", "copperhill", "greystone", "stonehaven", "amaranth", "chamomile",
    ],
    postscript_markers: &["PS:", "Note:"],
};

const FRESH_LEXICON: PartitionLexicon = PartitionLexicon {
    agents: &[
        "alaric", "berenice", "cyprian", "drusilla", "emeritus", "felicity", "gregory", "honoria",
        "ilaria", "jericho", "kassandra", "lucian", "melisande", "nicodemus", "olympia", "phineas",
        "quintus", "rowena", "sebastian", "theodora", "ulrika", "vivienne", "wendelin", "zephyrine",
    ],
    artifacts: &[
        "altimeter", "bolometer", "calorimeter", "densitometer", "ergometer", "fluxmeter",
        "gravimeter", "hodoscope", "integrator", "jerkmeter", "keratometer", "luxmeter",
        "micrometer", "nitrometer", "odosome", "photometer", "quantometer", "radiometer",
        "spectrometer", "tachometer", "ultrasonoscope", "variometer", "wavemeter", "xylometer",
    ],
    locations: &[
        "ashbourne", "birchwood", "clearwater", "deepdale", "elmhurst", "fairhaven",
        "goldcliff", "highgate", "ironwood", "juniperridge", "kelpstone", "lindenvale",
        "meadowbrook", "netherfield", "oakhurst", "portlandia", "queensbury", "riverbend",
        "sunnyvale", "tamarack",
    ],
    events: &[
        "anchor_weigh", "boiler_trim", "capstan_haul", "davit_swing", "engine_telegraph",
        "flare_launch", "gyro_caging", "hawser_tension", "ice_watch", "jib_reef",
        "keel_sound", "log_heave", "mast_stay", "nav_fix", "oar_stroke", "pilot_board",
    ],
    metrics: &[
        "ampere_draw", "baud_ceiling", "candela_peak", "decibel_floor", "erg_budget",
        "farad_rating", "gauss_level", "henry_induct", "joule_quota", "kelvin_delta",
        "lambert_glow", "maxwell_flux", "newton_load", "ohm_resist", "pascal_head",
        "siemens_gain",
    ],
    specimens: &[
        "angelica", "belladonna", "calendula", "digitalis", "euphrasia", "forsythia", "gardenia",
        "heliotrope", "iberis", "jacaranda", "kerria", "lobelia", "magnolia", "nerium",
        "osmanthus", "petunia", "quillaja", "rhododendron", "solidago", "tradescantia",
    ],
    qualifiers: &[
        "azure", "beryl", "coral", "dun", "emerald", "fawn", "granite", "hazel",
        "iridium", "jasper", "khaki", "lilac", "malachite", "nutmeg", "opal", "quartz",
    ],
    keywords: &[
        "altimeter", "bolometer", "calorimeter", "gravimeter", "photometer", "spectrometer",
        "ashbourne", "clearwater", "fairhaven", "riverbend", "calendula", "magnolia",
    ],
    postscript_markers: &["Addendum:", "Appendix:"],
};

fn lexicon_for(partition: CategoryPartition) -> &'static PartitionLexicon {
    match partition {
        CategoryPartition::CalibrationFit => &FIT_LEXICON,
        CategoryPartition::InternalDev => &DEV_LEXICON,
        CategoryPartition::InternalFresh => &FRESH_LEXICON,
    }
}

fn role_pool(lex: &'static PartitionLexicon, role: EntityRole) -> &'static [&'static str] {
    match role {
        EntityRole::Agent => lex.agents,
        EntityRole::Artifact => lex.artifacts,
        EntityRole::Location => lex.locations,
        EntityRole::IntervalEvent => lex.events,
        EntityRole::MetricBearer => lex.metrics,
        EntityRole::CategorySpecimen => lex.specimens,
    }
}

/// Draw `count` pairwise-distinct [`EntityAtom`]s from `tape.root_id.partition`'s isolated lexicon.
pub fn draw_distinct_entities(
    tape: &mut ChoiceTape,
    role: EntityRole,
    count: usize,
    path_prefix: &str,
) -> Vec<EntityAtom> {
    let lex = lexicon_for(tape.root_id.partition);
    let base_pool = role_pool(lex, role);
    let perm = tape.choose_permutation(
        ShrinkStage::Leaf,
        &format!("{path_prefix}/entity_perm"),
        base_pool.len(),
    );
    let use_compound = tape.choose_bool(ShrinkStage::Leaf, &format!("{path_prefix}/compound"));
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let stem = base_pool[perm[idx % perm.len()]].to_ascii_lowercase();
        let surface_ident = if use_compound || idx >= perm.len() {
            let q_idx = tape.choose_index(
                ShrinkStage::Leaf,
                &format!("{path_prefix}/qual_{idx}"),
                lex.qualifiers.len() as u64,
            );
            let qual = lex.qualifiers[q_idx].to_ascii_lowercase();
            if idx >= perm.len() {
                format!("{qual}_{stem}_{idx}")
            } else {
                format!("{qual}_{stem}")
            }
        } else {
            stem
        };
        out.push(EntityAtom {
            id: EntityId(idx as u16),
            role,
            surface_ident,
        });
    }
    out
}

/// Draw a partition-isolated keyword stem for `OutputContract` keyword clauses.
pub fn draw_partition_keyword(tape: &mut ChoiceTape, path: &str) -> String {
    let lex = lexicon_for(tape.root_id.partition);
    let idx = tape.choose_index(ShrinkStage::Leaf, path, lex.keywords.len() as u64);
    lex.keywords[idx].to_owned()
}

/// Draw a postscript marker string for `OutputContract::PostscriptMarker`.
pub fn draw_postscript_marker(tape: &mut ChoiceTape, path: &str) -> String {
    let lex = lexicon_for(tape.root_id.partition);
    let idx = tape.choose_index(ShrinkStage::Leaf, path, lex.postscript_markers.len() as u64);
    lex.postscript_markers[idx].to_owned()
}

/// Return the lowercased postscript marker inventory owned by `partition` (`Astra C5`).
#[must_use]
pub fn partition_postscript_markers(partition: CategoryPartition) -> BTreeSet<String> {
    let lex = lexicon_for(partition);
    lex.postscript_markers
        .iter()
        .map(|m| m.to_ascii_lowercase())
        .collect()
}

/// Return the complete lowercased base stem inventory owned by `partition`.
#[must_use]
pub fn partition_stem_inventory(partition: CategoryPartition) -> BTreeSet<String> {
    let lex = lexicon_for(partition);
    let mut set = BTreeSet::new();
    for slice in [
        lex.agents,
        lex.artifacts,
        lex.locations,
        lex.events,
        lex.metrics,
        lex.specimens,
        lex.qualifiers,
        lex.keywords,
    ] {
        for &item in slice {
            set.insert(item.to_ascii_lowercase());
        }
    }
    set
}

/// Normalize text into lowercase alphanumeric tokens, filtering short function-word boilerplate
/// when computing cross-partition lexical/n-gram overlap reports.
#[must_use]
pub fn normalized_content_tokens(text: &str, strip_stopwords: bool) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "given", "has",
        "have", "if", "in", "into", "is", "it", "not", "of", "on", "only", "or", "option",
        "output", "question", "reply", "response", "return", "select", "that", "the", "then",
        "this", "to", "use", "value", "what", "which", "with", "without", "answer", "correct",
    ];
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .filter(|tok| {
            !strip_stopwords
                || (tok.len() > 2
                    && !tok.chars().all(|c| c.is_ascii_digit())
                    && !STOPWORDS.contains(&tok.as_str()))
        })
        .collect()
}

/// Extract contiguous `n`-grams over normalized tokens.
#[must_use]
pub fn token_ngrams(tokens: &[String], n: usize) -> BTreeSet<String> {
    if n == 0 || tokens.len() < n {
        return BTreeSet::new();
    }
    tokens.windows(n).map(|win| win.join(" ")).collect()
}

/// Cross-partition overlap audit report over rendered prompts and entity inventories.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionOverlapReport {
    pub left_partition: CategoryPartition,
    pub right_partition: CategoryPartition,
    pub exact_prompt_collisions: usize,
    pub shared_entity_idents: BTreeSet<String>,
    pub shared_4grams_count: usize,
    pub left_4grams_total: usize,
    pub right_4grams_total: usize,
}

impl PartitionOverlapReport {
    #[must_use]
    pub fn compute(
        left_partition: CategoryPartition,
        left_prompts: &[String],
        left_entities: &BTreeSet<String>,
        right_partition: CategoryPartition,
        right_prompts: &[String],
        right_entities: &BTreeSet<String>,
    ) -> Self {
        let left_norm_prompts: BTreeSet<String> = left_prompts
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .collect();
        let exact_prompt_collisions = right_prompts
            .iter()
            .filter(|p| left_norm_prompts.contains(&p.trim().to_ascii_lowercase()))
            .count();

        let shared_entity_idents: BTreeSet<String> = left_entities
            .intersection(right_entities)
            .cloned()
            .collect();

        let mut left_4 = BTreeSet::new();
        for p in left_prompts {
            let toks = normalized_content_tokens(p, true);
            left_4.extend(token_ngrams(&toks, 4));
        }
        let mut right_4 = BTreeSet::new();
        for p in right_prompts {
            let toks = normalized_content_tokens(p, true);
            right_4.extend(token_ngrams(&toks, 4));
        }
        let shared_4grams_count = left_4.intersection(&right_4).count();

        Self {
            left_partition,
            right_partition,
            exact_prompt_collisions,
            shared_entity_idents,
            shared_4grams_count,
            left_4grams_total: left_4.len(),
            right_4grams_total: right_4.len(),
        }
    }

    /// Jaccard similarity `|A ∩ B| / |A ∪ B|` over normalized content 4-grams (`0.0` when empty).
    #[must_use]
    pub fn shared_4gram_jaccard(&self) -> f64 {
        let union = self
            .left_4grams_total
            .saturating_add(self.right_4grams_total)
            .saturating_sub(self.shared_4grams_count);
        if union == 0 {
            0.0
        } else {
            (self.shared_4grams_count as f64) / (union as f64)
        }
    }

    /// Containment ceiling `|A ∩ B| / min(|A|, |B|)` over normalized content 4-grams (`0.0` when empty).
    #[must_use]
    pub fn min_side_4gram_overlap_rate(&self) -> f64 {
        let denom = self.left_4grams_total.min(self.right_4grams_total);
        if denom == 0 {
            0.0
        } else {
            (self.shared_4grams_count as f64) / (denom as f64)
        }
    }
}
