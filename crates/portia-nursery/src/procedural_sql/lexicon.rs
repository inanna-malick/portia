//! Partitioned procedural SQL lexicons (`CalibrationTrain` vs `HeldOutEval`) with strictly empty
//! `{}` identifier and entity-slug intersection across partitions and `examples/*.sqlite`.

use std::collections::BTreeSet;

pub use crate::nursery_scenario::WorldPartition;

const VOWEL_FREE_CONSONANTS: &[u8; 20] = b"bcdfghjklmnpqrstvwxz";

/// Synthesize a partition-disjoint, vowel-free opaque gibberish SQL table or column identifier
/// (`tk_qvxkmz` / `ck_kpmzvr` in `CalibrationTrain`, `tx_jwzpnr` / `cx_bvntql` in `HeldOutEval`).
#[must_use]
pub fn opaque_gibberish_ident(
    partition: WorldPartition,
    is_table: bool,
    seed: u64,
    slot: usize,
    used: &mut BTreeSet<String>,
) -> String {
    let pfx = match (partition, is_table) {
        (WorldPartition::CalibrationTrain, true) => "tk",
        (WorldPartition::CalibrationTrain, false) => "ck",
        (WorldPartition::HeldOutEval, true) => "tx",
        (WorldPartition::HeldOutEval, false) => "cx",
    };
    let mut attempt = 0u64;
    loop {
        let h = mix64(seed ^ ((slot as u64).wrapping_mul(0x517C_C1B7)), attempt);
        let mut chars = [0u8; 6];
        let mut rem = h;
        for slot_ch in &mut chars {
            *slot_ch = VOWEL_FREE_CONSONANTS[(rem % 20) as usize];
            rem /= 20;
        }
        let code = std::str::from_utf8(&chars).expect("ascii consonants");
        let cand = format!("{pfx}_{code}");
        if used.insert(cand.clone()) {
            return cand;
        }
        attempt += 1;
    }
}

/// Deterministic splitmix64 hash mixer.
#[must_use]
pub const fn mix64(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Domain-specific semantic concept labels and base stems for one partition slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainLexiconPack {
    pub domain_slug: &'static str,
    pub domain_concept: &'static str,
    pub primary_metric_concept: &'static str,
    pub child_metric_concept: &'static str,
    pub primary_stem: &'static str,
    pub child_stem: &'static str,
    pub leaf_stem: &'static str,
    pub distractor_stem: &'static str,
    pub pk_stem: &'static str,
    pub composite_k1_stem: &'static str,
    pub composite_k2_stem: &'static str,
    pub handle_stem: &'static str,
    pub group_stem: &'static str,
    pub metric_stem: &'static str,
    pub rate_stem: &'static str,
    pub offset_real_stem: &'static str,
    pub drift_real_stem: &'static str,
    pub stamp_stem: &'static str,
    pub slug_prefix: &'static str,
    pub owner_prefix: &'static str,
}

pub const DOMAIN_COUNT_PER_PARTITION: usize = 8;

const TRAIN_DOMAINS: [DomainLexiconPack; DOMAIN_COUNT_PER_PARTITION] = [
    DomainLexiconPack {
        domain_slug: "kiln_pyrometry",
        domain_concept: "ceramic kiln pyrometry",
        primary_metric_concept: "soak temperature ceiling",
        child_metric_concept: "pyrometer cone reading",
        primary_stem: "kiln_sagger_firings",
        child_stem: "pyro_cone_readings",
        leaf_stem: "glaze_coupon_lines",
        distractor_stem: "kiln_flue_baffles",
        pk_stem: "firing_batch_no",
        composite_k1_stem: "sagger_zone_code",
        composite_k2_stem: "hearth_deck_idx",
        handle_stem: "kiln_lot_barcode",
        group_stem: "kiln_soak_cohort",
        metric_stem: "soak_ceiling_deg",
        rate_stem: "fuel_burn_tariff",
        offset_real_stem: "thermocouple_bias_mv",
        drift_real_stem: "pyrometer_drift_mv",
        stamp_stem: "pyro_checked_utc",
        slug_prefix: "KILN-LOT",
        owner_prefix: "cal_kiln_crew",
    },
    DomainLexiconPack {
        domain_slug: "aquifer_pumping",
        domain_concept: "aquifer borehole pumping",
        primary_metric_concept: "drawdown head quota",
        child_metric_concept: "piezometer sample depth",
        primary_stem: "aquifer_borehole_wells",
        child_stem: "drawdown_gauge_logs",
        leaf_stem: "impeller_stage_items",
        distractor_stem: "aquifer_weir_gates",
        pk_stem: "borehole_well_no",
        composite_k1_stem: "basin_tract_code",
        composite_k2_stem: "casing_screen_idx",
        handle_stem: "borehole_well_tag",
        group_stem: "aquifer_lift_cohort",
        metric_stem: "drawdown_quota_cm",
        rate_stem: "kwh_lift_tariff",
        offset_real_stem: "transducer_zero_bar",
        drift_real_stem: "head_sensor_drift_bar",
        stamp_stem: "gauge_verified_utc",
        slug_prefix: "AQUIFER-WELL",
        owner_prefix: "cal_hydro_crew",
    },
    DomainLexiconPack {
        domain_slug: "stepper_litho",
        domain_concept: "lithography stepper exposure",
        primary_metric_concept: "reticle dose target",
        child_metric_concept: "overlay metrology count",
        primary_stem: "stepper_reticle_passes",
        child_stem: "pellicle_dose_checks",
        leaf_stem: "wafer_die_entries",
        distractor_stem: "stepper_chuck_stages",
        pk_stem: "reticle_pass_no",
        composite_k1_stem: "cleanbay_pod_code",
        composite_k2_stem: "turret_slot_idx",
        handle_stem: "wafer_cassette_tag",
        group_stem: "litho_beam_cohort",
        metric_stem: "exposure_dose_mj",
        rate_stem: "laser_pulse_tariff",
        offset_real_stem: "focus_tilt_nm",
        drift_real_stem: "stage_overlay_drift_nm",
        stamp_stem: "metrology_synced_utc",
        slug_prefix: "LITHO-WAFER",
        owner_prefix: "cal_fab_crew",
    },
    DomainLexiconPack {
        domain_slug: "harbor_pilotage",
        domain_concept: "harbor quay pilotage",
        primary_metric_concept: "berth draft allowance",
        child_metric_concept: "soundings lead depth",
        primary_stem: "harbor_quay_berthings",
        child_stem: "pilotage_sounding_logs",
        leaf_stem: "hawser_bollard_lines",
        distractor_stem: "harbor_capstan_winches",
        pk_stem: "berthing_call_no",
        composite_k1_stem: "jetty_finger_code",
        composite_k2_stem: "bollard_post_idx",
        handle_stem: "vessel_manifest_tag",
        group_stem: "tidal_watch_cohort",
        metric_stem: "keel_draft_dm",
        rate_stem: "tug_escort_tariff",
        offset_real_stem: "tide_staff_bias_cm",
        drift_real_stem: "sonar_keel_drift_cm",
        stamp_stem: "sounding_logged_utc",
        slug_prefix: "QUAY-BERTH",
        owner_prefix: "cal_harbor_crew",
    },
    DomainLexiconPack {
        domain_slug: "cryo_biobank",
        domain_concept: "cryogenic dewar biobank",
        primary_metric_concept: "ampoule hold days",
        child_metric_concept: "custody seal reading",
        primary_stem: "biobank_dewar_canisters",
        child_stem: "ampoule_custody_checks",
        leaf_stem: "aliquot_straw_items",
        distractor_stem: "dewar_manifold_valves",
        pk_stem: "canister_rack_no",
        composite_k1_stem: "freezer_aisle_code",
        composite_k2_stem: "cane_sleeve_idx",
        handle_stem: "ampoule_lot_barcode",
        group_stem: "vapor_phase_cohort",
        metric_stem: "cryo_hold_days",
        rate_stem: "ln2_refill_tariff",
        offset_real_stem: "rtd_probe_bias_k",
        drift_real_stem: "neck_thermal_drift_k",
        stamp_stem: "rtd_audited_utc",
        slug_prefix: "DEWAR-LOT",
        owner_prefix: "cal_cryo_crew",
    },
    DomainLexiconPack {
        domain_slug: "crucible_smelt",
        domain_concept: "induction crucible smelting",
        primary_metric_concept: "ingot pour mass",
        child_metric_concept: "slag assay count",
        primary_stem: "crucible_ingot_heats",
        child_stem: "ladle_slag_assays",
        leaf_stem: "billet_strand_lines",
        distractor_stem: "tundish_nozzle_racks",
        pk_stem: "smelt_heat_no",
        composite_k1_stem: "furnace_bay_code",
        composite_k2_stem: "inductor_tap_idx",
        handle_stem: "ingot_cast_barcode",
        group_stem: "alloy_melt_cohort",
        metric_stem: "pour_charge_kg",
        rate_stem: "flux_alloy_tariff",
        offset_real_stem: "lance_emf_bias_mv",
        drift_real_stem: "bath_carbon_drift_pct",
        stamp_stem: "assay_quenched_utc",
        slug_prefix: "SMELT-HEAT",
        owner_prefix: "cal_foundry_crew",
    },
    DomainLexiconPack {
        domain_slug: "penstock_governor",
        domain_concept: "hydro penstock governor",
        primary_metric_concept: "wicket gate aperture",
        child_metric_concept: "scroll pressure reading",
        primary_stem: "penstock_wicket_servos",
        child_stem: "scroll_surge_readings",
        leaf_stem: "runner_vane_items",
        distractor_stem: "tailrace_draft_tubes",
        pk_stem: "wicket_servo_no",
        composite_k1_stem: "powerhouse_unit_code",
        composite_k2_stem: "guide_vane_idx",
        handle_stem: "governor_spool_tag",
        group_stem: "headwater_cohort",
        metric_stem: "gate_stroke_mm",
        rate_stem: "oil_accum_tariff",
        offset_real_stem: "lvdt_null_bias_mm",
        drift_real_stem: "pilot_valve_drift_mm",
        stamp_stem: "governor_stroked_utc",
        slug_prefix: "PENSTOCK-UNIT",
        owner_prefix: "cal_hydrogov_crew",
    },
    DomainLexiconPack {
        domain_slug: "wort_fermenter",
        domain_concept: "brewhouse lauter fermentation",
        primary_metric_concept: "wort gravity plato",
        child_metric_concept: "sparge titration count",
        primary_stem: "lauter_wort_kettles",
        child_stem: "sparge_brix_titrations",
        leaf_stem: "hop_pellet_additions",
        distractor_stem: "whirlpool_trub_cones",
        pk_stem: "kettle_brew_no",
        composite_k1_stem: "cellar_tun_code",
        composite_k2_stem: "jacket_ring_idx",
        handle_stem: "wort_grist_barcode",
        group_stem: "yeast_pitch_cohort",
        metric_stem: "extract_plato_milli",
        rate_stem: "malt_charge_tariff",
        offset_real_stem: "hydrometer_bias_plato",
        drift_real_stem: "attenuation_drift_plato",
        stamp_stem: "brix_sampled_utc",
        slug_prefix: "WORT-BREW",
        owner_prefix: "cal_cellar_crew",
    },
];

const EVAL_DOMAINS: [DomainLexiconPack; DOMAIN_COUNT_PER_PARTITION] = [
    DomainLexiconPack {
        domain_slug: "museum_conservation",
        domain_concept: "museum plinth conservation",
        primary_metric_concept: "vitrine humidity setpoint",
        child_metric_concept: "hygrometer audit count",
        primary_stem: "conservation_plinth_mounts",
        child_stem: "vitrine_hygro_audits",
        leaf_stem: "desiccant_cartridge_lines",
        distractor_stem: "gallery_crating_annex",
        pk_stem: "plinth_mount_key",
        composite_k1_stem: "gallery_wing_ref",
        composite_k2_stem: "plinth_pedestal_slot",
        handle_stem: "artifact_accession_ref",
        group_stem: "curatorial_climate_band",
        metric_stem: "rh_setpoint_permille",
        rate_stem: "silica_regen_cost",
        offset_real_stem: "hygro_zero_offset_rh",
        drift_real_stem: "hygro_span_drift_rh",
        stamp_stem: "last_recalibrated_iso",
        slug_prefix: "PLINTH-ART",
        owner_prefix: "eval_curator_ops",
    },
    DomainLexiconPack {
        domain_slug: "botanical_seedbank",
        domain_concept: "botanical seedlot vault",
        primary_metric_concept: "seedlot viability score",
        child_metric_concept: "sprout tray count",
        primary_stem: "seedbank_accession_vaults",
        child_stem: "germination_tray_audits",
        leaf_stem: "voucher_packet_lines",
        distractor_stem: "herbarium_press_cabinets",
        pk_stem: "seedvault_entry_key",
        composite_k1_stem: "coldroom_corridor_ref",
        composite_k2_stem: "shelf_cubby_slot",
        handle_stem: "taxon_seedlot_ref",
        group_stem: "dormancy_regime_band",
        metric_stem: "viability_score_milli",
        rate_stem: "desiccation_unit_cost",
        offset_real_stem: "moisture_zero_offset_pct",
        drift_real_stem: "equilibrium_drift_pct",
        stamp_stem: "viability_assayed_iso",
        slug_prefix: "SEEDLOT-TAX",
        owner_prefix: "eval_botanist_ops",
    },
    DomainLexiconPack {
        domain_slug: "anechoic_acoustics",
        domain_concept: "anechoic wedge chamber",
        primary_metric_concept: "wedge absorption rating",
        child_metric_concept: "impulse decay frames",
        primary_stem: "anechoic_wedge_chambers",
        child_stem: "impulse_decay_sweeps",
        leaf_stem: "octave_band_splines",
        distractor_stem: "baffle_suspension_grids",
        pk_stem: "anechoic_sweep_key",
        composite_k1_stem: "chamber_quadrant_ref",
        composite_k2_stem: "mic_boom_slot",
        handle_stem: "transducer_rig_ref",
        group_stem: "cutoff_octave_band",
        metric_stem: "absorption_alpha_milli",
        rate_stem: "calibration_rig_cost",
        offset_real_stem: "preamp_zero_offset_db",
        drift_real_stem: "capsule_drift_db",
        stamp_stem: "pistonphone_checked_iso",
        slug_prefix: "ANECHOIC-RIG",
        owner_prefix: "eval_acoustician_ops",
    },
    DomainLexiconPack {
        domain_slug: "postal_conveyor",
        domain_concept: "postal sorting conveyor",
        primary_metric_concept: "chute parcel capacity",
        child_metric_concept: "scanner tally count",
        primary_stem: "sorting_chute_allocations",
        child_stem: "diverter_scan_tickets",
        leaf_stem: "tote_manifest_lines",
        distractor_stem: "singulator_belt_spares",
        pk_stem: "chute_lane_key",
        composite_k1_stem: "mezzanine_aisle_ref",
        composite_k2_stem: "diverter_spur_slot",
        handle_stem: "routing_zip_ref",
        group_stem: "dispatch_cutoff_band",
        metric_stem: "tote_capacity_units",
        rate_stem: "handling_surcharge_cost",
        offset_real_stem: "scale_zero_offset_g",
        drift_real_stem: "loadcell_drift_g",
        stamp_stem: "scale_tared_iso",
        slug_prefix: "CHUTE-LANE",
        owner_prefix: "eval_sortlead_ops",
    },
    DomainLexiconPack {
        domain_slug: "textile_dyehouse",
        domain_concept: "textile mordant dyehouse",
        primary_metric_concept: "liquor bath volume",
        child_metric_concept: "swatch spectrophotometer count",
        primary_stem: "dyehouse_mordant_baths",
        child_stem: "swatch_colorimetry_tickets",
        leaf_stem: "pigment_dosing_lines",
        distractor_stem: "stenter_frame_rollers",
        pk_stem: "dyebath_vessel_key",
        composite_k1_stem: "vat_gallery_ref",
        composite_k2_stem: "jet_beck_slot",
        handle_stem: "fabric_bolt_ref",
        group_stem: "fastness_grade_band",
        metric_stem: "liquor_volume_liters",
        rate_stem: "mordant_reagent_cost",
        offset_real_stem: "ph_probe_offset_mv",
        drift_real_stem: "chroma_delta_drift",
        stamp_stem: "buffer_standardized_iso",
        slug_prefix: "DYEVAT-BOLT",
        owner_prefix: "eval_dyemaster_ops",
    },
    DomainLexiconPack {
        domain_slug: "spectrometer_optics",
        domain_concept: "echelle grating spectrometer",
        primary_metric_concept: "slit photon quota",
        child_metric_concept: "bolometer line count",
        primary_stem: "echelle_grating_channels",
        child_stem: "bolometer_peak_tickets",
        leaf_stem: "spectral_order_lines",
        distractor_stem: "collimator_mirror_mounts",
        pk_stem: "grating_channel_key",
        composite_k1_stem: "optical_bench_ref",
        composite_k2_stem: "turret_groove_slot",
        handle_stem: "lamp_line_ref",
        group_stem: "bandpass_filter_band",
        metric_stem: "photon_quota_kcps",
        rate_stem: "shutter_cycle_cost",
        offset_real_stem: "dark_current_offset_na",
        drift_real_stem: "wavelength_drift_pm",
        stamp_stem: "neon_lamp_aligned_iso",
        slug_prefix: "GRATING-CH",
        owner_prefix: "eval_optics_ops",
    },
    DomainLexiconPack {
        domain_slug: "warehouse_pallet",
        domain_concept: "bonded warehouse rackbin",
        primary_metric_concept: "pallet carton count",
        child_metric_concept: "cycle tally count",
        primary_stem: "warehouse_rackbin_allocations",
        child_stem: "rackbin_tally_tickets",
        leaf_stem: "carton_pick_lines",
        distractor_stem: "forklift_charger_bays",
        pk_stem: "rackbin_entry_key",
        composite_k1_stem: "aisle_sector_ref",
        composite_k2_stem: "rack_bay_slot",
        handle_stem: "pallet_sku_ref",
        group_stem: "thermal_zone_band",
        metric_stem: "carton_qty_on_hand",
        rate_stem: "storage_pallet_cost",
        offset_real_stem: "tare_zero_offset_kg",
        drift_real_stem: "floor_scale_drift_kg",
        stamp_stem: "beam_audited_iso",
        slug_prefix: "RACKBIN-SKU",
        owner_prefix: "eval_steward_ops",
    },
    DomainLexiconPack {
        domain_slug: "piezo_metrology",
        domain_concept: "piezo strain metrology",
        primary_metric_concept: "bridge excitation millivolts",
        child_metric_concept: "shunt verification count",
        primary_stem: "piezo_bridge_calibrations",
        child_stem: "shunt_step_verifications",
        leaf_stem: "harmonic_tap_lines",
        distractor_stem: "faraday_shield_enclosures",
        pk_stem: "bridge_cell_key",
        composite_k1_stem: "gantry_station_ref",
        composite_k2_stem: "channel_card_slot",
        handle_stem: "strain_rosette_ref",
        group_stem: "excitation_tier_band",
        metric_stem: "excitation_span_mv",
        rate_stem: "traceable_cert_cost",
        offset_real_stem: "null_balance_offset_mv",
        drift_real_stem: "bridge_creep_drift_mv",
        stamp_stem: "deadweight_checked_iso",
        slug_prefix: "PIEZO-CELL",
        owner_prefix: "eval_metrology_ops",
    },
];

/// Reserved SQLite keywords and spaced metric headers partitioned strictly across `CalibrationTrain` vs `HeldOutEval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuotedColumnPack {
    /// Strict SQLite reserved keyword for integer ordering/rank (`SELECT kw FROM t` fails unquoted).
    pub order_kw_col: &'static str,
    /// Strict SQLite reserved keyword for text cohort/group (`SELECT kw FROM t` fails unquoted).
    pub group_kw_col: &'static str,
    /// Quoted handle/actor column (`CalibrationTrain` vs `HeldOutEval` strictly disjoint).
    pub handle_kw_col: &'static str,
    /// Strict SQLite reserved keyword for status/check tag (`SELECT kw FROM t` fails unquoted).
    pub check_kw_col: &'static str,
    /// Strict SQLite reserved keyword for positive-checked integer metric (`CHECK ("..." > 0)`).
    pub limit_kw_col: &'static str,
    /// Space-and-parentheses header column requiring ANSI double quotes.
    pub spaced_rate_col: &'static str,
}

const TRAIN_QUOTED_PACKS: [QuotedColumnPack; 4] = [
    QuotedColumnPack {
        order_kw_col: "index",
        group_kw_col: "distinct",
        handle_kw_col: "collate",
        check_kw_col: "default",
        limit_kw_col: "having",
        spaced_rate_col: "Cycle Cost (EUR)",
    },
    QuotedColumnPack {
        order_kw_col: "alter",
        group_kw_col: "escape",
        handle_kw_col: "notnull",
        check_kw_col: "isnull",
        limit_kw_col: "values",
        spaced_rate_col: "Batch Rate (kW)",
    },
    QuotedColumnPack {
        order_kw_col: "index",
        group_kw_col: "collate",
        handle_kw_col: "escape",
        check_kw_col: "distinct",
        limit_kw_col: "having",
        spaced_rate_col: "Slot Cap (Units)",
    },
    QuotedColumnPack {
        order_kw_col: "alter",
        group_kw_col: "default",
        handle_kw_col: "notnull",
        check_kw_col: "isnull",
        limit_kw_col: "values",
        spaced_rate_col: "Stage Margin (Pct)",
    },
];

const EVAL_QUOTED_PACKS: [QuotedColumnPack; 4] = [
    QuotedColumnPack {
        order_kw_col: "order",
        group_kw_col: "group",
        handle_kw_col: "user",
        check_kw_col: "check",
        limit_kw_col: "limit",
        spaced_rate_col: "Unit Cost (USD)",
    },
    QuotedColumnPack {
        order_kw_col: "union",
        group_kw_col: "unique",
        handle_kw_col: "foreign",
        check_kw_col: "references",
        limit_kw_col: "constraint",
        spaced_rate_col: "Net Drift (mV)",
    },
    QuotedColumnPack {
        order_kw_col: "order",
        group_kw_col: "union",
        handle_kw_col: "references",
        check_kw_col: "constraint",
        limit_kw_col: "limit",
        spaced_rate_col: "Line Tariff (CHF)",
    },
    QuotedColumnPack {
        order_kw_col: "unique",
        group_kw_col: "group",
        handle_kw_col: "user",
        check_kw_col: "check",
        limit_kw_col: "foreign",
        spaced_rate_col: "Rack Fee (CAD)",
    },
];

const TRAIN_QUALIFIERS: [&str; 8] = [
    "hearth", "sagger", "borehole", "reticle", "quay", "dewar", "crucible", "penstock",
];

const EVAL_QUALIFIERS: [&str; 8] = [
    "vitrine", "seedlot", "anechoic", "chute", "mordant", "echelle", "rackbin", "rosette",
];

#[must_use]
pub fn domain_pack(partition: WorldPartition, domain_index: usize) -> DomainLexiconPack {
    let idx = domain_index % DOMAIN_COUNT_PER_PARTITION;
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_DOMAINS[idx],
        WorldPartition::HeldOutEval => EVAL_DOMAINS[idx],
    }
}

#[must_use]
pub fn quoted_column_pack(partition: WorldPartition, seed: u64) -> QuotedColumnPack {
    let idx = (mix64(seed, 0xA11C_E001) as usize) % 4;
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_QUOTED_PACKS[idx],
        WorldPartition::HeldOutEval => EVAL_QUOTED_PACKS[idx],
    }
}

#[must_use]
pub fn qualifier_token(partition: WorldPartition, seed: u64, slot: usize) -> &'static str {
    let idx = (mix64(seed, 0xB22D_F002 ^ (slot as u64)) as usize) % 8;
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_QUALIFIERS[idx],
        WorldPartition::HeldOutEval => EVAL_QUALIFIERS[idx],
    }
}

#[must_use]
pub fn distractor_table_name(
    partition: WorldPartition,
    pack: &DomainLexiconPack,
    seed: u64,
    index: usize,
) -> String {
    let qual = qualifier_token(partition, seed, index + 17);
    let suffix = match partition {
        WorldPartition::CalibrationTrain => format!("c{:02}", index + 1),
        WorldPartition::HeldOutEval => format!("e{:02}", index + 1),
    };
    format!("{}_{qual}_{suffix}", pack.distractor_stem)
}

#[must_use]
pub fn extra_facet_column_name(partition: WorldPartition, seed: u64, index: usize) -> String {
    let qual = qualifier_token(partition, seed, index + 41);
    match partition {
        WorldPartition::CalibrationTrain => format!("cal_{qual}_reading_{:02}", index + 1),
        WorldPartition::HeldOutEval => format!("eval_{qual}_metric_{:02}", index + 1),
    }
}

#[must_use]
pub fn decoy_column_name(partition: WorldPartition, index: usize) -> String {
    match partition {
        WorldPartition::CalibrationTrain => format!("cal_obsolete_pad_{:02}", index + 1),
        WorldPartition::HeldOutEval => format!("eval_deprecated_decoy_{:02}", index + 1),
    }
}

#[must_use]
pub fn child_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_ticket_seq_no",
        WorldPartition::HeldOutEval => "eval_ticket_entry_key",
    }
}

#[must_use]
pub fn child_counted_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_observed_tally",
        WorldPartition::HeldOutEval => "eval_counted_units",
    }
}

#[must_use]
pub fn child_note_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_inspector_memo",
        WorldPartition::HeldOutEval => "eval_auditor_remark",
    }
}

#[must_use]
pub fn mid_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_manifest_seq_no",
        WorldPartition::HeldOutEval => "eval_ledger_doc_key",
    }
}

#[must_use]
pub fn mid_status_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_manifest_phase",
        WorldPartition::HeldOutEval => "eval_ledger_disposition",
    }
}

#[must_use]
pub fn mid_stamp_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_manifest_logged_on",
        WorldPartition::HeldOutEval => "eval_ledger_issued_on",
    }
}

#[must_use]
pub fn leaf_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_line_seq_no",
        WorldPartition::HeldOutEval => "eval_item_row_key",
    }
}

#[must_use]
pub fn leaf_item_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_reagent_lot_code",
        WorldPartition::HeldOutEval => "eval_component_sku_code",
    }
}

#[must_use]
pub fn leaf_qty_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_batch_units",
        WorldPartition::HeldOutEval => "eval_line_quantity",
    }
}

#[must_use]
pub fn leaf_unit_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_unit_millicredits",
        WorldPartition::HeldOutEval => "eval_unit_tariff_cents",
    }
}

#[must_use]
pub fn distractor_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "cal_aux_slot_no",
        WorldPartition::HeldOutEval => "eval_aux_entry_key",
    }
}

/// Complete lowercased identifier and string-literal inventory extracted from a world for
/// empty-intersection verification (`Train ⊥ Eval ⊥ examples/*.sqlite`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorldIdentifierInventory {
    pub tables_lower: BTreeSet<String>,
    pub columns_lower: BTreeSet<String>,
    pub slugs_lower: BTreeSet<String>,
}

impl WorldIdentifierInventory {
    #[must_use]
    pub fn all_identifiers_lower(&self) -> BTreeSet<String> {
        self.tables_lower
            .iter()
            .chain(self.columns_lower.iter())
            .cloned()
            .collect()
    }

    pub fn extend_from(&mut self, other: &Self) {
        self.tables_lower.extend(other.tables_lower.iter().cloned());
        self.columns_lower
            .extend(other.columns_lower.iter().cloned());
        self.slugs_lower.extend(other.slugs_lower.iter().cloned());
    }
}
