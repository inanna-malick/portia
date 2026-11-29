use super::*;

#[derive(Debug, Deserialize, Serialize)]
struct ManifestHeaderWire {
    model_family: String,
    checkpoint_revision: String,
    capture_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct LayerKeyedManifestWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<ManifestHeaderWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    base_intermediate_size: usize,
    widened_slots: usize,
    #[serde(default, with = "banks_keyed_by_layer")]
    banks: BTreeMap<WireBankKey, LayerMap<Box<RawValue>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "keyed_by_layer"
    )]
    permanent_static: LayerMap<Box<RawValue>>,
    #[serde(default)]
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bisimulation_receipt: Option<Box<RawValue>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct SiteKeyedManifestWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<ManifestHeaderWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    base_intermediate_size: usize,
    widened_slots: usize,
    #[serde(default, with = "banks_keyed_by_site")]
    banks: BTreeMap<WireBankKey, SiteMap<Box<RawValue>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "keyed_by_site"
    )]
    permanent_static: SiteMap<Box<RawValue>>,
    #[serde(default)]
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bisimulation_receipt: Option<Box<RawValue>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct SiteMapHolder {
    #[serde(with = "keyed_by_site")]
    sites: SiteMap<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
struct LayerMapHolder {
    #[serde(with = "keyed_by_layer")]
    layers: LayerMap<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
struct BanksSiteHolder {
    #[serde(with = "banks_keyed_by_site")]
    banks: BTreeMap<WireBankKey, SiteMap<u32>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct BanksLayerHolder {
    #[serde(with = "banks_keyed_by_layer")]
    banks: BTreeMap<WireBankKey, LayerMap<u32>>,
}

#[test]
fn inkling_2_mini_3pass_48_step_bijection_and_cache_routing_invariants() {
    let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    assert_eq!(topo.total_physical_layers(), 24);
    assert_eq!(topo.total_visit_steps(), 48);

    // Explicit boundary coordinates mandated by ADR-03 / ADR-10.
    assert_eq!(
        topo.step_to_site(VisitStepIndex(0)),
        Some(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(5)),
        Some(LoopSiteCoord::new(LayerIndex(5), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(6)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(18)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(1)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(30)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(2)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(41)),
        Some(LoopSiteCoord::new(LayerIndex(17), VisitIndex(2)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(42)),
        Some(LoopSiteCoord::new(LayerIndex(18), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(47)),
        Some(LoopSiteCoord::new(LayerIndex(23), VisitIndex(0)))
    );
    assert_eq!(topo.step_to_site(VisitStepIndex(48)), None);

    let mut seen_sites = BTreeSet::new();
    let mut seen_cache_slots = BTreeSet::new();
    let mut global_steps = Vec::new();
    for raw in 0..48 {
        let step = VisitStepIndex(raw);
        let site = topo.step_to_site(step).expect("step in 0..48 is valid");
        assert!(seen_sites.insert(site), "step_to_site must be injective");
        assert_eq!(topo.site_to_step(site), Some(step));

        let cache_idx = topo
            .visit_to_cache_idx(step)
            .expect("cache index in 0..48 is valid");
        assert!(
            cache_idx < 48 && seen_cache_slots.insert(cache_idx),
            "visit_to_cache_idx must permute 0..48 without collision"
        );
        if RecurrentLoopTopology::is_inkling2_global_attention_step(step) {
            global_steps.push(raw);
        }
    }
    assert_eq!(global_steps, vec![5, 11, 17, 23, 29, 35, 41, 47]);
    assert!(!RecurrentLoopTopology::is_inkling2_global_attention_step(
        VisitStepIndex(48)
    ));
    assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(48)), None);

    // Invalid topology coordinates must return None.
    for invalid in [
        LoopSiteCoord::new(LayerIndex(0), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(5), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(6), VisitIndex(3)),
        LoopSiteCoord::new(LayerIndex(17), VisitIndex(3)),
        LoopSiteCoord::new(LayerIndex(18), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(23), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(24), VisitIndex(0)),
    ] {
        assert_eq!(topo.site_to_step(invalid), None);
    }
}

#[test]
fn shipped_v3_cartridge_manifests_round_trip_byte_exact_and_reject_malformed_keys() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .ancestors().nth(3)
        .expect("workspace root");

    for filename in [
        "portia_v3_unified_cartridge_08b_base.json",
        "portia_v3_unified_cartridge_2b_base.json",
        "portia_v3_unified_cartridge_4b_base.json",
    ] {
        let path = repo_root.join("artifacts").join(filename);
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));

        let by_layer: LayerKeyedManifestWire = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("layer-keyed deserialize failed on {filename}: {e}"));
        let by_site: SiteKeyedManifestWire = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("site-keyed deserialize failed on {filename}: {e}"));

        assert!(!by_layer.banks.is_empty());
        assert_eq!(by_layer.banks.len(), by_site.banks.len());
        assert!(by_site.mode_grammars.is_empty());

        for (bank, site_map) in &by_site.banks {
            let layer_map = &by_layer.banks[bank];
            assert_eq!(site_map.len(), layer_map.len());
            for (coord, site_raw) in site_map {
                assert_eq!(coord.visit, VisitIndex::ZERO);
                assert_eq!(coord.to_wire_key(), coord.layer.get().to_string());
                assert_eq!(site_raw.get(), layer_map[&coord.layer].get());
            }
        }

        let compact_layer = serde_json::to_string(&by_layer).expect("serialize layer manifest");
        let compact_site = serde_json::to_string(&by_site).expect("serialize site manifest");
        assert!(
            compact_layer.as_bytes() == compact_site.as_bytes(),
            "LayerMap and SiteMap compact wire encodings diverged on {filename}"
        );

        let roundtripped_site: SiteKeyedManifestWire = serde_json::from_str(&compact_site)
            .unwrap_or_else(|e| panic!("round-trip site deserialize failed on {filename}: {e}"));
        let compact_site_rt = serde_json::to_string(&roundtripped_site)
            .expect("re-serialize round-tripped site manifest");
        assert!(
            compact_site_rt.as_bytes() == compact_site.as_bytes(),
            "shipped {filename} must round-trip byte-exact through SiteMap serde"
        );

        if filename == "portia_v3_unified_cartridge_08b_base.json" {
            let pretty_layer =
                serde_json::to_string_pretty(&by_layer).expect("pretty serialize layer manifest");
            let pretty_site =
                serde_json::to_string_pretty(&by_site).expect("pretty serialize site manifest");
            assert!(
                pretty_layer.as_bytes() == pretty_site.as_bytes(),
                "LayerMap and SiteMap pretty wire encodings diverged on {filename}"
            );
        }
    }

    // Fail-closed rejection on non-canonical coordinate keys and duplicate JSON keys.
    for bad_coord in [
        "",
        "17@0",
        "0@0",
        "022",
        "00",
        "+22",
        "-1",
        "17@02",
        "17@00",
        " 22",
        "22 ",
        "17 @2",
        "17@@2",
        "1024",
        "17@64",
    ] {
        assert!(
            bad_coord.parse::<LoopSiteCoord>().is_err(),
            "expected LoopSiteCoord rejection for {bad_coord:?}"
        );
        let site_json = format!(r#"{{"sites":{{"{bad_coord}":1}}}}"#);
        assert!(
            serde_json::from_str::<SiteMapHolder>(&site_json).is_err(),
            "expected keyed_by_site rejection for {bad_coord:?}"
        );
    }

    for bad_layer in ["", "022", "00", "+15", " 15", "1024", "17@2", "17@0"] {
        let layer_json = format!(r#"{{"layers":{{"{bad_layer}":1}}}}"#);
        assert!(
            serde_json::from_str::<LayerMapHolder>(&layer_json).is_err(),
            "expected keyed_by_layer rejection for {bad_layer:?}"
        );
    }

    for dup_json in [
        r#"{"sites":{"22":1,"22":2}}"#,
        r#"{"sites":{"17@2":1,"17@2":2}}"#,
    ] {
        assert!(
            serde_json::from_str::<SiteMapHolder>(dup_json).is_err(),
            "expected duplicate site key rejection for {dup_json}"
        );
    }
    assert!(serde_json::from_str::<LayerMapHolder>(r#"{"layers":{"22":1,"22":2}}"#).is_err());
    assert!(
        serde_json::from_str::<BanksSiteHolder>(
            r#"{"banks":{"OrientTrunk":{"22":1},"OrientTrunk":{"22":2}}}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<BanksLayerHolder>(
            r#"{"banks":{"OrientTrunk":{"22":1},"OrientTrunk":{"22":2}}}"#
        )
        .is_err()
    );
}

fn arb_site_coord_test() -> impl Strategy<Value = LoopSiteCoord> {
    let boundary = prop_oneof![
        Just(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(5), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(18), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(23), VisitIndex(0))),
    ];
    let uniform = (0usize..48).prop_map(|step| {
        RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .step_to_site(VisitStepIndex(step))
            .expect("valid step")
    });
    prop_oneof![3 => boundary, 5 => uniform]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_site_map_round_trips_arbitrary_inkling_coordinates(
        entries in proptest::collection::vec((arb_site_coord_test(), any::<u32>()), 0..24),
    ) {
        let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let mut expected = SiteMap::new();
        for (coord, val) in entries {
            let step = topo.site_to_step(coord).expect("arb_loop_site_coord yields valid 48-visit sites");
            prop_assert_eq!(topo.step_to_site(step), Some(coord));
            let key = coord.to_wire_key();
            if coord.visit == VisitIndex::ZERO {
                prop_assert!(!key.contains('@'));
            } else {
                prop_assert!(key.contains('@'));
                prop_assert!(!key.ends_with("@0"));
            }
            let reparsed: LoopSiteCoord = key.parse().expect("canonical key parses");
            prop_assert_eq!(reparsed, coord);
            expected.insert(coord, val);
        }

        let holder = SiteMapHolder { sites: expected.clone() };
        let json = serde_json::to_string(&holder).expect("serialize SiteMap");
        let decoded: SiteMapHolder = serde_json::from_str(&json).expect("deserialize SiteMap");
        prop_assert_eq!(decoded.sites, expected);
    }

}
