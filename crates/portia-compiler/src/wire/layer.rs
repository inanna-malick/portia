//! Canonical string-key serde re-exports from `portia_core::coords` (`LayerMap`, `SiteMap`,
//! `keyed_by_layer`, `banks_keyed_by_layer`, `keyed_by_site`, `banks_keyed_by_site`, `ADR-03`).

pub use portia_core::coords::{
    banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site,
    parse_canonical_layer_key, parse_canonical_site_key, CanonicalLayerMapWire,
    CanonicalSiteMapWire, LayerMap, SiteMap, MAX_WIRE_LAYER_INDEX,
};

#[cfg(test)]
mod tests {
    use super::{banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site, LayerMap, SiteMap};
    use portia_core::{CartridgeBank, LayerIndex, LoopSiteCoord, VisitIndex, WireBankKey};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummyLayerDoc {
        #[serde(with = "keyed_by_layer")]
        layers: LayerMap<u32>,
        #[serde(default, with = "banks_keyed_by_layer")]
        banks: BTreeMap<WireBankKey, LayerMap<u32>>,
    }

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummySiteDoc {
        #[serde(with = "keyed_by_site")]
        sites: SiteMap<u32>,
        #[serde(default, with = "banks_keyed_by_site")]
        banks: BTreeMap<WireBankKey, SiteMap<u32>>,
    }

    #[test]
    fn canonical_layer_keys_round_trip_and_accept_zero_to_1023() {
        let raw = r#"{"layers":{"0":10,"22":220,"1023":999},"banks":{"OrientTrunk":{"22":7}}}"#;
        let parsed: DummyLayerDoc = serde_json::from_str(raw).expect("canonical keys must parse");
        assert_eq!(parsed.layers[&LayerIndex::new(0)], 10);
        assert_eq!(parsed.layers[&LayerIndex::new(22)], 220);
        assert_eq!(parsed.layers[&LayerIndex::new(1023)], 999);
        assert_eq!(
            parsed.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&LayerIndex::new(22)],
            7
        );
        let round: DummyLayerDoc =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(round, parsed);
    }

    #[test]
    fn canonical_site_keys_round_trip_and_reject_visit_zero_suffix() {
        let raw =
            r#"{"sites":{"22":220,"17@2":410},"banks":{"ExoRole:implementer":{"17@1":11}}}"#;
        let parsed: DummySiteDoc = serde_json::from_str(raw).expect("canonical site keys must parse");
        assert_eq!(parsed.sites[&LoopSiteCoord::from_layer(LayerIndex::new(22))], 220);
        assert_eq!(
            parsed.sites[&LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2))],
            410
        );
        let round_json = serde_json::to_string(&parsed).unwrap();
        assert!(round_json.contains("\"22\":220"));
        assert!(round_json.contains("\"17@2\":410"));
        let round: DummySiteDoc = serde_json::from_str(&round_json).unwrap();
        assert_eq!(round, parsed);

        assert!(serde_json::from_str::<DummySiteDoc>(r#"{"sites":{"17@0":1}}"#).is_err());
        assert!(serde_json::from_str::<DummySiteDoc>(r#"{"sites":{"17@02":1}}"#).is_err());
    }

    #[test]
    fn non_canonical_and_out_of_range_layer_keys_fail_closed() {
        let bad_keys = [
            "", "+22", "-1", "00", "022", "0022", " 22", "22 ", "\t22", "22\n", "1024", "4096",
            "999999999999999999999", "22a", "0x16",
        ];
        for bad in bad_keys {
            let doc_top = format!(r#"{{"layers":{{{bad:?}:1}}}}"#);
            assert!(
                serde_json::from_str::<DummyLayerDoc>(&doc_top).is_err(),
                "top-level LayerMap accepted non-canonical key {bad:?}"
            );
            let doc_bank = format!(r#"{{"layers":{{"0":1}},"banks":{{"OrientTrunk":{{{bad:?}:1}}}}}}"#);
            assert!(
                serde_json::from_str::<DummyLayerDoc>(&doc_bank).is_err(),
                "banks LayerMap accepted non-canonical key {bad:?}"
            );
        }
    }

    #[test]
    fn duplicate_and_aliased_layer_or_bank_keys_fail_closed() {
        let dup_cases = [
            r#"{"layers":{"22":1,"22":2}}"#,
            r#"{"layers":{"022":1,"22":2}}"#,
            r#"{"layers":{"22":1,"022":2}}"#,
            r#"{"layers":{"0":1},"banks":{"OrientTrunk":{"18":1,"18":2}}}"#,
            r#"{"layers":{"0":1},"banks":{"OrientTrunk":{"18":1},"OrientTrunk":{"22":2}}}"#,
        ];
        for raw in dup_cases {
            assert!(
                serde_json::from_str::<DummyLayerDoc>(raw).is_err(),
                "duplicate/aliased JSON key must fail closed: {raw}"
            );
        }
    }
}
