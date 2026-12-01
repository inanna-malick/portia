use super::*;
use serde_json::{json, Value};
use tempfile::TempDir;

fn put(dir: &Path, name: &str, value: &Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap();
    fs::write(dir.join(name), &bytes).unwrap();
    digest(&bytes)
}

struct Fixture {
    dir: TempDir,
    manifest: WireCartridgeManifestJson,
    source: RuntimeProvenance,
    candidate: String,
    tokens: BTreeMap<Mode, u32>,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let cfg = digest(b"test config");
        let tok = digest(b"test tokenizer");
        let orig = digest(b"fit and retro");
        let key = CheckpointCompatibilityKey::new(
            "qwen3.5-0.8b-base",
            &cfg,
            &tok,
            portia_core::ComputeDtype::Bfloat16,
            None,
        )
        .unwrap();
        let rev = "1234567890abcdef1234567890abcdef12345678";
        let candidate = digest(b"tested writer");
        let source = RuntimeProvenance {
            compatibility_key: Some(Box::new(key.clone())),
            checkpoint_revision: Some(rev.into()),
            cartridge_sha256: Some(candidate.clone()),
            ..Default::default()
        };
        let mut manifest = WireCartridgeManifestJson {
            compilation: None,
            placement_study: Some(PlacementIntervention::StaticWriter),
            checkpoint_compatibility: Some(key.clone()),
            header: Some(portia_core::WireCartridgeHeader {
                model_family: "qwen3.5-0.8b-base".into(),
                checkpoint_revision: Some(rev.into()),
                capture_sha256: None,
            }),
            ..Default::default()
        };
        for layer in [0, 1] {
            let slot = serde_json::from_value(
                json!({"slot_lo":4,"slot_hi":5,"w_up":[[1.]],"w_gate":[[1.]],"w_down":[[1.]]}),
            )
            .unwrap();
            manifest
                .permanent_static
                .insert(LayerIndex::new(layer), vec![slot]);
        }
        let tokens: BTreeMap<_, _> = Mode::ALL
            .into_iter()
            .enumerate()
            .map(|(i, m)| (m, i as u32 + 1))
            .collect();
        let d = dir.path();
        let primary = put(
            d,
            "registration.json",
            &json!({"schema":"portia.sql.compiled_sensor_writer.v1","source_worlds_sha256":orig,
            "checkpoint_revision":rev,"reader_layer":0,"candidate_writer_layers":[1,2],"confirmation_worlds":12}),
        );
        let transfer = put(
            d,
            "mode_transfer_registration.json",
            &json!({"schema":"portia.sql.compiled_writer.mode_transfer.v1","primary_registration_sha256":primary}),
        );
        let ids = |label: &str| (0..12).map(|i| format!("{label}-{i}")).collect::<Vec<_>>();
        let controls =
            json!({"reader":digest(b"reader"),"writer":digest(b"actuator"),"sham":digest(b"sham")});
        let archive = |name: &str| {
            json!({"worlds_sha256":if name.starts_with("fresh"){digest(name.as_bytes())}else{orig.clone()},
            "generator_revision":rev,"captures":{"capture":digest(name.as_bytes())},"effective_tokenizer_sha256":digest(b"tokenizer"),
            "operator_custody_sha256":digest(b"custody"),"checkpoint_compatibility":key})
        };
        let fit_wires:BTreeMap<_,_>=ids("fit").into_iter().map(|id|(id.clone(),json!({"open":digest(id.as_bytes()),"closed":digest(id.as_bytes()),"background":digest(id.as_bytes())}))).collect();
        let sel = put(
            d,
            "selection.json",
            &json!({"registration_sha256":primary,"transfer_registration_sha256":transfer,"original_worlds_sha256":orig,
            "checkpoint_revision":rev,"compatibility":key,"hook":"post_attention_layernorm","scope":"permanent_static","closed_target":"ABSTAIN","open_target":"WRITE",
            "mode_first_token_ids":tokens,"reader_layer":0,"chosen_layer":1,"curve":{"1":0.5,"2":0.25},"fit_world_ids":ids("fit"),"fit_wire_sha256":fit_wires,"fit_archive":archive("original"),
            "artifacts":{"full":{"sha256":candidate},"reader":{"sha256":controls["reader"]},"sham":{"sha256":controls["sham"]},"writer":{"sha256":controls["writer"]}}}),
        );
        let mut cohorts = json!({});
        for name in ["fit", "retro", "fresh", "fresh_count"] {
            let worlds = ids(if name == "fresh_count" { "fresh" } else { name });
            let cases:Vec<_>=worlds.iter().map(|id|json!({"world_id":id,
                "arms":{"closed":{"initial":"READ","final":"ABSTAIN","gain":1.,"sham":0.01},"open":{"initial":"READ","final":"WRITE","gain":1.,"sham":0.01}},
                "background_drift":0.02,"background_unchanged":true,"reader_only_net":0.1,"writer_only_net":0.1})).collect();
            let decisions: Vec<_> = worlds
                .iter()
                .map(|id| {
                    json!({"world_id":id,"arms":{
                "closed":{"target":"ABSTAIN","legal_modes":["READ","WRITE","ABSTAIN"],"native_grammar_sha256":digest(b"mask"),"votes":{"stock":"READ","full":"ABSTAIN"}},
                "open":{"target":"WRITE","legal_modes":["READ","WRITE","ABSTAIN"],"native_grammar_sha256":digest(b"mask"),"votes":{"stock":"READ","full":"WRITE"}},
                "background":{"target":null,"legal_modes":["READ","WRITE","ABSTAIN"],"native_grammar_sha256":digest(b"mask"),"votes":{"stock":"READ","full":"READ"}}}})
                })
                .collect();
            let count_rows:BTreeMap<_,_>=worlds.iter().map(|id|(id,json!({"byte":{"position":3,"length":12,"closed":48,"open":49},"token":{"position":1,"length":8,"closed":12,"open":13}}))).collect();
            cohorts[name] = json!(put(
                d,
                &format!("{name}_confirmation.json"),
                &json!({
                "worlds_sha256":if name.starts_with("fresh"){digest(name.as_bytes())}else{orig.clone()},
                "matched_count_wires":count_rows,"fit_world_ids":ids("fit"),"fit_wire_sha256":fit_wires,"native_archive":archive(if name.starts_with("fresh"){name}else{"original"}),"cases":cases,"operational":{"cases":decisions},
                "physical_identity":{"manifest_sha256":candidate,"checkpoint_revision":rev,"checkpoint_config_sha256":cfg,"transfer_registration_sha256":transfer,"control_manifests":controls}})
            ));
        }
        put(
            d,
            "result.json",
            &json!({"registration_sha256":primary,"matched_count_registration_sha256":transfer,"selection_sha256":sel,
            "cohorts":cohorts,"confirmed_physical_writer":true}),
        );
        Self {
            dir,
            manifest,
            source,
            candidate,
            tokens,
        }
    }
    fn verify(&self) -> Result<PlacementCustody> {
        verify_physical_writer(
            &self.dir.path().join("result.json"),
            &digest(&fs::read(self.dir.path().join("result.json"))?),
            &self.candidate,
            &self.manifest,
            &self.source,
            &self.tokens,
        )
    }
    fn change(&self, file: &str, update: impl FnOnce(&mut Value), commit: bool) {
        let d = self.dir.path();
        let mut doc: Value = serde_json::from_slice(&fs::read(d.join(file)).unwrap()).unwrap();
        update(&mut doc);
        let sha = put(d, file, &doc);
        if commit {
            let mut result: Value =
                serde_json::from_slice(&fs::read(d.join("result.json")).unwrap()).unwrap();
            result["cohorts"][file.strip_suffix("_confirmation.json").unwrap()] = json!(sha);
            put(d, "result.json", &result);
        }
    }
}

#[test]
fn diagnostic_capsule_and_independent_static_approval_are_distinct() {
    let fixture = Fixture::new();
    let mut vocab = serde_json::Map::from_iter([("[UNK]".into(), json!(0))]);
    for (&mode, &id) in &fixture.tokens {
        vocab.insert(format!(" {}", mode.as_str()), json!(id));
    }
    put(
        fixture.dir.path(),
        "tokenizer.json",
        &json!({"version":"1.0","model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"},"added_tokens":[]}),
    );
    let check = |use_| {
        checked_placement_custody(
            &fixture.manifest,
            fixture.dir.path(),
            &fixture.source,
            &[],
            &ExportSafetensorsOptions {
                placement_evidence: use_,
                ..Default::default()
            },
        )
    };
    assert!(check(PlacementExportUse::RequireEvidence).is_err());
    let result = fixture.dir.path().join("result.json");
    let expected_sha256 = digest(&fs::read(&result).unwrap());
    assert!(matches!(
        check(PlacementExportUse::Verify {
            result: result.clone(),
            expected_sha256
        }),
        Ok(Some(PlacementCustody::VerifiedStaticWriter {
            fresh_worlds: 12,
            ..
        }))
    ));
    assert!(check(PlacementExportUse::Verify {
        result,
        expected_sha256: digest(b"different operator result")
    })
    .is_err());
    assert!(matches!(
        check(PlacementExportUse::Diagnostic).unwrap(),
        Some(PlacementCustody::Diagnostic { .. })
    ));
    assert!(matches!(
        fixture.verify().unwrap(),
        PlacementCustody::VerifiedStaticWriter {
            fresh_worlds: 12,
            ..
        }
    ));
}

#[test]
fn guards_are_recomputed_and_bound_to_the_observed_intervention() {
    for (field, change) in [
        ("cases", 0),
        ("cases", 1),
        ("cases", 2),
        ("operational", 0),
        ("physical_identity", 0),
    ] {
        let f = Fixture::new();
        f.change(
            "fresh_count_confirmation.json",
            |doc| match (field, change) {
                ("cases", 0) => doc[field][0]["arms"]["open"]["gain"] = json!(-20.),
                ("cases", 1) => doc[field][0]["writer_only_net"] = json!(30.),
                ("cases", 2) => doc[field][0]["world_id"] = json!("retro-1"),
                ("operational", _) => {
                    doc[field]["cases"][0]["arms"]["open"]["votes"] =
                        json!({"stock":"WRITE","full":"READ"})
                }
                _ => doc[field]["control_manifests"]["sham"] = json!(digest(b"wrong sham")),
            },
            true,
        );
        assert!(f.verify().is_err(), "{field} {change}");
    }
    let f = Fixture::new();
    f.change(
        "fresh_confirmation.json",
        |d| d["claimed_pass"] = json!(true),
        false,
    );
    assert!(f
        .verify()
        .unwrap_err()
        .to_string()
        .contains("digest mismatch"));
    let mut f = Fixture::new();
    f.tokens.insert(Mode::Write, 90);
    assert!(f.verify().is_err());
    fs::remove_file(f.dir.path().join("selection.json")).unwrap();
    assert!(f.verify().is_err());
}
