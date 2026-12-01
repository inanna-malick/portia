use super::*;
use crate::wire::{
    placement::{OrganRole, StageBand, StagePlacement},
    WireCartridgeManifestJson,
};
use portia_core::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitStepIndex};
use serde_json::{json, Value};
use tempfile::TempDir;

fn write(dir: &Path, name: &str, value: &Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap();
    fs::write(dir.join(name), &bytes).unwrap();
    digest(&bytes)
}
struct Fixture {
    dir: TempDir,
    manifest: WireCartridgeManifestJson,
    source: RuntimeProvenance,
    evidence: Value,
}
impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let key = CheckpointCompatibilityKey::new(
            "qwen3.5-4b",
            &digest(b"checkpoint"),
            &digest(b"tokenizer"),
            portia_core::ComputeDtype::Bfloat16,
            None,
        )
        .unwrap();
        let revision = "local-fixture";
        let candidate = digest(b"inspected installed writer");
        let source = RuntimeProvenance {
            compatibility_key: Some(Box::new(key.clone())),
            checkpoint_revision: Some(revision.into()),
            cartridge_sha256: Some(candidate.clone()),
            ..Default::default()
        };
        let mut m = WireCartridgeManifestJson {
            checkpoint_compatibility: Some(key.clone()),
            header: Some(portia_core::WireCartridgeHeader {
                model_family: "qwen3.5-4b".into(),
                checkpoint_revision: Some(revision.into()),
                capture_sha256: None,
            }),
            ..Default::default()
        };
        let topo = RecurrentLoopTopology::feed_forward(2);
        let site = LoopSiteCoord::from(LayerIndex::new(1));
        let role = OrganRole::Readability;
        let requested = StagePlacement::ProfileGuided {
            role,
            constraint: StageBand::new(topo, VisitStepIndex::new(1), VisitStepIndex::new(1))
                .unwrap(),
        };
        let fit: Vec<_> = (0..12).map(|i| format!("quant.fit.{i}")).collect();
        let guard: Vec<_> = (0..13).map(|i| format!("quant.guard.{i}")).collect();
        let worlds = json!({"fit":fit,"guard":guard});
        let corpus = digest(b"quantitative worlds");
        let target = json!({"kind":"habit","habit":"isolate_distractors"});
        let rule = "scene/outlier";
        let stage = "raw.locus.24";
        let reg = write(
            d,
            "registration.json",
            &json!({"schema":"portia.placement.registration.v2","checkpoint_compatibility":key,"checkpoint_revision":revision,
            "worlds_sha256":corpus,"hook":"resid_post","stages":{rule:{"fit_stage_key":stage,"role":role,"targets":[target],"min_mean_signed_gain":0.15,"max_background_drift":0.1}}}),
        );
        let alloc = digest(b"allocated site");
        let observations: BTreeMap<_, _> = fit
            .iter()
            .chain(&guard)
            .map(|w| {
                (
                    w,
                    json!({"positive_projection":2.,"negative_projection":0.}),
                )
            })
            .collect();
        let profile = json!({"measurements":{"source":{"checkpoint_revision":revision,"hook":"resid_post","registration_sha256":reg,"worlds_sha256":corpus,"fit_worlds":fit,"guard_worlds":guard},"topology":topo,
            "observations":[{"probe":{"rule":rule,"site":site,"role":role,"allocation_sha256":alloc,"predecessor_groups":[]},"upstream_executable_sha256":null,"measurement":{"kind":"readability","readout_sha256":digest(b"reader"),"worlds":observations}}]},
            "leaves":[{"rule":rule,"chosen":site,"requested":requested}],"feasible":[{"allocation_sha256":alloc,"sites":[site],"probes":[0]}],"selected":0,"total_score":2.,"guard_score":2.});
        m.placement_profile = Some(serde_json::from_value(profile).unwrap());
        write(
            d,
            "tokenizer.json",
            &json!({"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"},"added_tokens":[]}),
        );
        write(d, "config.json", &json!({"intermediate_size":4}));
        let data =
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![1], &[0]).unwrap();
        let tensors = safetensors::tensor::serialize([("weight", data)], None).unwrap();
        fs::write(d.join("model.safetensors"), tensors).unwrap();
        let substrate = portia_arch::wire::deployment::InstalledSubstrate::read(d).unwrap();
        let plan = digest(b"plan");
        let request = digest(b"request");
        m.compilation=Some(serde_json::from_value(json!({"mode":"release_sealed","plan_sha256":plan,"capture_sha256":digest(b"capture"),"numerical":{"request_sha256":request,
            "response_sha256":digest(b"response"),"coefficients_sha256":digest(b"arrays")},"executable_sha256":m.physical_executable_sha256().unwrap(),"required_packs":["math"],"packs":{"math":worlds},"stages":{stage:{"status":"fitted","worlds":worlds}}})).unwrap());
        let rows:BTreeMap<_,_>=guard.iter().map(|id|(id,json!({"background":{"cursor_sha256":digest(format!("{id}.background").as_bytes()),"stock":0.1,"installed":0.1,"stock_outcome":"pass","installed_outcome":"pass"},
            "trials":[{"cursor_sha256":digest(id.as_bytes()),"target":target,"stock_margin":0.,"installed_margin":2.,"ablated_margin":0.,"sham_margin":0.,"grade":{"kind":"habit","scorer_sha256":digest(b"typed grader"),"stock_pass":false,"installed_pass":true}}]}))).collect();
        let evidence = json!({"schema":"portia.placement.confirmation.v2","candidate_sha256":candidate,"registration_sha256":reg,"checkpoint_revision":revision,
            "checkpoint_compatibility":key,"installed_substrate_sha256":substrate.sha256,"plan_sha256":plan,"request_sha256":request,"allocation_sha256":alloc,"mount":{"kind":"static_export","banks":[]},"sham_manifest_sha256":digest(b"sham"),"ablated_manifest_sha256":digest(b"ablated"),"stages":{rule:rows}});
        Self {
            dir,
            manifest: m,
            source,
            evidence,
        }
    }
    fn check(&self) -> Result<PlacementCustody> {
        let expected = write(self.dir.path(), "confirmation.json", &self.evidence);
        verify_placement(
            &self.dir.path().join("confirmation.json"),
            &expected,
            &self.manifest,
            self.dir.path(),
            &self.source,
            PlacementMount::StaticExport {
                banks: BTreeSet::new(),
            },
        )
    }
}
#[test]
fn independent_habit_guards_follow_the_registered_checkpoint_and_physical_intervention() {
    let mut f = Fixture::new();
    assert!(matches!(
        f.check().unwrap(),
        PlacementCustody::VerifiedPlacement {
            fit_worlds: 12,
            guard_worlds: 13,
            ..
        }
    ));
    let original = f.evidence.clone();
    for mutation in 0..7 {
        f.evidence = original.clone();
        match mutation {
            0 => {
                f.evidence["mount"] = json!({"kind":"dynamic_banks","banks":["OrientTrunk"],"replay_sha256":digest(b"replay")})
            }
            1 => f.evidence["candidate_sha256"] = json!(digest(b"other cartridge")),
            2 => f.evidence["allocation_sha256"] = json!(digest(b"another solve")),
            3 => {
                f.evidence["stages"]["scene/outlier"]["quant.guard.1"]["trials"][0]["grade"]
                    ["scorer_sha256"] = json!("invalid")
            }
            4 => {
                f.evidence["stages"]["scene/outlier"]
                    .as_object_mut()
                    .unwrap()
                    .remove("quant.guard.1");
            }
            5 => f.evidence["request_sha256"] = json!(digest(b"different physical fit")),
            _ => {
                f.evidence["stages"]["scene/outlier"]["quant.guard.1"]["background"]
                    ["installed_outcome"] = json!("failed")
            }
        }
        assert!(f.check().is_err(), "mutation {mutation}");
    }
}
