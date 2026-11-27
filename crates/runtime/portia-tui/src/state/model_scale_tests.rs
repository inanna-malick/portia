use super::*;
use portia_rpc::ArchitectureProfileKind;
use serde_json::json;

#[test]
fn canonical_architecture_tuple_uses_token_delimited_scale_parsing_without_substring_collisions() {
    let qwen3_32b = TuiModelScaleSpec::from_model_name("Qwen3-32B");
    assert_eq!(qwen3_32b.num_layers, 64);
    assert_eq!(qwen3_32b.hidden_dim, 5120);
    assert_ne!(
        qwen3_32b.hidden_dim, 2048,
        "Qwen3-32B must not misroute to 2B"
    );

    let qwen3_14b = TuiModelScaleSpec::from_model_name("Qwen3-14B");
    assert_eq!(qwen3_14b.num_layers, 40);
    assert_eq!(qwen3_14b.hidden_dim, 5120);
    assert_ne!(
        qwen3_14b.hidden_dim, 2560,
        "Qwen3-14B must not misroute to 4B"
    );

    let qwen35_19b = TuiModelScaleSpec::from_model_name("Qwen3.5-1.9B");
    assert_eq!(qwen35_19b.num_layers, 24);
    assert_eq!(qwen35_19b.hidden_dim, 2048);
    assert_ne!(
        qwen35_19b.hidden_dim, 4096,
        "Qwen3.5-1.9B must not misroute to 9B"
    );

    let qwen35_9b = TuiModelScaleSpec::from_model_name("Qwen/Qwen3.5-9B");
    assert_eq!(qwen35_9b.num_layers, 32);
    assert_eq!(qwen35_9b.hidden_dim, 4096);
    assert_eq!(qwen35_9b.base_intermediate_size, 12288);
    assert_eq!(qwen35_9b.router_layer, 30);

    let snap_9b =
        TuiModelScaleSpec::from_model_name("/models/models--Qwen--Qwen3.5-9B-Base/snapshots/2b");
    assert_eq!(snap_9b.num_layers, 32);
    assert_eq!(snap_9b.hidden_dim, 4096);
}

#[test]
fn inkling2_loop_profile_and_site_coord_cartridge_probe_resolve_accurately() {
    for raw in [
        "thinkingmachines/Inkling-2-Mini",
        "inkling-2-mini",
        "/models/models--thinkingmachines--Inkling-2-Mini/snapshots/abc123",
    ] {
        let spec = TuiModelScaleSpec::from_model_name(raw);
        assert_eq!(spec.architecture_profile, ArchitectureProfileKind::Inkling2Loop);
        assert_eq!(spec.canonical_family, "thinkingmachines/Inkling-2-Mini");
        assert_eq!(spec.scale_badge, "Inkling-2-Mini");
        assert_eq!(spec.num_layers, 24);
        assert_eq!(spec.loop_visits, 48);
        assert_eq!(spec.hidden_dim, 2304);
        assert_eq!(spec.base_intermediate_size, 1152);
        assert_eq!(spec.moe_num_experts, 128);
        assert_eq!(spec.deltanet_layers, 0);
        assert_eq!(spec.swa_visits, 40);
        assert_eq!(spec.global_gqa_visits, 8);
        assert_eq!(spec.router_layer, 23);
        let base_badge = format_cartridge_bank_badge_for_scale(CartridgeBank::Base, &spec);
        assert!(base_badge.contains("128×1152 SoftcappedSwiGLU MoE"));
        assert!(!base_badge.contains("DeltaNet"));
    }

    let tmp_dir = tempfile::tempdir().expect("tempdir");
    let site_manifest = tmp_dir.path().join("inkling_site_cartridge.json");
    let payload = json!({
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 1152,
        "widened_slots": 16,
        "banks": {
            "ExoRole:coordinator": {
                "17@2": [
                    { "slot_lo": 1152, "slot_hi": 1156 }
                ]
            },
            "ExoPayload:edit": {
                "17@2": [
                    { "slot_lo": 1156, "slot_hi": 1160 }
                ],
                "23": [
                    { "slot_lo": 1160, "slot_hi": 1168 }
                ]
            }
        }
    });
    std::fs::write(
        &site_manifest,
        serde_json::to_vec_pretty(&payload).expect("serialize"),
    )
    .expect("write");

    let resolved = TuiModelScaleSpec::resolve(
        "thinkingmachines/Inkling-2-Mini",
        &site_manifest.display().to_string(),
    );
    assert!(resolved.inspected_from_cartridge);
    assert_eq!(resolved.router_layer, 17);
    assert_eq!(resolved.format_orient_slots(), "L17@2[1152..1156)");
    assert_eq!(
        resolved.format_payload_slots(),
        "L17@2[1156..1160) · L23[1160..1168)"
    );
}
