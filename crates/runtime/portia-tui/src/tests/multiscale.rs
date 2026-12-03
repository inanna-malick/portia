use portia_sql_types::EpistemicRuleTag;
use crate::{
    build_right_context_window_lines, coalesce_cartridge_epochs_for_scale,
    format_cartridge_bank_badge_for_scale, render_two_pane_tui_frame,
    summarize_loaded_cartridge_rack, ContextSpanKind, SidebarMode, TuiModelScaleSpec,
    TwoPaneTuiState,
};
use portia_core::bpe::TOKEN_IM_START;
use portia_sql::schema::{CanonicalSqlType, ColumnConstraint, ColumnSchema};
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner};
use portia_sql::{TableRowCount, TableSchemaInfo};
use serde_json::json;
use unicode_width::UnicodeWidthStr;

fn minimal_schema() -> Vec<TableSchemaInfo> {
    vec![TableSchemaInfo::new(
        "wallets",
        vec![
            ColumnSchema::with_cid(
                0,
                "wallet_id",
                CanonicalSqlType::Integer,
                ColumnConstraint::PrimaryKey,
            ),
            ColumnSchema::with_cid(1, "holder", CanonicalSqlType::Text, ColumnConstraint::NotNull),
        ],
    )
    .with_row_count(TableRowCount::Exact(8))]
}

fn attach_relay_spans(state: &mut TwoPaneTuiState) {
    state.record_user_prompt_envelope(
        0,
        "",
        "Inspect wallets",
        "<|im_start|>user\nInspect wallets\n",
        vec![TOKEN_IM_START, 872, 198],
    );
    state.push_context_span(
        ContextSpanKind::RelayPenSpan {
            turn_index: 0,
            span_index: 0,
            phase: RelayPhase::ModeLabel,
        },
        PenOwner::RouterPen,
        Some(CartridgeBank::OrientTrunk),
        CartridgeBank::OrientTrunk,
        " Read".to_string(),
        vec![4310],
    );
    state.push_context_span(
        ContextSpanKind::RelayPenSpan {
            turn_index: 0,
            span_index: 1,
            phase: RelayPhase::PayloadBody,
        },
        PenOwner::PayloadPen,
        Some(CartridgeBank::ModePayload(Mode::Read)),
        CartridgeBank::ModePayload(Mode::Read),
        "SELECT wallet_id, holder FROM wallets;".to_string(),
        vec![4102, 991],
    );
}

#[test]
fn multi_scale_header_banner_and_raw_token_trace_eliminate_08b_hardcodings() {
    let cases = [
        (
            "0.8b-base",
            "portia_v3_unified_cartridge_08b_base.json (default)",
            "Qwen/Qwen3.5-0.8B-Base",
            "0.8B-Base",
            24usize,
            1024usize,
            3584usize,
            18usize,
            6usize,
            22usize,
        ),
        (
            "2b-base",
            "portia_v3_unified_cartridge_2b_base.json (default)",
            "Qwen/Qwen3.5-2B-Base",
            "2B-Base",
            24,
            2048,
            6144,
            18,
            6,
            22,
        ),
        (
            "4b-base",
            "portia_v3_unified_cartridge_4b_base.json (default)",
            "Qwen/Qwen3.5-4B-Base",
            "4B-Base",
            32,
            2560,
            9216,
            24,
            8,
            30,
        ),
        (
            "9b-base",
            "portia_v3_unified_cartridge_9b_base.json (default)",
            "Qwen/Qwen3.5-9B-Base",
            "9B-Base",
            32,
            4096,
            12288,
            24,
            8,
            30,
        ),
        (
            "27b",
            "portia_v3_unified_cartridge_27b.json",
            "Qwen/Qwen3.5-27B",
            "27B",
            64,
            5120,
            17408,
            48,
            16,
            62,
        ),
    ];

    for (
        alias,
        cart_label,
        expected_family,
        expected_badge,
        expected_layers,
        expected_d,
        expected_m,
        expected_dn,
        expected_gqa,
        expected_router,
    ) in cases
    {
        let mut state = TwoPaneTuiState::new(
            "/srv/data/treasury.sqlite",
            alias,
            cart_label,
            minimal_schema(),
        );
        let spec = state.model_scale_spec();
        assert_eq!(spec.canonical_family, expected_family);
        assert_eq!(spec.scale_badge, expected_badge);
        assert_eq!(spec.num_layers, expected_layers);
        assert_eq!(spec.hidden_dim, expected_d);
        assert_eq!(spec.base_intermediate_size, expected_m);
        assert_eq!(spec.deltanet_layers, expected_dn);
        assert_eq!(spec.gqa_layers, expected_gqa);
        assert_eq!(spec.router_layer, expected_router);

        let welcome_frame = render_two_pane_tui_frame(&state, 156, 30, false);
        assert!(welcome_frame.contains(expected_badge));
        assert!(welcome_frame.contains(&format!("(L{expected_router})")));
        assert!(welcome_frame.contains(expected_family));

        attach_relay_spans(&mut state);
        state.set_sidebar_mode(SidebarMode::RawTokenTrace);
        let rack = summarize_loaded_cartridge_rack(&state);
        assert_eq!(rack.len(), 3);
        let spec = state.model_scale_spec();
        let epochs = coalesce_cartridge_epochs_for_scale(&state.context_spans, spec);
        assert_eq!(epochs.len(), 3);

        let trace_text: String = build_right_context_window_lines(&state, 84)
            .into_iter()
            .map(|l| l.into_iter().map(|c| c.text).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");

        assert!(
            rack[0].bank_name.contains(expected_badge)
                && rack[0].physical_slots.contains(&format!(
                    "{expected_m} native SwiGLU + {expected_dn} DeltaNet + {expected_gqa} GQA"
                ))
        );
        assert!(trace_text.contains(&format!(
            "{expected_m} SwiGLU + {expected_dn} DeltaNet + {expected_gqa} GQA"
        )));
        assert!(trace_text.contains(&format!("L{expected_router}[")));
        assert!(!trace_text.contains("Two-Cartridge Ask Split"));

        if expected_m != 3584 {
            assert!(!trace_text.contains("3584"));
        }
        if expected_router != 22 {
            assert!(!trace_text.contains("L22["));
            assert!(!trace_text.contains("18 DeltaNet"));
        }

        let trace_frame = render_two_pane_tui_frame(&state, 168, 42, false);
        for (row_idx, row) in trace_frame.lines().enumerate() {
            assert_eq!(
                UnicodeWidthStr::width(row),
                168,
                "row {row_idx} width mismatch on {alias}"
            );
        }
    }

    let unpatched = TuiModelScaleSpec::resolve("4b-base", "none (unpatched baseline)");
    assert_eq!(unpatched.widened_slots, 0);
    assert_eq!(unpatched.format_orient_slots(), "L30[unpatched W_0]");
    assert!(
        format_cartridge_bank_badge_for_scale(CartridgeBank::OrientTrunk, &unpatched)
            .contains("L30[unpatched W_0]")
    );
}

#[test]
fn on_disk_wire_cartridge_manifest_probe_overlays_exact_layer_and_slot_ranges() {
    let tmp_dir = tempfile::tempdir().expect("tempdir");
    let manifest_path = tmp_dir
        .path()
        .join("portia_v3_unified_cartridge_4b_base.json");

    let synthetic_manifest = json!({
        "format": "portia-wire-cartridge-v2",
        "header": {
            "schema_version": 2,
            "compiler_version": "0.2.0",
            "model_family": "Qwen/Qwen3.5-4B-Base",
            "hidden_dim": 2560,
            "num_layers": 32,
            "vocab_size": 248320,
            "weight_fingerprint_sha256": "0123456789abcdef"
        },
        "model_id": "Qwen/Qwen3.5-4B-Base",
        "base_intermediate_size": 9216,
        "widened_slots": 128,
        "banks": {
            "OrientTrunk": {
                "30": [
                    { "slot_lo": 9216, "slot_hi": 9230, "w_gate": [[0.0]], "w_up": [[0.0]], "w_down": [[0.0]] },
                    { "slot_lo": 9230, "slot_hi": 9244, "w_gate": [[0.0]], "w_up": [[0.0]], "w_down": [[0.0]] }
                ]
            },
            "ModePayload:Read": {
                "28": [
                    { "slot_lo": 9248, "slot_hi": 9256, "w_gate": [[0.0]], "w_up": [[0.0]], "w_down": [[0.0]] }
                ],
                "30": [
                    { "slot_lo": 9256, "slot_hi": 9288, "w_gate": [[0.0]], "w_up": [[0.0]], "w_down": [[0.0]] }
                ]
            }
        }
    });
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&synthetic_manifest).expect("serialize manifest"),
    )
    .expect("write manifest");

    let pinned = TwoPaneTuiState::new("db", "4b-base", manifest_path.display().to_string(), vec![]);
    let matched = pinned.model_scale_spec();
    assert!(matched.inspected_from_cartridge);
    assert_eq!(matched.router_layer, 30);
    assert_eq!(matched.orient_slot_range, (9216, 9244));
    assert_eq!(
        matched.payload_layer_ranges,
        vec![(28, 9248, 9256), (30, 9256, 9288)]
    );
    assert_eq!(matched.format_orient_slots(), "L30[9216..9244)");
    assert_eq!(
        matched.format_payload_slots(),
        "L28[9248..9256) · L30[9256..9288)"
    );

    let mismatched = TuiModelScaleSpec::resolve("2b-base", &manifest_path.display().to_string());
    assert!(!mismatched.inspected_from_cartridge);
    assert_eq!(mismatched.router_layer, 22);
    assert_eq!(mismatched.base_intermediate_size, 6144);
    let payload_start = 6144 + 2 * EpistemicRuleTag::ALL.len();
    assert_eq!(mismatched.orient_slot_range, (6144, payload_start));
    assert_eq!(mismatched.payload_layer_ranges, vec![(22, payload_start, 6144 + 128)]);

    std::fs::write(&manifest_path, b"{}").unwrap();
    assert!(pinned.model_scale_spec().inspected_from_cartridge);
    assert_eq!(
        pinned.model_scale_spec().format_orient_slots(),
        "L30[9216..9244)"
    );
    let new_session =
        TwoPaneTuiState::new("db", "4b-base", manifest_path.display().to_string(), vec![]);
    assert_ne!(
        new_session.model_scale_spec().orient_slot_range,
        matched.orient_slot_range
    );

    let mut old_frame = serde_json::to_value(pinned).unwrap();
    old_frame.as_object_mut().unwrap().remove("model_scale");
    let restored: TwoPaneTuiState = serde_json::from_value(old_frame).unwrap();
    assert_eq!(
        restored.model_scale_spec().architecture_profile,
        portia_rpc::ArchitectureProfileKind::Unknown
    );
}

#[test]
fn non_qwen35_models_keep_raw_spans_without_qwen_token_badges() {
    for model in [
        "thinkingmachines/Inkling-2-Mini",
        "acme/unknown-4b",
        "Qwen3-14B",
        "0.8b-base\x1b[31m",
    ] {
        let mut state = TwoPaneTuiState::new("db", model, "none", vec![]);
        attach_relay_spans(&mut state);
        assert!(
            state
                .context_spans
                .iter()
                .all(|span| span.control_badges.is_empty()),
            "{model}"
        );
        let text: String = build_right_context_window_lines(&state, 120)
            .into_iter()
            .flatten()
            .map(|item| item.text)
            .collect();
        assert!(text.contains("<|im_start|>user") && text.contains(" Read"));
        assert!(
            !text.contains("first_tok=") && !text.contains(&TOKEN_IM_START.to_string()),
            "{model}: {text}"
        );
        assert!(!text.contains("tid=198"), "{model}: {text}");
        assert!(state
            .context_spans
            .iter()
            .any(|span| span.token_ids.contains(&TOKEN_IM_START)));
    }
}

#[test]
fn control_badges_only_attest_recorded_token_ids() {
    use crate::{extract_control_token_badges, ContextSpanKind, ControlTokenRole};
    use portia_rpc::ArchitectureProfileKind::Qwen35Hybrid;
    let span = ContextSpanKind::UserPromptEnvelope { turn_index: 0 };
    let text = "Log contains <|im_start|>, [MODE: and two newlines.\n\n";
    for ids in [&[][..], &[42]] {
        assert!(extract_control_token_badges(Qwen35Hybrid, text, ids, span.clone()).is_empty());
    }
    let badges = extract_control_token_badges(Qwen35Hybrid, text, &[271], span);
    assert_eq!(badges.len(), 1);
    assert_eq!(badges[0].token_id, 271);
    assert_eq!(badges[0].role, ControlTokenRole::Newline);
    assert_eq!(badges[0].raw_piece, "\\n\\n");
}
