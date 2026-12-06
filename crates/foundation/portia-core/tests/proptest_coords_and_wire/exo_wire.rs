use super::*;

fn encode_mock_plain(s: &str) -> InklingPlainBpeTokens {
    let ids: Vec<u32> = s
        .bytes()
        .map(|b| u32::from(b) + 256)
        .collect();
    InklingPlainBpeTokens::try_new(ids).expect("bytes + 256 strictly < 199_998")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_framed_wire_witness_seals_hostile_strings_and_rejects_spoofed_tokens(
        hostile_a in arb_hostile_wire_string_test(),
        hostile_b in arb_hostile_wire_string_test(),
        plain_vec in proptest::collection::vec(0u32..INKLING_NATURAL_VOCAB_LIMIT, 1..20),
        bad_unused in prop_oneof![
            199_998u32..200_000u32,
            200_007u32..200_008u32,
            200_011u32..200_022u32,
            200_025u32..200_039u32,
            Just(200_043u32),
            Just(200_045u32),
            Just(TOK_IMAGE_PLACEHOLDER),
            200_058u32..201_024u32,
        ],
    ) {
        // Hostile literal substrings encoded as natural BPE (< 199_998) can never break framing.
        let bpe_a = encode_mock_plain(&hostile_a);
        let bpe_b = encode_mock_plain(&hostile_b);
        let tool_name = encode_mock_plain("rg");

        let sys_frame = FramedWireTokens::frame_system_xml(&tool_name, &bpe_a);
        let effort_sys_frame = FramedWireTokens::frame_role_text(ExoRoleEnvelope::System, &bpe_a);
        let user_frame = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &bpe_b);
        let think_frame = FramedWireTokens::frame_model_thinking(&InklingPlainBpeTokens::empty(), &bpe_a);
        let call_frame = FramedWireTokens::frame_exo_channel_invoke(true, ExoChannel::Rg, &bpe_b)
            .seal_end_sampling();
        let obs_frame = FramedWireTokens::frame_named_tool_obs(&tool_name, &bpe_a);
        let err_frame = FramedWireTokens::frame_tool_error(&bpe_b);
        let named_err_frame = FramedWireTokens::frame_named_tool_error(&tool_name, &bpe_b);
        prop_assert!(validate_framed_wire(named_err_frame.as_slice()).is_ok());

        for role in ExoRoleEnvelope::ALL {
            let role_frame = FramedWireTokens::frame_role_text(role, &bpe_a);
            prop_assert!(validate_framed_wire(role_frame.as_slice()).is_ok());
        }

        let full_transcript = sys_frame
            .concat_framed(&effort_sys_frame)
            .concat_framed(&user_frame)
            .concat_framed(&think_frame)
            .concat_framed(&call_frame)
            .concat_framed(&obs_frame)
            .concat_framed(&err_frame)
            .concat_framed(&named_err_frame);
        prop_assert!(validate_framed_wire(full_transcript.as_slice()).is_ok());
        let rt_json = serde_json::to_string(&full_transcript).expect("ser");
        let rt: FramedWireTokens = serde_json::from_str(&rt_json).expect("de");
        prop_assert_eq!(rt, full_transcript);

        // InklingPlainBpeTokens rejects any reserved/control token >= 199_998.
        let mut poisoned_plain = plain_vec.clone();
        poisoned_plain.push(bad_unused);
        prop_assert!(InklingPlainBpeTokens::try_new(poisoned_plain).is_err());
        prop_assert!(InklingPlainBpeTokens::try_new(vec![TOK_END_MESSAGE]).is_err());

        // validate_framed_wire rejects unframed leading plain tokens, unclosed frames, 200_054, and unused IDs.
        let mut leading_plain = plain_vec.clone();
        leading_plain.push(TOK_END_MESSAGE);
        prop_assert!(validate_framed_wire(&leading_plain).is_err());

        let mut unclosed = vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT];
        unclosed.extend_from_slice(&plain_vec);
        prop_assert!(validate_framed_wire(&unclosed).is_err());

        let mut with_bad_tok = vec![TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, bad_unused, TOK_END_MESSAGE];
        prop_assert!(validate_framed_wire(&with_bad_tok).is_err());
        with_bad_tok[2] = TOK_IMAGE_PLACEHOLDER;
        prop_assert!(validate_framed_wire(&with_bad_tok).is_err());
    }

    #[test]
    fn prop_exo_deflated_siblings_wire_round_trip_and_boundary_rejection(
        k_siblings in 1usize..=8,
        stem_tokens in 1usize..=256,
        gamma_milli in 1u32..=5_000,
        seed_base in proptest::option::of(any::<u64>()),
        with_whitener in any::<bool>(),
        with_spans in any::<bool>(),
        shared_prefix_seq_len in 8usize..=512,
        max_cos_milli in 0u16..=999,
    ) {
        let gamma = f64::from(gamma_milli) / 1_000.0;
        let max_cos = f32::from(max_cos_milli) / 1_000.0;
        let base_turn = ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            branches: vec![
                ExoIsaBranchSpec {
                    channel: ExoChannel::Rg,
                    plan_gear_shift: None,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 64,
                    prefill_hud_text: None,
                },
                ExoIsaBranchSpec {
                    channel: ExoChannel::Edit,
                    plan_gear_shift: None,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 64,
                    prefill_hud_text: None,
                },
            ],
            ..ExoIsaTurnRequestSpec::default()
        };

        let req = ExoDeflatedSiblingsRequest {
            base_turn: base_turn.clone(),
            k_siblings,
            stem_tokens,
            gamma,
            whitener_spec: with_whitener.then(Visit41DeflationWireSpec::default),
            basis_safetensors_out: Some("basis_v41.safetensors".into()),
            emit_basis_blob: false,
            seed_base,
            ..ExoDeflatedSiblingsRequest::default()
        };
        prop_assert!(req.validate().is_ok());

        let req_json = serde_json::to_string(&req).expect("serialize ExoDeflatedSiblingsRequest");
        let req_rt: ExoDeflatedSiblingsRequest =
            serde_json::from_str(&req_json).expect("deserialize ExoDeflatedSiblingsRequest");
        prop_assert_eq!(&req_rt, &req);
        prop_assert!(req_rt.validate().is_ok());

        // Verify serde defaults (`stem_tokens = 32`, `gamma = 1.0`) when omitted from JSON.
        let minimal_json = serde_json::json!({
            "base_turn": base_turn,
            "k_siblings": k_siblings,
        })
        .to_string();
        let minimal_req: ExoDeflatedSiblingsRequest =
            serde_json::from_str(&minimal_json).expect("deserialize minimal ExoDeflatedSiblingsRequest");
        prop_assert_eq!(minimal_req.stem_tokens, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS);
        prop_assert_eq!(minimal_req.stem_tokens, 32);
        prop_assert_eq!(minimal_req.gamma, 1.0);
        prop_assert!(minimal_req.validate().is_ok());

        // Boundary rejections on request fields.
        for bad_k in [0usize, 9, 64] {
            let mut bad = req.clone();
            bad.k_siblings = bad_k;
            prop_assert!(bad.validate().is_err());
        }
        for bad_stem in [0usize, 257, 1024] {
            let mut bad = req.clone();
            bad.stem_tokens = bad_stem;
            prop_assert!(bad.validate().is_err());
        }
        for bad_gamma in [0.0f64, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = req.clone();
            bad.gamma = bad_gamma;
            prop_assert!(bad.validate().is_err());
        }
        // Control arms (`random`, `sham_deflate`) permit `gamma >= 0.0` (`B1`).
        for ctrl_arm in [
            portia_core::relay::protocol::inkling_exo_isa::InklingDiscoveryArm::Random,
            portia_core::relay::protocol::inkling_exo_isa::InklingDiscoveryArm::ShamDeflate,
        ] {
            let mut ctrl_req = req.clone();
            ctrl_req.arm = ctrl_arm;
            ctrl_req.gamma = 0.0;
            prop_assert!(ctrl_req.validate().is_ok());
            ctrl_req.gamma = -0.1;
            prop_assert!(ctrl_req.validate().is_err());
        }
        let mut dup_branch_req = req.clone();
        dup_branch_req.base_turn.branches.push(ExoIsaBranchSpec {
            channel: ExoChannel::Rg,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 64,
            prefill_hud_text: None,
        });
        prop_assert!(dup_branch_req.validate().is_err());

        // Construct `k_siblings` valid Option C sibling outputs.
        let mut siblings = Vec::with_capacity(k_siblings);
        let mut stem_counts = Vec::with_capacity(k_siblings);
        for idx in 0..k_siblings {
            let ch = if idx % 2 == 0 { ExoChannel::Rg } else { ExoChannel::Edit };
            let pbank = ch.payload_bank();
            let spans = if with_spans {
                InklingExoIsaProtocol::build_option_c_spans(
                    CartridgeBank::ExoRole(ExoRoleStance::Implementer),
                    CartridgeBank::OrientTrunk,
                    ch,
                    pbank,
                    "stem reasoning",
                    &[501, 502],
                    None,
                    None,
                    r#"{"pat":"x"}"#,
                    &[601, 602],
                    Default::default(),
                )
                .expect("valid option C spans")
            } else {
                Vec::new()
            };
            siblings.push(ExoIsaTurnOutput {
                channel: ch,
                pre_plan_channel: None,
                orient_thinking_md: "stem reasoning".to_string(),
                plan_section_md: None,
                raw_payload: r#"{"pat":"x"}"#.to_string(),
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: false,
                spans,
                seq_len_after: shared_prefix_seq_len + 10,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: vec![0.4],
                v41_whitened_max_lag4_cos: Some(max_cos),
                visit41_anchor_id: Some(idx as i64),
                states_blob_sha256: None,
                opcode_logits_13: BTreeMap::new(),
                ..ExoIsaTurnOutput::default()
            });
            stem_counts.push(stem_tokens.min(16));
        }

        let reply = ExoDeflatedSiblingsReply {
            siblings,
            stem_token_counts: stem_counts,
            basis_rank: k_siblings,
            shared_prefix_seq_len,
            max_pairwise_whitened_abs_cos: max_cos,
            basis_safetensors_path: Some("basis_v41.safetensors".into()),
            basis_vectors: Vec::new(),
            basis_blob_sha256: None,
            ..ExoDeflatedSiblingsReply::default()
        };
        prop_assert!(reply.validate_against(&req).is_ok());

        let reply_json = serde_json::to_string(&reply).expect("serialize ExoDeflatedSiblingsReply");
        let reply_rt: ExoDeflatedSiblingsReply =
            serde_json::from_str(&reply_json).expect("deserialize ExoDeflatedSiblingsReply");
        prop_assert_eq!(&reply_rt, &reply);
        prop_assert!(reply_rt.validate_against(&req).is_ok());

        // Boundary rejections on reply invariants.
        let mut short_sibs = reply.clone();
        short_sibs.siblings.pop();
        prop_assert!(short_sibs.validate_against(&req).is_err());

        let mut short_counts = reply.clone();
        short_counts.stem_token_counts.pop();
        prop_assert!(short_counts.validate_against(&req).is_err());

        let mut over_rank = reply.clone();
        over_rank.basis_rank = k_siblings + 1;
        prop_assert!(over_rank.validate_against(&req).is_err());

        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_cos = reply.clone();
            bad_cos.max_pairwise_whitened_abs_cos = non_finite;
            prop_assert!(bad_cos.validate_against(&req).is_err());
        }

        if with_spans {
            let mut bad_span_reply = reply.clone();
            let last_payload = bad_span_reply.siblings[0].spans.len() - 2;
            bad_span_reply.siblings[0].spans[last_payload].consumer_bank =
                CartridgeBank::ExoPayload(ExoChannel::Rg);
            prop_assert!(bad_span_reply.validate_against(&req).is_err());
        }

        // CAS `/blobs/{sha256}` fields & `basis_vectors` cardinality/finiteness invariants:
        let valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string();
        let good_v41 = Visit41DeflationWireSpec {
            safetensors_blob_sha256: Some(valid_sha.clone()),
            ..Visit41DeflationWireSpec::default()
        };
        prop_assert!(good_v41.validate("good_v41").is_ok());

        for bad_sha in [
            "".to_string(),
            "0123456789abcdef".to_string(),
            "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
            "g123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        ] {
            let bad_v41 = Visit41DeflationWireSpec {
                safetensors_blob_sha256: Some(bad_sha.clone()),
                ..Visit41DeflationWireSpec::default()
            };
            prop_assert!(bad_v41.validate("bad_v41").is_err());

            let mut bad_req_whitener = req.clone();
            bad_req_whitener.whitener_spec = Some(bad_v41);
            prop_assert!(bad_req_whitener.validate().is_err());
        }

        let mut blob_reply = reply.clone();
        blob_reply.basis_vectors = (0..k_siblings).map(|i| vec![1.0, i as f32]).collect();
        blob_reply.basis_blob_sha256 = Some(valid_sha.clone());
        prop_assert!(blob_reply.validate_against(&req).is_ok());

        let mut wrong_len_vecs = blob_reply.clone();
        wrong_len_vecs.basis_vectors.push(vec![1.0, 0.0]);
        prop_assert!(wrong_len_vecs.validate_against(&req).is_err());

        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_vec_reply = blob_reply.clone();
            bad_vec_reply.basis_vectors[0][0] = non_finite;
            prop_assert!(bad_vec_reply.validate_against(&req).is_err());
        }

        let mut bad_blob_sha_reply = blob_reply;
        bad_blob_sha_signals_check(&mut bad_blob_sha_reply, &req);
    }

    #[test]
    fn prop_lab_bridge_capture_spec_role_stance_and_named_token_span_bounds(
        role_idx in 0usize..4,
        lo in 0usize..2048,
        delta in 0usize..512,
        bad_gap in 1usize..256,
    ) {
        use portia_core::exo::{
            CaptureSpecItem, NamedTokenSpan, INKLING_2_MINI_HIDDEN_SIZE,
        };
        use portia_core::ExoRoleStance;

        prop_assert_eq!(INKLING_2_MINI_HIDDEN_SIZE, 2_304);
        let stance = ExoRoleStance::ALL[role_idx];
        let hi = lo + delta;
        let span = NamedTokenSpan::try_new("goal_clause_0", lo, hi).expect("valid NamedTokenSpan");
        prop_assert_eq!(span.len(), delta);
        prop_assert_eq!(span.is_empty(), delta == 0);

        let item = CaptureSpecItem {
            item_id: "item-0".to_string(),
            habitat: "rust".to_string(),
            named_token_spans: vec![span.clone()],
            role_stance: Some(stance),
            ..CaptureSpecItem::default()
        };
        let raw_json = serde_json::to_string(&item).expect("serialize CaptureSpecItem");
        let val: serde_json::Value = serde_json::from_str(&raw_json).expect("parse Value");
        prop_assert_eq!(
            val.get("role_stance").and_then(serde_json::Value::as_str),
            Some(stance.as_str())
        );
        let rt: CaptureSpecItem = serde_json::from_str(&raw_json).expect("round-trip CaptureSpecItem");
        prop_assert_eq!(rt, item);

        let bad_lo = hi + bad_gap;
        prop_assert!(NamedTokenSpan::try_new("inverted", bad_lo, hi).is_err());
        let bad_json = serde_json::json!({
            "span_kind": "inverted",
            "start_token": bad_lo,
            "end_token": hi,
        })
        .to_string();
        prop_assert!(serde_json::from_str::<NamedTokenSpan>(&bad_json).is_err());
    }
}

fn bad_blob_sha_signals_check(
    reply: &mut ExoDeflatedSiblingsReply,
    req: &ExoDeflatedSiblingsRequest,
) {
    reply.basis_blob_sha256 = Some("not-a-64-char-hex-sha".to_string());
    assert!(reply.validate_against(req).is_err());
}
