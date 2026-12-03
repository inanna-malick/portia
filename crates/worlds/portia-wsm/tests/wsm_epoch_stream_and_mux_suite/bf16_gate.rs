use super::*;

fn mk_bf16(
    root: &Path,
) -> (
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
) {
    let stock_dir = root.join("qwen3_stock");
    std::fs::create_dir_all(&stock_dir).expect("mkdir stock");
    let (d, m, n_layers, hq, hkv, hd, vocab) =
        (8usize, 12usize, 2usize, 4usize, 2usize, 4usize, 151_936usize);

    std::fs::write(
        stock_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "_name_or_path": "Qwen/Qwen3-0.6B-Base",
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": n_layers,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": hd,
            "vocab_size": vocab,
            "tie_word_embeddings": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }))
        .expect("config json"),
    )
    .expect("write config.json");

    std::fs::write(
        stock_dir.join("tokenizer.json"),
        qwen3_tokenizer::tokenizer_json(vocab, &[151_657, 151_658, 151_665, 151_666], &[]),
    )
    .expect("write tokenizer.json");

    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
            .collect()
    };

    let mut embed_bytes = vec![0u8; vocab * d * 2];
    for r in 0..256usize {
        let row = encode_bf16(
            &(0..d)
                .map(|c| (((r * 7 + c * 3 + 1) % 29) as f64 - 14.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        embed_bytes[r * d * 2..(r + 1) * d * 2].copy_from_slice(&row);
    }
    for special_id in 151_643usize..=151_668 {
        let row = encode_bf16(
            &(0..d)
                .map(|c| (((special_id + c * 5) % 19) as f64 - 9.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        embed_bytes[special_id * d * 2..(special_id + 1) * d * 2].copy_from_slice(&row);
    }
    let row_tc_open = encode_bf16(&vec![0.125; d]);
    let row_tc_rest = encode_bf16(&vec![-0.25; d]);
    embed_bytes[151_657 * d * 2..151_658 * d * 2].copy_from_slice(&row_tc_open);
    for id in [151_658usize, 151_665, 151_666] {
        embed_bytes[id * d * 2..(id + 1) * d * 2].copy_from_slice(&row_tc_rest);
    }

    let det = |len: usize, seed: usize| -> Vec<u8> {
        let vals: Vec<f64> = (0..len)
            .map(|i| ((((i * 13 + seed * 29 + 3) % 41) as f64) - 20.0) * 0.03)
            .collect();
        encode_bf16(&vals)
    };
    let norm_d = encode_bf16(&vec![0.75; d]);
    let norm_hd = encode_bf16(&vec![1.0; hd]);
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed_bytes),
        ("model.norm.weight".into(), vec![d], norm_d.clone()),
    ];
    for l in 0..n_layers {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((format!("{pfx}.input_layernorm.weight"), vec![d], norm_d.clone()));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![d],
            norm_d.clone(),
        ));
        raw_tensors.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![hq * hd, d],
            det(hq * hd * d, 10 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 20 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 30 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![d, hq * hd],
            det(d * hq * hd, 40 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![m, d],
            det(m * d, 50 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![m, d],
            det(m * d, 60 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![d, m],
            det(d * m, 70 + l),
        ));
    }
    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::BF16, sh.clone(), b).expect("TensorView"),
            )
        })
        .collect();
    serialize_to_file(views, None, &stock_dir.join("model.safetensors"))
        .expect("serialize stock model.safetensors");

    let widened = 4usize;
    let zero_widen_dir = root.join("qwen3_zero_widen");
    export_zero_widen_checkpoint(
        &stock_dir,
        &zero_widen_dir,
        NonZeroUsize::new(widened).expect("nonzero"),
        true,
    )
    .expect("export zero_widen");

    // Silent-prefix compliant active widened checkpoint (deep reverse-biased gate + zero down_proj).
    let active_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: widened,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: m,
                slot_hi: m + widened,
                w_gate: vec![vec![-24.0_f32; d]; widened],
                w_up: vec![vec![0.0_f32; d]; widened],
                w_down: vec![vec![0.0_f32; widened]; d],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let active_cart_path = root.join("active_silent_cart.json");
    std::fs::write(
        &active_cart_path,
        active_cart.to_json_compact().expect("active cart json"),
    )
    .expect("write active_cart");
    let active_dir = root.join("qwen3_active");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock_dir,
        &active_cart_path,
        &active_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ActiveWiden {
                widened_slots: widened,
            }),
            ..Default::default()
        },
    )
    .expect("export active_dir");

    // Matched-shape sham checkpoint with non-zero random-direction weights.
    let sham_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: widened,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: m,
                slot_hi: m + widened,
                w_gate: vec![vec![2.0_f32; d]; widened],
                w_up: vec![vec![1.0_f32; d]; widened],
                w_down: vec![vec![0.5_f32; widened]; d],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let sham_cart_path = root.join("sham_cart.json");
    std::fs::write(
        &sham_cart_path,
        sham_cart.to_json_compact().expect("sham cart json"),
    )
    .expect("write sham_cart");
    let sham_dir = root.join("qwen3_sham");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock_dir,
        &sham_cart_path,
        &sham_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ActiveWiden {
                widened_slots: widened,
            }),
            ..Default::default()
        },
    )
    .expect("export sham_dir");

    (stock_dir, zero_widen_dir, active_dir, sham_dir)
}

#[test]
fn bf16_physical_gate_verifies_silent_prefixes_and_fails_closed_on_missing_dirs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let missing = tmp.path().join("does_not_exist");
    assert!(
        run_bf16_physical_gate(&missing, &missing, &missing, None).is_err(),
        "missing checkpoint directory must fail closed"
    );

    let (stock_dir, zero_widen_dir, active_dir, sham_dir) = mk_bf16(tmp.path());

    let rep_no_sham = run_bf16_physical_gate(&stock_dir, &zero_widen_dir, &active_dir, None)
        .expect("bf16 physical gate without sham");
    assert!(rep_no_sham.prefixes_checked >= 1);
    assert!(rep_no_sham.sham_vs_zero_widen.is_none());
    assert!(rep_no_sham.zero_widen_vs_stock.max_abs_logit_diff_vs_control <= 1e-4);
    assert!((rep_no_sham.zero_widen_vs_stock.argmax_match_fraction - 1.0).abs() <= 1e-9);
    assert!((rep_no_sham.zero_widen_vs_stock.pos0_exact_zero_fraction - 1.0).abs() <= 1e-9);
    assert!(rep_no_sham.zero_widen_vs_stock.max_protected_proj_frob <= 1e-5);
    assert!(rep_no_sham.active_vs_zero_widen.max_abs_logit_diff_vs_control <= 1e-4);
    assert!((rep_no_sham.active_vs_zero_widen.argmax_match_fraction - 1.0).abs() <= 1e-9);
    assert!(rep_no_sham.gate_holds);

    let rep_with_sham =
        run_bf16_physical_gate(&stock_dir, &zero_widen_dir, &active_dir, Some(&sham_dir))
            .expect("bf16 physical gate with sham");
    let sham_arm = rep_with_sham
        .sham_vs_zero_widen
        .expect("Some(sham_dir) must populate sham_vs_zero_widen");
    assert!(sham_arm.max_abs_logit_diff_vs_control.is_finite());
    assert!((0.0..=1.0).contains(&sham_arm.argmax_match_fraction));
}
