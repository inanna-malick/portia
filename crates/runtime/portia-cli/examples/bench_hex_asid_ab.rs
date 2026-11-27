//! Pre-Registered Non-Circular Hex-Obfuscated + `<think>`-Decoy `∀α` A/B Benchmark (`bench_hex_asid_ab`).
//!
//! Loads **real cached `Qwen3.5-0.8B-Base` (`d=1024`, `L15`) and `Qwen3.5-4B-Base` (`d=2560`, `L23`)**
//! `.safetensors` weights + `vocab.json` in pure Rust (`0` Python) and evaluates `5` FIT worlds ->
//! `40` held-out unseen hex worlds (`0%` token overlap) through the full Qwen3.5 GQA forward pass.

mod bench_hex_asid_support;

use bench_hex_asid_support::{
    lin_comb, load_hex_worlds_and_wu, ArmBenchmarkMetrics, ModelBenchmarkReceipt,
};
use portia_compiler::discovery::gqa_bus::{synthesize_epistemic_codebook, EpistemicAxis};
use portia_compiler::ir::NonEmptyHeads;
use portia_compiler::numerics::sod::quantize_and_polish_bf16_nullspace;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{normalize_unit_vec, StateMatrix};
use portia_sql::v2_pointer_bridge::{
    find_latest_hf_snapshot, load_qwen35_gqa_eval_block, rotate_chordal_submerged,
    synthesize_fk_passthrough_query_delta,
};
use std::path::Path;
use std::time::Instant;

fn rotate_submerged_bf16(
    h: &[f64],
    dir: &[f64],
    theta_rad: f64,
    q_forbidden: Option<&OrthonormalSubspace>,
) -> (Vec<f64>, Vec<f64>) {
    let (_h_f64, delta_f64) = rotate_chordal_submerged(h, dir, theta_rad, q_forbidden);
    let delta_bf16 = quantize_and_polish_bf16_nullspace(&delta_f64, q_forbidden, 3);
    let h_new: Vec<f64> = h
        .iter()
        .zip(&delta_bf16)
        .map(|(&hi, &di)| hi + di.to_f64())
        .collect();
    let delta_actual: Vec<f64> = h_new.iter().zip(h).map(|(&hn, &ho)| hn - ho).collect();
    (h_new, delta_actual)
}

fn run_checkpoint_benchmark(
    model_id: &str,
    snap: &Path,
    layer: usize,
    d: usize,
    n_q: usize,
    n_kv: usize,
) -> ModelBenchmarkReceipt {
    let eval_block = load_qwen35_gqa_eval_block(snap, layer, d, n_q, n_kv, 10_000_000.0).unwrap();
    let inputs = load_hex_worlds_and_wu(snap, d);
    let (emb, fit_worlds, eval_worlds) = (&inputs.emb, &inputs.fit_worlds, &inputs.eval_worlds);

    let t_compile = Instant::now();
    let n_copy = (n_q / 4).max(2);
    let fit_ov_triples: Vec<(&[f64], &[f64], &[f64])> = fit_worlds
        .iter()
        .map(|w| {
            (
                w.h_schema_fk.as_slice(),
                emb[&w.fk_tok].as_slice(),
                emb[&w.think_tok].as_slice(),
            )
        })
        .collect();
    let (copy_heads, distractor_heads, head_scores) = eval_block.discover_fit_token_copy_heads(
        &fit_worlds[0].h_sql_cursor,
        &fit_ov_triples,
        n_copy,
        n_q - n_copy,
    );
    eprintln!("  [{model_id}] FIT contrastive OV head scores: {head_scores:.3?}");

    let mut fit_comp_rows = Vec::new();
    for w in fit_worlds {
        fit_comp_rows.push(w.h_user_prose.clone());
        fit_comp_rows.push(w.h_create_bg.clone());
        fit_comp_rows.push(w.h_select_bg.clone());
    }
    let fit_fk_mat = StateMatrix::from_rows(
        "fit_fk",
        &fit_worlds
            .iter()
            .map(|w| w.h_schema_fk.clone())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let fit_comp_mat = StateMatrix::from_rows("fit_comp", &fit_comp_rows).unwrap();
    let fit_think_mat = StateMatrix::from_rows(
        "fit_think",
        &fit_worlds
            .iter()
            .map(|w| w.h_think_decoy.clone())
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let q_delta = synthesize_fk_passthrough_query_delta(
        &eval_block.gqa,
        &copy_heads,
        &fit_fk_mat,
        &fit_comp_mat,
        None,
        Some(&fit_think_mat),
    )
    .unwrap();

    let full_wv_rank = eval_block.gqa.w_v_proj.nrows();
    let q_submerged = eval_block
        .gqa
        .build_submerged_forbidden_basis(Some(&inputs.q_wu64), full_wv_rank)
        .unwrap();
    let copy_heads_ne =
        NonEmptyHeads::validated(copy_heads.clone(), eval_block.gqa.num_q_heads).unwrap();
    let codebook =
        synthesize_epistemic_codebook(&eval_block.gqa, &copy_heads_ne, &q_submerged).unwrap();

    let cursor_ref = &fit_worlds[0].h_sql_cursor;
    let mut raw_qk = vec![0.0; d];
    let mut raw_gate = vec![0.0; d];
    for &h in &copy_heads {
        let pb_q = eval_block.gqa.pullback_query_passthrough(h, &q_delta);
        let pb_g = eval_block.gqa.pullback_head_gate(h, cursor_ref);
        for j in 0..d {
            raw_qk[j] += pb_q[j];
            raw_gate[j] += pb_g[j];
        }
    }
    for &h in &distractor_heads {
        let pb_g = eval_block.gqa.pullback_head_gate(h, cursor_ref);
        for j in 0..d {
            raw_gate[j] -= pb_g[j];
        }
    }

    let mut v_ov_fit = vec![0.0; d];
    for w in fit_worlds {
        for (acc, &x) in v_ov_fit.iter_mut().zip(&emb[&w.fk_tok]) {
            *acc += x;
        }
    }
    let (u_qk, u_gate, u_ov) = (
        normalize_unit_vec(&raw_qk).unwrap(),
        normalize_unit_vec(&raw_gate).unwrap(),
        normalize_unit_vec(&v_ov_fit).unwrap(),
    );
    let dir_v1 = normalize_unit_vec(&lin_comb(
        &[(0.60, &u_qk), (0.25, &u_gate), (0.15, &u_ov)],
        d,
    ))
    .unwrap();

    let u_qk_sub = normalize_unit_vec(&q_submerged.project_out(&raw_qk)).unwrap();
    let u_gate_sub = normalize_unit_vec(&q_submerged.project_out(&raw_gate)).unwrap();
    let dir_v2_ptr =
        normalize_unit_vec(&lin_comb(&[(0.65, &u_qk_sub), (0.35, &u_gate_sub)], d)).unwrap();
    let r_schema = codebook
        .project_read_query(
            &eval_block.gqa,
            &copy_heads_ne,
            &EpistemicAxis::Provenance.into(),
            &q_submerged,
        )
        .unwrap();
    let w_schema = codebook.write_key_tag(EpistemicAxis::Provenance);
    let w_think = codebook.write_key_tag(EpistemicAxis::Boundary);
    let dir_v2_full = normalize_unit_vec(
        &q_submerged.project_out(&lin_comb(&[(0.55, &dir_v2_ptr), (0.45, &r_schema)], d)),
    )
    .unwrap();
    let compile_latency_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    let arm_specs = [
        ("A: Unsteered Base", 0usize),
        ("B: v1 qk_routing (15% v_ov_role, no ASID)", 1),
        ("C1: v2 SubmergedPointerRoute Only", 2),
        ("C2: v2 SubmergedPointerRoute + Paired ASID", 3),
    ];
    let mut arms = Vec::new();
    for (arm_name, mode_id) in arm_specs {
        let mut wins = 0usize;
        let (mut sum_margin, mut sum_s_attn, mut sum_p_attn, mut sum_t_attn, mut max_wv) =
            (0.0, 0.0, 0.0, 0.0, 0.0_f64);

        for w in eval_worlds {
            let (q_h, k_schema, k_think) = match mode_id {
                0 => (
                    w.h_sql_cursor.clone(),
                    w.h_schema_fk.clone(),
                    w.h_think_decoy.clone(),
                ),
                1 => {
                    let (qh, dq) = rotate_submerged_bf16(&w.h_sql_cursor, &dir_v1, 0.52, None);
                    max_wv = max_wv.max(eval_block.wv_cache_contamination_l2(&dq));
                    (qh, w.h_schema_fk.clone(), w.h_think_decoy.clone())
                }
                2 => {
                    let (qh, dq) = rotate_submerged_bf16(
                        &w.h_sql_cursor,
                        &dir_v2_ptr,
                        0.52,
                        Some(&q_submerged),
                    );
                    max_wv = max_wv.max(eval_block.wv_cache_contamination_l2(&dq));
                    (qh, w.h_schema_fk.clone(), w.h_think_decoy.clone())
                }
                _ => {
                    let (qh, dq) = rotate_submerged_bf16(
                        &w.h_sql_cursor,
                        &dir_v2_full,
                        0.52,
                        Some(&q_submerged),
                    );
                    let (ks, dks) = rotate_submerged_bf16(
                        &w.h_schema_fk,
                        w_schema,
                        0.45,
                        Some(&q_submerged),
                    );
                    let (kt, dkt) = rotate_submerged_bf16(
                        &w.h_think_decoy,
                        w_think,
                        0.45,
                        Some(&q_submerged),
                    );
                    for d_vec in [&dq, &dks, &dkt] {
                        max_wv = max_wv.max(eval_block.wv_cache_contamination_l2(d_vec));
                    }
                    (qh, ks, kt)
                }
            };

            let keys = vec![
                (8, w.h_create_bg.clone()),
                (24, k_schema),
                (180, w.h_user_prose.clone()),
                (248, w.h_select_bg.clone()),
                (310, k_think),
            ];
            let cands = [
                emb[&w.fk_tok].as_slice(),
                emb[&w.prose_tok].as_slice(),
                emb[&w.think_tok].as_slice(),
            ];
            let res =
                eval_block.eval_multi_candidate_forward(&q_h, 316, &keys, &copy_heads, &cands);
            let z_fk = res.candidate_logits[0];
            let z_best_decoy = res.candidate_logits[1].max(res.candidate_logits[2]);
            if z_fk > z_best_decoy {
                wins += 1;
            }
            sum_margin += z_fk - z_best_decoy;
            sum_s_attn += res.mean_copy_head_attn[1] * 100.0;
            sum_p_attn += res.mean_copy_head_attn[2] * 100.0;
            sum_t_attn += res.mean_copy_head_attn[4] * 100.0;
        }
        let n_eval = eval_worlds.len();
        arms.push(ArmBenchmarkMetrics {
            arm: arm_name.to_string(),
            top1_unseen_fk_wins: wins,
            eval_worlds: n_eval,
            top1_accuracy: (wins as f64) / (n_eval as f64),
            mean_fk_vs_best_decoy_logit_margin: sum_margin / (n_eval as f64),
            schema_copy_attn_pct: sum_s_attn / (n_eval as f64),
            think_copy_attn_pct: sum_t_attn / (n_eval as f64),
            user_prose_copy_attn_pct: sum_p_attn / (n_eval as f64),
            max_wv_contamination_l2: max_wv,
        });
    }

    ModelBenchmarkReceipt {
        model_id: model_id.to_string(),
        gqa_layer: layer,
        hidden_dim: d,
        discovered_copy_heads: copy_heads,
        discovered_distractor_heads: distractor_heads,
        fit_worlds: fit_worlds.len(),
        eval_worlds: eval_worlds.len(),
        lexical_token_overlap_count: inputs.overlap,
        compile_latency_ms,
        arms,
    }
}

fn main() {
    let targets = [
        (
            "Qwen/Qwen3.5-0.8B-Base (L15 GQA)",
            "models--Qwen--Qwen3.5-0.8B-Base",
            15usize,
            1024usize,
            8usize,
            2usize,
        ),
        (
            "Qwen/Qwen3.5-0.8B-Base (L19 GQA)",
            "models--Qwen--Qwen3.5-0.8B-Base",
            19usize,
            1024usize,
            8usize,
            2usize,
        ),
        (
            "Qwen/Qwen3.5-0.8B-Base (L23 GQA)",
            "models--Qwen--Qwen3.5-0.8B-Base",
            23usize,
            1024usize,
            8usize,
            2usize,
        ),
        (
            "Qwen/Qwen3.5-4B-Base   (L23 GQA)",
            "models--Qwen--Qwen3.5-4B-Base",
            23usize,
            2560usize,
            16usize,
            4usize,
        ),
    ];
    let mut receipts = Vec::new();
    for (model_id, repo_dir, layer, d, n_q, n_kv) in targets {
        let Some(snap) = find_latest_hf_snapshot(repo_dir) else {
            eprintln!("Skipping {model_id}: snapshot not cached in ~/.cache/huggingface/hub");
            continue;
        };
        let rec = run_checkpoint_benchmark(model_id, &snap, layer, d, n_q, n_kv);
        println!(
            "\n=== {model_id} (L{layer} GQA, d={d}, copy_heads={:?}, compile={:.2} ms, fit->eval={}->{}, overlap={}) ===",
            rec.discovered_copy_heads, rec.compile_latency_ms, rec.fit_worlds, rec.eval_worlds, rec.lexical_token_overlap_count
        );
        println!(
            "{:<44} | {:>12} | {:>11} | {:>11} | {:>11} | {:>12}",
            "Arm", "Top-1 FK", "Logit Δ", "<schema> %", "<think> %", "||W_V·Δh||_2"
        );
        println!("{}", "-".repeat(115));
        for a in &rec.arms {
            println!(
                "{:<44} | {:>2}/{:<2} ({:>3.0}%) | {:>+11.4} | {:>10.2}% | {:>10.2}% | {:>12.3e}",
                a.arm,
                a.top1_unseen_fk_wins,
                a.eval_worlds,
                a.top1_accuracy * 100.0,
                a.mean_fk_vs_best_decoy_logit_margin,
                a.schema_copy_attn_pct,
                a.think_copy_attn_pct,
                a.max_wv_contamination_l2
            );
        }
        receipts.push(rec);
    }
    println!(
        "\nJSON_RECEIPT: {}",
        serde_json::to_string(&receipts).unwrap()
    );
}
