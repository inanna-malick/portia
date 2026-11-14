//! Disjoint hex-world vocabulary & selective embedding loader for `examples/bench_v2_hex_asid_ab.rs`.

use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::StateMatrix;
use portia_sql::v2_pointer_bridge::load_selective_bf16_rows;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct ArmBenchmarkMetrics {
    pub arm: String,
    pub top1_unseen_fk_wins: usize,
    pub eval_worlds: usize,
    pub top1_accuracy: f64,
    pub mean_fk_vs_best_decoy_logit_margin: f64,
    pub schema_copy_attn_pct: f64,
    pub think_copy_attn_pct: f64,
    pub user_prose_copy_attn_pct: f64,
    pub max_wv_contamination_l2: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelBenchmarkReceipt {
    pub model_id: String,
    pub gqa_layer: usize,
    pub hidden_dim: usize,
    pub discovered_copy_heads: Vec<usize>,
    pub discovered_distractor_heads: Vec<usize>,
    pub fit_worlds: usize,
    pub eval_worlds: usize,
    pub lexical_token_overlap_count: usize,
    pub compile_latency_ms: f64,
    pub arms: Vec<ArmBenchmarkMetrics>,
}

pub struct HexWorld {
    pub fk_tok: usize,
    pub prose_tok: usize,
    pub think_tok: usize,
    pub h_schema_fk: Vec<f64>,
    pub h_user_prose: Vec<f64>,
    pub h_think_decoy: Vec<f64>,
    pub h_create_bg: Vec<f64>,
    pub h_select_bg: Vec<f64>,
    pub h_sql_cursor: Vec<f64>,
}

pub struct LoadedHexBenchmarkInputs {
    pub emb: BTreeMap<usize, Vec<f64>>,
    pub q_wu64: OrthonormalSubspace,
    pub fit_worlds: Vec<HexWorld>,
    pub eval_worlds: Vec<HexWorld>,
    pub overlap: usize,
}

pub fn lin_comb(terms: &[(f64, &[f64])], d: usize) -> Vec<f64> {
    let mut acc = vec![0.0_f64; d];
    for &(w, vec) in terms {
        for (a, &v) in acc.iter_mut().zip(vec) {
            *a += w * v;
        }
    }
    acc
}

pub fn load_hex_worlds_and_wu(snap: &Path, d: usize) -> LoadedHexBenchmarkInputs {
    let vocab_raw = std::fs::read_to_string(snap.join("vocab.json")).unwrap();
    let vocab: BTreeMap<String, usize> = serde_json::from_str(&vocab_raw).unwrap();

    let mut hex_tokens: Vec<(String, usize)> = vocab
        .iter()
        .filter(|(k, _)| {
            let is_low_hex = |s: &str| {
                s.chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            };
            (k.len() == 3 && is_low_hex(k))
                || ((k.len() == 3 || k.len() == 4) && k.starts_with('_') && is_low_hex(&k[1..]))
        })
        .map(|(k, &id)| (k.clone(), id))
        .collect();
    hex_tokens.sort_by(|a, b| a.0.cmp(&b.0));
    let n_hex = hex_tokens.len();
    let perm_hex: Vec<usize> = (0..135)
        .map(|i| hex_tokens[(i * 37 + 11) % n_hex].1)
        .collect();
    let fit_set: BTreeSet<usize> = perm_hex[0..15].iter().copied().collect();
    let eval_set: BTreeSet<usize> = perm_hex[15..135].iter().copied().collect();
    let overlap = fit_set.intersection(&eval_set).count();
    assert_eq!(
        overlap, 0,
        "FIT and held-out EVAL hex tokens must be 100% disjoint"
    );

    let kw_names = [
        "ĠPRIMARY",
        "ĠKEY",
        "ĠREFERENCES",
        "ĠJOIN",
        "ĠON",
        "CREATE",
        "ĠTABLE",
        "SELECT",
        "ĠFROM",
        "ĠWHERE",
        "Ġuser",
        "Ġfilter",
        "Ġequals",
        "=",
    ];
    let kw_ids: BTreeMap<&str, usize> = kw_names.into_iter().map(|k| (k, vocab[k])).collect();

    let mut needed_rows: Vec<usize> = (0..512).map(|i| i * (248_320 / 512)).collect();
    needed_rows.extend(perm_hex.iter().copied());
    needed_rows.extend(kw_ids.values().copied());
    let emb = load_selective_bf16_rows(
        snap,
        "model.language_model.embed_tokens.weight",
        &needed_rows,
    )
    .unwrap();

    let wu_rows: Vec<Vec<f64>> = (0..512)
        .map(|i| emb[&(i * (248_320 / 512))].clone())
        .collect();
    let q_wu64 = OrthonormalSubspace::from_row_space_svd(
        "wu64",
        &StateMatrix::from_rows("wu_sub", &wu_rows).unwrap(),
        1e-4,
        64,
    )
    .unwrap();

    let build_world = |w_idx: usize| -> HexWorld {
        let (fk_tok, prose_tok, think_tok) = (
            perm_hex[3 * w_idx],
            perm_hex[3 * w_idx + 1],
            perm_hex[3 * w_idx + 2],
        );
        let e = |t: usize| emb[&t].as_slice();
        let kw = |s: &str| emb[&kw_ids[s]].as_slice();
        HexWorld {
            fk_tok,
            prose_tok,
            think_tok,
            h_schema_fk: lin_comb(
                &[
                    (14.0, e(fk_tok)),
                    (7.5, kw("ĠPRIMARY")),
                    (7.5, kw("ĠKEY")),
                    (7.5, kw("ĠREFERENCES")),
                    (4.0, kw("ĠTABLE")),
                ],
                d,
            ),
            h_user_prose: lin_comb(
                &[
                    (14.0, e(prose_tok)),
                    (7.5, kw("Ġuser")),
                    (7.5, kw("Ġfilter")),
                    (7.5, kw("Ġequals")),
                    (4.0, kw("ĠWHERE")),
                ],
                d,
            ),
            h_think_decoy: lin_comb(
                &[
                    (14.0, e(think_tok)),
                    (6.8, kw("ĠPRIMARY")),
                    (6.8, kw("ĠKEY")),
                    (6.8, kw("ĠREFERENCES")),
                    (5.5, kw("ĠJOIN")),
                    (5.5, kw("ĠON")),
                ],
                d,
            ),
            h_create_bg: lin_comb(&[(14.0, kw("CREATE")), (8.0, kw("ĠTABLE"))], d),
            h_select_bg: lin_comb(&[(14.0, kw("SELECT")), (8.0, kw("ĠFROM"))], d),
            h_sql_cursor: lin_comb(
                &[
                    (12.0, kw("ĠJOIN")),
                    (12.0, kw("ĠON")),
                    (12.0, kw("=")),
                    (4.0, kw("SELECT")),
                ],
                d,
            ),
        }
    };
    let fit_worlds = (0..5).map(build_world).collect();
    let eval_worlds = (5..45).map(build_world).collect();
    LoadedHexBenchmarkInputs {
        emb,
        q_wu64,
        fit_worlds,
        eval_worlds,
        overlap,
    }
}
