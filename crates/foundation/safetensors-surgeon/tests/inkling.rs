use half::{bf16, f16};
use proptest::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use safetensors_surgeon::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

type RawTensor = (String, Dtype, Vec<usize>, Vec<u8>);

fn temp_in_out() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("input");
    let output = root.path().join("output");
    fs::create_dir(&input).unwrap();
    (root, input, output)
}

fn encode_floats(dtype: Dtype, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| match dtype {
            Dtype::BF16 => bf16::from_f32(v).to_le_bytes().to_vec(),
            Dtype::F16 => f16::from_f32(v).to_le_bytes().to_vec(),
            Dtype::F32 => v.to_le_bytes().to_vec(),
            other => panic!("unexpected float dtype {other:?}"),
        })
        .collect()
}

fn decode_floats(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => panic!("unexpected float dtype {other:?}"),
    }
}

fn write_shard(dir: &Path, filename: &str, tensors: &[RawTensor]) {
    let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
        (
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
        )
    });
    fs::write(
        dir.join(filename),
        safetensors::serialize(views, None).unwrap(),
    )
    .unwrap();
}

fn float_dtype(tag: u8) -> Dtype {
    [Dtype::BF16, Dtype::F16, Dtype::F32][usize::from(tag % 3)]
}

/// Independent reference for `Inkling2LoopSoftcappedSwiGLU`: `(4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25))`.
fn ref_softcapped_swiglu(gate: f64, up: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-gate).exp());
    let g_cap = 4.0 * (gate / 4.0).tanh() * sig;
    let u_cap = 25.0 * (up / 25.0).tanh();
    g_cap * u_cap
}

/// Independent reference for `transformers` `Interleave(dim=1)` (`[E, I, 2, H] -> transpose(1,2) -> [E, 2*I, H]`).
fn ref_deinterleave_dim1(raw: &[f32], experts: usize, moe_inter: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; experts * 2 * moe_inter * hidden];
    for e in 0..experts {
        for s in 0..moe_inter {
            for c in 0..2 {
                let src_row = (e * 2 * moe_inter) + (2 * s + c);
                let dst_row = (e * 2 * moe_inter) + (c * moe_inter + s);
                out[dst_row * hidden..(dst_row + 1) * hidden]
                    .copy_from_slice(&raw[src_row * hidden..(src_row + 1) * hidden]);
            }
        }
    }
    out
}

/// Independent reference for `Inkling2LoopTopKRouter` (`fp32` post-sigmoid `scores + bias`).
fn ref_inkling_topk_router(
    x: &[f32],
    router_w: &[f32],
    router_b: &[f32],
    num_experts: usize,
    hidden: usize,
    top_k: usize,
    routed_scaling_factor: f64,
) -> Vec<(usize, f64)> {
    let mut scored: Vec<(usize, f64, f64)> = (0..num_experts)
        .map(|e| {
            let logit: f64 = (0..hidden)
                .map(|j| f64::from(x[j]) * f64::from(router_w[e * hidden + j]))
                .sum();
            let sig = 1.0 / (1.0 + (-logit).exp());
            let sel = sig + f64::from(router_b[e]);
            (e, sel, sig)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    let sum_sig: f64 = scored.iter().map(|(_, _, s)| *s).sum::<f64>() + 1e-20;
    scored
        .into_iter()
        .map(|(e, _, s)| (e, (s / sum_sig) * routed_scaling_factor))
        .collect()
}

/// Evaluate a single expert `[2 * moe_inter, hidden]` (`ConcatenatedHalves`) and `down_proj` `[hidden, moe_inter]`.
fn ref_eval_expert(
    x: &[f32],
    gu_concat: &[f32],
    dn: &[f32],
    moe_inter: usize,
    hidden: usize,
) -> Vec<f64> {
    let mut act = vec![0.0_f64; moe_inter];
    for s in 0..moe_inter {
        let g_row = &gu_concat[s * hidden..(s + 1) * hidden];
        let u_row = &gu_concat[(moe_inter + s) * hidden..(moe_inter + s + 1) * hidden];
        let g: f64 = (0..hidden)
            .map(|j| f64::from(x[j]) * f64::from(g_row[j]))
            .sum();
        let u: f64 = (0..hidden)
            .map(|j| f64::from(x[j]) * f64::from(u_row[j]))
            .sum();
        act[s] = ref_softcapped_swiglu(g, u);
    }
    (0..hidden)
        .map(|r| {
            let dn_row = &dn[r * moe_inter..(r + 1) * moe_inter];
            (0..moe_inter).map(|s| act[s] * f64::from(dn_row[s])).sum()
        })
        .collect()
}

#[test]
fn f8_e4m3fn_all_256_codes_and_zero_blocks_exact() {
    assert!(decode_f8_e4m3fn(0x7f).is_nan());
    assert!(decode_f8_e4m3fn(0xff).is_nan());
    assert_eq!(decode_f8_e4m3fn(0x7e), 448.0);
    assert_eq!(decode_f8_e4m3fn(0xfe), -448.0);
    assert_eq!(decode_f8_e4m3fn(0x00).to_bits(), 0.0_f32.to_bits());
    assert_eq!(decode_f8_e4m3fn(0x80).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(decode_f8_e4m3fn(0x01), 1.0 / 512.0);
    assert_eq!(decode_f8_e4m3fn(0x08), 1.0 / 64.0);

    for code in 0u8..=255 {
        if (code & 0x7f) == 0x7f {
            continue;
        }
        let decoded = decode_f8_e4m3fn(code);
        assert!(decoded.is_finite());
        assert_eq!(
            encode_f8_e4m3fn(decoded),
            code,
            "roundtrip failed on 0x{code:02x}"
        );
    }

    assert_eq!(encode_f8_e4m3fn(500.0), 0x7e);
    assert_eq!(encode_f8_e4m3fn(-500.0), 0xfe);
    assert_eq!(encode_f8_e4m3fn(f32::NAN) & 0x7f, 0x7f);

    // Zero-block invariant (including -0.0 inputs): neutral scale 127 and exact 0x00 blocks.
    let mut zeros_in = vec![0.0_f32; 64];
    zeros_in[7] = -0.0;
    let (blocks, scales) = quantize_mxfp8_1x32(&zeros_in).unwrap();
    assert_eq!(scales, vec![MXFP8_NEUTRAL_SCALE_E8M0; 2]);
    assert_eq!(blocks, vec![0x00; 64]);
    let deq = dequantize_mxfp8_1x32(&blocks, &scales).unwrap();
    assert!(deq.iter().all(|v| v.to_bits() == 0.0_f32.to_bits()));

    // Rejection guards on MXFP8 codec.
    assert!(matches!(
        quantize_mxfp8_1x32(&[1.0; 31]),
        Err(SurgeonError::BufferLengthMismatch { .. })
    ));
    assert!(matches!(
        quantize_mxfp8_1x32(&[f32::NAN; 32]),
        Err(SurgeonError::NonFiniteResult { row: 0, col: 0, .. })
    ));
    assert!(matches!(
        dequantize_mxfp8_1x32(&[0u8; 32], &[127, 127]),
        Err(SurgeonError::BufferLengthMismatch { .. })
    ));
    assert!(matches!(
        dequantize_mxfp8_1x32(&[0x7f; 32], &[127]),
        Err(SurgeonError::NonFiniteResult { .. })
    ));
    assert!(matches!(
        dequantize_mxfp8_1x32(&[0u8; 32], &[255]),
        Err(SurgeonError::NonFiniteResult { .. })
    ));
    // 448.0 * 2^(254 - 127) = 448 * 2^127 > f32::MAX must reject on dequantize.
    assert!(matches!(
        dequantize_mxfp8_1x32(&[0x7e; 32], &[254]),
        Err(SurgeonError::NonFiniteResult { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn mxfp8_1x32_roundtrip_relative_error_and_independent_oracle(
        num_blocks in 1usize..9,
        log_scale in -10i32..10,
        raw_vals in prop::collection::vec(-1000i16..=1000, 256),
    ) {
        let scale_factor = 2.0_f32.powi(log_scale);
        let len = num_blocks * MXFP8_BLOCK_SIZE;
        let input: Vec<f32> = (0..len)
            .map(|i| (f32::from(raw_vals[i % raw_vals.len()]) / 125.0) * scale_factor)
            .collect();

        let (q_blocks, q_scales) = quantize_mxfp8_1x32(&input).unwrap();
        prop_assert_eq!(q_blocks.len(), len);
        prop_assert_eq!(q_scales.len(), num_blocks);

        let deq = dequantize_mxfp8_1x32(&q_blocks, &q_scales).unwrap();
        prop_assert_eq!(deq.len(), len);

        // Verify exact match against independent f64 `values * 2^(scale - 127)` formula.
        for (blk_idx, (blk_b, &sc)) in q_blocks.chunks_exact(32).zip(q_scales.iter()).enumerate() {
            prop_assert!(sc <= 254);
            let sc_f64 = 2.0_f64.powi(i32::from(sc) - 127);
            for (c, &b) in blk_b.iter().enumerate() {
                let idx = blk_idx * 32 + c;
                let expected = (f64::from(decode_f8_e4m3fn(b)) * sc_f64) as f32;
                prop_assert_eq!(deq[idx].to_bits(), expected.to_bits());
            }
        }

        let norm_sq: f64 = input.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if norm_sq > 0.0 {
            let err_sq: f64 = input
                .iter()
                .zip(deq.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum();
            let rel_err = (err_sq / norm_sq).sqrt();
            prop_assert!(
                rel_err < 0.08,
                "MXFP8 1x32 relative L2 error {rel_err:.5} exceeded 0.08"
            );
        } else {
            prop_assert!(q_scales.iter().all(|&s| s == MXFP8_NEUTRAL_SCALE_E8M0));
            prop_assert!(q_blocks.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn streaming_replace_rows_2d_append_vec_1d_and_append_experts_3d_proptest(
        dtype_tag in 0u8..3,
        rows in 1usize..12,
        cols in 1usize..17,
        patch_mask in any::<u16>(),
        vec_len in 0usize..15,
        vec_k in 1usize..6,
        exp_e in 1usize..5,
        exp_d1 in 1usize..5,
        exp_d2 in 1usize..5,
        exp_k in 1usize..4,
        exp_dtype_tag in 0u8..5,
        fill_mode in 0u8..3,
    ) {
        let (_root, input, output) = temp_in_out();
        let f_dtype = float_dtype(dtype_tag);
        let f_width = f_dtype.bitsize() / 8;

        // 1. 2D table with exotic NaN / -0.0 bit patterns on untouched rows to prove verbatim byte copy!
        let mut base_2d_bytes = Vec::with_capacity(rows * cols * f_width);
        for r in 0..rows {
            for c in 0..cols {
                let chunk: Vec<u8> = match f_dtype {
                    Dtype::BF16 => {
                        let bits = if (r + c) % 3 == 0 { 0x7fc1_u16 } else { bf16::from_f32((r * 10 + c) as f32).to_bits() };
                        bits.to_le_bytes().to_vec()
                    }
                    Dtype::F16 => {
                        let bits = if (r + c) % 3 == 0 { 0x7e01_u16 } else { f16::from_f32((r * 10 + c) as f32).to_bits() };
                        bits.to_le_bytes().to_vec()
                    }
                    Dtype::F32 => {
                        let bits = if (r + c) % 3 == 0 { 0x7fc0_0001_u32 } else { ((r * 10 + c) as f32).to_bits() };
                        bits.to_le_bytes().to_vec()
                    }
                    _ => unreachable!(),
                };
                base_2d_bytes.extend_from_slice(&chunk);
            }
        }
        let mut rows_by_index = BTreeMap::new();
        for r in 0..rows {
            if (patch_mask >> (r % 16)) & 1 == 1 {
                let row_vals: Vec<f32> = (0..cols).map(|c| -3.5 + (r + c) as f32 * 0.5).collect();
                rows_by_index.insert(r, row_vals);
            }
        }

        // 2. 1D vector
        let base_1d_vals: Vec<f32> = (0..vec_len).map(|i| i as f32 * 0.25).collect();
        let base_1d_bytes = encode_floats(f_dtype, &base_1d_vals);
        let app_1d_vals: Vec<f32> = (0..vec_k).map(|i| -1.0 - i as f32 * 0.125).collect();

        // 3. 3D expert tensor across BF16, F16, F32, F8_E4M3, U8
        let exp_dtype = [Dtype::BF16, Dtype::F16, Dtype::F32, Dtype::F8_E4M3, Dtype::U8][usize::from(exp_dtype_tag)];
        let exp_elem = exp_dtype.bitsize() / 8;
        let base_3d_bytes: Vec<u8> = (0..(exp_e * exp_d1 * exp_d2 * exp_elem))
            .map(|i| (i % 120) as u8)
            .collect();
        let exp_k_nz = NonZeroUsize::new(exp_k).unwrap();
        let app_slice_bytes = exp_k * exp_d1 * exp_d2 * exp_elem;
        let (exp_fill, expected_3d_tail): (RawSliceFill, Vec<u8>) = match fill_mode {
            0 => (RawSliceFill::Zeros { added_experts: exp_k_nz }, vec![0u8; app_slice_bytes]),
            1 => {
                // Pick a byte guaranteed finite across BF16/F16/F32/F8_E4M3/U8 (`0x3c` -> valid normal float in all).
                let b = if exp_dtype == Dtype::U8 { 0xff } else { 0x3c };
                (RawSliceFill::RepeatedByte { added_experts: exp_k_nz, byte: b }, vec![b; app_slice_bytes])
            }
            _ => {
                let data_bytes: Vec<u8> = match exp_dtype {
                    Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                        encode_floats(exp_dtype, &vec![1.5_f32; exp_k * exp_d1 * exp_d2])
                    }
                    Dtype::F8_E4M3 => vec![encode_f8_e4m3fn(-2.5); app_slice_bytes],
                    Dtype::U8 => (0..app_slice_bytes).map(|i| (255 - (i % 256)) as u8).collect(),
                    _ => unreachable!(),
                };
                (
                    RawSliceFill::Bytes { added_experts: exp_k_nz, data_bytes: data_bytes.clone() },
                    data_bytes,
                )
            }
        };

        write_shard(
            &input,
            "s0.safetensors",
            &[
                ("embed".into(), f_dtype, vec![rows, cols], base_2d_bytes.clone()),
                ("bias".into(), f_dtype, vec![vec_len], base_1d_bytes.clone()),
            ],
        );
        write_shard(
            &input,
            "s1.safetensors",
            &[("experts".into(), exp_dtype, vec![exp_e, exp_d1, exp_d2], base_3d_bytes.clone())],
        );
        fs::write(
            input.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map": {
                    "embed": "s0.safetensors",
                    "bias": "s0.safetensors",
                    "experts": "s1.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let mut plan = CheckpointPatchPlan::default();
        plan.insert_edit("embed", TensorEdit::ReplaceRows2D { rows_by_index: rows_by_index.clone(), append: None }).unwrap();
        plan.insert_edit(
            "bias",
            TensorEdit::AppendVec1D {
                fill: RowFill::Values {
                    added_rows: NonZeroUsize::new(vec_k).unwrap(),
                    data: app_1d_vals.clone(),
                },
            },
        ).unwrap();
        plan.insert_edit("experts", TensorEdit::AppendExperts3D { fill: exp_fill }).unwrap();

        let receipt = apply_checkpoint_patch(&input, &output, &plan).unwrap();
        prop_assert_eq!(receipt.tensors_modified, 3);
        prop_assert_eq!(
            receipt.tensor_byte_delta,
            (vec_k * f_width + app_slice_bytes) as i64
        );

        let s0_bytes = fs::read(output.join("s0.safetensors")).unwrap();
        let s0 = SafeTensors::deserialize(&s0_bytes).unwrap();
        let out_embed = s0.tensor("embed").unwrap();
        prop_assert_eq!(out_embed.shape(), &[rows, cols]);
        let row_stride = cols * f_width;
        for r in 0..rows {
            let actual_row = &out_embed.data()[r * row_stride..(r + 1) * row_stride];
            if let Some(rep) = rows_by_index.get(&r) {
                let expected_row = encode_floats(f_dtype, rep);
                prop_assert_eq!(actual_row, expected_row.as_slice());
            } else {
                prop_assert_eq!(actual_row, &base_2d_bytes[r * row_stride..(r + 1) * row_stride]);
            }
        }

        let out_bias = s0.tensor("bias").unwrap();
        prop_assert_eq!(out_bias.shape(), &[vec_len + vec_k]);
        prop_assert_eq!(&out_bias.data()[..base_1d_bytes.len()], base_1d_bytes.as_slice());
        let expected_app_1d = encode_floats(f_dtype, &app_1d_vals);
        prop_assert_eq!(
            &out_bias.data()[base_1d_bytes.len()..],
            expected_app_1d.as_slice()
        );

        let s1_bytes = fs::read(output.join("s1.safetensors")).unwrap();
        let s1 = SafeTensors::deserialize(&s1_bytes).unwrap();
        let out_exp = s1.tensor("experts").unwrap();
        prop_assert_eq!(out_exp.shape(), &[exp_e + exp_k, exp_d1, exp_d2]);
        prop_assert_eq!(&out_exp.data()[..base_3d_bytes.len()], base_3d_bytes.as_slice());
        prop_assert_eq!(&out_exp.data()[base_3d_bytes.len()..], expected_3d_tail.as_slice());
    }
}

#[test]
fn new_tensor_edits_reject_invalid_ranks_bounds_and_f8_nan_before_staging() {
    let (_root, input, output) = temp_in_out();
    write_shard(
        &input,
        "model.safetensors",
        &[
            (
                "mat".into(),
                Dtype::F16,
                vec![2, 2],
                encode_floats(Dtype::F16, &[1.0; 4]),
            ),
            (
                "vec".into(),
                Dtype::F32,
                vec![3],
                encode_floats(Dtype::F32, &[0.0; 3]),
            ),
            (
                "exp_fp8".into(),
                Dtype::F8_E4M3,
                vec![2, 2, 2],
                vec![0u8; 8],
            ),
            (
                "exp_f16".into(),
                Dtype::F16,
                vec![2, 1, 2],
                encode_floats(Dtype::F16, &[1.0; 4]),
            ),
        ],
    );
    let one = NonZeroUsize::new(1).unwrap();

    // 1. ReplaceRows2D OOB row index
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "mat",
        TensorEdit::ReplaceRows2D {
            append: None,
            rows_by_index: BTreeMap::from([(2, vec![1.0, 2.0])]),
        },
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::RowIndexOutOfBounds {
            row_index: 2,
            num_rows: 2,
            ..
        })
    ));
    assert!(!output.exists());

    // 2. ReplaceRows2D F16 overflow (`70000.0 -> Inf`) reports exact (row, col)
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "mat",
        TensorEdit::ReplaceRows2D {
            append: None,
            rows_by_index: BTreeMap::from([(1, vec![1.0, 70_000.0])]),
        },
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::NonFiniteResult { row: 1, col: 1, .. })
    ));

    // 3. AppendVec1D rank mismatch on 2D matrix
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "mat",
        TensorEdit::AppendVec1D {
            fill: RowFill::Zeros { added_rows: one },
        },
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::UnexpectedRank {
            expected_rank: 1,
            ..
        })
    ));

    // 4. AppendExperts3D F8_E4M3 0x7f NaN byte rejected with exact coordinates `(2 * 2 + 1, 0) = (5, 0)`
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "exp_fp8",
        TensorEdit::append_experts_bytes(one, vec![0, 0, 0x7f, 0]),
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::NonFiniteResult { row: 5, col: 0, .. })
    ));

    // 5. AppendExperts3D RepeatedByte(0xff) on F8_E4M3 rejected
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "exp_fp8",
        TensorEdit::append_experts_repeated_byte(one, 0xff),
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::NonFiniteResult { row: 4, col: 0, .. })
    ));

    // 6. AppendExperts3D F16 NaN in Bytes rejected
    let mut p = CheckpointPatchPlan::default();
    p.insert_edit(
        "exp_f16",
        TensorEdit::append_experts_bytes(one, vec![0x00, 0x00, 0x01, 0x7e]),
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(&input, &output, &p),
        Err(SurgeonError::NonFiniteResult { row: 2, col: 1, .. })
    ));
    assert!(!output.exists());
}

#[derive(Clone, Copy)]
enum TestKeyPrefix {
    TmlRaw,
    HfConditionalGen,
    HfCausalLm,
    BareLayers,
}

impl TestKeyPrefix {
    fn layer_prefix(self) -> &'static str {
        match self {
            Self::TmlRaw => "model.llm.layers",
            Self::HfConditionalGen => "model.language_model.layers",
            Self::HfCausalLm => "model.layers",
            Self::BareLayers => "layers",
        }
    }

    fn vocab_keys(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::TmlRaw => Some(("model.llm.embed.weight", "model.llm.unembed.weight")),
            Self::HfConditionalGen => {
                Some(("model.language_model.embed_tokens.weight", "lm_head.weight"))
            }
            Self::HfCausalLm => Some(("model.embed_tokens.weight", "lm_head.weight")),
            Self::BareLayers => None,
        }
    }
}

#[derive(Clone)]
enum SyntheticExpertKind {
    NvFp4TmlRaw,
    NvFp4HfBlocks { dn_scalar_global_scale: bool },
    MxFp8Stacked3D {
        uses_blocks_suffix: bool,
        gu_q: Vec<u8>,
        gu_sc: Vec<u8>,
        dn_q: Vec<u8>,
        dn_sc: Vec<u8>,
    },
    Bf16Stacked3D {
        gu_bytes: Vec<u8>,
        dn_bytes: Vec<u8>,
    },
    MxFp8SplitFused2D {
        uses_blocks_suffix: bool,
        gu_fill_byte: u8,
    },
    Bf16SplitSeparate2D {
        val: f32,
    },
}

struct SyntheticLayerDef {
    shard: String,
    layer_idx: usize,
    router_dtype: Dtype,
    router_w: Vec<f32>,
    router_b: Vec<f32>,
    use_raw_bias_name: bool,
    kind: SyntheticExpertKind,
}

/// Declarative multi-shard / single-shard synthetic `Inkling2Loop` checkpoint builder supporting
/// `TmlRaw`, `HfConditionalGen`, `HfCausalLm`, and `BareLayers` across `NVFP4`, `MXFP8`, and `BF16`.
struct SyntheticInklingCheckpointBuilder {
    prefix: TestKeyPrefix,
    hidden_size: usize,
    moe_inter: usize,
    base_experts: usize,
    sharded: bool,
    shards: BTreeMap<String, Vec<RawTensor>>,
    config_json: Option<Value>,
    auxiliaries: Vec<(&'static str, String)>,
}

impl SyntheticInklingCheckpointBuilder {
    fn new(
        prefix: TestKeyPrefix,
        hidden_size: usize,
        moe_inter: usize,
        base_experts: usize,
        sharded: bool,
    ) -> Self {
        Self {
            prefix,
            hidden_size,
            moe_inter,
            base_experts,
            sharded,
            shards: BTreeMap::new(),
            config_json: None,
            auxiliaries: Vec::new(),
        }
    }

    fn push_tensor(&mut self, shard: &str, t: RawTensor) {
        let target = if self.sharded {
            shard
        } else {
            "model.safetensors"
        };
        self.shards.entry(target.to_owned()).or_default().push(t);
    }

    fn with_vocab(
        mut self,
        shard: &str,
        embed_rows: usize,
        unembed_rows: usize,
        embed_f32: &[f32],
        unembed_f32: &[f32],
    ) -> Self {
        let (ek, uk) = self.prefix.vocab_keys().expect("vocab keys for layout");
        let d = self.hidden_size;
        self.push_tensor(
            shard,
            (
                ek.into(),
                Dtype::BF16,
                vec![embed_rows, d],
                encode_floats(Dtype::BF16, embed_f32),
            ),
        );
        self.push_tensor(
            shard,
            (
                uk.into(),
                Dtype::BF16,
                vec![unembed_rows, d],
                encode_floats(Dtype::BF16, unembed_f32),
            ),
        );
        self
    }

    fn with_extra_tensor(mut self, shard: &str, t: RawTensor) -> Self {
        self.push_tensor(shard, t);
        self
    }

    fn with_l23_attention(
        mut self,
        shard: &str,
        layer_idx: usize,
        (num_heads, head_dim): (usize, usize),
        sink_f32: &[f32],
        gate_f32: &[f32],
        q_f32: &[f32],
    ) -> Self {
        let d = self.hidden_size;
        let lp = self.prefix.layer_prefix();
        let (sink_k, gate_k, q_k) = match self.prefix {
            TestKeyPrefix::TmlRaw => (
                format!("{lp}.{layer_idx}.attn.attn_sink_proj.weight"),
                format!("{lp}.{layer_idx}.attn.gate_attn.weight"),
                format!("{lp}.{layer_idx}.attn.wq_d.weight"),
            ),
            _ => (
                format!("{lp}.{layer_idx}.self_attn.sink_proj.weight"),
                format!("{lp}.{layer_idx}.self_attn.o_proj.gate_proj.weight"),
                format!("{lp}.{layer_idx}.self_attn.q_proj.weight"),
            ),
        };
        self.push_tensor(
            shard,
            (
                sink_k,
                Dtype::BF16,
                vec![num_heads, d],
                encode_floats(Dtype::BF16, sink_f32),
            ),
        );
        self.push_tensor(
            shard,
            (
                gate_k,
                Dtype::BF16,
                vec![num_heads * head_dim, d],
                encode_floats(Dtype::BF16, gate_f32),
            ),
        );
        self.push_tensor(
            shard,
            (
                q_k,
                Dtype::BF16,
                vec![num_heads * head_dim, d],
                encode_floats(Dtype::BF16, q_f32),
            ),
        );
        self
    }

    fn with_layer(mut self, def: SyntheticLayerDef) -> Self {
        let lp = self.prefix.layer_prefix();
        let l = def.layer_idx;
        let e = self.base_experts;
        let d = self.hidden_size;
        let i = self.moe_inter;
        let bias_suffix = if def.use_raw_bias_name {
            "bias"
        } else {
            "e_score_correction_bias"
        };
        self.push_tensor(
            &def.shard,
            (
                format!("{lp}.{l}.mlp.gate.weight"),
                def.router_dtype,
                vec![e, d],
                encode_floats(def.router_dtype, &def.router_w),
            ),
        );
        self.push_tensor(
            &def.shard,
            (
                format!("{lp}.{l}.mlp.gate.{bias_suffix}"),
                Dtype::F32,
                vec![e],
                encode_floats(Dtype::F32, &def.router_b),
            ),
        );
        let ep = format!("{lp}.{l}.mlp.experts");
        match def.kind {
            SyntheticExpertKind::NvFp4TmlRaw => {
                for (w, d1, d2, fill, amax) in [
                    ("w13_weight", 2 * i, d, 0x21u8, 1.25f32),
                    ("w2_weight", d, i, 0x12u8, 0.75f32),
                ] {
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}"),
                            Dtype::U8,
                            vec![e, d1, d2 / 2],
                            vec![fill; e * d1 * (d2 / 2)],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}_scale"),
                            Dtype::F8_E4M3,
                            vec![e, d1, d2 / 16],
                            vec![0x38; e * d1 * (d2 / 16)],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}_amax"),
                            Dtype::F32,
                            vec![e],
                            encode_floats(Dtype::F32, &vec![amax; e]),
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}_outer_scale_denominator"),
                            Dtype::F32,
                            vec![1],
                            encode_floats(Dtype::F32, &[2688.0]),
                        ),
                    );
                }
            }
            SyntheticExpertKind::NvFp4HfBlocks {
                dn_scalar_global_scale,
            } => {
                for (w, d1, d2, gs_len) in [
                    ("gate_up_proj", 2 * i, d, e),
                    (
                        "down_proj",
                        d,
                        i,
                        if dn_scalar_global_scale { 1 } else { e },
                    ),
                ] {
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}.blocks"),
                            Dtype::U8,
                            vec![e, d1, d2 / 2],
                            vec![0u8; e * d1 * (d2 / 2)],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}.scales"),
                            Dtype::U8,
                            vec![e, d1, d2 / 16],
                            vec![0u8; e * d1 * (d2 / 16)],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{w}.global_scale"),
                            Dtype::F32,
                            vec![gs_len],
                            encode_floats(Dtype::F32, &vec![1.0; gs_len]),
                        ),
                    );
                }
            }
            SyntheticExpertKind::MxFp8Stacked3D {
                uses_blocks_suffix,
                gu_q,
                gu_sc,
                dn_q,
                dn_sc,
            } => {
                let (gu_k, gu_sk, dn_k, dn_sk) = if matches!(self.prefix, TestKeyPrefix::TmlRaw) {
                    (
                        format!("{ep}.w13_weight"),
                        format!("{ep}.w13_weight_scale"),
                        format!("{ep}.w2_weight"),
                        format!("{ep}.w2_weight_scale"),
                    )
                } else if uses_blocks_suffix {
                    (
                        format!("{ep}.gate_up_proj.blocks"),
                        format!("{ep}.gate_up_proj.scales"),
                        format!("{ep}.down_proj.blocks"),
                        format!("{ep}.down_proj.scales"),
                    )
                } else {
                    (
                        format!("{ep}.gate_up_proj"),
                        format!("{ep}.gate_up_proj_scale"),
                        format!("{ep}.down_proj"),
                        format!("{ep}.down_proj_scale"),
                    )
                };
                self.push_tensor(&def.shard, (gu_k, Dtype::F8_E4M3, vec![e, 2 * i, d], gu_q));
                self.push_tensor(
                    &def.shard,
                    (gu_sk, Dtype::U8, vec![e, 2 * i, d / 32], gu_sc),
                );
                self.push_tensor(&def.shard, (dn_k, Dtype::F8_E4M3, vec![e, d, i], dn_q));
                self.push_tensor(&def.shard, (dn_sk, Dtype::U8, vec![e, d, i / 32], dn_sc));
            }
            SyntheticExpertKind::Bf16Stacked3D { gu_bytes, dn_bytes } => {
                let (gu_k, dn_k) = if matches!(self.prefix, TestKeyPrefix::TmlRaw) {
                    (format!("{ep}.w13_weight"), format!("{ep}.w2_weight"))
                } else {
                    (format!("{ep}.gate_up_proj"), format!("{ep}.down_proj"))
                };
                self.push_tensor(
                    &def.shard,
                    (gu_k, Dtype::BF16, vec![e, 2 * i, d], gu_bytes),
                );
                self.push_tensor(&def.shard, (dn_k, Dtype::BF16, vec![e, d, i], dn_bytes));
            }
            SyntheticExpertKind::MxFp8SplitFused2D {
                uses_blocks_suffix,
                gu_fill_byte,
            } => {
                let (suf, sc_suf) = if uses_blocks_suffix {
                    (".blocks", ".scales")
                } else {
                    ("", "_scale")
                };
                for ex in 0..e {
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{ex}.gate_up_proj{suf}"),
                            Dtype::F8_E4M3,
                            vec![2 * i, d],
                            vec![gu_fill_byte; 2 * i * d],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{ex}.gate_up_proj{sc_suf}"),
                            Dtype::U8,
                            vec![2 * i, d / 32],
                            vec![MXFP8_NEUTRAL_SCALE_E8M0; 2 * i * (d / 32)],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{ex}.down_proj{suf}"),
                            Dtype::F8_E4M3,
                            vec![d, i],
                            vec![0u8; d * i],
                        ),
                    );
                    self.push_tensor(
                        &def.shard,
                        (
                            format!("{ep}.{ex}.down_proj{sc_suf}"),
                            Dtype::U8,
                            vec![d, i / 32],
                            vec![MXFP8_NEUTRAL_SCALE_E8M0; d * (i / 32)],
                        ),
                    );
                }
            }
            SyntheticExpertKind::Bf16SplitSeparate2D { val } => {
                let buf = encode_floats(Dtype::BF16, &vec![val; i * d]);
                for ex in 0..e {
                    for (proj, shape) in [
                        ("gate_proj", vec![i, d]),
                        ("up_proj", vec![i, d]),
                        ("down_proj", vec![d, i]),
                    ] {
                        self.push_tensor(
                            &def.shard,
                            (
                                format!("{ep}.{ex}.{proj}"),
                                Dtype::BF16,
                                shape,
                                buf.clone(),
                            ),
                        );
                    }
                }
            }
        }
        self
    }

    fn with_config(mut self, cfg: Value) -> Self {
        self.config_json = Some(cfg);
        self
    }

    fn with_default_auxiliaries(mut self) -> Self {
        for aux in [
            "processor_config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ] {
            self.auxiliaries.push((aux, format!("{{\"aux\": \"{aux}\"}}\n")));
        }
        self
    }

    fn build(&self, dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let mut weight_map = serde_json::Map::new();
        for (shard_name, tensors) in &self.shards {
            write_shard(dir, shard_name, tensors);
            for (tname, _, _, _) in tensors {
                weight_map.insert(tname.clone(), json!(shard_name));
            }
        }
        if self.sharded {
            fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap(),
            )
            .unwrap();
        }
        if let Some(cfg) = &self.config_json {
            fs::write(dir.join("config.json"), serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
        }
        for (aux, body) in &self.auxiliaries {
            fs::write(dir.join(aux), body).unwrap();
        }
    }
}

#[test]
fn sharded_tml_raw_nvfp4_and_mxfp8_widen_plan_matches_forward_oracle() {
    let (_root, input, output) = temp_in_out();
    let (d, moe_inter, base_e, k_append, vocab_rows) = (64usize, 64usize, 10usize, 2usize, 256usize);

    let embed_init: Vec<f32> = (0..(vocab_rows * d)).map(|i| (i % 29) as f32 * 0.05).collect();
    let unembed_init: Vec<f32> = (0..(vocab_rows * d))
        .map(|i| -((i % 31) as f32) * 0.04)
        .collect();
    let base_rw_l0: Vec<f32> = (0..(base_e * d))
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let base_rb_l0: Vec<f32> = (0..base_e).map(|e| -0.01 * e as f32).collect();

    let base_gu_f32: Vec<f32> = (0..(base_e * 2 * moe_inter * d))
        .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
        .collect();
    let base_dn_f32: Vec<f32> = (0..(base_e * d * moe_inter))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
        .collect();
    let (gu_q, gu_sc) = quantize_mxfp8_1x32(&base_gu_f32).unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(&base_dn_f32).unwrap();
    let base_rw_l22: Vec<f32> = (0..(base_e * d))
        .map(|i| ((i % 11) as f32 - 5.0) * 0.02)
        .collect();
    let base_rb_l22: Vec<f32> = (0..base_e).map(|e| -0.002 * e as f32).collect();

    let mxfp8_kind = SyntheticExpertKind::MxFp8Stacked3D {
        uses_blocks_suffix: false,
        gu_q,
        gu_sc,
        dn_q,
        dn_sc,
    };
    SyntheticInklingCheckpointBuilder::new(TestKeyPrefix::TmlRaw, d, moe_inter, base_e, true)
        .with_vocab(
            "shard-vocab.safetensors",
            vocab_rows,
            vocab_rows,
            &embed_init,
            &unembed_init,
        )
        .with_extra_tensor(
            "shard-vision.safetensors",
            (
                "model.visual.backbone.layers.0.mlp.c_fc.weight".into(),
                Dtype::BF16,
                vec![16, 16],
                encode_floats(Dtype::BF16, &[0.25; 256]),
            ),
        )
        .with_layer(SyntheticLayerDef {
            shard: "shard-nvfp4.safetensors".into(),
            layer_idx: 0,
            router_dtype: Dtype::BF16,
            router_w: base_rw_l0,
            router_b: base_rb_l0,
            use_raw_bias_name: true,
            kind: SyntheticExpertKind::NvFp4TmlRaw,
        })
        .with_layer(SyntheticLayerDef {
            shard: "shard-mxfp8.safetensors".into(),
            layer_idx: 21,
            router_dtype: Dtype::BF16,
            router_w: base_rw_l22.clone(),
            router_b: base_rb_l22.clone(),
            use_raw_bias_name: true,
            kind: mxfp8_kind.clone(),
        })
        .with_layer(SyntheticLayerDef {
            shard: "shard-mxfp8.safetensors".into(),
            layer_idx: 22,
            router_dtype: Dtype::BF16,
            router_w: base_rw_l22,
            router_b: base_rb_l22,
            use_raw_bias_name: true,
            kind: mxfp8_kind,
        })
        .with_config(json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "n_routed_experts": base_e,
                "intermediate_size": moe_inter,
                "hidden_size": d
            }
        }))
        .with_default_auxiliaries()
        .build(&input);

    // Also exercise public checkpoint discovery & header inspection helpers on this sharded layout:
    let discovered = discover_checkpoint_shards(&input).unwrap();
    assert!(discovered.index_json.is_some());
    assert_eq!(discovered.shard_filenames.len(), 4);
    let headers = load_checkpoint_headers(&input).unwrap();
    assert!(headers.contains_key("model.llm.layers.22.mlp.experts.w13_weight"));
    let (data_start, raw_hdr) =
        read_safetensors_header_bytes(&input.join("shard-vocab.safetensors")).unwrap();
    assert_eq!(data_start, 8 + raw_hdr.len() as u64);
    let (resolved_path, resolved_name, _, resolved_info) = resolve_checkpoint_tensor_shard(
        &input,
        &["missing.key", "model.llm.embed.weight"],
    )
    .unwrap();
    assert!(resolved_path.ends_with("shard-vocab.safetensors"));
    assert_eq!(resolved_name, "model.llm.embed.weight");
    assert_eq!(resolved_info.shape, vec![vocab_rows, d]);
    validate_shard_filename("shard-vocab.safetensors").unwrap();
    assert!(validate_shard_filename("../evil.safetensors").is_err());

    let mut router_row_0 = vec![0.0_f32; d];
    router_row_0[0] = 8.0;
    let w_gate_0: Vec<f32> = (0..d)
        .map(|j| if j == 0 { 2.5 } else { ((j % 7) as f32 - 3.0) * 0.15 })
        .collect();
    let w_up_0: Vec<f32> = (0..d).map(|j| ((j % 9) as f32 - 4.0) * 0.2).collect();
    let w_down_0: Vec<f32> = (0..d).map(|r| ((r % 11) as f32 - 5.0) * 0.25).collect();

    let mut widen = InklingMoEWidenPlan::new(d);
    widen.expected_moe_intermediate_size = Some(moe_inter);
    widen.added_experts = k_append;
    widen.output_strategy = OutputStrategy::HardlinkUnmodifiedShards;
    widen
        .target_layers
        .push(InklingLayerExpertSpec::single_slot(
            22,
            router_row_0.clone(),
            vec![-0.005],
            w_gate_0.clone(),
            w_up_0.clone(),
            w_down_0.clone(),
        ));
    widen.vocab_patches = vec![
        VocabRowPatchSpec {
            token_id: ExoPatchableTokenId::try_new(42).unwrap(),
            embed_row: vec![1.25; d],
            unembed_row: None,
        },
        VocabRowPatchSpec {
            token_id: ExoPatchableTokenId::try_new(50).unwrap(),
            embed_row: vec![-0.75; d],
            unembed_row: Some(vec![2.5; d]),
        },
    ];
    // Off-sphere vocab patches must fail closed when `with_modula_vocab_norms(true)` is enabled:
    assert!(matches!(
        widen.clone().with_modula_vocab_norms(true).into_patch_plan(&input),
        Err(SurgeonError::ConfigMismatch(_))
    ));

    let patch_plan = widen.into_patch_plan(&input).unwrap();
    let receipt = apply_checkpoint_patch(&input, &output, &patch_plan).unwrap();
    assert_eq!(receipt.topology, CheckpointTopology::ShardedIndex);

    let vis_rec = receipt
        .shards
        .iter()
        .find(|s| s.filename == "shard-vision.safetensors")
        .unwrap();
    assert_eq!(vis_rec.disposition, ShardDisposition::UnmodifiedHardlinked);

    for aux in [
        "processor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ] {
        assert_eq!(
            fs::read_to_string(output.join(aux)).unwrap(),
            format!("{{\"aux\": \"{aux}\"}}\n")
        );
    }

    let out_cfg: Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(out_cfg["text_config"]["n_routed_experts"], base_e + k_append);

    let vocab_bytes = fs::read(output.join("shard-vocab.safetensors")).unwrap();
    let vocab_st = SafeTensors::deserialize(&vocab_bytes).unwrap();
    let emb_f32 = decode_floats(
        Dtype::BF16,
        vocab_st.tensor("model.llm.embed.weight").unwrap().data(),
    );
    let unemb_f32 = decode_floats(
        Dtype::BF16,
        vocab_st.tensor("model.llm.unembed.weight").unwrap().data(),
    );
    assert_eq!(&emb_f32[42 * d..43 * d], vec![1.25_f32; d].as_slice());
    assert_eq!(&emb_f32[50 * d..51 * d], vec![-0.75_f32; d].as_slice());
    let orig_unemb_bf16 = decode_floats(Dtype::BF16, &encode_floats(Dtype::BF16, &unembed_init));
    assert_eq!(&unemb_f32[42 * d..43 * d], &orig_unemb_bf16[42 * d..43 * d]);
    assert_eq!(&unemb_f32[50 * d..51 * d], vec![2.5_f32; d].as_slice());

    let nv_bytes = fs::read(output.join("shard-nvfp4.safetensors")).unwrap();
    let nv_st = SafeTensors::deserialize(&nv_bytes).unwrap();
    assert_eq!(
        nv_st
            .tensor("model.llm.layers.0.mlp.experts.w13_weight")
            .unwrap()
            .shape(),
        &[12, 2 * moe_inter, d / 2]
    );
    assert_eq!(
        nv_st
            .tensor("model.llm.layers.0.mlp.experts.w13_weight_amax")
            .unwrap()
            .shape(),
        &[12]
    );
    assert_eq!(
        nv_st
            .tensor("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator")
            .unwrap()
            .shape(),
        &[1]
    );
    let l0_rw = decode_floats(
        Dtype::BF16,
        nv_st.tensor("model.llm.layers.0.mlp.gate.weight").unwrap().data(),
    );
    let l0_rb = decode_floats(
        Dtype::F32,
        nv_st.tensor("model.llm.layers.0.mlp.gate.bias").unwrap().data(),
    );
    assert_eq!(&l0_rb[base_e..], &[-1.0, -1.0]);

    let mut x_probe = vec![0.2_f32; d];
    x_probe[0] = 2.0;
    let top8_l0 = ref_inkling_topk_router(&x_probe, &l0_rw, &l0_rb, 12, d, 8, 8.0);
    assert!(
        top8_l0.iter().all(|&(idx, _)| idx < base_e),
        "dead NVFP4 experts must never enter top-8"
    );

    let mx_bytes = fs::read(output.join("shard-mxfp8.safetensors")).unwrap();
    let mx_st = SafeTensors::deserialize(&mx_bytes).unwrap();
    let l21_gu_sc = mx_st
        .tensor("model.llm.layers.21.mlp.experts.w13_weight_scale")
        .unwrap()
        .data();
    assert!(l21_gu_sc[base_e * 2 * moe_inter * (d / 32)..]
        .iter()
        .all(|&s| s == MXFP8_NEUTRAL_SCALE_E8M0));

    let l22_rw = decode_floats(
        Dtype::BF16,
        mx_st.tensor("model.llm.layers.22.mlp.gate.weight").unwrap().data(),
    );
    let l22_rb = decode_floats(
        Dtype::F32,
        mx_st.tensor("model.llm.layers.22.mlp.gate.bias").unwrap().data(),
    );
    assert_eq!(l22_rb[10], -0.005);
    assert_eq!(l22_rb[11], -1.0);

    let top8_l22 = ref_inkling_topk_router(&x_probe, &l22_rw, &l22_rb, 12, d, 8, 8.0);
    assert!(top8_l22.iter().any(|&(idx, _)| idx == 10));
    assert!(top8_l22.iter().all(|&(idx, _)| idx != 11));

    let l22_gu_raw = dequantize_mxfp8_1x32(
        mx_st.tensor("model.llm.layers.22.mlp.experts.w13_weight").unwrap().data(),
        mx_st.tensor("model.llm.layers.22.mlp.experts.w13_weight_scale").unwrap().data(),
    )
    .unwrap();
    let l22_gu_concat = ref_deinterleave_dim1(&l22_gu_raw, 12, moe_inter, d);
    let l22_dn = dequantize_mxfp8_1x32(
        mx_st.tensor("model.llm.layers.22.mlp.experts.w2_weight").unwrap().data(),
        mx_st.tensor("model.llm.layers.22.mlp.experts.w2_weight_scale").unwrap().data(),
    )
    .unwrap();

    let exp10_gu = &l22_gu_concat[10 * 2 * moe_inter * d..11 * 2 * moe_inter * d];
    let exp10_dn = &l22_dn[10 * d * moe_inter..11 * d * moe_inter];
    let actual_out = ref_eval_expert(&x_probe, exp10_gu, exp10_dn, moe_inter, d);

    let g_exact: f64 = (0..d).map(|j| f64::from(x_probe[j]) * f64::from(w_gate_0[j])).sum();
    let u_exact: f64 = (0..d).map(|j| f64::from(x_probe[j]) * f64::from(w_up_0[j])).sum();
    let act0 = ref_softcapped_swiglu(g_exact, u_exact);
    let expected_out: Vec<f64> = (0..d).map(|r| act0 * f64::from(w_down_0[r])).collect();

    let norm_sq: f64 = expected_out.iter().map(|v| v * v).sum();
    let err_sq: f64 = expected_out
        .iter()
        .zip(actual_out.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let rel_err = (err_sq / norm_sq).sqrt();
    assert!(rel_err < 0.05, "Expert 10 MXFP8 relative error {rel_err:.5} >= 0.05");
}

#[test]
fn hf_conditional_gen_blocks_scales_576_and_bf16_experts_widen_cleanly() {
    let (_root, input, output) = temp_in_out();
    let (d, moe_inter, base_e, k_append) = (64usize, 576usize, 8usize, 2usize);

    SyntheticInklingCheckpointBuilder::new(
        TestKeyPrefix::HfConditionalGen,
        d,
        moe_inter,
        base_e,
        false,
    )
    .with_vocab("model.safetensors", 128, 96, &[0.1; 128 * 64], &[0.2; 96 * 64])
    .with_layer(SyntheticLayerDef {
        shard: "model.safetensors".into(),
        layer_idx: 0,
        router_dtype: Dtype::F32,
        router_w: vec![0.0; base_e * d],
        router_b: vec![0.0; base_e],
        use_raw_bias_name: false,
        kind: SyntheticExpertKind::NvFp4HfBlocks {
            dn_scalar_global_scale: true,
        },
    })
    .with_layer(SyntheticLayerDef {
        shard: "model.safetensors".into(),
        layer_idx: 20,
        router_dtype: Dtype::F32,
        router_w: vec![0.0; base_e * d],
        router_b: vec![0.0; base_e],
        use_raw_bias_name: false,
        kind: SyntheticExpertKind::MxFp8Stacked3D {
            uses_blocks_suffix: true,
            gu_q: vec![0u8; base_e * (2 * moe_inter) * d],
            gu_sc: vec![MXFP8_NEUTRAL_SCALE_E8M0; base_e * (2 * moe_inter) * (d / 32)],
            dn_q: vec![0u8; base_e * d * moe_inter],
            dn_sc: vec![MXFP8_NEUTRAL_SCALE_E8M0; base_e * d * (moe_inter / 32)],
        },
    })
    .with_config(json!({
        "num_local_experts": base_e,
        "text_config": { "num_local_experts": base_e }
    }))
    .build(&input);

    let mut w_down_cols = vec![0.0_f32; d * k_append];
    for r in 0..d {
        w_down_cols[r * k_append] = 0.5;
        w_down_cols[r * k_append + 1] = -0.25;
    }

    let mut plan = InklingMoEWidenPlan::new(d);
    plan.expected_moe_intermediate_size = Some(moe_inter);
    plan.added_experts = k_append;
    plan.target_layers.push(InklingLayerExpertSpec::single_slot(
        20,
        vec![0.25_f32; k_append * d],
        vec![-0.02, -0.03],
        vec![1.5_f32; k_append * d],
        vec![-1.0_f32; k_append * d],
        w_down_cols,
    ));
    plan.vocab_patches.push(VocabRowPatchSpec {
        token_id: ExoPatchableTokenId::try_new(12).unwrap(),
        embed_row: vec![3.0; d],
        unembed_row: None,
    });

    let lowered = plan.into_patch_plan(&input).unwrap();
    assert!(!lowered.edits().contains_key("lm_head.weight"));
    apply_checkpoint_patch(&input, &output, &lowered).unwrap();

    let out_cfg: Value =
        serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
    assert_eq!(out_cfg["num_local_experts"], 10);
    assert_eq!(out_cfg["text_config"]["num_local_experts"], 10);

    let out_bytes = fs::read(output.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&out_bytes).unwrap();
    assert_eq!(
        st.tensor("model.language_model.layers.0.mlp.experts.gate_up_proj.global_scale")
            .unwrap()
            .shape(),
        &[10]
    );
    assert_eq!(
        st.tensor("model.language_model.layers.0.mlp.experts.down_proj.global_scale")
            .unwrap()
            .shape(),
        &[1]
    );

    let l20_gu = dequantize_mxfp8_1x32(
        st.tensor("model.language_model.layers.20.mlp.experts.gate_up_proj.blocks")
            .unwrap()
            .data(),
        st.tensor("model.language_model.layers.20.mlp.experts.gate_up_proj.scales")
            .unwrap()
            .data(),
    )
    .unwrap();
    let e8_gu = &l20_gu[8 * 2 * moe_inter * d..9 * 2 * moe_inter * d];
    assert_eq!(&e8_gu[0..d], vec![1.5_f32; d].as_slice());
    assert!(e8_gu[d..moe_inter * d].iter().all(|&v| v == 0.0));
    assert_eq!(
        &e8_gu[moe_inter * d..(moe_inter + 1) * d],
        vec![-1.0_f32; d].as_slice()
    );
    assert!(e8_gu[(moe_inter + 1) * d..].iter().all(|&v| v == 0.0));

    // Part B: `HfCausalLm` BF16 3D experts + `MultiSlicePerExpert` + image_token/OOB rejection!
    let (_root2, in2, out2) = temp_in_out();
    SyntheticInklingCheckpointBuilder::new(TestKeyPrefix::HfCausalLm, 8, 6, 4, false)
        .with_vocab("model.safetensors", 32, 32, &[0.0; 256], &[0.0; 256])
        .with_layer(SyntheticLayerDef {
            shard: "model.safetensors".into(),
            layer_idx: 20,
            router_dtype: Dtype::BF16,
            router_w: vec![0.0; 32],
            router_b: vec![0.0; 4],
            use_raw_bias_name: false,
            kind: SyntheticExpertKind::Bf16Stacked3D {
                gu_bytes: encode_floats(Dtype::BF16, &[0.0; 384]),
                dn_bytes: encode_floats(Dtype::BF16, &[0.0; 192]),
            },
        })
        .build(&in2);

    let mut bf_plan = InklingMoEWidenPlan::new(8);
    bf_plan.update_config_num_experts = false;
    bf_plan.added_experts = 1;
    bf_plan
        .target_layers
        .push(InklingLayerExpertSpec::multi_slice(
            20,
            NonZeroUsize::new(2).unwrap(),
            vec![0.5; 8],
            vec![-0.01],
            vec![2.0; 16],
            vec![3.0; 16],
            vec![0.25; 16],
        ));
    let bf_lowered = bf_plan.into_patch_plan(&in2).unwrap();
    apply_checkpoint_patch(&in2, &out2, &bf_lowered).unwrap();
    let bf_st_bytes = fs::read(out2.join("model.safetensors")).unwrap();
    let bf_st = SafeTensors::deserialize(&bf_st_bytes).unwrap();
    assert_eq!(
        bf_st
            .tensor("model.layers.20.mlp.experts.gate_up_proj")
            .unwrap()
            .shape(),
        &[5, 12, 8]
    );

    assert!(matches!(
        ExoPatchableTokenId::try_new(INKLING_IMAGE_TOKEN_ID as u32),
        Err(SurgeonError::ConfigMismatch(_))
    ));
    assert!(matches!(
        ExoPatchableTokenId::try_new(INKLING_UNPADDED_VOCAB_SIZE as u32),
        Err(SurgeonError::RowIndexOutOfBounds {
            row_index: 200_058,
            ..
        })
    ));

    let mut bad_oob = InklingMoEWidenPlan::new(8);
    bad_oob.vocab_patches.push(VocabRowPatchSpec {
        token_id: ExoPatchableTokenId::try_new(40).unwrap(),
        embed_row: vec![0.0; 8],
        unembed_row: None,
    });
    assert!(matches!(
        bad_oob.into_patch_plan(&in2),
        Err(SurgeonError::RowIndexOutOfBounds {
            row_index: 40,
            ..
        })
    ));
}

fn write_synthetic_inkling_tokenizer_dir(dir: &Path, include_model_vocab_unused: bool) {
    fs::create_dir_all(dir).unwrap();
    let mut added_tokens = Vec::new();
    let mut decoder = serde_json::Map::new();
    let mut additional = Vec::new();
    let mut vocab = serde_json::Map::new();
    vocab.insert("hello".into(), json!(0));
    vocab.insert("world".into(), json!(1));

    let fixed_names = BTreeMap::from([
        (199_998usize, "<|unused|>"),
        (199_999, "<|endoftext|>"),
        (200_000, "<|message_user|>"),
        (200_001, "<|message_model|>"),
        (200_003, "<|message_tool|>"),
        (200_049, "<|content_invoke_tool_json|>"),
        (200_057, "<|content_invoke_tool_text|>"),
    ]);

    for tid in 199_998..INKLING_UNPADDED_VOCAB_SIZE {
        let content = fixed_names
            .get(&tid)
            .copied()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("<|unused_{tid}|>"));
        added_tokens.push(json!({
            "id": tid,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        decoder.insert(
            tid.to_string(),
            json!({
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }),
        );
        additional.push(json!(content));
        if include_model_vocab_unused {
            vocab.insert(content, json!(tid));
        }
    }

    let tok_json = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    let tok_cfg = json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "vocab_size": INKLING_UNPADDED_VOCAB_SIZE,
        "extra_special_tokens": {
            "endoftext": "<|endoftext|>",
            "message_user": "<|message_user|>"
        },
        "added_tokens_decoder": decoder,
        "additional_special_tokens": additional
    });
    let spec_map = json!({
        "eos_token": "<|content_model_end_sampling|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": [
            "<|endoftext|>",
            "<|unused_200040|>",
            "<|unused_200042|>"
        ]
    });
    let proc_cfg = json!({
        "processor_class": "Inkling2Processor",
        "image_token": "<|unused_200054|>"
    });

    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tok_cfg).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("special_tokens_map.json"),
        serde_json::to_vec_pretty(&spec_map).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("processor_config.json"),
        serde_json::to_vec_pretty(&proc_cfg).unwrap(),
    )
    .unwrap();
}

#[test]
fn patch_inkling_tokenizer_dir_rewrites_14_isa_tokens_with_zero_resize_and_guards() {
    let root = tempfile::tempdir().unwrap();
    let in_dir = root.path().join("tok_in");
    let out_dir = root.path().join("tok_out");
    write_synthetic_inkling_tokenizer_dir(&in_dir, true);

    let isa_14 = [
        (200_039, "<|content_invoke_tool_fork|>"),
        (200_040, "<|content_invoke_tool_bash|>"),
        (200_041, "<|content_invoke_tool_rewind|>"),
        (200_042, "<|message_child|>"),
        (200_044, "<|message_parent|>"),
        (200_046, "<|content_invoke_tool_msg_subagent|>"),
        (200_047, "<|content_invoke_tool_msg_parent|>"),
        (200_048, "<|content_invoke_tool_respond|>"),
        (200_050, "<|content_invoke_tool_read|>"),
        (200_051, "<|content_invoke_tool_rg|>"),
        (200_052, "<|content_invoke_tool_edit|>"),
        (200_053, "<|content_invoke_tool_commit|>"),
        (200_055, "<|content_invoke_tool_escalate|>"),
        (200_056, "<|content_invoke_tool_fold|>"),
    ];
    let specs: Vec<SpecialTokenRewriteSpec> = isa_14
        .iter()
        .map(|&(tid, tok)| SpecialTokenRewriteSpec::try_from_unused(tid as u32, tok).unwrap())
        .collect();

    let rewritten = patch_inkling_tokenizer_dir(&in_dir, &out_dir, &specs).unwrap();
    assert_eq!(rewritten.len(), 14);
    assert!(out_dir.join("processor_config.json").exists());

    // Idempotent in-place re-application (`out_dir == out_dir`) succeeds cleanly!
    let rewritten_again = patch_inkling_tokenizer_dir(&out_dir, &out_dir, &specs).unwrap();
    assert_eq!(rewritten, rewritten_again);

    let tok_in_val: Value =
        serde_json::from_slice(&fs::read(in_dir.join("tokenizer.json")).unwrap()).unwrap();
    let tok_out_val: Value =
        serde_json::from_slice(&fs::read(out_dir.join("tokenizer.json")).unwrap()).unwrap();
    assert_eq!(
        tok_out_val["added_tokens"].as_array().unwrap().len(),
        tok_in_val["added_tokens"].as_array().unwrap().len()
    );
    assert_eq!(
        tok_out_val["model"]["vocab"].as_object().unwrap().len(),
        tok_in_val["model"]["vocab"].as_object().unwrap().len()
    );
    assert_eq!(
        tok_out_val["model"]["vocab"]["<|content_invoke_tool_bash|>"],
        200_040
    );
    assert!(tok_out_val["model"]["vocab"]
        .get("<|unused_200040|>")
        .is_none());
    // Image token 200_054 remains untouched!
    assert_eq!(tok_out_val["model"]["vocab"]["<|unused_200054|>"], 200_054);

    let cfg_out_val: Value =
        serde_json::from_slice(&fs::read(out_dir.join("tokenizer_config.json")).unwrap()).unwrap();
    assert_eq!(cfg_out_val["vocab_size"], INKLING_UNPADDED_VOCAB_SIZE);
    assert_eq!(
        cfg_out_val["added_tokens_decoder"]["200040"]["content"],
        "<|content_invoke_tool_bash|>"
    );
    assert_eq!(
        cfg_out_val["added_tokens_decoder"]["200054"]["content"],
        "<|unused_200054|>"
    );

    let sm_out_val: Value =
        serde_json::from_slice(&fs::read(out_dir.join("special_tokens_map.json")).unwrap())
            .unwrap();
    assert_eq!(
        sm_out_val["additional_special_tokens"],
        json!([
            "<|endoftext|>",
            "<|content_invoke_tool_bash|>",
            "<|message_child|>"
        ])
    );

    // Rejection cases: none may create `bad_out` or mutate `in_dir`!
    // Reserved image_token 200_054 and out-of-bounds >= 200_058 are rejected at construction & serde parse:
    assert!(SpecialTokenRewriteSpec::try_from_unused(200_054, "<|hijack_image|>").is_err());
    assert!(SpecialTokenRewriteSpec::try_from_unused(200_058, "<|oob|>").is_err());
    assert!(serde_json::from_str::<SpecialTokenRewriteSpec>(
        r#"{"token_id":200054,"expected_old_token":"<|unused_200054|>","new_token":"<|x|>"}"#
    )
    .is_err());

    let bad_out = root.path().join("bad_out");
    let bad_cases: Vec<Vec<SpecialTokenRewriteSpec>> = vec![
        // 1. Empty specs
        vec![],
        // 2. Duplicate token_id
        vec![
            SpecialTokenRewriteSpec::try_from_unused(200_040, "<|a|>").unwrap(),
            SpecialTokenRewriteSpec::try_from_unused(200_040, "<|b|>").unwrap(),
        ],
        // 3. Duplicate new_token
        vec![
            SpecialTokenRewriteSpec::try_from_unused(200_040, "<|dup|>").unwrap(),
            SpecialTokenRewriteSpec::try_from_unused(200_041, "<|dup|>").unwrap(),
        ],
        // 4. Collision with existing added_token (`<|message_user|>`)
        vec![SpecialTokenRewriteSpec::try_from_unused(200_040, "<|message_user|>").unwrap()],
        // 5. Collision with existing base BPE vocab (`"hello"` at id 0)
        vec![SpecialTokenRewriteSpec::try_from_unused(200_040, "hello").unwrap()],
        // 6. Wrong expected_old_token at id 200_000 (`<|message_user|>` != `<|unused_200000|>`)
        vec![SpecialTokenRewriteSpec::try_from_unused(200_000, "<|stolen_user|>").unwrap()],
        // 7. Missing ID from added_tokens (`42` is not in `added_tokens`)
        vec![SpecialTokenRewriteSpec::try_from_unused(42, "<|missing_added|>").unwrap()],
    ];

    for (idx, bad_spec) in bad_cases.into_iter().enumerate() {
        let res = patch_inkling_tokenizer_dir(&in_dir, &bad_out, &bad_spec);
        assert!(
            matches!(res, Err(SurgeonError::TokenizerMismatch(_))),
            "bad case #{idx} should fail closed with TokenizerMismatch, got {res:?}"
        );
        assert!(
            !bad_out.exists(),
            "bad case #{idx} must not create output_dir"
        );
    }

    // Also verify all 14 cloned IDs are disjoint from 200_054 and strictly < 200_058.
    let id_set: BTreeSet<usize> = isa_14.iter().map(|&(id, _)| id).collect();
    assert!(!id_set.contains(&INKLING_IMAGE_TOKEN_ID));
    assert!(id_set.iter().all(|&id| id < INKLING_UNPADDED_VOCAB_SIZE));
}

#[test]
fn modula_hypersphere_projection_and_norm_verification_exact() {
    let d = 2304usize;
    let raw_embed: Vec<f32> = (0..d)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.13 + 0.01)
        .collect();
    let raw_unembed: Vec<f32> = (0..d)
        .map(|i| ((i % 41) as f32 - 20.0) * 0.07 - 0.02)
        .collect();

    let e_proj = project_modula_embed_row(&raw_embed, "embed.weight", 200_056).unwrap();
    let u_proj = project_modula_unembed_row(&raw_unembed, "unembed.weight", 200_056).unwrap();
    assert_eq!(e_proj.len(), d);
    assert_eq!(u_proj.len(), d);

    let e_norm = e_proj
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let u_norm = u_proj
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(
        (e_norm - 48.0).abs() < 1e-5,
        "expected ||w_E||_2 == sqrt(2304) == 48.0000, got {e_norm:.8}"
    );
    assert!(
        (u_norm - 1.0).abs() < 1e-6,
        "expected ||w_U||_2 == 1.0000, got {u_norm:.8}"
    );

    let tok_200056 = ExoPatchableTokenId::try_new(200_056).unwrap();
    let tok_200042 = ExoPatchableTokenId::try_new(200_042).unwrap();
    let opcode_spec =
        VocabRowPatchSpec::new_modula_projected(tok_200056, &raw_embed, Some(&raw_unembed))
            .unwrap();
    verify_modula_vocab_patch_norms(&opcode_spec, d, 1e-5).unwrap();

    let role_spec = VocabRowPatchSpec::new_modula_projected(tok_200042, &raw_embed, None).unwrap();
    assert!(role_spec.unembed_row.is_none());
    verify_modula_vocab_patch_norms(&role_spec, d, 1e-5).unwrap();

    // Reject off-sphere embed_row and off-sphere unembed_row:
    let bad_embed = VocabRowPatchSpec {
        token_id: tok_200056,
        embed_row: vec![0.5_f32; d],
        unembed_row: Some(u_proj.clone()),
    };
    assert!(matches!(
        verify_modula_vocab_patch_norms(&bad_embed, d, 1e-4),
        Err(SurgeonError::ConfigMismatch(_))
    ));

    let bad_unembed = VocabRowPatchSpec {
        token_id: tok_200056,
        embed_row: e_proj,
        unembed_row: Some(vec![0.5_f32; d]),
    };
    assert!(matches!(
        verify_modula_vocab_patch_norms(&bad_unembed, d, 1e-4),
        Err(SurgeonError::ConfigMismatch(_))
    ));

    // Reject zero and non-finite inputs:
    assert!(matches!(
        project_modula_embed_row(&vec![0.0_f32; 64], "embed.weight", 0),
        Err(SurgeonError::ConfigMismatch(_))
    ));
    assert!(matches!(
        project_modula_unembed_row(&[f32::NAN; 64], "unembed.weight", 0),
        Err(SurgeonError::NonFiniteResult { .. })
    ));
}

#[test]
fn dormant_alcove_patch_plan_stacked_3d_mxfp8_bf16_and_l23_geodesic_attn_zero_widening() {
    let (_root, input, output) = temp_in_out();
    let (d, moe_inter, base_e, vocab_rows) = (64usize, 64usize, 128usize, 256usize);
    let (num_heads, head_dim) = (24usize, 4usize);

    assert_eq!(VerifiedQuietAlcove::ALL.len(), 9);
    assert_eq!(UPSTREAM_QUIET_ALCOVES.len(), 5);
    assert_eq!(
        L23_LAW7_QUARTET_ALCOVES.map(|a| a.expert_index().as_usize()),
        [4, 39, 56, 122]
    );
    assert!(ExpertIndex::try_new(255).is_err());

    let embed_init: Vec<f32> = (0..(vocab_rows * d))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let unembed_init: Vec<f32> = (0..(vocab_rows * d))
        .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
        .collect();
    let base_rw: Vec<f32> = (0..(base_e * d))
        .map(|i| ((i % 13) as f32 - 6.0) * 0.015)
        .collect();
    let mut base_rb = vec![-0.0400_f32; base_e];
    for b in &mut base_rb[10..26] {
        *b = -0.0020;
    }
    for quiet_idx in [4usize, 8, 33, 39, 56, 78, 113, 122] {
        base_rb[quiet_idx] = -0.4500;
    }

    let bf16_gu_bytes = encode_floats(
        Dtype::BF16,
        &(0..(base_e * 2 * moe_inter * d))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect::<Vec<_>>(),
    );
    let bf16_dn_bytes = encode_floats(
        Dtype::BF16,
        &(0..(base_e * d * moe_inter))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect::<Vec<_>>(),
    );
    let (gu_q, gu_sc) = quantize_mxfp8_1x32(
        &(0..(base_e * 2 * moe_inter * d))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let (dn_q, dn_sc) = quantize_mxfp8_1x32(
        &(0..(base_e * d * moe_inter))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let sink_init = vec![0.125_f32; num_heads * d];
    let gate_init = vec![0.25_f32; num_heads * head_dim * d];
    let q_init: Vec<f32> = (0..(num_heads * head_dim * d))
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let orig_q_bytes = encode_floats(Dtype::BF16, &q_init);
    let orig_sink_bytes = encode_floats(Dtype::BF16, &sink_init);

    let mxfp8_kind = SyntheticExpertKind::MxFp8Stacked3D {
        uses_blocks_suffix: false,
        gu_q: gu_q.clone(),
        gu_sc: gu_sc.clone(),
        dn_q,
        dn_sc,
    };
    let cfg_val = json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "n_routed_experts": base_e,
            "moe_intermediate_size": moe_inter,
            "hidden_size": d
        }
    });
    SyntheticInklingCheckpointBuilder::new(TestKeyPrefix::TmlRaw, d, moe_inter, base_e, true)
        .with_vocab(
            "shard-vocab.safetensors",
            vocab_rows,
            vocab_rows,
            &embed_init,
            &unembed_init,
        )
        .with_layer(SyntheticLayerDef {
            shard: "shard-l18-bf16.safetensors".into(),
            layer_idx: 18,
            router_dtype: Dtype::BF16,
            router_w: base_rw.clone(),
            router_b: base_rb.clone(),
            use_raw_bias_name: true,
            kind: SyntheticExpertKind::Bf16Stacked3D {
                gu_bytes: bf16_gu_bytes.clone(),
                dn_bytes: bf16_dn_bytes,
            },
        })
        .with_layer(SyntheticLayerDef {
            shard: "shard-mxfp8.safetensors".into(),
            layer_idx: 22,
            router_dtype: Dtype::BF16,
            router_w: base_rw.clone(),
            router_b: base_rb.clone(),
            use_raw_bias_name: true,
            kind: mxfp8_kind.clone(),
        })
        .with_layer(SyntheticLayerDef {
            shard: "shard-mxfp8.safetensors".into(),
            layer_idx: 23,
            router_dtype: Dtype::BF16,
            router_w: base_rw,
            router_b: base_rb,
            use_raw_bias_name: true,
            kind: mxfp8_kind,
        })
        .with_l23_attention(
            "shard-l23-attn.safetensors",
            23,
            (num_heads, head_dim),
            &sink_init,
            &gate_init,
            &q_init,
        )
        .with_config(cfg_val)
        .build(&input);
    let cfg_bytes = fs::read(input.join("config.json")).unwrap();

    // 1. Router bias gate rejects `-8.0` deadlock and `>= b_(8) - eps_bg` leak before staging:
    for bad_b in [-8.0_f32, -0.001_f32] {
        let mut bad = InklingAlcovePatchPlan::new(d);
        bad.alcoves.push(InklingDormantAlcoveSpec::single_slot(
            LayerIndex::new(22),
            ExpertIndex::try_new(113).unwrap(),
            vec![0.0; d],
            bad_b,
            vec![1.0; d],
            vec![1.0; d],
            vec![0.5; d],
        ));
        assert!(matches!(
            bad.into_patch_plan(&input),
            Err(SurgeonError::ConfigMismatch(_))
        ));
    }

    // 2. Valid zero-widening alcove plan across L18.e78 (2-slice BF16), L22.e113 (MXFP8),
    // Modula vocab patch, AND L23 geodesic copy-head anti-tilt (`sink_proj` + `gate_attn`):
    let mut r_l18 = vec![0.0_f32; d];
    r_l18[1] = 8.0;
    let wg_l18: Vec<f32> = (0..(2 * d)).map(|i| if i % d == 1 { 2.5 } else { 0.1 }).collect();
    let wu_l18: Vec<f32> = (0..(2 * d)).map(|i| if i < d { 1.2 } else { -0.8 }).collect();
    let mut wd_l18 = vec![0.0_f32; d * 2];
    for r in 0..d {
        wd_l18[r * 2] = 0.35;
        wd_l18[r * 2 + 1] = -0.15;
    }

    let mut r_l22 = vec![0.0_f32; d];
    r_l22[0] = 9.0;
    let wg_l22: Vec<f32> = (0..d)
        .map(|j| if j == 0 { 2.8 } else { ((j % 5) as f32 - 2.0) * 0.12 })
        .collect();
    let wu_l22: Vec<f32> = (0..d).map(|j| ((j % 7) as f32 - 3.0) * 0.18).collect();
    let wd_l22: Vec<f32> = (0..d).map(|r| ((r % 9) as f32 - 4.0) * 0.22).collect();

    let mut plan = InklingAlcovePatchPlan::new(d);
    plan.expected_moe_intermediate_size = Some(moe_inter);
    plan.alcoves.push(InklingDormantAlcoveSpec::multi_slice(
        LayerIndex::new(18),
        VerifiedQuietAlcove::L18Expert78.expert_index(),
        NonZeroUsize::new(2).unwrap(),
        r_l18,
        -0.025,
        wg_l18.clone(),
        wu_l18.clone(),
        wd_l18.clone(),
    ));
    plan.alcoves
        .push(InklingDormantAlcoveSpec::from_verified_alcove(
            VerifiedQuietAlcove::L22Expert113,
            r_l22,
            -0.025,
            InklingAlcovePayload::SingleSlot {
                w_gate: wg_l22.clone(),
                w_up: wu_l22.clone(),
                w_down: wd_l22.clone(),
            },
        ));
    plan.vocab_patches.push(
        VocabRowPatchSpec::new_modula_projected(
            ExoPatchableTokenId::try_new(200).unwrap(),
            &vec![1.5_f32; d],
            Some(&vec![-0.5_f32; d]),
        )
        .unwrap(),
    );
    let mut l23_patch = L23AttentionGeodesicPatchSpec::default();
    for h in [1usize, 3, 9, 12, 13] {
        l23_patch.sink_proj_rows.insert(h, vec![0.75_f32; d]);
        for c in 0..head_dim {
            l23_patch
                .o_gate_proj_rows
                .insert(h * head_dim + c, vec![-0.5_f32; d]);
        }
    }
    plan.l23_attention_patch = Some(l23_patch);

    let patch_plan = plan.into_patch_plan(&input).unwrap();
    let receipt = apply_checkpoint_patch(&input, &output, &patch_plan).unwrap();

    // Zero-widening invariant across alcoves + vocab + L23 geodesic attention:
    assert_eq!(receipt.tensor_byte_delta, 0);
    assert_eq!(fs::read(output.join("config.json")).unwrap(), cfg_bytes);

    // Check L23 attention shard: `wq_d.weight` (`QK`) is byte-identical (`0.0` QK drift!), untouched
    // head 0 of `attn_sink_proj` is byte-identical, and copy heads {1,3,9,12,13} updated cleanly!
    let attn_bytes = fs::read(output.join("shard-l23-attn.safetensors")).unwrap();
    let attn_st = SafeTensors::deserialize(&attn_bytes).unwrap();
    assert_eq!(
        attn_st
            .tensor("model.llm.layers.23.attn.wq_d.weight")
            .unwrap()
            .data(),
        orig_q_bytes.as_slice()
    );
    let out_sink_t = attn_st
        .tensor("model.llm.layers.23.attn.attn_sink_proj.weight")
        .unwrap();
    assert_eq!(&out_sink_t.data()[0..d * 2], &orig_sink_bytes[0..d * 2]);
    let out_sink_f32 = decode_floats(Dtype::BF16, out_sink_t.data());
    assert_eq!(&out_sink_f32[d..2 * d], vec![0.75_f32; d].as_slice());
    let out_gate_f32 = decode_floats(
        Dtype::BF16,
        attn_st
            .tensor("model.llm.layers.23.attn.gate_attn.weight")
            .unwrap()
            .data(),
    );
    assert_eq!(&out_gate_f32[0..d], vec![0.25_f32; d].as_slice());
    assert_eq!(
        &out_gate_f32[head_dim * d..(head_dim + 1) * d],
        vec![-0.5_f32; d].as_slice()
    );

    // Check BF16 L18: untouched expert 0 byte-identical; expert 78 matches 2-slice analytical oracle!
    let l18_bytes = fs::read(output.join("shard-l18-bf16.safetensors")).unwrap();
    let l18_st = SafeTensors::deserialize(&l18_bytes).unwrap();
    let l18_gu_out = l18_st
        .tensor("model.llm.layers.18.mlp.experts.w13_weight")
        .unwrap();
    let bf16_gu_slice_bytes = 2 * moe_inter * d * 2;
    assert_eq!(
        &l18_gu_out.data()[0..bf16_gu_slice_bytes],
        &bf16_gu_bytes[0..bf16_gu_slice_bytes]
    );
    let l18_gu_concat = ref_deinterleave_dim1(
        &decode_floats(Dtype::BF16, l18_gu_out.data()),
        base_e,
        moe_inter,
        d,
    );
    let l18_dn_f32 = decode_floats(
        Dtype::BF16,
        l18_st.tensor("model.llm.layers.18.mlp.experts.w2_weight").unwrap().data(),
    );
    let mut x_l18 = vec![0.15_f32; d];
    x_l18[1] = 2.0;
    let actual_l18 = ref_eval_expert(
        &x_l18,
        &l18_gu_concat[78 * 2 * moe_inter * d..79 * 2 * moe_inter * d],
        &l18_dn_f32[78 * d * moe_inter..79 * d * moe_inter],
        moe_inter,
        d,
    );
    let mut expected_l18 = vec![0.0_f64; d];
    for s in 0..2 {
        let g: f64 = (0..d).map(|j| f64::from(x_l18[j]) * f64::from(wg_l18[s * d + j])).sum();
        let u: f64 = (0..d).map(|j| f64::from(x_l18[j]) * f64::from(wu_l18[s * d + j])).sum();
        let act = ref_softcapped_swiglu(g, u);
        for r in 0..d {
            expected_l18[r] += act * f64::from(wd_l18[r * 2 + s]);
        }
    }
    let l18_err = expected_l18
        .iter()
        .zip(&actual_l18)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / expected_l18.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!(l18_err < 0.01);

    // Check MXFP8 L22.e113: untouched slices byte-identical; e113 matches MXFP8 forward oracle!
    let mx_bytes = fs::read(output.join("shard-mxfp8.safetensors")).unwrap();
    let mx_st = SafeTensors::deserialize(&mx_bytes).unwrap();
    let l22_gu_t = mx_st.tensor("model.llm.layers.22.mlp.experts.w13_weight").unwrap();
    let l22_sc_t = mx_st.tensor("model.llm.layers.22.mlp.experts.w13_weight_scale").unwrap();
    assert_eq!(
        &l22_gu_t.data()[0..113 * 2 * moe_inter * d],
        &gu_q[0..113 * 2 * moe_inter * d]
    );
    assert_eq!(
        &l22_sc_t.data()[114 * 2 * moe_inter * (d / 32)..],
        &gu_sc[114 * 2 * moe_inter * (d / 32)..]
    );
    let mut x_l22 = vec![0.15_f32; d];
    x_l22[0] = 2.0;
    let top8_l22 = ref_inkling_topk_router(
        &x_l22,
        &decode_floats(
            Dtype::BF16,
            mx_st.tensor("model.llm.layers.22.mlp.gate.weight").unwrap().data(),
        ),
        &decode_floats(
            Dtype::F32,
            mx_st.tensor("model.llm.layers.22.mlp.gate.bias").unwrap().data(),
        ),
        base_e,
        d,
        8,
        8.0,
    );
    assert!(top8_l22.iter().any(|&(idx, _)| idx == 113));

    let l22_gu_concat = ref_deinterleave_dim1(
        &dequantize_mxfp8_1x32(l22_gu_t.data(), l22_sc_t.data()).unwrap(),
        base_e,
        moe_inter,
        d,
    );
    let l22_dn_deq = dequantize_mxfp8_1x32(
        mx_st.tensor("model.llm.layers.22.mlp.experts.w2_weight").unwrap().data(),
        mx_st.tensor("model.llm.layers.22.mlp.experts.w2_weight_scale").unwrap().data(),
    )
    .unwrap();
    let actual_l22 = ref_eval_expert(
        &x_l22,
        &l22_gu_concat[113 * 2 * moe_inter * d..114 * 2 * moe_inter * d],
        &l22_dn_deq[113 * d * moe_inter..114 * d * moe_inter],
        moe_inter,
        d,
    );
    let act22 = ref_softcapped_swiglu(
        (0..d).map(|j| f64::from(x_l22[j]) * f64::from(wg_l22[j])).sum(),
        (0..d).map(|j| f64::from(x_l22[j]) * f64::from(wu_l22[j])).sum(),
    );
    let expected_l22: Vec<f64> = (0..d).map(|r| act22 * f64::from(wd_l22[r])).collect();
    let l22_err = expected_l22
        .iter()
        .zip(&actual_l22)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / expected_l22.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!(l22_err < 0.05);
}

#[test]
fn dormant_alcove_patch_plan_hf_split_2d_fused_separate_and_bare_layers() {
    let (_root, in_a, out_a) = temp_in_out();
    let (d, moe_inter, base_e) = (64usize, 64usize, 16usize);
    let mut rb = vec![-0.05_f32; base_e];
    for (idx, b) in rb.iter_mut().enumerate() {
        if idx != 4 && idx < 10 {
            *b = -0.002;
        }
    }
    SyntheticInklingCheckpointBuilder::new(TestKeyPrefix::BareLayers, d, moe_inter, base_e, false)
        .with_layer(SyntheticLayerDef {
            shard: "model.safetensors".into(),
            layer_idx: 23,
            router_dtype: Dtype::BF16,
            router_w: vec![0.0; base_e * d],
            router_b: rb.clone(),
            use_raw_bias_name: false,
            kind: SyntheticExpertKind::MxFp8SplitFused2D {
                uses_blocks_suffix: true,
                gu_fill_byte: 0x18,
            },
        })
        .build(&in_a);

    let mut plan_a = InklingAlcovePatchPlan::new(d);
    let mut wg = vec![0.0_f32; d];
    wg[0] = 3.0;
    let wu = vec![0.5_f32; d];
    let mut wd = vec![0.0_f32; d];
    wd[2] = 1.25;
    plan_a.alcoves.push(InklingDormantAlcoveSpec::single_slot(
        LayerIndex::new(23),
        ExpertIndex::try_new(4).unwrap(),
        vec![1.0_f32; d],
        -0.020,
        wg.clone(),
        wu.clone(),
        wd,
    ));
    let lowered_a = plan_a.into_patch_plan(&in_a).unwrap();
    let rec_a = apply_checkpoint_patch(&in_a, &out_a, &lowered_a).unwrap();
    assert_eq!(rec_a.tensor_byte_delta, 0);

    let st_a_bytes = fs::read(out_a.join("model.safetensors")).unwrap();
    let st_a = SafeTensors::deserialize(&st_a_bytes).unwrap();
    assert!(st_a
        .tensor("layers.23.mlp.experts.0.gate_up_proj.blocks")
        .unwrap()
        .data()
        .iter()
        .all(|&b| b == 0x18));
    let e4_gu = dequantize_mxfp8_1x32(
        st_a.tensor("layers.23.mlp.experts.4.gate_up_proj.blocks").unwrap().data(),
        st_a.tensor("layers.23.mlp.experts.4.gate_up_proj.scales").unwrap().data(),
    )
    .unwrap();
    let e4_dn = dequantize_mxfp8_1x32(
        st_a.tensor("layers.23.mlp.experts.4.down_proj.blocks").unwrap().data(),
        st_a.tensor("layers.23.mlp.experts.4.down_proj.scales").unwrap().data(),
    )
    .unwrap();
    let mut xp = vec![0.1_f32; d];
    xp[0] = 1.5;
    let out_vec = ref_eval_expert(&xp, &e4_gu, &e4_dn, moe_inter, d);
    let expected_2 = ref_softcapped_swiglu(
        (0..d).map(|j| f64::from(xp[j]) * f64::from(wg[j])).sum(),
        (0..d).map(|j| f64::from(xp[j]) * f64::from(wu[j])).sum(),
    ) * 1.25;
    assert!((out_vec[2] - expected_2).abs() / expected_2.abs() < 0.05);

    // Part B: `HfSplitSeparate2D` (`model.layers.18.mlp.experts.{e}.{gate_proj,up_proj,down_proj}` BF16)
    let (_root_b, in_b, out_b) = temp_in_out();
    let (d_b, inter_b) = (16usize, 8usize);
    SyntheticInklingCheckpointBuilder::new(TestKeyPrefix::HfCausalLm, d_b, inter_b, 12, false)
        .with_vocab("model.safetensors", 32, 32, &[0.1; 32 * 16], &[0.1; 32 * 16])
        .with_layer(SyntheticLayerDef {
            shard: "model.safetensors".into(),
            layer_idx: 18,
            router_dtype: Dtype::BF16,
            router_w: vec![0.0; 12 * d_b],
            router_b: rb[..12].to_vec(),
            use_raw_bias_name: false,
            kind: SyntheticExpertKind::Bf16SplitSeparate2D { val: 0.25 },
        })
        .build(&in_b);

    let mut plan_b = InklingAlcovePatchPlan::new(d_b);
    plan_b.alcoves.push(InklingDormantAlcoveSpec::single_slot(
        LayerIndex::new(18),
        ExpertIndex::try_new(4).unwrap(),
        vec![0.5; d_b],
        -0.025,
        vec![2.0; d_b],
        vec![1.0; d_b],
        vec![0.75; d_b],
    ));
    let lowered_b = plan_b.into_patch_plan(&in_b).unwrap();
    let rec_b = apply_checkpoint_patch(&in_b, &out_b, &lowered_b).unwrap();
    assert_eq!(rec_b.tensor_byte_delta, 0);
    let st_b_bytes = fs::read(out_b.join("model.safetensors")).unwrap();
    let st_b = SafeTensors::deserialize(&st_b_bytes).unwrap();
    let gp4 = decode_floats(
        Dtype::BF16,
        st_b.tensor("model.layers.18.mlp.experts.4.gate_proj").unwrap().data(),
    );
    assert_eq!(&gp4[0..d_b], vec![2.0_f32; d_b].as_slice());
    assert!(gp4[d_b..].iter().all(|&v| v == 0.0));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn streaming_replace_vec_1d_replace_matrix_2d_and_replace_experts_3d_zero_delta_proptest(
        f_tag in 0u8..3,
        vec_len in 2usize..24,
        vec_mask in any::<u16>(),
        mat_rows in 1usize..8,
        mat_cols in 1usize..9,
        exp_e in 2usize..7,
        exp_d1 in 1usize..5,
        exp_d2 in 1usize..5,
        exp_dtype_tag in 0u8..5,
        exp_mask in any::<u8>(),
    ) {
        let (_root, input, output) = temp_in_out();
        let f_dtype = float_dtype(f_tag);
        let f_width = f_dtype.bitsize() / 8;

        // 1D vector with NaN bit patterns on untouched elements to verify verbatim copy:
        let mut base_vec_bytes = Vec::with_capacity(vec_len * f_width);
        let mut values_by_index = BTreeMap::new();
        for i in 0..vec_len {
            let chunk: Vec<u8> = match f_dtype {
                Dtype::BF16 => 0x7fc1_u16.to_le_bytes().to_vec(),
                Dtype::F16 => 0x7e01_u16.to_le_bytes().to_vec(),
                Dtype::F32 => 0x7fc0_0001_u32.to_le_bytes().to_vec(),
                _ => unreachable!(),
            };
            base_vec_bytes.extend_from_slice(&chunk);
            if (vec_mask >> (i % 16)) & 1 == 1 {
                values_by_index.insert(i, -0.5 + (i as f32) * 0.125);
            }
        }

        // 2D matrix raw replacement across BF16/F16/F32/F8_E4M3/U8:
        let exp_dtype = [Dtype::BF16, Dtype::F16, Dtype::F32, Dtype::F8_E4M3, Dtype::U8][usize::from(exp_dtype_tag)];
        let exp_elem = exp_dtype.bitsize() / 8;
        let mat_bytes_in = vec![0x24u8; mat_rows * mat_cols * exp_elem];
        let mat_bytes_rep: Vec<u8> = match exp_dtype {
            Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                encode_floats(exp_dtype, &vec![-1.25_f32; mat_rows * mat_cols])
            }
            Dtype::F8_E4M3 => vec![encode_f8_e4m3fn(1.5); mat_rows * mat_cols],
            Dtype::U8 => (0..(mat_rows * mat_cols)).map(|k| (k % 251) as u8).collect(),
            _ => unreachable!(),
        };

        // 3D experts sparse slice replacement:
        let slice_bytes = exp_d1 * exp_d2 * exp_elem;
        let base_exp_bytes: Vec<u8> = (0..(exp_e * slice_bytes)).map(|k| (k % 113) as u8).collect();
        let mut slices_by_index = BTreeMap::new();
        for e in 0..exp_e {
            if (exp_mask >> (e % 8)) & 1 == 1 {
                let rep_slice: Vec<u8> = match exp_dtype {
                    Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                        encode_floats(exp_dtype, &vec![0.75_f32 + e as f32 * 0.25; exp_d1 * exp_d2])
                    }
                    Dtype::F8_E4M3 => vec![encode_f8_e4m3fn(-2.0); slice_bytes],
                    Dtype::U8 => vec![(127 + e) as u8; slice_bytes],
                    _ => unreachable!(),
                };
                slices_by_index.insert(e, rep_slice);
            }
        }

        write_shard(
            &input,
            "model.safetensors",
            &[
                ("vec1d".into(), f_dtype, vec![vec_len], base_vec_bytes.clone()),
                ("mat2d".into(), exp_dtype, vec![mat_rows, mat_cols], mat_bytes_in),
                ("exp3d".into(), exp_dtype, vec![exp_e, exp_d1, exp_d2], base_exp_bytes.clone()),
            ],
        );

        let mut plan = CheckpointPatchPlan::default();
        plan.insert_edit("vec1d", TensorEdit::ReplaceVec1D { values_by_index: values_by_index.clone() }).unwrap();
        plan.insert_edit(
            "mat2d",
            TensorEdit::ReplaceMatrix2D {
                rows: mat_rows,
                cols: mat_cols,
                data_bytes: mat_bytes_rep.clone(),
            },
        ).unwrap();
        plan.insert_edit("exp3d", TensorEdit::ReplaceExperts3D { slices_by_index: slices_by_index.clone() }).unwrap();

        let receipt = apply_checkpoint_patch(&input, &output, &plan).unwrap();
        prop_assert_eq!(receipt.tensor_byte_delta, 0);

        let out_bytes = fs::read(output.join("model.safetensors")).unwrap();
        let st = SafeTensors::deserialize(&out_bytes).unwrap();

        let out_vec = st.tensor("vec1d").unwrap().data();
        for i in 0..vec_len {
            let actual = &out_vec[i * f_width..(i + 1) * f_width];
            if let Some(&val) = values_by_index.get(&i) {
                let expected_elem = encode_floats(f_dtype, &[val]);
                prop_assert_eq!(actual, expected_elem.as_slice());
            } else {
                prop_assert_eq!(actual, &base_vec_bytes[i * f_width..(i + 1) * f_width]);
            }
        }

        prop_assert_eq!(st.tensor("mat2d").unwrap().data(), mat_bytes_rep.as_slice());

        let out_exp = st.tensor("exp3d").unwrap().data();
        for e in 0..exp_e {
            let actual = &out_exp[e * slice_bytes..(e + 1) * slice_bytes];
            if let Some(rep) = slices_by_index.get(&e) {
                prop_assert_eq!(actual, rep.as_slice());
            } else {
                prop_assert_eq!(actual, &base_exp_bytes[e * slice_bytes..(e + 1) * slice_bytes]);
            }
        }
    }
}
