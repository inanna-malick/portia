use proptest::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use safetensors_surgeon::*;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs};

fn encode(dtype: Dtype, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| match dtype {
            Dtype::F16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
            Dtype::BF16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
            _ => v.to_le_bytes().to_vec(),
        })
        .collect()
}
fn fixture(dir: &std::path::Path, dtype: Dtype, shape: Vec<usize>, bytes: &[u8]) {
    let view = TensorView::new(dtype, shape, bytes).unwrap();
    let metadata = Some(HashMap::from([("origin".into(), "test".into())]));
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize([("w", view)], metadata).unwrap(),
    )
    .unwrap();
}
fn run(dtype: Dtype, r: usize, c: usize, k: usize, mode: usize, raw: Vec<u8>) {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("out");
    fixture(input.path(), dtype, vec![r, c], &raw);
    let k_nz = std::num::NonZeroUsize::new(k).expect("k >= 1");
    let edit = match mode {
        0 => TensorEdit::AddDense2D {
            rows: r,
            cols: c,
            delta_row_major: vec![0.25; r * c],
        },
        1 => TensorEdit::AppendRows2D {
            fill: RowFill::Values {
                added_rows: k_nz,
                data: vec![1.25; k * c],
            },
        },
        2 => TensorEdit::AppendCols2D {
            fill: ColFill::Values {
                added_cols: k_nz,
                data: vec![1.25; r * k],
            },
        },
        3 => TensorEdit::AppendRows2D {
            fill: RowFill::Zeros { added_rows: k_nz },
        },
        _ => TensorEdit::AppendCols2D {
            fill: ColFill::Zeros { added_cols: k_nz },
        },
    };
    let mut plan = CheckpointPatchPlan::default();
    plan.insert_edit("w", edit).unwrap();
    let receipt = apply_checkpoint_patch(input.path(), &output, &plan).unwrap();
    let bytes = fs::read(output.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let t = st.tensor("w").unwrap();
    let width = if dtype == Dtype::F32 { 4 } else { 2 };
    if mode == 0 {
        let vals: Vec<_> = raw
            .chunks_exact(width)
            .map(|b| {
                if dtype == Dtype::F32 {
                    f32::from_le_bytes(b.try_into().unwrap())
                } else if dtype == Dtype::F16 {
                    half::f16::from_le_bytes(b.try_into().unwrap()).to_f32()
                } else {
                    half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32()
                }
            })
            .map(|v| v + 0.25)
            .collect();
        assert_eq!(t.data(), encode(dtype, &vals));
        assert_eq!(receipt.tensor_byte_delta, 0);
    } else if mode == 1 || mode == 3 {
        assert_eq!(&t.data()[..raw.len()], raw);
        assert_eq!(t.shape(), [r + k, c]);
        assert_eq!(
            &t.data()[raw.len()..],
            encode(dtype, &vec![if mode == 1 { 1.25 } else { 0. }; k * c])
        );
    } else {
        assert_eq!(t.shape(), [r, c + k]);
        for row in 0..r {
            let start = row * (c + k) * width;
            assert_eq!(
                &t.data()[start..start + c * width],
                &raw[row * c * width..(row + 1) * c * width]
            );
            assert_eq!(
                &t.data()[start + c * width..start + (c + k) * width],
                encode(dtype, &vec![if mode == 2 { 1.25 } else { 0. }; k])
            );
        }
    }
    assert_eq!(receipt.shards[0].bytes, bytes.len() as u64);
    assert_eq!(
        receipt.shards[0].sha256,
        format!("{:x}", Sha256::digest(&bytes))
    );
    assert_eq!(
        receipt.shards[0].byte_delta,
        receipt.shards[0].bytes as i64 - receipt.shards[0].input_bytes as i64
    );
    assert_eq!(
        SafeTensors::read_metadata(&bytes)
            .unwrap()
            .1
            .metadata()
            .as_ref()
            .unwrap()["origin"],
        "test"
    );
    let output2 = parent.path().join("out2");
    assert_eq!(
        receipt,
        apply_checkpoint_patch(input.path(), &output2, &plan).unwrap()
    );
    assert_eq!(bytes, fs::read(output2.join("model.safetensors")).unwrap());
}
macro_rules! property {($name:ident,$dtype:expr,$mode:expr)=>{proptest!{#![proptest_config(ProptestConfig{cases:256,failure_persistence:None,..ProptestConfig::default()})]
#[test] fn $name(r in 0usize..5,c in 0usize..6,k in 1usize..4,v in -100i16..100){let dtype=$dtype;run(dtype,r,c,k,$mode,encode(dtype,&vec![f32::from(v);r*c]));}}};}
property!(add_f32, Dtype::F32, 0);
property!(add_f16, Dtype::F16, 0);
property!(add_bf16, Dtype::BF16, 0);
property!(rows_f32, Dtype::F32, 1);
property!(rows_f16, Dtype::F16, 1);
property!(rows_bf16, Dtype::BF16, 1);
property!(cols_f32, Dtype::F32, 2);
property!(cols_f16, Dtype::F16, 2);
property!(cols_bf16, Dtype::BF16, 2);
property!(zero_rows_f32, Dtype::F32, 3);
property!(zero_rows_f16, Dtype::F16, 3);
property!(zero_rows_bf16, Dtype::BF16, 3);
property!(zero_cols_f32, Dtype::F32, 4);
property!(zero_cols_f16, Dtype::F16, 4);
property!(zero_cols_bf16, Dtype::BF16, 4);
#[test]
fn exotic_prefixes() {
    for mode in 1..5 {
        run(
            Dtype::BF16,
            1,
            3,
            2,
            mode,
            [0x7fc1u16, 0xff82, 0x8000]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        );
    }
}
#[test]
fn streaming_failure_cleans_stage() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    fixture(
        input.path(),
        Dtype::F16,
        vec![1, 1],
        &encode(Dtype::F16, &[65500.]),
    );
    let mut plan = CheckpointPatchPlan::default();
    plan.insert_edit(
        "w",
        TensorEdit::AddDense2D {
            rows: 1,
            cols: 1,
            delta_row_major: vec![100.],
        },
    )
    .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(input.path(), &parent.path().join("out"), &plan),
        Err(SurgeonError::NonFiniteResult { row: 0, col: 0, .. })
    ));
    assert_eq!(fs::read_dir(parent.path()).unwrap().count(), 0);
}
#[test]
fn wide_rows() {
    for mode in [0, 2] {
        run(
            Dtype::F32,
            2,
            1_500_000,
            1,
            mode,
            encode(Dtype::F32, &vec![1.; 3_000_000]),
        );
    }
}
#[test]
fn rejection_errors_and_destination_coordinates() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("out");
    fixture(
        input.path(),
        Dtype::F16,
        vec![2, 2],
        &encode(Dtype::F16, &[1.; 4]),
    );
    let one = std::num::NonZeroUsize::new(1).unwrap();
    let bad = [
        (
            TensorEdit::AppendRows2D {
                fill: RowFill::Values {
                    added_rows: one,
                    data: vec![0.],
                },
            },
            0,
        ),
        (
            TensorEdit::AppendCols2D {
                fill: ColFill::Values {
                    added_cols: one,
                    data: vec![70000., 0.],
                },
            },
            1,
        ),
        (
            TensorEdit::AppendRows2D {
                fill: RowFill::Values {
                    added_rows: one,
                    data: vec![0., f32::NAN],
                },
            },
            2,
        ),
        (
            TensorEdit::AddDense2D {
                rows: 1,
                cols: 4,
                delta_row_major: vec![0.; 4],
            },
            3,
        ),
        (
            TensorEdit::AppendRows2D {
                fill: RowFill::Zeros {
                    added_rows: std::num::NonZeroUsize::MAX,
                },
            },
            4,
        ),
    ];
    for (edit, case) in bad {
        let mut plan = CheckpointPatchPlan::default();
        plan.insert_edit("w", edit).unwrap();
        let error = apply_checkpoint_patch(input.path(), &output, &plan).unwrap_err();
        match case {
            0 => assert!(matches!(error, SurgeonError::BufferLengthMismatch { .. })),
            1 => assert!(matches!(
                error,
                SurgeonError::NonFiniteResult { row: 0, col: 2, .. }
            )),
            2 => assert!(matches!(
                error,
                SurgeonError::NonFiniteResult { row: 2, col: 1, .. }
            )),
            3 => assert!(matches!(error, SurgeonError::DimensionMismatch { .. })),
            _ => assert!(matches!(error, SurgeonError::SafetensorsFormat { .. })),
        }
        assert_eq!(fs::read_dir(parent.path()).unwrap().count(), 0);
    }
}
#[test]
fn header_declaration_order_and_untouched_integer() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let header=br#"{"z":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"a":{"dtype":"I64","shape":[1],"data_offsets":[4,12]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&2f32.to_le_bytes());
    bytes.extend_from_slice(&(-7i64).to_le_bytes());
    fs::write(input.path().join("model.safetensors"), bytes).unwrap();
    let mut plan = CheckpointPatchPlan::default();
    plan.insert_edit(
        "z",
        TensorEdit::AddDense2D {
            rows: 1,
            cols: 1,
            delta_row_major: vec![1.],
        },
    )
    .unwrap();
    let output = parent.path().join("out");
    apply_checkpoint_patch(input.path(), &output, &plan).unwrap();
    let bytes = fs::read(output.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(st.tensor("a").unwrap().data(), (-7i64).to_le_bytes());
    assert_eq!(st.tensor("z").unwrap().data(), 3f32.to_le_bytes());
}
#[test]
fn finite_and_rank_validation() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("out");
    for (dtype, shape, raw) in [
        (Dtype::I64, vec![1, 1], vec![0; 8]),
        (Dtype::F32, vec![1], vec![0; 4]),
        (Dtype::F32, vec![1, 1, 1], vec![0; 4]),
    ] {
        fixture(input.path(), dtype, shape, &raw);
        let mut p = CheckpointPatchPlan::default();
        p.insert_edit(
            "w",
            TensorEdit::AppendRows2D {
                fill: RowFill::Zeros {
                    added_rows: std::num::NonZeroUsize::new(1).unwrap(),
                },
            },
        )
        .unwrap();
        let e = apply_checkpoint_patch(input.path(), &output, &p).unwrap_err();
        assert!(matches!(
            e,
            SurgeonError::NotMatrix2D { .. } | SurgeonError::UnsupportedDtype { .. }
        ));
    }
    for (original, delta) in [
        (f32::MAX, f32::MAX),
        (f32::INFINITY, 0.),
        (f32::NAN, 0.),
        (0., f32::NAN),
    ] {
        fixture(
            input.path(),
            Dtype::F32,
            vec![1, 1],
            &original.to_le_bytes(),
        );
        let mut p = CheckpointPatchPlan::default();
        p.insert_edit(
            "w",
            TensorEdit::AddDense2D {
                rows: 1,
                cols: 1,
                delta_row_major: vec![delta],
            },
        )
        .unwrap();
        assert!(matches!(
            apply_checkpoint_patch(input.path(), &output, &p),
            Err(SurgeonError::NonFiniteResult { row: 0, col: 0, .. })
        ));
        assert_eq!(fs::read_dir(parent.path()).unwrap().count(), 0);
    }
}
#[test]
fn rounding_ties() {
    for dtype in [Dtype::BF16, Dtype::F16] {
        let values = if dtype == Dtype::BF16 {
            vec![1. + 1. / 256., 1. + 3. / 256., -1. - 1. / 256.]
        } else {
            vec![1. + 1. / 2048., 1. + 3. / 2048., -1. - 1. / 2048.]
        };
        let input = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        fixture(input.path(), dtype, vec![1, 3], &encode(dtype, &[0.; 3]));
        let mut p = CheckpointPatchPlan::default();
        p.insert_edit(
            "w",
            TensorEdit::AddDense2D {
                rows: 1,
                cols: 3,
                delta_row_major: values.clone(),
            },
        )
        .unwrap();
        let out = parent.path().join("out");
        apply_checkpoint_patch(input.path(), &out, &p).unwrap();
        let bytes = fs::read(out.join("model.safetensors")).unwrap();
        assert_eq!(
            SafeTensors::deserialize(&bytes)
                .unwrap()
                .tensor("w")
                .unwrap()
                .data(),
            encode(dtype, &values)
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, failure_persistence: None, ..ProptestConfig::default() })]
    #[test]
    fn prop_replace_cols_2d_preserves_untouched_spans_verbatim(
        r in 1usize..8,
        c in 1usize..9,
        base_vals in prop::collection::vec(-50i16..50, 72),
        col_mask in prop::collection::vec(any::<bool>(), 9),
        new_vals in prop::collection::vec(-80i16..80, 72),
    ) {
        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let input = tempfile::tempdir().unwrap();
            let parent = tempfile::tempdir().unwrap();
            let output = parent.path().join("out");
            let base: Vec<f32> = base_vals[..r * c].iter().map(|&v| f32::from(v) * 0.5).collect();
            let raw = encode(dtype, &base);
            fixture(input.path(), dtype, vec![r, c], &raw);

            let mut cols_by_index = std::collections::BTreeMap::new();
            for (col_idx, &active) in col_mask.iter().take(c).enumerate() {
                if active {
                    let col_vec: Vec<f32> = (0..r)
                        .map(|row| f32::from(new_vals[row * c + col_idx]) * 0.25)
                        .collect();
                    cols_by_index.insert(col_idx, col_vec);
                }
            }

            let mut plan = CheckpointPatchPlan::default();
            plan.insert_edit("w", TensorEdit::ReplaceCols2D { cols_by_index: cols_by_index.clone(), append: None })
                .unwrap();
            let receipt = apply_checkpoint_patch(input.path(), &output, &plan).unwrap();
            prop_assert_eq!(receipt.tensor_byte_delta, 0);

            let out_bytes = fs::read(output.join("model.safetensors")).unwrap();
            let st = SafeTensors::deserialize(&out_bytes).unwrap();
            let t = st.tensor("w").unwrap();
            prop_assert_eq!(t.shape(), [r, c]);

            let width = if dtype == Dtype::F32 { 4 } else { 2 };
            for row in 0..r {
                for col in 0..c {
                    let off = (row * c + col) * width;
                    let actual_elem = &t.data()[off..off + width];
                    if let Some(col_vec) = cols_by_index.get(&col) {
                        let exp_elem = encode(dtype, &[col_vec[row]]);
                        prop_assert_eq!(actual_elem, exp_elem.as_slice());
                    } else {
                        prop_assert_eq!(actual_elem, &raw[off..off + width]);
                    }
                }
            }
        }
    }
}

#[test]
fn replace_cols_2d_rejects_oob_and_buffer_length_mismatch() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    fixture(
        input.path(),
        Dtype::BF16,
        vec![3, 4],
        &encode(Dtype::BF16, &[1.0; 12]),
    );

    let mut plan_oob = CheckpointPatchPlan::default();
    plan_oob
        .insert_edit(
            "w",
            TensorEdit::ReplaceCols2D {
                append: None,
                cols_by_index: std::collections::BTreeMap::from([(4, vec![2.0; 3])]),
            },
        )
        .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(input.path(), &parent.path().join("oob"), &plan_oob),
        Err(SurgeonError::ColIndexOutOfBounds {
            col_index: 4,
            num_cols: 4,
            ..
        })
    ));

    let mut plan_len = CheckpointPatchPlan::default();
    plan_len
        .insert_edit(
            "w",
            TensorEdit::ReplaceCols2D {
                append: None,
                cols_by_index: std::collections::BTreeMap::from([(1, vec![2.0; 2])]),
            },
        )
        .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(input.path(), &parent.path().join("len"), &plan_len),
        Err(SurgeonError::BufferLengthMismatch {
            expected: 3,
            actual: 2,
            ..
        })
    ));
}

#[test]
fn add_projected_dense_2d_annihilates_protected_subspace_and_matches_low_rank() {
    let rows = 4;
    let cols = 6;
    let q_rank = 2;
    // Two orthonormal vectors in R^6:
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let q_rows = vec![
        inv_sqrt2, inv_sqrt2, 0.0, 0.0, 0.0, 0.0, // q0
        0.0, 0.0, 0.6, -0.8, 0.0, 0.0, // q1
    ];
    let left = vec![
        1.5_f32, -0.5, // r0
        -2.0, 1.25, // r1
        0.75, 0.25, // r2
        -1.0, -1.5, // r3
    ];
    let right = vec![
        2.0_f32, 0.5, -1.0, 1.5, 0.25, -0.75, // rank 0
        -0.5_f32, 1.25, 0.75, 0.25, -1.5, 2.0, // rank 1
    ];
    let mut materialized = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            materialized[r * cols + c] =
                left[r * 2] * right[c] + left[r * 2 + 1] * right[cols + c];
        }
    }

    for dtype in [Dtype::F32, Dtype::BF16] {
        let input = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        let base: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.125 - 1.0).collect();
        fixture(input.path(), dtype, vec![rows, cols], &encode(dtype, &base));

        let mut plan_mat = CheckpointPatchPlan::default();
        plan_mat
            .insert_edit(
                "w",
                TensorEdit::AddProjectedDense2D {
                    rows,
                    cols,
                    source: DenseDeltaSource2D::MaterializedRowMajor(materialized.clone()),
                    protected_input_basis_rows: q_rows.clone(),
                    q_rank,
                },
            )
            .unwrap();
        let out_mat = parent.path().join("out_mat");
        apply_checkpoint_patch(input.path(), &out_mat, &plan_mat).unwrap();

        let mut plan_lr = CheckpointPatchPlan::default();
        plan_lr
            .insert_edit(
                "w",
                TensorEdit::AddProjectedDense2D {
                    rows,
                    cols,
                    source: DenseDeltaSource2D::LowRankFactors {
                        rank: std::num::NonZeroUsize::new(2).unwrap(),
                        left_rows_by_rank: left.clone(),
                        right_rank_by_cols: right.clone(),
                    },
                    protected_input_basis_rows: q_rows.clone(),
                    q_rank,
                },
            )
            .unwrap();
        let out_lr = parent.path().join("out_lr");
        apply_checkpoint_patch(input.path(), &out_lr, &plan_lr).unwrap();

        assert_eq!(
            fs::read(out_mat.join("model.safetensors")).unwrap(),
            fs::read(out_lr.join("model.safetensors")).unwrap()
        );

        let leak = compute_post_quant_input_subspace_leak_frob(
            input.path(),
            &out_mat,
            "w",
            &q_rows,
            q_rank,
        )
        .unwrap();
        if dtype == Dtype::F32 {
            assert!(leak < 1e-6, "expected ~0 F32 leak, got {leak}");
        } else {
            assert!(leak < 0.08, "expected bounded BF16 rounding leak, got {leak}");
        }
    }

    // Non-orthonormal basis fails closed before writing output:
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    fixture(
        input.path(),
        Dtype::F32,
        vec![rows, cols],
        &encode(Dtype::F32, &[0.0; 24]),
    );
    let mut bad_plan = CheckpointPatchPlan::default();
    bad_plan
        .insert_edit(
            "w",
            TensorEdit::AddProjectedDense2D {
                rows,
                cols,
                source: DenseDeltaSource2D::MaterializedRowMajor(materialized),
                protected_input_basis_rows: vec![1.0; q_rank * cols],
                q_rank,
            },
        )
        .unwrap();
    assert!(matches!(
        apply_checkpoint_patch(input.path(), &parent.path().join("bad"), &bad_plan),
        Err(SurgeonError::InvalidSubspaceBasis { .. })
    ));
}

#[test]
fn native_mlp_slot_replace_and_zero_widen_identity_plans_round_trip() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    let hidden = 4;
    let inter = 6;
    let gate_raw = encode(Dtype::BF16, &[1.0; 24]);
    let up_raw = encode(Dtype::BF16, &[2.0; 24]);
    let down_raw = encode(Dtype::BF16, &[0.5; 24]);
    let tensors = [
        (
            "model.layers.0.mlp.gate_proj.weight",
            TensorView::new(Dtype::BF16, vec![inter, hidden], &gate_raw).unwrap(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            TensorView::new(Dtype::BF16, vec![inter, hidden], &up_raw).unwrap(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            TensorView::new(Dtype::BF16, vec![hidden, inter], &down_raw).unwrap(),
        ),
    ];
    fs::write(
        input.path().join("model.safetensors"),
        safetensors::serialize(tensors, None).unwrap(),
    )
    .unwrap();
    fs::write(
        input.path().join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 1
        }))
        .unwrap(),
    )
    .unwrap();

    // 1. Native slot replacement keeps byte_delta == 0 and config intermediate_size unchanged:
    let native_plan = NativeMlpSlotReplacePlan {
        layer_prefix: "model.layers".into(),
        num_layers: 1,
        hidden_size: hidden,
        base_intermediate_size: inter,
        target_layers: vec![LayerNativeMlpReplaceSpec {
            layer_index: 0,
            slot_indices: vec![1, 4],
            gate_rows: vec![-8.0; 2 * hidden],
            up_rows: vec![0.25; 2 * hidden],
            down_cols: vec![0.75; hidden * 2],
        }],
        output_strategy: OutputStrategy::CopyUnmodifiedShards,
    }
    .into_patch_plan()
    .unwrap();
    let out_native = parent.path().join("out_native");
    let native_rec = apply_checkpoint_patch(input.path(), &out_native, &native_plan).unwrap();
    assert_eq!(native_rec.tensor_byte_delta, 0);
    let (_, down_mat) =
        read_checkpoint_tensor_f64(&out_native, &["model.layers.0.mlp.down_proj.weight"]).unwrap();
    for r in 0..hidden {
        assert_eq!(down_mat[r * inter], 0.5);
        assert_eq!(down_mat[r * inter + 1], 0.75);
        assert_eq!(down_mat[r * inter + 4], 0.75);
        assert_eq!(down_mat[r * inter + 5], 0.5);
    }

    // 2. Zero-widen identity (+64 slots) updates config intermediate_size and appends exact zeros:
    let zero_widen = MlpWidenPlan::zero_widen_identity(
        "model.layers",
        1,
        hidden,
        inter,
        std::num::NonZeroUsize::new(64).unwrap(),
        OutputStrategy::CopyUnmodifiedShards,
    )
    .into_patch_plan()
    .unwrap();
    let out_zw = parent.path().join("out_zw");
    apply_checkpoint_patch(input.path(), &out_zw, &zero_widen).unwrap();
    let cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(out_zw.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["intermediate_size"].as_u64(), Some((inter + 64) as u64));
    let (_, gate_zw) =
        read_checkpoint_tensor_f64(&out_zw, &["model.layers.0.mlp.gate_proj.weight"]).unwrap();
    assert_eq!(gate_zw.len(), (inter + 64) * hidden);
    assert!(gate_zw[inter * hidden..].iter().all(|&v| v == 0.0));
}

#[test]
fn staged_no_clobber_publication_verifies_open_fds_and_prevents_overwrite() {
    let input = tempfile::tempdir().unwrap();
    let parent = tempfile::tempdir().unwrap();
    fixture(
        input.path(),
        Dtype::BF16,
        vec![2, 2],
        &encode(Dtype::BF16, &[1.0, 2.0, 3.0, 4.0]),
    );
    fs::write(
        input.path().join("config.json"),
        br#"{"model_type":"qwen3","intermediate_size":2}"#,
    )
    .unwrap();

    let mut plan = CheckpointPatchPlan::default();
    plan.insert_edit(
        "w",
        TensorEdit::AddDense2D {
            rows: 2,
            cols: 2,
            delta_row_major: vec![0.5; 4],
        },
    )
    .unwrap();

    // Pre-existing empty directory is rejected by strict no-clobber staging:
    let existing_empty = parent.path().join("existing_empty");
    fs::create_dir(&existing_empty).unwrap();
    assert!(matches!(
        stage_checkpoint_patch_no_clobber(input.path(), &existing_empty, &plan),
        Err(SurgeonError::DestinationAlreadyExists { .. })
    ));

    // Staged corruption is caught by open-FD verification before publication, and drop cleans up:
    let target_corrupt = parent.path().join("target_corrupt");
    {
        let staged = stage_checkpoint_patch_no_clobber(input.path(), &target_corrupt, &plan).unwrap();
        staged.verify_open_fds_and_reload_headers().unwrap();
        let shard_path = staged.stage_dir().join("model.safetensors");
        let mut bytes = fs::read(&shard_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&shard_path, bytes).unwrap();
        assert!(matches!(
            staged.verify_open_fds_and_reload_headers(),
            Err(SurgeonError::OpenFdVerificationFailed { .. })
        ));
    }
    assert!(!target_corrupt.exists());
    assert_eq!(
        fs::read_dir(parent.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".safetensors-surgeon-stage-"))
            .count(),
        0
    );

    // Concurrent publisher creating destination after staging fails closed on publish_no_clobber:
    let target_race = parent.path().join("target_race");
    let staged_race = stage_checkpoint_patch_no_clobber(input.path(), &target_race, &plan).unwrap();
    staged_race.verify_open_fds_and_reload_headers().unwrap();
    fs::create_dir(&target_race).unwrap();
    fs::write(target_race.join("winner.txt"), b"keep").unwrap();
    assert!(matches!(
        staged_race.publish_no_clobber(),
        Err(SurgeonError::DestinationAlreadyExists { .. })
    ));
    assert_eq!(
        fs::read(target_race.join("winner.txt")).unwrap(),
        b"keep"
    );

    // Clean end-to-end staged publication with extra receipt JSON written inside stage_dir:
    let target_ok = parent.path().join("target_ok");
    let staged_ok = stage_checkpoint_patch_no_clobber(input.path(), &target_ok, &plan).unwrap();
    fs::write(
        staged_ok.stage_dir().join("portia_export_receipt.json"),
        br#"{"schema_version":"1.0"}"#,
    )
    .unwrap();
    staged_ok.verify_open_fds_and_reload_headers().unwrap();
    let published = staged_ok.publish_no_clobber().unwrap();
    assert_eq!(published.tensors_modified, 1);
    assert!(target_ok.join("portia_export_receipt.json").exists());
}
