use super::lock::inproc_d1_lock_table_total_entries;
use super::parquet_io::{build_anchors_record_batch, write_parquet_batch_atomic};
use super::states_io::write_states_safetensors_atomic;
use super::*;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ExoAnchorKind, ParquetSafetensorsBundlePaths,
    ProcessExitState, RepoSlug, RouteScoreDomain, TrajectoryRole, WorkspaceMutationState,
};
use portia_core::{AnchorId, AnchorParent, ExoRoleStance, ExpertIndex, LayerIndex};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn d1_bundle_write_upsert_k_div_remap_backfill_and_zero_float_vec_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bdir = tmp.path().join("bundle");
    let d = 16usize;

    // 1. [witness M-3] Appending new turns without `states` fails closed (`0` BF16 zero-padding):
    let mut init_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("ep-1".into()),
                task_id: Some("repo__task-1".into()),
                repo_slug: Some("org/repo".into()),
                trajectory_role: Some("primary".into()),
                arm: Some("stock".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                role_stance: Some("coordinator".into()),
                turn_seq: Some(0),
                anchor_kind: Some("turn_open_think".into()),
                tok_idx: Some(4),
                channel: Some("rg".into()),
                bounced: Some(false),
                kv_tokens: Some(64),
                route_score_domain: Some("post_sigmoid_128".into()),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                run_id: Some("ep-1".into()),
                task_id: Some("repo__task-1".into()),
                repo_slug: Some("org/repo".into()),
                trajectory_role: Some("primary".into()),
                arm: Some("patch".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                role_stance: Some("implementer".into()),
                turn_seq: Some(1),
                anchor_kind: Some("post_probe_turn".into()),
                tok_idx: Some(18),
                channel: Some("edit".into()),
                mutated: Some(true),
                bounced: Some(false),
                kv_tokens: Some(128),
                v41_whitened_max_lag4_cos: Some(0.42),
                route_score_domain: Some("exo_isa_13".into()),
                ..D1IncomingAnchor::default()
            },
        ],
        expert_fires: vec![D1IncomingExpertFire {
            anchor_id: 1,
            visit_idx: VisitStepIndex::new(47),
            layer: LayerIndex::new(23),
            top8_ids: vec![
                ExpertIndex::try_from(4).expect("valid expert ID"),
                ExpertIndex::try_from(39).expect("valid expert ID"),
            ],
            top8_weights: vec![5.0, 3.0],
        }],
        attn_spans: vec![D1IncomingAttnSpan {
            anchor_id: 1,
            visit_idx: VisitStepIndex::new(47),
            head_id: 0,
            span_kind: "goal_clause_0".into(),
            attn_mass: 0.625,
        }],
        site_visits: Some(vec![41, 47]),
        hidden_size: d,
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    assert!(
        append_or_upsert_d1_bundle(&bdir, &init_req).is_err(),
        "appending new anchors without states must fail closed"
    );

    let init_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.1 + 1.0).collect();
    let init_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.1 + 1.0)).collect();
    init_req.states = Some(
        D1StatesTensors::from_f32_slices(vec![41, 47], 2, d, &init_mlp, &init_res, None)
            .expect("init states"),
    );

    let paths = append_or_upsert_d1_bundle(&bdir, &init_req).expect("initial write");
    assert!(paths.anchors_parquet.is_file());
    assert!(paths.states_safetensors.is_file());

    // [R-8 & R2-15] Verify generational seal (`current` symlink + concrete pinned `generations/gen_<uuid>`
    // resolution without `/current/` + `generation_manifest.json` SHA-256 verification + hardlink parity):
    let cur_link = bdir.join("current");
    assert!(
        std::fs::symlink_metadata(&cur_link)
            .expect("current symlink")
            .file_type()
            .is_symlink()
    );
    let resolved = resolve_d1_bundle_read_paths(&bdir);
    for p in [
        &resolved.anchors_parquet,
        &resolved.expert_fires_parquet,
        &resolved.attn_spans_parquet,
        &resolved.states_safetensors,
    ] {
        assert!(
            !p.components().any(|c| c.as_os_str() == "current"),
            "pinned read path must never contain `/current/`: {}",
            p.display()
        );
    }
    let canon_gen1 = std::fs::canonicalize(&cur_link).expect("canonicalize current");
    assert_eq!(resolved.anchors_parquet.parent(), Some(canon_gen1.as_path()));
    let manifest =
        verify_d1_generation_manifest(&canon_gen1, Some(2)).expect("verify generation manifest");
    assert_eq!(manifest.n_anchors, 2);
    assert_eq!(manifest.files.len(), 4);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        assert_eq!(
            std::fs::metadata(&paths.anchors_parquet).unwrap().ino(),
            std::fs::metadata(&resolved.anchors_parquet).unwrap().ino()
        );
    }

    // 2. [control M-3] Pure metadata upsert onto existing turn 1 with `states: None` succeeds,
    //    whereas appending new `k_div_pre_cursor` / `k_div` rows with `states: None` fails closed:
    let pure_upsert_req = D1AppendBundleRequest {
        anchors: vec![D1IncomingAnchor {
            requested_anchor_id: Some(1),
            run_id: Some("ep-1".into()),
            task_id: Some("repo__task-1".into()),
            arm: Some("patch".into()),
            actor_id: Some("root".into()),
            turn_seq: Some(1),
            anchor_kind: Some("post_probe_digest".into()),
            phenomenon_tag: Some("mech:copy_head".into()),
            ..D1IncomingAnchor::default()
        }],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(&bdir, &pure_upsert_req).expect("pure metadata upsert");

    let mut vault_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                run_id: Some("ep-1".into()),
                task_id: Some("repo__task-1".into()),
                arm: Some("patch".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("post_probe_digest".into()),
                phenomenon_tag: Some("mech:copy_head_v2".into()),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                parent_anchor_id: Some(1),
                run_id: Some("ep-1".into()),
                task_id: Some("repo__task-1".into()),
                repo_slug: Some("org/repo".into()),
                trajectory_role: Some("cf_sibling:0".into()),
                arm: Some("patch".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                channel: Some("edit".into()),
                h0_pass: Some(true),
                emitted_token_id: Some(101),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                parent_anchor_id: Some(1),
                run_id: Some("ep-1".into()),
                task_id: Some("repo__task-1".into()),
                repo_slug: Some("org/repo".into()),
                trajectory_role: Some("cf_baseline".into()),
                arm: Some("patch".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                channel: Some("bash".into()),
                h0_pass: Some(false),
                emitted_token_id: Some(202),
                ..D1IncomingAnchor::default()
            },
        ],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    assert!(
        append_or_upsert_d1_bundle(&bdir, &vault_req).is_err(),
        "appending k_div siblings without states must fail closed"
    );

    let vault_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.2 + 5.0).collect();
    let vault_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.2 + 5.0)).collect();
    vault_req.states = Some(
        D1StatesTensors::from_f32_slices(vec![41, 47], 2, d, &vault_mlp, &vault_res, None)
            .expect("vault states"),
    );
    append_or_upsert_d1_bundle(&bdir, &vault_req).expect("upsert + k_div append with states");

    let report = validate_d1_bundle_dir(&bdir).expect("validate_d1_bundle_dir");
    assert_eq!(report.n_anchors, 4);
    assert!(report.manifest.is_some());

    let (loaded, states) = load_hydrated_d1_bundle(&bdir).expect("load_hydrated_d1_bundle");
    assert_eq!(loaded.len(), 4);
    assert_eq!(states.n_anchors, 4);
    assert_eq!(states.site_visits, vec![41, 47]);
    assert_eq!(states.hidden_size, d);
    assert_eq!(loaded[0].arm, D1ExperimentArm::Stock);
    assert_eq!(
        loaded[0].repo_slug,
        Some(RepoSlug::try_new("org/repo").unwrap())
    );
    assert_eq!(loaded[0].trajectory_role, TrajectoryRole::PrimaryEpisode);
    assert_eq!(
        loaded[0].route_score_domain,
        Some(RouteScoreDomain::PostSigmoid128)
    );
    assert_eq!(
        loaded[1].anchor_kind,
        D1AnchorKind::Hinge(ExoAnchorKind::PostProbeDigest)
    );
    assert_eq!(
        loaded[1].route_score_domain,
        Some(RouteScoreDomain::Exo13)
    );
    assert_eq!(loaded[1].process_exit, ProcessExitState::NotSubprocess);
    assert_eq!(loaded[1].exit_code(), None);
    assert_eq!(loaded[1].tree_mutation, WorkspaceMutationState::Mutated);
    assert_eq!(loaded[1].mutated(), Some(true));
    assert_eq!(loaded[1].episode_verdict, EpisodeH0Verdict::Pending);
    assert_eq!(loaded[1].effective_h0_pass(), None);
    assert_eq!(
        loaded[1].phenomenon_tag.as_deref(),
        Some("mech:copy_head_v2")
    );
    assert_eq!(loaded[2].anchor_kind, D1AnchorKind::KDiv);
    assert_eq!(
        loaded[2].trajectory_role,
        TrajectoryRole::CounterfactualSibling { sibling_idx: 0 }
    );
    assert_eq!(
        loaded[2].parent_anchor_id,
        AnchorParent::ChildOf(AnchorId::new(1))
    );
    assert_eq!(loaded[3].anchor_kind, D1AnchorKind::KDiv);
    assert_eq!(
        loaded[3].trajectory_role,
        TrajectoryRole::CounterfactualBaseline
    );
    assert_eq!(
        loaded[3].parent_anchor_id,
        AnchorParent::ChildOf(AnchorId::new(1))
    );

    let ef = read_d1_expert_fires_parquet(&paths.expert_fires_parquet).expect("read ef");
    assert_eq!(ef.len(), 1);
    assert_eq!(
        ef[0].top8_ids,
        vec![
            ExpertIndex::try_from(4).expect("e4"),
            ExpertIndex::try_from(39).expect("e39")
        ]
    );
    assert_eq!(ef[0].top8_weights, vec![5.0, 3.0]);

    // Verify raw Parquet FixedSizeList(8) right-padding with 255 on disk:
    let raw_ef_file = File::open(&paths.expert_fires_parquet).expect("open raw ef");
    let mut raw_ef_reader = ParquetRecordBatchReaderBuilder::try_new(raw_ef_file)
        .expect("reader builder")
        .build()
        .expect("reader");
    let raw_ef_batch = raw_ef_reader.next().expect("batch").expect("ok");
    let raw_ids_col = raw_ef_batch
        .column_by_name("top8_ids")
        .expect("col")
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .expect("list");
    let raw_ids_u8 = raw_ids_col
        .value(0)
        .as_any()
        .downcast_ref::<UInt8Array>()
        .expect("u8")
        .values()
        .to_vec();
    assert_eq!(raw_ids_u8, vec![4, 39, 255, 255, 255, 255, 255, 255]);

    // 3. [M-3] Backfill `h0_pass` updates ONLY `TrajectoryRole::PrimaryEpisode` rows (`0` and `1`),
    //    preserving counterfactual sibling (`2`) and baseline (`3`) verdicts intact!
    let updated = backfill_d1_h0_pass_parquet(&bdir, Some("repo__task-1"), Some("ep-1"), true)
        .expect("backfill");
    assert_eq!(updated, 2);
    let after_bf = read_d1_anchors_parquet(&resolve_d1_bundle_read_paths(&bdir).anchors_parquet)
        .expect("re-read");
    assert_eq!(after_bf[0].effective_h0_pass(), Some(true));
    assert_eq!(after_bf[1].effective_h0_pass(), Some(true));
    assert_eq!(after_bf[2].effective_h0_pass(), Some(true));
    assert_eq!(
        after_bf[3].effective_h0_pass(),
        Some(false),
        "cf_baseline h0_pass=false must not be clobbered by primary episode backfill"
    );

    // 4. [M-2] Legacy 26-column `anchors.parquet` (missing `repo_slug` & `trajectory_role`) reads cleanly:
    let full_batch = build_anchors_record_batch(&after_bf[..1]).expect("batch28");
    let legacy26_fields: Vec<Arc<Field>> = full_batch
        .schema()
        .fields()
        .iter()
        .take(26)
        .cloned()
        .collect();
    let legacy26_cols: Vec<ArrayRef> = full_batch.columns()[..26].to_vec();
    let legacy26_batch =
        RecordBatch::try_new(Arc::new(Schema::new(legacy26_fields)), legacy26_cols)
            .expect("legacy26 batch");
    let legacy26_path = tmp.path().join("legacy26_anchors.parquet");
    write_parquet_batch_atomic(&legacy26_batch, &legacy26_path).expect("write legacy26");
    let legacy_loaded = read_d1_anchors_parquet(&legacy26_path).expect("read legacy26");
    assert_eq!(legacy_loaded.len(), 1);
    assert_eq!(legacy_loaded[0].repo_slug, None);
    assert_eq!(legacy_loaded[0].trajectory_role, TrajectoryRole::PrimaryEpisode);

    // 5. Forbidden float-vector column must fail closed:
    let bad_schema = Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new(
            "hidden_vec",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            true,
        ),
    ]);
    assert!(validate_zero_float_vector_columns(&bad_schema, "anchors.parquet", false).is_err());
}

#[test]
fn d1_strict_arm_parsing_rejects_unpatched_while_accepting_canonical_arms() {
    for (raw, expected) in [
        ("stock", D1ExperimentArm::Stock),
        ("sham", D1ExperimentArm::Sham),
        ("patch", D1ExperimentArm::Patch),
        ("exomonad", D1ExperimentArm::ExoMonad),
    ] {
        assert_eq!(normalize_d1_arm_name(raw).expect(raw), expected);
        let json_val = serde_json::json!({
            "anchor_id": 0,
            "run_id": "r1",
            "task_id": "t1",
            "arm": raw,
            "habitat": "swe",
            "actor_id": "root",
            "role_stance": "implementer",
            "turn_seq": 0,
            "anchor_kind": "cot_end_handoff",
            "tok_idx": 0,
            "channel": "edit",
            "mutated": true
        });
        let rec: D1AnchorRecord = serde_json::from_value(json_val).expect("deserialize arm");
        assert_eq!(rec.arm, expected);
        assert_eq!(rec.process_exit, ProcessExitState::NotSubprocess);
        assert_eq!(rec.exit_code(), None);
        assert_eq!(rec.tree_mutation, WorkspaceMutationState::Mutated);
        assert_eq!(rec.mutated(), Some(true));
        let round_tripped: D1AnchorRecord =
            serde_json::from_str(&serde_json::to_string(&rec).expect("ser")).expect("de");
        assert_eq!(round_tripped, rec);
    }

    for bad_arm in ["unpatched", "unpatched_stock", "base", "none", ""] {
        assert!(
            normalize_d1_arm_name(bad_arm).is_err(),
            "expected {bad_arm:?} to be rejected"
        );
        let bad_json = serde_json::json!({
            "anchor_id": 0,
            "run_id": "r1",
            "task_id": "t1",
            "arm": bad_arm
        });
        assert!(serde_json::from_value::<D1AnchorRecord>(bad_json).is_err());

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = D1AppendBundleRequest {
            anchors: vec![D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("r1".into()),
                task_id: Some("t1".into()),
                arm: Some(bad_arm.to_owned()),
                ..D1IncomingAnchor::default()
            }],
            site_visits: Some(vec![47]),
            hidden_size: 8,
            ..D1AppendBundleRequest::default()
        };
        assert!(matches!(
            append_or_upsert_d1_bundle(&tmp.path().join("b"), &req),
            Err(InklingCompilerError::InvalidSpec {
                context: "normalize_d1_arm_name",
                ..
            })
        ));
    }
}

#[test]
fn d1_incoming_anchor_try_from_and_expert_fire_parquet_json_fail_closed_guards() {
    let ok_rec = D1AnchorRecord {
        turn_seq: 7,
        process_exit: ProcessExitState::NotSubprocess,
        tree_mutation: WorkspaceMutationState::Mutated,
        episode_verdict: EpisodeH0Verdict::Passed,
        ..D1AnchorRecord::default()
    };
    let incoming = D1IncomingAnchor::try_from(&ok_rec).expect("valid TryFrom");
    assert_eq!(incoming.turn_seq, Some(7));
    assert_eq!(incoming.exit_code, None);
    assert_eq!(incoming.mutated, Some(true));
    assert_eq!(incoming.h0_pass, Some(true));

    let overflow_rec = D1AnchorRecord {
        turn_seq: u32::MAX,
        ..D1AnchorRecord::default()
    };
    assert!(D1IncomingAnchor::try_from(&overflow_rec).is_err());

    let padded_ef: D1ExpertFireRecord = serde_json::from_value(serde_json::json!({
        "anchor_id": 0,
        "visit_idx": 47,
        "layer": 23,
        "top8_ids": [4, 39, 255, 255, 255, 255, 255, 255],
        "top8_weights": [5.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }))
    .expect("padded expert fire");
    assert_eq!(
        padded_ef.top8_ids,
        vec![
            ExpertIndex::try_from(4).unwrap(),
            ExpertIndex::try_from(39).unwrap()
        ]
    );
    assert_eq!(padded_ef.top8_weights, vec![5.0, 3.0]);

    for bad_ef_json in [
        serde_json::json!({
            "anchor_id": 0, "visit_idx": 47, "layer": 23,
            "top8_ids": [128, 255, 255, 255, 255, 255, 255, 255],
            "top8_weights": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }),
        serde_json::json!({
            "anchor_id": 0, "visit_idx": 48, "layer": 23,
            "top8_ids": [4], "top8_weights": [1.0]
        }),
        serde_json::json!({
            "anchor_id": 0, "visit_idx": 47, "layer": 24,
            "top8_ids": [4], "top8_weights": [1.0]
        }),
    ] {
        assert!(serde_json::from_value::<D1ExpertFireRecord>(bad_ef_json).is_err());
    }

    let tmp = tempfile::tempdir().expect("tempdir");

    let bad_w_path = tmp.path().join("bad_width.parquet");
    let schema_w4 = Arc::new(Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new("visit_idx", DataType::UInt8, false),
        Field::new("layer", DataType::UInt8, false),
        Field::new(
            "top8_ids",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), 4),
            false,
        ),
        Field::new(
            "top8_weights",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
            false,
        ),
    ]));
    let batch_w4 = RecordBatch::try_new(
        schema_w4,
        vec![
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(UInt8Array::from(vec![47])),
            Arc::new(UInt8Array::from(vec![23])),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    4,
                    Arc::new(UInt8Array::from(vec![4, 255, 255, 255])),
                    None,
                )
                .unwrap(),
            ),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    4,
                    Arc::new(Float32Array::from(vec![1.0, 0.0, 0.0, 0.0])),
                    None,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    write_parquet_batch_atomic(&batch_w4, &bad_w_path).unwrap();
    assert!(read_d1_expert_fires_parquet(&bad_w_path).is_err());

    let null_vis_path = tmp.path().join("null_vis.parquet");
    let schema_null = Arc::new(Schema::new(vec![
        Field::new("anchor_id", DataType::Int64, false),
        Field::new("visit_idx", DataType::UInt8, true),
        Field::new("layer", DataType::UInt8, false),
        Field::new(
            "top8_ids",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, false)), 8),
            false,
        ),
        Field::new(
            "top8_weights",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 8),
            false,
        ),
    ]));
    let batch_null = RecordBatch::try_new(
        schema_null,
        vec![
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(UInt8Array::from(vec![None])),
            Arc::new(UInt8Array::from(vec![23])),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    8,
                    Arc::new(UInt8Array::from(vec![4, 255, 255, 255, 255, 255, 255, 255])),
                    None,
                )
                .unwrap(),
            ),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    8,
                    Arc::new(Float32Array::from(vec![
                        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    ])),
                    None,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    write_parquet_batch_atomic(&batch_null, &null_vis_path).unwrap();
    assert!(read_d1_expert_fires_parquet(&null_vis_path).is_err());

    let nan_path = tmp.path().join("nan_weight.parquet");
    let batch_nan = RecordBatch::try_new(
        d1_expert_fires_arrow_schema(),
        vec![
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(UInt8Array::from(vec![47])),
            Arc::new(UInt8Array::from(vec![23])),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    8,
                    Arc::new(UInt8Array::from(vec![4, 255, 255, 255, 255, 255, 255, 255])),
                    None,
                )
                .unwrap(),
            ),
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    8,
                    Arc::new(Float32Array::from(vec![
                        f32::NAN,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ])),
                    None,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    write_parquet_batch_atomic(&batch_nan, &nan_path).unwrap();
    assert!(read_d1_expert_fires_parquet(&nan_path).is_err());
}

#[test]
fn d1_append_or_upsert_preserves_prepopulated_states_safetensors_across_first_and_next_episodes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bdir = tmp.path().join("gym_stream_bundle");
    let paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&bdir);
    std::fs::create_dir_all(&bdir).expect("mkdir");

    let site_visits = vec![41_i16, 47_i16];
    let d = 8usize;
    let ep1_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let ep1_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -((i as f32) * 0.5 + 0.5)).collect();
    let ep1_hf: Vec<f32> = (0..(2 * d)).map(|i| (i as f32) * 0.125 + 2.0).collect();
    let pre_states_ep1 =
        D1StatesTensors::from_f32_slices(site_visits.clone(), 2, d, &ep1_mlp, &ep1_res, Some(&ep1_hf))
            .expect("pre_states_ep1");
    write_states_safetensors_atomic(&pre_states_ep1, &paths.states_safetensors)
        .expect("write pre-populated states.safetensors");
    assert!(!paths.anchors_parquet.exists());

    let ep1_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("ep-stream-1".into()),
                task_id: Some("repo__task-1".into()),
                arm: Some("stock".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(0),
                anchor_kind: Some("cot_end_handoff".into()),
                channel: Some("rg".into()),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                run_id: Some("ep-stream-1".into()),
                task_id: Some("repo__task-1".into()),
                arm: Some("stock".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("cot_end_handoff".into()),
                channel: Some("edit".into()),
                mutated: Some(true),
                ..D1IncomingAnchor::default()
            },
        ],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };

    append_or_upsert_d1_bundle(&bdir, &ep1_req)
        .expect("first anchors.parquet write over pre-populated states.safetensors");

    let (loaded_ep1, hydrated_ep1) = load_hydrated_d1_bundle(&bdir).expect("load ep1");
    assert_eq!(loaded_ep1.len(), 2);
    assert_eq!(hydrated_ep1.n_anchors, 2);
    let disk_st_ep1 = read_d1_states_safetensors(&paths.states_safetensors).expect("read st1");
    assert_eq!(disk_st_ep1.mlp_in_bf16, pre_states_ep1.mlp_in_bf16);
    assert_eq!(disk_st_ep1.resid_post_bf16, pre_states_ep1.resid_post_bf16);
    assert_eq!(disk_st_ep1.h_final_bf16, pre_states_ep1.h_final_bf16);
    assert!(!disk_st_ep1.extra_metadata.contains_key("state_provenance"));

    let mut ep2_mlp = ep1_mlp.clone();
    ep2_mlp.extend((0..(2 * d)).map(|i| (i as f32) + 10.0));
    let mut ep2_res = ep1_res.clone();
    ep2_res.extend((0..(2 * d)).map(|i| -((i as f32) + 20.0)));
    let mut ep2_hf = ep1_hf.clone();
    ep2_hf.extend((0..d).map(|i| (i as f32) + 30.0));
    let pre_states_ep2 =
        D1StatesTensors::from_f32_slices(site_visits.clone(), 3, d, &ep2_mlp, &ep2_res, Some(&ep2_hf))
            .expect("pre_states_ep2");
    write_states_safetensors_atomic(&pre_states_ep2, &paths.states_safetensors)
        .expect("write 3-row states.safetensors");

    let ep2_req = D1AppendBundleRequest {
        anchors: vec![D1IncomingAnchor {
            requested_anchor_id: Some(2),
            run_id: Some("ep-stream-2".into()),
            task_id: Some("repo__task-2".into()),
            arm: Some("patch".into()),
            actor_id: Some("root".into()),
            turn_seq: Some(0),
            anchor_kind: Some("cot_end_handoff".into()),
            channel: Some("bash".into()),
            exit_code: Some(0),
            mutated: Some(false),
            ..D1IncomingAnchor::default()
        }],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };

    append_or_upsert_d1_bundle(&bdir, &ep2_req)
        .expect("second episode flush over pre-populated states.safetensors");

    let (loaded_ep2, hydrated_ep2) = load_hydrated_d1_bundle(&bdir).expect("load ep2");
    assert_eq!(loaded_ep2.len(), 3);
    assert_eq!(hydrated_ep2.n_anchors, 3);
    let disk_st_ep2 = read_d1_states_safetensors(&paths.states_safetensors).expect("read st2");
    assert_eq!(disk_st_ep2.mlp_in_bf16, pre_states_ep2.mlp_in_bf16);
    assert_eq!(disk_st_ep2.resid_post_bf16, pre_states_ep2.resid_post_bf16);
    assert_eq!(disk_st_ep2.h_final_bf16, pre_states_ep2.h_final_bf16);

    let bad_dir = tmp.path().join("misaligned_bundle");
    let bad_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&bad_dir);
    let bad_states = D1StatesTensors::zeros(site_visits, 5, d).expect("zeros 5");
    write_states_safetensors_atomic(&bad_states, &bad_paths.states_safetensors).expect("write bad");
    assert!(append_or_upsert_d1_bundle(&bad_dir, &ep1_req).is_err());
}

#[test]
fn merge_episode_d1_bundle_into_root_rebases_interleaved_episodes_exact_1_to_1() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root_bdir = tmp.path().join("shared_root_bundle");
    let stage_a = root_bdir.join(".episodes_staging/ep-a");
    let stage_b = root_bdir.join(".episodes_staging/ep-b");
    let site_visits = vec![41_i16, 47_i16];
    let d = 8usize;

    let a_t0_mlp: Vec<f32> = (0..(2 * d)).map(|i| 100.0 + (i as f32)).collect();
    let a_t0_res: Vec<f32> = (0..(2 * d)).map(|i| -(100.0 + (i as f32))).collect();
    let stage_a_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&stage_a);
    write_states_safetensors_atomic(
        &D1StatesTensors::from_f32_slices(site_visits.clone(), 1, d, &a_t0_mlp, &a_t0_res, None)
            .expect("a_t0"),
        &stage_a_paths.states_safetensors,
    )
    .expect("write a_t0");

    let b_mlp: Vec<f32> = (0..(2 * 2 * d)).map(|i| 200.0 + (i as f32)).collect();
    let b_res: Vec<f32> = (0..(2 * 2 * d)).map(|i| -(200.0 + (i as f32))).collect();
    let stage_b_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&stage_b);
    write_states_safetensors_atomic(
        &D1StatesTensors::from_f32_slices(site_visits.clone(), 2, d, &b_mlp, &b_res, None)
            .expect("b_states"),
        &stage_b_paths.states_safetensors,
    )
    .expect("write b_states");
    let b_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("ep-b".into()),
                task_id: Some("repo__task-b".into()),
                arm: Some("stock".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(0),
                anchor_kind: Some("cot_end_handoff".into()),
                channel: Some("rg".into()),
                h0_pass: Some(true),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                parent_anchor_id: Some(0),
                run_id: Some("ep-b".into()),
                task_id: Some("repo__task-b".into()),
                arm: Some("stock".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("cot_end_handoff".into()),
                channel: Some("respond".into()),
                h0_pass: Some(true),
                ..D1IncomingAnchor::default()
            },
        ],
        expert_fires: vec![D1IncomingExpertFire {
            anchor_id: 1,
            visit_idx: VisitStepIndex::new(47),
            layer: LayerIndex::new(23),
            top8_ids: vec![ExpertIndex::try_from(7).expect("valid expert ID")],
            top8_weights: vec![1.5],
        }],
        attn_spans: vec![D1IncomingAttnSpan {
            anchor_id: 0,
            visit_idx: VisitStepIndex::new(47),
            head_id: 0,
            span_kind: "goal_clause_0".into(),
            attn_mass: 0.75,
        }],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(&stage_b, &b_req).expect("flush stage_b");
    let (_, remap_b) =
        merge_episode_d1_bundle_into_root(&stage_b, &root_bdir).expect("merge stage_b first");
    std::fs::remove_dir_all(&stage_b).expect("rm stage_b");
    assert_eq!(remap_b.get(&0), Some(&AnchorId::new(0)));
    assert_eq!(remap_b.get(&1), Some(&AnchorId::new(1)));

    let mut a_all_mlp = a_t0_mlp;
    a_all_mlp.extend((0..(2 * d)).map(|i| 300.0 + (i as f32)));
    a_all_mlp.extend(vec![999.0_f32; 2 * d]);
    let mut a_all_res = a_t0_res;
    a_all_res.extend((0..(2 * d)).map(|i| -(300.0 + (i as f32))));
    a_all_res.extend(vec![-999.0_f32; 2 * d]);
    write_states_safetensors_atomic(
        &D1StatesTensors::from_f32_slices(site_visits, 3, d, &a_all_mlp, &a_all_res, None)
            .expect("a_3rows"),
        &stage_a_paths.states_safetensors,
    )
    .expect("write a_3rows");
    assert!(
        truncate_d1_states_safetensors_to_anchors(&stage_a_paths.states_safetensors, 2)
            .expect("truncate orphan row")
    );

    let a_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(0),
                run_id: Some("ep-a".into()),
                task_id: Some("repo__task-a".into()),
                arm: Some("patch".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(0),
                anchor_kind: Some("cot_end_handoff".into()),
                channel: Some("edit".into()),
                mutated: Some(true),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                parent_anchor_id: Some(0),
                run_id: Some("ep-a".into()),
                task_id: Some("repo__task-a".into()),
                arm: Some("patch".into()),
                actor_id: Some("root".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                channel: Some("bash".into()),
                h0_pass: Some(false),
                ..D1IncomingAnchor::default()
            },
        ],
        expert_fires: vec![D1IncomingExpertFire {
            anchor_id: 0,
            visit_idx: VisitStepIndex::new(41),
            layer: LayerIndex::new(17),
            top8_ids: vec![ExpertIndex::try_from(12).expect("valid expert ID")],
            top8_weights: vec![2.25],
        }],
        attn_spans: vec![D1IncomingAttnSpan {
            anchor_id: 1,
            visit_idx: VisitStepIndex::new(47),
            head_id: 2,
            span_kind: "goal_clause_1".into(),
            attn_mass: 0.5,
        }],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(&stage_a, &a_req).expect("flush stage_a");
    let (root_paths, remap_a) =
        merge_episode_d1_bundle_into_root(&stage_a, &root_bdir).expect("merge stage_a second");
    std::fs::remove_dir_all(&stage_a).expect("rm stage_a");
    assert_eq!(remap_a.get(&0), Some(&AnchorId::new(2)));
    assert_eq!(remap_a.get(&1), Some(&AnchorId::new(3)));

    let (anchors, hydrated) = load_hydrated_d1_bundle(&root_bdir).expect("load merged root");
    assert_eq!(anchors.len(), 4);
    assert_eq!(hydrated.n_anchors, 4);
    assert_eq!(anchors[0].run_id, "ep-b");
    assert_eq!(anchors[1].run_id, "ep-b");
    assert_eq!(
        anchors[1].parent_anchor_id,
        AnchorParent::ChildOf(AnchorId::new(0))
    );
    assert_eq!(anchors[2].run_id, "ep-a");
    assert_eq!(anchors[2].anchor_id, AnchorId::new(2));
    assert_eq!(anchors[3].run_id, "ep-a");
    assert_eq!(anchors[3].anchor_id, AnchorId::new(3));
    assert_eq!(
        anchors[3].parent_anchor_id,
        AnchorParent::ChildOf(AnchorId::new(2))
    );

    let ef = read_d1_expert_fires_parquet(&root_paths.expert_fires_parquet).expect("ef");
    assert_eq!(ef.len(), 2);
    assert_eq!(ef[0].anchor_id, AnchorId::new(1));
    assert_eq!(ef[1].anchor_id, AnchorId::new(2));

    let spans = read_d1_attn_spans_parquet(&root_paths.attn_spans_parquet).expect("spans");
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].anchor_id, AnchorId::new(0));
    assert_eq!(spans[1].anchor_id, AnchorId::new(3));

    let st = read_d1_states_safetensors(&root_paths.states_safetensors).expect("st");
    let stride = 2 * d;
    assert_eq!(st.mlp_in_bf16[0].to_f32(), 200.0);
    assert_eq!(st.mlp_in_bf16[2 * stride].to_f32(), 100.0);
    assert_eq!(st.mlp_in_bf16[3 * stride].to_f32(), 300.0);
}

fn synth_generation_fixture(
    n_anchors: usize,
    gen_tag: u32,
    h0_pass: bool,
    d: usize,
) -> (
    Vec<D1AnchorRecord>,
    D1StatesTensors,
    Vec<D1ExpertFireRecord>,
    Vec<D1AttnSpanRecord>,
) {
    let anchors: Vec<D1AnchorRecord> = (0..n_anchors)
        .map(|idx| D1AnchorRecord {
            anchor_id: AnchorId::new(idx as u64),
            parent_anchor_id: if idx == 0 {
                AnchorParent::Root
            } else {
                AnchorParent::ChildOf(AnchorId::new(0))
            },
            run_id: format!("run-g{gen_tag}"),
            task_id: format!("task-{idx}"),
            arm: D1ExperimentArm::Patch,
            habitat: "swe".to_string(),
            actor_id: "root".to_string(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: idx as u32,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
            channel: "edit".to_string(),
            kv_tokens: gen_tag * 1_000 + (idx as u32),
            episode_verdict: if h0_pass {
                EpisodeH0Verdict::Passed
            } else {
                EpisodeH0Verdict::Failed
            },
            ..D1AnchorRecord::default()
        })
        .collect();
    let base_val = (gen_tag as f32) * 16.0;
    let mlp: Vec<f32> = (0..(n_anchors * 2 * d))
        .map(|k| base_val + (k as f32) * 0.25)
        .collect();
    let res: Vec<f32> = mlp.iter().map(|v| -*v).collect();
    let states =
        D1StatesTensors::from_f32_slices(vec![41_i16, 47_i16], n_anchors, d, &mlp, &res, None)
            .expect("synth states");
    let fires = vec![D1ExpertFireRecord {
        anchor_id: AnchorId::new(0),
        visit_idx: VisitStepIndex::new(47),
        layer: LayerIndex::new(23),
        top8_ids: vec![ExpertIndex::try_from((gen_tag % 64) as u8).expect("eid")],
        top8_weights: vec![1.0 + (gen_tag as f32) * 0.5],
    }];
    let spans = vec![D1AttnSpanRecord {
        anchor_id: AnchorId::new(0),
        visit_idx: VisitStepIndex::new(47),
        head_id: 0,
        span_kind: format!("goal_clause_{gen_tag}"),
        attn_mass: 0.25,
    }];
    (anchors, states, fires, spans)
}

#[test]
fn r2_15_pinned_current_resolution_and_20_generation_concurrent_rotation_stress() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bdir = tmp.path().join("pinned_rotation_bundle");
    let d = 16usize;

    // 1. Write Generation 1 (`n_anchors = 4`, `h0_pass = false`, `gen_tag = 1`) and pin read paths:
    let (a1, s1, f1, sp1) = synth_generation_fixture(4, 1, false, d);
    write_d1_bundle(&bdir, &a1, &s1, &f1, &sp1).expect("write gen 1");

    let pinned_gen1 = resolve_d1_bundle_read_paths(&bdir);
    for p in [
        &pinned_gen1.anchors_parquet,
        &pinned_gen1.expert_fires_parquet,
        &pinned_gen1.attn_spans_parquet,
        &pinned_gen1.states_safetensors,
    ] {
        assert!(
            !p.components().any(|c| c.as_os_str() == "current"),
            "resolved read path must never traverse mutable `/current/`: {}",
            p.display()
        );
    }

    // 2. Write Generation 2 (`n_anchors = 4` with mutated `h0_pass = true` & mutated `states`)
    //    BEFORE reading through `pinned_gen1`!
    let (a2, s2, f2, sp2) = synth_generation_fixture(4, 2, true, d);
    write_d1_bundle(&bdir, &a2, &s2, &f2, &sp2).expect("write gen 2");

    let gen1_dir = pinned_gen1
        .anchors_parquet
        .parent()
        .expect("gen1 parent dir");
    let rep1 = validate_d1_bundle_dir(gen1_dir).expect("validate pinned gen1 after gen2 flip");
    assert_eq!(rep1.n_anchors, 4);
    let read_a1 = read_d1_anchors_parquet(&pinned_gen1.anchors_parquet).expect("read gen1 anchors");
    let read_s1 =
        read_d1_states_safetensors(&pinned_gen1.states_safetensors).expect("read gen1 states");
    let read_f1 =
        read_d1_expert_fires_parquet(&pinned_gen1.expert_fires_parquet).expect("read gen1 fires");
    let read_sp1 =
        read_d1_attn_spans_parquet(&pinned_gen1.attn_spans_parquet).expect("read gen1 spans");
    assert!(read_a1.iter().all(|r| r.effective_h0_pass() == Some(false)));
    assert_eq!(read_a1[0].kv_tokens, 1_000);
    assert_eq!(read_s1.mlp_in_bf16, s1.mlp_in_bf16);
    assert_eq!(read_f1, f1);
    assert_eq!(read_sp1, sp1);

    let (read_a2, hyd_s2) = load_hydrated_d1_bundle(&bdir).expect("load current gen2");
    assert!(read_a2.iter().all(|r| r.effective_h0_pass() == Some(true)));
    assert_eq!(read_a2[0].kv_tokens, 2_000);
    assert!((hyd_s2.mlp_in_flat[0] - 32.0).abs() < 1e-3);

    // 3. Multi-threaded reader/writer stress test rotating `current` across 20 generations while
    //    4 reader threads continuously call `load_hydrated_d1_bundle` and `validate_d1_bundle_dir`:
    let writer_done = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicUsize::new(0));
    let bdir_arc = Arc::new(bdir);

    std::thread::scope(|scope| {
        let bdir_w = Arc::clone(&bdir_arc);
        let done_w = Arc::clone(&writer_done);
        let writer_handle = scope.spawn(move || {
            for gen_idx in 3_u32..=22_u32 {
                let (ag, sg, fg, spg) =
                    synth_generation_fixture(4, gen_idx, gen_idx % 2 == 0, d);
                write_d1_bundle(&bdir_w, &ag, &sg, &fg, &spg)
                    .unwrap_or_else(|e| panic!("writer failed at gen {gen_idx}: {e}"));
                std::thread::yield_now();
            }
            done_w.store(true, Ordering::Release);
        });

        let mut reader_handles = Vec::new();
        for reader_id in 0..4usize {
            let bdir_r = Arc::clone(&bdir_arc);
            let done_r = Arc::clone(&writer_done);
            let reads_r = Arc::clone(&total_reads);
            reader_handles.push(scope.spawn(move || {
                let mut local_reads = 0usize;
                while !done_r.load(Ordering::Acquire) || local_reads < 6 {
                    let (anchors, hyd) = load_hydrated_d1_bundle(&bdir_r).unwrap_or_else(|e| {
                        panic!("reader {reader_id} failed load_hydrated_d1_bundle: {e}")
                    });
                    let rep = validate_d1_bundle_dir(&bdir_r).unwrap_or_else(|e| {
                        panic!("reader {reader_id} failed validate_d1_bundle_dir: {e}")
                    });
                    assert_eq!(anchors.len(), 4);
                    assert_eq!(hyd.n_anchors, 4);
                    assert_eq!(rep.n_anchors, 4);

                    // Verify zero cross-generation tearing between `anchors.parquet` and `states.safetensors`:
                    let observed_gen = anchors[0].kv_tokens / 1_000;
                    for (idx, a) in anchors.iter().enumerate() {
                        assert_eq!(
                            a.kv_tokens,
                            observed_gen * 1_000 + (idx as u32),
                            "torn anchor rows within snapshot"
                        );
                        assert_eq!(a.effective_h0_pass(), Some(observed_gen % 2 == 0));
                    }
                    let expected_first_state = f64::from(observed_gen) * 16.0;
                    assert!(
                        (hyd.mlp_in_flat[0] - expected_first_state).abs() < 1e-2,
                        "CROSS-GENERATION TEAR DETECTED: anchors from gen {observed_gen} paired with states[0]={} (expected {expected_first_state})",
                        hyd.mlp_in_flat[0]
                    );
                    local_reads += 1;
                }
                reads_r.fetch_add(local_reads, Ordering::Relaxed);
            }));
        }

        writer_handle.join().expect("writer thread panicked");
        for rh in reader_handles {
            rh.join().expect("reader thread panicked");
        }
    });

    assert!(total_reads.load(Ordering::Relaxed) >= 24);
}

#[test]
fn r2_15_tampered_member_sha256_and_equal_row_swap_fail_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 16usize;

    // 1. Flip 1 byte in `states.safetensors` inside a 3-anchor generation without updating manifest:
    let bdir_flip = tmp.path().join("tampered_states_bundle");
    let (a, s, f, sp) = synth_generation_fixture(3, 1, true, d);
    write_d1_bundle(&bdir_flip, &a, &s, &f, &sp).expect("write clean bundle");
    validate_d1_bundle_dir(&bdir_flip).expect("[control] clean bundle validates");

    let pinned_flip = resolve_d1_bundle_read_paths(&bdir_flip);
    let mut raw_st_bytes = std::fs::read(&pinned_flip.states_safetensors).expect("read states");
    let last_idx = raw_st_bytes.len() - 1;
    raw_st_bytes[last_idx] ^= 0x01;
    std::fs::write(&pinned_flip.states_safetensors, &raw_st_bytes).expect("write 1-byte flip");

    let err_val = validate_d1_bundle_dir(&bdir_flip).expect_err("validate must fail on 1B flip");
    assert!(
        err_val.to_string().contains("CorruptBundleManifest")
            && err_val.to_string().contains("SHA-256 mismatch"),
        "unexpected error message: {err_val}"
    );
    let err_load =
        load_hydrated_d1_bundle(&bdir_flip).expect_err("load_hydrated must fail on 1B flip");
    assert!(err_load.to_string().contains("SHA-256 mismatch"));

    // 2. Equal-row-count (`n_anchors = 3`) `anchors.parquet` swap between two generations:
    let bdir_a = tmp.path().join("swap_gen_a");
    let bdir_b = tmp.path().join("swap_gen_b");
    let (aa, sa, fa, spa) = synth_generation_fixture(3, 10, false, d);
    let (ab, sb, fb, spb) = synth_generation_fixture(3, 20, true, d);
    write_d1_bundle(&bdir_a, &aa, &sa, &fa, &spa).expect("write gen a");
    write_d1_bundle(&bdir_b, &ab, &sb, &fb, &spb).expect("write gen b");

    let paths_a = resolve_d1_bundle_read_paths(&bdir_a);
    let paths_b = resolve_d1_bundle_read_paths(&bdir_b);
    std::fs::copy(&paths_b.anchors_parquet, &paths_a.anchors_parquet)
        .expect("swap equal-row anchors.parquet without updating manifest");

    assert!(validate_d1_bundle_dir(&bdir_a).is_err());
    assert!(load_hydrated_d1_bundle(&bdir_a).is_err());

    // 3. Deleting `generation_manifest.json` from a generational directory fails closed:
    let bdir_missing_manifest = tmp.path().join("missing_manifest_bundle");
    write_d1_bundle(&bdir_missing_manifest, &aa, &sa, &fa, &spa).expect("write");
    let gen_dir = resolve_d1_bundle_read_paths(&bdir_missing_manifest)
        .anchors_parquet
        .parent()
        .unwrap()
        .to_path_buf();
    std::fs::remove_file(gen_dir.join(D1_GENERATION_MANIFEST_FILENAME)).expect("rm manifest");
    assert!(validate_d1_bundle_dir(&bdir_missing_manifest).is_err());
    assert!(load_hydrated_d1_bundle(&bdir_missing_manifest).is_err());
}

#[test]
fn r2_30c_zero_leak_lock_table_evacuation_and_reentrancy() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Verify nested same-thread reentrancy + cross-thread mutual exclusion:
    let shared_dir = tmp.path().join("reentrant_bundle");
    {
        let _outer = acquire_d1_bundle_lock(&shared_dir).expect("outer lock");
        assert!(inproc_d1_lock_table_live_len() >= 1);
        {
            let _inner = acquire_d1_bundle_lock(&shared_dir).expect("reentrant inner lock");
            assert!(inproc_d1_lock_table_live_len() >= 1);
        }
        assert!(inproc_d1_lock_table_live_len() >= 1);
    }

    // Acquire and drop `acquire_d1_bundle_lock` across 100 distinct temporary bundle paths:
    for idx in 0..100usize {
        let p = tmp.path().join(format!("transient_bundle_{idx:03}"));
        let guard = acquire_d1_bundle_lock(&p).expect("acquire transient lock");
        drop(guard);
    }

    // Immediately (synchronously on Drop) zero entries under `tmp.path()` remain in the table:
    assert_eq!(
        inproc_d1_lock_table_entries_under(tmp.path()),
        0,
        "all 100 transient D1 bundle locks under tmp must evacuate synchronously on Drop"
    );

    // Wait briefly if a parallel test thread in the same process is mid-`write_d1_bundle`, then
    // assert global process-wide `inproc_d1_lock_table_live_len() == 0` and `total_entries == 0`:
    for _ in 0..400 {
        if inproc_d1_lock_table_live_len() == 0 && inproc_d1_lock_table_total_entries() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        inproc_d1_lock_table_live_len(),
        0,
        "all transient D1 bundle locks must evacuate cleanly with zero leaked entries"
    );
    assert_eq!(
        inproc_d1_lock_table_total_entries(),
        0,
        "dead Weak entries must also be pruned on drop so HashMap capacity never grows unboundedly"
    );
}

#[test]
fn astra_b12_idempotent_retry_across_current_switch_and_b11_staging_install() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let d = 8usize;

    // 1. B12: `merge_episode_d1_bundle_into_root` retry after `current` switched (with missing
    //    top-level compatibility hardlinks simulating interrupted link refresh at `publish.rs:286..293`)
    //    heals top-level compatibility links and returns the original AnchorId remap with 0 duplicate rows!
    let root_dir = tmp.path().join("b12_root");
    let ep_staging_parent = root_dir.join(".episodes_staging");
    let stage_ep1 = ep_staging_parent.join("attempt-uuid-0001");
    let stage_ep2 = ep_staging_parent.join("attempt-uuid-0002");

    let (a_ep1, s_ep1, ef_ep1, as_ep1) = synth_generation_fixture(2, 1, true, d);
    let (a_ep2, s_ep2, ef_ep2, as_ep2) = synth_generation_fixture(3, 2, false, d);
    write_d1_bundle(&stage_ep1, &a_ep1, &s_ep1, &ef_ep1, &as_ep1).expect("write stage_ep1");
    write_d1_bundle(&stage_ep2, &a_ep2, &s_ep2, &ef_ep2, &as_ep2).expect("write stage_ep2");

    let (_, remap1) = merge_episode_d1_bundle_into_root(&stage_ep1, &root_dir).expect("merge ep1");
    assert_eq!(remap1.get(&0), Some(&AnchorId::new(0)));
    assert_eq!(remap1.get(&1), Some(&AnchorId::new(1)));

    let (paths2, remap2) =
        merge_episode_d1_bundle_into_root(&stage_ep2, &root_dir).expect("merge ep2");
    assert_eq!(remap2.get(&0), Some(&AnchorId::new(2)));
    assert_eq!(remap2.get(&2), Some(&AnchorId::new(4)));

    // Simulate failure right after `current` switched: remove top-level compatibility hardlinks,
    // then retry `stage_ep2`!
    std::fs::remove_file(&paths2.anchors_parquet).expect("rm top anchors");
    std::fs::remove_file(&paths2.states_safetensors).expect("rm top states");
    let (healed_paths, retry_remap2) =
        merge_episode_d1_bundle_into_root(&stage_ep2, &root_dir).expect("idempotent retry ep2");
    assert_eq!(retry_remap2, remap2, "retry must return exact original AnchorIds");
    assert!(healed_paths.anchors_parquet.is_file(), "retry must heal top-level anchors link");
    assert!(healed_paths.states_safetensors.is_file(), "retry must heal top-level states link");
    let rep = validate_d1_bundle_dir(&root_dir).expect("validate after retry");
    assert_eq!(rep.n_anchors, 5, "idempotent retry must NOT duplicate rows");

    // Conflicting staged payload reusing the same `.episodes_staging/<attempt_id>` MUST fail closed:
    let (a_conflict, s_conflict, _, _) = synth_generation_fixture(3, 99, true, d);
    write_d1_bundle(&stage_ep2, &a_conflict, &s_conflict, &[], &[]).expect("overwrite conflict");
    assert!(
        merge_episode_d1_bundle_into_root(&stage_ep2, &root_dir).is_err(),
        "conflicting staged payload for already-committed attempt_id must fail closed"
    );

    // 2. B12: `append_or_upsert_d1_bundle` with `attempt_id` is idempotent across `current` switch:
    let append_req = D1AppendBundleRequest {
        anchors: vec![D1IncomingAnchor {
            run_id: Some("append-run".into()),
            task_id: Some("task-append".into()),
            arm: Some("patch".into()),
            habitat: Some("swe".into()),
            actor_id: Some("root".into()),
            turn_seq: Some(0),
            anchor_kind: Some("cot_end_handoff".into()),
            h0_pass: Some(true),
            ..D1IncomingAnchor::default()
        }],
        states: Some(
            D1StatesTensors::from_f32_slices(
                vec![41_i16, 47_i16],
                1,
                d,
                &vec![3.0_f32; 2 * d],
                &vec![3.0_f32; 2 * d],
                None,
            )
            .unwrap(),
        ),
        upsert_existing_ids: false,
        attempt_id: Some("append-attempt-77".into()),
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(&root_dir, &append_req).expect("first append");
    assert_eq!(validate_d1_bundle_dir(&root_dir).unwrap().n_anchors, 6);
    append_or_upsert_d1_bundle(&root_dir, &append_req).expect("idempotent retry append");
    assert_eq!(
        validate_d1_bundle_dir(&root_dir).unwrap().n_anchors,
        6,
        "retrying append_or_upsert_d1_bundle with same attempt_id must not duplicate rows"
    );

    // 3. B11: `install_verified_d1_generation_from_staging` atomically updates an existing `current`
    //    generation and rejects corrupt digest mismatches without disturbing `current`:
    let remote_dest = tmp.path().join("b11_remote_dest");
    write_d1_bundle(&remote_dest, &a_ep1, &s_ep1, &ef_ep1, &as_ep1).expect("seed old gen");
    assert_eq!(validate_d1_bundle_dir(&remote_dest).unwrap().n_anchors, 2);

    let stage_dl = tmp.path().join("b11_stage_dl");
    write_d1_bundle(&stage_dl, &a_ep2, &s_ep2, &ef_ep2, &as_ep2).expect("build dl payload");
    let dl_pinned = resolve_d1_bundle_read_paths(&stage_dl);
    let dl_rep = validate_d1_bundle_dir(&stage_dl).unwrap();
    let expected_digests = dl_rep.manifest.unwrap().files;

    // Staging dir with raw 4 files (simulating blob downloads):
    let raw_dl = tmp.path().join("raw_blobs");
    std::fs::create_dir_all(&raw_dl).unwrap();
    for src in [
        &dl_pinned.anchors_parquet,
        &dl_pinned.expert_fires_parquet,
        &dl_pinned.attn_spans_parquet,
        &dl_pinned.states_safetensors,
    ] {
        std::fs::copy(src, raw_dl.join(src.file_name().unwrap())).unwrap();
    }

    let mut bad_digests = expected_digests.clone();
    bad_digests.insert("states.safetensors".into(), "00".repeat(32));
    assert!(
        install_verified_d1_generation_from_staging(&raw_dl, &remote_dest, Some(&bad_digests))
            .is_err(),
        "digest mismatch must fail closed before flipping current"
    );
    assert_eq!(
        validate_d1_bundle_dir(&remote_dest).unwrap().n_anchors,
        2,
        "failed staging install must leave prior current generation intact"
    );

    let installed_paths =
        install_verified_d1_generation_from_staging(&raw_dl, &remote_dest, Some(&expected_digests))
            .expect("atomic verified generation install");
    assert!(!installed_paths
        .anchors_parquet
        .components()
        .any(|c| c.as_os_str() == "current"));
    let updated_rep = validate_d1_bundle_dir(&remote_dest).unwrap();
    assert_eq!(
        updated_rep.n_anchors, 3,
        "atomic install must update pre-existing current symlink to the new 3-row generation"
    );
}
