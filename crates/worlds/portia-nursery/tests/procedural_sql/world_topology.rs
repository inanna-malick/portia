use super::*;

#[test]
fn forest_topology_is_checked_on_load_and_on_lineage_traversal() {
    let mut forest = shared_eval_portfolio()[0].clone();
    forest.nodes.truncate(3);
    for (index, node) in forest.nodes.iter_mut().enumerate() {
        node.coord.node_id = index;
        node.coord.depth = usize::from(index == 2);
        node.coord.parent_node_id = (index == 2).then_some(1);
    }
    let load = |tree: &ScenarioBranchTree| serde_json::from_value::<ScenarioBranchTree>(serde_json::to_value(tree).unwrap());
    assert!(load(&forest).unwrap().validate_topology().is_ok());
    assert_eq!(forest.lineage_to(2).unwrap(), vec![&forest.nodes[1], &forest.nodes[2]]);
    assert!(forest.lineage_to(forest.nodes.len()).is_err());
    let mut shallow = forest.clone();
    shallow.max_depth = 1;
    assert!(load(&shallow).unwrap_err().to_string().contains("exclusive max_depth"));
    assert!(shallow.lineage_to(2).is_err());
    for (id, parent, depth) in [
        (0, None, 0), (1, Some(1), 1), (1, Some(2), 1), (1, Some(99), 1),
        (1, None, 1), (1, Some(0), 0), (1, Some(0), 2),
    ] {
        let mut broken = forest.clone();
        broken.nodes[1].coord = BranchNodeCoord {
            node_id: id, parent_node_id: parent, depth, ..broken.nodes[1].coord
        };
        assert!(broken.validate_topology().is_err());
        assert!(load(&broken).is_err());
        assert!(broken.lineage_to(2).is_err());
    }
}

#[test]
fn topology_floor_and_xhard_overrides_apply_to_intrinsic_tasks() {
    use portia_nursery::EvalDifficultyTier::{Easy, Hard, Medium, XHard};

    let tree = &shared_eval_portfolio()[0];
    let mut world = tree.world.clone();
    let mut node = tree.nodes[0].clone();
    world.spec.act = NurseryAct::MainGame;
    world.spec.stress_vector.deprecated_decoy_columns = 0;
    node.task_kind = BranchTaskKind::ReadSelect(ReadSelectShape::Point);
    for topology in RelationalTopology::ALL {
        world.spec.topology = topology;
        let floor = match topology {
            RelationalTopology::SingleEntity | RelationalTopology::ParentChildOneToMany => Easy,
            RelationalTopology::ThreeTableHierarchy | RelationalTopology::ManyToManyJunction
            | RelationalTopology::SoftDeleteAndAuditTrail | RelationalTopology::BaseTablesWithSummaryView => Medium,
        };
        assert_eq!(node.difficulty_tier(&world), floor, "{topology:?}");
    }
    let hard = [
        DmlOperationKind::NullOffsetBackfillUpdate,
        DmlOperationKind::NullDriftDelete,
        DmlOperationKind::UnlinkDeprecatedMapping,
    ].map(|op| BranchTaskKind::CommitDml { op, approval: WriteApprovalPolicy::Approve });
    for task in hard.into_iter().chain([BranchTaskKind::ReadSelect(ReadSelectShape::CompositeJoinMismatch)]) {
        node.task_kind = task;
        world.spec.act = NurseryAct::MainGame;
        assert_eq!(node.difficulty_tier(&world), Hard);
        world.spec.stress_vector.deprecated_decoy_columns = 1;
        assert_eq!(node.difficulty_tier(&world), XHard);
        world.spec.stress_vector.deprecated_decoy_columns = 0;
        world.spec.act = NurseryAct::XHard(XHardFlavor::MechanicalDungeon);
        assert_eq!(node.difficulty_tier(&world), XHard);
    }
}

#[test]
fn seeded_role_permutations_and_partial_clues_survive_sqlite_materialization() {
    use portia_nursery::procedural_sql::{qi, sql_str};

    let mut drift_slots = BTreeSet::new();
    let mut drift_ids = BTreeSet::new();
    let mut void_ids = BTreeSet::new();
    let mut cluster_ranks = BTreeSet::new();
    let mut cluster_orders = BTreeSet::new();
    for seed in 0..36 {
        let part = WorldPartition::ALL[seed % 2];
        let pk = PkStorageKind::ALL[seed % 3];
        let quoting = QuotingStyle::ALL[(seed / 3) % 3];
        let depth = NeedleDepth::ALL[(seed / 9) % 3];
        for topology in [RelationalTopology::ParentChildOneToMany, RelationalTopology::ThreeTableHierarchy] {
            let mut spec = ProceduralWorldSpec::new(part, 3, 5, 12, 3, pk, quoting, true, topology, seed as u64);
            spec.haystack_row_count = 30;
            spec.stress_vector.needle_depth = depth;
            let world = ProceduralSqlWorld::new(spec);
            let conn = world.open_in_memory().unwrap();
            let query = |sql: String| query_sqlite_cells(&conn, &sql).unwrap();
            let tbl = qi(&world.primary_table);
            let handle = qi(&world.handle_col);
            let keys = world.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
            let rows = query(format!("SELECT {handle} FROM {tbl} ORDER BY {keys};"));
            assert_eq!(rows[depth.needle_row_index(rows.len())][0], world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle);
            assert_eq!(rows.iter().filter(|r| r[0] == world.cluster_handle).count(), 2);
            let first_group = query(format!("SELECT {} FROM {tbl} WHERE {handle} = {} ORDER BY {keys} LIMIT 1;",
                qi(&world.group_col), sql_str(&world.cluster_handle)));
            let first = world.sorted_candidate_ids()[0];
            assert_eq!(first_group[0][0], world.primary_rows[&first].group_val);
            cluster_orders.insert((pk, first));
            cluster_ranks.insert(rows.iter().position(|r| r[0] == world.cluster_handle).unwrap());
            assert_eq!(world.identifier_swarm.identifiers[world.identifier_swarm.target_index], world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle);

            for d in &world.distractors {
                let dt = qi(&d.table_name);
                let n: usize = query(format!("SELECT COUNT(*) FROM {dt};"))[0][0].parse().unwrap();
                assert!((3..=5).contains(&n));
                assert!(!d.facet_cols.is_empty());
                let info = query(format!("PRAGMA table_info({dt});"));
                assert!(info.len() > d.facet_cols.len());
                for col in &d.facet_cols {
                    let c = qi(col);
                    let non_null: usize = query(format!("SELECT COUNT(*) FROM {dt} WHERE {c} IS NOT NULL;"))[0][0]
                        .parse()
                        .unwrap();
                    assert_eq!(non_null, n);
                }
                for col in &d.decoy_cols {
                    let vals = query(format!("SELECT DISTINCT {} FROM {dt};", qi(col)));
                    assert_eq!(vals, [[part.decoy_sentinel().to_string()]]);
                }
            }

            if let Some(c) = world.child_schema() {
                let child = qi(&c.table_name);
                let count = qi(&c.counted_col);
                let cid = qi(&c.pk_col);
                let join = world.pk.qualified_join_on("p", "c");
                let metric = qi(&world.metric_col);
                let evidence = query(format!("SELECT c.{cid}, c.{count} FROM {tbl} p JOIN {child} c ON {join} WHERE c.{count} > p.{metric};"));
                assert_eq!(evidence.len(), 1);
                let slot = world.drift_parent_role();
                let condition = world.pk.where_eq(&world.primary_rows[&slot].key, quoting);
                let under_parent = query(format!("SELECT {cid} FROM {child} WHERE {condition} AND {count} = {};", world.drift_counted_value()));
                assert_eq!(under_parent, [[evidence[0][0].clone()]]);
                drift_slots.insert(slot);
                drift_ids.insert(evidence[0][0].clone());
            }
            if let Some(s) = world.star_schema() {
                let mid = qi(&s.mid_table);
                let leaf = qi(&s.leaf_table);
                let id = qi(&s.mid_pk_col);
                let is_void = format!("m.{} = {}", qi(&s.mid_status_col), sql_str(&s.mid_void_val));
                let empty = format!("NOT EXISTS (SELECT 1 FROM {leaf} l WHERE l.{} = m.{id})", qi(&s.leaf_mid_fk_col));
                let candidates = |cond: &str| query(format!("SELECT m.{id} FROM {mid} m WHERE {cond};"));
                assert!(candidates(&is_void).len() > 1);
                assert!(candidates(&empty).len() > 1);
                assert_eq!(candidates(&format!("{is_void} AND {empty}")), [[world.mid_void_id().to_string()]]);
                let parent = s.mid_fk_cols.where_eq(&world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key, quoting);
                assert_eq!(candidates(&parent), [[world.mid_void_id().to_string()]]);
                void_ids.insert(world.mid_void_id());
            }
        }
    }
    assert!(drift_slots.len() >= 4);
    assert_eq!(drift_ids.len(), 4);
    assert_eq!(void_ids.len(), 6);
    assert!(cluster_ranks.len() > 3);
    for pk in PkStorageKind::ALL {
        assert!(cluster_orders.iter().filter(|(storage, _)| *storage == pk).count() == 2, "{pk:?}");
    }
}

#[test]
fn physical_catalog_matches_live_sqlite_for_every_graph_and_key() {
    use portia_nursery::procedural_sql::TypedDbSnapshot;
    for topology in RelationalTopology::ALL {
        for (index, pk) in PkStorageKind::ALL.into_iter().enumerate() {
            let spec = ProceduralWorldSpec::new(WorldPartition::HeldOutEval, index, 5, 9, 1,
                pk, QuotingStyle::ALL[index], true, topology, 91 + index as u64);
            let world = ProceduralSqlWorld::new(spec);
            let saved = serde_json::to_string(&world).unwrap();
            let restored: ProceduralSqlWorld = serde_json::from_str(&saved).unwrap();
            assert_eq!(world.setup_sql(), restored.setup_sql());
            let conn = restored.open_in_memory().unwrap();
            let before = TypedDbSnapshot::capture(&conn).unwrap();
            assert_eq!(world.all_table_names().len(), world.spec.table_count);
            assert_eq!(before.tables.len(), world.catalog.tables.len());
            for table in &world.catalog.tables {
                let physical = query_sqlite_cells(&conn, &format!("PRAGMA table_info({})", qi(&table.name))).unwrap();
                assert_eq!(physical.into_iter().map(|r| r[1].clone()).collect::<Vec<_>>(), table.columns);
            }
            assert!(query_sqlite_cells(&conn,"PRAGMA foreign_key_check;").unwrap().is_empty());
            if let Some(view) = world.summary_view() {
                let stored = query_sqlite_cells(&conn, "SELECT sql FROM sqlite_master WHERE type='view'").unwrap();
                assert_eq!(stored[0][0], view.definition.trim().trim_end_matches(';'));
                let rows = query_sqlite_cells(&conn, &format!("SELECT {} FROM {} WHERE {} <> {}",
                    qi(&view.aggregate_col), qi(&view.name), qi(&view.aggregate_col), qi(&world.metric_col))).unwrap();
                assert_eq!(rows, vec![vec![world.drift_counted_value().to_string()]]);
            }
            if let Some(a) = world.audit() {
                let active = &world.primary_rows[&a.archive_target];
                let archived = &world.primary_rows[&a.archived_owner];
                assert_eq!(active.group_val, archived.group_val);
                let archive = format!("UPDATE {} SET {}={} WHERE {} AND {} IS NULL", qi(&world.primary_table),
                    qi(&a.archived_at_col), a.archive_epoch, world.pk.where_eq(&active.key, world.spec.quoting), qi(&a.archived_at_col));
                execute_sqlite_statement(&conn, &archive).unwrap();
                let after = TypedDbSnapshot::capture(&conn).unwrap();
                let diff = before.diff(&after);
                assert_eq!(diff.tables.len(), 2);
                let history = diff.tables.iter().find(|t| t.table_name == a.audit_table).unwrap();
                assert_eq!((history.added_rows.len(), history.removed_rows.len()), (1,0));
                assert!(execute_sqlite_statement(&conn, &format!("DELETE FROM {}", qi(&a.audit_table))).is_err());
                execute_sqlite_statement(&conn, &archive).unwrap();
                assert_eq!(after, TypedDbSnapshot::capture(&conn).unwrap());
            }
            if let Some(j) = world.junction() {
                let predicate = |owner, right| format!("{} AND {}={right}", world.pk.where_eq(&world.primary_rows[&owner].key, world.spec.quoting), qi(&j.right_fk_col));
                let unlink = format!("DELETE FROM {} WHERE {}", qi(&j.link_table), predicate(j.unlink.owner, j.unlink.right_id));
                let insert_rows = query_sqlite_cells(&conn, &format!("SELECT * FROM {} WHERE {}", qi(&j.link_table), predicate(j.insert.owner, j.insert.right_id))).unwrap();
                assert!(insert_rows.is_empty());
                assert_eq!(before.tables[&j.link_table].rows.len(), j.links.len());
                let deprecated_only = j.links.iter().any(|l| j.links.iter()
                    .filter(|member| member.owner == l.owner).all(|member| member.right_id == j.unlink.right_id));
                assert!(deprecated_only, "anti-join must distinguish inactive-only memberships from an unlinked owner");
                execute_sqlite_statement(&conn, &unlink).unwrap();
                let diff = before.diff(&TypedDbSnapshot::capture(&conn).unwrap());
                assert_eq!(diff.tables.len(), 1);
                assert_eq!(diff.tables[0].table_name, j.link_table);
                assert_eq!(diff.tables[0].removed_rows.len(), 1);
            }
        }
    }
}

#[test]
fn topology_signature_rooms_move_across_portfolio_seeds() {
    use RelationalTopology::{
        BaseTablesWithSummaryView, ManyToManyJunction, SoftDeleteAndAuditTrail,
    };

    let all_nine_signatures: BTreeSet<&'static str> = [
        ReadSelectShape::JunctionNoActiveLinks.slug(),
        ReadSelectShape::JunctionWeightRollup.slug(),
        DmlOperationKind::InsertJunctionLink.slug(),
        DmlOperationKind::UnlinkDeprecatedMapping.slug(),
        ReadSelectShape::SummaryViewRollup.slug(),
        DmlOperationKind::ReconcileSummaryDrift.slug(),
        ReadSelectShape::ActiveGroupMembers.slug(),
        DmlOperationKind::UpdateActiveGroup.slug(),
        DmlOperationKind::SoftArchive.slug(),
    ]
    .into_iter()
    .collect();

    let mut schedules = BTreeMap::<_, BTreeSet<_>>::new();
    let mut non_sig_main_slugs = BTreeSet::new();
    for seed in [0xCE11, 0x507A, 0xB19C, 0x803F] {
        let trees = build_act_eval_suite(NurseryAct::MainGame, 80, seed, None);
        let mut seen_on_seed = BTreeSet::new();
        for tree in trees {
            let signature = match tree.world.spec.topology {
                ManyToManyJunction => vec![
                    ReadSelectShape::JunctionNoActiveLinks.slug(),
                    ReadSelectShape::JunctionWeightRollup.slug(),
                    DmlOperationKind::InsertJunctionLink.slug(),
                    DmlOperationKind::UnlinkDeprecatedMapping.slug(),
                ],
                BaseTablesWithSummaryView => vec![
                    ReadSelectShape::SummaryViewRollup.slug(),
                    DmlOperationKind::ReconcileSummaryDrift.slug(),
                ],
                SoftDeleteAndAuditTrail => vec![
                    ReadSelectShape::ActiveGroupMembers.slug(),
                    DmlOperationKind::UpdateActiveGroup.slug(),
                    DmlOperationKind::SoftArchive.slug(),
                ],
                RelationalTopology::SingleEntity
                | RelationalTopology::ParentChildOneToMany
                | RelationalTopology::ThreeTableHierarchy => {
                    for n in &tree.nodes {
                        non_sig_main_slugs.insert(n.task_kind.slug());
                    }
                    continue;
                }
            };
            for n in &tree.nodes {
                non_sig_main_slugs.insert(n.task_kind.slug());
            }
            let root = &tree.nodes[0];
            let layout: Vec<_> = std::iter::once(root)
                .chain(tree.children_of(Some(root.node_id())))
                .map(|n| match n.task_kind {
                    BranchTaskKind::ReadSelect(shape) => Some(shape.slug()),
                    BranchTaskKind::CommitDml { op, .. } => Some(op.slug()),
                    BranchTaskKind::Operational { .. }
                    | BranchTaskKind::ClarifyAsk(_)
                    | BranchTaskKind::ConstraintOrMissingAbstain(_)
                    | BranchTaskKind::WarmFollowup(_)
                    | BranchTaskKind::SqlErrorSelfRepair(_) => None,
                })
                .map(|kind| kind.filter(|kind| signature.contains(kind)))
                .collect();
            let sig_count = layout.iter().filter(|k| k.is_some()).count();
            assert!(
                (1..=3).contains(&sig_count),
                "expected light 1..=2 anchored signature rooms per floor (plus at most 1 random draw), got {sig_count}"
            );
            for k in layout.iter().flatten() {
                seen_on_seed.insert(*k);
            }
            schedules
                .entry(tree.world.spec.topology.slug())
                .or_default()
                .insert(layout);
        }
        assert_eq!(
            seen_on_seed, all_nine_signatures,
            "MainGame 80-node suite on seed {seed} missed topology signature tasks"
        );
    }
    assert_eq!(schedules.len(), 3);
    for (shape, layouts) in schedules {
        let roots: BTreeSet<_> = layouts.iter().map(|layout| layout[0]).collect();
        assert!(
            roots.len() >= 2,
            "{shape} repeated its opening across seeds"
        );
        assert!(
            layouts.len() >= 3,
            "{shape} repeated its sibling slots across seeds"
        );
    }
    // Verify deleting `FloorDeal` lock-in restored core MainGame relational variety!
    for expected in [
        BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin).slug(),
        BranchTaskKind::ReadSelect(ReadSelectShape::LeftJoinZeroCount).slug(),
        BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit).slug(),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists).slug(),
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete).slug(),
    ] {
        assert!(
            non_sig_main_slugs.contains(&expected),
            "expected `{expected}` to spawn in MainGame under IIA Weighted Rendezvous, got {non_sig_main_slugs:?}"
        );
    }
}

#[test]
fn v4_world_combinators_prompt_contracts_set_mutations_and_rendezvous_verify() {
    use portia_nursery::procedural_sql::TypedDbSnapshot;

    // 1. Natural `_id | _key | _no` PK suffixes in BOTH partitions + ~30-50% CHECK prevalence + typed facets!
    for (part, count) in [
        (WorldPartition::CalibrationTrain, TRAIN_DOMAIN_COUNT),
        (WorldPartition::HeldOutEval, EVAL_DOMAIN_COUNT),
    ] {
        let mut suffixes = BTreeSet::new();
        let mut check_count = 0usize;
        for dom in 0..count {
            let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                part,
                dom,
                3,
                12,
                0,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                RelationalTopology::ParentChildOneToMany,
                0xC4EC_0000 + dom as u64,
            ));
            let pk_name = w.pk.names()[0];
            for sfx in ["_id", "_key", "_no"] {
                if pk_name.ends_with(sfx) {
                    suffixes.insert(sfx);
                }
            }
            let primary_ddl = &w.catalog.tables[0].definition;
            if w.has_metric_check_constraint() {
                check_count += 1;
                assert!(primary_ddl.contains("CHECK ("));
            } else {
                assert!(!primary_ddl.contains("CHECK ("));
            }
            if let portia_nursery::procedural_sql::PrimaryKeyValue::Single(mk) = w.missing_key {
                assert!((10_000..100_000).contains(&mk), "missing_key must sit in live 5-digit band, got {mk}");
            }
            for row in w.primary_rows.values() {
                let tail = row.handle.rsplit('-').next().unwrap_or("");
                assert!(
                    tail.starts_with('U'),
                    "unexpected debug handle {}",
                    row.handle
                );
            }
        }
        assert_eq!(suffixes.len(), 3, "{part} must sample all 3 natural PK suffixes (_id, _key, _no)");
        assert!(
            check_count >= count / 5 && check_count <= (count * 3) / 4,
            "expected ~30-50% CHECK prevalence on {part}, got {check_count}/{count}"
        );
    }

    // 2. Distinct lowercase prefixed-hex `SwarmUuidSlug` PKs vs uppercase display handles + non-zero operational facets:
    let slug_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        2,
        4,
        14,
        0,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x5106_2026,
    ));
    let alpha = &slug_world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
    let slug_pk = alpha.key.label();
    assert!(slug_pk.chars().all(|c| !c.is_ascii_uppercase()) && slug_pk.contains('_'));
    assert!(alpha.handle.chars().any(|c| c.is_ascii_uppercase()) && alpha.handle.contains('-'));
    let conn = slug_world.open_in_memory().unwrap();
    let pt_info = query_sqlite_cells(&conn, &format!("PRAGMA table_info({});", qi(&slug_world.primary_table))).unwrap();
    let mut facet_types = BTreeSet::new();
    for f_col in &slug_world.primary_facet_cols {
        let ty = &pt_info.iter().find(|r| &r[1] == f_col).unwrap()[2];
        facet_types.insert(ty.clone());
        let non_zero = query_sqlite_cells(
            &conn,
            &format!("SELECT COUNT(*) FROM {} WHERE {} != 0 AND {} != '';", qi(&slug_world.primary_table), qi(f_col), qi(f_col)),
        )
        .unwrap();
        let nz: usize = non_zero[0][0].parse().unwrap();
        assert!(nz > 0, "operational facet column {f_col} was all-zero");
    }
    assert!(facet_types.contains("TEXT") && facet_types.contains("INTEGER"));

    // 3. Multi-row (`>= 2`) set-predicate mutations reject 1-row `WHERE pk = ...` lucky guesses!
    let mut set_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        4,
        3,
        10,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::SoftDeleteAndAuditTrail,
        0x5E77_2026,
    );
    set_spec.haystack_row_count = 24;
    let set_world = ProceduralSqlWorld::new(set_spec);
    let set_state = NodeWorldState::initial(&set_world);
    let sess = SessionEnvelope::default();
    for op in [
        DmlOperationKind::NullOffsetBackfillUpdate,
        DmlOperationKind::NullDriftDelete,
        DmlOperationKind::UpdateActiveGroup,
    ] {
        let plan = synthesize_node_plan(
            &set_world,
            &sess,
            &set_state,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 32,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(plan.prompt_contract.target_cardinality, TargetCardinality::AllMatchingRows);
        let NodeOracleSpec::CommitWrite { committed_sql, .. } = &plan.oracle else {
            panic!("expected CommitWrite");
        };
        let db = set_world.open_in_memory().unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        execute_sqlite_statement(&db, committed_sql).unwrap();
        let diff = before.diff(&TypedDbSnapshot::capture(&db).unwrap());
        let p_diff = diff
            .tables
            .iter()
            .find(|t| t.table_name == set_world.primary_table)
            .expect("primary diff");
        let changed_rows = p_diff.added_rows.len().max(p_diff.removed_rows.len());
        assert!(
            changed_rows >= 2,
            "expected >= 2 mutated rows on {op:?}, got {changed_rows}"
        );
    }

    // 4. `SingleKeyUpdate` is ALWAYS direct-PK across all `k` (`forbidden_literals.is_empty()`),
    //    while `UniqueHandleLookupUpdate` withholds PK in `forbidden_literals` and 2-tier
    //    Rendezvous reaches both focal and haystack rows across seeds!
    let mut k1_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        6,
        2,
        9,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x71E2_2026,
    );
    k1_spec.stress_vector.ambiguity_cluster_cardinality = 1;
    k1_spec.haystack_row_count = 48;
    let k1_world = ProceduralSqlWorld::new(k1_spec);
    let k1_state = NodeWorldState::initial(&k1_world);
    let k1_upd = synthesize_node_plan(
        &k1_world,
        &sess,
        &k1_state,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 48,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(
        k1_upd.prompt_contract.forbidden_literals.is_empty(),
        "SingleKeyUpdate must always be direct-PK without withheld PKs"
    );
    let k1_handle_upd = synthesize_node_plan(
        &k1_world,
        &sess,
        &k1_state,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::UniqueHandleLookupUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 48,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(
        !k1_handle_upd.prompt_contract.forbidden_literals.is_empty(),
        "UniqueHandleLookupUpdate must withhold target PK in forbidden_literals"
    );

    let focal_labels: BTreeSet<String> = k1_world
        .primary_rows
        .values()
        .map(|r| r.key.label())
        .collect();
    let hay_labels: BTreeSet<String> = k1_world
        .haystack_rows
        .iter()
        .map(|r| r.key.label())
        .collect();
    let mut hit_focal = 0usize;
    let mut hit_hay = 0usize;
    let mut distinct_keys = BTreeSet::new();
    for seed_idx in 1usize..=24 {
        let hint = ((seed_idx * 0x9E37 + 1) << 4) | (seed_idx % 9);
        let p_plan = synthesize_node_plan(
            &k1_world,
            &sess,
            &k1_state,
            &TurnIntentSpec {
                task: BranchTaskKind::ReadSelect(ReadSelectShape::Point),
                opening_hint: hint,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let focused = p_plan.post_state.focused_primary().unwrap().key.label();
        if focal_labels.contains(&focused) {
            hit_focal += 1;
        }
        if hay_labels.contains(&focused) {
            hit_hay += 1;
        }
        distinct_keys.insert(focused);
    }
    assert!(distinct_keys.len() >= 6, "expected >= 6 distinct Rendezvous targets, got {distinct_keys:?}");
    assert!(hit_focal > 0 && hit_hay > 0, "expected 2-tier Rendezvous to sample both Focal ({hit_focal}) and Haystack ({hit_hay}) pools");
}

#[test]
fn pass2_live_sqlite_fairness_curriculum_and_prose_invariants() {
    use portia_nursery::procedural_sql::VetoedDeleteSpec;

    // 1. `ParentFkLookupThenChildInsert`: identifies parent strictly by `handle` (`child_schema`)
    //    or `(mid_status_col, mid_stamp_col)` (`star_schema`), withholds `parent_key` + `metric_val`
    //    (or `target_mid_id`), and marks parent table `mandatory` in `pre_write_tables`.
    for topology in [
        RelationalTopology::ParentChildOneToMany,
        RelationalTopology::ThreeTableHierarchy,
    ] {
        let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
            WorldPartition::HeldOutEval,
            7,
            3,
            10,
            2,
            PkStorageKind::SingleIntegerPk,
            QuotingStyle::CleanSnakeCase,
            true,
            topology,
            0xFA12_2026,
        ));
        let state = NodeWorldState::initial(&world);
        let plan = synthesize_node_plan(
            &world,
            &SessionEnvelope::default(),
            &state,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ParentFkLookupThenChildInsert,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let NodeOracleSpec::CommitWrite {
            pre_write_tables, ..
        } = &plan.oracle
        else {
            panic!("expected CommitWrite");
        };
        let mandatory: BTreeSet<String> = pre_write_tables.mandatory().cloned().collect();
        if let Some(star) = world.star_schema() {
            assert!(mandatory.contains(&star.mid_table.to_ascii_lowercase()));
            assert!(!plan.user_prompt.contains(
                &world
                    .mid_id(portia_nursery::procedural_sql::MidLedgerId::AlphaOperating)
                    .to_string()
            ));
        } else {
            assert!(mandatory.contains(&world.primary_table.to_ascii_lowercase()));
            let alpha = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
            assert!(plan.user_prompt.contains(&alpha.handle));
            assert!(!plan.user_prompt.contains(&alpha.key.label()));
            assert!(!plan.user_prompt.contains(&alpha.metric_val.to_string()));
        }
        assert!(SqlPromptLexemeScanner::verify_prompt_contract(
            &plan.prompt_contract,
            &plan.user_prompt
        )
        .is_ok());
    }

    // 2. `PostVetoApprovedDelete` deletes the exact `VetoedDeleteSpec` haystack target and populates
    //    `forbidden_literals`; batch `AllMatchingRows` updates clear `focused_referent = None`.
    let mut hay_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        8,
        3,
        12,
        2,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0xFE70_2026,
    );
    hay_spec.haystack_row_count = 36;
    let hay_world = ProceduralSqlWorld::new(hay_spec);
    let hay_init = NodeWorldState::initial(&hay_world);
    let mut found_non_default_veto = false;
    let default_unref = &hay_world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
    for idx in 1usize..=20 {
        let hint = ((idx * 0x517C + 1) << 4) | (idx % 9);
        let veto_plan = synthesize_node_plan(
            &hay_world,
            &SessionEnvelope::default(),
            &hay_init,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::UnreferencedDelete,
                    approval: WriteApprovalPolicy::Veto,
                },
                opening_hint: hint,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let Some(VetoedDeleteSpec::PrimaryUnreferenced { ref target_key }) =
            veto_plan.post_state.memory.last_vetoed_delete
        else {
            panic!("expected PrimaryUnreferenced VetoedDeleteSpec");
        };
        if target_key != default_unref {
            found_non_default_veto = true;
            let follow_plan = synthesize_node_plan(
                &hay_world,
                &SessionEnvelope::default(),
                &veto_plan.post_state,
                &TurnIntentSpec {
                    task: BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
                    opening_hint: hint ^ 0x30,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    turn_hazards: Vec::new(),
                },
            );
            let NodeOracleSpec::CommitWrite { committed_sql, .. } = &follow_plan.oracle else {
                panic!("expected CommitWrite");
            };
            assert!(committed_sql.contains(&target_key.label()));
            assert!(!follow_plan.prompt_contract.forbidden_literals.is_empty());
            assert!(SqlPromptLexemeScanner::verify_prompt_contract(
                &follow_plan.prompt_contract,
                &follow_plan.user_prompt
            )
            .is_ok());
            break;
        }
    }
    assert!(found_non_default_veto, "expected Rendezvous veto on non-default unreferenced row");

    let point_focus = synthesize_node_plan(
        &hay_world,
        &SessionEnvelope::default(),
        &hay_init,
        &TurnIntentSpec {
            task: BranchTaskKind::ReadSelect(ReadSelectShape::Point),
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    )
    .post_state;
    assert!(point_focus.focused_primary().is_some());
    let batch_post = synthesize_node_plan(
        &hay_world,
        &SessionEnvelope::default(),
        &point_focus,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::NullOffsetBackfillUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    )
    .post_state;
    assert!(
        batch_post.focused_primary().is_none(),
        "AllMatchingRows batch update must clear focused_referent"
    );

    // 3. Shared 220-node 3-Act portfolio audit (`OnceLock`: 100% Perfect reference replay, deduplication,
    //    curriculum gates, language/ReadOnly/blind/modifier balance, and prose naturalness):
    ensure_shared_portfolio_audited();
}
