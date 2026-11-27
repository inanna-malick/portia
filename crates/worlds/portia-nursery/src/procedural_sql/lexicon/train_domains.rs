//! `CalibrationTrain` domain lexicon packs (`26` domains across all 3 archetypes).

use super::{DomainLexiconPack, SchemaArchetype, TRAIN_DOMAIN_COUNT};

pub(super) static TRAIN_DOMAINS: [DomainLexiconPack; TRAIN_DOMAIN_COUNT] = domain_roots![
    (
        CanonicalApp, "user_identity", "account sign-in security", "concurrent device ceiling", "verified login tally",
        "user_acct", "USR-ACCT",
        primary: ("user_accounts", "realm_tenant_code", "member_slot_seq", "username_handle", "signup_tier", "device_session_cap", "sms_challenge_fee", "totp_skew_sec", "cookie_ttl_drift_s", "last_signin_utc"),
        child: ("login_sessions", "login_sess", "verified_login_count", "client_agent_memo", "session_lifecycle", "signin_logged_date", ["session_live", "session_completed", "session_revoked"]),
        leaf: ("oauth_tokens", "oauth_tok", "scope_claim_code", "granted_scope_cnt", "token_ttl_mins", "SCOPE"),
        aux: ("sso_identity_providers", "sso_idp", "account_idp_bindings", "account_security_events", "password_reset_tickets"),
        groups: (["self_serve_signups", "staff_sso_accounts", "partner_guest_accounts", "contractor_temp_accounts", "service_bot_accounts", "federated_edu_accounts"], "deactivated_legacy_accounts")
    ),
    (
        CanonicalApp, "agile_boards", "agile backlog planning", "story point budget", "sprint task estimate",
        "board_card", "PROJ-BRD",
        primary: ("project_boards", "backlog_lane_ref", "card_rank_idx", "board_short_key", "sprint_cadence_group", "story_point_cap", "contractor_hour_rate", "burndown_bias_pts", "velocity_drift_pts", "triaged_on_iso"),
        child: ("sprint_tasks", "sprint_task", "estimated_points", "scrum_blocker_memo", "iteration_state", "committed_on_date", ["sprint_in_flight", "sprint_accepted", "sprint_dropped"]),
        leaf: ("task_subitems", "task_sub", "checklist_step_ref", "subtask_effort_hrs", "complexity_weight", "STEP"),
        aux: ("epic_milestones", "epic_mile", "board_milestone_links", "board_triage_changelog", "retrospective_templates"),
        groups: (["platform_core_squads", "mobile_client_squads", "checkout_growth_squads", "infra_tooling_squads", "design_system_squads", "qa_release_squads"], "sunset_pilot_squads")
    ),
    (
        CanonicalApp, "developer_keys", "developer portal access", "daily request allowance", "credential call tally",
        "dev_profile", "DEV-CRED",
        primary: ("developer_profiles", "portal_ring_code", "credential_slot_no", "developer_alias_ref", "sdk_access_band", "daily_call_allowance", "overage_call_tariff", "quota_credit_bias", "burst_window_drift", "key_rotated_at"),
        child: ("api_credentials", "api_cred", "metered_call_tally", "key_rotation_memo", "credential_status", "key_issued_date", ["credential_enabled", "credential_retired", "credential_compromised"]),
        leaf: ("webhook_subscriptions", "hook_sub", "event_topic_tag", "delivery_retry_max", "payload_timeout_ms", "TOPIC"),
        aux: ("oauth_api_scopes", "api_scope", "profile_scope_grants", "credential_access_log", "sandbox_rate_cards"),
        groups: (["free_sandbox_devs", "verified_indie_devs", "certified_agency_devs", "strategic_isv_devs", "internal_dogfood_devs", "academic_grant_devs"], "suspended_trial_devs")
    ),
    (
        CanonicalApp, "storefront_carts", "retail basket checkout", "basket subtotal cents", "promo redemption count",
        "cart_bag", "CART-BAG",
        primary: ("cart_checkouts", "storefront_region_ref", "register_lane_idx", "basket_lookup_code", "checkout_channel_cohort", "subtotal_cents_val", "parcel_flat_fee", "discount_rounding_bias", "tax_calc_drift_pct", "checkout_touched_utc"),
        child: ("coupon_redemptions", "coupon_red", "redeemed_voucher_cnt", "cashier_override_memo", "voucher_settlement", "redeemed_on_date", ["voucher_reserved", "voucher_captured", "voucher_reversed"]),
        leaf: ("basket_line_bundles", "bundle_row", "bundle_promo_tag", "bundled_pack_qty", "pack_unit_cents", "PACK"),
        aux: ("loyalty_perk_tiers", "perk_tier", "cart_perk_eligibilities", "checkout_audit_trail", "abandoned_cart_reminders"),
        groups: (["web_guest_baskets", "mobile_app_baskets", "pos_kiosk_baskets", "vip_concierge_baskets", "b2b_reorder_baskets", "flash_drop_baskets"], "purged_test_baskets")
    ),
    (
        CanonicalApp, "helpdesk_inbox", "customer desk triage", "first reply target minutes", "agent response count",
        "desk_case", "DESK-CASE",
        primary: ("helpdesk_threads", "support_pod_code", "queue_turn_slot", "case_tracking_tag", "escalation_sla_tier", "response_target_mins", "afterhours_case_fee", "csat_baseline_bias", "wait_time_drift_m", "first_replied_iso"),
        child: ("agent_replies", "agent_rep", "public_reply_count", "internal_triage_memo", "thread_resolution", "responded_on_date", ["triage_awaiting_agent", "triage_solved_closed", "triage_spam_discarded"]),
        leaf: ("canned_macro_uses", "macro_use", "template_snippet_code", "applied_field_cnt", "handle_saved_secs", "MACRO"),
        aux: ("specialist_queues", "spec_queue", "thread_queue_transfers", "helpdesk_sla_events", "holiday_shift_rosters"),
        groups: (["billing_inquiry_desk", "software_bug_desk", "onboarding_help_desk", "security_abuse_desk", "hardware_rma_desk", "executive_care_desk"], "archived_legacy_desk")
    ),
    (
        CanonicalApp, "release_rollouts", "progressive deployment waves", "canary traffic basis points", "target rollout count",
        "rel_train", "REL-CHAN",
        primary: ("release_channels", "track_ring_ref", "wave_step_seq", "build_semver_tag", "rollout_cadence_band", "canary_traffic_bp", "artifact_egress_rate", "error_budget_bias", "latency_p99_drift_ms", "promoted_at_utc"),
        child: ("rollout_targets", "rollout_tgt", "healthy_target_cnt", "release_captain_memo", "rollout_stage", "wave_started_date", ["rollout_ramping", "rollout_baked_complete", "rollout_halted_aborted"]),
        leaf: ("canary_bake_metrics", "bake_row", "slo_probe_name", "sampled_window_mins", "burn_threshold_bp", "PROBE"),
        aux: ("deployment_clusters", "dep_clust", "channel_cluster_waves", "release_promotion_log", "artifact_signing_keys"),
        groups: (["canary_dogfood_ring", "early_adopter_ring", "general_prod_ring", "regulated_gov_ring", "airgapped_onprem_ring", "nightly_preview_ring"], "deprecated_hotfix_ring")
    ),
    (
        CanonicalApp, "expense_reimburse", "corporate expense reimbursement", "claimed voucher cents", "itemized receipt count",
        "exp_claim", "EXP-CLM",
        primary: ("expense_reports", "cost_center_code", "filing_seq_idx", "claim_voucher_ref", "reimburse_cycle_group", "claimed_total_cents", "fx_conversion_tariff", "per_diem_bias_usd", "vat_reclaim_drift", "submitted_on_iso"),
        child: ("receipt_uploads", "rcpt_upl", "verified_receipt_cnt", "auditor_policy_memo", "reimburse_approval", "uploaded_on_date", ["claim_under_audit", "claim_paid_settled", "claim_rejected_void"]),
        leaf: ("mileage_leg_splits", "mile_leg", "route_corridor_code", "driven_distance_km", "reimburse_rate_mills", "ROUTE"),
        aux: ("corporate_gl_codes", "gl_acct", "expense_gl_allocations", "reimburse_compliance_log", "perdiem_city_schedules"),
        groups: (["field_sales_travel", "conf_speaker_travel", "client_onsite_meals", "home_office_stipends", "relocation_allowances", "training_tuition_claims"], "closed_quarter_claims")
    ),
    (
        NicheSoftwareOps, "webhook_outbox", "outbound callback retry relay", "maximum retry ceiling", "callback attempt count",
        "outbox_job", "HOOK-JOB",
        primary: ("webhook_outbox_jobs", "relay_shard_code", "worker_lane_slot", "hook_endpoint_tag", "backoff_policy_tier", "max_attempt_cap", "egress_kb_tariff", "jitter_seed_ms", "clock_offset_drift_ms", "dispatched_at_utc"),
        child: ("callback_attempts", "cb_attempt", "http_delivery_tries", "gateway_status_memo", "delivery_outcome", "attempted_on_date", ["delivery_retrying", "delivery_2xx_acked", "delivery_dead_dropped"]),
        leaf: ("payload_header_rows", "hdr_row", "http_header_name", "wire_value_bytes", "signing_cost_us", "HDR"),
        aux: ("subscriber_webhooks", "sub_hook", "outbox_subscriber_routes", "webhook_relay_journal", "dead_endpoint_quarantine"),
        groups: (["stripe_billing_hooks", "github_push_hooks", "slack_alert_hooks", "pager_incident_hooks", "crm_contact_hooks", "erp_invoice_hooks"], "silenced_sandbox_hooks")
    ),
    (
        NicheSoftwareOps, "ci_flake_tracker", "continuous integration flake quarantine", "rerun budget ceiling", "flake rerun count",
        "flake_suite", "CI-FLAKE",
        primary: ("ci_flake_suites", "pipeline_os_ref", "matrix_cell_idx", "bazel_target_code", "runner_arch_cohort", "rerun_budget_cap", "compute_minute_fee", "timeout_slack_sec", "duration_skew_sec", "quarantined_on_iso"),
        child: ("flake_rerun_logs", "flake_run", "observed_flake_cnt", "failure_stack_memo", "triage_verdict", "rerun_logged_date", ["flake_investigating", "flake_defixed_closed", "flake_false_alarm"]),
        leaf: ("shard_timing_spans", "shard_span", "pytest_case_label", "retry_invocations", "wall_clock_millis", "CASE"),
        aux: ("ephemeral_ci_runners", "ci_runner", "suite_runner_affinities", "flake_quarantine_events", "remote_build_caches"),
        groups: (["linux_x86_runners", "linux_arm64_runners", "macos_xcode_runners", "windows_msvc_runners", "gpu_cuda_runners", "wasm_headless_runners"], "retired_ubuntu18_runners")
    ),
    (
        NicheSoftwareOps, "tls_cert_leases", "edge certificate renewal automation", "remaining validity days", "staple probe count",
        "cert_lease", "TLS-CERT",
        primary: ("acme_cert_leases", "edge_pop_code", "sni_listener_slot", "cert_serial_ref", "renewal_window_band", "validity_days_left", "hsm_signing_rate", "ocsp_grace_hrs", "skew_tolerance_sec", "renewed_at_utc"),
        child: ("ocsp_staple_checks", "ocsp_chk", "staple_refresh_cnt", "responder_verify_memo", "certificate_state", "stapled_on_date", ["cert_active_serving", "cert_superseded_rotated", "cert_revoked_crl"]),
        leaf: ("san_domain_entries", "san_entry", "wildcard_dns_name", "caa_check_retries", "dns_ttl_seconds", "SAN"),
        aux: ("edge_tls_listeners", "tls_listen", "cert_listener_attachments", "acme_renewal_audit", "pinned_ca_intermediates"),
        groups: (["public_apex_certs", "wildcard_tenant_certs", "mtls_mesh_certs", "webhook_ingress_certs", "cdn_custom_certs", "grpc_gateway_certs"], "expired_staging_certs")
    ),
    (
        NicheSoftwareOps, "dns_zone_sync", "authoritative nameserver zone propagation", "record caching seconds", "zone transfer tally",
        "zone_rec", "DNS-ZONE",
        primary: ("dns_zone_records", "anycast_view_ref", "rrset_order_seq", "fqdn_label_tag", "resolver_horizon_group", "record_ttl_seconds", "million_query_tariff", "soa_refresh_bias_s", "propagation_drift_s", "zone_signed_iso"),
        child: ("axfr_transfer_logs", "axfr_log", "transferred_rr_cnt", "secondary_ns_memo", "axfr_sync_state", "transferred_on_date", ["transfer_in_progress", "transfer_soa_matched", "transfer_tsig_aborted"]),
        leaf: ("dnssec_rrset_sigs", "rrsig_row", "keytag_algo_code", "covered_record_cnt", "sig_validity_hours", "RRSIG"),
        aux: ("authoritative_ns_nodes", "ns_node", "zone_nameserver_delegations", "dnssec_rollover_log", "glue_record_hints"),
        groups: (["external_anycast_zones", "split_vpn_zones", "reverse_arpa_zones", "partner_cname_zones", "canary_traffic_zones", "corp_intranet_zones"], "parked_defensive_zones")
    ),
    (
        NicheSoftwareOps, "etl_watermarks", "streaming lakehouse compaction", "backlog lag ceiling", "compacted file count",
        "etl_cursor", "ETL-MARK",
        primary: ("etl_stream_watermarks", "lake_topic_code", "bucket_shard_idx", "pipeline_dag_ref", "ingest_cadence_tier", "lag_records_ceiling", "shuffle_gib_fee", "late_arrival_bias_s", "checkpoint_drift_s", "compacted_at_utc"),
        child: ("partition_compactions", "part_comp", "merged_parquet_cnt", "spark_driver_memo", "compaction_phase", "compacted_on_date", ["compaction_running", "compaction_committed", "compaction_rolled_back"]),
        leaf: ("parquet_row_groups", "rg_chunk", "column_codec_tag", "spilled_stripe_cnt", "uncompressed_kib", "STRIPE"),
        aux: ("iceberg_catalog_tables", "lake_tbl", "watermark_table_lineage", "watermark_commit_log", "schema_evolution_rules"),
        groups: (["clickstream_bronze_jobs", "orders_silver_jobs", "finance_gold_jobs", "telemetry_hourly_jobs", "cdc_postgres_jobs", "ml_backfill_jobs"], "paused_migration_jobs")
    ),
    (
        NicheSoftwareOps, "gpu_pod_leases", "accelerator cluster scheduling", "reserved memory gigabytes", "fabric health check count",
        "gpu_lease", "GPU-LEASE",
        primary: ("gpu_cluster_leases", "fabric_spine_ref", "node_tray_slot", "slurm_job_barcode", "tensor_queue_cohort", "vram_gib_reserved", "accelerator_hour_rate", "thermal_headroom_c", "clock_throttle_drift", "scheduled_on_iso"),
        child: ("nccl_health_checks", "nccl_chk", "passed_ring_probes", "ib_link_diag_memo", "lease_gang_state", "probed_on_date", ["lease_gang_running", "lease_checkpointed_done", "lease_preempted_evicted"]),
        leaf: ("nvlink_slice_allocs", "nv_slice", "mig_profile_code", "allocated_sm_units", "bandwidth_gbps", "MIG"),
        aux: ("infini_leaf_switches", "ib_switch", "lease_switch_topologies", "scheduler_preempt_log", "rack_pdu_breakers"),
        groups: (["pretrain_megatron_pool", "rlhf_rollout_pool", "bench_harness_pool", "interactive_jupyter_pool", "distill_teacher_pool", "vision_encoder_pool"], "drained_rma_pool")
    ),
    (
        NicheSoftwareOps, "cron_heartbeats", "scheduled job liveness monitoring", "heartbeat grace seconds", "ping receipt count",
        "cron_sched", "CRON-BEAT",
        primary: ("cron_daemon_schedules", "host_fleet_code", "timer_slot_seq", "cron_unit_tag", "liveness_watch_band", "grace_timeout_sec", "pager_dispatch_fee", "ntp_phase_bias_ms", "tick_jitter_drift_ms", "last_pinged_utc"),
        child: ("heartbeat_ping_logs", "ping_log", "received_ping_cnt", "exit_status_memo", "monitor_run_state", "pinged_on_date", ["run_awaiting_finish", "run_zero_exit_ok", "run_deadman_missed"]),
        leaf: ("missed_tick_alerts", "tick_alrt", "escalation_step_code", "notified_oncall_cnt", "ack_latency_secs", "ALERT"),
        aux: ("oncall_pager_rotations", "pager_rot", "schedule_rotation_bindings", "cron_silence_audit", "systemd_timer_overrides"),
        groups: (["nightly_backup_crons", "hourly_billing_crons", "cert_check_crons", "log_rotate_crons", "search_reindex_crons", "digest_mailer_crons"], "disabled_holiday_crons")
    ),
    (
        NicheSoftwareOps, "ratelimit_buckets", "edge traffic token throttling", "refill tokens per second", "throttled drop count",
        "quota_bkt", "RATE-BKT",
        primary: ("token_quota_buckets", "gateway_pop_ref", "route_rule_idx", "client_apikey_code", "traffic_class_group", "refill_tokens_sec", "burst_overage_tariff", "redis_sync_bias_ms", "counter_skew_drift", "rebalanced_on_iso"),
        child: ("throttle_drop_logs", "drop_log", "rejected_req_tally", "limiter_reason_memo", "penalty_box_state", "throttled_on_date", ["window_enforcing", "window_cooled_down", "window_false_positive"]),
        leaf: ("leaky_stage_windows", "win_stage", "sliding_bucket_tag", "subwindow_slices", "burst_ceiling_reqs", "SLICE"),
        aux: ("envoy_route_prefixes", "route_pfx", "bucket_route_attachments", "ratelimit_override_log", "trusted_cidr_bypasses"),
        groups: (["public_graphql_limits", "anon_search_limits", "login_bruteforce_limits", "webhook_ingest_limits", "export_csv_limits", "partner_bulk_limits"], "shadow_dryrun_limits")
    ),
    (
        NicheSoftwareOps, "feature_flag_rules", "experimentation flag targeting", "rollout exposure permille", "rule evaluation tally",
        "flag_rule", "FLAG-RULE",
        primary: ("feature_toggle_rules", "env_stage_code", "precedence_slot_no", "flag_key_handle", "rollout_audience_tier", "exposure_permille_cap", "sdk_stream_fee", "hash_salt_bias", "sample_ratio_drift", "toggled_at_utc"),
        child: ("targeting_decisions", "tgt_dec", "matched_impression_cnt", "bucketing_rule_memo", "experiment_phase", "decided_on_date", ["exp_collecting_data", "exp_shipped_100pct", "exp_killed_guardrail"]),
        leaf: ("segment_predicates", "seg_pred", "attribute_clause_code", "clause_operand_cnt", "match_micros_cost", "CLAUSE"),
        aux: ("holdout_cohorts", "hold_grp", "flag_holdout_exclusions", "flag_mutation_history", "sdk_bootstrap_snapshots"),
        groups: (["checkout_ab_flags", "onboarding_ux_flags", "search_ranker_flags", "pricing_page_flags", "dark_launch_flags", "kill_switch_flags"], "stale_cleanup_flags")
    ),
    (
        NicheSoftwareOps, "dead_letter_queues", "message broker poison redrive", "redrive attempt ceiling", "redrive batch tally",
        "dlq_msg", "DLQ-MSG",
        primary: ("dlq_poison_messages", "broker_vhost_ref", "partition_lane_idx", "correlation_msg_tag", "failure_reason_cohort", "redrive_limit_count", "retention_mb_rate", "visibility_bias_s", "consumer_lag_drift_s", "parked_on_iso"),
        child: ("redrive_batch_logs", "redrive_bch", "replayed_msg_tally", "deserializer_err_memo", "redrive_disposition", "replayed_on_date", ["redrive_queued_retry", "redrive_drained_ok", "redrive_purged_corrupt"]),
        leaf: ("poison_stack_frames", "stk_frame", "exception_class_code", "occurrence_count", "payload_slice_bytes", "EXCEP"),
        aux: ("amqp_consumer_pools", "amqp_pool", "dlq_consumer_subscriptions", "dlq_purge_audit_log", "protobuf_dead_schemas"),
        groups: (["schema_decode_dlq", "downstream_5xx_dlq", "tx_deadlock_dlq", "quota_exceeded_dlq", "missing_fk_dlq", "poison_utf8_dlq"], "archived_incident_dlq")
    ),
    (
        WildGuildAndPhysical, "kiln_pyrometry", "ceramic kiln pyrometry", "soak temperature ceiling", "pyrometer cone reading",
        "kiln_heat", "KILN-LOT",
        primary: ("kiln_sagger_firings", "sagger_zone_code", "hearth_deck_idx", "kiln_lot_barcode", "glaze_atmosphere_band", "soak_ceiling_deg", "propane_burn_tariff", "thermocouple_bias_mv", "pyrometer_drift_mv", "pyro_checked_utc"),
        child: ("pyro_cone_readings", "pyro_cone", "witness_cone_bend", "kiln_sitter_memo", "firing_cycle_state", "cone_logged_date", ["firing_soak_active", "firing_cooled_unloaded", "firing_dunted_scrapped"]),
        leaf: ("glaze_draw_trials", "glaze_try", "celadon_recipe_code", "dipped_tile_count", "oxide_flux_grams", "GLAZE"),
        aux: ("refractory_shelves", "kiln_shelf", "firing_shelf_placements", "pyrometry_calibration_log", "flue_damper_settings"),
        groups: (["stoneware_reduction_lots", "porcelain_ox_lots", "salt_vapor_lots", "wood_anagama_lots", "raku_lustre_lots", "bisque_biscuit_lots"], "retired_test_kiln_lots")
    ),
    (
        WildGuildAndPhysical, "aquifer_pumping", "aquifer borehole pumping", "drawdown head quota", "piezometer sample depth",
        "well_bore", "AQUIFER-WELL",
        primary: ("aquifer_borehole_wells", "basin_tract_ref", "casing_screen_slot", "borehole_well_tag", "aquifer_horizon_group", "drawdown_quota_cm", "kwh_lift_fee", "transducer_zero_bar", "head_sensor_drift_bar", "gauge_verified_iso"),
        child: ("drawdown_gauge_logs", "draw_log", "water_column_cm", "hydrologist_field_memo", "pumping_permit_state", "sounded_on_date", ["well_pumping_steady", "well_recharged_rested", "well_sanded_plugged"]),
        leaf: ("impeller_stage_wears", "imp_stage", "bowl_bronze_code", "pumped_megaliters", "clearance_mils_val", "BOWL"),
        aux: ("recharge_weir_basins", "weir_bsn", "borehole_basin_conduits", "hydrology_permit_log", "chlorination_dosing_skids"),
        groups: (["alluvial_valley_wells", "karst_limestone_wells", "confined_sandstone_wells", "coastal_barrier_wells", "glacial_till_wells", "artesian_ridge_wells"], "capped_monitoring_wells")
    ),
    (
        WildGuildAndPhysical, "stepper_litho", "lithography stepper exposure", "reticle dose target", "overlay metrology count",
        "litho_pass", "LITHO-WAFER",
        primary: ("stepper_reticle_passes", "cleanbay_pod_code", "turret_slot_seq", "wafer_cassette_ref", "illumination_mode_tier", "exposure_dose_mj", "excimer_pulse_rate", "focus_tilt_nm", "stage_overlay_drift_nm", "metrology_synced_utc"),
        child: ("pellicle_dose_checks", "pell_chk", "inspected_field_cnt", "pellicle_haze_memo", "reticle_lot_status", "inspected_on_date", ["lot_exposing_clean", "lot_shipped_etch", "lot_rework_stripped"]),
        leaf: ("wafer_shot_dies", "shot_die", "scribeline_mark_code", "measured_site_cnt", "cd_uniformity_pm", "DIE"),
        aux: ("pellicle_mask_sets", "mask_set", "pass_mask_alignments", "stepper_dose_audit", "wafer_chuck_planarity"),
        groups: (["euv_metal1_lots", "arf_immersion_lots", "krf_implant_lots", "iline_pad_lots", "logic_fin_lots", "sram_bitcell_lots"], "quarantined_scratch_lots")
    ),
    (
        WildGuildAndPhysical, "harbor_pilotage", "harbor quay pilotage", "berth draft allowance", "soundings lead depth",
        "quay_berth", "QUAY-BERTH",
        primary: ("harbor_quay_berthings", "jetty_finger_ref", "bollard_post_idx", "vessel_imo_tag", "tidal_window_cohort", "keel_draft_dm", "tug_escort_tariff", "tide_staff_bias_cm", "sonar_keel_drift_cm", "sounding_logged_iso"),
        child: ("pilotage_sounding_logs", "sound_log", "underkeel_clear_dm", "harbormaster_note", "berthing_clearance", "piloted_on_date", ["berth_moored_working", "berth_sailed_seaward", "berth_weather_aborted"]),
        leaf: ("hawser_mooring_lines", "moor_line", "bollard_horn_code", "tensioned_part_cnt", "working_load_kn", "BOLLARD"),
        aux: ("harbor_tractor_tugs", "harb_tug", "berthing_tug_assignments", "pilotage_movement_log", "fender_chain_inspections"),
        groups: (["panamax_container_calls", "lng_cryogenic_calls", "roro_vehicle_calls", "bulk_grain_calls", "coastal_barge_calls", "research_vessel_calls"], "laidup_anchorage_calls")
    ),
    (
        WildGuildAndPhysical, "cryo_biobank", "cryogenic dewar biobank", "ampoule hold days", "custody seal reading",
        "dewar_rack", "DEWAR-LOT",
        primary: ("biobank_dewar_canisters", "freezer_aisle_code", "cane_sleeve_slot", "ampoule_lot_barcode", "vapor_phase_band", "cryo_hold_days", "ln2_autofill_fee", "rtd_probe_bias_k", "neck_thermal_drift_k", "rtd_audited_utc"),
        child: ("ampoule_custody_checks", "cust_chk", "intact_vial_tally", "cryotech_seal_memo", "canister_custody", "checked_seal_date", ["canister_sealed_ln2", "canister_thawed_issued", "canister_frost_discarded"]),
        leaf: ("aliquot_straw_vials", "straw_vial", "passage_clone_code", "viable_cell_millions", "dmso_cryoprotect_ul", "VIAL"),
        aux: ("biosafety_study_protocols", "irb_proto", "canister_protocol_consents", "biobank_chain_log", "ln2_manifold_solenoids"),
        groups: (["cord_blood_canisters", "car_t_seed_canisters", "organoid_line_canisters", "viral_vector_canisters", "hybridoma_bank_canisters", "ipsc_master_canisters"], "decommissioned_qc_canisters")
    ),
    (
        WildGuildAndPhysical, "crucible_smelt", "induction crucible smelting", "ingot pour mass", "slag assay count",
        "smelt_heat", "SMELT-HEAT",
        primary: ("crucible_ingot_heats", "furnace_bay_ref", "inductor_tap_idx", "ingot_cast_code", "alloy_grade_group", "pour_charge_kg", "flux_addition_rate", "lance_emf_bias_mv", "bath_carbon_drift_pct", "assay_quenched_iso"),
        child: ("ladle_slag_assays", "slag_asy", "spectro_burn_tally", "metallurgist_slag_memo", "heat_disposition", "tapped_on_date", ["heat_refining_molten", "heat_teemed_certified", "heat_offspec_remelted"]),
        leaf: ("billet_strand_cuts", "strand_cut", "tundish_strand_tag", "cut_billet_pieces", "linear_density_kgm", "STRAND"),
        aux: ("refractory_ladle_linings", "ladle_lin", "heat_ladle_campaigns", "foundry_melt_log", "ferroalloy_hopper_bins"),
        groups: (["inconel_turbine_heats", "duplex_marine_heats", "maraging_tool_heats", "austenitic_food_heats", "silicon_core_heats", "beryllium_spring_heats"], "cold_skull_scrap_heats")
    ),
    (
        WildGuildAndPhysical, "penstock_governor", "hydro penstock governor", "wicket gate aperture", "scroll pressure reading",
        "wicket_srv", "PENSTOCK-UNIT",
        primary: ("penstock_wicket_servos", "powerhouse_unit_code", "guide_vane_seq", "governor_spool_tag", "headwater_dispatch_tier", "gate_stroke_mm", "accumulator_oil_fee", "lvdt_null_bias_mm", "pilot_valve_drift_mm", "governor_stroked_utc"),
        child: ("scroll_surge_readings", "surge_rdg", "surge_peak_kpa", "plant_operator_memo", "unit_dispatch_mode", "stroked_on_date", ["turbine_synced_grid", "turbine_motoring_spin", "turbine_tripped_lockout"]),
        leaf: ("runner_vane_pins", "vane_pin", "shear_bushing_code", "grease_shot_cycles", "bearing_play_microns", "VANE"),
        aux: ("transmission_busbars", "grid_bus", "servo_busbar_breakers", "governor_trip_journal", "tailrace_stoplog_slots"),
        groups: (["francis_peaking_units", "kaplan_runriver_units", "pelton_highhead_units", "pumped_storage_units", "blackstart_aux_units", "fishway_bypass_units"], "mothballed_spill_units")
    ),
    (
        WildGuildAndPhysical, "wort_fermenter", "brewhouse lauter fermentation", "wort gravity plato", "sparge titration count",
        "wort_brew", "WORT-BREW",
        primary: ("lauter_wort_kettles", "cellar_tun_ref", "jacket_zone_slot", "wort_grist_barcode", "yeast_pitch_cohort", "extract_plato_milli", "malt_bill_tariff", "hydrometer_bias_plato", "attenuation_drift_plato", "brix_sampled_iso"),
        child: ("sparge_brix_titrations", "brix_tit", "runoff_gravity_pts", "brewmaster_mash_memo", "ferment_vessel_state", "pitched_on_date", ["ferment_krausen_active", "ferment_bright_packaged", "ferment_acetobacter_dumped"]),
        leaf: ("hop_whirlpool_doses", "hop_dose", "cultivar_pellet_code", "addition_bag_kg", "alpha_acid_ibu", "HOP"),
        aux: ("oak_conditioning_foeders", "oak_foed", "brew_foeder_transfers", "cellar_gravity_log", "cip_caustic_cycles"),
        groups: (["pilsner_decoction_brews", "saison_farmhouse_brews", "imperial_stout_brews", "helles_lager_brews", "lambic_turbid_brews", "rauchbier_beech_brews"], "pilot_test_mash_brews")
    ),
    (
        WildGuildAndPhysical, "submarine_ballast", "submersible buoyancy trim control", "trim tank seawater liters", "flood valve actuation count",
        "trim_tank", "BALLAST-TK",
        primary: ("ballast_trim_tanks", "bulkhead_sect_code", "kingston_port_idx", "ballast_vent_ref", "dive_depth_band", "seawater_fill_liters", "hp_air_blow_rate", "inclinometer_bias_deg", "salinity_density_drift", "trim_sounded_utc"),
        child: ("flood_valve_actuations", "flood_act", "metered_flood_liters", "diving_officer_memo", "ballast_valve_state", "actuated_on_date", ["tank_trimmed_neutral", "tank_blown_surfaced", "tank_vent_jammed"]),
        leaf: ("seawater_manifold_legs", "mani_leg", "hull_spool_code", "hydrotest_cycles", "wall_rating_bar", "SPOOL"),
        aux: ("high_pressure_air_banks", "hp_bank", "tank_airbank_manifolds", "buoyancy_trim_log", "cathodic_zinc_anodes"),
        groups: (["forward_bow_tanks", "aft_stern_tanks", "auxiliary_mid_tanks", "negative_dive_tanks", "compensating_hover_tanks", "hard_rescue_tanks"], "drydock_blanked_tanks")
    ),
];
