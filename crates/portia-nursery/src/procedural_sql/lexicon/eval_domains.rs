//! `HeldOutEval` domain lexicon packs (`38` domains across all 3 archetypes).

use super::{DomainLexiconPack, SchemaArchetype, EVAL_DOMAIN_COUNT};

pub(super) static EVAL_DOMAINS: [DomainLexiconPack; EVAL_DOMAIN_COUNT] = domain_roots![
    (
        CanonicalApp, "mercantile_orders", "mercantile buyer fulfillment", "credit line dollars", "purchase order quantity",
        "buyer_acct", "BUYER-ORD",
        primary: ("wholesale_customers", "territory_div_ref", "ledger_tier_slot", "buyer_lookup_ref", "loyalty_bracket_band", "credit_ceiling_usd", "fulfillment_pack_cost", "rebate_accrual_offset", "balance_aging_drift", "kyc_verified_iso"),
        child: ("purchase_orders", "purch_ord", "ordered_case_qty", "credit_desk_remark", "order_fulfillment_state", "po_issued_date", ["po_picking_warehouse", "po_invoiced_delivered", "po_cancelled_backorder"]),
        leaf: ("order_line_items", "ord_line", "catalog_sku_tag", "shipped_carton_qty", "wholesale_unit_cents", "SKU"),
        aux: ("freight_forwarding_docks", "dock_lane", "customer_dock_allocations", "buyer_credit_changelog", "trade_tariff_schedules"),
        groups: (["national_chain_buyers", "regional_grocer_buyers", "independent_shop_buyers", "hospitality_group_buyers", "duty_free_port_buyers", "institutional_coop_buyers"], "delisted_insolvent_buyers")
    ),
    (
        CanonicalApp, "org_directory", "enterprise directory provisioning", "licensed seat allocation", "active membership count",
        "org_entity", "ORG-DIR",
        primary: ("tenant_organizations", "residency_region_code", "directory_shard_idx", "org_domain_handle", "plan_edition_tier", "licensed_seat_cap", "scim_sync_tariff", "trueup_prorate_offset", "active_mau_drift", "provisioned_at_utc"),
        child: ("org_memberships", "org_memb", "provisioned_seat_cnt", "admin_grant_remark", "membership_standing", "joined_org_date", ["seat_scim_synced", "seat_offboarded_clean", "seat_deprovision_orphaned"]),
        leaf: ("role_permission_grants", "perm_grt", "rbac_policy_ref", "inherited_group_cnt", "session_max_hours", "RBAC"),
        aux: ("saml_trust_federations", "saml_fed", "org_federation_links", "directory_scim_audit", "custom_domain_txt_checks"),
        groups: (["fortune_global_orgs", "midmarket_tech_orgs", "healthcare_hipaa_orgs", "public_sector_orgs", "fintech_regulated_orgs", "nonprofit_alumni_orgs"], "churned_archive_orgs")
    ),
    (
        CanonicalApp, "catalog_inventory", "merchandise stock replenishment", "sellable units on hand", "lot bin count",
        "cat_sku", "CAT-SKU",
        primary: ("product_catalog_skus", "depot_hub_ref", "bin_shelf_seq", "merchant_upc_code", "seasonality_velocity_group", "on_hand_units_val", "carrying_pallet_fee", "shrinkage_reserve_pct", "leadtime_variance_d", "cycle_counted_iso"),
        child: ("inventory_bin_lots", "inv_lot", "counted_bin_units", "receiver_damage_remark", "stock_lot_disposition", "received_lot_date", ["lot_available_pick", "lot_depleted_sold", "lot_quarantined_recalled"]),
        leaf: ("supplier_reorder_lines", "reord_ln", "vendor_part_ref", "replenish_case_qty", "landed_duty_cents", "REPL"),
        aux: ("regional_fulfillment_depots", "ful_depot", "sku_depot_stockings", "inventory_shrink_audit", "hazmat_storage_classes"),
        groups: (["apparel_core_skus", "footwear_seasonal_skus", "homeware_fragile_skus", "coldchain_perish_skus", "oversized_freight_skus", "private_label_skus"], "discontinued_clearance_skus")
    ),
    (
        CanonicalApp, "hr_timeoff", "workforce leave administration", "accrued leave hours", "requested leave days",
        "staff_emp", "EMP-PTO",
        primary: ("workforce_employees", "office_campus_code", "dept_unit_slot", "workday_badge_tag", "exempt_grade_cohort", "pto_hours_balance", "payroll_burden_cost", "carryover_hours_offset", "timesheet_rounding_h", "hired_date_utc"),
        child: ("pto_leave_requests", "pto_req", "requested_leave_hrs", "manager_coverage_remark", "leave_approval_status", "leave_filed_date", ["leave_pending_manager", "leave_taken_posted", "leave_withdrawn_cancelled"]),
        leaf: ("accrual_pay_entries", "accr_ent", "pay_period_code", "credited_minutes_qty", "hourly_accrual_mills", "PAY"),
        aux: ("statutory_holiday_calendars", "hol_sched", "employee_calendar_enrollments", "timeoff_balance_ledger", "collective_bargain_rules"),
        groups: (["salaried_eng_staff", "field_service_staff", "nursing_shift_staff", "union_warehouse_staff", "parttime_retail_staff", "expat_rotational_staff"], "alumni_separated_staff")
    ),
    (
        CanonicalApp, "code_hosting", "source control collaboration", "concurrent review limit", "open patch count",
        "repo_proj", "REPO-PR",
        primary: ("git_repositories", "forge_namespace_ref", "mirror_replica_idx", "repo_clone_ref", "visibility_policy_band", "open_pr_limit_val", "lfs_bandwidth_rate", "coverage_delta_pct", "merge_queue_drift_m", "last_pushed_iso"),
        child: ("pull_requests", "pull_req", "changed_file_tally", "reviewer_verdict_remark", "pr_merge_state", "pr_opened_date", ["awaiting_code_review", "merged_into_trunk", "closed_unmerged_stale"]),
        leaf: ("diff_review_comments", "rev_cmt", "diff_hunk_anchor", "commented_line_span", "nitpick_severity_pts", "HUNK"),
        aux: ("code_owner_teams", "owner_tm", "repo_codeowner_stewardships", "repo_governance_audit", "branch_protection_rulesets"),
        groups: (["public_oss_repos", "core_monorepo_libs", "client_sdk_repos", "infra_terraform_repos", "security_advisory_repos", "firmware_bsp_repos"], "archived_readonly_repos")
    ),
    (
        CanonicalApp, "newsletter_audience", "editorial mailing distribution", "deliverability score points", "issue dispatch count",
        "sub_reader", "SUB-MAIL",
        primary: ("newsletter_subscribers", "publication_list_code", "digest_edition_slot", "recipient_hash_tag", "engagement_recency_tier", "deliverability_score", "cpm_sponsor_cost", "open_rate_lift_pct", "unsubscribe_drift_pct", "double_optin_utc"),
        child: ("issue_dispatches", "iss_disp", "delivered_issue_cnt", "postmaster_bounce_remark", "dispatch_mail_status", "dispatched_issue_date", ["mail_queued_mta", "mail_inbox_opened", "mail_hard_bounced"]),
        leaf: ("tracked_link_clicks", "clk_evt", "utm_campaign_ref", "unique_click_tally", "sponsor_cpc_cents", "UTM"),
        aux: ("editorial_column_lists", "ed_list", "subscriber_column_preferences", "consent_gdpr_changelog", "dkim_feedback_loops"),
        groups: (["daily_briefing_readers", "paid_patron_readers", "weekend_essay_readers", "podcast_digest_readers", "press_comp_readers", "student_discounted_readers"], "suppressed_bounced_readers")
    ),
    (
        CanonicalApp, "cloud_metering", "hosted consumption rating", "committed usage units", "metered sample count",
        "ten_meter", "TEN-MTR",
        primary: ("metered_cloud_tenants", "cell_stamp_ref", "isolation_ring_seq", "tenant_external_code", "commit_bracket_group", "included_units_cap", "overage_unit_fee", "prepaid_drawdown_offset", "metering_lag_drift_s", "contract_started_iso"),
        child: ("usage_meter_rollups", "usg_mtr", "billable_unit_sum", "rating_engine_remark", "billing_window_status", "rated_window_date", ["window_accumulating", "window_invoiced_final", "window_credited_disputed"]),
        leaf: ("rated_resource_spans", "res_span", "sku_dimension_ref", "consumed_core_secs", "unit_rate_micros", "DIM"),
        aux: ("committed_spend_contracts", "spend_ctr", "tenant_contract_drawdowns", "metering_adjustment_log", "marketplace_private_offers"),
        groups: (["paygo_startup_tenants", "annual_commit_tenants", "multi_year_ela_tenants", "reseller_channel_tenants", "sovereign_cloud_tenants", "design_partner_tenants"], "terminated_churn_tenants")
    ),
    (
        CanonicalApp, "vendor_payouts", "supplier disbursement settlement", "approved payable cents", "payout batch count",
        "vend_payee", "VEND-PAY",
        primary: ("supplier_payees", "clearing_rail_code", "beneficiary_bank_idx", "payee_iban_ref", "settlement_net_cohort", "payable_cents_total", "swift_wire_tariff", "fx_spread_offset_bp", "reserve_hold_drift_bp", "w8_verified_utc"),
        child: ("payout_transfers", "pay_xfer", "settled_invoice_cnt", "treasury_clearing_remark", "transfer_wire_state", "value_settled_date", ["wire_submitted_ach", "wire_cleared_beneficiary", "wire_returned_nsf"]),
        leaf: ("remittance_vouchers", "remit_vch", "invoice_memo_ref", "withheld_tax_bps", "gross_line_cents", "INV"),
        aux: ("correspondent_nostro_banks", "nostro_bk", "payee_correspondent_routes", "treasury_sanctions_log", "tax_withholding_treaties"),
        groups: (["domestic_ach_suppliers", "sepa_euro_suppliers", "swift_apac_suppliers", "marketplace_creator_payees", "freight_carrier_payees", "utility_landlord_payees"], "ofac_blocked_payees")
    ),
    (
        CanonicalApp, "lms_registrar", "academic curriculum registrar", "section enrollment cap", "registered learner count",
        "crs_offer", "CRS-ENR",
        primary: ("academic_courses", "faculty_dept_ref", "semester_term_slot", "syllabus_catalog_tag", "degree_track_band", "seat_enrollment_cap", "tuition_credit_cost", "curve_adjustment_pts", "attendance_drift_pct", "catalog_published_iso"),
        child: ("student_enrollments", "stu_enr", "completed_module_cnt", "advisor_petition_remark", "enrollment_standing", "matriculated_date", ["enrolled_for_credit", "transcript_grade_posted", "withdrawn_drop_period"]),
        leaf: ("rubric_assessments", "rub_asmt", "assignment_prompt_ref", "earned_rubric_pts", "weight_percent_bp", "EXAM"),
        aux: ("accreditation_competencies", "comp_std", "course_competency_mappings", "registrar_grade_audit", "classroom_av_bookings"),
        groups: (["undergrad_core_courses", "grad_seminar_courses", "lab_practicum_courses", "continuing_ed_courses", "honors_thesis_courses", "residency_rot_courses"], "retired_curriculum_courses")
    ),
    (
        CanonicalApp, "clinic_scheduling", "outpatient care scheduling", "allocated visit minutes", "completed visit count",
        "pt_chart", "CLN-VIS",
        primary: ("outpatient_charts", "clinic_pavilion_code", "exam_suite_seq", "mrn_chart_ref", "triage_acuity_tier", "visit_minutes_alloc", "copay_schedule_fee", "vitals_baseline_offset", "waitroom_drift_min", "intake_checked_utc"),
        child: ("appointment_visits", "appt_vis", "billed_procedure_cnt", "triage_nurse_remark", "encounter_chart_state", "encounter_on_date", ["visit_roomed_active", "visit_signed_coded", "visit_noshow_cancelled"]),
        leaf: ("treatment_order_sets", "ord_set", "cpt_procedure_code", "administered_dose_qty", "reimburse_rvu_units", "CPT"),
        aux: ("attending_care_panels", "care_pnl", "chart_panel_assignments", "hipaa_breakglass_audit", "sterile_tray_inventories"),
        groups: (["primary_adult_charts", "pediatric_well_charts", "cardiology_followup_charts", "ortho_rehab_charts", "telehealth_urgent_charts", "infusion_oncology_charts"], "transferred_inactive_charts")
    ),
    (
        NicheSoftwareOps, "k8s_autoscale", "workload horizontal autoscaling", "max replica ceiling", "scale decision count",
        "hpa_pol", "K8S-HPA",
        primary: ("k8s_hpa_policies", "kube_namespace_ref", "deployment_pool_slot", "workload_target_ref", "qos_priority_band", "max_replica_ceiling", "vcpu_millicore_cost", "cpu_target_offset_pct", "cooldown_window_drift_s", "reconciled_on_iso"),
        child: ("replica_scale_events", "scale_evt", "desired_pod_delta", "autoscaler_metric_remark", "scale_actuation_state", "scaled_event_date", ["scale_stabilizing", "scale_converged_ready", "scale_thrash_aborted"]),
        leaf: ("pod_oom_incidents", "oom_inc", "container_image_tag", "killed_worker_pids", "peak_rss_megabytes", "OOM"),
        aux: ("karpenter_node_pools", "node_pool", "hpa_nodepool_placements", "autoscaler_policy_audit", "pod_disruption_budgets"),
        groups: (["stateless_api_workloads", "grpc_ingress_workloads", "celery_queue_workloads", "triton_infer_workloads", "websocket_edge_workloads", "cron_batch_workloads"], "cordoned_canary_workloads")
    ),
    (
        NicheSoftwareOps, "kafka_lag_monitors", "commit log consumer group lag", "uncommitted message lag", "rebalance generation count",
        "kfk_grp", "KFK-GRP",
        primary: ("consumer_group_offsets", "stream_cluster_code", "topic_part_idx", "consumer_client_tag", "retention_sla_tier", "uncommitted_msg_lag", "ingress_mib_rate", "commit_skew_offset_ms", "isr_shrink_drift_s", "offset_committed_utc"),
        child: ("rebalance_epochs", "rebal_ep", "assigned_partition_cnt", "coordinator_join_remark", "rebalance_protocol_state", "rebalanced_epoch_date", ["group_joining_sync", "group_stable_consuming", "group_fenced_zombie"]),
        leaf: ("partition_isr_slices", "isr_slc", "broker_leader_ref", "unflushed_segment_cnt", "highwater_lag_msgs", "ISR"),
        aux: ("schema_registry_subjects", "avro_subj", "consumer_subject_contracts", "offset_reset_changelog", "broker_rack_awareness"),
        groups: (["payments_cdc_consumers", "fraud_score_consumers", "search_index_consumers", "audit_archive_consumers", "push_notify_consumers", "metrics_rollup_consumers"], "decommissioned_v1_consumers")
    ),
    (
        NicheSoftwareOps, "cdn_purge_queues", "edge cache surrogate invalidation", "invalidated surrogate paths", "edge acknowledgment count",
        "purge_job", "CDN-PRG",
        primary: ("cdn_invalidation_jobs", "cdn_property_ref", "shield_tier_seq", "surrogate_key_code", "cache_control_group", "purged_path_count", "invalidation_req_fee", "stale_grace_offset_s", "origin_ttfb_drift_ms", "purge_broadcast_iso"),
        child: ("edge_purge_acks", "purge_ack", "flushed_pop_count", "anycast_pop_remark", "invalidation_wave_state", "pop_acked_date", ["purge_fanout_inflight", "purge_quorum_complete", "purge_superseded_stale"]),
        leaf: ("surrogate_tag_keys", "surr_tag", "vary_header_token", "evicted_object_cnt", "reclaimed_cache_mb", "TAG"),
        aux: ("origin_shield_clusters", "shld_cls", "purge_shield_routings", "cdn_config_audit_log", "brotli_dictionary_packs"),
        groups: (["static_asset_purges", "media_hls_purges", "storefront_price_purges", "breaking_news_purges", "api_graphql_purges", "firmware_ota_purges"], "expired_campaign_purges")
    ),
    (
        NicheSoftwareOps, "oauth_jwk_rotations", "federated signing key rotation", "signing key lifetime hours", "token introspection count",
        "jwk_key", "OIDC-JWK",
        primary: ("oidc_signing_keys", "issuer_realm_code", "keyset_ring_slot", "thumbprint_kid_ref", "cipher_curve_cohort", "key_lifetime_hours", "verify_rpc_tariff", "nbf_leeway_offset_s", "jwks_cache_drift_s", "key_activated_utc"),
        child: ("token_introspections", "tok_intr", "validated_jwt_tally", "relying_party_remark", "key_rollover_phase", "introspected_date", ["jwk_active_signing", "jwk_verify_only_retired", "jwk_emergency_revoked"]),
        leaf: ("relying_audience_claims", "aud_clm", "client_aud_uri", "minted_assertion_cnt", "skew_allowance_secs", "AUD"),
        aux: ("federated_sp_clients", "sp_clnt", "jwk_client_trust_pins", "oidc_key_ceremony_log", "pkce_verifier_policies"),
        groups: (["ed25519_access_keys", "es256_idtoken_keys", "rs256_legacy_keys", "ps384_fapi_keys", "m2m_workload_keys", "dpop_bound_keys"], "scrubbed_compromised_keys")
    ),
    (
        NicheSoftwareOps, "db_vacuum_leases", "storage heap bloat reclamation", "dead tuple threshold", "archived segment count",
        "vac_run", "VAC-REL",
        primary: ("autovacuum_table_runs", "primary_cluster_ref", "relfilenode_idx", "relation_oid_tag", "freeze_age_band", "dead_tuple_threshold", "iops_throttle_cost", "fillfactor_offset_pct", "xid_burn_drift_k", "vacuum_finished_iso"),
        child: ("wal_segment_archives", "wal_seg", "reclaimed_page_cnt", "checkpointer_io_remark", "vacuum_worker_state", "wal_archived_date", ["vacuum_scanning_heap", "vacuum_index_cleaned", "vacuum_lock_cancelled"]),
        leaf: ("bloat_sample_pages", "bloat_pg", "fork_toast_kind", "dead_line_pointers", "free_space_bytes", "FORK"),
        aux: ("nvme_tablespace_mounts", "tbs_mnt", "vacuum_tablespace_quotas", "wraparound_guard_log", "pgstat_progress_snapshots"),
        groups: (["hot_ledger_tables", "append_event_tables", "jsonb_doc_tables", "queue_outbox_tables", "session_ephem_tables", "spatial_gist_tables"], "dropped_partition_tables")
    ),
    (
        NicheSoftwareOps, "waf_ip_blocks", "perimeter botnet mitigation", "blocked packet threshold", "challenge trigger count",
        "waf_ban", "WAF-BAN",
        primary: ("waf_mitigation_bans", "perimeter_vip_code", "ruleset_phase_slot", "ja3_signature_ref", "threat_score_tier", "blocked_pkt_threshold", "scrub_gbps_fee", "false_pos_offset_bp", "syn_rate_drift_kpps", "mitigated_at_utc"),
        child: ("asn_challenge_hits", "asn_hit", "solved_turnstile_cnt", "soc_analyst_remark", "mitigation_rule_state", "challenged_on_date", ["ban_actively_dropping", "ban_expired_released", "ban_whitelisted_fp"]),
        leaf: ("ja3_tls_fingerprints", "ja3_row", "cipher_grease_hash", "matched_edge_reqs", "anomaly_weight_pts", "JA3"),
        aux: ("anycast_scrub_centers", "scrb_ctr", "ban_scrub_announcements", "waf_falsepos_appeals", "geoip_sanction_feeds"),
        groups: (["credential_stuff_bans", "layer7_flood_bans", "scraper_headless_bans", "sql_probe_bans", "carding_checkout_bans", "ntp_amp_bans"], "aged_out_botnet_bans")
    ),
    (
        NicheSoftwareOps, "search_shard_merges", "inverted index segment merging", "segment doc ceiling", "merge pass count",
        "idx_shard", "SRCH-SHD",
        primary: ("lucene_index_shards", "search_alias_ref", "replica_tier_seq", "shard_routing_code", "refresh_interval_group", "segment_doc_ceiling", "nvme_merge_rate", "bm25_boost_offset", "query_p95_drift_ms", "translog_flushed_iso"),
        child: ("segment_merge_tasks", "mrg_task", "compacted_doc_tally", "merge_scheduler_remark", "merge_execution_state", "merged_seg_date", ["merge_throttled_io", "merge_compound_sealed", "merge_aborted_diskfull"]),
        leaf: ("posting_list_blocks", "post_blk", "analyzer_field_tag", "term_dict_entries", "posting_bytes_kib", "TERM"),
        aux: ("vector_hnsw_graphs", "hnsw_idx", "shard_graph_co_locations", "index_reopen_changelog", "synonym_stemmer_dicts"),
        groups: (["product_title_shards", "log_observability_shards", "code_symbol_shards", "support_kb_shards", "geo_places_shards", "autocomplete_edge_shards"], "closed_snapshot_shards")
    ),
    (
        NicheSoftwareOps, "build_artifact_gc", "container layer garbage collection", "unreferenced layer megabytes", "blob sweep count",
        "oci_man", "OCI-IMG",
        primary: ("oci_image_manifests", "registry_repo_code", "platform_arch_idx", "oci_digest_ref", "immutability_policy_cohort", "reclaimable_layer_mb", "object_put_tariff", "dedup_ratio_offset", "pull_cache_drift_pct", "gc_swept_at_utc"),
        child: ("blob_layer_digests", "blob_lyr", "unreferenced_blob_cnt", "notary_cosign_remark", "layer_gc_disposition", "swept_blob_date", ["blob_marked_roots", "blob_reclaimed_freed", "blob_pinned_retained"]),
        leaf: ("sbom_package_entries", "sbom_pkg", "purl_license_code", "transitive_dep_cnt", "unpacked_size_kib", "PURL"),
        aux: ("harbor_pull_mirrors", "reg_mirr", "manifest_mirror_replications", "registry_gc_audit_log", "cosign_attestation_keys"),
        groups: (["prod_distroless_imgs", "ci_builder_imgs", "cuda_runtime_imgs", "helm_chart_imgs", "wasm_component_imgs", "debug_sidecar_imgs"], "untagged_dangling_imgs")
    ),
    (
        NicheSoftwareOps, "feature_store_sync", "low-latency feature materialization", "freshness staleness seconds", "backfill partition count",
        "feat_view", "FEAT-VW",
        primary: ("online_feature_views", "entity_join_ref", "serving_shard_slot", "feature_group_tag", "freshness_sla_band", "staleness_budget_sec", "redis_lookup_cost", "training_skew_offset", "psi_distribution_drift", "materialized_on_iso"),
        child: ("point_in_time_joins", "pit_join", "backfilled_entity_cnt", "steward_drift_remark", "materialization_state", "backfilled_pit_date", ["sync_streaming_live", "sync_snapshot_sealed", "sync_schema_broken"]),
        leaf: ("embedding_dim_slices", "emb_slc", "quantizer_subspace_ref", "non_null_vector_cnt", "norm_l2_milli", "EMB"),
        aux: ("model_serving_endpoints", "mdl_endp", "feature_endpoint_consumers", "feature_lineage_audit", "offline_parquet_sinks"),
        groups: (["fraud_velocity_views", "recsys_session_views", "churn_propensity_views", "eta_dispatch_views", "ltv_bidding_views", "credit_underwrite_views"], "deprecated_v0_views")
    ),
    (
        NicheSoftwareOps, "secret_vault_leases", "envelope key lease rotation", "lease renewal seconds", "unwrap audit count",
        "kms_lease", "KMS-LSE",
        primary: ("kms_envelope_leases", "vault_mount_code", "keyring_ver_seq", "kek_arn_handle", "fips_boundary_tier", "lease_ttl_sec_cap", "decrypt_call_fee", "seal_entropy_offset", "lease_renew_drift_s", "unsealed_at_utc"),
        child: ("key_unwrap_audits", "unwr_aud", "dek_unwrap_count", "custodian_quorum_remark", "lease_revocation_state", "unwrapped_on_date", ["lease_bound_workload", "lease_expired_clean", "lease_revoked_seal"]),
        leaf: ("shamir_seal_shares", "seal_shr", "yubikey_holder_tag", "threshold_weight_cnt", "ceremony_epoch_ver", "SHARE"),
        aux: ("pkcs11_hsm_partitions", "hsm_part", "lease_hsm_wrapping_slots", "vault_root_audit_log", "transit_convergent_salts"),
        groups: (["db_master_leases", "pii_column_leases", "jwt_pepper_leases", "s3_sse_leases", "backup_gpg_leases", "webhook_hmac_leases"], "zeroized_escrow_leases")
    ),
    (
        NicheSoftwareOps, "grpc_circuit_breakers", "service mesh outlier ejection", "max pending requests", "ejected host count",
        "mesh_cls", "MESH-CLS",
        primary: ("envoy_upstream_clusters", "mesh_az_ref", "listener_port_idx", "spiffe_service_ref", "breaker_policy_group", "max_pending_reqs", "cross_az_gb_cost", "hedged_timeout_offset_ms", "success_rate_drift_bp", "outlier_swept_iso"),
        child: ("outlier_ejection_events", "ejct_evt", "ejected_endpoint_cnt", "xds_control_remark", "breaker_trip_state", "ejected_on_date", ["breaker_half_open", "breaker_closed_healthy", "breaker_forced_open"]),
        leaf: ("retry_budget_routes", "rtry_rte", "grpc_method_path", "retried_status_cnt", "per_try_timeout_ms", "RPC"),
        aux: ("spiffe_trust_bundles", "spif_bnd", "cluster_mtls_identities", "mesh_breaker_changelog", "tap_pcap_filters"),
        groups: (["checkout_rpc_upstreams", "authz_opa_upstreams", "ledger_write_upstreams", "catalog_read_upstreams", "geo_lookup_upstreams", "mailer_async_upstreams"], "blackholed_drain_upstreams")
    ),
    (
        NicheSoftwareOps, "object_lifecycle_tiers", "cold archive object tiering", "transition age days", "aborted upload count",
        "tier_rule", "OBJ-TIER",
        primary: ("glacier_transition_rules", "storage_vault_code", "prefix_filter_slot", "bucket_policy_tag", "glacier_class_cohort", "transition_age_days", "restore_tib_rate", "early_delete_offset_d", "replication_rpo_drift_m", "transitioned_at_utc"),
        child: ("multipart_abort_scans", "mp_scan", "reclaimed_part_cnt", "lifecycle_daemon_remark", "transition_batch_state", "scanned_parts_date", ["tiering_thaw_active", "tiering_deep_archived", "tiering_worm_aborted"]),
        leaf: ("checksum_manifest_objs", "chk_obj", "sha256_tree_tag", "striped_chunk_cnt", "glacier_restore_hrs", "TREE"),
        aux: ("worm_compliance_holds", "worm_hld", "rule_compliance_retentions", "bucket_tiering_audit", "cross_region_buckets"),
        groups: (["audit_parquet_rules", "radiology_dicom_rules", "cctv_footage_rules", "db_wal_archive_rules", "legal_ediscovery_rules", "raw_lidar_rules"], "deleted_scratch_rules")
    ),
    (
        NicheSoftwareOps, "mobile_crash_symbolicate", "native crash stack symbolication", "impacted device count", "symbolicated frame count",
        "crash_cls", "DSYM-CRS",
        primary: ("dsym_crash_clusters", "bundle_app_ref", "abi_slice_seq", "build_uuid_code", "os_sdk_release_band", "impacted_devices_val", "symbol_store_tariff", "crash_free_offset_bp", "anr_rate_drift_bp", "symbolicated_on_iso"),
        child: ("minidump_stack_frames", "dmp_frm", "resolved_inline_cnt", "dwarf_unwind_remark", "crash_triage_state", "unwound_dump_date", ["crash_regressed_open", "crash_patched_verified", "crash_corrupt_minidump"]),
        leaf: ("dsym_upload_bundles", "dsym_bnd", "macho_arch_slice", "stripped_symbol_cnt", "dwarf_section_mib", "ARCH"),
        aux: ("testflight_beta_tracks", "beta_trk", "crash_track_regressions", "symbol_upload_audit", "proguard_mapping_files"),
        groups: (["ios_arm64_crashes", "android_ndk_crashes", "watchos_bg_crashes", "tvos_metal_crashes", "flutter_isolate_crashes", "react_hermes_crashes"], "obsolete_armv7_crashes")
    ),
    (
        NicheSoftwareOps, "payment_idempotency", "card acquiring idempotency locks", "authorized settlement cents", "acquirer receipt count",
        "idemp_lck", "PSP-IDMP",
        primary: ("idempotency_key_locks", "merchant_mid_code", "terminal_lane_idx", "idempotency_tok_ref", "card_network_tier", "authorized_cents_val", "interchange_bps_cost", "auth_hold_offset_hrs", "settlement_fx_drift_bp", "captured_at_utc"),
        child: ("psp_capture_receipts", "psp_rcpt", "settled_batch_cents", "acquirer_iso8583_remark", "capture_lock_state", "captured_batch_date", ["auth_hold_reserved", "capture_settled_cleared", "auth_voided_reversed"]),
        leaf: ("chargeback_representments", "chbk_row", "reason_iso_code", "evidence_doc_cnt", "disputed_amount_cents", "CHBK"),
        aux: ("acquirer_bin_routings", "bin_rte", "lock_acquirer_cascades", "psp_idempotency_audit", "three_ds_directory_certs"),
        groups: (["visa_credit_locks", "mastercard_debit_locks", "amex_corporate_locks", "applepay_token_locks", "sepa_instant_locks", "pix_qrcode_locks"], "expired_preauth_locks")
    ),
    (
        WildGuildAndPhysical, "museum_conservation", "museum plinth conservation", "vitrine humidity setpoint", "hygrometer audit count",
        "plinth_mnt", "PLINTH-ART",
        primary: ("conservation_plinth_mounts", "gallery_wing_ref", "plinth_pedestal_slot", "accession_cat_ref", "curatorial_climate_band", "rh_setpoint_permille", "silica_regen_cost", "hygro_zero_offset_rh", "hygro_span_drift_rh", "recalibrated_on_iso"),
        child: ("vitrine_hygro_audits", "hygro_aud", "logged_rh_permille", "conservator_case_remark", "vitrine_seal_state", "hygro_checked_date", ["vitrine_sealed_stable", "vitrine_rotated_vault", "vitrine_gasket_breached"]),
        leaf: ("desiccant_cassette_trays", "desic_try", "silica_gel_grade", "conditioned_brick_cnt", "moisture_uptake_grams", "SILICA"),
        aux: ("traveling_loan_exhibits", "loan_exh", "plinth_exhibit_loans", "curatorial_condition_log", "uv_lux_dosimeters"),
        groups: (["papyrus_scroll_plinths", "bronze_patina_plinths", "oil_panel_plinths", "ivory_carving_plinths", "lacquer_screen_plinths", "tapestry_linen_plinths"], "crated_deaccession_plinths")
    ),
    (
        WildGuildAndPhysical, "botanical_seedbank", "botanical seedlot vault", "seedlot viability score", "sprout tray count",
        "seed_vlt", "SEEDLOT-TAX",
        primary: ("seedbank_accession_vaults", "coldroom_aisle_code", "shelf_cubby_idx", "taxon_seedlot_tag", "dormancy_regime_group", "viability_score_milli", "desiccation_jar_fee", "moisture_zero_offset_pct", "equilibrium_drift_pct", "viability_assayed_utc"),
        child: ("germination_tray_audits", "germ_aud", "sprouted_radicle_cnt", "botanist_assay_remark", "seedlot_viability_state", "plated_agar_date", ["seedlot_cryo_banked", "seedlot_regenerated_fresh", "seedlot_mold_culled"]),
        leaf: ("herbarium_voucher_sheets", "vouch_sht", "collector_flora_code", "pressed_specimen_cnt", "elevation_collected_m", "FLORA"),
        aux: ("endemic_biome_expeditions", "biome_exp", "seedvault_expedition_origins", "phytosanitary_permit_log", "scarification_protocols"),
        groups: (["alpine_tundra_seedlots", "arid_steppe_seedlots", "coastal_dune_seedlots", "cloud_orchid_seedlots", "wild_cereal_seedlots", "bog_carnivore_seedlots"], "exhausted_historic_seedlots")
    ),
    (
        WildGuildAndPhysical, "anechoic_acoustics", "anechoic wedge chamber", "wedge absorption rating", "impulse decay frames",
        "anech_rig", "ANECHOIC-RIG",
        primary: ("anechoic_wedge_chambers", "chamber_quad_ref", "mic_boom_seq", "transducer_rig_code", "cutoff_octave_cohort", "absorption_alpha_milli", "pistonphone_ref_rate", "preamp_zero_offset_db", "capsule_drift_db", "pistonphone_checked_iso"),
        child: ("impulse_decay_sweeps", "imp_swp", "captured_ir_frames", "acoustician_sweep_remark", "chamber_cert_state", "swept_sine_date", ["chamber_quiet_certified", "chamber_archived_iso3745", "chamber_ambient_contaminated"]),
        leaf: ("octave_band_splines", "oct_spl", "third_octave_hz_tag", "averaged_mic_positions", "freefield_dev_centidb", "OCT"),
        aux: ("condenser_mic_capsules", "mic_cap", "chamber_capsule_calibrations", "acoustic_traceability_log", "fiberglass_wedge_batches"),
        groups: (["hemi_automotive_rigs", "full_aero_rigs", "hearing_aid_rigs", "sonar_tank_rigs", "loudspeaker_polar_rigs", "ultrasonic_mems_rigs"], "dismantled_legacy_rigs")
    ),
    (
        WildGuildAndPhysical, "postal_conveyor", "postal sorting conveyor", "chute parcel capacity", "scanner tally count",
        "chute_ln", "CHUTE-LANE",
        primary: ("sorting_chute_allocations", "mezzanine_aisle_code", "diverter_spur_slot", "routing_zip_ref", "dispatch_cutoff_tier", "tote_capacity_units", "oversize_surcharge_cost", "scale_zero_offset_g", "loadcell_drift_g", "scale_tared_at_utc"),
        child: ("diverter_scan_tickets", "div_tkt", "inducted_parcel_cnt", "sort_lead_jam_remark", "chute_dispatch_state", "inducted_wave_date", ["chute_inducting_live", "chute_sealed_trucked", "chute_jammed_recirc"]),
        leaf: ("tote_bag_manifests", "tote_man", "airway_uld_code", "strapped_tray_qty", "gross_tare_grams", "ULD"),
        aux: ("sectional_hub_trunks", "hub_trnk", "chute_trunk_dispatches", "postal_custody_scan_log", "ocr_camera_calibrations"),
        groups: (["priority_air_chutes", "registered_insured_chutes", "flat_magazine_chutes", "small_packet_chutes", "customs_bonded_chutes", "rural_star_chutes"], "bypassed_maint_chutes")
    ),
    (
        WildGuildAndPhysical, "textile_dyehouse", "textile mordant dyehouse", "liquor bath volume", "swatch spectrophotometer count",
        "dye_bath", "DYEVAT-BOLT",
        primary: ("dyehouse_mordant_baths", "vat_gallery_ref", "jet_beck_idx", "fabric_bolt_tag", "fastness_grade_band", "liquor_volume_liters", "mordant_reagent_tariff", "ph_probe_offset_mv", "chroma_delta_drift", "buffer_standardized_iso"),
        child: ("swatch_colorimetry_runs", "swch_run", "cie_lab_readings", "colorist_shade_remark", "dyebath_exhaust_state", "struck_shade_date", ["bath_simmering_exhaust", "bath_rinsed_shade_ok", "bath_streaked_stripped"]),
        leaf: ("pigment_dosing_additions", "pig_add", "chromophore_lot_ref", "dispensed_gram_qty", "bath_temp_celsius", "DYE"),
        aux: ("greige_loom_weaves", "loom_wv", "dyebath_weave_recipes", "colorfastness_crock_log", "effluent_neutralizer_tanks"),
        groups: (["indigo_hank_baths", "madder_wool_baths", "cochineal_silk_baths", "weld_linen_baths", "reactive_twill_baths", "acid_cashmere_baths"], "dumped_offshade_baths")
    ),
    (
        WildGuildAndPhysical, "spectrometer_optics", "echelle grating spectrometer", "slit photon quota", "bolometer line count",
        "grat_chan", "GRATING-CH",
        primary: ("echelle_grating_channels", "photon_bench_code", "turret_groove_seq", "lamp_hollow_ref", "bandpass_order_group", "photon_quota_kcps", "shutter_actuation_fee", "dark_current_offset_na", "wavelength_drift_pm", "thorium_aligned_utc"),
        child: ("bolometer_peak_scans", "bolo_scn", "resolved_doublet_cnt", "spectroscopist_remark", "cryostat_shutter_state", "scanned_order_date", ["channel_integrating_sky", "channel_reduced_fits", "channel_cosmic_saturated"]),
        leaf: ("spectral_blaze_orders", "blz_ord", "fraunhofer_line_tag", "stacked_exposure_cnt", "dispersion_angstrom_px", "LINE"),
        aux: ("dewar_ccd_detectors", "ccd_det", "grating_detector_couplings", "optics_alignment_journal", "fabry_perot_etalons"),
        groups: (["uv_balmer_channels", "visible_sodium_channels", "nir_calcium_channels", "raman_stokes_channels", "zeeman_polar_channels", "coronagraph_limb_channels"], "shuttered_dark_channels")
    ),
    (
        WildGuildAndPhysical, "warehouse_pallet", "bonded warehouse rackbin", "pallet carton count", "cycle tally count",
        "rack_bin", "RACKBIN-SKU",
        primary: ("warehouse_rackbin_slots", "aisle_sector_ref", "cantilever_bay_slot", "pallet_sscc_code", "thermal_zone_cohort", "carton_qty_on_hand", "bonded_pallet_cost", "tare_zero_offset_kg", "floor_scale_drift_kg", "beam_audited_on_iso"),
        child: ("rackbin_tally_tickets", "bin_tkt", "scanned_carton_cnt", "customs_steward_remark", "bonded_seal_status", "tallied_bin_date", ["rack_customs_sealed", "rack_cleared_released", "rack_pilferage_held"]),
        leaf: ("carton_pick_waves", "pick_wv", "forklift_task_ref", "pulled_case_units", "reach_lift_meters", "PICK"),
        aux: ("customs_carnet_manifests", "carn_man", "rackbin_carnet_bonds", "bonded_customs_ledger", "narrow_aisle_turrets"),
        groups: (["chilled_dairy_racks", "ambient_dry_racks", "caged_spirits_racks", "electrostatic_ic_racks", "drum_bunded_racks", "pharma_gdp_racks"], "condemned_bent_racks")
    ),
    (
        WildGuildAndPhysical, "piezo_metrology", "piezo strain metrology", "bridge excitation millivolts", "shunt verification count",
        "piezo_cel", "PIEZO-CELL",
        primary: ("piezo_bridge_calibrations", "gantry_station_code", "channel_card_idx", "strain_rosette_ref", "excitation_class_tier", "excitation_span_mv", "nist_cert_tariff", "null_balance_offset_mv", "bridge_creep_drift_mv", "deadweight_checked_utc"),
        child: ("shunt_step_verifications", "shnt_ver", "verified_step_cnt", "metrologist_linearity_remark", "calibration_seal_state", "verified_shunt_date", ["bridge_in_tolerance", "bridge_sticker_archived", "bridge_hysteresis_failed"]),
        leaf: ("harmonic_tap_spectra", "harm_spc", "eigenmode_freq_tag", "windowed_fft_averages", "phase_lag_millirad", "MODE"),
        aux: ("deadweight_force_frames", "dw_frame", "bridge_deadweight_runs", "metrology_uncertainty_log", "charge_amp_integrators"),
        groups: (["wing_spar_rosettes", "crane_hook_rosettes", "press_ram_rosettes", "thrust_stand_rosettes", "seismic_pier_rosettes", "torque_shaft_rosettes"], "overloaded_yielded_rosettes")
    ),
    (
        WildGuildAndPhysical, "snowplow_salt_routes", "municipal winter road salting", "rock salt hopper kilograms", "treated lane kilometer count",
        "plow_rte", "PLOW-RTE",
        primary: ("municipal_plow_routes", "borough_ward_ref", "garage_bay_seq", "spreader_truck_tag", "snow_emergency_band", "hopper_salt_kg", "brine_gallon_cost", "pavement_temp_offset_c", "auger_feed_drift_pct", "route_plowed_on_iso"),
        child: ("brine_spreader_runs", "sprd_run", "treated_lane_km", "foreman_ice_remark", "plow_shift_status", "plowed_shift_date", ["shift_salting_active", "shift_bare_pavement", "shift_hydraulics_down"]),
        leaf: ("curb_segment_passes", "curb_seg", "arterial_block_ref", "spread_grit_kg_km", "blade_downforce_bar", "SEG"),
        aux: ("salt_dome_stockpiles", "salt_dom", "route_dome_reloadings", "winter_dispatch_journal", "rwis_pavement_pucks"),
        groups: (["hospital_arterial_routes", "steep_hill_routes", "school_bus_routes", "bridge_overpass_routes", "transit_busway_routes", "residential_culdesac_routes"], "summer_mothballed_routes")
    ),
    (
        WildGuildAndPhysical, "mycology_spore_vaults", "sterile mycelium culture archiving", "agar colonization score", "fruiting flush harvest count",
        "agar_slt", "SPORE-ISO",
        primary: ("mycology_agar_slants", "incubator_room_code", "petri_stack_slot", "isolate_strain_code", "substrate_guild_group", "colonization_score_bp", "autoclave_cycle_fee", "co2_ppm_offset", "misting_rh_drift_pct", "inoculated_at_utc"),
        child: ("fruiting_flush_logs", "flsh_log", "harvested_cap_grams", "mycologist_veil_remark", "culture_purity_state", "flushed_harvest_date", ["slant_rhizomorphic_live", "slant_lyophilized_banked", "slant_trichoderma_tossed"]),
        leaf: ("grain_spawn_transfers", "spwn_jar", "rye_batch_steril_tag", "expanded_quart_jars", "colonize_days_elapsed", "JAR"),
        aux: ("hardwood_sawdust_blocks", "wood_blk", "slant_substrate_trials", "sterile_hood_transfer_log", "hepa_pre_filter_hours"),
        groups: (["oyster_pleurotus_strains", "lions_mane_strains", "shiitake_oak_strains", "reishi_antler_strains", "maitake_hen_strains", "cordyceps_broth_strains"], "senescent_retired_strains")
    ),
    (
        WildGuildAndPhysical, "vintage_synth_patches", "analog modular synthesizer patching", "oscillator polyphony voices", "control voltage routing count",
        "synth_rck", "SYNTH-RCK",
        primary: ("modular_synth_racks", "studio_skiff_ref", "hp_module_idx", "patch_sheet_ref", "temperament_scale_cohort", "polyphony_voice_cap", "recap_bench_rate", "vco_oct_offset_cents", "filter_cutoff_drift_hz", "vco_tuned_on_iso"),
        child: ("patch_cv_routings", "cv_route", "patched_cable_cnt", "tech_trimmer_remark", "patch_recall_state", "patched_session_date", ["patch_tracking_octaves", "patch_printed_stems", "patch_oscillating_hum"]),
        leaf: ("voice_card_trimmers", "vc_trim", "curtis_chip_socket", "calibrated_octaves", "expo_tempco_ppm", "CHIP"),
        aux: ("midi_clock_sequencers", "seq_clk", "rack_sequencer_syncs", "bench_recap_service_log", "linear_psu_ripple_checks"),
        groups: (["eastcoast_subtractive_racks", "westcoast_buchla_racks", "wavetable_hybrid_racks", "karplus_waveguide_racks", "quad_granular_racks", "drum_trigger_racks"], "unrestored_attic_racks")
    ),
    (
        WildGuildAndPhysical, "rare_book_auctions", "antiquarian folio auction cataloging", "hammer reserve dollars", "verified provenance slip count",
        "folio_lot", "FOLIO-LOT",
        primary: ("incunabula_auction_lots", "saleroom_folio_code", "vitrine_case_seq", "colophon_shelf_tag", "printing_era_tier", "hammer_reserve_usd", "buyer_premium_tariff", "foxing_grade_offset", "appraisal_spread_pct", "collated_at_utc"),
        child: ("provenance_bid_slips", "bid_slip", "authenticated_seal_cnt", "bibliographer_watermark_remark", "lot_hammer_status", "cataloged_sale_date", ["lot_on_exhibition", "lot_hammered_sold", "lot_bought_in_unsold"]),
        leaf: ("quire_gathering_leaves", "quire_lf", "signature_mark_ref", "foliated_leaf_cnt", "chainline_spacing_mm", "QUIRE"),
        aux: ("institutional_rare_libraries", "rare_lib", "lot_library_provenances", "auction_consignment_log", "deacidification_treatments"),
        groups: (["aldine_italic_folios", "elzevir_duodecimo_lots", "kelmscott_vellum_lots", "copperplate_atlas_lots", "herbal_woodcut_lots", "gothic_horae_lots"], "withdrawn_disputed_lots")
    ),
    (
        WildGuildAndPhysical, "geothermal_turbines", "flash steam brine power generation", "wellhead enthalpy kilojoules", "separator pressure log count",
        "brine_wl", "GEO-WELL",
        primary: ("geothermal_brine_wells", "caldera_pad_ref", "turbine_hall_slot", "wellhead_casing_ref", "silica_scaling_band", "enthalpy_output_kj", "inhibitor_dosing_cost", "wellhead_bar_offset", "noncondensable_drift_pct", "steam_logged_on_iso"),
        child: ("flash_separator_logs", "sep_log", "steam_mass_tonnes", "reservoir_chem_remark", "wellhead_throttle_state", "flashed_sample_date", ["well_flashing_baseload", "well_acidized_cleaned", "well_calcite_choked"]),
        leaf: ("condenser_tube_bundles", "cond_bnd", "titanium_grade_code", "plugged_tube_count", "vacuum_backpress_mbar", "TUBE"),
        aux: ("reinjection_fault_blocks", "reinj_blk", "well_reinjection_loops", "geothermal_tracer_log", "h2s_abatement_scrubbers"),
        groups: (["superheated_dry_wells", "dual_flash_brine_wells", "binary_isobutane_wells", "egs_fractured_wells", "shallow_district_wells", "hypersaline_lithium_wells"], "cemented_abandoned_wells")
    ),
    (
        WildGuildAndPhysical, "fcc_amateur_radio", "vhf repeater coordination logging", "effective radiated watts", "verified contest contact count",
        "rpt_lic", "HAM-RPT",
        primary: ("repeater_tower_licenses", "maidenhead_grid_code", "ctcss_tone_idx", "callsign_trustee_tag", "itu_bandplan_group", "radiated_power_watts", "tower_site_lease_fee", "swr_bridge_offset", "oscillator_ppm_drift", "coordinated_at_utc"),
        child: ("qso_contest_contacts", "qso_cnt", "confirmed_qsl_tally", "net_control_remark", "coordination_trust_state", "logged_qso_date", ["repeater_on_air_linked", "repeater_paper_renewed", "repeater_intermod_silenced"]),
        leaf: ("heliax_feedline_runs", "feed_run", "coax_jacket_code", "arrestor_splice_cnt", "insertion_loss_centidb", "COAX"),
        aux: ("ares_emergency_nets", "em_net", "repeater_net_activations", "frequency_coord_journal", "cavity_notch_duplexers"),
        groups: (["twometer_fm_repeaters", "seventycm_dmr_repeaters", "sixmeter_beacon_repeaters", "aprs_digipeater_nodes", "microwave_atv_links", "satellite_uplink_stations"], "silent_unrenewed_repeaters")
    ),
];
