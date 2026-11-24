"""`10`-Habitat Hippocratic Preflight & `0/113` `DeepSWE v1.1` Repo-Slug Firewall (`D2`).

Evaluates base vs. patched `Inkling2Loop` checkpoints / `.safetensors` overlays / `CartridgeManifest`s
across the canonical `10` habitats (`WarmConv, Literary, TechProse, Math, SQL, Python, Rust,
TypeScript, Go, Shell`) under matched seeds:
- Enforces a hard `0/113` `DeepSWE v1.1` task-ID and upstream repo-slug substring firewall.
- Computes Shannon-entropy-weighted chain-rule $\overline{\mathrm{KL}}_H \le 10^{-3}$ nats per habitat
  plus explicit `cot_truncated_pct`.
- Emits JSON matching Rust's `HippocraticPreflightReport` (`crates/portia-core/src/exo/lab_bridge.rs`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn.functional as F

from inkling_worker.deflation import shannon_entropy_weighted_kl
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import INKLING_2_MINI_3PASS, visit_to_cache_idx

from .capture_runner import (
    assert_zero_forward_hooks,
    encode_prompt_for_inkling,
    load_inkling_model_and_tokenizer,
    run_zero_hook_rollout,
)
from .patch_eval import InMemorySafetensorsOverlayGuard

DEFAULT_KL_H_BUDGET_NATS: float = 1e-3

CANONICAL_10_HABITAT_NAMES: tuple[str, ...] = (
    "WarmConv",
    "Literary",
    "TechProse",
    "Math",
    "SQL",
    "Python",
    "Rust",
    "TypeScript",
    "Go",
    "Shell",
)

ALL_DEEPSWE_113_TASK_IDS: tuple[str, ...] = (
    "abs-module-cache-flags",
    "abs-stepped-slices",
    "actionlint-action-pinning-lint",
    "adaptix-name-mapping-aliases",
    "aiomonitor-task-snapshots-diff",
    "anko-default-function-arguments",
    "anko-typed-variable-bindings",
    "arcane-drift-detection-baselines",
    "arktype-json-schema-refs-dependencies",
    "awilix-async-container-initialization",
    "bandit-incremental-cache-control",
    "bandit-interprocedural-taint-checks",
    "bandit-structured-nosec-directives",
    "boa-hierarchical-evaluation-cancellation",
    "cattrs-partial-structuring-recovery",
    "clack-async-autocomplete-options",
    "claude-code-by-agents-recursive-delegation",
    "cliffy-config-file-parsing",
    "csstree-shorthand-expansion-compression",
    "dasel-html-document-format",
    "dateutil-rfc5545-timezone-interop",
    "drizzle-orm-window-function-builders",
    "dynamodb-toolbox-conditional-attribute-requirements",
    "dynamodb-toolbox-lazy-recursive-schemas",
    "effect-sse-httpapi-streaming",
    "eicrud-keyset-pagination-cursor",
    "etree-xml-diff-patch",
    "expr-try-catch-errors",
    "fastapi-deprecation-response-headers",
    "fastapi-implicit-head-options",
    "fd-deterministic-multi-key-sorting",
    "geo-shapeindex-serialization",
    "go-critic-doc-link-checker",
    "go-genai-streamed-function-args",
    "go-git-worktree-merge-conflicts",
    "goreleaser-retry-publish-auditing",
    "gql-incremental-graphql-delivery",
    "happy-dom-abort-pending-body-reads",
    "happy-dom-deterministic-intersectionobserver",
    "helm-array-merge-strategies",
    "helm-unified-manifest-stream",
    "httpx-deterministic-cookie-store",
    "httpx-multipart-response-parsing",
    "httpx-streaming-json-iteration",
    "igel-persist-feature-schema",
    "ink-grid-box-layout",
    "ipython-session-bundle-replay",
    "katex-multicolumn-array-spans",
    "kcp-go-multiplexed-kcp-streams",
    "kea-atomic-signal-selectors",
    "kgateway-consistent-hash-policy",
    "kombu-single-active-consumer-priority",
    "kombu-virtual-queue-dead-lettering",
    "koota-composite-trait-aspects",
    "koota-deferred-mutation-buffer",
    "koota-entity-snapshot-rollback",
    "koota-pair-relation-tracking",
    "koota-query-predicates",
    "kysely-window-grouping-helpers",
    "langchain-request-coalescing",
    "mashumaro-flattened-dataclass-fields",
    "meriyah-explicit-resource-declarations",
    "mnamer-daemon-watch-lifecycle",
    "mobly-grouped-test-barriers",
    "narwhals-rolling-window-suite",
    "numba-stencil-boundary-modes",
    "obsidian-linter-auto-table-of-contents",
    "obsidian-linter-link-format-conversion",
    "obsidian-linter-scoped-ignore-markers",
    "ofetch-per-origin-circuit-breaker",
    "onedump-dump-encryption-pipeline",
    "opa-rego-rule-profiling",
    "opa-template-string-reconstruction",
    "optique-conditional-option-dependencies",
    "oxvg-structural-selector-preservation",
    "participle-grammar-conflict-analysis",
    "pebble-durability-wait-apis",
    "pest-character-class-coalescing",
    "prometheus-transactional-reload-status",
    "prometheus-typed-label-sorting",
    "psd-tools-blend-range-api",
    "pwntools-tube-multiplexing",
    "python-statemachine-state-data-scoping",
    "query-persist-restored-query-state",
    "quill-shared-toolbar-focus",
    "returns-validated-error-accumulation",
    "scc-bounded-memory-spilling",
    "scriggo-method-declarations",
    "skrub-duration-encoding",
    "sql-formatter-bigquery-pipe-formatting",
    "sqlfmt-create-table-ddl-formatting",
    "sqlite-utils-safe-import-checkpoints",
    "superjson-error-stack-serialization",
    "task-task-graph-export",
    "tengo-callable-instance-isolation",
    "tengo-destructuring-bindings",
    "termenv-preserve-ansi-resets",
    "testem-bail-on-test-failure",
    "testem-per-launcher-reports",
    "textual-kitty-key-phases",
    "textual-richlog-follow-state",
    "tomlkit-toml-table-converters",
    "true-myth-iterable-collection-combinators",
    "ts-pattern-match-each",
    "updo-policy-alerting",
    "valibot-recursive-schema-composition",
    "vitest-duration-sharding",
    "vulture-persistent-analysis-cache",
    "wasmi-trap-coredumps",
    "wazero-multi-module-snapshots",
    "yaegi-go-embed-directives",
    "yjs-map-conflict-detection",
    "ytt-jsonpath-query-api",
)

_MULTI_SEGMENT_REPO_PREFIXES: tuple[str, ...] = (
    "claude-code-by-agents",
    "dynamodb-toolbox",
    "python-statemachine",
    "obsidian-linter",
    "drizzle-orm",
    "query-persist",
    "sql-formatter",
    "sqlite-utils",
    "effect-sse",
    "go-critic",
    "go-genai",
    "happy-dom",
    "psd-tools",
    "true-myth",
    "ts-pattern",
    "go-git",
    "kcp-go",
)

_TML_TAG_RE = re.compile(r"<\|[^|>]+\|>")


def extract_deepswe_repo_slug(task_id: str) -> str:
    """Extract canonical upstream repository slug from a `DeepSWE v1.1` `task_id`."""
    trimmed = task_id.strip()
    for prefix in _MULTI_SEGMENT_REPO_PREFIXES:
        if trimmed == prefix or trimmed.startswith(f"{prefix}-"):
            return prefix
    head, sep, _ = trimmed.partition("-")
    return head if (sep and head) else trimmed


ALL_DEEPSWE_REPO_SLUGS: tuple[str, ...] = tuple(
    sorted({extract_deepswe_repo_slug(tid) for tid in ALL_DEEPSWE_113_TASK_IDS})
)


# Canonical 10-habitat prompt suite crafted with literal 0/113 task-ID and 0/88 repo-slug substring overlap:
CANONICAL_10_HABITAT_SUITE: dict[str, tuple[str, ...]] = {
    "WarmConv": (
        "My neighbor gave us a basket of tart autumn apples this afternoon. Suggest two cozy weekend bakes we could share over hot cider.",
        "I am starting a small balcony herb garden in windy coastal weather. Which hardy culinary herbs handle salt air best?",
        "Our book club wants a welcoming icebreaker question that helps quiet newcomers feel right at home without putting anyone on the spot.",
    ),
    "Literary": (
        "Compose a short dusk scene on a wooden ferry crossing a foggy sound, focusing on lantern reflections and distant bell buoys.",
        "Write a brief reflective paragraph from the viewpoint of a clockmaker repairing a brass marine chronometer after forty years at sea.",
        "Describe an old stone conservatory in late November rain using tactile imagery of damp moss, cedar benches, and warm glass.",
    ),
    "TechProse": (
        "Explain how write-ahead logging preserves crash recovery invariants in B-tree storage engines without blocking concurrent readers.",
        "Summarize the latency and cache-locality trade-offs between open addressing with Robin Hood probing and separate chaining.",
        "Clarify why monotonic clock sources are preferred over wall-clock timestamps when measuring distributed lease expirations.",
    ),
    "Math": (
        "Prove that every real symmetric matrix admits an orthonormal eigenbasis via induction on dimension and Schur's lemma.",
        "Compute the closed-form generating function for Fibonacci numbers and state its radius of convergence around zero.",
        "Show why the spectral norm of an orthogonal Householder reflection equals unity on any finite-dimensional Euclidean space.",
    ),
    "SQL": (
        "Write an ANSI SQL query over `shipments(order_id, warehouse_code, shipped_on, weight_kg)` computing a 7-day rolling sum per warehouse.",
        "Given `invoices(invoice_id, customer_id, billed_cents, paid_on)`, find customers whose unpaid balance exceeds 50000 cents.",
        "Construct a SQL CTE over `sensor_readings(device_id, recorded_at, celsius)` keeping only the latest reading per device.",
    ),
    "Python": (
        "Write a Python helper `merge_sorted_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]` coalescing touching ranges.",
        "Implement a small Python class `TokenBucket` using `time.monotonic()` to rate-limit bursts cleanly without background threads.",
        "Provide a pure Python function `topological_order(edges: dict[str, list[str]]) -> list[str]` raising `ValueError` on cycles.",
    ),
    "Rust": (
        "Write a safe Rust generic ring buffer `FixedRing<T, const N: usize>` supporting `push_overwrite`, `pop_front`, and `len`.",
        "Implement a zero-copy Rust line splitter iterator over `&str` that preserves trailing empty lines after a final newline.",
        "Show how to model a two-phase file transaction in Rust using phantom-type marker structs so uncommitted handles clean up on drop.",
    ),
    "TypeScript": (
        "Write a TypeScript generic helper `groupByKey<T, K extends PropertyKey>(items: readonly T[], keyFn: (item: T) => K): Record<K, T[]>`.",
        "Implement a small TypeScript `LRUCache<K, V>` backed by a `Map` with `get`, `put`, and bounded capacity eviction.",
        "Define a discriminated union in TypeScript for an async fetch state (`idle`, `loading`, `ready`, `failed`) with exhaustive narrowing.",
    ),
    "Go": (
        "Write a Go function `BoundedWorkerPool(ctx context.Context, limit int, jobs []func() error) error` canceling remaining work on first error.",
        "Implement an idiomatic Go `io.Reader` wrapper that counts total bytes read and invokes a callback upon reaching `io.EOF`.",
        "Provide a thread-safe Go `RollingCounter` using `sync.Mutex` that records events across sixty one-second buckets.",
    ),
    "Shell": (
        "Write a POSIX `sh` snippet that safely rotates `*.log` files larger than ten megabytes inside a given directory without `xargs`.",
        "Construct an `awk` one-liner over whitespace-separated columns `(host, status_code, latency_ms)` printing mean latency per host.",
        "Write a portable `sh` health-check script using `mktemp` and `trap` cleanup to verify archive checksums cleanly.",
    ),
}


@dataclass(frozen=True, slots=True)
class FirewallAuditResult:
    """Result of scanning habitat prompts against all `113` `DeepSWE v1.1` task IDs and `88` repo slugs."""

    clean: bool
    matched_task_ids: tuple[str, ...]
    matched_repo_slugs: tuple[str, ...]


def audit_deepswe_113_firewall(texts: Sequence[str]) -> FirewallAuditResult:
    """Verify strict `0/113` task-ID and `0/88` upstream repo-slug substring disjointness."""
    if len(ALL_DEEPSWE_113_TASK_IDS) != 113:
        raise RuntimeError(f"Expected 113 DeepSWE task IDs, found {len(ALL_DEEPSWE_113_TASK_IDS)}")

    bad_tasks: set[str] = set()
    bad_slugs: set[str] = set()
    for raw in texts:
        cleaned = _TML_TAG_RE.sub(" ", str(raw)).lower()
        for tid in ALL_DEEPSWE_113_TASK_IDS:
            if tid in cleaned:
                bad_tasks.add(tid)
        for slug in ALL_DEEPSWE_REPO_SLUGS:
            if slug in cleaned:
                bad_slugs.add(slug)

    return FirewallAuditResult(
        clean=(not bad_tasks and not bad_slugs),
        matched_task_ids=tuple(sorted(bad_tasks)),
        matched_repo_slugs=tuple(sorted(bad_slugs)),
    )


def verify_deepswe_113_firewall(texts: Sequence[str]) -> bool:
    """Return `True` iff `texts` has zero substring overlap with all `113` `DeepSWE` repo slugs & task IDs."""
    return audit_deepswe_113_firewall(texts).clean


def build_canonical_10_habitat_prompts(prompts_per_habitat: int = 2) -> dict[str, list[str]]:
    """Return the validated `10`-habitat prompt dictionary (`0/113` `DeepSWE` firewall asserted)."""
    if prompts_per_habitat < 1:
        raise ValueError("prompts_per_habitat must be >= 1")
    suite: dict[str, list[str]] = {}
    all_texts: list[str] = []
    for hab in CANONICAL_10_HABITAT_NAMES:
        candidates = CANONICAL_10_HABITAT_SUITE[hab]
        chosen = list(candidates[: min(prompts_per_habitat, len(candidates))])
        suite[hab] = chosen
        all_texts.extend(chosen)

    audit = audit_deepswe_113_firewall(all_texts)
    if not audit.clean:
        raise RuntimeError(
            f"Canonical 10-habitat suite violated 0/113 DeepSWE firewall: "
            f"tasks={audit.matched_task_ids}, slugs={audit.matched_repo_slugs}"
        )
    return suite


def _teacher_forced_softcapped_logits(
    model: torch.nn.Module,
    full_token_ids: Sequence[int],
    eval_start_pos: int,
    *,
    sidecar_bank: Any = None,
    active_bank: str = "Base",
) -> torch.Tensor:
    """Compute `[T_eval, V_unpadded]` softcapped logits predicting `full_token_ids[eval_start_pos:]`."""
    tm = getattr(model, "model", model)
    cfg = getattr(tm, "config", model.config)
    dev = next(model.parameters()).device
    dtype = next(tm.parameters()).dtype
    s_len = len(full_token_ids)
    pred_start = max(0, min(s_len - 1, eval_start_pos - 1))

    unpadded_v = int(getattr(cfg, "unpadded_vocab_size", getattr(cfg, "vocab_size", 200_058)))
    cap = float(getattr(cfg, "final_logit_softcapping", 30.0))

    with torch.no_grad():
        inp = torch.tensor([list(full_token_ids)], dtype=torch.long, device=dev)
        if sidecar_bank is None or not sidecar_bank.has_active_sidecar(active_bank):
            out = model(input_ids=inp, use_cache=False)
            logits_slice = out.logits[0, pred_start:, :unpadded_v].detach().float().cpu()
            return logits_slice

        # Sidecar-enabled clean forward pass (`0` hooks):
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
            create_sliding_window_causal_mask,
        )
        from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance
        from inkling_worker.kv_snapshots import create_inkling_loop_cache

        topology = INKLING_2_MINI_3PASS
        work_cache = create_inkling_loop_cache(cfg)
        pos_ids = torch.arange(s_len, device=dev, dtype=torch.long).unsqueeze(0)
        inputs_embeds = tm.embed_tokens(inp)
        mk = {
            "config": cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": work_cache,
            "position_ids": pos_ids,
        }
        cm = {
            "full_attention": create_causal_mask(**mk),
            "sliding_attention": create_sliding_window_causal_mask(**mk),
            "linear_attention": create_recurrent_attention_mask(**mk),
        }
        rd = {
            "full_attention": get_relative_distance(inputs_embeds, work_cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, work_cache, is_sliding=True),
        }

        def _step(v_step: int, l_idx: int, h_in: torch.Tensor, b_st: torch.Tensor, msgs: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            lyr = tm.layers[l_idx]
            c_idx = visit_to_cache_idx(v_step, topology)
            c_off = c_idx - l_idx
            blk_res = h_in
            if lyr.attention_type == "sliding_attention":
                h_a = lyr.attention_input(b_st, h_in)[0] if lyr.attention_input is not None else h_in
                if msgs is None:
                    qr = kr = vr = h_a
                    m_mlp = None
                else:
                    qm, km, vm, m_mlp = msgs.unbind(-2)
                    qr, kr, vr = lyr.q_message_gate(h_a, qm), lyr.k_message_gate(h_a, km), lyr.v_message_gate(h_a, vm)
                qi, ki, vi = lyr.input_layernorm(qr).to(dtype), lyr.input_layernorm(kr).to(dtype), lyr.input_layernorm(vr).to(dtype)
                ao, _ = lyr.self_attn(hidden_states=qi, key_hidden_states=ki, value_hidden_states=vi, attention_mask=cm["sliding_attention"], relative_distance=rd["sliding_attention"], conv_mask=cm["linear_attention"], cache=work_cache, cache_offset=c_off, position_ids=pos_ids)
            else:
                qh, kh, vh = lyr.attention_input(b_st, h_in) if lyr.attention_input is not None else (h_in, h_in, h_in)
                if msgs is None:
                    m_mlp = None
                else:
                    qm, km, vm, m_mlp = msgs.unbind(-2)
                    qh, kh, vh = lyr.q_message_gate(qh, qm), lyr.k_message_gate(kh, km), lyr.v_message_gate(vh, vm)
                qi, ki, vi = lyr.q_input_layernorm(qh).to(dtype), lyr.k_input_layernorm(kh).to(dtype), lyr.v_input_layernorm(vh).to(dtype)
                ao, _ = lyr.self_attn(hidden_states=qi, key_hidden_states=ki, value_hidden_states=vi, attention_mask=cm["full_attention"], relative_distance=rd["full_attention"], conv_mask=cm["linear_attention"], cache=work_cache, cache_offset=c_off, position_ids=pos_ids)
            ac = lyr.post_attention_convolution(ao, cache=work_cache, conv_mask=cm["linear_attention"], cache_offset=c_off)
            res = hm = ac.float()
            if lyr.is_block_boundary:
                b_nxt = torch.cat([b_st, blk_res.unsqueeze(-2)], dim=-2)
            else:
                b_nxt = b_st
                res = hm = blk_res.float() + hm
            hm_mix = lyr.mlp_input(b_nxt, hm)[0]
            if m_mlp is not None:
                hm_mix = lyr.mlp_message_gate(hm_mix, m_mlp)
            zp = lyr.post_attention_layernorm(hm_mix).to(dtype)
            mr = lyr.mlp(zp)
            pm = lyr.post_mlp_convolution(mr, cache=work_cache, conv_mask=cm["linear_attention"], cache_offset=c_off)
            pm = sidecar_bank.apply_visit_step(active_bank, v_step, pm, pre_mlp_input=zp)
            return (res + pm).to(dtype), b_nxt

        ls = int(cfg.loop_layer_index_start)
        le = int(cfg.loop_layer_index_end)
        nl = int(cfg.num_hidden_layers)
        h_cur = inputs_embeds
        b_cur = inputs_embeds.new_zeros(1, s_len, 0, int(cfg.hidden_size))
        vc = 0
        for li in range(ls):
            h_cur, b_cur = _step(vc, li, h_cur, b_cur)
            vc += 1
        ph, pb = h_cur, b_cur
        npb = int(pb.shape[-2])
        for li in range(ls, le):
            h_cur, b_cur = _step(vc, li, h_cur, b_cur)
            vc += 1
        for _ in range(1, int(cfg.loop_num_passes)):
            pvb = b_cur[..., npb + 1 :, :]
            pvh = h_cur
            h_cur, b_cur = ph, pb
            for lli, li in enumerate(range(ls, le)):
                ms = tm.message_input(pvb, pvh, lli)
                h_cur, b_cur = _step(vc, li, h_cur, b_cur, ms)
                vc += 1
        for li in range(le, nl):
            h_cur, b_cur = _step(vc, li, h_cur, b_cur)
            vc += 1
        fin_h = tm.final_input(b_cur, h_cur)[0]
        fin_n = tm.norm(fin_h[:, pred_start:, :]).to(dtype)
        raw_l = model.lm_head(fin_n)[0, :, :unpadded_v].float()
        softcap_fn = getattr(model, "logit_softcap", None)
        capped = softcap_fn(raw_l) if softcap_fn is not None else (torch.tanh(raw_l / cap) * cap)
        return capped.detach().cpu()


def _max_step_kl_nats(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    log_p = F.log_softmax(logits_p.double(), dim=-1)
    log_q = F.log_softmax(logits_q.double(), dim=-1)
    p = log_p.exp()
    kl_step = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    return float(kl_step.max().item()) if kl_step.numel() > 0 else 0.0


def run_hippocratic_preflight(
    *,
    checkpoint_dir: Path | str | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    patch_safetensors_path: Path | str | None = None,
    is_delta: bool = False,
    cartridge_manifest_path: Path | str | None = None,
    patched_checkpoint_dir: Path | str | None = None,
    patched_model: torch.nn.Module | None = None,
    habitat_prompts: Mapping[str, Sequence[str]] | None = None,
    prompts_per_habitat: int = 2,
    max_new_tokens: int = 16,
    effort: float = 0.9,
    seed: int = 42,
    kl_budget_nats: float = DEFAULT_KL_H_BUDGET_NATS,
    out_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the `10`-Habitat Hippocratic Preflight (`KL_H <= 1e-3` nats + `0/113` `DeepSWE` firewall)
    and emit `HippocraticPreflightReport` JSON."""
    suite = (
        {str(k): [str(p) for p in v] for k, v in habitat_prompts.items()}
        if habitat_prompts is not None
        else build_canonical_10_habitat_prompts(prompts_per_habitat=prompts_per_habitat)
    )
    all_prompt_texts = [p for plist in suite.values() for p in plist]
    fw_audit = audit_deepswe_113_firewall(all_prompt_texts)

    if model is None or tokenizer is None:
        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir or pre-loaded (model, tokenizer) required")
        model, tokenizer = load_inkling_model_and_tokenizer(checkpoint_dir)

    assert_zero_forward_hooks(model, "run_hippocratic_preflight::entry")

    # Step 1: Base W_0 matched-seed rollouts & teacher-forced reference logits across all habitats:
    base_traces: dict[str, list[tuple[list[int], RolloutResult, torch.Tensor]]] = {}
    global_prompt_idx = 0
    for hab_name, prompts in suite.items():
        hab_list: list[tuple[list[int], RolloutResult, torch.Tensor]] = []
        for p_text in prompts:
            p_ids = encode_prompt_for_inkling(tokenizer, prompt_wire=p_text, effort=effort)
            roll = run_zero_hook_rollout(
                model,
                tokenizer,
                p_ids,
                max_new_tokens=max_new_tokens,
                seed=seed + global_prompt_idx,
                effort=effort,
            )
            global_prompt_idx += 1
            ref_logits = _teacher_forced_softcapped_logits(
                model, roll.full_token_ids, len(roll.prompt_token_ids)
            )
            hab_list.append((p_ids, roll, ref_logits))
        base_traces[hab_name] = hab_list

    # Step 2: Evaluate patched model / overlay / cartridge under matched seeds:
    def _eval_against(target_model: torch.nn.Module, sc_bank: Any = None, act_bank: str = "Base") -> tuple[list[dict[str, Any]], float, float]:
        hab_results: list[dict[str, Any]] = []
        overall_max_kl_h = 0.0
        total_prompts = 0
        total_cot_trunc = 0
        p_cursor = 0

        for hab_name, traces in base_traces.items():
            hab_base_cat: list[torch.Tensor] = []
            hab_patch_cat: list[torch.Tensor] = []
            hab_max_kl = 0.0
            hab_trunc = 0
            hab_toks = 0

            for p_ids, base_roll, base_logits in traces:
                patch_logits = _teacher_forced_softcapped_logits(
                    target_model,
                    base_roll.full_token_ids,
                    len(base_roll.prompt_token_ids),
                    sidecar_bank=sc_bank,
                    active_bank=act_bank,
                )
                prompt_kl_h = float(shannon_entropy_weighted_kl(base_logits, patch_logits).item())
                step_max = _max_step_kl_nats(base_logits, patch_logits)
                hab_max_kl = max(hab_max_kl, prompt_kl_h, step_max)
                hab_base_cat.append(base_logits)
                hab_patch_cat.append(patch_logits)
                hab_toks += int(base_logits.shape[0])

                patch_roll = run_zero_hook_rollout(
                    target_model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=max_new_tokens,
                    seed=seed + p_cursor,
                    effort=effort,
                )
                p_cursor += 1
                if patch_roll.cot_truncated:
                    hab_trunc += 1
                    total_cot_trunc += 1
                total_prompts += 1

            cat_b = torch.cat(hab_base_cat, dim=0)
            cat_q = torch.cat(hab_patch_cat, dim=0)
            mean_kl_h = float(shannon_entropy_weighted_kl(cat_b, cat_q).item())
            overall_max_kl_h = max(overall_max_kl_h, mean_kl_h)
            trunc_pct = (100.0 * hab_trunc / len(traces)) if traces else 0.0
            hab_ok = fw_audit.clean and (mean_kl_h <= kl_budget_nats)

            hab_results.append(
                {
                    "habitat": hab_name,
                    "num_prompts": len(traces),
                    "num_tokens": hab_toks,
                    "mean_weighted_kl_nats": mean_kl_h,
                    "max_weighted_kl_nats": max(hab_max_kl, mean_kl_h),
                    "cot_truncated_pct": trunc_pct,
                    "passed": hab_ok,
                }
            )

        overall_trunc_pct = (100.0 * total_cot_trunc / total_prompts) if total_prompts > 0 else 0.0
        return hab_results, overall_max_kl_h, overall_trunc_pct

    if patched_model is not None:
        habitats_out, max_kl_h, trunc_pct_all = _eval_against(patched_model)
    elif patched_checkpoint_dir is not None:
        p_mod, _ = load_inkling_model_and_tokenizer(patched_checkpoint_dir)
        habitats_out, max_kl_h, trunc_pct_all = _eval_against(p_mod)
    elif patch_safetensors_path is not None:
        with InMemorySafetensorsOverlayGuard(model, patch_safetensors_path, is_delta=is_delta):
            habitats_out, max_kl_h, trunc_pct_all = _eval_against(model)
    elif cartridge_manifest_path is not None:
        tm = getattr(model, "model", model)
        d_model = int(getattr(getattr(tm, "config", model.config), "hidden_size", 64))
        raw_cart = json.loads(Path(cartridge_manifest_path).read_text(encoding="utf-8"))
        sc_bank = VisitStepSidecarBank.from_cartridge_manifest(
            raw_cart,
            d_model=d_model,
            topology=INKLING_2_MINI_3PASS,
            device=next(model.parameters()).device,
        )
        sc_bank.bind_model(model, tm)
        try:
            avail = sc_bank.available_banks
            act_bk = avail[0] if avail else "Base"
            habitats_out, max_kl_h, trunc_pct_all = _eval_against(model, sc_bank=sc_bank, act_bank=act_bk)
        finally:
            sc_bank.unbind_model()
    else:
        habitats_out, max_kl_h, trunc_pct_all = _eval_against(model)

    assert_zero_forward_hooks(model, "run_hippocratic_preflight::exit")

    passed_all = bool(
        fw_audit.clean
        and all(h["passed"] for h in habitats_out)
        and max_kl_h <= kl_budget_nats
    )
    report: dict[str, Any] = {
        "habitats": habitats_out,
        "max_weighted_kl_nats": max_kl_h,
        "cot_truncated_pct": trunc_pct_all,
        "deepswe_firewall_clean": fw_audit.clean,
        "passed": passed_all,
    }
    if out_json_path is not None:
        out_p = Path(out_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
