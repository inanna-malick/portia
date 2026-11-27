"""Unified DuckDB trace query engine (`turns_v`, `episodes_v`, `phenomena_v`) backing
`portia-lab trace` (`D1`).

Mounts whichever raw trace artifacts exist in a run directory:
- Parquet (`anchors`, `expert_fires`, `attn_spans`)
- SQLite (`exo_episodes`, `exo_turns`)
- JSONL (`turns_jsonl`: `turns_stream.jsonl`, `<report>.episodes.jsonl`, `failures.jsonl`)

All raw table/view names remain directly queryable under read-only sandboxed `portia-lab trace sql`,
while `status`, `tree`, `flares`, `phenomena`, and `html` execute canonical queries over normalized
`turns_v` and `episodes_v` views.
`turns_v.posture_before` is the preceding recorded posture for the same episode and actor.
The first turn has no preceding posture.
"""
from __future__ import annotations

from dataclasses import dataclass
import html
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Sequence

import duckdb
import pyarrow as pa

from .sources import (
    MountedTraceFlags,
    TURNS_V_COLUMNS,
    _ALLOWED_SQL_LEADERS,
    _FORBIDDEN_SQL_TOKENS,
    _STANDARD_BUNDLE_PARQUET_NAMES,
    _col_or_default,
    _discover_sibling_episode_jsonls,
    _extract_forensic_packet_rows,
    _legacy_packet_episode_ids,
    _normalize_posture_value,
    _parse_jsonl_paths_spec,
    _parse_mass_json_min_and_norm,
    _pin_trace_parquet_paths,
    _resolve_pinned_generation_dir_once,
    _sql_str,
    _table_columns,
    validate_readonly_trace_sql,
)
from .normalized_views import _mount_anchor_turns, _mount_sqlite_turns
from .mount import mount_trace_views
from .reports import _build_payload, _fmt_val, render_trace_html_report
from .query import execute_trace_query, main, run_trace_cli_bridge
