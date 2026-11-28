from __future__ import annotations

from .. import bench_driver as _pkg
from . import Any, Mapping, Path, json


def _scan_for_forbidden_keys(node: Any, path_prefix: str = "$") -> None:
    if isinstance(node, Mapping):
        for k, v in node.items():
            ks = str(k)
            if ks.lower() in _pkg.FORBIDDEN_RAW_TEXT_KEYS:
                raise _pkg.CustodyFirewallViolationError(
                    f"Custody firewall blocked forbidden raw-text field {ks!r} at {path_prefix}.{ks}"
                )
            _pkg._scan_for_forbidden_keys(v, f"{path_prefix}.{ks}")
    elif isinstance(node, list):
        for idx, elem in enumerate(node):
            _pkg._scan_for_forbidden_keys(elem, f"{path_prefix}[{idx}]")


def validate_downloaded_aggregate_report(local_report_path: str | Path) -> dict[str, Any]:
    """Verify a downloaded `CustodyAggregateReport` JSON contains strictly aggregate statistics (`0` item text).

    Unlinks `local_report_path` immediately if validation fails (fail-closed anti-cheat quarantine).
    """
    p = _pkg.Path(local_report_path)
    if not p.is_file():
        raise _pkg.CustodyFirewallViolationError(f"Expected aggregate report file not found: {p}")
    try:
        raw_text = p.read_text(encoding="utf-8")
        doc = json.loads(raw_text)
        if not isinstance(doc, dict):
            raise _pkg.CustodyFirewallViolationError(f"Aggregate report {p} must be a JSON object")

        allowed_top = _pkg.ALLOWED_AGGREGATE_REPORT_KEYS | _pkg.OPTIONAL_AGGREGATE_REPORT_KEYS
        unknown_top = set(doc.keys()) - allowed_top
        if unknown_top:
            raise _pkg.CustodyFirewallViolationError(
                f"Aggregate report {p} contains non-allowlisted top-level keys: {sorted(unknown_top)}"
            )
        missing_top = _pkg.ALLOWED_AGGREGATE_REPORT_KEYS - set(doc.keys())
        if missing_top:
            raise _pkg.CustodyFirewallViolationError(
                f"Aggregate report {p} missing required CustodyAggregateReport keys: {sorted(missing_top)}"
            )
        for sha_key in ("dataset_sha256", "transcript_sha256"):
            sha_val = doc.get(sha_key)
            if sha_val is not None and (not isinstance(sha_val, str) or not _pkg._SHA256_HEX_RE.match(sha_val)):
                raise _pkg.CustodyFirewallViolationError(
                    f"Aggregate report {p} has malformed {sha_key}: {sha_val!r}"
                )

        _pkg._scan_for_forbidden_keys(doc)

        strata = doc.get("strata_scores_pct")
        if not isinstance(strata, dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
            for k, v in strata.items()
        ):
            raise _pkg.CustodyFirewallViolationError(f"Invalid strata_scores_pct in {p}")

        paired = doc.get("paired_comparisons")
        if not isinstance(paired, list):
            raise _pkg.CustodyFirewallViolationError(f"paired_comparisons must be a list in {p}")
        for idx, cmp_obj in enumerate(paired):
            if not isinstance(cmp_obj, dict):
                raise _pkg.CustodyFirewallViolationError(f"paired_comparisons[{idx}] must be an object in {p}")
            extra_cmp = set(cmp_obj.keys()) - _pkg.ALLOWED_PAIRED_COMPARISON_KEYS
            if extra_cmp:
                raise _pkg.CustodyFirewallViolationError(
                    f"paired_comparisons[{idx}] has non-allowlisted keys {sorted(extra_cmp)} in {p}"
                )
        return doc
    except BaseException:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def validate_hashed_verdicts_payload(raw_json: str) -> list[dict[str, Any]]:
    """Verify an in-memory `HashedCustodyItemVerdict` JSON list contains strictly SHA-256 tuples (`0` text)."""
    parsed = json.loads(raw_json)
    items = parsed["verdicts"] if isinstance(parsed, dict) and "verdicts" in parsed else parsed
    if not isinstance(items, list) or not items:
        raise _pkg.CustodyFirewallViolationError("Hashed verdicts payload must be a non-empty list")
    for idx, row in enumerate(items):
        if not isinstance(row, dict) or set(row.keys()) != _pkg.ALLOWED_HASHED_VERDICT_KEYS:
            raise _pkg.CustodyFirewallViolationError(
                f"Hashed verdict[{idx}] violated strict 6-key schema: {list(row.keys()) if isinstance(row, dict) else type(row)}"
            )
        if not _pkg._SHA256_HEX_RE.match(str(row["item_id_sha256"])) or not _pkg._SHA256_HEX_RE.match(
            str(row["response_sha256"])
        ):
            raise _pkg.CustodyFirewallViolationError(f"Hashed verdict[{idx}] contains non-SHA256 digest field")
    return items
