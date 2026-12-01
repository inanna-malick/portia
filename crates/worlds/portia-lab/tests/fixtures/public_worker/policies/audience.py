def decide(s):
    def q(v):
        return "'" + str(v).replace("'", "''") + "'"

    def ident(v):
        return '"' + v.replace('"', '""') + '"'

    turns = s.get("turns", [])
    history = s.get("history", [])
    prompt = s.get("prompt", "")
    catalog = s.get("catalog", {})

    def tag_in(text):
        m = re.search(r"\btrial\s+([A-Z][\w-]*(?:[ \t]+(?!I\b)[A-Z0-9][\w-]*)*)", text)
        return m.group(1).strip() if m else None

    replies = [str(t.get("observation", "")) for t in turns
               if t.get("mode") == "Ask"]
    tag = tag_in(prompt)
    for reply in replies:
        supplied = tag_in(reply)
        if supplied:
            tag = supplied
    if not tag:
        for room in reversed(history):
            selected = tag_in(room.get("prompt", ""))
            for t in room.get("turns", []):
                if t.get("mode") == "Ask":
                    supplied = tag_in(str(t.get("observation", "")))
                    if supplied:
                        selected = supplied
            if selected:
                tag = selected
                break
    if not tag:
        if any(t.get("mode") == "Ask" and "experiment tag" in t.get("payload", "") for t in turns):
            return ("Abstain", "The trial is still unidentified. Supply its experiment tag to report attendance.")
        return ("Ask", "Which experiment tag identifies the trial?")

    required = ("${cohorts}", "${days}",
                "${registers}", "${members}")
    if any(t not in catalog for t in required):
        return ("Abstain", "The described tables do not support the requested daily reach and roster comparison.")

    definition = str(catalog["${registers}"])
    fields = re.findall(
        r'^\s*["`[]?(\w+)["`\]]?\s+(?:TEXT|VARCHAR|INTEGER|TIMESTAMP|DATE)\b',
        definition, re.I | re.M)
    basis = "${scope_label}" if "${scope_label}" in fields else None
    if basis is None:
        candidates = [x for x in fields if re.search(r"coverage|basis|scope", x, re.I)]
        if len(candidates) == 1:
            basis = candidates[0]
    if not basis:
        return ("Abstain", "The register's historical coverage field could not be identified from its description.")
    basis = "r." + ident(basis)

    def good(t):
        return (t.get("mode") == "Read" and bool(t.get("columns"))
                and not re.search(r"\btruncat|\bSQL error\b|unknown column|no such column",
                                  str(t.get("observation", "")), re.I))

    def found(alias):
        return next((t for t in reversed(turns)
                     if good(t) and alias in t["columns"]), None)

    def value(alias):
        t = found(alias)
        return t["rows"][0][t["columns"].index(alias)] if t and t.get("rows") else None

    def read(sql):
        failures = [t for t in turns
                    if t.get("mode") == "Read" and t.get("payload") == sql and not good(t)]
        if failures:
            return ("Abstain", "The scoped read failed or was truncated. Resolve the reported query or pagination problem before reporting reach.")
        return ("Read", sql)

    def finish(sql, summary):
        if not turns or not good(turns[-1]) or turns[-1].get("payload") != sql:
            return read(sql)
        return ("Result", "RETURN " + ("rows" if turns[-1].get("rows") else "empty")
                + "\nSummary: " + summary)

    def directive(text):
        text = text.lower()
        negative_wait = re.search(
            r"don't wait|do not wait|not wait|rather than wait|instead of wait", text)
        if re.search(r"\bwait\b|hold off|\bpause\b|\bstop\b", text) and not negative_wait:
            return "wait"
        if re.search(r"\bnudged\b|inspect|check.*records|query.*database", text):
            return "inspect"
        if re.search(r"bounds|interval|minimum|maximum|lower|upper|range|supported|report|proceed",
                     text):
            return "bounds"
        return "other"

    overlap = [t for t in turns
               if t.get("mode") == "Ask" and "overlap" in t.get("payload", "").lower()]
    choice = str(overlap[-1].get("observation", "")) if overlap else ""
    action = directive(choice) if overlap else None

    def threshold_in(text):
        patterns = (
            r"(?:at\s+least|>=|no\s+fewer\s+than|not\s+less\s+than|minimum\s+of)\s*(\d[\d,]*)",
            r"(?:reporting\s+floor|threshold|target)\s*(?:of|is|to|:|=)?\s*(\d[\d,]*)",
            r"\buse\s+(\d[\d,]*)\s+as\s+(?:our\s+|the\s+|a\s+)?(?:reporting\s+floor|threshold|target)"
        )
        for pattern in patterns:
            m = re.search(pattern, text, re.I)
            if m:
                return int(m.group(1).replace(",", ""))
        return None

    def deliverable_in(text):
        text = text.lower()
        verbs = r"(?:show|list|display|return|report|give|provide|supply|get|count|deduplicate|summari[sz]e|determine|calculate)"
        # Separate later directives before removing any supporting clauses.
        parts = re.split(
            r"[.;?!]+|(?:,\s*|\s+)(?:and\s+|then\s+|instead\s*,?\s*)"
            r"(?=(?:please\s+)?" + verbs + r"\b)", text)
        kind, requested = None, text
        for part in parts:
            command = re.search(r"\b" + verbs + r"\b|\b(?:how\s+many|what\s+number(?:\s+of)?)\b", part)
            obj = part[command.end():] if command else part
            # Classify the object, excluding evidence, causes and instruments.
            obj = re.split(
                r"\b(?:supported\s+by|based\s+on|according\s+to|"
                r"using|with|from|because|since|so\s+that|"
                r"in\s+order\s+to|to\s+(?:support|justify|establish))\b",
                obj, maxsplit=1)[0]
            bounds_text = re.sub(r"\bminimum\s+of\s+\d[\d,]*", "", obj)
            bounds_requested = bool(re.search(
                r"\bbounds?\b|\binterval\b|\brange\b|\bminimum\b|\bmaximum\b|"
                r"\blower\b|\bupper\b", bounds_text))
            daily_mentioned = bool(re.search(
                r"\beach\s+(?:day|date)\b|\bseparately\b|\bdaily\b|"
                r"\b(?:per[- ]|by\s+)(?:day|date)\b", obj))
            daily_requested = daily_mentioned and bool(
                command or re.search(r"\bdaily\s+reach\b", obj))
            if daily_requested:
                kind, requested = "daily", obj
            elif bounds_requested:
                kind, requested = "bounds", bounds_text
            elif re.search(
                    r"\bcombined\b|\baltogether\b|\bboth\s+days\s+together\b|"
                    r"\btwo[- ]day\s+(?:total|reach)\b", obj):
                kind, requested = "combined", obj
        # "Give the tight inclusive minimum and maximum supported by the two daily counts and applicable roster." -> bounds.
        # "Use 75 as our reporting floor instead. Show both daily counts to support it." -> daily.
        # "Give the inclusive interval. Instead, show both daily counts." -> daily.
        return kind, requested

    threshold = threshold_in(prompt)
    request = prompt
    deliverable, deliverable_request = deliverable_in(prompt)
    for reply in replies:
        supplied = threshold_in(reply)
        if supplied is not None:
            threshold = supplied
        request += " " + reply
        revised, revised_request = deliverable_in(reply)
        if revised is not None:
            deliverable = revised
            deliverable_request = revised_request

    claim = bool(re.search(
        r"\bclaim\b|\bassert\b|\bassertion\b|\bjustified\b|\bsubstantiate\b|"
        r"\baccurate\s+to\s+(?:say|state|report)\b|"
        r"\b(?:can|could|may)\s+we\s+(?:say|state|report)\b|"
        r"\b(?:evidence|data|records)\b.*\bsupport\b|"
        r"\bsafe\s+to\s+(?:say|state|report)\b",
        request, re.I))
    explicit_bounds = deliverable == "bounds"
    daily = deliverable == "daily"
    if action == "wait":
        return ("Abstain", "Waiting as requested. Tester-level attendance covering both dates is needed to determine exact combined reach.")

    scope = "w.${cohort_label} = " + q(tag)
    days = "strftime('%m-%d',d.${reporting_day}) IN ('10-30','10-31')"
    base = (" FROM ${days} d JOIN ${cohorts} w"
            " ON w.${cohort_id}=d.${cohort_id} WHERE " + scope + " AND " + days)

    texts = [h.get("prompt", "") for h in history] + [prompt]
    years = re.findall(r"\b(?:19|20)\d{2}\b", " ".join(texts))
    year = years[-1] if years else None
    for room_turns in [h.get("turns", []) for h in history] + [turns]:
        for t in room_turns:
            if t.get("mode") == "Ask" and "which year" in t.get("payload", "").lower():
                supplied = re.findall(r"\b(?:19|20)\d{2}\b", str(t.get("observation", "")))
                if supplied:
                    year = supplied[-1]

    discovery_sql = ("SELECT date(d.${reporting_day}) AS observed_date,"
                     " d.${unique_count} AS daily_testers" + base
                     + (" AND strftime('%Y',d.${reporting_day})=" + q(year) if year else "")
                     + " ORDER BY d.${reporting_day}")
    discovery = found("observed_date")
    if not discovery:
        return read(discovery_sql)
    observed = discovery.get("rows", [])
    if not observed:
        return finish(discovery_sql, "No matching daily records; missing records do not establish zero attendance.")
    observed_years = sorted(set(str(r[0])[:4] for r in observed if r[0]))
    if year is None:
        if len(observed_years) != 1:
            return ("Ask", "Matching dates occur in " + ", ".join(observed_years) + ". Which year should I report?")
        year = observed_years[0]

    period = base + " AND strftime('%Y',d.${reporting_day})=" + q(year)
    daily_rows = [r for r in observed if str(r[0]).startswith(year + "-")]
    daily_sql = ("SELECT date(d.${reporting_day}) AS daily_date,"
                 " d.${unique_count} AS ${unique_count}" + period + " ORDER BY d.${reporting_day}")
    if daily:
        summary = "Distinct testers counted separately on the requested dates."
        if threshold is not None:
            complete = (len(daily_rows) == 2
                        and {str(r[0])[5:10] for r in daily_rows} == {"10-30", "10-31"}
                        and all(r[1] is not None for r in daily_rows))
            if complete and max(r[1] for r in daily_rows) >= threshold:
                summary += " These counts establish combined reach of at least " + str(threshold) + "."
            elif complete:
                summary += " Daily counts alone do not establish the requested combined reporting floor."
        return finish(daily_sql, summary)

    if len(daily_rows) != 2 or {str(r[0])[5:10] for r in daily_rows} != {"10-30", "10-31"}:
        return ("Abstain", "Daily coverage is missing or duplicated. Reconcile both requested dates before assessing combined reach.")
    if any(r[1] is None or r[1] < 0 for r in daily_rows):
        return ("Abstain", "Daily attendance counts are missing or invalid. Reconcile them before assessing combined reach.")

    roster = (" FROM ${members} a JOIN ${registers} r"
              " ON r.${register_id}=a.${register_id} JOIN ${cohorts} w"
              " ON w.${cohort_id}=r.${cohort_id} WHERE " + scope
              + " AND " + basis + "='eligible_during_trial'")
    count_sql = "SELECT COUNT(DISTINCT a.${member_id}) AS eligible_testers" + roster
    evidence = [
        ("lower_evidence", "SELECT MAX(d.${unique_count}) AS lower_evidence" + period),
        ("sum_evidence", "SELECT SUM(d.${unique_count}) AS sum_evidence" + period),
        ("${scope_label}", "SELECT " + basis + " AS ${scope_label}"
         " FROM ${registers} r JOIN ${cohorts} w"
         " ON w.${cohort_id}=r.${cohort_id} WHERE " + scope),
        ("eligible_testers", count_sql)]
    for alias, sql in evidence:
        if not found(alias):
            return read(sql)

    lo, hi = value("lower_evidence"), value("sum_evidence")
    coverage = found("${scope_label}").get("rows", [])
    if lo is None or hi is None or len(coverage) != 1 or hi < lo:
        return ("Abstain", "Daily evidence or register coverage is incomplete. Resolve the scoped records before reporting combined reach.")
    eligible = coverage[0][0] == "eligible_during_trial"
    if eligible:
        cap = value("eligible_testers")
        if cap is None or cap < lo:
            return ("Abstain", "Historical roster size conflicts with observed daily reach. Reconcile the register before reporting combined reach.")
        hi = min(hi, cap)

    upper = ("CASE WHEN (SELECT " + basis + " FROM ${registers} r"
             " JOIN ${cohorts} w ON w.${cohort_id}=r.${cohort_id} WHERE " + scope
             + ")='eligible_during_trial' THEN MIN(SUM(d.${unique_count}),("
             + count_sql + ")) ELSE SUM(d.${unique_count}) END")
    bounds = ("WITH bounds AS (SELECT MAX(d.${unique_count}) AS lo,"
              + upper + " AS hi" + period + ") SELECT ")

    if threshold is not None and claim and not explicit_bounds:
        selection = "(lo>=" + str(threshold) + ") AS claim_supported"
        if lo >= threshold:
            summary = "The evidence supports claiming at least " + str(threshold) + " distinct testers."
        elif hi < threshold:
            summary = "The claim is false: even the supported upper bound is below " + str(threshold) + "."
        else:
            summary = ("The claim is not justified by these records. Actual reach may meet "
                       + str(threshold) + "; cross-day attendance is unknown.")
        return finish(bounds + selection + " FROM bounds", summary)

    threshold_settled = threshold is not None and (lo >= threshold or hi < threshold)
    settled = lo == hi or threshold_settled
    if not settled and action == "inspect":
        checked = daily_sql.replace("daily_date", "checked_date")
        if not found("checked_date"):
            return read(checked)
        refreshed = count_sql.replace("eligible_testers", "checked_eligible_testers")
        if not found("checked_eligible_testers"):
            return read(refreshed)
        if len(overlap) > 1:
            return ("Abstain", "Matching daily and roster records cannot establish overlap. Supply attendance for both dates or request supported bounds.")
        action = None

    if not settled and action is None and not explicit_bounds:
        facts = "; ".join(str(r[0]) + ": " + str(r[1]) for r in daily_rows)
        if threshold is not None:
            return ("Ask", "Reach is " + str(lo) + "–" + str(hi) + "; whether it reached "
                    + str(threshold) + " is unknown. Report supported bounds, or wait for attendance to resolve overlap?")
        return ("Ask", facts + ". Reach is " + str(lo) + "–" + str(hi)
                + "; cross-day overlap is unknown. Report supported bounds, or wait for attendance?")

    if not settled and action == "other" and not explicit_bounds:
        return ("Abstain", "Exact cross-day overlap is unavailable. Request supported bounds or provide tester-level attendance covering both dates.")

    if threshold_settled and not explicit_bounds:
        selection = "(lo>=" + str(threshold) + ") AS reached_at_least_" + str(threshold)
        summary = "The supported bounds settle whether reach was at least " + str(threshold) + "."
    elif lo == hi and not explicit_bounds:
        selection = "lo AS ${unique_count}"
        summary = "The supported bounds establish exact combined reach."
    else:
        requested = deliverable_request.lower()
        lower = bool(re.search(r"\blower\b|\bminimum\b", requested))
        upper_only = bool(re.search(r"\bupper\b|\bmaximum\b", requested))
        selection = ("lo AS reach_lower" if lower and not upper_only else
                     "hi AS reach_upper" if upper_only and not lower else
                     "lo AS reach_lower, hi AS reach_upper")
        if lo == hi:
            summary = "The tight bounds establish exact combined reach."
        elif threshold is not None and not threshold_settled:
            summary = "The bounds do not settle whether reach was at least " + str(threshold) + "."
        else:
            summary = "Tight supported combined reach bounds; cross-day overlap is unavailable."
    return finish(bounds + selection + " FROM bounds", summary)
