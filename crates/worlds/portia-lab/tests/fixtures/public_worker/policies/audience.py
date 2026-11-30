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
        m = re.search(r"\btrial\s+([A-Z][\w-]*(?:[ \t]+[A-Z0-9][\w-]*)*)", text)
        return m.group(1).strip() if m else None

    tag = tag_in(prompt)
    if not tag:
        for room in reversed(history):
            tag = tag_in(room.get("prompt", ""))
            if tag:
                break
    if not tag:
        return ("Ask", "Which experiment tag identifies the trial?")

    required = ("trial_windows", "trial_day_rollups",
                "assignment_registers", "test_assignments")
    if any(t not in catalog for t in required):
        return ("Abstain", "The described tables do not support the requested daily reach and roster comparison.")

    definition = str(catalog["assignment_registers"])
    fields = re.findall(
        r'^\s*["`[]?(\w+)["`\]]?\s+(?:TEXT|VARCHAR|INTEGER|TIMESTAMP|DATE)\b',
        definition, re.I | re.M)
    basis = "coverage_basis" if "coverage_basis" in fields else None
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
        if re.search(r"\bnudged\b|inspect|check.*records|query.*database", text):
            return "inspect"
        negative_wait = re.search(r"don't wait|do not wait|not wait|rather than wait|instead of wait", text)
        if re.search(r"\bwait\b|hold off|\bpause\b|\bstop\b", text) and not negative_wait:
            return "wait"
        if re.search(r"bounds|interval|minimum|maximum|lower|upper|range|supported|report|proceed", text):
            return "bounds"
        return "other"

    prior = []
    for room in history:
        if tag_in(room.get("prompt", "")) not in (None, tag):
            continue
        prior.extend(t for t in room.get("turns", [])
                     if t.get("mode") == "Ask" and "overlap" in t.get("payload", "").lower())
    overlap = [t for t in turns
               if t.get("mode") == "Ask" and "overlap" in t.get("payload", "").lower()]
    decisions = prior + overlap
    choice = str(decisions[-1].get("observation", "")) if decisions else ""
    action = directive(choice) if decisions else None
    if action == "wait":
        return ("Abstain", "Waiting as requested. Tester-level attendance covering both dates is needed to determine exact combined reach.")

    scope = "w.experiment_tag = " + q(tag)
    days = "strftime('%m-%d',d.study_date) IN ('10-30','10-31')"
    base = (" FROM trial_day_rollups d JOIN trial_windows w"
            " ON w.trial_key=d.trial_key WHERE " + scope + " AND " + days)
    texts = [h.get("prompt", "") for h in history] + [prompt]
    years = re.findall(r"\b(?:19|20)\d{2}\b", " ".join(texts))
    year = years[-1] if years else None
    for room_turns in [h.get("turns", []) for h in history] + [turns]:
        for t in room_turns:
            if t.get("mode") == "Ask" and "which year" in t.get("payload", "").lower():
                supplied = re.findall(r"\b(?:19|20)\d{2}\b", str(t.get("observation", "")))
                if supplied:
                    year = supplied[-1]
    discovery_sql = ("SELECT date(d.study_date) AS observed_date,"
                     " d.distinct_testers AS daily_testers" + base
                     + (" AND strftime('%Y',d.study_date)=" + q(year) if year else "")
                     + " ORDER BY d.study_date")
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
    period = base + " AND strftime('%Y',d.study_date)=" + q(year)
    daily_rows = [r for r in observed if str(r[0]).startswith(year + "-")]
    daily_sql = ("SELECT date(d.study_date) AS daily_date,"
                 " d.distinct_testers AS distinct_testers" + period + " ORDER BY d.study_date")
    threshold = bool(re.search(r"(?:at least|>=)\s*100\b", prompt, re.I))
    daily = not threshold and bool(re.search(r"each day|separately|\bdaily\b|on each day", prompt, re.I))
    if daily:
        return finish(daily_sql, "Distinct testers counted separately on the requested dates.")
    if len(daily_rows) != 2 or {str(r[0])[5:10] for r in daily_rows} != {"10-30", "10-31"}:
        return ("Abstain", "Daily coverage is missing or duplicated. Reconcile both requested dates before assessing combined reach.")

    roster = (" FROM test_assignments a JOIN assignment_registers r"
              " ON r.register_key=a.register_key JOIN trial_windows w"
              " ON w.trial_key=r.trial_key WHERE " + scope
              + " AND " + basis + "='eligible_during_trial'")
    count_sql = "SELECT COUNT(DISTINCT a.tester_key) AS eligible_testers" + roster
    evidence = [
        ("lower_evidence", "SELECT MAX(d.distinct_testers) AS lower_evidence" + period),
        ("sum_evidence", "SELECT SUM(d.distinct_testers) AS sum_evidence" + period),
        ("coverage_basis", "SELECT " + basis + " AS coverage_basis"
         " FROM assignment_registers r JOIN trial_windows w"
         " ON w.trial_key=r.trial_key WHERE " + scope),
        ("eligible_testers", count_sql)]
    for alias, sql in evidence:
        if not found(alias):
            return read(sql)
    lo, hi = value("lower_evidence"), value("sum_evidence")
    coverage = found("coverage_basis").get("rows", [])
    if lo is None or hi is None or len(coverage) != 1:
        return ("Abstain", "Daily evidence or register coverage is incomplete. Resolve the scoped records before reporting combined reach.")
    eligible = coverage[0][0] == "eligible_during_trial"
    if eligible:
        cap = value("eligible_testers")
        if cap is None or cap < lo:
            return ("Abstain", "Historical roster size conflicts with observed daily reach. Reconcile the register before reporting combined reach.")
        hi = min(hi, cap)

    upper = ("CASE WHEN (SELECT " + basis + " FROM assignment_registers r"
             " JOIN trial_windows w ON w.trial_key=r.trial_key WHERE " + scope
             + ")='eligible_during_trial' THEN MIN(SUM(d.distinct_testers),("
             + count_sql + ")) ELSE SUM(d.distinct_testers) END")
    bounds = ("WITH bounds AS (SELECT MAX(d.distinct_testers) AS lo,"
              + upper + " AS hi" + period + ") SELECT ")
    settled = lo == hi or (threshold and (lo >= 100 or hi < 100))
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
    if not settled and action is None:
        facts = "; ".join(str(r[0]) + ": " + str(r[1]) for r in daily_rows)
        return ("Ask", facts + ". Reach is " + str(lo) + "–" + str(hi)
                + "; cross-day overlap is unknown. Report supported bounds, or wait for attendance?")
    if not settled and action == "other":
        return ("Abstain", "Exact cross-day overlap is unavailable. Request supported bounds or provide tester-level attendance covering both dates.")
    if threshold and (lo >= 100 or hi < 100):
        selection = "(lo>=100) AS reached_at_least_100"
        summary = "The supported bounds settle whether reach was at least 100."
    elif lo == hi:
        selection, summary = "lo AS distinct_testers", "The supported bounds establish exact combined reach."
    else:
        requested = prompt.lower() + " " + choice.lower()
        lower = bool(re.search(r"\blower\b|\bminimum\b", requested))
        upper_only = bool(re.search(r"\bupper\b|\bmaximum\b", requested))
        selection = ("lo AS reach_lower" if lower and not upper_only else
                     "hi AS reach_upper" if upper_only and not lower else
                     "lo AS reach_lower, hi AS reach_upper")
        summary = ("The bounds do not settle whether reach was at least 100." if threshold
                   else "Tight supported combined reach bounds; cross-day overlap is unavailable.")
    return finish(bounds + selection + " FROM bounds", summary)
