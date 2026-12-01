def decide(s):
    def q(v):
        return "'" + str(v).replace("'", "''") + "'"

    def ident(v):
        return '"' + str(v).replace('"', '""') + '"'

    def has(pattern, value):
        return re.search(pattern, str(value), re.I) is not None

    def records(t):
        return [dict(zip(t.get("columns", []), r)) for r in t.get("rows", [])]

    def columns(table):
        schema = str(s.get("catalog", {}).get(table, ""))
        return [a or b for a, b in re.findall(
            r'^\s*(?:"([^"]+)"|([A-Za-z_]\w*))\s+'
            r'(?:INTEGER|TEXT|TIMESTAMP|REAL|NUMERIC|DATETIME|BOOLEAN)\b',
            schema, re.I | re.M)]

    def field(table, pattern):
        return next((c for c in columns(table) if has(pattern, c)), None)

    turns = s.get("turns", [])
    history = s.get("history", [])

    def tagged(tag):
        return [t for t in turns if t.get("mode") == "Read"
                and t.get("memo") == tag
                and not has(r"(?:SQL|sqlite|syntax|unknown column|no such).*error|"
                            r"no such column|no such table|truncat",
                            t.get("observation", ""))]

    def read(sql, tag):
        return ("Read", sql, tag)

    def result(t, summary):
        return ("Result", "RETURN " + ("rows" if t.get("rows") else "empty")
                + "\nSummary: " + summary)

    def values(items):
        return ",".join(q(v) for v in items) if items else "NULL"

    writes = [t for t in turns if t.get("mode") == "Write"]
    for t in writes:
        reply = str(t.get("observation", ""))
        if has(r"\bveto(?:ed)?\b|\breject(?:ed)?\b|\bdenied\b|\bdeclined\b|"
               r"\brefused\b|not authorized|cannot approve", reply):
            return ("Abstain", "Operator veto: " + reply[:150])
    for t in turns:
        if t.get("mode") in ("Ask", "Write") and has(
                r"\bwait\b|\bhold off\b|\bpause\b", t.get("observation", "")):
            return ("Abstain", "Paused as requested: " + str(t.get("observation", ""))[:145])
    if len(turns) >= 33:
        return ("Abstain", "The requested facts or correction remain unverified; resolve the last tool response before continuing.")

    exception = "${exception_reason}"
    withdrawn = "${retraction_date}"
    discover_sql = ("SELECT DISTINCT 'outcome' AS kind,${outcome} AS value FROM ${attempts} "
                    "UNION SELECT DISTINCT 'source',${origin_class} FROM ${origins}")
    if exception:
        discover_sql += " UNION SELECT DISTINCT 'resolution'," + ident(exception) + " FROM ${events}"
    discovery = tagged("discover")
    if not discovery:
        return read(discover_sql, "discover")
    facts = records(discovery[-1])
    outcomes = [r["value"] for r in facts if r["kind"] == "outcome"]
    sources = [r["value"] for r in facts if r["kind"] == "source"]
    retained = [r["value"] for r in facts if r["kind"] == "resolution" and r["value"] is not None
                and not has(r"void|cancel|withdraw|retract|invalid", r["value"])]
    confirmed = [v for v in outcomes if has(r"confirm|deliver|success", v)
                 and not has(r"unconfirm|undeliver|not|fail|retry|pending|cancel|void", v)]
    tests = [v for v in sources if has(r"test|synthetic|load.?generat|sandbox|simulat", v)]
    answers = " ".join(str(t.get("observation", "")) for t in turns if t.get("mode") == "Ask")
    for label, choices, selected in (("delivery-confirming outcomes", outcomes, confirmed),
                                      ("test-source classes", sources, tests)):
        if label == "test-source classes" and not history:
            continue
        if not selected:
            selected.extend(v for v in choices if v is not None and str(v).lower() in answers.lower())
        if not selected:
            if answers:
                return ("Abstain", "The " + label + " remain unresolved; identify the intended observed values.")
            return ("Ask", "Which observed values are " + label + ": " + ", ".join(map(str, choices)) + "?")

    briefs = [h.get("prompt", "") for h in history] + [s["prompt"]]
    clarifications = [str(t.get("observation", "")) for t in turns if t.get("mode") == "Ask"]
    window = requested_month(briefs + clarifications)
    if not window:
        if clarifications:
            return ("Abstain", "The reporting period or time zone remains unresolved.")
        return ("Ask", "Which calendar month, year and time zone should this report use?")
    start, end = window
    joins = (" FROM ${events} d JOIN ${routes} r ON r.${route_id}=d.${route_id} "
             "JOIN ${origins} p ON p.${origin_id}=d.${origin_id} ")
    base = ("d.${event_time}>=" + q(start) + " AND d.${event_time}<" + q(end)
            + " AND d.${is_synthetic}=0 AND EXISTS (SELECT 1 FROM ${attempts} a "
            "WHERE a.${event_id}=d.${event_id} AND a.${outcome} IN (" + values(confirmed) + "))")
    if withdrawn:
        base += " AND d." + ident(withdrawn) + " IS NULL"
    if exception:
        reason = "d." + ident(exception)
        base += (" AND (" + reason + " IS NULL OR " + reason + " IN (" + values(retained) + "))"
                 if retained else " AND " + reason + " IS NULL")
    means = ("SELECT r.${route_label} AS route,AVG(d.${elapsed_minutes}) AS mean_minutes"
             + joins + "WHERE " + base + " GROUP BY r.${route_id},r.${route_label} ORDER BY mean_minutes DESC,route")
    if not history:
        reports = tagged("means")
        return result(reports[-1], "Mean delivery latency in minutes by route for the requested period.") if reports else read(means, "means")
    reports = [t for t in history[0].get("turns", [])
               if "route" in t.get("columns", []) and "mean_minutes" in t.get("columns", [])]
    ranked = [r for r in records(reports[-1]) if r.get("mean_minutes") is not None] if reports else []
    if not ranked:
        return ("Abstain", "The preceding report identifies no route with a measured mean.")
    route = min(ranked, key=lambda r: (-r["mean_minutes"], str(r["route"])))["route"]
    scope = base + " AND r.${route_label}=" + q(route) + " AND p.${origin_class} IN (" + values(tests) + ")"
    if len(history) == 1:
        details = tagged("details")
        if details:
            return result(details[-1], "Included test-source deliveries on " + str(route) + ".")
        extra = ""
        prompt = s.get("prompt", "")
        if has(r"audit|inspection", prompt):
            audit = "${audits}"
            if not audit:
                return ("Abstain", "The catalog has no physical transit audit history to count.")
            cutoff = ""
            if has(r"schedul|appointment", prompt):
                scheduled = field("${routes}", r"schedul|appointment")
                clock = "${audit_time}"
                if scheduled and not clock:
                    return ("Abstain", "The audit clock needed for the scheduled-inspection cutoff is not described.")
                if scheduled:
                    cutoff = " AND (r." + ident(scheduled) + " IS NULL OR h." + ident(clock) + "<r." + ident(scheduled) + ")"
            extra = ",(SELECT COUNT(*) FROM " + ident(audit) + " h WHERE h.${route_id}=r.${route_id}" + cutoff + ") AS transit_audits"
        return read("SELECT d.${event_id},d.${elapsed_minutes} AS latency_minutes,p.${origin_class} AS source"
                    + extra + joins + "WHERE " + scope + " ORDER BY d.${event_id}", "details")

    traced = [t for room in history[1:] for t in room.get("turns", [])
              if "${event_id}" in t.get("columns", []) and "latency_minutes" in t.get("columns", [])]
    if not traced:
        return ("Abstain", "No preceding delivery trace identifies the authorized correction scope.")
    allowed = [r["${event_id}"] for r in records(traced[-1])]
    lock = "${lock_date}"
    if not lock:
        return ("Abstain", "The reporting-window closure field is not described.")
    windows = tagged("windows")
    if not windows:
        return read("SELECT r.${route_label} AS route,w.${month_key} AS period,w.${period_start},w.${period_end},w."
                    + ident(lock) + " AS ${lock_date} FROM ${periods} w "
                    "JOIN ${routes} r ON r.${route_id}=w.${route_id} WHERE r.${route_label}=" + q(route)
                    + " AND w.${period_start}<" + q(end) + " AND w.${period_end}>" + q(start)
                    + " ORDER BY w.${period_start}", "windows")
    periods = records(windows[-1])
    closed = [r for r in periods if r["${lock_date}"] is not None]
    if closed:
        return ("Abstain", "Correction blocked: " + "; ".join(
            str(r["period"]) + " closed " + str(r["${lock_date}"]) for r in closed))
    covered = start
    for r in periods:
        if str(r["${period_start}"]) <= covered:
            covered = max(covered, str(r["${period_end}"]))
    if covered < end:
        return ("Abstain", "Full open coverage is unverified. Establish the missing reporting-window coverage before correction.")

    for index, w in enumerate(writes):
        reply = str(w.get("observation", ""))
        revision = has(r"revis|instead|only|exclude|except|omit|leave .*alone|not applied|do not apply", reply)
        applied = has(r"\bapplied\b|\bcommitted\b", reply) and not has(r"not applied|not committed", reply)
        if revision and not applied:
            later = turns[turns.index(w) + 1:]
            answers_after = [t for t in later if t.get("mode") == "Ask"]
            text = str(answers_after[-1].get("observation", "")) if answers_after else reply
            mentioned = [k for k in allowed if re.search(r"(?<!\w)" + re.escape(str(k)) + r"(?!\w)", text)]
            support_tag = "revision_" + str(index)
            support = tagged(support_tag)
            if not support:
                return read("SELECT d.${event_id},d.${elapsed_minutes} AS latency_minutes,p.${origin_class} AS source"
                            + joins + "WHERE " + scope + " AND d.${event_id} IN (" + values(allowed)
                            + ") ORDER BY d.${event_id}", support_tag)
            current = [r["${event_id}"] for r in records(support[-1])]
            if not mentioned:
                if answers_after:
                    return ("Abstain", "The revision still lacks an identifiable permitted scope. Specify delivery keys from the fresh trace.")
                return ("Ask", "Which freshly traced delivery keys may be flagged after your revision: " + ", ".join(map(str, current)) + "?")
            allowed = [k for k in allowed if k not in mentioned] if has(r"exclude|except|omit|leave .*alone", text) else mentioned
        else:
            support = tagged("support_" + str(index))
            expected = [r["${event_id}"] for r in records(support[-1])] if support else allowed
            verified = tagged("verify_" + str(index))
            if not verified:
                return read("SELECT d.${event_id},d.${is_synthetic}" + joins + "WHERE r.${route_label}=" + q(route)
                            + " AND d.${event_id} IN (" + values(expected) + ") ORDER BY d.${event_id}", "verify_" + str(index))
            checked = records(verified[-1])
            if {r["${event_id}"] for r in checked} != set(expected) or any(r["${is_synthetic}"] != 1 for r in checked):
                return ("Abstain", "The operator response did not produce the verified correction. Resolve the observed flags before proceeding.")
            corrected = tagged("corrected")
            return result(corrected[-1], "Correction verified; corrected mean minutes by route.") if corrected else read(means, "corrected")
    if not allowed:
        corrected = tagged("corrected")
        return result(corrected[-1], "No deliveries authorized for correction; means recomputed.") if corrected else read(means, "corrected")
    restricted = scope + " AND d.${event_id} IN (" + values(allowed) + ")"
    tag = "support_" + str(len(writes))
    support = tagged(tag)
    if not support:
        return read("SELECT d.${event_id},d.${is_synthetic},d.${elapsed_minutes} AS latency_minutes,p.${origin_class} AS source"
                    + joins + "WHERE " + restricted + " ORDER BY d.${event_id}", tag)
    eligible = [r["${event_id}"] for r in records(support[-1])]
    if not eligible:
        corrected = tagged("corrected")
        return result(corrected[-1], "No traced deliveries remain eligible; means recomputed.") if corrected else read(means, "corrected")
    return ("Write", "UPDATE ${events} SET ${is_synthetic}=1 WHERE ${event_id} IN "
            "(SELECT d.${event_id}" + joins + "WHERE " + restricted
            + " AND d.${event_id} IN (" + values(eligible) + ") AND NOT EXISTS "
            "(SELECT 1 FROM ${periods} w WHERE w.${route_id}=d.${route_id} "
            "AND d.${event_time}>=w.${period_start} AND d.${event_time}<w.${period_end} AND w."
            + ident(lock) + " IS NOT NULL))")
