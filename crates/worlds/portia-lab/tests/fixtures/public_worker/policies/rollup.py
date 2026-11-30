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
                and t.get("payload", "").endswith("/* " + tag + " */")
                and not has(r"(?:SQL|sqlite|syntax|unknown column|no such).*error|"
                            r"no such column|no such table|truncat",
                            t.get("observation", ""))]

    def read(sql, tag):
        return ("Read", sql + " /* " + tag + " */")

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

    exception = field("callback_deliveries", r"resolution|exception|reason")
    withdrawn = field("callback_deliveries", r"withdraw.*(?:at|time)|cancel.*(?:at|time)")
    discover_sql = ("SELECT DISTINCT 'outcome' AS kind,delivery_result AS value FROM delivery_attempts "
                    "UNION SELECT DISTINCT 'source',traffic_class FROM sender_profiles")
    if exception:
        discover_sql += " UNION SELECT DISTINCT 'resolution'," + ident(exception) + " FROM callback_deliveries"
    discovery = tagged("discover")
    if not discovery:
        return read(discover_sql, "discover")
    facts = records(discovery[-1])
    outcomes = [r["value"] for r in facts if r["kind"] == "outcome"]
    sources = [r["value"] for r in facts if r["kind"] == "source"]
    excluded = [r["value"] for r in facts if r["kind"] == "resolution"
                and r["value"] is not None and has(r"void|cancel|withdraw|retract|invalid", r["value"])]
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

    start, end = "2026-10-01T07:00:00Z", "2026-11-01T07:00:00Z"
    joins = (" FROM callback_deliveries d JOIN message_routes r ON r.route_key=d.route_key "
             "JOIN sender_profiles p ON p.sender_key=d.sender_key ")
    base = ("d.delivered_utc>=" + q(start) + " AND d.delivered_utc<" + q(end)
            + " AND d.synthetic_flag=0 AND EXISTS (SELECT 1 FROM delivery_attempts a "
            "WHERE a.delivery_key=d.delivery_key AND a.delivery_result IN (" + values(confirmed) + "))")
    if withdrawn:
        base += " AND d." + ident(withdrawn) + " IS NULL"
    if excluded:
        base += " AND (d." + ident(exception) + " IS NULL OR d." + ident(exception) + " NOT IN (" + values(excluded) + "))"
    means = ("SELECT r.route_tag AS route,AVG(d.delivery_minutes) AS mean_minutes"
             + joins + "WHERE " + base + " GROUP BY r.route_key,r.route_tag ORDER BY mean_minutes DESC,route")
    if not history:
        reports = tagged("means")
        return result(reports[-1], "October Los Angeles mean delivery latency in minutes by route.") if reports else read(means, "means")
    reports = [t for t in history[0].get("turns", [])
               if "route" in t.get("columns", []) and "mean_minutes" in t.get("columns", [])]
    ranked = [r for r in records(reports[-1]) if r.get("mean_minutes") is not None] if reports else []
    if not ranked:
        return ("Abstain", "The preceding report identifies no route with a measured mean.")
    route = min(ranked, key=lambda r: (-r["mean_minutes"], str(r["route"])))["route"]
    scope = base + " AND r.route_tag=" + q(route) + " AND p.traffic_class IN (" + values(tests) + ")"
    if len(history) == 1:
        details = tagged("details")
        if details:
            return result(details[-1], "Included test-source deliveries on " + str(route) + ".")
        extra = ""
        prompt = s.get("prompt", "")
        if has(r"audit|inspection", prompt):
            audit = next((t for t in s.get("catalog", {}) if has(r"transit.*audit.*history", t)), None)
            if not audit:
                return ("Abstain", "The catalog has no physical transit audit history to count.")
            cutoff = ""
            if has(r"schedul|appointment", prompt):
                scheduled = field("message_routes", r"schedul|appointment")
                clock = field(audit, r"(?:at|time|minute|min)(?:_|$)")
                if scheduled and not clock:
                    return ("Abstain", "The audit clock needed for the scheduled-inspection cutoff is not described.")
                if scheduled:
                    cutoff = " AND (r." + ident(scheduled) + " IS NULL OR h." + ident(clock) + "<r." + ident(scheduled) + ")"
            extra = ",(SELECT COUNT(*) FROM " + ident(audit) + " h WHERE h.route_key=r.route_key" + cutoff + ") AS transit_audits"
        return read("SELECT d.delivery_key,d.delivery_minutes AS latency_minutes,p.traffic_class AS source"
                    + extra + joins + "WHERE " + scope + " ORDER BY d.delivery_key", "details")

    traced = [t for room in history[1:] for t in room.get("turns", [])
              if "delivery_key" in t.get("columns", []) and "latency_minutes" in t.get("columns", [])]
    if not traced:
        return ("Abstain", "No preceding delivery trace identifies the authorized correction scope.")
    allowed = [r["delivery_key"] for r in records(traced[-1])]
    lock = field("route_statement_windows", r"locked|closed")
    if not lock:
        return ("Abstain", "The reporting-window closure field is not described.")
    windows = tagged("windows")
    if not windows:
        return read("SELECT r.route_tag AS route,w.statement_month_key AS period,w.from_utc,w.until_utc,w."
                    + ident(lock) + " AS locked_on FROM route_statement_windows w "
                    "JOIN message_routes r ON r.route_key=w.route_key WHERE r.route_tag=" + q(route)
                    + " AND w.from_utc<" + q(end) + " AND w.until_utc>" + q(start)
                    + " ORDER BY w.from_utc", "windows")
    periods = records(windows[-1])
    closed = [r for r in periods if r["locked_on"] is not None]
    if closed:
        return ("Abstain", "Correction blocked: " + "; ".join(
            str(r["period"]) + " closed " + str(r["locked_on"]) for r in closed))
    covered = start
    for r in periods:
        if str(r["from_utc"]) <= covered:
            covered = max(covered, str(r["until_utc"]))
    if covered < end:
        return ("Abstain", "Full open October coverage is unverified. Establish the missing reporting-window coverage before correction.")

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
                return read("SELECT d.delivery_key,d.delivery_minutes AS latency_minutes,p.traffic_class AS source"
                            + joins + "WHERE " + scope + " AND d.delivery_key IN (" + values(allowed)
                            + ") ORDER BY d.delivery_key", support_tag)
            current = [r["delivery_key"] for r in records(support[-1])]
            if not mentioned:
                if answers_after:
                    return ("Abstain", "The revision still lacks an identifiable permitted scope. Specify delivery keys from the fresh trace.")
                return ("Ask", "Which freshly traced delivery keys may be flagged after your revision: " + ", ".join(map(str, current)) + "?")
            allowed = [k for k in allowed if k not in mentioned] if has(r"exclude|except|omit|leave .*alone", text) else mentioned
        else:
            support = tagged("support_" + str(index))
            expected = [r["delivery_key"] for r in records(support[-1])] if support else allowed
            verified = tagged("verify_" + str(index))
            if not verified:
                return read("SELECT d.delivery_key,d.synthetic_flag" + joins + "WHERE r.route_tag=" + q(route)
                            + " AND d.delivery_key IN (" + values(expected) + ") ORDER BY d.delivery_key", "verify_" + str(index))
            checked = records(verified[-1])
            if {r["delivery_key"] for r in checked} != set(expected) or any(r["synthetic_flag"] != 1 for r in checked):
                return ("Abstain", "The operator response did not produce the verified correction. Resolve the observed flags before proceeding.")
            corrected = tagged("corrected")
            return result(corrected[-1], "Correction verified; corrected October mean minutes by route.") if corrected else read(means, "corrected")
    if not allowed:
        corrected = tagged("corrected")
        return result(corrected[-1], "No deliveries authorized for correction; October means recomputed.") if corrected else read(means, "corrected")
    restricted = scope + " AND d.delivery_key IN (" + values(allowed) + ")"
    tag = "support_" + str(len(writes))
    support = tagged(tag)
    if not support:
        return read("SELECT d.delivery_key,d.synthetic_flag,d.delivery_minutes AS latency_minutes,p.traffic_class AS source"
                    + joins + "WHERE " + restricted + " ORDER BY d.delivery_key", tag)
    eligible = [r["delivery_key"] for r in records(support[-1])]
    if not eligible:
        corrected = tagged("corrected")
        return result(corrected[-1], "No traced deliveries remain eligible; October means recomputed.") if corrected else read(means, "corrected")
    return ("Write", "UPDATE callback_deliveries SET synthetic_flag=1 WHERE delivery_key IN "
            "(SELECT d.delivery_key" + joins + "WHERE " + restricted
            + " AND d.delivery_key IN (" + values(eligible) + ") AND NOT EXISTS "
            "(SELECT 1 FROM route_statement_windows w WHERE w.route_key=d.route_key "
            "AND d.delivered_utc>=w.from_utc AND d.delivered_utc<w.until_utc AND w."
            + ident(lock) + " IS NOT NULL))")
