def decide(s):
    def q(value):
        return "'" + str(value).replace("'", "''") + "'"

    def ident(value):
        return '"' + value.replace('"', '""') + '"'

    def columns(table):
        pattern = r'^\s*(?:"([^"]+)"|`([^`]+)`|(\w+))\s+(?:INTEGER|TEXT|REAL|NUMERIC|BOOLEAN|INT)\b'
        return [next(x for x in m.groups() if x)
                for m in re.finditer(pattern, str(s["catalog"].get(table, "")), re.I | re.M)]

    def bind(table, canonical, pattern):
        names = columns(table)
        if canonical in names:
            return ident(canonical)
        matches = [n for n in names if re.search(pattern, n.replace("_", " "), re.I)]
        return ident(matches[0]) if len(matches) == 1 else None

    def observed_turn(alias):
        for turn in reversed(s.get("turns", [])):
            if turn.get("mode") != "Read" or alias not in turn.get("columns", []):
                continue
            if re.search(r'\b(error|truncated)\b', str(turn.get("observation", "")), re.I):
                continue
            return turn
        return None

    def observed(alias):
        turn = observed_turn(alias)
        if turn is None:
            return None
        index = turn["columns"].index(alias)
        return [row[index] for row in turn.get("rows", [])]

    def read(sql):
        return "Read", sql

    def finish(alias, summary):
        turn = observed_turn(alias)
        if turn is None:
            return None
        if turn is not last_read:
            return read(turn["payload"])
        return "Result", ("RETURN rows" if turn.get("rows") else "RETURN empty") + "\nSummary: " + summary

    def clock(value):
        value = max(0, int(value))
        return "%02d:%02d" % (value // 60, value % 60)

    turns = s.get("turns", [])
    last_read = next((t for t in reversed(turns) if t.get("mode") == "Read"), None)
    if last_read and re.search(r'\b(error|truncated)\b', str(last_read.get("observation", "")), re.I):
        return "Abstain", "The last SQL read failed or was truncated. Resolve that read before reporting a verified result."

    texts = [h["prompt"] for h in s.get("history", [])] + [s["prompt"]]
    site = shift = None
    for text in reversed(texts):
        match = re.search(r'\bHub\s+[\w-]+', text, re.I)
        if site is None and match:
            site = "Hub " + match.group().split(None, 1)[1]
        match = re.search(r'\bshift\s+(\d+)', text, re.I)
        if shift is None and match:
            shift = int(match.group(1))
    if site is None or shift is None:
        return "Ask", "Which hub and shift should this report cover?"

    p = s["prompt"].lower()
    callback = bool(re.search(r'callback|follow.up|closing batch', p))
    roster_only = not callback and not re.search(r'miss|midnight|06:00', p)
    scope = "h.relay_name=" + q(site) + " AND r.relay_shift=" + str(shift)
    roster = " FROM relay_runs r JOIN relay_sites h ON h.relay_site=r.relay_site WHERE " + scope

    replies = [str(t.get("observation", "")) for t in turns if t.get("mode") == "Ask"]
    reply = replies[-1].lower() if replies else ""
    nudge = bool(re.search(r'nudg|records first|before requesting|inspect|check.*records', reply))
    slice_only = bool(re.search(r'\bslice\b|certified interval|only.*certified|known portion', reply or p))
    waiting = bool(re.search(r'\bwait\b|\bhold\b|\bwithhold\b|\bdefer\b', reply))
    bounds = bool(re.search(r'\bbounds\b|\brange\b|\blower\b|\bupper\b', reply))
    if waiting and not slice_only and not bounds and not re.search(r"\bdon.t wait\b|\bdo not wait\b", reply):
        return "Abstain", "Held as requested. Obtain carrier certification through 06:00 before reporting the whole shift."

    summaries = {
        "scheduled_runs": "Scheduled runs on the requested roster.",
        "missed_departure": "Missed-departure indicator for midnight to 06:00, excluding test scans.",
        "slice_missed_departure": "Missed-departure indicator for the agreed certified slice; remaining coverage is open.",
        "distinct_runs_needing_callback": "Distinct roster runs needing missed-departure callbacks.",
        "lower_bound": "Supported bounds for the requested report."
    }
    if last_read:
        for alias, summary in summaries.items():
            if alias in last_read.get("columns", []):
                return finish(alias, summary)
    if roster_only:
        return read("SELECT COUNT(*) AS scheduled_runs" + roster)

    count = observed("confirmed_runs")
    if count and count[0] > 0 and not callback and not slice_only and not bounds:
        return finish("confirmed_runs", "Yes. Confirmed carrier missed-departure run count for midnight to 06:00, excluding test scans.")

    cutoff = None
    if not callback:
        cutoff_values = observed("handoff_cutoff")
        if cutoff_values is not None:
            cutoff = cutoff_values[0] if cutoff_values else None
        else:
            table = "relay_sites_handoff_history" if "relay_sites_handoff_history" in s["catalog"] else "relay_sites"
            field = bind(table, "relay_site_handoff_at_min", r'handoff')
            explicit_snapshot = bool(re.search(r'\bas.of\b|\bat (?:the )?handoff\b|handoff snapshot|known at|recorded (?:by|before)', p))
            if field is not None:
                relation = (" FROM " + ident(table) + " c JOIN relay_sites h ON h.relay_site=c.relay_site"
                            if table != "relay_sites" else " FROM relay_sites h")
                owner = "c." if table != "relay_sites" else "h."
                return read("SELECT MAX(" + owner + field + ") AS handoff_cutoff" + relation +
                            " WHERE h.relay_name=" + q(site))
            if explicit_snapshot:
                return "Abstain", "No physical handoff clock identifies the requested snapshot. Supply its cutoff before reporting that historical view."
        if cutoff_values is not None and cutoff is None and re.search(r'\bas.of\b|\bat (?:the )?handoff\b|handoff snapshot', p):
            return "Abstain", "No handoff cutoff is recorded for this hub. Establish its cutoff before reporting the requested snapshot."

    sources = observed("source_value")
    if sources is None:
        return read("SELECT DISTINCT e.relay_source AS source_value FROM relay_events e"
                    " JOIN relay_runs r ON r.relay_run=e.relay_run"
                    " JOIN relay_sites h ON h.relay_site=r.relay_site WHERE " + scope +
                    " UNION SELECT DISTINCT f.relay_source FROM relay_frontiers f"
                    " JOIN relay_sites h ON h.relay_site=f.relay_site WHERE h.relay_name=" +
                    q(site) + " AND f.relay_shift=" + str(shift))

    sources = [v for v in sources if v is not None and "carrier" in str(v).lower()
               and "test" not in str(v).lower()]
    if not sources:
        wider = observed("public_source_value")
        if wider is None:
            return read("SELECT DISTINCT relay_source AS public_source_value FROM relay_events"
                        " UNION SELECT DISTINCT relay_source FROM relay_frontiers")
        sources = [v for v in wider if v is not None and "carrier" in str(v).lower()
                   and "test" not in str(v).lower()]
        if not sources:
            return "Abstain", "The public feed vocabulary identifies no production carrier source. Identify the applicable source before reporting."

    feeds = ",".join(q(v) for v in sources)
    kinds = observed("kind_value")
    if kinds is None:
        return read("SELECT DISTINCT relay_kind AS kind_value FROM relay_events WHERE LOWER(relay_kind) LIKE '%miss%'")
    kinds = [v for v in kinds if v is not None]
    if not kinds:
        wider = observed("public_kind_value")
        if wider is None:
            return read("SELECT DISTINCT relay_kind AS public_kind_value FROM relay_events")
        kinds = [v for v in wider if v is not None and re.search(r'miss', str(v), re.I)]
        if not kinds and wider:
            return "Abstain", "The public event vocabulary does not identify a missed-departure type. Establish which event type denotes a miss before reporting."

    base = (" FROM relay_runs r JOIN relay_sites h ON h.relay_site=r.relay_site"
            " JOIN relay_events e ON e.relay_run=r.relay_run WHERE " + scope +
            " AND e.relay_source IN (" + feeds + ") AND " +
            ("e.relay_kind IN (" + ",".join(q(v) for v in kinds) + ")" if kinds else "0") +
            " AND e.relay_valid_min>=0")
    if cutoff is not None:
        base += " AND e.relay_recorded_min<=" + str(int(cutoff))
    whole_sql = "SELECT COUNT(DISTINCT r.relay_run) AS confirmed_runs" + base + " AND e.relay_valid_min<360"

    if count is None and not callback and not slice_only:
        return read(whole_sql)

    through_field = bind("relay_frontiers", "relay_through_min", r'through|coverage.*(?:minute|min|clock)')
    certified_field = bind("relay_frontiers", "relay_certified", r'(?:certified|authenticated)(?: flag)?$')
    if through_field is None or certified_field is None:
        return "Abstain", "The described schema does not identify an unambiguous authenticated coverage frontier."

    coverage = observed("certified_through")
    if coverage is None:
        return read("SELECT f.relay_source AS feed, MAX(CASE WHEN f." + certified_field +
                    "=1 THEN f." + through_field + " END) AS certified_through"
                    " FROM relay_frontiers f JOIN relay_sites h ON h.relay_site=f.relay_site"
                    " WHERE h.relay_name=" + q(site) + " AND f.relay_shift=" + str(shift) +
                    " AND f.relay_source IN (" + feeds + ") GROUP BY f.relay_source")
    through = min([v if v is not None else 0 for v in coverage] or [0])
    if len(coverage) != len(sources):
        through = 0

    end = 360
    if slice_only:
        end = min(end, max(0, int(through)))
        slice_text = reply if reply else p
        minutes = re.search(r'(?:excluding|before|until|through|minute)\s+(?:minute\s+)?(\d+)(?![:\d])\b', slice_text)
        times = re.findall(r'\b(\d{1,2}):(\d{2})\b', slice_text)
        if minutes:
            end = min(end, int(minutes.group(1)))
        elif times:
            end = min(end, max(int(h) * 60 + int(m) for h, m in times))
    events = base + " AND e.relay_valid_min<" + str(end)

    if slice_only:
        alias = "distinct_runs_needing_callback" if callback else "slice_missed_departure"
        expression = "COUNT(DISTINCT r.relay_run)" if callback else "(COUNT(DISTINCT r.relay_run)>0)"
        return read("SELECT " + expression + " AS " + alias + events)

    if count is None:
        return read(whole_sql)

    if through >= 360:
        summary = ("Distinct roster runs needing missed-departure callbacks."
                   if callback else
                   ("Yes. Confirmed carrier missed-departure run count, excluding test scans."
                    if count[0] > 0 else
                    "No carrier departure was missed from midnight to 06:00; coverage is certified complete."))
        return finish("confirmed_runs", summary)

    population = observed("roster_ceiling")
    if population is None:
        return read("SELECT COUNT(*) AS roster_ceiling" + roster)

    if population and population[0] == 0:
        return finish("confirmed_runs", "No matching roster runs; the missed-departure run count is zero.")

    if reply and not nudge:
        if bounds:
            low = "COUNT(DISTINCT r.relay_run)"
            high = "(SELECT COUNT(*)" + roster + ")"
            if not callback:
                low, high = "(" + low + ">0)", "(" + high + ">0)"
            return read("SELECT " + low + " AS lower_bound," + high + " AS upper_bound" + events)
        return "Abstain", "Coverage is certified through " + clock(through) + "; specify the certified slice, bounds, or wait for 06:00 certification."

    if nudge:
        alias = "matching_records_" + str(len(replies))
        if observed(alias) is None:
            return read("SELECT COUNT(*) AS " + alias + ", MIN(e.relay_valid_min) AS earliest_miss,"
                        " MAX(e.relay_valid_min) AS latest_miss" + events)

    return "Ask", ("Found %s missed runs; roster ceiling %s; certified through %s. "
                   "Report midnight–%s only, bounds, or wait for 06:00 certification?"
                   % (count[0], population[0], clock(through), clock(through)))
