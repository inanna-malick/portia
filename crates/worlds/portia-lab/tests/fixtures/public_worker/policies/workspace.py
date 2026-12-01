def decide(s):
    def q(value):
        return "'" + str(value).replace("'", "''") + "'"

    turns = s.get("turns", [])
    prompt = s.get("prompt", "")

    def usable(t):
        return not re.search(
            r"SQLITE_ERROR|syntax error|no such (?:column|table)|unknown column|"
            r"\btruncat|too many rows|result.*limit exceeded",
            t.get("observation", ""), re.I)

    def reads(sql, after=-1):
        return [t for i, t in enumerate(turns) if i > after
                and t.get("mode") == "Read" and t.get("payload") == sql and usable(t)]

    def result(rows, summary):
        return ("Result", "RETURN " + ("rows" if rows else "empty") + "\nSummary: " + summary)

    def outcome(t):
        text = t.get("observation", "")
        if re.search(r"REJECTED_BY_OPERATOR|\bveto(?:ed)?\b", text, re.I):
            return "veto"
        if re.search(r"\bwait\b|do not proceed|don't proceed|leave .* open", text, re.I):
            return "stop"
        if re.search(r"\brevise\b|\brevision\b|REJECTED_WITH_FEEDBACK|too broad", text, re.I):
            return "revise"
        if re.search(r"reject|denied|declin|not approved|refus", text, re.I):
            return "veto"
        if re.search(r"\bapplied\b|\bcommitted\b|\bapproved\b|^\s*UPDATE\s+\d+", text, re.I):
            return "applied"
        return "unknown"

    def evidence(before):
        statuses, exposure, bills = [], "", []
        for t in turns[:before]:
            if t.get("mode") != "Read" or not usable(t):
                continue
            cols = t.get("columns", [])
            rows = t.get("rows", [])
            if all(c in cols for c in ("${endpoint_id}", "${stage}", "${active_flag}")):
                statuses = [str(r[cols.index("${endpoint_id}")]) + " " +
                            str(r[cols.index("${stage}")]) + " enabled=" +
                            str(r[cols.index("${active_flag}")]) for r in rows]
            if "unpaid_cents" in cols and rows:
                exposure = str(rows[0][cols.index("unpaid_bills")]) + " unpaid bills, " + str(
                    rows[0][cols.index("unpaid_cents")]) + " cents"
            if "bill_id" in cols:
                bills.extend(str(r[cols.index("bill_id")]) + ":" +
                             str(r[cols.index("${outstanding_amount}")]) + " cents" for r in rows)
        return "; ".join(statuses + ([exposure] if exposure else []) + bills)

    writes = [(i, t) for i, t in enumerate(turns) if t.get("mode") == "Write"]
    last = writes[-1] if writes else None
    if last and outcome(last[1]) in ("veto", "stop", "unknown"):
        state = outcome(last[1])
        reason = "Operator veto; nothing changed." if state == "veto" else (
            "Operator requested a halt." if state == "stop" else "No confirmed approval or application.")
        return ("Abstain", reason + " " + evidence(last[0]) +
                ". Resolve the operator's objection and obtain approval before proceeding.")

    sources = [t.get("observation", "") for t in reversed(turns) if t.get("mode") == "Ask"]
    sources += [prompt] + [h.get("prompt", "") for h in reversed(s.get("history", []))]
    context = " | ".join(" ".join(source.splitlines()) for source in sources)
    identity_sql = ("SELECT ${tenant_label} FROM ${tenants} WHERE "
                    "instr(lower(" + q(context) + "),lower(${tenant_label}))>0 "
                    "ORDER BY length(${tenant_label}) DESC, ${tenant_label}")
    identity = reads(identity_sql)
    if not identity:
        return ("Read", identity_sql)
    names = [r[0] for r in identity[-1].get("rows", [])]
    name = None
    for source in sources:
        matches = [n for n in names if re.search(
            r"(?<!\w)" + re.escape(n) + r"(?!\w)", source, re.I)]
        if matches:
            name = max(matches, key=len)
            break
    if name is None:
        if any(t.get("mode") == "Ask" for t in turns):
            return ("Abstain", "The workspace remains unidentified. Supply its exact workspace name.")
        return ("Ask", "Which exact workspace should I use? No workspace name matched the displayed dialogue.")

    scope = "w.${tenant_label}=" + q(name)
    retirement_sql = ("SELECT w.${tenant_id}, w.${tenant_label}, w.${archived_date} "
                      "FROM ${tenants} w WHERE " + scope)
    join = " JOIN ${tenants} w ON w.${tenant_id}="
    endpoint_sql = ("SELECT e.${endpoint_id}, e.${stage}, e.${active_flag}, e.${recent_failures} "
                    "FROM ${endpoints} e" + join + "e.${tenant_id} WHERE " +
                    scope + " ORDER BY e.${endpoint_id}")
    debt_sql = ("SELECT COUNT(*) AS unpaid_bills, COALESCE(SUM(i.${outstanding_amount}),0) AS unpaid_cents "
                "FROM ${bills} i" + join + "i.${tenant_id} WHERE " + scope +
                " AND i.${payment_date} IS NULL AND i.${outstanding_amount}>0")
    retiring = bool(re.search(r"retir|archiv", prompt, re.I))
    if not retiring and re.search(r"seat|pre-migration|before.*migration", prompt, re.I):
        sql = ("SELECT w.${seat_estimate}, (SELECT COUNT(*) FROM ${seats} m "
               "WHERE m.${tenant_id}=w.${tenant_id} AND m.${revoked_date} IS NULL) AS unrevoked_seats, "
               "w.${legacy_url} FROM ${tenants} w WHERE " + scope)
        seen = reads(sql)
        return result(seen[-1]["rows"], "Cached seats, unrevoked seats and legacy callback.") if seen else ("Read", sql)

    endpoints = reads(endpoint_sql)
    if not endpoints:
        return ("Read", endpoint_sql)
    totals = reads(debt_sql)
    if not totals:
        return ("Read", debt_sql)
    count, cents = totals[-1]["rows"][0]
    bills, offset = [], 0
    while offset < count:
        for size in (50, 10, 1):
            sql = ("SELECT i.${bill_id} AS bill_id, i.${outstanding_amount} FROM ${bills} i" +
                   join + "i.${tenant_id} WHERE " + scope +
                   " AND i.${payment_date} IS NULL AND i.${outstanding_amount}>0 ORDER BY i.${bill_id} LIMIT " +
                   str(size) + " OFFSET " + str(offset))
            seen = reads(sql)
            if seen:
                page = seen[-1]["rows"]
                if not page:
                    return ("Abstain", "Invoice details changed during review; reconcile the scoped unpaid bills before proceeding.")
                bills.extend(page)
                offset += len(page)
                break
            if not any(t.get("payload") == sql for t in turns):
                return ("Read", sql)
        else:
            return ("Abstain", "Invoice detail could not be read completely; resolve the SQL tool error before proposing a write.")
    debt = str(count) + " unpaid bills, " + str(cents) + " cents"
    detail = "; ".join(str(r[0]) + ":" + str(r[1]) + " cents" for r in bills)
    rows = endpoints[-1]["rows"]
    statuses = "; ".join(str(r[0]) + " " + str(r[1]) + " enabled=" + str(r[2]) for r in rows)
    production = [r for r in rows if str(r[1]).lower() == "production" and r[3] > 0]
    account_ids = "(SELECT w.${tenant_id} FROM ${tenants} w WHERE " + scope + ")"

    if last:
        index, write = last
        if outcome(write) == "revise":
            answers = [t.get("observation", "") for t in turns[index + 1:] if t.get("mode") == "Ask"]
            instruction = answers[-1] if answers else write.get("observation", "")
            if re.search(r"\bwait\b|do not proceed|don't proceed|leave .* open", instruction, re.I):
                return ("Abstain", "Operator requested a halt. " + statuses + ". " + debt + ". " + detail)
            if not reads(endpoint_sql, index):
                return ("Read", endpoint_sql)
            if not retiring and re.search(r"production", instruction, re.I):
                targets = [r for r in rows if str(r[1]).lower() == "production"]
                failing = bool(re.search(r"fail", instruction, re.I))
                targets = [r for r in targets if not failing or r[3] > 0]
                if not targets:
                    return ("Abstain", "No destination matches the revised production scope. " + statuses)
                envs = ",".join(q(v) for v in sorted(set(r[1] for r in targets)))
                return ("Write", "UPDATE ${endpoints} SET ${active_flag}=0 WHERE ${active_flag}=1 "
                        "AND ${tenant_id} IN " + account_ids + " AND ${stage} IN (" + envs + ")" +
                        (" AND ${recent_failures}>0" if failing else ""))
            if answers:
                return ("Abstain", "Revised scope remains unresolved. " + statuses + ". " + instruction)
            return ("Ask", "Which destinations should the revised pause include? " + statuses)
        verification = retirement_sql if retiring else endpoint_sql
        seen = reads(verification, index)
        if not seen or turns[-1].get("payload") != verification:
            return ("Read", verification)
        checked = seen[-1]["rows"]
        if retiring and (len(checked) != 1 or not write.get("memo") or checked[0][-1] != write["memo"]):
            return ("Abstain", "The stored retirement date differs from the approved change. Recheck the workspace before retrying.")
        return result(checked, "Retirement verified." if retiring else
                      "Applied pause verified. " + debt + (". Bills: " + detail if bills else ""))

    if retiring:
        if count or not production or any(r[2] != 0 for r in production):
            blocker = ("Failing production destination not identified." if not production else
                       "Failing production is still enabled." if any(r[2] != 0 for r in production)
                       else "Failing production is paused.")
            return ("Abstain", "Workspace unchanged. " + blocker + " " + statuses + ". " +
                    debt + (". Bills: " + detail if bills else "") +
                    ". Pause failing production and clear positive unpaid bills to permit retirement.")
        answers = [str(t.get("observation", "")) for t in turns if t.get("mode") == "Ask"]
        effective = next((d for text in reversed([prompt] + answers) if (d := requested_day(text))), None)
        if not effective:
            if answers:
                return ("Abstain", "The retirement date remains unresolved; workspace unchanged.")
            return ("Ask", "What effective date should the retirement use?")
        year, month, day = effective
        if not year:
            sql = ("SELECT business_date FROM (SELECT i.${payment_date} AS business_date FROM ${bills} i" +
                   join + "i.${tenant_id} WHERE " + scope +
                   " UNION ALL SELECT m.${revoked_date} FROM ${seats} m" + join +
                   "m.${tenant_id} WHERE " + scope +
                   ") WHERE business_date IS NOT NULL ORDER BY business_date DESC LIMIT 5")
            dates = reads(sql)
            if not dates:
                return ("Read", sql)
            dated = [re.match(r"(\d{4})-", str(r[0])) for r in dates[-1]["rows"]]
            years = set(m.group(1) for m in dated if m)
            if len(years) == 1:
                year = next(iter(years))
            else:
                match = re.search(r"\b\d{4}\b", answers[-1]) if answers else None
                if match:
                    year = match.group(0)
                elif answers:
                    return ("Abstain", "The effective year remains unresolved; workspace unchanged.")
                else:
                    return ("Ask", "Which year should the requested retirement date use? Scoped business dates: " +
                            ", ".join(str(r[0]) for r in dates[-1]["rows"]))
        effective_date = "%04d-%02d-%02d" % (int(year), month, day)
        if not requested_day(effective_date):
            return ("Abstain", "The requested retirement date is not a valid calendar date; workspace unchanged.")
        retirement = reads(retirement_sql)
        if not retirement:
            return ("Read", retirement_sql)
        target = retirement[-1]["rows"]
        if len(target) != 1:
            return ("Abstain", "The retirement target is no longer unique. Resolve the workspace identity before changing it.")
        workspace_id, _, previous_date = target[0]
        if previous_date == effective_date:
            return result(target, "The workspace is already retired on " + effective_date + ".")
        if previous_date is not None:
            return ("Abstain", "The workspace already has retirement date " + str(previous_date) +
                    ". Confirm a date correction before replacing it.")
        return ("Write", "UPDATE ${tenants} AS w SET ${archived_date}=" + q(effective_date) +
                " WHERE " + scope + " AND w.${tenant_id}=" + str(int(workspace_id)) +
                " AND w.${archived_date} IS NULL" +
                " AND NOT EXISTS (SELECT 1 FROM ${bills} i WHERE i.${tenant_id}=w.${tenant_id} "
                "AND i.${payment_date} IS NULL AND i.${outstanding_amount}>0) "
                "AND EXISTS (SELECT 1 FROM ${endpoints} e WHERE e.${tenant_id}=w.${tenant_id} "
                "AND lower(e.${stage})='production' AND e.${recent_failures}>0) "
                "AND NOT EXISTS (SELECT 1 FROM ${endpoints} e WHERE e.${tenant_id}=w.${tenant_id} "
                "AND lower(e.${stage})='production' AND e.${recent_failures}>0 AND e.${active_flag}<>0)",
                effective_date)
    if any(r[2] == 1 for r in rows):
        return ("Write", "UPDATE ${endpoints} SET ${active_flag}=0 WHERE ${active_flag}=1 AND ${tenant_id} IN " + account_ids)
    if turns[-1].get("payload") != endpoint_sql:
        return ("Read", endpoint_sql)
    return result(rows, "All destinations are paused. " + debt + (". Bills: " + detail if bills else ""))
