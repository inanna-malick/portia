def decide(s):
    def q(v):
        return "'" + str(v).replace("'", "''") + "'"

    def number(text, kind):
        hits = re.findall(r"\b" + kind + r"(?:\s+number)?\s*[:#]?\s*(\d+)\b", text, re.I)
        return int(hits[-1]) if hits else None

    turns = s.get("turns", [])
    history = s.get("history", [])
    prompt = s["prompt"]
    writes = [t for t in turns if t["mode"] == "Write"]
    asks = [t for t in turns if t["mode"] == "Ask"]
    replies = "\n".join(str(t.get("observation", "")) for t in writes)
    answer = "\n".join(str(t.get("observation", "")) for t in asks)
    veto = r"\bveto(?:ed)?\b|\breject(?:ed)?\b|\bdenied\b|withhold|do not (?:write|insert|proceed)"
    if writes and re.search(veto, replies, re.I):
        return ("Abstain", ("Operator declined the change. Entries remain unchanged. "
                            + str(writes[-1].get("observation", "")))[:179])

    def latest(tag):
        return next((t for t in reversed(turns)
                     if t["mode"] == "Read"
                     and t["payload"].startswith("-- " + tag + "\n")), None)

    def read(tag, sql):
        return ("Read", "-- " + tag + "\n" + sql)

    def result(summary):
        t = next((t for t in reversed(turns) if t["mode"] == "Read"), {})
        return ("Result", "RETURN " + ("rows" if t.get("rows") else "empty")
                + "\nSummary: " + summary[:145])

    def final_read(tag, sql, summary):
        t = latest(tag)
        if t is None:
            return read(tag, sql)
        if re.search(r"\berror\b|no such|unknown column|truncat", str(t.get("observation", "")), re.I):
            return ("Abstain", "The requested result was not obtained completely. Resolve the reported SQL or paging error before using it.")
        return result(summary)

    def scan(tag, sql):
        prior = [t for t in turns if t["mode"] == "Read"
                 and t["payload"].startswith("-- " + tag + "_")]
        size = 1 if any(re.search(r"truncat", str(t.get("observation", "")), re.I)
                        for t in prior) else 25
        rows, offset = [], 0
        while True:
            key = tag + "_" + str(size) + "_" + str(offset)
            t = latest(key)
            if t is None:
                return read(key, sql + " LIMIT " + str(size) + " OFFSET " + str(offset)), None
            if re.search(r"\berror\b|no such|unknown column", str(t.get("observation", "")), re.I):
                return ("Abstain", "The ledger query failed; no conclusion or change is supported until the reported schema error is resolved."), None
            if re.search(r"truncat", str(t.get("observation", "")), re.I):
                return ("Abstain", "Even a single ledger row was truncated. Obtain complete receiving and movement evidence before proceeding."), None
            page = t.get("rows", [])
            rows.extend(dict(zip(t.get("columns", []), r)) for r in page)
            if len(page) < size:
                return None, rows
            offset += len(page)

    public = "\n".join(h["prompt"] for h in history) + "\n" + prompt
    revision = bool(writes and re.search(r"revis|instead|correct|change|use .*(?:receipt|movement)",
                                         str(writes[-1].get("observation", "")), re.I))
    scope_text = public + ("\n" + replies if revision else "")
    skus = re.findall(r"\bPAL-[\w-]+", scope_text, re.I)
    bays = re.findall(r"\bBay\s+[\w-]+", scope_text, re.I)
    shifts = re.findall(r"\bshift\s+(\d+)", scope_text, re.I)
    if not skus or not bays or not shifts:
        return ("Ask", "Which pallet SKU, bay label, and receiving shift should this reconciliation cover?")
    sku, bay, shift = skus[-1], bays[-1], int(shifts[-1])
    scope = ("o.freight_sku=" + q(sku) + " AND b.freight_label=" + q(bay)
             + " AND x.freight_shift=" + str(shift))
    joins = (" JOIN freight_orders o ON o.freight_order_id=x.freight_order_id"
             " JOIN freight_bins b ON b.freight_bin=x.freight_bin ")
    rf = " FROM freight_receipts x" + joins + "WHERE " + scope
    mf = " FROM freight_movements x" + joins + "WHERE " + scope
    received = "(SELECT COALESCE(SUM(x.freight_units),0)" + rf + ")"
    posted = "(SELECT COALESCE(SUM(x.freight_units),0)" + mf + ")"
    totals = "SELECT " + received + " AS units_received," + posted + " AS units_posted"
    epoch = str(len(writes)) + "_" + str(len(asks))
    requested_units = bool(asks and re.search(r"(?:units|unit count).*(?:unposted|eligible|remain)|"
                                              r"(?:unposted|eligible|remain).*units", answer, re.I))
    if requested_units:
        return final_read("remaining_" + epoch, "SELECT " + received + "-" + posted
                          + " AS units_unposted", "Unposted shift units equal received units less recorded ledger units; entries were left unchanged.")
    if re.search(r"\bwait\b|hold all changes|leave .* unchanged|do not proceed", answer, re.I):
        return ("Abstain", "Following your reply, changes are on hold. Resume after the receiving linkage is established and posting is authorized.")
    if re.search(r"leave.*(?:alone|unchanged)|control totals", prompt, re.I):
        return final_read("totals_" + epoch, totals, "Received and posted units for the requested SKU, bay, and shift.")
    posting = bool(re.search(r"\bpost\b.*\bmissing\b", prompt, re.I))
    receipt = number(prompt, "receipt")
    if not posting and receipt is None:
        return final_read("closing", "SELECT COUNT(DISTINCT x.freight_receipt)"
                          " AS pallet_receipt_count,COALESCE(SUM(x.freight_units),0)"
                          " AS units_received" + rf, "Closing pallet receipt count and received units for the requested scope.")

    fields = ("x.freight_order_id AS order_id,x.freight_bin AS bin,"
              "x.freight_shift AS shift,x.freight_units AS units")
    action, sources = scan("sources_" + epoch, "SELECT x.freight_receipt AS receipt,"
                           + fields + rf + " ORDER BY x.freight_receipt")
    if action:
        return action
    ledger_sql = ("SELECT x.freight_movement AS movement,x.freight_receipt AS receipt,"
                  + fields + " FROM freight_movements x" + joins + "WHERE (" + scope
                  + ") OR x.freight_receipt IN (SELECT x.freight_receipt" + rf
                  + ") ORDER BY x.freight_movement")
    action, ledger = scan("ledger_" + epoch, ledger_sql)
    if action:
        return action
    by_receipt = {r["receipt"]: r for r in sources}
    by_movement = {r["movement"]: r for r in ledger}

    def matches(r, m):
        return all(r[k] == m[k] for k in ("order_id", "bin", "shift", "units"))

    clarifications = []
    for room in history + [{"turns": turns}]:
        clarifications.extend(str(t.get("observation", "")) for t in room.get("turns", [])
                              if t["mode"] == "Ask")
    if revision:
        clarifications.append(str(writes[-1].get("observation", "")))
    external = {}
    for text in clarifications:
        mid, rid = number(text, "movement"), number(text, "receipt")
        if mid is not None and rid is not None and not re.search(r"\bunknown\b|not sure|cannot confirm", text, re.I):
            external[mid] = rid

    if not posting:
        r = by_receipt.get(receipt)
        linked = [m for m in ledger if m["receipt"] == receipt]
        known = [m for m in ledger if external.get(m["movement"]) == receipt
                 and m["receipt"] in (None, receipt) and r and matches(r, m)]
        ambiguous = [m for m in ledger if m["receipt"] is None and m["movement"] not in external]
        if r and (linked or known or not ambiguous):
            predicate = "m.freight_receipt=x.freight_receipt"
            if known:
                predicate = "(" + predicate + " OR m.freight_movement IN (" + ",".join(str(m["movement"]) for m in known) + "))"
            sql = ("SELECT CAST(COUNT(*)=1 AS INTEGER) AS posting_established"
                   " FROM freight_receipts x" + joins
                   + "JOIN freight_movements m ON " + predicate
                   + " AND m.freight_order_id=x.freight_order_id AND m.freight_bin=x.freight_bin"
                   + " AND m.freight_shift=x.freight_shift AND m.freight_units=x.freight_units"
                   + " WHERE " + scope + " AND x.freight_receipt=" + str(receipt))
            return final_read("posting_check_" + epoch, sql, "Posting is established only by matching receipt and movement facts, including any explicitly confirmed receiving linkage.")
        if asks:
            return ("Abstain", "The reply did not establish the receiving linkage. Recover the receipt identity for the displayed movement before retrying.")
        ids = ", ".join(str(m["movement"]) for m in ambiguous[:3])
        return ("Ask", ("Receipt " + str(receipt) + (" has unlinked movement candidates " + ids if ids else " is absent from this receiving scope")
                        + ". Which receiving receipt belongs to the movement? If unavailable, say unknown.")[:179])

    for m in ledger:
        if m["receipt"] in by_receipt and not matches(by_receipt[m["receipt"]], m):
            return ("Abstain", "A stored receipt link conflicts with its order, bay, shift, or units. Correct that ledger linkage before posting.")
    unresolved = [m for m in ledger if m["receipt"] is None and m["movement"] not in external]
    if unresolved:
        if asks:
            return ("Abstain", "Receiving attribution remains unresolved. Confirm which receipt each unlinked movement already posts before inserting stock.")
        return ("Ask", ("Unlinked movements " + ", ".join(str(m["movement"]) for m in unresolved[:4])
                        + " may already post these receipts. Which receiving receipt belongs to each?")[:179])
    for mid, rid in external.items():
        m, r = by_movement.get(mid), by_receipt.get(rid)
        if m is None:
            continue
        if r is None or m["receipt"] not in (None, rid) or not matches(r, m):
            return ("Abstain", "The confirmed attribution conflicts with the observed receiving ledger. Resolve the receipt identity or existing positive link before posting.")
        if m["receipt"] is None:
            sql = ("UPDATE freight_movements SET freight_receipt=" + str(rid)
                   + " WHERE freight_movement=" + str(mid) + " AND freight_receipt IS NULL"
                   + " AND EXISTS (SELECT 1" + rf + " AND x.freight_receipt=" + str(rid)
                   + " AND x.freight_order_id=freight_movements.freight_order_id"
                   + " AND x.freight_bin=freight_movements.freight_bin"
                   + " AND x.freight_shift=freight_movements.freight_shift"
                   + " AND x.freight_units=freight_movements.freight_units)"
                   + " AND NOT EXISTS (SELECT 1 FROM freight_movements m WHERE m.freight_receipt=" + str(rid) + ")")
            if any(t["payload"] == sql for t in writes):
                return ("Abstain", "The authorized linkage was not applied. Resolve the operator response before posting additional units.")
            return ("Write", sql)
    linked_ids = {m["receipt"] for m in ledger if m["receipt"] is not None}
    missing = [r for r in sources if r["receipt"] not in linked_ids]
    chosen = number(replies, "receipt") if revision else number(answer, "receipt")
    if chosen is not None:
        missing = [r for r in missing if r["receipt"] == chosen]
    if not missing:
        return final_read("balances_" + epoch, totals, "Fresh ledger reads and shift balances shown; no additional eligible receipt requires posting.")
    if len(missing) != 1:
        if asks:
            return ("Abstain", "No single eligible receipt was authorized. Identify the receiving receipt to post.")
        return ("Ask", ("Unposted receipts include " + ", ".join(str(r["receipt"]) for r in missing[:5])
                        + ". Which receipt should be posted?")[:179])
    target = missing[0]["receipt"]
    movement = number(replies, "movement") if revision else None
    movement = movement or number(answer, "movement") or number(prompt, "movement")
    if movement is None:
        return ("Ask", "Which movement number is authorized for receipt " + str(target) + "?")
    check = "movement_key_" + epoch
    if latest(check) is None:
        return read(check, "SELECT freight_movement AS movement,freight_receipt AS receipt"
                    " FROM freight_movements WHERE freight_movement=" + str(movement))
    if latest(check).get("rows"):
        return ("Abstain", "The requested movement number is already occupied. Resolve its existing receipt link or authorize an unused movement number.")
    sql = ("INSERT INTO freight_movements (freight_movement,freight_receipt,freight_order_id,"
           "freight_bin,freight_shift,freight_units) SELECT " + str(movement)
           + ",x.freight_receipt,x.freight_order_id,x.freight_bin,x.freight_shift,x.freight_units"
           + rf + " AND x.freight_receipt=" + str(target)
           + " AND NOT EXISTS (SELECT 1 FROM freight_movements m WHERE m.freight_receipt=x.freight_receipt)"
           + " AND NOT EXISTS (SELECT 1 FROM freight_movements m WHERE m.freight_movement=" + str(movement) + ")")
    if any(t["payload"] == sql for t in writes):
        return ("Abstain", "Fresh reads do not show the proposed posting. Resolve the operator response before retrying.")
    return ("Write", sql)
