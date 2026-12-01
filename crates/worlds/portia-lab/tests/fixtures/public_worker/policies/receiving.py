def decide(s):
    def q(value):
        return "'" + str(value).replace("'", "''") + "'"

    def number(text, kind):
        hits = re.findall(
            r"\b" + kind + r"(?:\s+number)?\s*[:#]?\s*(\d+)\b",
            str(text), re.I
        )
        return int(hits[-1]) if hits else None

    turns = s.get("turns", [])
    history = s.get("history", [])
    prompt = s.get("prompt", "")
    writes = [t for t in turns if t.get("mode") == "Write"]
    asks = [t for t in turns if t.get("mode") == "Ask"]
    last_reply = str(writes[-1].get("observation", "")) if writes else ""
    answer = str(asks[-1].get("observation", "")) if asks else ""
    epoch = str(len(writes)) + "_" + str(len(asks))

    def latest(tag):
        return next(
            (t for t in reversed(turns)
             if t.get("mode") == "Read"
             and t.get("memo") == tag),
            None
        )

    def read(tag, sql):
        return ("Read", sql, tag)

    def bad(t):
        return bool(re.search(
            r"\berror\b|no such|unknown column|truncat",
            str(t.get("observation", "")), re.I
        ))

    def result(summary):
        last = next(
            (t for t in reversed(turns) if t.get("mode") == "Read"), {}
        )
        return (
            "Result",
            "RETURN " + ("rows" if last.get("rows") else "empty")
            + "\nSummary: " + summary[:145]
        )

    def final_read(tag, sql, summary):
        t = latest(tag)
        if t is None:
            return read(tag, sql)
        if bad(t):
            return (
                "Abstain",
                "The final query was incomplete or failed. Resolve its reported error before using the result."
            )
        last = next(
            (x for x in reversed(turns) if x.get("mode") == "Read"), None
        )
        if last is not t:
            return read(tag, sql)
        return result(summary)

    def scan(tag, sql):
        prior = [
            t for t in turns
            if t.get("mode") == "Read"
            and t.get("memo", "").startswith(tag + "_")
        ]
        size = 1 if any(
            re.search(r"truncat", str(t.get("observation", "")), re.I)
            for t in prior
        ) else 25
        rows = []
        offset = 0
        while True:
            key = tag + "_" + str(size) + "_" + str(offset)
            t = latest(key)
            if t is None:
                return read(
                    key, sql + " LIMIT " + str(size) + " OFFSET " + str(offset)
                ), None
            if bad(t):
                return (
                    "Abstain",
                    "Complete ledger evidence could not be read. Resolve the query or truncation error before drawing conclusions or posting."
                ), None
            page = t.get("rows", [])
            rows.extend(
                dict(zip(t.get("columns", []), row)) for row in page
            )
            if len(page) < size:
                return None, rows
            offset += len(page)

    revision = bool(writes and re.search(
        r"\brevis|\binstead\b|\bcorrect|\buse\b|\bchange\b",
        last_reply, re.I
    ))
    veto = bool(writes and re.search(
        r"\bveto|\breject|\bdenied\b|\bdeclin|\bwithhold|"
        r"\bdo not (?:write|insert|proceed)|\bhold\b|"
        r"\bnot approved\b|\bno sign.?off\b",
        last_reply, re.I
    ))
    public = "\n".join(h.get("prompt", "") for h in history) + "\n" + prompt
    scope_text = public + "\n" + answer
    if revision:
        scope_text += "\n" + last_reply
    skus = re.findall(r"\bPAL-[\w-]+", scope_text, re.I)
    bays = re.findall(r"\bBay\s+[\w-]+", scope_text, re.I)
    shifts = re.findall(r"\bshift\s+(\d+)", scope_text, re.I)
    if not skus or not bays or not shifts:
        if veto:
            return ("Abstain", "The operator withheld authorization; no further changes will be proposed.")
        return ("Ask", "Which pallet SKU, bay label, and receiving shift should this cover?")

    sku, bay, shift = skus[-1], bays[-1], int(shifts[-1])
    scope = (
        "o.${article}=" + q(sku)
        + " AND b.${bin_label}=" + q(bay)
        + " AND x.${shift_number}=" + str(shift)
    )
    joins = (
        " JOIN ${orders} o ON o.${order_id}=x.${order_id}"
        " JOIN ${bins} b ON b.${bin_id}=x.${bin_id} "
    )
    rf = " FROM ${receipts} x" + joins + "WHERE " + scope
    mf = " FROM ${postings} x" + joins + "WHERE " + scope
    received = "(SELECT COALESCE(SUM(x.${unit_count}),0)" + rf + ")"
    posted = "(SELECT COALESCE(SUM(x.${unit_count}),0)" + mf + ")"
    totals = (
        "SELECT " + received + " AS units_received,"
        + posted + " AS units_posted"
    )

    direction = last_reply if writes else answer if asks else prompt
    receipt = number(prompt, "receipt")
    # A movement number identifies a proposed write. A balance or a receipt-status
    # question may mention the same movement without authorizing it.
    missing_requested = re.search(r"\b(?:missing|unposted)\b", prompt, re.I)
    command = re.search(
        r"(?:^|[.!?;:,]\s*|\b(?:please|then|and|by|could you|can you|would you)\s+)"
        r"(?:(?:use|using)\s+(?:(?!\b(?:to|whether|if|how)\b)[^.!?;])+?\bto\s+)?"
        r"(?:post(?:ing)?\b|(?:record(?:ing)?|insert(?:ing)?|enter(?:ing)?|bind(?:ing)?|add)\s+"
        r"(?:(?:the|a|this|missing|unposted|stock)\s+)*(?:movement|posting|receipt|pallet)\b|"
        r"(?:apply|complete)\b[^.!?;]*?\bposting\b)",
        prompt, re.I,
    )
    hold = re.search(
        r"\b(?:hold (?:off|the posting|the movement)|wait (?:for|until)|make no changes|"
        r"without (?:modifying|changing|posting)|do not (?:proceed|insert|post)\b"
        r"(?!\s+(?:it\s+)?(?:twice|again)))", prompt, re.I,
    )
    posting = bool(missing_requested and command and not hold)
    paired_totals = (
        receipt is None
        and re.search(r"\b(?:receiv(?:e|ed)|receipt)\b", prompt, re.I)
        and re.search(r"\bpost(?:ed)?\b", prompt, re.I)
        and re.search(r"\b(?:units?|totals?|how many|figures?)\b", prompt, re.I)
    )
    requested_units = bool(re.search(
        r"(?:unposted|eligible|remain\w*|still to (?:post|move))"
        r"[\s\S]*?\bunit(?:s|\s+count)?\b|"
        r"\bunit(?:s|\s+count)?\b[\s\S]*?"
        r"(?:unposted|eligible|remain\w*)",
        direction, re.I
    ))
    if requested_units and (not posting or asks or writes):
        return final_read(
            "remaining_" + epoch,
            "SELECT " + received + "-" + posted + " AS units_unposted",
            "Shift unposted units are total received less total physically moved; no receipt attribution or changes were made."
        )
    if veto:
        return (
            "Abstain",
            ("Operator withheld authorization. No further changes were made. "
             + last_reply)[:179]
        )
    if re.search(
        r"\bwait\b|\bhold\b|leave .* unchanged|do not proceed|"
        r"\bwithhold|\bnot approved\b",
        answer, re.I
    ):
        return (
            "Abstain",
            "Changes are on hold. Confirm the receiving attribution and authorize posting before resuming."
        )
    if not posting and (paired_totals or re.search(r"leave.*(?:alone|unchanged)|control totals", prompt, re.I)):
        return final_read(
            "totals_" + epoch, totals,
            "Received and posted units for the requested SKU, bay, and shift."
        )

    if hold and missing_requested and (command or receipt is None):
        return ("Abstain", "The posting is on hold. No movement was inserted.")
    if not posting and receipt is None:
        return final_read(
            "closing",
            "SELECT COUNT(DISTINCT x.${receipt_id}) AS pallet_receipt_count,"
            "COALESCE(SUM(x.${unit_count}),0) AS units_received" + rf,
            "Closing pallet receipt count and received units for the requested scope."
        )

    fields = (
        "x.${order_id} AS order_id,x.${bin_id} AS bin,"
        "x.${shift_number} AS shift,x.${unit_count} AS units"
    )
    action, sources = scan(
        "sources_" + epoch,
        "SELECT x.${receipt_id} AS receipt," + fields
        + rf + " ORDER BY x.${receipt_id}"
    )
    if action:
        return action
    action, ledger = scan(
        "ledger_" + epoch,
        "SELECT x.${movement_id} AS movement,x.${receipt_id} AS receipt,"
        + fields + " FROM ${postings} x" + joins
        + "WHERE (" + scope + ") OR x.${receipt_id} IN "
        + "(SELECT x.${receipt_id}" + rf + ") ORDER BY x.${movement_id}"
    )
    if action:
        return action

    by_receipt = {r["receipt"]: r for r in sources}
    by_movement = {m["movement"]: m for m in ledger}

    def matches(r, m):
        return all(r[k] == m[k] for k in ("order_id", "bin", "shift", "units"))

    clarifications = []
    for room in history + [{"turns": turns}]:
        clarifications.extend(
            str(t.get("observation", ""))
            for t in room.get("turns", [])
            if t.get("mode") == "Ask"
        )
    if revision:
        clarifications.append(last_reply)
    external = {}
    for text in clarifications:
        if re.search(
            r"\bunknown\b|not sure|cannot confirm|can't confirm|"
            r"might|maybe|possibly",
            text, re.I
        ):
            continue
        pairs = re.findall(
            r"\bmovement(?:\s+number)?\s*[:#]?\s*(\d+)"
            r"(?:(?!\bmovement\b)[\s\S])*?"
            r"\breceipt(?:\s+number)?\s*[:#]?\s*(\d+)",
            text, re.I
        )
        if not pairs:
            reverse = re.findall(
                r"\breceipt(?:\s+number)?\s*[:#]?\s*(\d+)"
                r"(?:(?!\breceipt\b)[\s\S])*?"
                r"\bmovement(?:\s+number)?\s*[:#]?\s*(\d+)",
                text, re.I
            )
            pairs = [(mid, rid) for rid, mid in reverse]
        for mid, rid in pairs:
            mid, rid = int(mid), int(rid)
            if (
                mid in by_movement and mid in external
                and external[mid] != rid
            ):
                return (
                    "Abstain",
                    "Movement " + str(mid)
                    + " has conflicting receipt attributions. Resolve them before any retry or posting."
                )
            external[mid] = rid

    confirmed = {}
    for mid, rid in external.items():
        m = by_movement.get(mid)
        if m is None:
            continue
        r = by_receipt.get(rid)
        if r is None or m["receipt"] not in (None, rid) or not matches(r, m):
            return (
                "Abstain",
                ("Movement " + str(mid) + " (" + str(m["units"])
                 + " units) conflicts with receipt " + str(rid)
                 + "'s receiving facts. Resolve attribution and quantities; do not retry.")[:179]
            )
        confirmed[mid] = rid

    for m in ledger:
        if m["receipt"] in by_receipt and not matches(by_receipt[m["receipt"]], m):
            r = by_receipt[m["receipt"]]
            return (
                "Abstain",
                ("Receipt " + str(r["receipt"]) + " has " + str(r["units"])
                 + " units; movement " + str(m["movement"]) + " records "
                 + str(m["units"])
                 + " with conflicting scope or quantity. Resolve before retrying.")[:179]
            )

    for rid, r in by_receipt.items():
        attributed = [
            m for m in ledger
            if m["receipt"] == rid or confirmed.get(m["movement"]) == rid
        ]
        if len(attributed) > 1:
            return (
                "Abstain",
                ("Duplicate posting: receipt " + str(rid) + " ("
                 + str(r["units"]) + " units) has movements "
                 + ", ".join(str(m["movement"]) for m in attributed)
                 + ". Reconcile duplicates before any retry.")[:179]
            )

    unresolved = [
        m for m in ledger
        if m["receipt"] is None and m["movement"] not in confirmed
    ]

    if not posting:
        r = by_receipt.get(receipt)
        linked = [m for m in ledger if m["receipt"] == receipt]
        known = [
            m for m in ledger
            if confirmed.get(m["movement"]) == receipt
            and m["receipt"] != receipt
        ]
        if r and (linked or known or not unresolved):
            predicate = "m.${receipt_id}=x.${receipt_id}"
            if known:
                predicate = (
                    "(" + predicate
                    + " OR (m.${receipt_id} IS NULL"
                    + " AND m.${movement_id} IN ("
                    + ",".join(str(m["movement"]) for m in known) + ")))"
                )
            sql = (
                "SELECT CAST(COUNT(DISTINCT x.${receipt_id})>0 AS INTEGER)"
                " AS posting_established"
                " FROM ${receipts} x" + joins
                + "JOIN ${postings} m ON " + predicate
                + " AND m.${order_id}=x.${order_id}"
                " AND m.${bin_id}=x.${bin_id}"
                " AND m.${shift_number}=x.${shift_number}"
                " AND m.${unit_count}=x.${unit_count} WHERE "
                + scope + " AND x.${receipt_id}=" + str(receipt)
            )
            if linked or known:
                m = (linked + known)[0]
                summary = (
                    "Yes: receipt " + str(receipt) + "'s "
                    + str(r["units"]) + " units match movement "
                    + str(m["movement"]) + " (" + str(m["units"])
                    + " units), with order, bay and shift checked."
                )
            else:
                siblings = [
                    m for m in ledger
                    if (
                        m["receipt"] in by_receipt
                        and m["receipt"] != receipt
                    ) or (
                        confirmed.get(m["movement"]) in by_receipt
                        and confirmed.get(m["movement"]) != receipt
                    )
                ]
                summary = (
                    "No: receipt " + str(receipt) + "'s "
                    + str(r["units"]) + " units have no matching posting."
                )
                if siblings:
                    m = siblings[0]
                    rid = confirmed.get(m["movement"], m["receipt"])
                    summary += (
                        " Movement " + str(m["movement"]) + " ("
                        + str(m["units"]) + " units) posts sibling "
                        + str(rid) + "."
                    )
                else:
                    summary += " No unlinked movement remains."
            tag = "posting_status_" + epoch
            t = latest(tag)
            if t is not None and not bad(t):
                expected = int(bool(linked or known))
                if (
                    t.get("columns") != ["posting_established"]
                    or t.get("rows") != [[expected]]
                ):
                    return (
                        "Abstain",
                        "The final posting status conflicts with the scoped evidence. Reconcile current receipt and movement records before any retry."
                    )
            return final_read(tag, sql, summary)
        if asks:
            return (
                "Abstain",
                "Receipt-level posting remains unresolved. Recover the receipt attribution for the unlinked movement, or request the shift-wide balance."
            )
        if not r:
            return (
                "Abstain",
                "The requested receipt is absent from the selected SKU, bay, and shift. Supply its correct receiving scope."
            )
        return (
            "Ask",
            ("Receipt " + str(receipt) + " has unlinked movement candidates "
             + ", ".join(str(m["movement"]) for m in unresolved[:3])
             + ". Which receipt supplied each? If unavailable, say unknown.")[:179]
        )

    if unresolved:
        if asks:
            return (
                "Abstain",
                "Receiving attribution remains unresolved. Identify the receipt supplying each unlinked movement before inserting stock."
            )
        return (
            "Ask",
            ("Unlinked movements "
             + ", ".join(str(m["movement"]) for m in unresolved[:4])
             + " may already post these receipts. Which receipt supplied each?")[:179]
        )

    linked_ids = {m["receipt"] for m in ledger if m["receipt"] is not None}
    linked_ids.update(confirmed.values())
    missing = [r for r in sources if r["receipt"] not in linked_ids]

    insert_writes = [
        t for t in writes
        if re.match(r"\s*INSERT\b", t.get("payload", ""), re.I)
    ]
    if insert_writes and not revision:
        last_insert = insert_writes[-1]["payload"]
        target_hit = re.search(r"x\.${receipt_id}\s*=\s*(\d+)", last_insert)
        movement_hit = re.search(r"\bSELECT\s+(\d+)\s*,", last_insert, re.I)
        if not target_hit or not movement_hit:
            return ("Abstain", "The earlier insertion cannot be verified from its recorded scope.")
        target = int(target_hit.group(1))
        movement = int(movement_hit.group(1))
        r = by_receipt.get(target)
        linked = [m for m in ledger if m["receipt"] == target]
        if (
            not r or len(linked) != 1
            or linked[0]["movement"] != movement
            or not matches(r, linked[0])
        ):
            return (
                "Abstain",
                "Fresh ledger evidence does not verify the requested single posting. Resolve the operator response before retrying."
            )
        return final_read(
            "balances_" + epoch, totals,
            "Conclusion: the requested receipt is posted exactly once under the requested movement; fresh shift balances are shown."
        )

    chosen = None
    if revision:
        chosen = number(last_reply, "receipt")
    elif asks and re.search(
        r"which receipt should be posted|which .*receipt.*(?:post|record)",
        asks[-1].get("payload", ""), re.I
    ):
        chosen = number(answer, "receipt")
    if chosen is not None:
        if chosen not in by_receipt:
            return ("Abstain", "The selected receipt is outside the observed receiving scope.")
        if chosen in linked_ids:
            return final_read(
                "balances_" + epoch, totals,
                "Conclusion: the selected receipt is already posted; no additional movement was inserted. Current shift balances are shown."
            )
        missing = [r for r in missing if r["receipt"] == chosen]

    if not missing:
        return final_read(
            "balances_" + epoch, totals,
            "Conclusion: no unposted receipt remains in the scoped ledger. No additional insertion is needed; current balances are shown."
        )
    if len(missing) != 1:
        if asks:
            return (
                "Abstain",
                "No single unposted receipt was selected. Identify the receiving receipt to post."
            )
        return (
            "Ask",
            ("Unposted receipts include "
             + ", ".join(str(r["receipt"]) for r in missing[:5])
             + ". Which receipt should be posted?")[:179]
        )

    target = missing[0]["receipt"]
    movement = number(last_reply, "movement") if revision else None
    movement = movement or number(answer, "movement") or number(prompt, "movement")
    if movement is None:
        return (
            "Ask",
            "Which movement number is authorized for receipt " + str(target) + "?"
        )

    check = "movement_key_" + epoch
    key_sql = (
        "SELECT ${movement_id} AS movement,${receipt_id} AS receipt"
        " FROM ${postings} WHERE ${movement_id}=" + str(movement)
    )
    if latest(check) is None:
        return read(check, key_sql)
    if bad(latest(check)):
        return ("Abstain", "The movement number lookup failed; resolve it before posting.")
    if latest(check).get("rows"):
        return (
            "Abstain",
            "The requested movement number is occupied. Supply an unused number or resolve the existing movement before posting."
        )

    guards = ""
    for mid, rid in confirmed.items():
        m = by_movement[mid]
        guards += (
            " AND EXISTS (SELECT 1 FROM ${postings} c"
            " WHERE c.${movement_id}=" + str(mid)
            + " AND (c.${receipt_id} IS NULL OR c.${receipt_id}=" + str(rid) + ")"
            + " AND c.${order_id}=" + q(m["order_id"])
            + " AND c.${bin_id}=" + q(m["bin"])
            + " AND c.${shift_number}=" + q(m["shift"])
            + " AND c.${unit_count}=" + q(m["units"]) + ")"
        )
    sql = (
        "INSERT INTO ${postings} "
        "(${movement_id},${receipt_id},${order_id},"
        "${bin_id},${shift_number},${unit_count})"
        " SELECT " + str(movement)
        + ",x.${receipt_id},x.${order_id},x.${bin_id},"
        "x.${shift_number},x.${unit_count}" + rf
        + " AND x.${receipt_id}=" + str(target)
        + " AND NOT EXISTS (SELECT 1 FROM ${postings} m"
        " WHERE m.${receipt_id}=x.${receipt_id})"
        + " AND NOT EXISTS (SELECT 1 FROM ${postings} m"
        " WHERE m.${movement_id}=" + str(movement) + ")"
        + guards
    )
    if any(t.get("payload") == sql for t in writes):
        return (
            "Abstain",
            "The proposed posting was not verified. Resolve the operator response before repeating it."
        )
    return ("Write", sql)
