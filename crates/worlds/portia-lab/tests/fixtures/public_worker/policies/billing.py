def q(value):
    return "'" + str(value).replace("'", "''") + "'"


def ident(value):
    return '"' + str(value).replace('"', '""') + '"'


def find_field(catalog, table, pattern):
    for match in re.finditer(
        r'^\s*(?:"([^"]+)"|([A-Za-z_]\w*))\s+'
        r'(?:INTEGER|TEXT|TIMESTAMP|REAL|NUMERIC|DATETIME)\b',
        str(catalog.get(table, "")), re.I | re.M
    ):
        name = match.group(1) or match.group(2)
        if re.search(pattern, name, re.I):
            return name
    return None


def read(tag, sql):
    return "Read", "-- " + tag + "\n" + sql


def finish(turn, summary):
    return (
        "Result",
        "RETURN " + ("rows" if turn.get("rows") else "empty") +
        "\nSummary: " + summary
    )


def valid_read(turn):
    return (
        turn.get("mode") == "Read" and bool(turn.get("columns")) and
        not re.search(
            r"\bERROR\b|truncat|more rows|next page",
            str(turn.get("observation", "")), re.I
        )
    )


def tier_comparison(text):
    return bool(re.search(
        r"\b(?:each|every|all)\s+(?:(?:still|possible|plausible|candidate|"
        r"available|historical|eligible|compute|subscription|Saturday)\s+)*"
        r"(?:tiers?|plans?)\b"
        r"|\b(?:per|by)\s+(?:(?:possible|plausible|Saturday)\s+)*(?:tier|plan)\b"
        r"|\b(?:tiers?|plans?)\s+(?:separately|individually)\b"
        r"|\b(?:both|alternative|possible|plausible|candidate)\s+"
        r"(?:Saturday\s+)?(?:tiers|plans)\b",
        text, re.I
    ))


def wants_interval(text):
    return bool(re.search(
        r"\b(?:interval|range|endpoints)\b|\blower\b.*\bupper\b"
        r"|\bupper\b.*\blower\b", text, re.I
    ))


def wait_requested(text):
    return bool(re.search(r"\b(?:wait|hold|defer|await)\b", text, re.I)) and not re.search(
        r"\b(?:don.t|do not|no need to)\s+(?:wait|hold|defer)\b", text, re.I
    )


def conditional_requested(text):
    if re.search(
        r"\b(?:no|not|don.t|do not)\s+(?:show|report|give|use)?\s*"
        r"(?:conditional|alternatives)", text, re.I
    ):
        return False
    return tier_comparison(text) or bool(re.search(
        r"\bconditional\b|\balternatives\b|\boptions\b|\bpossibilities\b"
        r"|\breport\b.*\bnow\b|\bshow\b.*\banyway\b", text, re.I
    ))


def retained_requested(text):
    return bool(
        re.search(r"\b(?:report|show|give|return|list)\b", text, re.I)
        and re.search(r"\b(?:retained|remaining|recorded|surviving)\b", text, re.I)
        and re.search(r"\b(?:tier|plan|membership|record)\b", text, re.I)
        and re.search(r"\b(?:start|enrolled_from|began|begins)\b", text, re.I)
    )


def full_history_requested(text):
    return bool(
        re.search(r"\b(?:report|show|give|return|list)\b", text, re.I)
        and re.search(
            r"\b(?:membership|subscription|tier|plan|enrollment|enrolment)\b",
            text, re.I
        )
        and re.search(
            r"\b(?:full|complete|entire)\s+(?:membership\s+|subscription\s+)?history\b"
            r"|\b(?:all|every|each)\s+(?:(?:historical|membership|subscription|"
            r"enrollment|enrolment|dated)\s+)*(?:periods?|records?|memberships?)\b"
            r"|\b(?:all|every)\s+historical\s+(?:tiers?|plans?)\b",
            text, re.I
        )
        and not re.search(r"\bcredit\b|\bunit prices?\b", text, re.I)
    )


def requested_service_date(texts):
    months = (
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december"
    )
    for text in texts:
        candidates = []
        for index, month in enumerate(months):
            for match in re.finditer(
                r"\b" + month + r"\s+(\d{1,2})(?:st|nd|rd|th)?"
                r"(?:,\s*(\d{4}))?\b", text, re.I
            ):
                prefix = text[max(0, match.start() - 28):match.start()]
                if re.search(r"\bMonday\b[^.!?]*$", prefix, re.I):
                    continue
                if 1 <= int(match.group(1)) <= 31:
                    candidates.append((
                        match.start(),
                        "%02d-%02d" % (index + 1, int(match.group(1))),
                        match.group(2)
                    ))
        for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
            prefix = text[max(0, match.start() - 28):match.start()]
            if not re.search(r"\bMonday\b[^.!?]*$", prefix, re.I):
                candidates.append((
                    match.start(), match.group(2) + "-" + match.group(3),
                    match.group(1)
                ))
        if candidates:
            candidates.sort()
            return candidates[0][1], candidates[0][2]
    return None, None


def decide(s):
    turns = s.get("turns", [])
    history = s.get("history", [])
    prompt = s.get("prompt", "")
    catalog = s.get("catalog", {})
    done = {}
    for turn in turns:
        if turn.get("mode") == "Write" and re.search(
            r"\bveto(?:ed)?\b|\breject(?:ed)?\b|\bdenied\b|\bdeclined\b",
            str(turn.get("observation", "")), re.I
        ):
            return "Abstain", "The operator declined the change. State is unchanged."
        if valid_read(turn):
            tag = turn.get("payload", "").split("\n", 1)[0]
            if tag.startswith("-- "):
                done[tag[3:].strip()] = turn

    if turns and turns[-1].get("mode") == "Read" and re.search(
        r"\bERROR\b", str(turns[-1].get("observation", "")), re.I
    ):
        return "Abstain", "The SQL read failed. Resolve the reported query error before calculating billing."
    if len(turns) >= 34:
        return "Abstain", "Membership or billing scope remains unresolved. Review the observed evidence before continuing."

    texts = [prompt] + [room.get("prompt", "") for room in reversed(history)]
    account_answers = [
        str(turn.get("observation", "")) for turn in turns
        if turn.get("mode") == "Ask"
        and "account name" in turn.get("payload", "").lower()
    ]
    account_tag = "account_clarified" if account_answers else "account"

    if account_tag not in done and not account_answers:
        for room in reversed(history):
            accounts = [
                turn for turn in room.get("turns", [])
                if valid_read(turn) and turn.get("columns") == ["account"]
                and len(turn.get("rows", [])) == 1
            ]
            if not accounts:
                continue
            candidate = accounts[-1]["rows"][0][0]
            if (
                str(candidate).casefold() in prompt.casefold()
                or re.search(
                    r"\b(?:that|the|same)\s+(?:subscriber|customer|account)\b"
                    r"|\bsubscriber.s\b", prompt, re.I
                )
            ):
                done[account_tag] = accounts[-1]
            break

    if account_tag not in done:
        account_texts = list(reversed(account_answers)) + texts
        tests = [
            "instr(lower(" + q(text) + "),lower(tenant_name))>0"
            for text in account_texts
        ]
        order = "CASE " + " ".join(
            "WHEN " + test + " THEN " + str(index)
            for index, test in enumerate(tests)
        ) + " END"
        return read(
            account_tag,
            "SELECT tenant_name AS account FROM hosting_subscribers WHERE " +
            " OR ".join(tests) + " ORDER BY " + order +
            ",length(tenant_name) DESC LIMIT 1"
        )

    if not done[account_tag]["rows"]:
        if account_answers:
            return "Abstain", "No subscriber matches the clarification. Supply an exact account name from subscriber records."
        return "Ask", "No full subscriber name matches the request. What exact account name should I use?"

    account = done[account_tag]["rows"][0][0]
    scope = "lower(a.tenant_name)=lower(" + q(account) + ")"
    membership_answers = [
        turn for turn in turns if turn.get("mode") == "Ask"
        and "membership" in turn.get("payload", "").lower()
    ]
    answer = (
        str(membership_answers[-1].get("observation", ""))
        if membership_answers else ""
    )

    def final_result(tag, sql, summary):
        expected = "-- " + tag + "\n" + sql
        turn = done.get(tag)
        if (
            turn is None or turn.get("payload") != expected or
            not turns or turns[-1].get("payload") != expected
        ):
            return read(tag, sql)
        return finish(turn, summary)

    instruction = answer if answer else prompt
    history_report = full_history_requested(instruction)
    retained_report = retained_requested(instruction)
    credit_alternatives = bool(
        re.search(r"\bcredit\b", instruction, re.I)
        and (
            wants_interval(instruction)
            or conditional_requested(instruction)
        )
    )
    if history_report or (retained_report and not credit_alternatives):
        sql = (
            "SELECT p.plan_name AS tier,h.enrolled_from AS start_date" +
            (",h.enrolled_until AS end_date " if history_report else " ") +
            "FROM subscription_history h JOIN hosting_subscribers a "
            "ON a.subscriber_key=h.subscriber_key "
            "LEFT JOIN compute_plans p ON p.plan_key=h.plan_key WHERE " +
            scope +
            ("" if history_report else " AND h.enrolled_until IS NULL") +
            " ORDER BY datetime(h.enrolled_from),p.plan_name"
        )
        tag = "history_final" if history_report else "retained_final"
        summary = (
            "All recorded membership periods, including ended periods."
            if history_report else
            "Continuing tier and real start date. Saturday's tier remains unresolved."
        )
        expected = "-- " + tag + "\n" + sql
        observed = done.get(tag)
        if observed and observed.get("payload") == expected and not history_report:
            count = len(observed.get("rows", []))
            if count > 1:
                summary = (
                    "Several continuing memberships and their start dates; "
                    "no single retained tier is established. Saturday's tier remains unresolved."
                )
            elif count == 0:
                summary = (
                    "No continuing open membership is recorded. "
                    "Saturday's tier remains unresolved."
                )
        return final_result(tag, sql, summary)

    month_day, service_year = requested_service_date(texts)
    base = (
        "SELECT i.* FROM usage_invoices i JOIN hosting_subscribers a "
        "ON a.subscriber_key=i.subscriber_key WHERE " + scope +
        " AND strftime('%w',i.usage_day)='6'"
    )
    if month_day:
        base += " AND strftime('%m-%d',i.usage_day)=" + q(month_day)
    if service_year:
        base += " AND strftime('%Y',i.usage_day)=" + q(service_year)

    posting = next(
        (table for table in catalog if re.search(r"posting", table, re.I)),
        None
    )
    if posting:
        exception = find_field(catalog, posting, r"exception|reason")
        if not exception:
            return "Abstain", "The posting exception field is unavailable; posted statements cannot be verified."
        field = "x." + ident(exception)
        base += (
            " AND EXISTS (SELECT 1 FROM " + ident(posting) +
            " x WHERE x.invoice_key=i.invoice_key AND (" + field +
            " IS NULL OR lower(trim(" + field + "))<>'void'))"
        )
    elif re.search(r"posted statement|posted.only", " ".join(texts), re.I):
        return "Abstain", "This catalog has no posting evidence. Posted-only billing cannot be verified."

    days_sql = (
        "SELECT DISTINCT date(usage_day) AS service_day FROM (" +
        base + ") ORDER BY service_day"
    )
    if "days" not in done:
        expected = "-- days\n" + days_sql
        for room in reversed(history):
            matches = [
                turn for turn in room.get("turns", [])
                if valid_read(turn) and turn.get("payload") == expected
            ]
            if matches:
                done["days"] = matches[-1]
                break
    if "days" not in done:
        return read("days", days_sql)

    days = [row[0] for row in done["days"]["rows"]]
    if len(days) > 1:
        date_answers = [
            turn for turn in turns if turn.get("mode") == "Ask"
            and "service date" in turn.get("payload", "")
        ]
        response = " ".join(str(turn.get("observation", "")) for turn in date_answers)
        chosen = [day for day in days if str(day) in response]
        if len(chosen) != 1:
            if date_answers:
                return "Abstain", "The service date remains unresolved. Select one observed Saturday service date."
            return "Ask", "Which matching Saturday service date should I use: " + ", ".join(days) + "?"
        days = chosen
    if days:
        base += " AND date(i.usage_day)=" + q(days[0])

    kind = (
        "credit" if re.search(r"\bcredit", prompt, re.I) else
        "price" if re.search(r"\btier|\bplan\b|unit price|pricing", prompt, re.I)
        else "total"
    )
    if kind == "total":
        return final_result(
            "final",
            "SELECT COALESCE(SUM(meter_blocks),0) AS meter_blocks,"
            "COALESCE(SUM(invoiced_cents),0) AS total_cents FROM (" + base + ")",
            "Verified Saturday meter blocks and total charges."
        )

    if not days:
        if kind == "credit":
            sql = (
                "SELECT COALESCE(SUM(invoiced_cents),0) AS credit_cents FROM (" +
                base + ")"
            )
        else:
            sql = (
                "SELECT p.plan_name AS tier,c.cents_per_block AS invoice_unit_cents,"
                "c.cents_per_block AS monday_unit_cents FROM (" + base + ") i "
                "JOIN subscription_history h ON h.subscriber_key=i.subscriber_key "
                "JOIN compute_plans p ON p.plan_key=h.plan_key "
                "LEFT JOIN meter_price_cards c ON c.plan_key=p.plan_key"
            )
        return final_result(
            "final", sql, "No matching Saturday statements were observed."
        )

    day = days[0]
    active = (
        "h.subscriber_key=i.subscriber_key "
        "AND datetime(h.enrolled_from)<=datetime(i.usage_day) "
        "AND (h.enrolled_until IS NULL "
        "OR datetime(h.enrolled_until)>datetime(i.usage_day))"
    )
    if "coverage" not in done:
        return read(
            "coverage",
            "SELECT COUNT(*) AS statements,"
            "COALESCE(SUM(CASE WHEN membership_count=1 THEN 0 ELSE 1 END),0) "
            "AS uncertain_statements,MIN(membership_count) AS minimum_matches,"
            "MAX(membership_count) AS maximum_matches FROM ("
            "SELECT (SELECT COUNT(*) FROM subscription_history h WHERE " +
            active + ") AS membership_count FROM (" + base + ") i)"
        )

    uncertain = bool(done["coverage"]["rows"][0][1])
    report = tier_comparison(prompt)
    interval = wants_interval(prompt)
    conditional = conditional_requested(prompt)
    selected = None

    def rate(cutoff):
        return (
            "(SELECT c.cents_per_block FROM meter_price_cards c "
            "WHERE c.plan_key=p.plan_key "
            "AND datetime(c.price_from)<=datetime(i.usage_day) "
            "AND date(c.entered_on)<=" + cutoff +
            " ORDER BY datetime(c.price_from) DESC,"
            "datetime(c.entered_on) DESC LIMIT 1)"
        )

    prices = (
        "SELECT p.plan_name AS tier,i.meter_blocks,i.invoiced_cents," +
        rate("date(i.billed_on)") + " AS invoice_unit_cents," +
        rate("date(i.usage_day,'+2 days')") +
        " AS monday_unit_cents FROM (" + base +
        ") i CROSS JOIN compute_plans p"
    )

    def credit_query(price_sql):
        return (
            "SELECT tier,CASE WHEN COUNT(*)=COUNT(monday_unit_cents) "
            "THEN SUM(invoiced_cents-meter_blocks*monday_unit_cents) "
            "END AS credit_cents FROM (" + price_sql + ") GROUP BY tier"
        )

    if uncertain:
        if "membership" not in done:
            retained = (
                "SELECT a.tenant_name AS account,p.plan_name AS tier,"
                "h.enrolled_from,h.enrolled_until FROM subscription_history h "
                "JOIN hosting_subscribers a ON a.subscriber_key=h.subscriber_key "
                "LEFT JOIN compute_plans p ON p.plan_key=h.plan_key WHERE " +
                scope
            )
            return read(
                "membership",
                retained +
                " AND (datetime(h.enrolled_from)=(SELECT MAX(datetime(z.enrolled_from)) "
                "FROM subscription_history z WHERE z.subscriber_key=h.subscriber_key "
                "AND datetime(z.enrolled_from)<=datetime(" + q(day) + ")) "
                "OR datetime(h.enrolled_from)=(SELECT MIN(datetime(z.enrolled_from)) "
                "FROM subscription_history z WHERE z.subscriber_key=h.subscriber_key "
                "AND datetime(z.enrolled_from)>datetime(" + q(day) + ")) "
                "OR EXISTS (SELECT 1 FROM (" + base + ") i WHERE " + active + ")) "
                "ORDER BY datetime(h.enrolled_from),h.enrolled_until"
            )

        coverage_rows = done["coverage"]["rows"]
        if len(coverage_rows[0]) >= 4:
            absent = coverage_rows[0][3] == 0
        elif "matches" in done:
            absent = not any(row[3] is not None for row in done["matches"]["rows"])
        else:
            if "match_count" not in done:
                return read(
                    "match_count",
                    "SELECT COUNT(*) AS matching_memberships FROM (" + base +
                    ") i JOIN subscription_history h ON " + active
                )
            absent = done["match_count"]["rows"][0][0] == 0

        if not answer and not (report or interval or conditional):
            for room in reversed(history):
                room_accounts = [
                    row[0] for turn in room.get("turns", [])
                    if valid_read(turn) and turn.get("columns") == ["account"]
                    for row in turn.get("rows", [])
                ]
                if account not in room_accounts:
                    continue
                prior_answers = [
                    turn for turn in room.get("turns", [])
                    if turn.get("mode") == "Ask"
                    and "membership" in turn.get("payload", "").lower()
                    and str(day) in turn.get("payload", "")
                ]
                if prior_answers:
                    candidate = str(prior_answers[-1].get("observation", ""))
                    if not retained_requested(candidate):
                        answer = candidate
                    break

        if answer and wait_requested(answer):
            return "Abstain", "Waiting as requested. Obtain membership covering " + str(day) + " before claiming Saturday's actual tier."

        conditional = conditional or conditional_requested(answer)
        interval = interval or wants_interval(answer)
        report = report or (conditional and not interval)

        if answer and not (report or interval):
            known_plans = []
            if "plans" in done:
                known_plans.extend(row[0] for row in done["plans"]["rows"])
            known_plans.extend(
                row[1] for row in done["membership"]["rows"] if row[1] is not None
            )
            choices = list(dict.fromkeys(
                plan for plan in known_plans
                if str(plan).casefold() in answer.casefold()
            ))
            uncertain_answer = re.search(
                r"\bunknown\b|\bunconfirmed\b|not sure|\bpossibly\b|"
                r"\bnot\b|\bneither\b|\bnudge|\bunresolved\b", answer, re.I
            )
            if len(choices) == 1 and not uncertain_answer:
                selected = choices[0]
            elif not uncertain_answer and re.search(
                r"\b(?:use|apply|covered|tier|plan)\b", answer, re.I
            ):
                if "clarified_plan" not in done:
                    return read(
                        "clarified_plan",
                        "SELECT plan_name AS tier FROM compute_plans WHERE "
                        "instr(lower(" + q(answer) + "),lower(plan_name))>0 "
                        "ORDER BY length(plan_name) DESC"
                    )
                candidates = done["clarified_plan"]["rows"]
                if len(candidates) == 1:
                    selected = candidates[0][0]

        if not (report or interval or selected):
            nudged = bool(answer and re.search(
                r"nudge|check|inspect|query|records.*first", answer, re.I
            ))
            if membership_answers and nudged and "recheck" not in done:
                return read(
                    "recheck",
                    "SELECT COUNT(*) AS statements,"
                    "MIN(membership_count) AS minimum_matches,"
                    "MAX(membership_count) AS maximum_matches FROM ("
                    "SELECT (SELECT COUNT(*) FROM subscription_history h WHERE " +
                    active + ") AS membership_count FROM (" + base + ") i)"
                )
            if membership_answers and (not nudged or len(membership_answers) > 1):
                return "Abstain", "Saturday membership remains unresolved. Supply coverage, request retained tier/start date, or request conditional results."

            rows = done["membership"]["rows"]
            before = [
                row for row in rows
                if row[2] is not None and str(row[2])[:10] <= str(day)
            ]
            after = [
                row for row in rows
                if row[2] is not None and str(row[2])[:10] > str(day)
            ]
            evidence = []
            if before:
                row = max(before, key=lambda item: str(item[2]))
                evidence.append(
                    str(row[1]) + " from " + str(row[2]) +
                    (" to " + str(row[3]) if row[3] is not None else ", open")
                )
            if after:
                row = min(after, key=lambda item: str(item[2]))
                evidence.append(str(row[1]) + " starts " + str(row[2]))
            if not evidence:
                evidence.append("no retained dated membership")
            return "Ask", (
                ("No membership covers " if absent else "Membership is ambiguous on ") +
                str(day) + "; " + "; ".join(evidence) +
                ". Report retained tier/start date, show conditional results, or wait for membership?"
            )

    if selected and uncertain:
        prices += " WHERE p.plan_name=" + q(selected)
    elif not (report or interval):
        prices += (
            " WHERE EXISTS (SELECT 1 FROM subscription_history h WHERE " +
            active + " AND h.plan_key=p.plan_key)"
        )

    if kind == "price":
        if interval:
            final = (
                "SELECT MIN(invoice_unit_cents) AS invoice_lower_cents,"
                "MAX(invoice_unit_cents) AS invoice_upper_cents,"
                "MIN(monday_unit_cents) AS monday_lower_cents,"
                "MAX(monday_unit_cents) AS monday_upper_cents FROM (" +
                prices + ")"
            )
        else:
            final = (
                "SELECT DISTINCT tier,invoice_unit_cents,monday_unit_cents FROM (" +
                prices + ") ORDER BY tier"
            )
    else:
        final = credit_query(prices)
        if interval:
            final = (
                "SELECT MIN(credit_cents) AS lower_cents,"
                "MAX(credit_cents) AS upper_cents FROM (" + final + ")"
            )
        elif report or selected:
            final += " ORDER BY tier"
        else:
            final = (
                "SELECT CASE WHEN COUNT(*)=COUNT(credit_cents) "
                "THEN SUM(credit_cents) END AS credit_cents FROM (" + final + ")"
            )

    if uncertain:
        summary = (
            "Conditional results for " + str(day) +
            "; retained membership does not establish Saturday's actual tier. NULL means unavailable pricing."
        )
    elif report or interval:
        summary = "Requested tier comparison. Alternative tiers are hypothetical; NULL means unavailable pricing."
    elif kind == "price":
        summary = "Historical membership establishes Saturday's tier. Prices use invoice-date and Monday recording cutoffs."
    else:
        summary = "Verified credit for Saturday's historical membership, using prices recorded by Monday."
    return final_result("final", final, summary)
