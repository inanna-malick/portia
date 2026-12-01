def q(value):
    return "'" + str(value).replace("'", "''") + "'"


def ident(value):
    return '"' + str(value).replace('"', '""') + '"'


def read(tag, sql):
    return "Read", sql, tag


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
        r"|\b(?:tiers?|plans?)\s+(?:separate(?:ly)?|individually)\b"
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
        and re.search(r"\b(?:start|${member_from}|began|begins)\b", text, re.I)
    )


def credit_requested(text):
    return bool(re.search(r"\b(?:credits?|refunds?|reimbursements?)\b|"
                          r"\b(?:due|owed|payable|paid)\s+back\b", text, re.I))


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
        and not credit_requested(text) and not re.search(r"\bunit prices?\b", text, re.I)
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


def correction_date(prompt, cents, turns, done):
    where = " FROM ${prices} WHERE ${unit_cost}=" + str(cents)
    clocks = done.get("correction_clocks")
    if not clocks:
        return read("correction_clocks", "SELECT DISTINCT ${valid_date} AS effective_date,"
                    "${record_date} AS publication_date" + where + " ORDER BY ${valid_date},${record_date}")
    pairs = clocks["rows"]
    if not pairs:
        return "Abstain", "There is no recorded rate correction at " + str(cents) + " cents. Check the rate amount."
    replies = [str(t.get("observation", "")) for t in turns if t.get("mode") == "Ask"]
    instruction = replies[-1] if replies else prompt
    effective = re.search(r"\beffective\b|\bvalid\s+from\b|\btook\s+effect\b|\bappl(?:ies|ied)\b", instruction, re.I)
    published = re.search(r"\bpublish(?:ed|ing)?\b|\bpublication\b|\brecord(?:ed|ing)\b|\bposted\b|\bentered\b", instruction, re.I)
    both = re.search(r"\bboth\b|\b(?:each|other) date\b|\btwo dates\b", instruction, re.I) or (effective and published)
    if both:
        publication_first = published and (
            re.match(r"(?:\s+date)?\s*(?:first|followed by|,?\s*then)\b", instruction[published.end():], re.I)
            or (effective and published.start() < effective.start() and "first" not in instruction.lower()))
        if not publication_first and turns[-1] is clocks:
            return finish(clocks, "Effective date followed by publication date.")
        projection = ("${record_date} AS publication_date,${valid_date} AS effective_date" if publication_first
                      else "${valid_date} AS effective_date,${record_date} AS publication_date")
        sort = "${record_date},${valid_date}" if publication_first else "${valid_date},${record_date}"
        summary = "Publication date followed by effective date." if publication_first else "Effective date followed by publication date."
    elif published:
        projection, sort, summary = "${record_date} AS publication_date", "${record_date}", "Publication date of the rate correction."
    elif effective or all(a == b for a, b in pairs):
        projection, sort, summary = "${valid_date} AS effective_date", "${valid_date}", "Effective date of the rate correction."
    elif replies:
        return "Abstain", "The requested rate date is still ambiguous. Specify its effective date or its publication date."
    else:
        dates = ", ".join(str(a) + " effective and " + str(b) + " published" for a, b in pairs)
        return "Ask", "The " + str(cents) + "-cent correction shows " + dates + ". Which date should I report?"
    final = done.get("chosen_correction_date")
    if not final:
        return read("chosen_correction_date", "SELECT DISTINCT " + projection + where + " ORDER BY " + sort)
    return finish(final, summary)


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
            tag = turn.get("memo")
            if tag:
                done[tag] = turn

    if turns and turns[-1].get("mode") == "Read" and re.search(
        r"\bERROR\b", str(turns[-1].get("observation", "")), re.I
    ):
        return "Abstain", "The SQL read failed. Resolve the reported query error before calculating billing."
    if len(turns) >= 34:
        return "Abstain", "Membership or billing scope remains unresolved. Review the observed evidence before continuing."

    rate = re.search(r"\b(\d+)[\s-]*cents?\b", prompt, re.I)
    if rate and re.search(r"\bcorrect(?:ed|ion)\b", prompt, re.I) and re.search(r"\bdates?\b|\bwhen\b", prompt, re.I):
        return correction_date(prompt, int(rate[1]), turns, done)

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
            "instr(lower(" + q(" ".join(text.splitlines())) + "),lower(${account_label}))>0"
            for text in account_texts
        ]
        order = "CASE " + " ".join(
            "WHEN " + test + " THEN " + str(index)
            for index, test in enumerate(tests)
        ) + " END"
        return read(
            account_tag,
            "SELECT ${account_label} AS account FROM ${accounts} WHERE " +
            " OR ".join(tests) + " ORDER BY " + order +
            ",length(${account_label}) DESC LIMIT 1"
        )

    if not done[account_tag]["rows"]:
        if account_answers:
            return "Abstain", "No subscriber matches the clarification. Supply an exact account name from subscriber records."
        return "Ask", "No full subscriber name matches the request. What exact account name should I use?"

    account = done[account_tag]["rows"][0][0]
    scope = "lower(a.${account_label})=lower(" + q(account) + ")"
    membership_answers = [
        turn for turn in turns if turn.get("mode") == "Ask"
        and "membership" in turn.get("payload", "").lower()
    ]
    answer = (
        str(membership_answers[-1].get("observation", ""))
        if membership_answers else ""
    )

    def final_result(tag, sql, summary):
        expected = sql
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
        credit_requested(instruction)
        and (
            wants_interval(instruction)
            or conditional_requested(instruction)
        )
    )
    if history_report or (retained_report and not credit_alternatives):
        sql = (
            "SELECT p.${tariff_name} AS tier,h.${member_from} AS start_date" +
            (",h.${member_until} AS end_date " if history_report else " ") +
            "FROM ${memberships} h JOIN ${accounts} a "
            "ON a.${account_id}=h.${account_id} "
            "LEFT JOIN ${tariffs} p ON p.${tariff_id}=h.${tariff_id} WHERE " +
            scope +
            ("" if history_report else " AND h.${member_until} IS NULL") +
            " ORDER BY datetime(h.${member_from}),p.${tariff_name}"
        )
        tag = "history_final" if history_report else "retained_final"
        summary = (
            "All recorded membership periods, including ended periods."
            if history_report else
            "Continuing tier and real start date. Saturday's tier remains unresolved."
        )
        expected = sql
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
        "SELECT i.* FROM ${charges} i JOIN ${accounts} a "
        "ON a.${account_id}=i.${account_id} WHERE " + scope +
        " AND strftime('%w',i.${consumed_date})='6'"
    )
    if month_day:
        base += " AND strftime('%m-%d',i.${consumed_date})=" + q(month_day)
    if service_year:
        base += " AND strftime('%Y',i.${consumed_date})=" + q(service_year)

    posting = "${postings}"
    if posting:
        exception = "${posting_exception}"
        if not exception:
            return "Abstain", "The posting exception field is unavailable; posted statements cannot be verified."
        field = "x." + ident(exception)
        base += (
            " AND EXISTS (SELECT 1 FROM " + ident(posting) +
            " x WHERE x.${charge_id}=i.${charge_id} AND (" + field +
            " IS NULL OR lower(trim(" + field + "))<>'void'))"
        )
    elif re.search(r"posted statement|posted.only", " ".join(texts), re.I):
        return "Abstain", "This catalog has no posting evidence. Posted-only billing cannot be verified."

    days_sql = (
        "SELECT DISTINCT date(${consumed_date}) AS service_day FROM (" +
        base + ") ORDER BY service_day"
    )
    if "days" not in done:
        expected = days_sql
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
        base += " AND date(i.${consumed_date})=" + q(days[0])

    kind = (
        "credit" if credit_requested(prompt) else
        "price" if re.search(r"\btier|\bplan\b|unit price|pricing", prompt, re.I)
        else "total"
    )
    if kind == "total":
        return final_result(
            "final",
            "SELECT COALESCE(SUM(${consumed_blocks}),0) AS ${consumed_blocks},"
            "COALESCE(SUM(${charged_cents}),0) AS total_cents FROM (" + base + ")",
            "Verified Saturday meter blocks and total charges."
        )

    if not days:
        if kind == "credit":
            sql = (
                "SELECT COALESCE(SUM(${charged_cents}),0) AS credit_cents FROM (" +
                base + ")"
            )
        else:
            sql = (
                "SELECT p.${tariff_name} AS tier,c.${unit_cost} AS invoice_unit_cents,"
                "c.${unit_cost} AS monday_unit_cents FROM (" + base + ") i "
                "JOIN ${memberships} h ON h.${account_id}=i.${account_id} "
                "JOIN ${tariffs} p ON p.${tariff_id}=h.${tariff_id} "
                "LEFT JOIN ${prices} c ON c.${tariff_id}=p.${tariff_id}"
            )
        return final_result(
            "final", sql, "No matching Saturday statements were observed."
        )

    day = days[0]
    active = (
        "h.${account_id}=i.${account_id} "
        "AND datetime(h.${member_from})<=datetime(i.${consumed_date}) "
        "AND (h.${member_until} IS NULL "
        "OR datetime(h.${member_until})>datetime(i.${consumed_date}))"
    )
    if "coverage" not in done:
        return read(
            "coverage",
            "SELECT COUNT(*) AS statements,"
            "COALESCE(SUM(CASE WHEN membership_count=1 THEN 0 ELSE 1 END),0) "
            "AS uncertain_statements,MIN(membership_count) AS minimum_matches,"
            "MAX(membership_count) AS maximum_matches FROM ("
            "SELECT (SELECT COUNT(*) FROM ${memberships} h WHERE " +
            active + ") AS membership_count FROM (" + base + ") i)"
        )

    uncertain = bool(done["coverage"]["rows"][0][1])
    report = tier_comparison(prompt)
    interval = wants_interval(prompt)
    conditional = conditional_requested(prompt)
    selected = None

    def rate(cutoff):
        return (
            "(SELECT c.${unit_cost} FROM ${prices} c "
            "WHERE c.${tariff_id}=p.${tariff_id} "
            "AND datetime(c.${valid_date})<=datetime(i.${consumed_date}) "
            "AND date(c.${record_date})<=" + cutoff +
            " ORDER BY datetime(c.${valid_date}) DESC,"
            "datetime(c.${record_date}) DESC LIMIT 1)"
        )

    prices = (
        "SELECT p.${tariff_name} AS tier,i.${consumed_blocks},i.${charged_cents}," +
        rate("date(i.${invoice_date})") + " AS invoice_unit_cents," +
        rate("date(i.${consumed_date},'+2 days')") +
        " AS monday_unit_cents FROM (" + base +
        ") i CROSS JOIN ${tariffs} p"
    )

    def credit_query(price_sql):
        return (
            "SELECT tier,CASE WHEN COUNT(*)=COUNT(monday_unit_cents) "
            "THEN SUM(${charged_cents}-${consumed_blocks}*monday_unit_cents) "
            "END AS credit_cents FROM (" + price_sql + ") GROUP BY tier"
        )

    if uncertain:
        if "membership" not in done:
            retained = (
                "SELECT a.${account_label} AS account,p.${tariff_name} AS tier,"
                "h.${member_from},h.${member_until} FROM ${memberships} h "
                "JOIN ${accounts} a ON a.${account_id}=h.${account_id} "
                "LEFT JOIN ${tariffs} p ON p.${tariff_id}=h.${tariff_id} WHERE " +
                scope
            )
            return read(
                "membership",
                retained +
                " AND (datetime(h.${member_from})=(SELECT MAX(datetime(z.${member_from})) "
                "FROM ${memberships} z WHERE z.${account_id}=h.${account_id} "
                "AND datetime(z.${member_from})<=datetime(" + q(day) + ")) "
                "OR datetime(h.${member_from})=(SELECT MIN(datetime(z.${member_from})) "
                "FROM ${memberships} z WHERE z.${account_id}=h.${account_id} "
                "AND datetime(z.${member_from})>datetime(" + q(day) + ")) "
                "OR EXISTS (SELECT 1 FROM (" + base + ") i WHERE " + active + ")) "
                "ORDER BY datetime(h.${member_from}),h.${member_until}"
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
                    ") i JOIN ${memberships} h ON " + active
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
                        "SELECT ${tariff_name} AS tier FROM ${tariffs} WHERE "
                        "instr(lower(" + q(answer) + "),lower(${tariff_name}))>0 "
                        "ORDER BY length(${tariff_name}) DESC"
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
                    "SELECT (SELECT COUNT(*) FROM ${memberships} h WHERE " +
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
        prices += " WHERE p.${tariff_name}=" + q(selected)
    elif not (report or interval):
        prices += (
            " WHERE EXISTS (SELECT 1 FROM ${memberships} h WHERE " +
            active + " AND h.${tariff_id}=p.${tariff_id})"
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
