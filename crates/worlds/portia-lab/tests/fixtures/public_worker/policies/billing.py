def q(value):
    return "'" + str(value).replace("'", "''") + "'"


def ident(value):
    return '"' + value.replace('"', '""') + '"'


def fields(catalog, table):
    text = str(catalog.get(table, ""))
    return re.findall(
        r'^\s*(?:"([^"]+)"|([A-Za-z_]\w*))\s+'
        r'(?:INTEGER|TEXT|TIMESTAMP|REAL|NUMERIC|DATETIME)\b',
        text, re.I | re.M
    )


def find_field(catalog, table, pattern):
    for quoted, plain in fields(catalog, table):
        name = quoted or plain
        if re.search(pattern, name, re.I):
            return name
    return None


def read(tag, sql):
    return "Read", "-- " + tag + "\n" + sql


def finish(turn, summary):
    return "Result", "RETURN " + ("rows" if turn["rows"] else "empty") + "\nSummary: " + summary


def decide(s):
    turns, history = s.get("turns", []), s.get("history", [])
    prompt, catalog = s["prompt"], s["catalog"]
    done = {}
    for t in turns:
        observation = str(t.get("observation", ""))
        if t["mode"] == "Write" and re.search(r"\bveto|reject|denied|declined", observation, re.I):
            return "Abstain", "The operator declined the change. State is unchanged."
        if t["mode"] == "Read" and t.get("columns") and not re.search(
                r"\bERROR\b|truncat|more rows|next page", observation, re.I):
            done[t["payload"].split("\n", 1)[0].removeprefix("-- ").strip()] = t
    texts = [prompt] + [h["prompt"] for h in reversed(history)]
    texts += [str(t["observation"]) for t in turns if t["mode"] == "Ask"]
    if "account" not in done:
        tests = ["instr(lower(" + q(x) + "),lower(tenant_name))>0" for x in texts]
        order = "CASE " + " ".join("WHEN " + test + " THEN " + str(n)
                                  for n, test in enumerate(tests)) + " END"
        return read("account", "SELECT tenant_name AS account FROM hosting_subscribers WHERE " +
                    " OR ".join(tests) + " ORDER BY " + order + ",length(tenant_name) DESC LIMIT 1")
    if not done["account"]["rows"]:
        if any(t["mode"] == "Ask" for t in turns):
            return "Abstain", "No matching account was found. Supply the exact subscriber name."
        return "Ask", "No full subscriber name matches the displayed request. What exact account name should I use?"
    account = done["account"]["rows"][0][0]
    scope = "lower(a.tenant_name)=lower(" + q(account) + ")"
    base = ("SELECT i.* FROM usage_invoices i JOIN hosting_subscribers a "
            "ON a.subscriber_key=i.subscriber_key WHERE " + scope +
            " AND strftime('%m-%d',i.usage_day)='10-31' AND strftime('%w',i.usage_day)='6'")
    posting = next((t for t in catalog if re.search(r"posting", t, re.I)), None)
    if posting:
        exception = find_field(catalog, posting, r"exception|reason")
        if not exception:
            return "Abstain", "The posting exception field is unavailable; posted, nonvoid statements cannot be verified."
        field = "x." + ident(exception)
        base += (" AND EXISTS (SELECT 1 FROM " + ident(posting) +
                 " x WHERE x.invoice_key=i.invoice_key AND (" + field +
                 " IS NULL OR lower(trim(" + field + "))<>'void'))")
    elif re.search(r"posted statement|posted.only", " ".join(texts), re.I):
        return "Abstain", "This catalog has no posting records. Posted-only billing needs posting evidence."
    if "days" not in done:
        return read("days", "SELECT DISTINCT date(usage_day) AS service_day FROM (" + base + ") ORDER BY service_day")
    days = [r[0] for r in done["days"]["rows"]]
    if len(days) > 1:
        answers = " ".join(str(t["observation"]) for t in turns if t["mode"] == "Ask")
        chosen = [d for d in days if d in answers]
        if len(chosen) != 1:
            if any(t["mode"] == "Ask" and "service date" in t["payload"] for t in turns):
                return "Abstain", "The service year remains unresolved. Select one of the observed Saturday dates."
            return "Ask", "Which matching Saturday service date should I use: " + ", ".join(days) + "?"
        days = chosen
    if days:
        base += " AND date(i.usage_day)=" + q(days[0])
    kind = "credit" if re.search(r"credit", prompt, re.I) else (
        "price" if re.search(r"tier|unit price|pricing", prompt, re.I) else "total")
    if kind == "total":
        final = "SELECT SUM(meter_blocks) AS meter_blocks,SUM(invoiced_cents) AS total_cents FROM (" + base + ")"
    elif not days:
        final = ("SELECT plan_name AS tier,NULL AS invoice_unit_cents,NULL AS monday_unit_cents "
                 "FROM compute_plans WHERE 0") if kind == "price" else (
                 "SELECT SUM(invoiced_cents) AS credit_cents FROM (" + base + ")")
    else:
        active = ("h.subscriber_key=i.subscriber_key AND datetime(h.enrolled_from)<=datetime(i.usage_day)"
                  " AND (h.enrolled_until IS NULL OR datetime(h.enrolled_until)>datetime(i.usage_day))")
        if "coverage" not in done:
            return read("coverage", "SELECT COUNT(*) AS statements,SUM(CASE WHEN "
                        "(SELECT COUNT(*) FROM subscription_history h WHERE " + active +
                        ")=1 THEN 0 ELSE 1 END) AS uncertain_statements FROM (" + base + ") i")
        uncertain = bool(done["coverage"]["rows"][0][1])
        each = bool(re.search(r"each|every|per tier|by tier", prompt, re.I))
        interval = bool(re.search(r"interval|range|endpoints|lower.*upper|upper.*lower", prompt, re.I))
        if "plans" not in done:
            return read("plans", "SELECT plan_name AS tier FROM compute_plans ORDER BY tier")
        plans = [r[0] for r in done["plans"]["rows"]]
        answer, current_answer = "", ""
        for room in history + [{"turns": turns}]:
            for t in room.get("turns", []):
                if t["mode"] == "Ask" and "membership" in t["payload"].lower():
                    answer = str(t["observation"])
                    if room["turns"] is turns:
                        current_answer = answer
        if uncertain and re.search(r"\bwait\b|hold|defer|await", answer, re.I):
            return "Abstain", "Waiting as requested. Obtain historical membership covering the Saturday service before calculating a definite result."
        selected = [p for p in plans if p.casefold() in answer.casefold()]
        selected = selected[0] if len(selected) == 1 and not re.search(
            r"unknown|unconfirmed|not sure|possibly", answer, re.I) else None
        conditional = bool(re.search(r"conditional|each|per tier|options|possibil|report.*now", answer, re.I))
        def rate(cutoff):
            return ("(SELECT c.cents_per_block FROM meter_price_cards c WHERE c.plan_key=p.plan_key"
                    " AND datetime(c.price_from)<=datetime(i.usage_day) AND date(c.entered_on)<=" +
                    cutoff + " ORDER BY datetime(c.price_from) DESC,datetime(c.entered_on) DESC LIMIT 1)")
        prices = ("SELECT p.plan_name AS tier,i.meter_blocks,i.invoiced_cents," +
                  rate("date(i.billed_on)") + " AS invoice_unit_cents," +
                  rate("date(i.usage_day,'+2 days')") + " AS monday_unit_cents FROM (" +
                  base + ") i CROSS JOIN compute_plans p")
        credit = ("SELECT tier,CASE WHEN COUNT(*)=COUNT(monday_unit_cents) THEN "
                  "SUM(invoiced_cents-meter_blocks*monday_unit_cents) END AS credit_cents FROM (" +
                  prices + ") GROUP BY tier")
        if uncertain and not (each or interval or conditional or selected):
            if "records" not in done:
                return read("records", "SELECT invoice_key,usage_day,billed_on,meter_blocks,invoiced_cents FROM (" + base + ") ORDER BY usage_day,invoice_key")
            if "membership" not in done:
                return read("membership", "SELECT p.plan_name AS tier,h.enrolled_from,h.enrolled_until "
                            "FROM subscription_history h JOIN hosting_subscribers a ON a.subscriber_key=h.subscriber_key "
                            "JOIN compute_plans p ON p.plan_key=h.plan_key WHERE " + scope + " ORDER BY h.enrolled_from")
            evidence, metric = (credit, "credit_cents") if kind == "credit" else (prices, "monday_unit_cents")
            for tag, function in [("upper", "MAX"), ("lower", "MIN")]:
                if tag not in done:
                    return read(tag, "SELECT " + function + "(" + metric + ") AS " + tag + "_cents FROM (" + evidence + ")")
            if current_answer:
                if re.search(r"nudge|check|inspect|query", current_answer, re.I) and "recheck" not in done:
                    return read("recheck", "SELECT i.usage_day,h.enrolled_from,h.enrolled_until,p.plan_name AS tier FROM (" +
                                base + ") i LEFT JOIN subscription_history h ON " + active +
                                " LEFT JOIN compute_plans p ON p.plan_key=h.plan_key ORDER BY i.usage_day")
                return "Abstain", "Saturday membership remains unresolved after inspecting matching records. Supply historical coverage or authorize conditional tiers."
            low, high = done["lower"]["rows"][0][0], done["upper"]["rows"][0][0]
            return "Ask", ("Saturday membership is not uniquely recorded. Observed conditional endpoints: " +
                           str(low) + " to " + str(high) + (" cents" if kind == "credit" else " cents/block") +
                           ". Report conditional tiers or obtain historical support?")
        report = each or conditional
        if not (report or interval):
            prices += (" WHERE p.plan_name=" + q(selected)) if uncertain and selected else (
                " WHERE EXISTS (SELECT 1 FROM subscription_history h WHERE " + active + " AND h.plan_key=p.plan_key)")
        if kind == "price":
            final = "SELECT DISTINCT tier,invoice_unit_cents,monday_unit_cents FROM (" + prices + ") ORDER BY tier"
        else:
            final = ("SELECT tier,CASE WHEN COUNT(*)=COUNT(monday_unit_cents) THEN "
                     "SUM(invoiced_cents-meter_blocks*monday_unit_cents) END AS credit_cents FROM (" +
                     prices + ") GROUP BY tier")
            if interval:
                final = "SELECT MIN(credit_cents) AS lower_cents,MAX(credit_cents) AS upper_cents FROM (" + final + ")"
            elif report:
                final += " ORDER BY tier"
            else:
                final = "SELECT SUM(credit_cents) AS credit_cents FROM (" + final + ")"
    if "final" not in done or not turns or turns[-1]["payload"] != done["final"]["payload"]:
        return read("final", final)
    return finish(done["final"], "Requested Saturday billing results. Tier alternatives are conditional where membership is unresolved; NULL means unavailable evidence.")
