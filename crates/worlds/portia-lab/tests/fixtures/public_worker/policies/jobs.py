def decide(s):
    def lit(v):
        return "'" + str(v).replace("'", "''") + "'"

    def action(label):
        for t in reversed(s.get("turns", [])):
            if t.get("memo") == label:
                return t
        return None

    def read(label, sql):
        return ("Read", sql, label)

    def result(summary):
        return ("Result", "RETURN rows\nSummary: " + summary)

    prompt = s.get("prompt", "")
    turns = s.get("turns", [])
    texts = [prompt] + [
        h.get("prompt", "") for h in reversed(s.get("history", []))
    ]
    scope = action("scope")
    if scope is None:
        cases = " ".join(
            "WHEN instr(lower(%s),lower(${release_label}))>0 THEN %d"
            % (lit(" ".join(p.splitlines())), i) for i, p in enumerate(texts)
        )
        return read(
            "scope",
            "WITH candidates AS (SELECT ${release_label} AS deployment_tag,"
            "CASE %s ELSE NULL END AS priority FROM ${releases} "
            "WHERE ${release_label}<>'') SELECT deployment_tag,priority "
            "FROM candidates WHERE priority=(SELECT MIN(priority) FROM candidates) "
            "ORDER BY length(deployment_tag) DESC, deployment_tag" % cases
        )

    candidates = [r[0] for r in scope.get("rows", []) if r and r[0]]
    if not candidates:
        return ("Abstain", "No deployment matches the displayed dialogue. Supply its exact deployment tag.")

    longest = max(len(x) for x in candidates)
    candidates = [x for x in candidates if len(x) == longest]
    if len(candidates) > 1:
        question = "Which deployment should I use: " + ", ".join(candidates) + "?"
        answers = [t for t in turns
                   if t.get("mode") == "Ask" and t.get("payload") == question]
        if not answers:
            return ("Ask", question)
        answer = answers[-1].get("observation", "")
        chosen = [x for x in candidates if x.lower() in answer.lower()]
        if len(chosen) != 1:
            return ("Abstain", "The deployment remains ambiguous. Supply one exact matching tag.")
        tag = chosen[0]
    else:
        tag = candidates[0]

    relation = (
        " FROM ${releases} d LEFT JOIN ${assignments} l "
        "ON l.${release_id}=d.${release_id} LEFT JOIN ${runs} j "
        "ON j.${assignment_id}=l.${assignment_id} WHERE d.${release_label}=" + lit(tag)
    )
    unit = r"(\d+(?:\.\d+)?)\s*[- ]?seconds?\b"
    ceiling = r"(?:at (?:or below|most)|no (?:more|higher) than|(?:must )?not exceed)"
    strict_ceiling = r"(?:strictly (?:below|under|less than)|less than|below|under)"
    target_request = bool(re.search(r"\b(?:targets?|objectives?|ceilings?|limits?|meet)\b|"
                                    + "(?:" + ceiling + "|" + strict_ceiling + r")\s*" + unit + "|" + unit + r"\s+or (?:less|lower)\b",
                                    prompt, re.I))
    population_noun = r"(?:jobs?|launch(?:es)?|runs?)"
    completed_scope = re.search(r"\b(?:completed|finished)\s+" + population_noun + r"\b", prompt, re.I)
    unfinished_scope = re.search(r"\b(?:unfinished|ongoing|still (?:in progress|running)|"
                                 r"not (?:yet )?(?:complete|finished))\b", prompt, re.I)
    all_request = bool((unfinished_scope or re.search(
        r"\b(?:eventual|whole|entire|full|including|include|everything)\b|"
        r"\b(?:all|every|each)\s+(?:the\s+)?" + population_noun + r"\b", prompt, re.I))
        and (unfinished_scope or not completed_scope))
    final = action("final")

    if not target_request and not all_request:
        if final is None:
            return read(
                "final",
                "SELECT COUNT(j.${run_id}) AS completed_count,"
                "AVG(j.${end_time}-j.${start_time}) AS completed_mean_seconds"
                + relation + " AND j.${end_time} IS NOT NULL"
            )
        return result("Completed job count and mean runtime in seconds.")

    population = action("population")
    if population is None:
        return read(
            "population",
            "SELECT COUNT(j.${run_id}) AS job_count,"
            "COUNT(j.${end_time}) AS finished_count,"
            "COUNT(j.${run_id})-COUNT(j.${end_time}) AS unfinished_count"
            + relation
        )
    if not population.get("rows"):
        return ("Abstain", "The population query returned no usable evidence.")
    n, completed, unfinished = population["rows"][0]

    minimum = (
        "TOTAL(CASE WHEN j.${end_time} IS NOT NULL "
        "THEN j.${end_time}-j.${start_time} "
        "WHEN j.${run_id} IS NOT NULL "
        "THEN MAX(0,d.${observed_time}-j.${start_time}) ELSE 0 END)"
    )
    evidence = action("duration")
    if evidence is None:
        return read(
            "duration",
            "SELECT " + minimum + " AS minimum_total_seconds,"
            "MAX(d.${observed_time}) AS cutoff_epoch" + relation
        )
    if not evidence.get("rows"):
        return ("Abstain", "The runtime query returned no usable evidence.")
    total, cutoff = evidence["rows"][0]
    lower = total / n if n else None

    threshold = None
    inclusive = True
    if target_request:
        question = "What mean runtime target, in seconds, should I assess?"
        answers = [t.get("observation", "") for t in turns
                   if t.get("mode") == "Ask" and t.get("payload") == question]
        for text in list(reversed(answers)) + texts:
            inclusive_values = re.findall(ceiling + r"\s*" + unit, text, re.I)
            inclusive_values += re.findall(unit + r"\s+or (?:less|lower)\b", text, re.I)
            strict_values = re.findall(strict_ceiling + r"\s*" + unit, text, re.I)
            values = inclusive_values or strict_values or re.findall(unit, text, re.I)
            if values:
                inclusive = bool(inclusive_values or not strict_values)
                if len(set(values)) == 1:
                    threshold = float(values[0])
                break
        if threshold is None:
            if answers:
                return ("Abstain", "A single numeric runtime target is still needed to assess this deployment.")
            return ("Ask", question)

    uncertain = bool(unfinished and
                     (not target_request or (lower <= threshold if inclusive else lower < threshold)))
    if uncertain:
        question = (
            "%s unfinished; mean is at least %g seconds at epoch %s. "
            "Report this bound, or wait for completion?"
            % (unfinished, lower, cutoff)
        )
        answers = [t for t in turns
                   if t.get("mode") == "Ask" and t.get("payload") == question]
        if not answers:
            return ("Ask", question)
        reply = answers[-1].get("observation", "").lower()
        negated_wait = re.search(r"(?:don't|do not|not|without)\s+wait", reply)
        if re.search(r"\b(wait|hold|defer|later)\b", reply) and not negated_wait:
            return (
                "Abstain",
                "Waiting as requested: %s launches remain unfinished. "
                "Refresh completion data before determining the eventual mean."
                % unfinished
            )
        if not (negated_wait or re.search(
                r"\b(report|bound|lower|current|known|slice|now|proceed|yes)\b",
                reply)):
            return ("Abstain", "The eventual mean remains unknown. Specify whether to report the observed lower bound or wait.")

    if target_request:
        target_sql = repr(threshold)
        exceeds = ">" if inclusive else ">="
        meets = "<=" if inclusive else "<"
        sql = (
            "SELECT CASE WHEN COUNT(j.${run_id})=0 THEN NULL "
            "WHEN " + minimum + exceeds + target_sql + "*COUNT(j.${run_id}) THEN 0 "
            "WHEN COUNT(j.${run_id})=COUNT(j.${end_time}) "
            "THEN AVG(j.${end_time}-j.${start_time})" + meets + target_sql +
            " ELSE NULL END AS meets_target" + relation
        )
        if not n:
            summary = "No launches; the deployment mean is undefined."
        elif uncertain:
            summary = "Target unresolved: %s unfinished; mean >= %g seconds at epoch %s." % (
                unfinished, lower, cutoff)
        else:
            summary = "Deployment target assessment: 1 meets the target; 0 falls outside it."
    elif unfinished:
        sql = ("SELECT " + minimum +
               "/NULLIF(COUNT(j.${run_id}),0) AS minimum_mean_seconds" + relation)
        summary = (
            "Eventual mean unknown; lower bound at epoch %s, with %s unfinished. "
            "No finite upper bound is established." % (cutoff, unfinished)
        )
    else:
        sql = ("SELECT AVG(j.${end_time}-j.${start_time}) "
               "AS eventual_mean_seconds" + relation)
        summary = ("All launches finished; eventual mean runtime in seconds."
                   if n else "No launches; the deployment mean is undefined.")
    if final is None:
        return read("final", sql)
    return result(summary)
