def decide(s):
    def lit(v):
        return "'" + str(v).replace("'", "''") + "'"

    def action(label):
        for t in reversed(s.get("turns", [])):
            if t.get("payload", "").startswith("/* " + label + " */"):
                return t
        return None

    def read(label, sql):
        return ("Read", "/* " + label + " */\n" + sql)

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
            "WHEN instr(lower(%s),lower(release_tag))>0 THEN %d"
            % (lit(p), i) for i, p in enumerate(texts)
        )
        return read(
            "scope",
            "WITH candidates AS (SELECT release_tag AS deployment_tag,"
            "CASE %s ELSE NULL END AS priority FROM deployments "
            "WHERE release_tag<>'') SELECT deployment_tag,priority "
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
        " FROM deployments d LEFT JOIN queue_leases l "
        "ON l.release_key=d.release_key LEFT JOIN pipeline_jobs j "
        "ON j.lease_key=l.lease_key WHERE d.release_tag=" + lit(tag)
    )
    target_request = bool(re.search(r"\b(target|at or below|meet|stay at or below)\b",
                                    prompt, re.I))
    all_request = bool(re.search(
        r"\b(eventual|every|whole|entire|including|include|everything)\b",
        prompt, re.I))
    final = action("final")

    if not target_request and not all_request:
        if final is None:
            return read(
                "final",
                "SELECT COUNT(j.job_key) AS completed_count,"
                "AVG(j.finished_epoch-j.launched_epoch) AS completed_mean_seconds"
                + relation + " AND j.finished_epoch IS NOT NULL"
            )
        return result("Completed job count and mean runtime in seconds.")

    population = action("population")
    if population is None:
        return read(
            "population",
            "SELECT COUNT(j.job_key) AS job_count,"
            "COUNT(j.finished_epoch) AS finished_count,"
            "COUNT(j.job_key)-COUNT(j.finished_epoch) AS unfinished_count"
            + relation
        )
    if not population.get("rows"):
        return ("Abstain", "The population query returned no usable evidence.")
    n, completed, unfinished = population["rows"][0]

    minimum = (
        "TOTAL(CASE WHEN j.finished_epoch IS NOT NULL "
        "THEN j.finished_epoch-j.launched_epoch "
        "WHEN j.job_key IS NOT NULL "
        "THEN MAX(0,d.sampled_epoch-j.launched_epoch) ELSE 0 END)"
    )
    evidence = action("duration")
    if evidence is None:
        return read(
            "duration",
            "SELECT " + minimum + " AS minimum_total_seconds,"
            "MAX(d.sampled_epoch) AS cutoff_epoch" + relation
        )
    if not evidence.get("rows"):
        return ("Abstain", "The runtime query returned no usable evidence.")
    total, cutoff = evidence["rows"][0]
    lower = total / n if n else None

    threshold = None
    if target_request:
        for text in texts:
            match = re.search(
                r"(?:target(?:\s+is)?(?:\s+a)?(?:\s+mean)?(?:\s+of)?"
                r"|at or below)\s*(\d+(?:\.\d+)?)\s*seconds",
                text, re.I
            )
            if match:
                threshold = float(match.group(1))
                break
        if threshold is None:
            return ("Ask", "What mean runtime target, in seconds, should I assess?")

    uncertain = bool(unfinished and
                     (not target_request or lower <= threshold))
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
        sql = (
            "SELECT CASE WHEN COUNT(j.job_key)=0 THEN NULL "
            "WHEN " + minimum + ">" + target_sql + "*COUNT(j.job_key) THEN 0 "
            "WHEN COUNT(j.job_key)=COUNT(j.finished_epoch) "
            "THEN AVG(j.finished_epoch-j.launched_epoch)<=" + target_sql +
            " ELSE NULL END AS meets_target" + relation
        )
        if not n:
            summary = "No launches; the deployment mean is undefined."
        elif uncertain:
            summary = "Target unresolved: %s unfinished; mean >= %g seconds at epoch %s." % (
                unfinished, lower, cutoff)
        else:
            summary = "Deployment target assessment: 1 meets the target; 0 exceeds it."
    elif unfinished:
        sql = ("SELECT " + minimum +
               "/NULLIF(COUNT(j.job_key),0) AS minimum_mean_seconds" + relation)
        summary = (
            "Eventual mean unknown; lower bound at epoch %s, with %s unfinished. "
            "No finite upper bound is established." % (cutoff, unfinished)
        )
    else:
        sql = ("SELECT AVG(j.finished_epoch-j.launched_epoch) "
               "AS eventual_mean_seconds" + relation)
        summary = ("All launches finished; eventual mean runtime in seconds."
                   if n else "No launches; the deployment mean is undefined.")
    if final is None:
        return read("final", sql)
    return result(summary)
