"""Template validation and Luna prompt assembly for parameterized word-problem shells."""

from __future__ import annotations

import re
from typing import Any

from .lexicon import (
    BANNED_WORDS_BY_LANG,
    CJK_NUMERAL_CHARS,
    DAG_FORMULAS,
    DAG_REQUIRED_SLOTS,
    LANGUAGE_NAMES,
    stem_variants,
)

SLOT_RE = re.compile(r"\{([A-Z]+)\}")
WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

DAG_SEMANTIC_INSTRUCTIONS: dict[str, str] = {
    "mul_add": (
        "Formula `(A * B) + C`: `{A}` containers (Noun 1), each holding `{B}` countable target items "
        "(Noun 2), PLUS `{C}` additional loose target items (Noun 2) outside those containers. Ask "
        "for the total count of target items (Noun 2), which equals `(A * B) + C`."
    ),
    "mul_sub": (
        "Formula `(A * B) - C` (`A * B > C`): `{A}` containers (Noun 1), each holding `{B}` countable "
        "target items (Noun 2), and `{C}` target items (Noun 2) are removed/transferred out of that "
        "combined stock. Ask how many target items (Noun 2) remain, which equals `(A * B) - C`."
    ),
    "two_term_sum": (
        "Formula `(A * B) + (C * D)`: Section A has `{A}` containers (Noun 1) with `{B}` countable "
        "target items (Noun 2) in each container, and Section B has `{C}` containers (Noun 1) with "
        "`{D}` of the SAME countable target items (Noun 2) in each container. Ask for the combined "
        "total of target items (Noun 2), which equals `(A * B) + (C * D)`."
    ),
    "diff_mul": (
        "Formula `(A - B) * C` (`A > B`): EACH container (Noun 1) initially holds `{A}` countable "
        "target items (Noun 2), and `{B}` target items (Noun 2) are removed from EACH individual "
        "container (leaving `A - B` items per container). There are `{C}` such containers in total. "
        "Ask for the total remaining target items (Noun 2) across all `{C}` containers, `(A - B) * C`."
    ),
    "mul_add_div": (
        "Formula `((A * B) + C) / D`: `{A}` incoming containers (Noun 1) each holding `{B}` countable "
        "target items (Noun 2) are combined with `{C}` extra loose target items (Noun 2), and the "
        "ENTIRE combined pool of `(A * B) + C` target items is divided EQUALLY (explicitly state "
        "equal division: `equally`/`evenly` in English, `por igual`/`equitativamente` in Spanish, "
        "`également`/`à parts égales` in French, `gleichmäßig` in German, `均等に` in Japanese, "
        "`平均`/`均匀` in Mandarin) into `{D}` identical output boxes/parcels. Ask how many target "
        "items (Noun 2) go into EACH single output box/parcel, `((A * B) + C) / D`."
    ),
    "chain_sub": (
        "Formula `A - B - C` (`A > B + C`): Start with `{A}` countable target items (Noun 2) stored "
        "in the containers (Noun 1); `{B}` target items (Noun 2) are dispatched in an earlier transfer "
        "and `{C}` target items (Noun 2) are dispatched in a subsequent separate transfer. Keep the "
        "container noun consistent throughout, and ask how many target items (Noun 2) remain, `A - B - C`."
    ),
}

FRAMING_INSTRUCTIONS: dict[str, str] = {
    "conversational_chat": "Casual workplace chat message asking for the exact count (do NOT mention Noun 3).",
    "shopkeeper_ledger": "Crisp stockroom inventory tally note asking for the exact count (do NOT mention Noun 3).",
    "craft_lab_notebook": "Workshop/lab notebook entry asking for the exact count (do NOT mention Noun 3).",
    "classic_school_problem": "Clean self-contained word problem asking for the exact count (do NOT mention Noun 3).",
    "noisy_narrative_red_herring": (
        "Narrative note that MUST include `{U}` ONCE as an unrelated side count of Noun 3 on a "
        "separate shelf with ZERO effect on the target item calculation."
    ),
}

BANNED_SUBSTRINGS_BY_LANG: dict[str, tuple[str, ...]] = {
    "en": (
        "a {a}", "an {a}", "a {b}", "an {b}", "a {c}", "an {c}", "a {d}", "an {d}", "a {u}", "an {u}",
        "and {a} ", "and {b} ", "and {c} ", "and {d} ",
        "another ", "one more", "extra one", "per week", "per month", "per year", "per hour", "per day",
    ),
    "es": ("por semana", "por mes", "por hora"),
    "fr": ("tous les deux", "toutes les deux", "par semaine", "par mois", "par heure"),
    "de": ("pro woche", "pro monat", "pro stunde", "schießtafeln"),
    "ja": ("倍", "半分", "半数", "ペア", "ダース", "両方", "双", "対", "組", "もうひと", "週間", "ヶ月", "か月", "時間"),
    "zh": ("倍", "一半", "半数", "半个", "对", "双", "打", "俩", "仨", "双方", "两者", "另一个", "另一", "星期", "每周", "每月", "小时"),
}

EN_ONLY_DE: set[str] = {
    "bandboxes", "strongboxes", "hatboxes", "lockers", "pushsticks", "sawhorses",
    "featherboards", "shootingboards", "benchdogs", "benchhooks", "feelerblades",
    "micrometerscrews", "spokeshaves", "gallipots", "jarlets", "urnlets", "relikaries",
    "canisters", "icosahedrons", "dodecahedrons", "octahedrons", "rhombohedrons",
    "toroids", "solenoids", "varistors", "thermistors", "gyrators", "kantharoi", "lekythoi",
}
EN_ONLY_FR: set[str] = {
    "bandboxes", "strongboxes", "strongbox", "hatboxes", "lockers", "pushsticks",
    "sawhorses", "featherboards", "shootingboards", "benchdogs", "benchhooks",
    "feelerblades", "micrometerscrews", "spokeshaves", "gallipots", "gallipot",
    "jarlets", "urnlets", "relikaries", "canisters", "icosahedrons", "dodecahedrons",
    "octahedrons", "rhombohedrons", "solenoids", "varistors", "thermistors",
    "troughs", "calipers", "portmanteaus", "portmanteau", "ingots", "coffers",
    "awls", "lekythoi", "kantharoi",
}
EN_ONLY_ES: set[str] = {
    "bandboxes", "strongboxes", "hatboxes", "lockers", "pushsticks", "sawhorses",
    "featherboards", "shootingboards", "benchdogs", "benchhooks", "feelerblades",
    "micrometerscrews", "spokeshaves", "gallipots", "jarlets", "urnlets", "relikaries",
    "canisters", "canister", "icosahedrons", "dodecahedrons", "octahedrons",
    "rhombohedrons", "grommets", "toggles", "chuckkeys", "trugs", "chests", "cuttlebones",
    "pyxides", "pyxide", "tabernacles", "tabernacle", "sarcophagi", "valises", "geodes",
    "brachiopods", "carboys", "carboy", "bobbins", "bobbin", "caskets", "casket",
    "crucibles", "crucible", "intaglios", "intaglio",
}


def validate_shell_template(spec: dict[str, Any], template: str) -> list[str]:
    errs: list[str] = []
    txt = template.strip()
    if len(txt) < 35 or len(txt) > 900:
        errs.append(f"template length {len(txt)} outside [35, 900]")

    req_slots = list(DAG_REQUIRED_SLOTS[spec["dag_shape"]]) + (["U"] if spec["has_distractor"] else [])
    found_slots = SLOT_RE.findall(txt)
    for slot in req_slots:
        if found_slots.count(slot) != 1:
            errs.append(f"placeholder {{{slot}}} appeared {found_slots.count(slot)} times (expected 1)")
    for s in found_slots:
        if s not in req_slots:
            errs.append(f"unexpected placeholder {{{s}}}")

    stripped = SLOT_RE.sub(" SLOTVAL ", txt)
    if "{" in stripped or "}" in stripped:
        errs.append("stray '{' or '}' brace outside valid placeholders")

    for ch in stripped:
        if ch.isdigit() or ch.isnumeric():
            errs.append(f"numeric character {ch!r} outside placeholder")
            break
        if ch in CJK_NUMERAL_CHARS:
            errs.append(f"CJK numeral character {ch!r} outside placeholder")
            break

    for banned_wire in ("<|im_", "</think>", "<sql>", "<tool_call>"):
        if banned_wire in stripped:
            errs.append(f"wire token {banned_wire!r} leaked")

    lang = spec["language"]
    lower = stripped.lower()
    words = [w.lower() for w in WORD_TOKEN_RE.findall(stripped) if w != "SLOTVAL"]
    lang_banned_words = BANNED_WORDS_BY_LANG.get(lang, set())
    for w in words:
        if w in lang_banned_words:
            errs.append(f"forbidden numeric/multiplier word {w!r}")
            break

    stripped_no_slot = stripped.replace("SLOTVAL", "")
    if lang == "ja":
        if not re.search(r"[\u3040-\u30ff]", stripped_no_slot):
            errs.append("Japanese shell missing Hiragana/Katakana script")
        if re.search(r"[a-zA-Z]", stripped_no_slot):
            errs.append("Japanese shell leaked ASCII letters outside placeholders")
    elif lang == "zh":
        if not re.search(r"[\u4e00-\u9fff]", stripped_no_slot) or re.search(r"[\u3040-\u30ff]", stripped_no_slot):
            errs.append("Mandarin shell must use Chinese Hanzi and zero Japanese Kana")
        if re.search(r"[a-zA-Z]", stripped_no_slot):
            errs.append("Mandarin shell leaked ASCII letters outside placeholders")
    elif lang == "de":
        for fw in ("quel", "combien", "dans", "chaque", "cuántos", "cuál", "problema"):
            if fw in words:
                errs.append(f"German shell leaked foreign word {fw!r}")
        if set(words) & EN_ONLY_DE:
            errs.append(f"German shell leaked English noun(s) {sorted(set(words) & EN_ONLY_DE)}")
    elif lang == "fr":
        for fw in ("wie", "viele", "jeweils", "cuántos", "cuál", "problema"):
            if fw in words:
                errs.append(f"French shell leaked foreign word {fw!r}")
        if set(words) & EN_ONLY_FR:
            errs.append(f"French shell leaked English noun(s) {sorted(set(words) & EN_ONLY_FR)}")
        if spec["dag_shape"] == "mul_add_div" and not any(
            kw in lower for kw in ("également", "parts égales", "manière égale", "façon égale", "équitablement")
        ):
            errs.append("French mul_add_div shell must state equal division explicitly (`également` / `à parts égales`)")
    elif lang == "es":
        for fw in ("quel", "combien", "dans", "chaque", "avec", "sont", "wie", "viele", "jeweils"):
            if fw in words:
                errs.append(f"Spanish shell leaked foreign word {fw!r}")
        if set(words) & EN_ONLY_ES:
            errs.append(f"Spanish shell leaked English noun(s) {sorted(set(words) & EN_ONLY_ES)}")
        if spec["dag_shape"] == "mul_add_div" and not any(
            kw in lower for kw in ("por igual", "equitativamente", "partes iguales")
        ):
            errs.append("Spanish mul_add_div shell must state equal division explicitly (`por igual` / `equitativamente`)")

    padded_lower = f" {txt.lower()} "
    for sub in BANNED_SUBSTRINGS_BY_LANG.get(lang, ()):
        if sub in padded_lower:
            errs.append(f"forbidden {lang} pattern {sub!r}")
            break

    if lang == "en":
        matched = sum(1 for noun in spec["noun_triple"][:2] if any(st in lower for st in stem_variants(noun)))
        if matched < 2:
            errs.append(f"English shell must include Noun 1 and Noun 2 from {spec['noun_triple'][:2]}")
        if not spec["has_distractor"] and any(st in lower for st in stem_variants(spec["noun_triple"][2])):
            errs.append(f"Clean shell must NOT mention Noun 3 ({spec['noun_triple'][2]})")
        elif spec["has_distractor"] and spec["dag_shape"] == "two_term_sum":
            if sum(1 for w in words if w in stem_variants(spec["noun_triple"][2])) > 1:
                errs.append("Red-herring two_term_sum must use Noun 3 strictly once for {U}")

    return errs


def build_batch_prompt(
    batch_specs: list[dict[str, Any]], retry_feedback: dict[str, list[str]] | None = None
) -> str:
    items_txt = []
    for sp in batch_specs:
        sid = sp["shell_id"]
        lang = sp["language"]
        lang_name = LANGUAGE_NAMES[lang]
        n1, n2, n3 = sp["noun_triple"]
        req_slots = list(DAG_REQUIRED_SLOTS[sp["dag_shape"]]) + (["U"] if sp["has_distractor"] else [])
        slots_str = ", ".join(f"{{{s}}}" for s in req_slots)
        n3_line = (
            f"Noun 3 (irrelevant side objects ONLY for `{{U}}`) = `{n3}`"
            if sp["has_distractor"]
            else "(has_distractor=false: do NOT mention Noun 3 at all!)"
        )
        fb = (
            f"\n  PREVIOUS ATTEMPT REJECTED — FIX THESE EXACT ISSUES: {'; '.join(retry_feedback[sid])}"
            if retry_feedback and sid in retry_feedback
            else ""
        )
        items_txt.append(
            f"- `shell_id`: `{sid}`\n"
            f"  Target language: {lang_name} (`{lang}`)\n"
            f"  Rhetorical framing: `{sp['framing']}` — {FRAMING_INSTRUCTIONS[sp['framing']]}\n"
            f"  Domain nouns (translate idiomatically into {lang_name}; keep verbatim in English): "
            f"Noun 1 (containers) = `{n1}`, Noun 2 (target countable items) = `{n2}`, {n3_line}\n"
            f"  Algebraic DAG shape `{sp['dag_shape']}` (`{DAG_FORMULAS[sp['dag_shape']]}`): {DAG_SEMANTIC_INSTRUCTIONS[sp['dag_shape']]}\n"
            f"  REQUIRED EXACT PLACEHOLDERS (each ONCE, NO other braces): {slots_str}{fb}"
        )

    return (
        "You are Luna, authoring parameterized multilingual math word-problem shells for `proptest`.\n"
        "ABSOLUTE INVARIANTS:\n"
        "1. Include each required placeholder (`{A}`, `{B}`, `{C}`, optional `{D}`, optional `{U}`) EXACTLY ONCE. "
        "Translate ALL domain nouns into native target-language words (ZERO ASCII letters in `ja` or `zh`, and NEVER write Spanish `Problema:` in French `fr`!).\n"
        "2. ZERO digits (`0-9`, `０-９`) and ZERO CJK numerals (`零〇一二两兩三四五六七八九十百千万萬亿億兆`, including `一` inside compounds) outside placeholders.\n"
        "3. ZERO spelled-out numbers, ordinals (`first`, `primero`, `premier`, `erste`, `zuerst`), articles-as-one (`a {A}`, `un`, `una`, `une`, `ein`, `eine`), "
        "or verbal multipliers (`twice`, `double`, `triple`, `half`, `quarter`, `pair`, `couple`, `dozen`, `both`, `doble`, `mitad`, `ambos`, `moitié`, `paire`, `doppelt`, `hälfte`, `beide`, `倍`, `半分`, `一半`, `对`, `双`).\n"
        "4. On `mul_add_div`, ALWAYS include an explicit equal-division adverb (`equally`, `por igual`/`equitativamente`, `également`/`à parts égales`, `gleichmäßig`, `均等に`, `平均`). "
        "When `has_distractor` is `false`, do NOT include any stray background object sentence.\n\n"
        "Return strict JSON `{\"shells\": [{\"shell_id\": \"...\", \"template\": \"...\"}, ...]}`:\n\n"
        + "\n\n".join(items_txt)
    )
