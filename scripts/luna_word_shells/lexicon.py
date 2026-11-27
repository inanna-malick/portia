"""Lexicon tables, reserved-identifier disjointness scanner, and 300-shell stratification schedule."""

from __future__ import annotations

import glob
import re
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "portia-luna-word-shells-v1"
DEFAULT_CODEX_BIN = "/home/inanna/dev/codex/result/bin/codex"
DEFAULT_LUNA_MODEL = "gpt-6-luna"

DAG_SHAPES: tuple[str, ...] = (
    "mul_add",
    "mul_sub",
    "two_term_sum",
    "diff_mul",
    "mul_add_div",
    "chain_sub",
)

FRAMINGS: tuple[str, ...] = (
    "conversational_chat",
    "shopkeeper_ledger",
    "craft_lab_notebook",
    "classic_school_problem",
    "noisy_narrative_red_herring",
)

LANGUAGES: tuple[str, ...] = ("en", "es", "fr", "de", "ja", "zh")

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "zh": "Mandarin Chinese (Simplified)",
}

DAG_FORMULAS: dict[str, str] = {
    "mul_add": "(A * B) + C",
    "mul_sub": "(A * B) - C",
    "two_term_sum": "(A * B) + (C * D)",
    "diff_mul": "(A - B) * C",
    "mul_add_div": "((A * B) + C) / D",
    "chain_sub": "A - B - C",
}

DAG_REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "mul_add": ("A", "B", "C"),
    "mul_sub": ("A", "B", "C"),
    "two_term_sum": ("A", "B", "C", "D"),
    "diff_mul": ("A", "B", "C"),
    "mul_add_div": ("A", "B", "C", "D"),
    "chain_sub": ("A", "B", "C"),
}

GSM8K_BANNED_STEMS: set[str] = {
    "apple", "apples", "orange", "oranges", "banana", "bananas", "cookie", "cookies",
    "cupcake", "cupcakes", "muffin", "muffins", "marble", "marbles", "pencil", "pencils",
    "pen", "pens", "crayon", "crayons", "sticker", "stickers", "stamp", "stamps",
    "candy", "candies", "chocolate", "chocolates", "dollar", "dollars", "cent", "cents",
    "egg", "eggs", "chicken", "chickens", "cow", "cows", "sheep", "pig", "pigs",
    "pizza", "pizzas", "slice", "slices", "book", "books", "page", "pages", "notebook",
    "notebooks", "shirt", "shirts", "shoe", "shoes", "hat", "hats", "ticket", "tickets",
    "balloon", "balloons", "flower", "flowers", "rose", "roses", "tulip", "tulips",
    "toy", "toys", "car", "cars", "train", "trains", "bus", "buses", "student", "students",
    "classroom", "classrooms", "teacher", "teachers", "baker", "janet", "natalia", "weng",
    "betty", "julie", "james", "john", "tim", "tom", "mary", "sarah", "lemon", "lemons",
    "peach", "peaches", "pear", "pears", "berry", "berries", "pie", "pies", "cake", "cakes",
    "coin", "coins", "wallet", "purse", "grocery", "supermarket", "homework",
}

FIT_CONTAINERS: tuple[str, ...] = (
    "panniers", "coffers", "creels", "hampers", "caskets",
    "troughs", "satchels", "cassettas", "carboys", "caddies",
    "hods", "firkins", "kilderkins", "rundlets", "puncheons",
    "trugs", "corfs", "skips", "hoppers", "caissons",
    "bins", "vats", "chests", "trays", "crates",
)

FIT_ITEMS: tuple[str, ...] = (
    "cabochons", "ampoules", "pistils", "wafers", "cuttlebones",
    "prisms", "spindles", "bobbins", "ferrules", "grommets",
    "rivets", "toggles", "shuttlecocks", "planchets", "ingots",
    "crucibles", "beakers", "pipettes", "retorts", "alembics",
    "tesserae", "cameos", "intaglios", "medallions", "cabrioles",
)

FIT_AUX: tuple[str, ...] = (
    "gaskets", "stoppers", "calipers", "spatulas", "trowels",
    "awls", "gimlets", "burnishers", "mandrels", "swages",
    "collets", "arbors", "chuckkeys", "reamers", "broaches",
    "rasps", "rifflers", "scrapers", "plumbbobs", "spiritlevels",
    "loupes", "tweezers", "forceps", "scalpels", "lancets",
)

DEV_CONTAINERS: tuple[str, ...] = (
    "amphorae", "canisters", "demijohns", "flacons", "gallipots",
    "jarlets", "kantharoi", "lekythoi", "pithoi", "pyxides",
    "relikaries", "sarcophagi", "tabernacles", "urnlets", "valises",
    "portmanteaus", "bandboxes", "hatboxes", "strongboxes", "lockers",
)

DEV_ITEMS: tuple[str, ...] = (
    "belemnites", "trilobites", "ammonites", "crinoids", "brachiopods",
    "tektites", "chondrules", "fulgurites", "geodes", "nodules",
    "stalactites", "rhombohedrons", "octahedrons", "dodecahedrons", "icosahedrons",
    "solenoids", "toroids", "gyrators", "varistors", "thermistors",
)

DEV_AUX: tuple[str, ...] = (
    "stencils", "templates", "protractors", "pantographs", "ellipsographs",
    "curvimeters", "opisometers", "spherometers", "micrometerscrews", "feelerblades",
    "anvilblocks", "benchdogs", "holdfasts", "featherboards", "pushsticks",
    "sawhorses", "mitreboxes", "shootingboards", "benchhooks", "spokeshaves",
)

CJK_NUMERAL_CHARS: set[str] = set(
    "零〇一二两兩三四五六七八九十百千万萬亿億兆壱弐参肆伍陸柒捌玖拾佰仟廿卅卌"
)

BANNED_WORDS_BY_LANG: dict[str, set[str]] = {
    "en": {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "hundred", "hundreds", "thousand", "thousands", "million", "millions", "billion", "billions",
        "once", "twice", "thrice", "double", "doubled", "doubles", "doubling",
        "triple", "tripled", "triples", "tripling", "quadruple", "quadrupled",
        "half", "halves", "halved", "halving", "quarter", "quarters", "quartered",
        "pair", "pairs", "paired", "couple", "couples", "dozen", "dozens", "score", "gross",
        "both", "twin", "twins", "dual", "duet", "duo", "trio", "quartet", "quintet",
        "single", "solo", "apiece",
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
        "weekly", "biweekly", "monthly", "yearly", "annually", "fortnight", "decade", "century",
    },
    "es": {
        "un", "una", "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
        "once", "doce", "trece", "catorce", "quince", "dieciseis", "dieciséis", "diecisiete",
        "dieciocho", "diecinueve", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta",
        "setenta", "ochenta", "noventa", "cien", "ciento", "cientos", "mil", "miles", "millon", "millón", "millones",
        "doble", "dobles", "duplica", "duplicado", "duplicar", "triple", "triples", "triplica", "triplicado", "triplicar",
        "mitad", "mitades", "medio", "media", "medios", "medias", "cuarto", "cuartos", "tercio", "tercios",
        "par", "pares", "pareja", "parejas", "docena", "docenas", "ambos", "ambas",
        "primero", "primera", "segundo", "segunda", "tercero", "tercera", "semanal", "mensual", "anual",
        "otro", "otra", "otros", "otras",
    },
    "fr": {
        "un", "une", "zéro", "zero", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
        "onze", "douze", "treize", "quatorze", "quinze", "seize", "vingt", "trente", "quarante",
        "cinquante", "soixante", "cent", "cents", "mille", "millier", "milliers", "million", "millions",
        "double", "doubles", "doubler", "doublé", "triple", "triples", "tripler", "triplé",
        "moitié", "moitie", "demi", "demie", "demis", "quart", "quarts", "tiers",
        "paire", "paires", "couple", "couples", "douzaine", "douzaines",
        "premier", "première", "premiere", "deuxième", "deuxieme", "second", "seconde", "troisième", "troisieme",
        "hebdomadaire", "mensuel", "annuel", "autre", "autres",
    },
    "de": {
        "ein", "eine", "einen", "einem", "einer", "eines",
        "null", "eins", "zwei", "drei", "vier", "fünf", "fuenf", "sechs", "sieben", "acht", "neun", "zehn",
        "elf", "zwölf", "zwoelf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn",
        "neunzehn", "zwanzig", "dreißig", "dreissig", "vierzig", "fünfzig", "sechzig", "siebzig",
        "achtzig", "neunzig", "hundert", "hunderte", "tausend", "tausende",
        "doppelt", "doppelte", "doppelten", "doppelter", "doppeltes", "verdoppelt", "verdoppeln",
        "dreifach", "dreifache", "dreifachen", "verdreifacht", "vierfach",
        "halb", "halbe", "halben", "halber", "halbes", "hälfte", "haelfte", "viertel", "drittel",
        "paar", "paare", "paaren", "dutzend", "dutzende", "beide", "beiden", "beider", "beides",
        "zuerst", "erste", "ersten", "erster", "erstes", "zweite", "zweiten", "zweiter", "zweites",
        "dritte", "dritten", "dritter", "wöchentlich", "monatlich", "jährlich",
        "weiterer", "weitere", "weiteres", "weiteren",
    },
}


def stem_variants(word: str) -> set[str]:
    w = word.lower().strip()
    out = {w}
    if w.endswith("ies") and len(w) > 4:
        out.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 4:
        out.add(w[:-2])
    if w.endswith("s") and len(w) > 3:
        out.add(w[:-1])
    if w.endswith("ae") and len(w) > 4:
        out.add(w[:-2] + "a")
    if w.endswith("oi") and len(w) > 4:
        out.add(w[:-2] + "os")
    return out


def collect_repo_reserved_tokens(repo_root: Path) -> set[str]:
    reserved: set[str] = set()
    for s in GSM8K_BANNED_STEMS:
        reserved.update(stem_variants(s))

    for db_path in sorted(glob.glob(str(repo_root / "examples" / "*.sqlite"))):
        stem = Path(db_path).stem.lower()
        reserved.update(stem_variants(stem))
        for part in stem.split("_"):
            if part:
                reserved.update(stem_variants(part))
        con = sqlite3.connect(db_path)
        try:
            for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                tl = tbl.lower()
                reserved.update(stem_variants(tl))
                for part in tl.split("_"):
                    if part:
                        reserved.update(stem_variants(part))
                for col in con.execute(f'PRAGMA table_info("{tbl}")'):
                    cl = col[1].lower()
                    reserved.update(stem_variants(cl))
                    for part in cl.split("_"):
                        if part:
                            reserved.update(stem_variants(part))
        finally:
            con.close()

    lexicon_rs = repo_root / "crates/worlds/portia-worlds-extra/src/category/lexicon.rs"
    for m in re.findall(r'"([a-z_]+)"', lexicon_rs.read_text(encoding="utf-8")):
        reserved.update(stem_variants(m))
        for part in m.split("_"):
            if part:
                reserved.update(stem_variants(part))
    return reserved


def verify_and_build_noun_triples(repo_root: Path) -> tuple[list[list[str]], list[list[str]]]:
    reserved = collect_repo_reserved_tokens(repo_root)
    fit_all = list(FIT_CONTAINERS) + list(FIT_ITEMS) + list(FIT_AUX)
    dev_all = list(DEV_CONTAINERS) + list(DEV_ITEMS) + list(DEV_AUX)
    assert len(set(fit_all)) == len(fit_all) and len(set(dev_all)) == len(dev_all)

    fit_stems: set[str] = set()
    for w in fit_all:
        sv = stem_variants(w)
        if sv & reserved or sv & BANNED_WORDS_BY_LANG["en"]:
            raise RuntimeError(f"FIT noun {w!r} collides with reserved/banned stems")
        fit_stems.update(sv)

    for w in dev_all:
        sv = stem_variants(w)
        if sv & reserved or sv & fit_stems or sv & BANNED_WORDS_BY_LANG["en"]:
            raise RuntimeError(f"DEV noun {w!r} collides with reserved/FIT/banned stems")

    fit_triples = [
        [
            FIT_CONTAINERS[(i * 7 + 3) % len(FIT_CONTAINERS)],
            FIT_ITEMS[(i * 11 + (i // 25) * 3 + 5) % len(FIT_ITEMS)],
            FIT_AUX[(i * 13 + (i // 25) * 7 + 2) % len(FIT_AUX)],
        ]
        for i in range(200)
    ]
    dev_triples = [
        [
            DEV_CONTAINERS[(i * 3 + 1) % len(DEV_CONTAINERS)],
            DEV_ITEMS[(i * 7 + (i // 20) * 3 + 2) % len(DEV_ITEMS)],
            DEV_AUX[(i * 11 + (i // 20) * 7 + 4) % len(DEV_AUX)],
        ]
        for i in range(100)
    ]
    return fit_triples, dev_triples


def build_shell_specs(repo_root: Path) -> list[dict[str, Any]]:
    fit_triples, dev_triples = verify_and_build_noun_triples(repo_root)
    fit_quotas = {
        "en": [14, 14, 13, 13, 13, 13],
        "es": [5, 5, 5, 5, 4, 4],
        "fr": [4, 4, 4, 4, 4, 3],
        "de": [4, 4, 4, 4, 3, 4],
        "ja": [4, 3, 4, 4, 4, 4],
        "zh": [3, 4, 3, 3, 5, 5],
    }
    dev_quotas = {
        "en": [6, 6, 7, 7, 7, 7],
        "es": [2, 2, 2, 2, 2, 2],
        "fr": [2, 2, 2, 2, 2, 2],
        "de": [2, 2, 2, 2, 2, 2],
        "ja": [2, 2, 2, 2, 2, 2],
        "zh": [2, 2, 2, 2, 2, 2],
    }

    def materialize(
        partition: str,
        prefix: str,
        quotas: dict[str, list[int]],
        triples: list[list[str]],
        framing_target: int,
    ) -> list[dict[str, Any]]:
        lang_dag = {(l, DAG_SHAPES[i]): vec[i] for l, vec in quotas.items() for i in range(6)}
        clean_framings = FRAMINGS[:4]
        clean_counts = {f: 0 for f in clean_framings}
        rh_alloc = {k: 0 for k in lang_dag}
        non_en = [l for l in LANGUAGES if l != "en"]
        if partition == "calibration_fit":
            for sh in DAG_SHAPES:
                for l in non_en:
                    rh_alloc[(l, sh)] = 1
            for idx_s, sh in enumerate(DAG_SHAPES):
                rh_alloc[("en", sh)] = 2 if idx_s < 4 else 1
        else:
            for idx_s, sh in enumerate(DAG_SHAPES):
                rh_alloc[(non_en[(idx_s * 2) % 5], sh)] = 1
                rh_alloc[(non_en[(idx_s * 2 + 1) % 5], sh)] = 1
                rh_alloc[("en", sh)] = 2 if idx_s < 2 else 1

        raw_items: list[dict[str, Any]] = []
        cursor = 0
        for sh in DAG_SHAPES:
            for l in LANGUAGES:
                cnt = lang_dag[(l, sh)]
                rh_n = rh_alloc[(l, sh)]
                for k in range(cnt):
                    if (k == cnt - 1 and rh_n > 0) or (rh_n > 0 and k == 0 and cnt >= 4):
                        framing = "noisy_narrative_red_herring"
                        rh_n -= 1
                    else:
                        for off in range(len(clean_framings)):
                            cand = clean_framings[(cursor + off) % len(clean_framings)]
                            if clean_counts[cand] < framing_target:
                                framing = cand
                                clean_counts[cand] += 1
                                cursor = (cursor + off + 1) % len(clean_framings)
                                break
                    raw_items.append(
                        {
                            "partition": partition,
                            "language": l,
                            "framing": framing,
                            "dag_shape": sh,
                            "has_distractor": framing == "noisy_narrative_red_herring",
                        }
                    )
        for idx, item in enumerate(raw_items):
            item["shell_id"] = f"{prefix}_{idx:03d}"
            item["noun_triple"] = triples[idx]
        return raw_items

    return materialize("calibration_fit", "ws_fit", fit_quotas, fit_triples, 40) + materialize(
        "internal_dev", "ws_dev", dev_quotas, dev_triples, 20
    )
