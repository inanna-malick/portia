//! Multilingual banned-numeral/modifier word lists, CJK numeral tables, and English stem expansion
//! for [`super::validate`].

use std::collections::BTreeSet;

/// CJK/Kanji/Hanzi numeral codepoints banned outside `{...}` placeholders.
pub const CJK_NUMERAL_CHARACTERS: &[char] = &[
    '零', '〇', '一', '二', '两', '兩', '三', '四', '五', '六', '七', '八', '九', '十', '百',
    '千', '万', '萬', '亿', '億', '兆', '壱', '弐', '参', '肆', '伍', '陸', '柒', '捌', '玖',
    '拾', '佰', '仟', '廿', '卅', '卌',
];

/// Cliché schoolbook `GSM8K` noun stems strictly excluded from `noun_triple` domain tuples.
pub const GSM8K_CLICHE_STEMS: &[&str] = &[
    "apple", "apples", "orange", "oranges", "banana", "bananas", "cookie", "cookies",
    "cupcake", "cupcakes", "muffin", "muffins", "marble", "marbles", "pencil", "pencils",
    "crayon", "crayons", "sticker", "stickers", "stamp", "stamps", "candy", "candies",
    "chocolate", "chocolates", "dollar", "dollars", "cent", "cents", "egg", "eggs",
    "chicken", "chickens", "pizza", "pizzas", "notebook", "notebooks", "shirt", "shirts",
    "shoe", "shoes", "ticket", "tickets", "balloon", "balloons", "flower", "flowers",
    "student", "students", "classroom", "classrooms", "teacher", "teachers", "baker",
];

pub(super) const BANNED_EN_WORDS: &[&str] = &[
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
];

pub(super) const BANNED_ES_WORDS: &[&str] = &[
    "un", "una", "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciseis", "dieciséis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta",
    "ochenta", "noventa", "cien", "ciento", "cientos", "mil", "miles", "millon", "millón",
    "millones", "doble", "dobles", "duplica", "duplicado", "duplicar", "triple", "triples",
    "triplica", "triplicado", "triplicar", "mitad", "mitades", "medio", "media", "medios",
    "medias", "cuarto", "cuartos", "tercio", "tercios", "par", "pares", "pareja", "parejas",
    "docena", "docenas", "ambos", "ambas", "primero", "primera", "segundo", "segunda", "tercero",
    "tercera", "semanal", "mensual", "anual", "otro", "otra", "otros", "otras",
];

pub(super) const BANNED_FR_WORDS: &[&str] = &[
    "un", "une", "zéro", "zero", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
    "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "vingt", "trente", "quarante",
    "cinquante", "soixante", "cent", "cents", "mille", "millier", "milliers", "million", "millions",
    "double", "doubles", "doubler", "doublé", "triple", "triples", "tripler", "triplé",
    "moitié", "moitie", "demi", "demie", "demis", "quart", "quarts", "tiers",
    "paire", "paires", "couple", "couples", "douzaine", "douzaines",
    "premier", "première", "premiere", "deuxième", "deuxieme", "second", "seconde",
    "troisième", "troisieme", "hebdomadaire", "mensuel", "annuel", "autre", "autres",
];

pub(super) const BANNED_DE_WORDS: &[&str] = &[
    "ein", "eine", "einen", "einem", "einer", "eines", "null", "eins", "zwei", "drei", "vier",
    "fünf", "fuenf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "zwoelf",
    "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn", "zwanzig",
    "dreißig", "dreissig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig",
    "hundert", "hunderte", "tausend", "tausende", "doppelt", "doppelte", "doppelten", "doppelter",
    "doppeltes", "verdoppelt", "verdoppeln", "dreifach", "dreifache", "dreifachen", "verdreifacht",
    "vierfach", "halb", "halbe", "halben", "halber", "halbes", "hälfte", "haelfte", "viertel",
    "drittel", "paar", "paare", "paaren", "dutzend", "dutzende", "beide", "beiden", "beider",
    "beides", "zuerst", "erste", "ersten", "erster", "erstes", "zweite", "zweiten", "zweiter",
    "zweites", "dritte", "dritten", "dritter", "wöchentlich", "monatlich", "jährlich", "weiterer",
    "weitere", "weiteres", "weiteren",
];

pub(super) fn expand_english_stem_variants(word: &str) -> BTreeSet<String> {
    let w = word.trim().to_ascii_lowercase();
    let mut out = BTreeSet::new();
    if w.is_empty() {
        return out;
    }
    out.insert(w.clone());
    if w.ends_with("ies") && w.len() > 4 {
        out.insert(format!("{}y", &w[..w.len() - 3]));
    }
    if w.ends_with("es") && w.len() > 4 {
        out.insert(w[..w.len() - 2].to_owned());
    }
    if w.ends_with('s') && w.len() > 3 {
        out.insert(w[..w.len() - 1].to_owned());
    }
    if w.ends_with("ae") && w.len() > 4 {
        out.insert(format!("{}a", &w[..w.len() - 2]));
    }
    if w.ends_with("oi") && w.len() > 4 {
        out.insert(format!("{}os", &w[..w.len() - 2]));
    }
    out
}
