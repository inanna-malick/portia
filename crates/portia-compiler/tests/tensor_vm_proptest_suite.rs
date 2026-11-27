//! Model-Based Property-Testing & Multi-Tokenizer Differential Suite for `portia_compiler::tensor_vm`.
//!
//! Exercises `>= 2,400` randomized cases across `Qwen`-style single-digit, `Falcon`-style space-glued,
//! and `Phi/SmolLM`-style `1..4`-digit BPE tokenizers against independent reference evaluators:
//! 1. Nested arithmetic (`+`, `-`, `*`, exact/floor `/`, `//`, `%`), terminating decimals (`.0`-safe!),
//!    `24`-digit multi-limb `Base-1000` integers, chained `=` steps, and sentence-period decoys.
//! 2. `BBH` Boolean formulas (including subword-split `" Tr" + "ue"` / `" Fa" + "lse"`), Dyck bracket
//!    stacks (`CompleteClosing` & `ValidInvalid`), and `SequenceSort` odd-even networks.
//! 3. `IFEval` synchronous Mealy counters & state-exact constraint masks verified for exact
//!    BPE-chunk homomorphism (`Qwen == Falcon == Phi == byte reference`) and `< 0.2s` / `< 1 MB` budgets.

use portia_compiler::tensor_vm::{
    build_falcon_space_glued_vocab, build_phi_multidigit_vocab, build_qwen_single_digit_vocab,
    compile_bpe_chunk_lexer_from_tokenizer_json, compile_tensor_vm_bundle,
    compile_tensor_vm_from_tokenizer_json, ConstraintSpec, CounterIndex, DivisionMode,
    DyckOutputKind, MealyAutomatonSpec, NormWeightKind, ReferenceTensorVm, SortSeparator,
    TensorVmBundle, TensorVmConfig, TensorVmStepOutput, VmMode,
};
use proptest::prelude::*;
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

const SCALE_1E6: i128 = 1_000_000;

fn three_bundles(cfg: &TensorVmConfig) -> [(&'static str, TensorVmBundle); 3] {
    [
        (
            "qwen_1digit",
            compile_tensor_vm_bundle(&build_qwen_single_digit_vocab(), cfg.clone())
                .expect("qwen bundle"),
        ),
        (
            "falcon_glued",
            compile_tensor_vm_bundle(&build_falcon_space_glued_vocab(), cfg.clone())
                .expect("falcon bundle"),
        ),
        (
            "phi_multidigit",
            compile_tensor_vm_bundle(&build_phi_multidigit_vocab(), cfg.clone())
                .expect("phi bundle"),
        ),
    ]
}

// ── 1. Independent Fixed-Point `i128` Arithmetic AST & Oracle ────────────────

#[derive(Debug, Clone)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    ExactDivPow2,
    FloorDiv,
    Mod,
}

#[derive(Debug, Clone)]
enum ArithAst {
    Int(i64),
    QuarterDec(i64, i64), // `int_part + q * 0.125` (`q in 1..8`)
    Neg(Box<ArithAst>),
    Paren(Box<ArithAst>),
    Bin(Box<ArithAst>, ArithOp, Box<ArithAst>),
}

impl ArithAst {
    fn contains_operator(&self) -> bool {
        match self {
            Self::Int(v) => *v < 0,
            Self::QuarterDec(ip, _) => *ip < 0,
            Self::Neg(_) | Self::Bin(_, _, _) => true,
            Self::Paren(inner) => inner.contains_operator(),
        }
    }

    fn eval_scaled_1e6(&self) -> Option<i128> {
        match self {
            Self::Int(v) => Some(i128::from(*v) * SCALE_1E6),
            Self::QuarterDec(ip, oct) => {
                let sign = if *ip < 0 { -1i128 } else { 1i128 };
                let mag = i128::from(ip.abs()) * SCALE_1E6 + i128::from(*oct) * 125_000;
                Some(sign * mag)
            }
            Self::Neg(inner) => inner.eval_scaled_1e6().map(|x| -x),
            Self::Paren(inner) => inner.eval_scaled_1e6(),
            Self::Bin(lhs, op, rhs) => {
                let a = lhs.eval_scaled_1e6()?;
                let b = rhs.eval_scaled_1e6()?;
                let out = match op {
                    ArithOp::Add => a.checked_add(b)?,
                    ArithOp::Sub => a.checked_sub(b)?,
                    ArithOp::Mul => {
                        // Exact when `(a * b)` is divisible by `10^6`.
                        let prod = a.checked_mul(b)?;
                        if prod % SCALE_1E6 != 0 {
                            return None;
                        }
                        prod / SCALE_1E6
                    }
                    ArithOp::ExactDivPow2 => {
                        if b == 0 {
                            return None;
                        }
                        let num = a.checked_mul(SCALE_1E6)?;
                        if num % b != 0 {
                            return None;
                        }
                        num / b
                    }
                    ArithOp::FloorDiv => {
                        if b == 0 {
                            return None;
                        }
                        let q = a / b;
                        let r = a % b;
                        let q_flr = if r != 0 && (a < 0) != (b < 0) {
                            q - 1
                        } else {
                            q
                        };
                        q_flr * SCALE_1E6
                    }
                    ArithOp::Mod => {
                        if b == 0 {
                            return None;
                        }
                        let q = a / b;
                        let r = a % b;
                        let q_flr = if r != 0 && (a < 0) != (b < 0) {
                            q - 1
                        } else {
                            q
                        };
                        a - q_flr * b
                    }
                };
                if out.abs() >= 10_i128.pow(28) {
                    None
                } else {
                    Some(out)
                }
            }
        }
    }

    fn render(&self, parent_prec: u8, is_right_child: bool, compact_ws: bool) -> String {
        let sp = if compact_ws { "" } else { " " };
        match self {
            Self::Int(v) => {
                if *v < 0 && parent_prec > 0 {
                    format!("({v})")
                } else {
                    v.to_string()
                }
            }
            Self::QuarterDec(ip, oct) => {
                let frac_val = oct * 125;
                let frac_str = format!("{frac_val:03}");
                let trimmed = frac_str.trim_end_matches('0');
                let core = if *ip < 0 {
                    format!("-{}.{trimmed}", ip.abs())
                } else {
                    format!("{ip}.{trimmed}")
                };
                if *ip < 0 && parent_prec > 0 {
                    format!("({core})")
                } else {
                    core
                }
            }
            Self::Neg(inner) => {
                let s = inner.render(3, false, compact_ws);
                if parent_prec > 0 {
                    format!("(-{s})")
                } else {
                    format!("-{s}")
                }
            }
            Self::Paren(inner) => format!("({})", inner.render(0, false, compact_ws)),
            Self::Bin(lhs, op, rhs) => {
                let (my_prec, sym) = match op {
                    ArithOp::Add => (1u8, "+"),
                    ArithOp::Sub => (1u8, "-"),
                    ArithOp::Mul => (2u8, "*"),
                    ArithOp::ExactDivPow2 => (2u8, "/"),
                    ArithOp::FloorDiv => (2u8, "//"),
                    ArithOp::Mod => (2u8, "%"),
                };
                let need_parens =
                    my_prec < parent_prec || (is_right_child && my_prec == parent_prec);
                let l_str = lhs.render(my_prec, false, compact_ws);
                let r_str = rhs.render(my_prec, true, compact_ws);
                let body = format!("{l_str}{sp}{sym}{sp}{r_str}");
                if need_parens {
                    format!("({body})")
                } else {
                    body
                }
            }
        }
    }
}

fn format_scaled_1e6_expected(raw: i128) -> String {
    if raw == 0 {
        return "0".to_string();
    }
    let neg = raw < 0;
    let mag = raw.unsigned_abs();
    let int_p = mag / (SCALE_1E6 as u128);
    let frac_p = mag % (SCALE_1E6 as u128);
    let sign_s = if neg { "-" } else { "" };
    if frac_p == 0 {
        format!("{sign_s}{int_p}")
    } else {
        let f6 = format!("{frac_p:06}");
        let trimmed = f6.trim_end_matches('0');
        format!("{sign_s}{int_p}.{trimmed}")
    }
}

fn arb_arith_ast() -> impl Strategy<Value = ArithAst> {
    let leaf = prop_oneof![
        4 => (-5_000i64..=5_000i64).prop_map(ArithAst::Int),
        2 => (0i64..=999_999i64).prop_map(ArithAst::Int),
        2 => (-200i64..=200i64, 1i64..=7i64).prop_map(|(ip, oct)| ArithAst::QuarterDec(ip, oct)),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            2 => inner.clone().prop_map(|x| ArithAst::Paren(Box::new(x))),
            1 => inner.clone().prop_map(|x| ArithAst::Neg(Box::new(x))),
            4 => (inner.clone(), inner.clone()).prop_map(|(a, b)| ArithAst::Bin(Box::new(a), ArithOp::Add, Box::new(b))),
            4 => (inner.clone(), inner.clone()).prop_map(|(a, b)| ArithAst::Bin(Box::new(a), ArithOp::Sub, Box::new(b))),
            3 => (inner.clone(), (-50i64..=50i64)).prop_map(|(a, k)| ArithAst::Bin(Box::new(a), ArithOp::Mul, Box::new(ArithAst::Int(k * 8)))),
            2 => (inner.clone(), prop::sample::select(vec![1i64, 2, 4, 8, -2, -4])).prop_map(|(a, d)| ArithAst::Bin(Box::new(a), ArithOp::ExactDivPow2, Box::new(ArithAst::Int(d)))),
            2 => (inner.clone(), prop::sample::select(vec![2i64, 3, 5, 7, 10, -3])).prop_map(|(a, d)| ArithAst::Bin(Box::new(a), ArithOp::FloorDiv, Box::new(ArithAst::Int(d)))),
            2 => (inner, prop::sample::select(vec![2i64, 3, 5, 7, 10])).prop_map(|(a, d)| ArithAst::Bin(Box::new(a), ArithOp::Mod, Box::new(ArithAst::Int(d)))),
        ]
    }).prop_filter("expression must contain at least one operator", |ast| ast.contains_operator())
}

fn arb_prose_decoy() -> impl Strategy<Value = &'static str> {
    prop::sample::select(vec![
        "",
        "Step 1. ",
        "Item 3. Total: ",
        "1) ",
        "2) Compute value: ",
        "Note v1.2 = draft. Result: ",
        "Where x_1 = 5 and utf-8 = ok: ",
    ])
}

// ── 2. Independent Boolean AST & Oracle ──────────────────────────────────────

#[derive(Debug, Clone)]
enum BoolAst {
    Lit(bool),
    Not(Box<BoolAst>),
    Paren(Box<BoolAst>),
    And(Box<BoolAst>, Box<BoolAst>),
    Or(Box<BoolAst>, Box<BoolAst>),
}

impl BoolAst {
    fn eval(&self) -> bool {
        match self {
            Self::Lit(b) => *b,
            Self::Not(x) => !x.eval(),
            Self::Paren(x) => x.eval(),
            Self::And(a, b) => a.eval() && b.eval(),
            Self::Or(a, b) => a.eval() || b.eval(),
        }
    }

    fn render(&self, parent_prec: u8) -> String {
        match self {
            Self::Lit(true) => "True".to_string(),
            Self::Lit(false) => "False".to_string(),
            Self::Not(x) => {
                let s = format!("not {}", x.render(3));
                if parent_prec > 3 {
                    format!("({s})")
                } else {
                    s
                }
            }
            Self::Paren(x) => format!("({})", x.render(0)),
            Self::And(a, b) => {
                let s = format!("{} and {}", a.render(2), b.render(3));
                if parent_prec > 2 {
                    format!("({s})")
                } else {
                    s
                }
            }
            Self::Or(a, b) => {
                let s = format!("{} or {}", a.render(1), b.render(2));
                if parent_prec > 1 {
                    format!("({s})")
                } else {
                    s
                }
            }
        }
    }
}

fn arb_bool_ast() -> impl Strategy<Value = BoolAst> {
    any::<bool>().prop_map(BoolAst::Lit).prop_recursive(3, 14, 2, |inner| {
        prop_oneof![
            2 => inner.clone().prop_map(|x| BoolAst::Not(Box::new(x))),
            2 => inner.clone().prop_map(|x| BoolAst::Paren(Box::new(x))),
            3 => (inner.clone(), inner.clone()).prop_map(|(a, b)| BoolAst::And(Box::new(a), Box::new(b))),
            3 => (inner.clone(), inner).prop_map(|(a, b)| BoolAst::Or(Box::new(a), Box::new(b))),
        ]
    })
}

// ── 3. Independent Dyck & IFEval Reference Oracles ───────────────────────────

fn eval_dyck_reference(s: &str) -> (bool, Option<String>) {
    let mut st = Vec::new();
    for ch in s.chars() {
        match ch {
            '(' => st.push(')'),
            '[' => st.push(']'),
            '{' => st.push('}'),
            ')' | ']' | '}' => {
                if st.pop() != Some(ch) {
                    return (false, None);
                }
            }
            ' ' => {}
            _ => return (false, None),
        }
    }
    let is_balanced = st.is_empty();
    let closing: String = st.into_iter().rev().collect();
    (is_balanced, Some(closing))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RefMealySummary {
    words: i32,
    sentences: i32,
    paragraphs: i32,
    bullets: i32,
    commas: i32,
    quotes: i32,
    postscripts: i32,
    forbidden: i32,
    stops: i32,
    kw_counts: Vec<i32>,
}

fn eval_ifeval_reference(
    body_without_stop: &str,
    has_stop: bool,
    keywords: &[String],
    case_insensitive: bool,
    forbidden_bytes: &[u8],
) -> RefMealySummary {
    let bytes = body_without_stop.as_bytes();
    let mut words = 0i32;
    let mut sentences = 0i32;
    let mut paragraphs = 0i32;
    let mut bullets = 0i32;
    let mut commas = 0i32;
    let mut quotes = 0i32;
    let mut postscripts = 0i32;
    let mut forbidden = 0i32;

    let mut para_open = false;
    let mut in_word = false;
    let mut sent_phase = 0u8;
    let mut line_phase = 1u8;
    let mut star_run = 0u8;

    let is_w = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;

    for &b in bytes {
        if forbidden_bytes.contains(&b) {
            forbidden += 1;
        }
        if b == b',' {
            commas += 1;
        }
        if b == b'"' {
            quotes += 1;
        }
        if sent_phase == 2 || sent_phase == 3 {
            if sent_phase == 3 && b.is_ascii_digit() {
                sent_phase = 1;
                in_word = true;
            } else if matches!(b, b'.' | b'!' | b'?') {
                sent_phase = 2;
            } else if is_w(b) {
                sent_phase = 1;
                in_word = true;
            } else if matches!(
                b,
                b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b')' | b']' | b'}'
            ) {
                sentences += 1;
                sent_phase = 0;
                in_word = false;
            } else {
                sent_phase = 1;
                in_word = false;
            }
        }
        if b == b'\r' {
            in_word = false;
            star_run = 0;
            continue;
        }
        if b == b'\n' {
            if line_phase == 1 {
                para_open = false;
            }
            line_phase = 1;
            in_word = false;
            star_run = 0;
            continue;
        }
        if matches!(b, b' ' | b'\t') {
            if line_phase == 2 || line_phase == 3 {
                bullets += 1;
                if !para_open {
                    para_open = true;
                    paragraphs += 1;
                }
                line_phase = 0;
            } else if line_phase != 1 {
                line_phase = 0;
            }
            in_word = false;
            star_run = 0;
            continue;
        }
        if b == b'*' {
            in_word = false;
            if star_run >= 2 {
                para_open = false;
                star_run = 2;
                line_phase = 0;
            } else {
                star_run += 1;
                line_phase = if line_phase == 1 && star_run == 1 {
                    3
                } else {
                    0
                };
            }
            continue;
        }
        star_run = 0;
        if line_phase == 1 && b == b'-' {
            line_phase = 2;
            in_word = false;
            continue;
        }
        if !para_open {
            para_open = true;
            paragraphs += 1;
        }
        match (line_phase, b) {
            (1, b'P') => line_phase = 4,
            (4, b'.') => line_phase = 5,
            (4, b'S') | (5, b'S') => line_phase = 6,
            (6, b'.' | b':') => {
                postscripts += 1;
                line_phase = 0;
            }
            _ => line_phase = 0,
        }
        if is_w(b) {
            if !in_word {
                words += 1;
                in_word = true;
            }
            if sent_phase == 0 {
                sent_phase = 1;
            }
        } else {
            let pw = in_word;
            in_word = false;
            if matches!(b, b'!' | b'?') && sent_phase == 1 {
                sent_phase = 2;
            } else if b == b'.' && sent_phase == 1 {
                sent_phase = if pw { 3 } else { 2 };
            }
        }
    }
    if has_stop && (sent_phase == 2 || sent_phase == 3) {
        sentences += 1;
    }

    let hay: Vec<u8> = if case_insensitive {
        bytes.iter().map(u8::to_ascii_lowercase).collect()
    } else {
        bytes.to_vec()
    };
    let mut kw_counts = Vec::with_capacity(keywords.len().max(1));
    if keywords.is_empty() {
        kw_counts.push(0);
    } else {
        for kw in keywords {
            let needle: Vec<u8> = if case_insensitive {
                kw.bytes().map(|c| c.to_ascii_lowercase()).collect()
            } else {
                kw.as_bytes().to_vec()
            };
            let mut hits = 0i32;
            if !needle.is_empty() && hay.len() >= needle.len() {
                for start in 0..=hay.len() - needle.len() {
                    if hay[start..start + needle.len()] == needle[..] {
                        hits += 1;
                    }
                }
            }
            kw_counts.push(hits);
        }
    }

    RefMealySummary {
        words,
        sentences,
        paragraphs,
        bullets,
        commas,
        quotes,
        postscripts,
        forbidden,
        stops: i32::from(has_stop),
        kw_counts,
    }
}

// ── 4. Deterministic Edge-Case & Budget Unit Tests ───────────────────────────

#[test]
fn canonical_precedence_chained_steps_decimals_24digit_bigints_and_decoys() {
    let bundles = three_bundles(&TensorVmConfig::default());
    for (name, bundle) in &bundles {
        assert!(
            bundle.manifest.core_vm_tables_bytes < 1_000_000
                && bundle.manifest.total_safetensors_bytes < 1_000_000,
            "{name}: bundle exceeded 1 MB ({} bytes)",
            bundle.manifest.total_safetensors_bytes
        );

        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);

        // 1. Nested precedence + chained inline `=` steps from prompt specification:
        let (_, spans) = vm
            .run_lane0_autoregressive_chunks(&["289 * (86 + 14) =", " - 7 ="])
            .expect("chained eval");
        assert_eq!(spans.len(), 2, "{name}");
        assert_eq!(bundle.lexer.decode_tokens(&spans[0]), " 28900", "{name}");
        assert_eq!(bundle.lexer.decode_tokens(&spans[1]), " 28893", "{name}");

        // 2. `.0`-safe decimals (`12.5 * 4 = 50`, `7.25 + 0.75 = 8`, `7.075 + 0.000125 = 7.075125`):
        vm.reset();
        let (_, dec_spans) = vm
            .run_lane0_autoregressive_chunks(&[
                "Step 1. 12.5 * 4 =",
                ". Next: 7.25 + 0.75 =",
                ". Frac: 7.075 + 0.000125 =",
            ])
            .expect("decimal eval");
        assert_eq!(dec_spans.len(), 3, "{name}");
        assert_eq!(bundle.lexer.decode_tokens(&dec_spans[0]), " 50", "{name}");
        assert_eq!(bundle.lexer.decode_tokens(&dec_spans[1]), " 8", "{name}");
        assert_eq!(
            bundle.lexer.decode_tokens(&dec_spans[2]),
            " 7.075125",
            "{name}"
        );

        // 3. True 24-digit (`> u64::MAX`) multi-limb Base-1000 addition & multiplication:
        vm.reset();
        let (_, big_spans) = vm
            .run_lane0_autoregressive_chunks(&[
                "123456789012345678901234 + 876543210987654321098765 =",
                "\n999999999999 * 999999999999 =",
            ])
            .expect("24-digit eval");
        assert_eq!(
            bundle.lexer.decode_tokens(&big_spans[0]),
            " 999999999999999999999999",
            "{name}"
        );
        assert_eq!(
            bundle.lexer.decode_tokens(&big_spans[1]),
            " 999999999998000000000001",
            "{name}"
        );

        // 4. Sentence-period decoys & idle `0.0` residual/logit writes:
        vm.reset();
        let norm_w = vec![1.25_f32; 16];
        let lm_head = vec![0.5_f32; bundle.lexer.vocab_size * 16];
        for decoy_tok in bundle
            .lexer
            .encode_text_greedy("Step 1. Item 3. Where x_1 = 5 and v2.0 = ok.")
            .expect("encode decoy")
        {
            let step = vm.step_batch(&[decoy_tok]).expect("step decoy");
            assert!(!step.emit_active[0], "{name}: unexpected emit on decoy");
            let rw = vm
                .compute_residual_writes(&step, &norm_w, &lm_head, 16)
                .expect("res write");
            let lw = vm.compute_emit_logit_writes(&step);
            assert!(
                rw[0].iter().all(|&x| x == 0.0 && !x.is_sign_negative()),
                "{name}: non-zero idle residual write"
            );
            assert!(
                lw[0].iter().all(|&x| x == 0.0 && !x.is_sign_negative()),
                "{name}: non-zero idle logit write"
            );
        }
    }
}

#[test]
fn hf_tokenizer_json_64k_vocab_compiles_under_200ms() {
    let mut vocab_entries = String::with_capacity(1_400_000);
    vocab_entries.push_str("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    let mut id = 0u32;
    for b in 33u8..=126u8 {
        if b == b'"' || b == b'\\' {
            continue;
        }
        if id > 0 {
            vocab_entries.push(',');
        }
        vocab_entries.push_str(&format!("\"{}\":{id}", b as char));
        id += 1;
    }
    vocab_entries.push_str(&format!(
        ",\"\\u0120\":{id},\"\\u010a\":{},\"\\\"\":{},\"\\\\\":{}",
        id + 1,
        id + 2,
        id + 3
    ));
    id += 4;
    while id < 65_530 {
        vocab_entries.push_str(&format!(",\"\\u0120tok_{id}\":{id}"));
        id += 1;
    }
    vocab_entries.push_str(
        "}},\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[\
        {\"id\":65530,\"content\":\"<|endoftext|>\",\"special\":true},\
        {\"id\":65531,\"content\":\"<|im_start|>\",\"special\":true},\
        {\"id\":65532,\"content\":\"<|im_end|>\",\"special\":true}]}",
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, vocab_entries).expect("write tokenizer.json");

    let t0 = Instant::now();
    let lex_only = compile_bpe_chunk_lexer_from_tokenizer_json(&tok_path, &[])
        .expect("compile 65k HF lexer");
    let lex_elapsed = t0.elapsed();
    // Strict `< 0.20s` budget in release (`~0.015s`), relaxed to `< 0.30s` under unoptimized `-O0` debug + parallel test load.
    let budget = if cfg!(debug_assertions) { 0.30 } else { 0.20 };
    assert!(
        lex_elapsed.as_secs_f64() < budget,
        "65k HF lexer compilation took {:.3}s (exceeded {budget:.2}s budget)",
        lex_elapsed.as_secs_f64()
    );
    assert_eq!(lex_only.vocab_size, 65_533);

    let bundle = compile_tensor_vm_from_tokenizer_json(&tok_path, TensorVmConfig::default())
        .expect("compile 65k HF bundle");
    assert_eq!(bundle.lexer.vocab_size, 65_533);
    assert!(bundle.manifest.core_vm_tables_bytes < 1_000_000);

    // Roundtrip save & SHA-256 verified reload:
    let bdir = tmp.path().join("bundle");
    bundle.save_to_dir(&bdir).expect("save bundle");
    let reloaded = TensorVmBundle::load_from_dir(&bdir).expect("reload bundle");
    assert_eq!(reloaded.manifest, bundle.manifest);
    assert_eq!(reloaded.lexer.lexer_table, bundle.lexer.lexer_table);
}

// ── 5. Property Suites (`>= 2,400` Total Randomized Executions Across 3 Tokenizers) ──

use std::sync::OnceLock;

fn cached_arith_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| three_bundles(&TensorVmConfig::default()))
}

fn cached_bool_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| {
        three_bundles(&TensorVmConfig {
            mode: VmMode::Boolean,
            ..TensorVmConfig::default()
        })
    })
}

fn cached_dyck_close_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| {
        three_bundles(&TensorVmConfig {
            mode: VmMode::Dyck,
            dyck_output: DyckOutputKind::CompleteClosing,
            ..TensorVmConfig::default()
        })
    })
}

fn cached_dyck_valid_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| {
        three_bundles(&TensorVmConfig {
            mode: VmMode::Dyck,
            dyck_output: DyckOutputKind::ValidInvalid,
            ..TensorVmConfig::default()
        })
    })
}

fn cached_sort_bundles(comma_out: bool) -> &'static [(&'static str, TensorVmBundle); 3] {
    static B_SPACE: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    static B_COMMA: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    if comma_out {
        B_COMMA.get_or_init(|| {
            three_bundles(&TensorVmConfig {
                mode: VmMode::SequenceSort,
                sort_separator: SortSeparator::CommaSpace,
                ..TensorVmConfig::default()
            })
        })
    } else {
        B_SPACE.get_or_init(|| {
            three_bundles(&TensorVmConfig {
                mode: VmMode::SequenceSort,
                sort_separator: SortSeparator::Space,
                ..TensorVmConfig::default()
            })
        })
    }
}

fn cached_ifeval_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| {
        three_bundles(&TensorVmConfig {
            mealy: MealyAutomatonSpec {
                keywords: vec![
                    "strawberry".to_string(),
                    "quantum".to_string(),
                    "ana".to_string(),
                ],
                keywords_case_insensitive: true,
                forbidden_bytes: vec![b';'],
            },
            constraints: ConstraintSpec {
                ban_commas: true,
                ban_forbidden_chars: true,
                require_closed_quotes_on_stop: true,
                require_postscript_before_stop: false,
                min_words_before_stop: Some(4),
                max_words: Some(18),
                min_sentences_before_stop: Some(1),
                min_keyword_counts_before_stop: vec![1, 0, 0],
            },
            ..TensorVmConfig::default()
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(800))]

    #[test]
    fn prop_arithmetic_nested_decimals_chained_and_decoys_across_3_tokenizers(
        decoy in arb_prose_decoy(),
        expr1 in arb_arith_ast(),
        chain_op in prop::sample::select(vec![ArithOp::Add, ArithOp::Sub, ArithOp::Mul]),
        chain_rhs in -200i64..=200i64,
        compact_ws in any::<bool>(),
        use_trailing_eq_space in any::<bool>(),
    ) {
        let Some(v1) = expr1.eval_scaled_1e6() else {
            return Ok(());
        };
        let b_scaled = i128::from(chain_rhs) * SCALE_1E6;
        let v2_opt = match chain_op {
            ArithOp::Add => v1.checked_add(b_scaled),
            ArithOp::Sub => v1.checked_sub(b_scaled),
            ArithOp::Mul => v1.checked_mul(b_scaled).map(|p| p / SCALE_1E6),
            _ => None,
        };
        let Some(v2) = v2_opt.filter(|v| v.abs() < 10_i128.pow(24)) else {
            return Ok(());
        };

        let eq_str = if use_trailing_eq_space { "=" } else { " =" };
        let c1 = format!("{decoy}{}{eq_str}", expr1.render(0, false, compact_ws));
        let op_sym = match chain_op {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            _ => "*",
        };
        let c2 = format!(" {op_sym} {chain_rhs}{eq_str}");
        let exp1 = format!(" {}", format_scaled_1e6_expected(v1));
        let exp2 = format!(" {}", format_scaled_1e6_expected(v2));

        for (tname, bundle) in cached_arith_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[&c1, &c2])
                .expect("run arith");
            prop_assert_eq!(spans.len(), 2, "tokenizer={} c1={:?} c2={:?}", tname, c1, c2);
            let got1 = bundle.lexer.decode_tokens(&spans[0]);
            let got2 = bundle.lexer.decode_tokens(&spans[1]);
            prop_assert_eq!(&got1, &exp1, "tokenizer={} c1={:?}", tname, c1);
            prop_assert_eq!(&got2, &exp2, "tokenizer={} c1={:?} c2={:?}", tname, c1, c2);
            prop_assert!(!got1.ends_with(".0"), "emitted .0 in {:?}", got1);
            prop_assert!(!got2.ends_with(".0"), "emitted .0 in {:?}", got2);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn prop_boolean_formulas_and_subword_splits_across_3_tokenizers(
        prefix in prop::sample::select(vec!["", "Q: ", "Evaluate: "]),
        expr in arb_bool_ast(),
        chain_and in any::<bool>(),
        chain_lit in any::<bool>(),
    ) {
        let v1 = expr.eval();
        let v2 = if chain_and { v1 && chain_lit } else { v1 || chain_lit };
        let c1 = format!("{prefix}{} =", expr.render(0));
        let c2 = format!(
            " {} {} =",
            if chain_and { "and" } else { "or" },
            if chain_lit { "True" } else { "False" }
        );
        for (tname, bundle) in cached_bool_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[&c1, &c2])
                .expect("run bool");
            prop_assert_eq!(spans.len(), 2, "tokenizer={} c1={:?}", tname, c1);
            let exp1 = if v1 { " True" } else { " False" };
            let exp2 = if v2 { " True" } else { " False" };
            prop_assert_eq!(bundle.lexer.decode_tokens(&spans[0]), exp1, "tokenizer={}", tname);
            prop_assert_eq!(bundle.lexer.decode_tokens(&spans[1]), exp2, "tokenizer={}", tname);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(450))]

    #[test]
    fn prop_dyck_closing_and_validity_across_3_tokenizers(
        ops in prop::collection::vec(0u8..6u8, 1..=14),
        corrupt_close in prop::option::of(0u8..3u8),
    ) {
        let mut stack: Vec<char> = Vec::new();
        let mut s = String::new();
        for op in ops {
            match op {
                0 if stack.len() < 14 => { stack.push(')'); s.push('('); }
                1 if stack.len() < 14 => { stack.push(']'); s.push('['); }
                2 if stack.len() < 14 => { stack.push('}'); s.push('{'); }
                3..=5 => {
                    if let Some(c) = stack.pop() {
                        s.push(c);
                    } else {
                        stack.push(')');
                        s.push('(');
                    }
                }
                _ => {}
            }
        }
        if let Some(bad) = corrupt_close {
            let ch = [')', ']', '}'][bad as usize];
            s.push(ch);
        }
        let (is_balanced, closing_opt) = eval_dyck_reference(&s);
        let query = format!("{s} =");

        // 1. CompleteClosing mode:
        for (tname, bundle) in cached_dyck_close_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm.run_lane0_autoregressive_chunks(&[&query]).expect("dyck close");
            match &closing_opt {
                Some(cl) if !cl.is_empty() => {
                    prop_assert_eq!(spans.len(), 1, "t={} q={:?}", tname, query);
                    prop_assert_eq!(bundle.lexer.decode_tokens(&spans[0]), format!(" {cl}"));
                }
                _ => {
                    prop_assert!(spans.is_empty(), "t={} q={:?} unexpected {:?}", tname, query, spans);
                }
            }
        }

        // 2. ValidInvalid mode:
        for (tname, bundle) in cached_dyck_valid_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm.run_lane0_autoregressive_chunks(&[&query]).expect("dyck valid");
            prop_assert_eq!(spans.len(), 1, "t={} q={:?}", tname, query);
            let exp = if is_balanced { " valid" } else { " invalid" };
            prop_assert_eq!(bundle.lexer.decode_tokens(&spans[0]), exp);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(350))]

    #[test]
    fn prop_sequence_sort_odd_even_network_across_3_tokenizers(
        nums in prop::collection::vec(-9_999i64..=9_999i64, 1..=16),
        comma_in in any::<bool>(),
        comma_out in any::<bool>(),
        bracketed in any::<bool>(),
    ) {
        let in_sep = if comma_in { ", " } else { " " };
        let body = nums.iter().map(i64::to_string).collect::<Vec<_>>().join(in_sep);
        let query = if bracketed {
            format!("Sort: [{body}] =")
        } else {
            format!("{body} =")
        };
        let mut expected = nums.clone();
        expected.sort_unstable();
        let out_sep = if comma_out { ", " } else { " " };
        let exp_str = format!(
            " {}",
            expected.iter().map(i64::to_string).collect::<Vec<_>>().join(out_sep)
        );

        for (tname, bundle) in cached_sort_bundles(comma_out) {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm.run_lane0_autoregressive_chunks(&[&query]).expect("sort");
            prop_assert_eq!(spans.len(), 1, "t={} q={:?}", tname, query);
            prop_assert_eq!(bundle.lexer.decode_tokens(&spans[0]), exp_str.as_str());
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn prop_ifeval_mealy_counters_and_constraints_bpe_homomorphism(
        segments in prop::collection::vec(
            prop::sample::select(vec![
                "Hello world.",
                "Wait, quantum strawberry!",
                "The value is 12.5 today.",
                "\n- bullet one\n* bullet two\n",
                "\n\nNew paragraph after blank line.",
                "\n***\nDivider paragraph \"quoted text\" here.",
                "\nP.S. Final note!",
                " \"unclosed quote",
                " banana strawberry STRAWBERRY;",
            ]),
            1..=7
        ),
        stop_tok in prop::sample::select(vec!["", "<|im_end|>", "<|endoftext|>", "<|im_start|>"]),
    ) {
        let body = segments.join(" ");
        let full = format!("{body}{stop_tok}");
        let kws = vec!["strawberry".to_string(), "quantum".to_string(), "ana".to_string()];
        let expected = eval_ifeval_reference(&body, !stop_tok.is_empty(), &kws, true, b";");
        for (tname, bundle) in cached_ifeval_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let tids = bundle.lexer.encode_text_greedy(&full).expect("encode doc");
            let mut last_step: Option<TensorVmStepOutput> = None;
            for tid in tids {
                last_step = Some(vm.step_batch(&[tid]).expect("step mealy"));
            }
            let st = last_step.expect("non-empty");
            let c = st.counters[0];
            let got = RefMealySummary {
                words: c[CounterIndex::Words.idx()],
                sentences: c[CounterIndex::Sentences.idx()],
                paragraphs: c[CounterIndex::Paragraphs.idx()],
                bullets: c[CounterIndex::Bullets.idx()],
                commas: c[CounterIndex::Commas.idx()],
                quotes: c[CounterIndex::Quotes.idx()],
                postscripts: c[CounterIndex::Postscripts.idx()],
                forbidden: c[CounterIndex::ForbiddenChars.idx()],
                stops: c[CounterIndex::Stops.idx()],
                kw_counts: st.kw_counters[0].clone(),
            };
            prop_assert_eq!(&got, &expected, "BPE homomorphism mismatch on {} for {:?}", tname, full);

            // Verify comma & forbidden `;` tokens are strictly masked out (`false`):
            let comma_id = bundle.lexer.encode_text_greedy(",").unwrap()[0] as usize;
            let semi_id = bundle.lexer.encode_text_greedy(";").unwrap()[0] as usize;
            prop_assert!(!st.constraint_mask[0][comma_id], "{}: comma not masked", tname);
            prop_assert!(!st.constraint_mask[0][semi_id], "{}: semicolon not masked", tname);
        }
    }
}

// ── 6. Rust -> PyTorch Batched (`B = 8`) Parity Fixture Exporter ─────────────

#[derive(Serialize)]
struct ExportedStepRecord {
    input_token_ids: Vec<u32>,
    emit_active: Vec<bool>,
    emitted_tokens: Vec<i64>,
    layout_state: Vec<i32>,
    kw_state: Vec<i32>,
    counters: Vec<[i32; 9]>,
    kw_counters: Vec<Vec<i32>>,
    constraint_mask: Vec<Vec<bool>>,
    residual_writes: Vec<Vec<f32>>,
    emit_logit_writes: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct ExportedCaseManifest {
    case_name: String,
    bundle_subdir: String,
    batch_size: usize,
    hidden_dim: usize,
    norm_weight: Vec<f32>,
    lm_head_weight: Vec<f32>,
    steps: Vec<ExportedStepRecord>,
}

#[test]
fn export_parity_fixtures_when_env_set() {
    let Ok(raw_dir) = std::env::var("PORTIA_EXPORT_TENSOR_VM_PARITY_DIR") else {
        return;
    };
    let root = PathBuf::from(raw_dir);
    std::fs::create_dir_all(&root).expect("create parity export root");

    let hidden_dim = 16usize;
    let batch_size = 8usize;

    let configs: Vec<(&str, TensorVmConfig, [&str; 8])> = vec![
        (
            "arith_exact",
            TensorVmConfig {
                mode: VmMode::Arithmetic,
                division_mode: DivisionMode::ExactDecimal,
                norm_kind: NormWeightKind::Direct,
                mealy: MealyAutomatonSpec {
                    keywords: vec!["strawberry".to_string(), "total".to_string()],
                    keywords_case_insensitive: true,
                    forbidden_bytes: vec![b';'],
                },
                constraints: ConstraintSpec {
                    ban_commas: true,
                    ban_forbidden_chars: true,
                    require_closed_quotes_on_stop: true,
                    require_postscript_before_stop: false,
                    min_words_before_stop: Some(3),
                    max_words: Some(14),
                    min_sentences_before_stop: Some(1),
                    min_keyword_counts_before_stop: vec![0, 1],
                },
                ..TensorVmConfig::default()
            },
            [
                "Item 3. Total: (289 * (86 + 14)) = 28900 - 7 = 28893.<|im_end|>",
                "Step 1. Total: 12.5 * 4 = 50 + 7.25 + 0.75 = 58.<|endoftext|>",
                "1) Total: -15 // 4 = -4 * -3 = 12 % 5 = 2.<|im_start|>",
                "Total: 999999999999 * 999999999999 = 999999999998000000000001.",
                "Where x_1 = 5 and v2.0 = ok, strawberry total: 10 / 8 = 1.25.",
                "Div zero guard: 12 / 0 = 99. Valid: -(86 + 14) / 4 = -25.",
                "\"Unclosed quote total: 7.075 + 0.000125 = 7.075125",
                "Para 1.\n***\n- bullet\nP.S. Total: 2026 + 4 = 2030.<|im_end|>",
            ],
        ),
        (
            "boolean_qwen35_norm",
            TensorVmConfig {
                mode: VmMode::Boolean,
                norm_kind: NormWeightKind::OnePlusOffset,
                ..TensorVmConfig::default()
            },
            [
                "Q: True and not (False or True) = False or True = True",
                "not not (True or False) and not False = True",
                "False or False or (True and not False) = True",
                "Evaluate: not True = False and True = False",
                "True =",
                "False =",
                "Decoy words before: (False or True) and (not False) = True",
                "not (not (False and True) and True) = False",
            ],
        ),
        (
            "dyck_closing",
            TensorVmConfig {
                mode: VmMode::Dyck,
                dyck_output: DyckOutputKind::CompleteClosing,
                ..TensorVmConfig::default()
            },
            [
                "([{ =",
                "(([{}]) =",
                "([{}]) =",
                "([)] =",
                "{[() =",
                "(( =",
                "Input: [{( =",
                ")([] =",
            ],
        ),
        (
            "dyck_valid",
            TensorVmConfig {
                mode: VmMode::Dyck,
                dyck_output: DyckOutputKind::ValidInvalid,
                ..TensorVmConfig::default()
            },
            [
                "([{}]) =",
                "([{ =",
                "([)] =",
                "{}()[] =",
                "()) =",
                "((([]))) =",
                "[{}] =",
                "{[} =",
            ],
        ),
        (
            "sort_comma",
            TensorVmConfig {
                mode: VmMode::SequenceSort,
                sort_separator: SortSeparator::CommaSpace,
                ..TensorVmConfig::default()
            },
            [
                "Sort: [42, 7, -3, 19, 7, 0] =",
                "100 -50 0 25 -50 1 =",
                "[9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2] =",
                "2026, -2026, 0 =",
                "5 =",
                "Decoy: 12, 4, 8 =",
                "-1 -2 -3 -4 =",
                "999, 100, 10, 1 =",
            ],
        ),
    ];

    let mut all_cases = Vec::new();
    for (cfg_label, cfg, lane_texts) in &configs {
        for (tok_label, bundle) in three_bundles(cfg) {
            let case_name = format!("{cfg_label}__{tok_label}");
            let bdir = root.join(&case_name);
            bundle.save_to_dir(&bdir).expect("save parity bundle");

            let v = bundle.lexer.vocab_size;
            let norm_weight: Vec<f32> = (0..hidden_dim)
                .map(|j| 0.35_f32 + 0.07_f32 * (j as f32))
                .collect();
            let lm_head_weight: Vec<f32> = (0..v * hidden_dim)
                .map(|idx| (((idx * 37 + 11) % 97) as f32 - 48.0_f32) * 0.05_f32)
                .collect();

            let mut lane_streams: Vec<Vec<u32>> = lane_texts
                .iter()
                .map(|txt| bundle.lexer.encode_text_greedy(txt).expect("encode lane"))
                .collect();
            let max_t = lane_streams.iter().map(Vec::len).max().unwrap_or(1);
            let pad_id = bundle.lexer.encode_text_greedy(" ").unwrap()[0];
            for s in &mut lane_streams {
                while s.len() < max_t {
                    s.push(pad_id);
                }
            }

            let mut vm = ReferenceTensorVm::new(bundle, batch_size);
            let mut steps = Vec::with_capacity(max_t);
            for t in 0..max_t {
                let in_ids: Vec<u32> = lane_streams.iter().map(|s| s[t]).collect();
                let st = vm.step_batch(&in_ids).expect("step batch");
                let rw = vm
                    .compute_residual_writes(&st, &norm_weight, &lm_head_weight, hidden_dim)
                    .expect("res writes");
                let lw = vm.compute_emit_logit_writes(&st);
                steps.push(ExportedStepRecord {
                    input_token_ids: in_ids,
                    emit_active: st.emit_active,
                    emitted_tokens: st.emitted_tokens,
                    layout_state: st.layout_state,
                    kw_state: st.kw_state,
                    counters: st.counters,
                    kw_counters: st.kw_counters,
                    constraint_mask: st.constraint_mask,
                    residual_writes: rw,
                    emit_logit_writes: lw,
                });
            }

            all_cases.push(ExportedCaseManifest {
                case_name: case_name.clone(),
                bundle_subdir: case_name,
                batch_size,
                hidden_dim,
                norm_weight,
                lm_head_weight,
                steps,
            });
        }
    }

    let index_json = serde_json::to_vec_pretty(&all_cases).expect("serialize parity cases");
    std::fs::write(root.join("parity_cases.json"), index_json).expect("write parity_cases.json");
}
