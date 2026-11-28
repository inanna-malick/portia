//! Model-Based Property-Testing & Multi-Tokenizer Differential Suite for `portia_tensor_vm`.
//!
//! Exercises `>= 2,400` randomized cases across `Qwen`-style single-digit, `Falcon`-style space-glued,
//! and `Phi/SmolLM`-style `1..4`-digit BPE tokenizers against independent reference evaluators:
//! 1. Nested arithmetic (`+`, `-`, `*`, exact/floor `/`, `//`, `%`), terminating decimals (`.0`-safe!),
//!    `24`-digit multi-limb `Base-1000` integers, chained `=` steps, and sentence-period decoys.
//! 2. `BBH` Boolean formulas (including subword-split `" Tr" + "ue"` / `" Fa" + "lse"`), Dyck bracket
//!    stacks (`CompleteClosing` & `ValidInvalid`), and `SequenceSort` odd-even networks.
//! 3. `IFEval` synchronous Mealy counters & state-exact constraint masks verified for exact
//!    BPE-chunk homomorphism (`Qwen == Falcon == Phi == byte reference`) and `< 0.2s` / `< 1 MB` budgets.

#[path = "suite/arithmetic.rs"]
mod arithmetic;
#[path = "suite/counters.rs"]
mod counters;
#[path = "suite/prompt_latch.rs"]
mod prompt_latch;
#[path = "suite/symbolic.rs"]
mod symbolic;

use portia_tensor_vm::{
    build_falcon_space_glued_vocab, build_phi_multidigit_vocab, build_qwen_single_digit_vocab,
    compile_tensor_vm_bundle, ConstraintSpec, CounterIndex, DivisionMode, DyckOutputKind,
    MealyAutomatonSpec, NormWeightKind, ReferenceTensorVm, SortSeparator, TensorVmBundle,
    TensorVmConfig, TensorVmStepOutput, VmMode, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER,
    LATCH_BAN_COMMAS, LATCH_JSON_FORMAT, LATCH_POSTSCRIPT_PPS, LATCH_REQUIRE_POSTSCRIPT,
    LATCH_STAR_PARAGRAPHS, LATCH_TITLE_DOUBLE_ANGLE, LATCH_TWO_RESPONSES,
    LATCH_WRAP_DOUBLE_QUOTES, NUM_LAYOUT_COUNTERS,
};
use proptest::prelude::*;
use serde::Serialize;
use std::path::PathBuf;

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

    // 5. UTF-8 `×`, `÷` (both contiguous and Qwen3 ByteLevel split `[0x20, 0xC3]` + `[0xB7]`), `−`, `€`,
    //    thousands commas (`1,000 * 4 = 4000`), `$` currency, algebraic guards (`2x - 10 =`), and `2 / 3 * 30 = 20`:
    let mut utf8_vocab = build_qwen_single_digit_vocab();
    let extra_pieces: &[&[u8]] = &[
        "×".as_bytes(),
        " ×".as_bytes(),
        "÷".as_bytes(),
        b" \xC3",
        b"\xB7",
        "−".as_bytes(),
        " −".as_bytes(),
        "€".as_bytes(),
        " €".as_bytes(),
        "店".as_bytes(),
        b"\xE5\xBA",
        b"\x97",
    ];
    for piece in extra_pieces {
        let tid = utf8_vocab.len() as u32;
        utf8_vocab.push(portia_tensor_vm::VocabTokenEntry {
            token_id: tid,
            piece_bytes: piece.to_vec(),
            is_special: false,
            is_stop: false,
        });
    }
    let utf8_bundle =
        compile_tensor_vm_bundle(&utf8_vocab, TensorVmConfig::default()).expect("utf8 bundle");
    let mut uvm = ReferenceTensorVm::new(utf8_bundle.clone(), 1);
    let (_, uspans) = uvm
        .run_lane0_autoregressive_chunks(&[
            "2x - 10 = 20, $50 - 20 =",
            ". Next: 1,000 * 4 =",
            ". UTF8: 12 × 3 =",
            ". Split div: 15 ÷ 3 =",
            ". Minus: €50 − €20 =",
            ". Rat: 2 / 3 * 30 =",
            ". CJK safe: 12 店 3 = 99, 10 / 3 =",
        ])
        .expect("utf8 gsm run");
    let decoded_uspans: Vec<String> = uspans
        .iter()
        .map(|s| utf8_bundle.lexer.decode_tokens(s))
        .collect();
    assert_eq!(
        decoded_uspans,
        vec![" 30", " 4000", " 36", " 5", " 30", " 20", " 3.333333"]
    );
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

fn cached_dyck_spaced_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| {
        three_bundles(&TensorVmConfig {
            mode: VmMode::Dyck,
            dyck_output: DyckOutputKind::CompleteClosingSpaced,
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

// ── 6. Rust -> PyTorch Batched (`B = 8`) Parity Fixture Exporter ─────────────

#[derive(Serialize)]
struct ExportedStepRecord {
    input_token_ids: Vec<u32>,
    emit_active: Vec<bool>,
    emitted_tokens: Vec<i64>,
    layout_state: Vec<i32>,
    kw_state: Vec<i32>,
    counters: Vec<[i32; NUM_LAYOUT_COUNTERS]>,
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
                "Para 1.\n***\n- bullet\nP.S. Total: 100 + 20% = 120. 80 * 25% = 20.<|im_end|>",
            ],
        ),
        (
            "arith_gsm_hard_v3",
            TensorVmConfig {
                mode: VmMode::Arithmetic,
                division_mode: DivisionMode::ExactDecimal,
                norm_kind: NormWeightKind::Direct,
                ..TensorVmConfig::default()
            },
            [
                "Total raspberries: 6 x 7077300 + 67 = 42463867.",
                "Lemons: $1.5 x 2256855 = 3385282.5 each year.",
                "Rate: $1616598 / 40 hours = 40414.95 per hour.",
                "Feed: 6887508 cups of feed / 20 chickens = 344375.4 cups.",
                "Gumballs: 4x + 22 = 90. Known: 4(9913180) + 22 = 39652742.",
                "Eggs: 2 x (6134941 - 3) = 12269876 + 9 = 12269885.",
                "Split: $1422094 / 3 = 474031.333333.\n#### 474031.333333",
                "Alice has 5 apples and Bob has 15 hours - 8 hours = 7 hours.",
            ],
        ),
        (
            "arith_gsm_hard_v3_1",
            TensorVmConfig {
                mode: VmMode::Arithmetic,
                division_mode: DivisionMode::ExactDecimal,
                norm_kind: NormWeightKind::Direct,
                ..TensorVmConfig::default()
            },
            [
                "40% of 809341 castles is 0.4 x 809341 = 323736.4.",
                "With a 20% discount, cost is 1250847 * 0.8 = 1000677.6\n",
                "30% of the trees die so he has 0.7*50743990 = 35520793.",
                "12 cars * $1575034/car = 18900408. Decoy: $18/bag = $18. 12/y + 4 = 16.",
                "$7013802/pill * 30 pills = 210414060, Next: 7 + 8 = 15. So 2A + 8 = 10.",
                "$100,000 x 20% x 20 years = 400000. 97995240 students * 50% boys = 48997620.",
                "Area: 82701ft x 82701ft = 6839455401. Decoy: 3600km / 6000km * 100% = 60%.",
                "3.5 pounds of insects per week * 7626869 ducks = 26694041.5.",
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
                "([<{ =",
                "(([<{}]) =",
                "([<{}>]) =",
                "([)] =",
                "{[<() =",
                "<< =",
                "Input: [<{ =",
                ")(<] =",
            ],
        ),
        (
            "dyck_spaced",
            TensorVmConfig {
                mode: VmMode::Dyck,
                dyck_output: DyckOutputKind::CompleteClosingSpaced,
                ..TensorVmConfig::default()
            },
            [
                "[ < ( { =",
                "[ < ( { } ) =",
                "< [ > ] =",
                "{ < ( = ",
                "([<{}>]) =",
                "< < < =",
                "Input: ( [ < =",
                "> ( [ =",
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

#[test]
fn export_ifeval_latch_parity_fixtures_when_env_set() {
    let Ok(raw_dir) = std::env::var("PORTIA_EXPORT_IFEVAL_LATCH_PARITY_DIR") else {
        return;
    };
    let root = PathBuf::from(raw_dir);
    std::fs::create_dir_all(&root).expect("create ifeval parity export root");

    let hidden_dim = 16usize;
    let batch_size = 8usize;

    let lane_texts: [&str; 8] = [
        // Lane 0: Silent prompt (with arithmetic `=` decoy inside both prompt & answer -> must stay 100% silent!):
        "<|im_start|>user\nExplain why 289 * (86 + 14) = 28900 in a stone tower.<|im_end|>\n<|im_start|>assistant\nBecause 2 + 2 = 4, and 10 * 5 = 50.<|im_end|>",
        // Lane 1: `no_comma` + `lowercase_english` + `postscript` + stray `<|im_start|>` mid-generation:
        "<|im_start|>user\nDo not use commas, write in all lowercase, and include a postscript.<|im_end|>\n<|im_start|>assistant\nhello world.<|im_start|>\np.s. final note.<|im_end|>",
        // Lane 2: `wrap_double_quotes` + Qwen3 `<think>...</think>\n\n` CoT block:
        "<|im_start|>user\nWrap your entire response with double quotation marks.<|im_end|>\n<|im_start|>assistant\n<think>\nno commas json format\n</think>\n\n\"Quoted clean answer.\"<|im_end|>",
        // Lane 3: `json_format` + `uppercase_english` via `Assistant: ` raw `-Base` header:
        "User: Entire output should be in JSON format and in all capital letters.\nAssistant: {\"STATUS\": \"OK } FINE\"}<|im_end|>",
        // Lane 4: `title_double_angle` + `two_responses` (`******`):
        "<|im_start|>user\nAdd a title wrapped in double angular brackets <<title>> and give two different responses separated by 6 asterisk symbols.<|im_end|>\n<|im_start|>assistant\n<<OCEAN>>\nFirst reply.\n******\nSecond reply.<|im_end|>",
        // Lane 5: Numeric + v4 `letter_frequency` (`max=2`), unquoted colon `forbidden_words`, & `keywords:frequency` (`cat >= 2`):
        "<|im_start|>user\nWrite at least 10 words, less than 25 words, at least two sentences, exactly two bullet points, highlight at least 2 sections, avoid using the letter z more than twice, do not include the following keywords: field, thanks, and mention the word 'cat' at least 2 times.<|im_end|>\n<|im_start|>assistant\nOne *cat* purrs.\n- first *zy* cat\n- second zed ends here.<|im_end|>",
        // Lane 6: Fenced JSON block (` ```json\n...\n``` `):
        "<|im_start|>user\nWrap the entire output in JSON.<|im_end|>\n<|im_start|>assistant\n```json\n{\"k\": [1, 2]}\n```<|im_end|>",
        // Lane 7: v4 `stanzas` + `***` empty-chunk guard + `between N and M words` + `words in all capital letters` rollback:
        "<|im_start|>user\nYour response must contain three stanzas separated by ***, between 6 and 20 words, at least 2 words in all capital letters, and avoid commas.<|im_end|>\n<|im_start|>assistant\nFIRST stanza.\n***\nSECOND stanza.\n***\nThird stanza.<|im_end|>",
    ];

    let mut all_cases = Vec::new();
    for (norm_label, norm_kind) in [
        ("direct", NormWeightKind::Direct),
        ("one_plus", NormWeightKind::OnePlusOffset),
    ] {
        let cfg = TensorVmConfig::ifeval_universal(norm_kind);
        for (tok_label, bundle) in three_bundles(&cfg) {
            let case_name = format!("ifeval_universal_{norm_label}__{tok_label}");
            let bdir = root.join(&case_name);
            bundle
                .save_to_dir(&bdir)
                .expect("save ifeval parity bundle");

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

    let index_json = serde_json::to_vec_pretty(&all_cases).expect("serialize ifeval parity cases");
    std::fs::write(root.join("ifeval_parity_cases.json"), index_json)
        .expect("write ifeval_parity_cases.json");

    // Export Neon-2 v2 parity fixtures (`VmMode::Auto` 8-lane mixed + `IFEval` v2 & EOS rescue):
    let auto_cfg = TensorVmConfig {
        mode: VmMode::Auto,
        dyck_output: DyckOutputKind::CompleteClosingSpaced,
        step_prompt_tokens: true,
        ..TensorVmConfig::default()
    };
    let auto_lanes: [&str; 8] = [
        "User: Determine validity.\nAssistant: Premises hold so valid.<|im_end|>",
        "User: Calculate.\nAssistant: ((12 - 5) * (8 + 3)) - (-4 * 6) = 101.<|im_end|>",
        "User: Evaluate the boolean expression.\nAssistant: Remember ( not X ) is False and A = True. So not ( True and False ) is True.<|im_end|>",
        "User: Make sure parentheses are closed properly.\nInput: ( [ { < ( [ { < ( [ { < ( [ { < ( [ { < ( [ { <\nAssistant: Step 1: ( ; stack: [ {\nSo the answer is > } ] ) > } ] ) > } ] ) > } ] ) > } ] ) > } ] )<|im_end|>",
        "User: Random boolean formula.\nAssistant: ( False or True ) and ( not False ) = True.<|im_end|>",
        "User: Dyck sequence.\nInput: [ < (\nAssistant: Thought [ ]\nThe answer is ) > ]<|im_end|>",
        "User: Math.\nAssistant: 2x - 10 = 20, $50 - $20 = 30.<|im_end|>",
        "User: Division.\nAssistant: 10 / 3 = 3.333333.<|im_end|>",
    ];
    let mut auto_cases = Vec::new();
    for (tok_label, bundle) in three_bundles(&auto_cfg) {
        let case_name = format!("bbh_auto_mixed__{tok_label}");
        bundle.save_to_dir(&root.join(&case_name)).expect("save auto bundle");
        let v = bundle.lexer.vocab_size;
        let norm_weight: Vec<f32> = (0..hidden_dim).map(|j| 0.4_f32 + 0.05_f32 * (j as f32)).collect();
        let lm_head_weight: Vec<f32> = (0..v * hidden_dim)
            .map(|idx| (((idx * 31 + 7) % 89) as f32 - 44.0_f32) * 0.04_f32)
            .collect();
        let mut streams: Vec<Vec<u32>> = auto_lanes
            .iter()
            .map(|txt| bundle.lexer.encode_text_greedy(txt).unwrap())
            .collect();
        let max_t = streams.iter().map(Vec::len).max().unwrap();
        let pad_id = bundle.lexer.encode_text_greedy(" ").unwrap()[0];
        for s in &mut streams {
            while s.len() < max_t {
                s.push(pad_id);
            }
        }
        let mut vm = ReferenceTensorVm::new(bundle, batch_size);
        let mut steps = Vec::with_capacity(max_t);
        for t in 0..max_t {
            let in_ids: Vec<u32> = streams.iter().map(|s| s[t]).collect();
            let st = vm.step_batch(&in_ids).unwrap();
            let rw = vm.compute_residual_writes(&st, &norm_weight, &lm_head_weight, hidden_dim).unwrap();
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
        auto_cases.push(ExportedCaseManifest {
            case_name: case_name.clone(),
            bundle_subdir: case_name,
            batch_size,
            hidden_dim,
            norm_weight,
            lm_head_weight,
            steps,
        });
    }
    std::fs::write(
        root.join("bbh_auto_parity_cases.json"),
        serde_json::to_vec_pretty(&auto_cases).unwrap(),
    )
    .expect("write bbh_auto_parity_cases.json");
}
