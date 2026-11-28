use super::*;

const SCALE_1E6: i128 = 1_000_000;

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
            Self::Int(_) | Self::QuarterDec(_, _) => false,
            Self::Neg(inner) | Self::Paren(inner) => inner.contains_operator(),
            Self::Bin(_, _, _) => true,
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

    #[test]
    fn prop_gsm_commas_currency_algebra_taint_and_repeating_rationals(
        a in 2i64..=9_999_999i64,
        b in 2i64..=999_999i64,
        denom in prop::sample::select(vec![3i64, 6, 7, 9, 11, 12, 13]),
        mult in 1i64..=200i64,
        num in 1i64..=50i64,
        use_dollar in any::<bool>(),
        use_commas in any::<bool>(),
        alg_rhs in 10i64..=500i64,
    ) {
        let fmt_int = |v: i64| -> String {
            let s = v.to_string();
            if !use_commas || s.len() <= 3 {
                return s;
            }
            let mut rev_out = String::new();
            for (idx, ch) in s.chars().rev().enumerate() {
                if idx > 0 && idx % 3 == 0 {
                    rev_out.push(',');
                }
                rev_out.push(ch);
            }
            rev_out.chars().rev().collect()
        };
        let cur = if use_dollar { "$" } else { "" };
        // 1. Algebraic / unary-minus / decimal-comma decoys MUST NOT emit, then valid comma/currency expression MUST emit!
        let decoy_alg = format!(
            "Let x be unknown: 2x - 10 = {alg_rhs}, x + 3 * 4 = {alg_rhs}, 3,5 * 2 + 4 = 11, and -15 = -15. In 2024, {cur}{} + {cur}{} =",
            fmt_int(a),
            fmt_int(b),
        );
        // 2. Exact rational `(num / denom) * (denom * mult) = num * mult` (zero `10^-6` truncation drift!)
        //    plus postfix percentage (`base_100 * pct% = base * pct`) vs ambiguous additive percentage decoys:
        let scaled_rhs = denom * mult;
        let pct = (num % 95) + 5;
        let base_100 = mult * 100;
        let rat_expr = format!(". Next: {num} / {denom} * {} =", fmt_int(scaled_rhs));
        let pct_expr = format!(
            ". Ambiguous: 100 + {pct}% = 120, {pct}% + 100 = 120, {pct}% of 80 + 10 = 30, and rate = {pct}% = $16. Sales rose {pct}%. Valid: {cur}{} * {pct}% =",
            fmt_int(base_100),
        );
        let exp_sum = format!(" {}", a + b);
        let exp_rat = format!(" {}", num * mult);
        let exp_pct = format!(" {}", mult * pct);

        for (tname, bundle) in cached_arith_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[&decoy_alg, &rat_expr, &pct_expr])
                .expect("run gsm edge arith");
            prop_assert_eq!(spans.len(), 3, "tokenizer={} decoy_alg={:?} rat={:?} pct={:?}", tname, decoy_alg, rat_expr, pct_expr);
            let got1 = bundle.lexer.decode_tokens(&spans[0]);
            let got2 = bundle.lexer.decode_tokens(&spans[1]);
            let got3 = bundle.lexer.decode_tokens(&spans[2]);
            prop_assert_eq!(&got1, &exp_sum, "tokenizer={} decoy_alg={:?}", tname, decoy_alg);
            prop_assert_eq!(&got2, &exp_rat, "tokenizer={} rat_expr={:?}", tname, rat_expr);
            prop_assert_eq!(&got3, &exp_pct, "tokenizer={} pct_expr={:?}", tname, pct_expr);
        }
    }
}

#[test]
fn gsm_hard_v3_infix_x_unit_words_implicit_parens_and_anti_hypnosis() {
    let cases: &[(&str, &str)] = &[
        ("6 x 7077300 + 67 =", " 42463867"),
        ("$1.5 x 2256855 =", " 3385282.5"),
        ("2 x (6134941 - 3) =", " 12269876"),
        ("4(9913180) + 22 =", " 39652742"),
        ("$1616598 / 40 hours =", " 40414.95"),
        ("6887508 cups of feed / 20 chickens =", " 344375.4"),
        ("15 hours - 8 hours =", " 7"),
        ("4 weeks * 7 days/week * 6022727 eggs/day =", " 168636356"),
        ("168636356 eggs / 12 eggs/dozen =", " 14053029.666667"),
        ("500 x 24 minutes =", " 12000"),
        ("Alice has 5 apples and Bob has 2 + 3 =", " 5"),
        ("Let x = 5. Then 2x - 10 = 0. Finally $700 x 50 + $8369732 =", " 8404732"),
    ];
    for (tname, bundle) in cached_arith_bundles() {
        for &(prompt, expected) in cases {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[prompt])
                .expect("run gsm_hard_v3 case");
            assert_eq!(
                spans.len(),
                1,
                "tokenizer={tname} prompt={prompt:?} expected 1 emitted span, got {}",
                spans.len()
            );
            let got = bundle.lexer.decode_tokens(&spans[0]);
            assert_eq!(&got, expected, "tokenizer={tname} prompt={prompt:?}");

            // Immediately after draining `= <answer>`, unspaced leading digits (`"3"`, `"0"`) MUST be masked
            // (preventing `.333333333...` repetition hypnosis), while `"."`, `"\n"`, `" "` stay allowed!
            let out = vm.current_step_output();
            let d3_tid = bundle.lexer.encode_text_greedy("3").unwrap()[0] as usize;
            let dot_tid = bundle.lexer.encode_text_greedy(".").unwrap()[0] as usize;
            let sp_tid = bundle.lexer.encode_text_greedy(" ").unwrap()[0] as usize;
            assert!(
                !out.constraint_mask[0][d3_tid],
                "tokenizer={tname} expected unspaced digit '3' blocked right after drain"
            );
            assert!(
                out.constraint_mask[0][dot_tid] && out.constraint_mask[0][sp_tid],
                "tokenizer={tname} expected '.' and ' ' allowed right after drain"
            );
        }
    }
}

#[test]
fn gsm_hard_v3_1_pct_clause_glued_slash_units_and_post_drain_dot_guard() {
    let valid_cases: &[(&str, &str)] = &[
        (
            "40% of 809341 castles is 0.4 x 809341 =",
            " 323736.4",
        ),
        (
            "With a 20% discount, the total cost is 1250847 * 0.8 =",
            " 1000677.6",
        ),
        (
            "After 10 years, 30% of the trees die so he has 0.7*50743990 =",
            " 35520793",
        ),
        (
            "145% of 6317400 bananas, which is 145/100 * 6317400 =",
            " 9160230",
        ),
        (
            "2.5% of $5,000, which is $5,000 * 0.025 =",
            " 125",
        ),
        ("$100,000 x 20% x 20 years =", " 400000"),
        ("20% x 500 =", " 100"),
        ("97995240 students * 50% boys =", " 48997620"),
        ("12 cars * $1575034/car =", " 18900408"),
        ("$7013802/pill * 30 pills =", " 210414060"),
        (
            "8836508 cups/hour * $0.60/cup * 2 hours =",
            " 10603809.6",
        ),
        ("$1986689.4 / $1000/week =", " 1986.6894"),
        ("82701ft x 82701ft =", " 6839455401"),
        (
            "3.5 pounds of insects per week * 7626869 ducks =",
            " 26694041.5",
        ),
    ];
    let decoy_cases: &[&str] = &[
        "25% of 80 + 10 = 30",
        "25% of 80 apples + 10 = 30",
        "100 + 20% = 120",
        "$18/bag = $18",
        "2x - 10 = 20",
        "So 2A + 8 = 10",
        "6032452 - 2y + 4y = 6032454",
        "Combining like terms: 6032452 + 2y = 6032454",
        "12/y + 4 = 16",
        "3600km / 6000km * 100% = 60%",
        "5 * 9% = 45%",
        "3 * 7% = 21%",
        "3,5 * 2 + 4 = 11",
    ];

    for (tname, bundle) in cached_arith_bundles() {
        for &(prompt, expected) in valid_cases {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[prompt])
                .expect("run gsm_hard_v3_1 valid case");
            assert_eq!(
                spans.len(),
                1,
                "tokenizer={tname} prompt={prompt:?} expected 1 emitted span, got {}",
                spans.len()
            );
            let got = bundle.lexer.decode_tokens(&spans[0]);
            assert_eq!(&got, expected, "tokenizer={tname} prompt={prompt:?}");
        }

        for &decoy in decoy_cases {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm
                .run_lane0_autoregressive_chunks(&[decoy])
                .expect("run gsm_hard_v3_1 decoy case");
            assert_eq!(
                spans.len(),
                0,
                "tokenizer={tname} decoy={decoy:?} must NOT emit, got {:?}",
                spans
            );
        }

        // Verify post-drain `.50` / `,000` guard across both 1-token (`.50` in falcon_glued)
        // and 2-token (`.` then `5` / `50`) splits while keeping `. Next: 7 + 8 =` live:
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let (_, spans) = vm
            .run_lane0_autoregressive_chunks(&["$3.50 + $7.50 + $7.50 + $8.50 ="])
            .expect("run cents drain");
        assert_eq!(bundle.lexer.decode_tokens(&spans[0]), " 27", "tokenizer={tname}");

        let out_after_drain = vm.current_step_output();
        for blocked_piece in [".50", ".00", ",000", "5", "0"] {
            let toks = bundle.lexer.encode_text_greedy(blocked_piece).unwrap();
            if toks.len() == 1 {
                assert!(
                    !out_after_drain.constraint_mask[0][toks[0] as usize],
                    "tokenizer={tname} piece={blocked_piece:?} must be masked right after drain"
                );
            }
        }

        // Step a bare `.` (sentence period) and verify digits are now masked (`27.50` blocked!)
        // while `\n` and ` ` remain allowed and downstream arithmetic still works:
        let dot_tid = bundle.lexer.encode_text_greedy(".").unwrap()[0];
        let after_dot = vm.step_batch(&[dot_tid]).expect("step bare dot");
        for dig_piece in ["5", "0", "50", "000"] {
            let toks = bundle.lexer.encode_text_greedy(dig_piece).unwrap();
            if toks.len() == 1 {
                assert!(
                    !after_dot.constraint_mask[0][toks[0] as usize],
                    "tokenizer={tname} digit piece={dig_piece:?} must be masked right after post-drain '.'"
                );
            }
        }
        let nl_tid = bundle.lexer.encode_text_greedy("\n").unwrap()[0] as usize;
        let sp_tid = bundle.lexer.encode_text_greedy(" ").unwrap()[0] as usize;
        assert!(
            after_dot.constraint_mask[0][nl_tid] && after_dot.constraint_mask[0][sp_tid],
            "tokenizer={tname} expected newline and space allowed after post-drain '.'"
        );
        let (_, follow_spans) = vm
            .run_lane0_autoregressive_chunks(&[" Next: 7 + 8 ="])
            .expect("follow-up after dot");
        assert_eq!(follow_spans.len(), 1, "tokenizer={tname}");
        assert_eq!(bundle.lexer.decode_tokens(&follow_spans[0]), " 15", "tokenizer={tname}");
    }
}
