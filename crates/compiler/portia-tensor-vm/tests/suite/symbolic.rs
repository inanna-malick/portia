use super::*;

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
            '<' => st.push('>'),
            ')' | ']' | '}' | '>' => {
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
        ops in prop::collection::vec(0u8..8u8, 1..=14),
        corrupt_close in prop::option::of(0u8..4u8),
    ) {
        let mut stack: Vec<char> = Vec::new();
        let mut s = String::new();
        for op in ops {
            match op {
                0 if stack.len() < 14 => { stack.push(')'); s.push('('); }
                1 if stack.len() < 14 => { stack.push(']'); s.push('['); }
                2 if stack.len() < 14 => { stack.push('}'); s.push('{'); }
                3 if stack.len() < 14 => { stack.push('>'); s.push('<'); }
                4..=7 => {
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
            let ch = [')', ']', '}', '>'][bad as usize];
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

        // 1b. CompleteClosingSpaced mode (BBH `dyck_languages`: `" > ] )"`):
        for (tname, bundle) in cached_dyck_spaced_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let (_, spans) = vm.run_lane0_autoregressive_chunks(&[&query]).expect("dyck spaced");
            match &closing_opt {
                Some(cl) if !cl.is_empty() => {
                    let spaced_cl = cl.chars().map(|c| c.to_string()).collect::<Vec<_>>().join(" ");
                    prop_assert_eq!(spans.len(), 1, "t={} q={:?}", tname, query);
                    prop_assert_eq!(bundle.lexer.decode_tokens(&spans[0]), format!(" {spaced_cl}"));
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

#[test]
fn bbh_auto_mode_sealed_dyck32_and_boolean_algebra_poison() {
    let auto_cfg = TensorVmConfig {
        mode: VmMode::Auto,
        dyck_output: DyckOutputKind::CompleteClosingSpaced,
        step_prompt_tokens: true,
        ..TensorVmConfig::default()
    };
    for (tname, bundle) in three_bundles(&auto_cfg) {
        assert!(
            bundle.manifest.core_vm_tables_bytes < 1_000_000
                && bundle.manifest.total_safetensors_bytes < 1_000_000,
            "{tname}: auto bundle exceeded 1 MB ({} bytes)",
            bundle.manifest.total_safetensors_bytes
        );

        let prompts = [
            "Calculate multistep.\nQ: ((12 - 5) * (8 + 3)) - (-4 * 6) =\nA: Let's think step by step.",
            "Evaluate the result of a random boolean expression.\nQ: not ( True and False ) is\nA: Let's think step by step.",
            "Make sure that the parentheses are closed properly.\nInput: ( [ { < ( [ { < ( [ { < ( [ { < ( [ { < ( [ { < ( [\nA: Let's think step by step.",
            "Determine whether the argument is valid.\nQ: Every whale is a mammal.\nA: Let's think step by step.",
        ];

        let mut vm = ReferenceTensorVm::new(bundle.clone(), 4);
        let pad_id = bundle.lexer.encode_text_greedy(" ").unwrap()[0];
        let p_toks: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| bundle.lexer.encode_text_greedy(p).expect("encode prompt"))
            .collect();
        let max_p = p_toks.iter().map(Vec::len).max().unwrap();
        for t in 0..max_p {
            let batch_in: Vec<u32> = (0..4)
                .map(|b| p_toks[b].get(t).copied().unwrap_or(pad_id))
                .collect();
            let st = vm.step_batch(&batch_in).expect("step prompt");
            assert!(st.emit_active.iter().all(|&a| !a), "{tname}: prompt emitted");
        }
        assert_eq!(
            vm.lane_mode,
            vec![VmMode::Arithmetic, VmMode::Boolean, VmMode::Dyck, VmMode::Arithmetic],
            "{tname}: prompt mode dispatch"
        );

        let _ = vm.begin_assistant_turn();
        let replies = [
            " ((12 - 5) * (8 + 3)) - (-4 * 6) =",
            " Remember that ( not X ) is False and ( A or True ) is True. Z = False. So not ( True and False ) is",
            " Step 1: ( ; stack: [ ( {\nStep 2: } ] ) decoy.\nSo the answer is",
            " Premises hold so valid.",
        ];
        let mut r_queues: Vec<std::collections::VecDeque<u32>> = replies
            .iter()
            .map(|r| bundle.lexer.encode_text_greedy(r).unwrap().into())
            .collect();
        let mut emitted_by_lane: [Vec<u32>; 4] = Default::default();
        let mut pending_echo: [Option<u32>; 4] = [None; 4];

        while pending_echo.iter().any(Option::is_some) || r_queues.iter().any(|q| !q.is_empty()) {
            let mut step_in = [pad_id; 4];
            for b in 0..4 {
                if let Some(etok) = pending_echo[b].take() {
                    step_in[b] = etok;
                } else if let Some(ntok) = r_queues[b].pop_front() {
                    step_in[b] = ntok;
                }
            }
            let out = vm.step_batch(&step_in).expect("step decode");
            for b in 0..4 {
                if out.emit_active[b] {
                    let etok = out.emitted_tokens[b] as u32;
                    emitted_by_lane[b].push(etok);
                    pending_echo[b] = Some(etok);
                }
            }
        }

        assert_eq!(bundle.lexer.decode_tokens(&emitted_by_lane[0]), " 101", "{tname}");
        assert_eq!(bundle.lexer.decode_tokens(&emitted_by_lane[1]), " True", "{tname}");
        assert_eq!(
            bundle.lexer.decode_tokens(&emitted_by_lane[2]),
            " ] ) > } ] ) > } ] ) > } ] ) > } ] ) > } ] ) > } ] )",
            "{tname}"
        );
        assert!(emitted_by_lane[3].is_empty(), "{tname}: canary lane must stay idle");
    }
}
