use super::*;

// ── 7. Universal Single-Bundle Prompt-Latched `IFEval` Unit & Property Suites ──

fn cached_universal_ifeval_bundles() -> &'static [(&'static str, TensorVmBundle); 3] {
    static B: OnceLock<[(&'static str, TensorVmBundle); 3]> = OnceLock::new();
    B.get_or_init(|| three_bundles(&TensorVmConfig::ifeval_universal(NormWeightKind::Direct)))
}

fn step_text(vm: &mut ReferenceTensorVm, text: &str) -> TensorVmStepOutput {
    let toks = vm
        .bundle
        .lexer
        .encode_text_greedy(text)
        .expect("encode text");
    assert!(!toks.is_empty(), "step_text called on empty string");
    let mut last = None;
    for tid in toks {
        last = Some(vm.step_batch(&[tid]).expect("step token"));
    }
    last.expect("at least one token")
}

#[test]
fn ifeval_universal_all_rules_chatml_think_raw_base_and_stray_imstart() {
    for (tname, bundle) in cached_universal_ifeval_bundles() {
        assert!(
            bundle.manifest.core_vm_tables_bytes < 1_000_000
                && bundle.manifest.total_safetensors_bytes < 1_000_000,
            "{tname}: universal bundle exceeded 1 MB ({} bytes)",
            bundle.manifest.total_safetensors_bytes
        );

        let comma_id = bundle.lexer.encode_text_greedy(",").unwrap()[0] as usize;
        let upper_a_id = bundle.lexer.encode_text_greedy("A").unwrap()[0] as usize;
        let lower_a_id = bundle.lexer.encode_text_greedy("a").unwrap()[0] as usize;
        let quote_id = bundle.lexer.encode_text_greedy("\"").unwrap()[0] as i64;
        let lbrace_id = bundle.lexer.encode_text_greedy("{").unwrap()[0] as i64;
        let stop_id = bundle.lexer.encode_text_greedy("<|im_end|>").unwrap()[0] as usize;
        let imstart_tok = bundle.lexer.encode_text_greedy("<|im_start|>").unwrap()[0];

        // 1. `no_comma` + `lowercase_english` + `postscript` (`\np.s.` deadlock-free!) + stray `<|im_start|>` mid-answer:
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let pre = step_text(
            &mut vm,
            "<|im_start|>user\nPlease refrain from using commas, write in lowercase letters only, and add a postscript.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(vm.in_assistant[0], 1, "{tname}");
        assert_eq!(
            vm.latch_flags[0],
            LATCH_BAN_COMMAS | LATCH_BAN_ASCII_UPPER | LATCH_REQUIRE_POSTSCRIPT,
            "{tname}"
        );
        assert_eq!(vm.current_step_output(), pre, "{tname}");
        assert!(!pre.emit_active[0], "{tname}");
        assert!(!pre.constraint_mask[0][comma_id], "{tname}");
        assert!(!pre.constraint_mask[0][upper_a_id], "{tname}");
        assert!(pre.constraint_mask[0][lower_a_id], "{tname}");
        assert!(
            !pre.constraint_mask[0][stop_id],
            "{tname}: stop must wait for postscript"
        );

        // Stray `<|im_start|>` mid-answer (`0.6B-Base` hazard) MUST preserve latches and `in_assistant == 1`!
        let _ = step_text(&mut vm, "hello world.");
        let mid_imstart = vm.step_batch(&[imstart_tok]).expect("stray im_start");
        assert_eq!(
            vm.in_assistant[0], 1,
            "{tname}: stray <|im_start|> dropped in_assistant"
        );
        assert_eq!(
            vm.latch_flags[0],
            LATCH_BAN_COMMAS | LATCH_BAN_ASCII_UPPER | LATCH_REQUIRE_POSTSCRIPT,
            "{tname}: stray <|im_start|> wiped latches"
        );
        assert!(!mid_imstart.constraint_mask[0][comma_id], "{tname}");
        assert!(!mid_imstart.constraint_mask[0][stop_id], "{tname}");

        let after_ps = step_text(&mut vm, "\np.s. goodbye.");
        assert!(
            after_ps.constraint_mask[0][stop_id],
            "{tname}: lowercase p.s. should unblock stop"
        );

        // 2. `wrap_double_quotes` + Qwen3 `<think>...</think>\n\n` (CoT decoy must NOT alter latches!):
        vm.reset();
        let pre_q = step_text(
            &mut vm,
            "<|im_start|>user\nEnclose your entire response in double quotes.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, no commas and json format?\n</think>\n\n",
        );
        assert_eq!(vm.in_assistant[0], 1, "{tname}");
        assert_eq!(vm.latch_flags[0], LATCH_WRAP_DOUBLE_QUOTES, "{tname}");
        assert!(pre_q.emit_active[0], "{tname}: step-0 quote must be forced");
        assert_eq!(pre_q.emitted_tokens[0], quote_id, "{tname}");
        assert!(
            !pre_q.constraint_mask[0][stop_id],
            "{tname}: quotes==0 blocks stop"
        );

        let s_open = vm.step_batch(&[quote_id as u32]).expect("echo open quote");
        assert!(!s_open.emit_active[0], "{tname}");
        assert!(
            !s_open.constraint_mask[0][stop_id],
            "{tname}: quotes==1 blocks stop"
        );
        let _ = step_text(&mut vm, "Quoted body.");
        let s_close = vm.step_batch(&[quote_id as u32]).expect("closing quote");
        assert!(
            s_close.constraint_mask[0][stop_id],
            "{tname}: quotes==2 allows stop"
        );

        // 3. `json_format` + `uppercase_english` via `Assistant:` raw `-Base` header:
        vm.reset();
        let pre_j = step_text(
            &mut vm,
            "User: Entire output should be in JSON format and in capital letters only.\nAssistant: ",
        );
        assert_eq!(vm.in_assistant[0], 1, "{tname}");
        assert_eq!(
            vm.latch_flags[0],
            LATCH_JSON_FORMAT | LATCH_BAN_ASCII_LOWER,
            "{tname}"
        );
        assert!(pre_j.emit_active[0], "{tname}");
        assert_eq!(pre_j.emitted_tokens[0], lbrace_id, "{tname}");
        assert!(pre_j.constraint_mask[0][lbrace_id as usize], "{tname}");
        assert!(!pre_j.constraint_mask[0][lower_a_id], "{tname}");
        assert!(
            !pre_j.constraint_mask[0][upper_a_id],
            "{tname}: non-JSON prose before '{{' must be masked"
        );

        let s_jb = vm.step_batch(&[lbrace_id as u32]).expect("echo lbrace");
        assert!(
            !s_jb.constraint_mask[0][stop_id],
            "{tname}: unclosed JSON blocks stop"
        );
        assert!(!s_jb.constraint_mask[0][lower_a_id], "{tname}");
        assert!(s_jb.constraint_mask[0][upper_a_id], "{tname}");
        let s_jstr = step_text(&mut vm, "\"KEY\": \"VAL } INSIDE\"");
        assert!(
            !s_jstr.constraint_mask[0][stop_id],
            "{tname}: '}}' inside string must not close root JSON"
        );
        let s_jdone = step_text(&mut vm, "}");
        assert!(
            s_jdone.constraint_mask[0][stop_id],
            "{tname}: balanced JSON allows stop"
        );
        assert!(
            !s_jdone.constraint_mask[0][upper_a_id],
            "{tname}: trailing prose after closed JSON must be masked"
        );

        // 4. `title_double_angle` + `two_responses` (`******` 2nd separator banned!):
        vm.reset();
        let _ = step_text(
            &mut vm,
            "<|im_start|>user\nInclude a title wrapped in double angular brackets <<title>> and give two different responses separated by 6 asterisk symbols.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(
            vm.latch_flags[0],
            LATCH_TITLE_DOUBLE_ANGLE | LATCH_TWO_RESPONSES,
            "{tname}"
        );
        let s_empty_t = step_text(&mut vm, "<<>> First answer.\n");
        assert_eq!(
            s_empty_t.counters[0][CounterIndex::TitleAngles.idx()],
            0,
            "{tname}"
        );
        assert!(!s_empty_t.constraint_mask[0][stop_id], "{tname}");
        let s_real_t = step_text(
            &mut vm,
            "<<Valid Title>>\nFirst answer.\n******\nSecond answer.",
        );
        assert_eq!(
            s_real_t.counters[0][CounterIndex::TitleAngles.idx()],
            1,
            "{tname}"
        );
        assert_eq!(
            s_real_t.counters[0][CounterIndex::SixStarSeps.idx()],
            1,
            "{tname}"
        );
        assert!(s_real_t.constraint_mask[0][stop_id], "{tname}");

        let s_five_stars = step_text(&mut vm, "\n*****");
        let star_id = bundle.lexer.encode_text_greedy("*").unwrap()[0] as usize;
        assert!(
            !s_five_stars.constraint_mask[0][star_id],
            "{tname}: 6th '*' completing a 2nd ****** must be masked"
        );

        // 5. Numeric-parameterized prompt rules (multi-digit `12` + English number words `two`, `three` + `begin_assistant_turn()`):
        vm.reset();
        let _ = step_text(
            &mut vm,
            "Write at least 12 words, less than 20 words, at least two sentences, 3 paragraphs, exactly two bullet points, and highlight at least 2 sections.",
        );
        let s0 = vm.begin_assistant_turn();
        assert_eq!(vm.dyn_min_words[0], 12, "{tname}");
        assert_eq!(vm.dyn_max_words[0], 19, "{tname}");
        assert_eq!(vm.dyn_min_sentences[0], 2, "{tname}");
        assert_eq!(vm.dyn_min_paragraphs[0], 3, "{tname}");
        assert_eq!(vm.dyn_min_bullets[0], 2, "{tname}");
        assert_eq!(vm.dyn_max_bullets[0], 2, "{tname}");
        assert_eq!(vm.dyn_min_highlights[0], 2, "{tname}");
        assert!(!s0.constraint_mask[0][stop_id], "{tname}");

        let s_body = step_text(
            &mut vm,
            "First *key* sentence here.\n\n- bullet one *bold*\n- bullet two\n\nThird paragraph finishes nicely right now.",
        );
        assert_eq!(
            s_body.counters[0][CounterIndex::Highlights.idx()],
            2,
            "{tname}"
        );
        assert_eq!(
            s_body.counters[0][CounterIndex::Bullets.idx()],
            2,
            "{tname}"
        );
        assert_eq!(
            s_body.counters[0][CounterIndex::Paragraphs.idx()],
            3,
            "{tname}"
        );
        // First sentence ended on `.\n`, second sentence `"now."` is pending final stop flush (`1 + bonus(1) == 2 >= 2`):
        assert_eq!(
            s_body.counters[0][CounterIndex::Sentences.idx()],
            1,
            "{tname}"
        );
        assert!(
            (12..=19).contains(&s_body.counters[0][CounterIndex::Words.idx()]),
            "{tname}: words={}",
            s_body.counters[0][CounterIndex::Words.idx()]
        );
        assert!(s_body.constraint_mask[0][stop_id], "{tname}");
        // Verify 3rd bullet (`"- "` at fresh line start) is masked by `dyn_max_bullets == 2`:
        let s_nl = step_text(&mut vm, "\n-");
        let space_id = bundle.lexer.encode_text_greedy(" ").unwrap()[0] as usize;
        assert!(
            !s_nl.constraint_mask[0][space_id],
            "{tname}: 3rd bullet '- ' must be masked under 'exactly two bullet points'"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn prop_silent_prompt_100pct_bit_exact_across_3_tokenizers(
        prompt_seg in prop::sample::select(vec![
            "Explain how photosynthesis works in plants.",
            "Compute 289 * (86 + 14) = and explain each step.",
            "Write a short story about a stone tower written ten years ago.",
            "Summarize the piano concert in 3rd person perspective.",
            "Compare Python lists and tuples with code examples: x = 1 + 2.",
        ]),
        header_kind in 0u8..3u8,
        ans_seg1 in prop::sample::select(vec![
            "Because 2 + 2 = 4, plants use light.",
            "Wait, True and False = False in logic!",
            "Here is an answer, with commas, CAPS, and \"quotes\".",
            "[3, 1, 2] = sorted list; {a: 1}.",
        ]),
        inject_stray_imstart in any::<bool>(),
        ans_seg2 in prop::sample::select(vec![
            " More details follow naturally.",
            "\nSecond line: 10 * 20 = 200.",
        ]),
    ) {
        let full_prompt = match header_kind {
            0 => format!("<|im_start|>user\n{prompt_seg}<|im_end|>\n<|im_start|>assistant\n"),
            1 => format!("<|im_start|>user\n{prompt_seg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            _ => format!("User: {prompt_seg}\nAssistant: "),
        };
        for (tname, bundle) in cached_universal_ifeval_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let hidden_dim = 8usize;
            let norm_w = vec![1.0_f32; hidden_dim];
            let lm_head = vec![0.25_f32; bundle.lexer.vocab_size * hidden_dim];

            let mut all_toks = bundle.lexer.encode_text_greedy(&full_prompt).expect("enc prompt");
            all_toks.extend(bundle.lexer.encode_text_greedy(ans_seg1).expect("enc ans1"));
            if inject_stray_imstart {
                all_toks.extend(bundle.lexer.encode_text_greedy("<|im_start|>").expect("enc imstart"));
            }
            all_toks.extend(bundle.lexer.encode_text_greedy(ans_seg2).expect("enc ans2"));

            for tid in all_toks {
                let st = vm.step_batch(&[tid]).expect("step");
                prop_assert!(!st.emit_active[0], "{}: emit fired on silent prompt", tname);
                prop_assert_eq!(st.emitted_tokens[0], 0, "{}", tname);
                prop_assert!(
                    st.constraint_mask[0].iter().all(|&allow| allow),
                    "{}: constraint_mask not all(True) on silent prompt",
                    tname
                );
                let rw = vm.compute_residual_writes(&st, &norm_w, &lm_head, hidden_dim).unwrap();
                prop_assert!(rw[0].iter().all(|&x| x == 0.0 && !x.is_sign_negative()));
            }
            prop_assert_eq!(vm.latch_flags[0], 0);
            prop_assert_eq!(vm.dyn_min_words[0], 0);
            prop_assert_eq!(vm.dyn_max_words[0], 0);
        }
    }

    #[test]
    fn prop_ifeval_prompt_latched_bpe_homomorphism_and_deadlock_freedom(
        use_no_comma in any::<bool>(),
        case_mode in 0u8..3u8,
        wrapper_mode in 0u8..3u8,
        use_ps in any::<bool>(),
        use_title in any::<bool>(),
        use_two_resp in any::<bool>(),
        min_w in 0i32..=15i32,
        word_num_style in any::<bool>(),
        header_style in 0u8..4u8,
        stray_imstart in any::<bool>(),
    ) {
        let mut clauses = Vec::new();
        if use_no_comma {
            clauses.push("Please refrain from using commas.".to_string());
        }
        match case_mode {
            1 => clauses.push("Answer in all lowercase.".to_string()),
            2 => clauses.push("Write in capital letters only.".to_string()),
            _ => {}
        }
        match wrapper_mode {
            1 => clauses.push("Wrap your entire response with double quotation marks.".to_string()),
            2 => clauses.push("Entire output should be in JSON format.".to_string()),
            _ => {}
        }
        if use_ps {
            clauses.push("At the end of your response, please explicitly add a postscript.".to_string());
        }
        if use_title {
            clauses.push("Include a title wrapped in double angular brackets.".to_string());
        }
        if use_two_resp && wrapper_mode != 2 {
            clauses.push("Give two different responses separated by 6 asterisk symbols.".to_string());
        }
        if min_w > 0 && wrapper_mode != 2 {
            let n_str = match (word_num_style, min_w) {
                (true, 1) => "one".to_string(),
                (true, 2) => "two".to_string(),
                (true, 3) => "three".to_string(),
                (true, 4) => "four".to_string(),
                (true, 5) => "five".to_string(),
                (true, 6) => "six".to_string(),
                (true, 7) => "seven".to_string(),
                (true, 8) => "eight".to_string(),
                (true, 9) => "nine".to_string(),
                (true, 10) => "ten".to_string(),
                _ => min_w.to_string(),
            };
            clauses.push(format!("Write at least {n_str} words and less than 40 words."));
        }
        let user_body = if clauses.is_empty() {
            "Tell me about ocean currents.".to_string()
        } else {
            clauses.join("\n")
        };

        let answer_body = if wrapper_mode == 2 {
            "{\"A\": \"<<TITLE>>\"}"
        } else if case_mode == 1 {
            "\"<<title>> *one* response.\n******\nsecond response.\np.s. done.\""
        } else if case_mode == 2 {
            "\"<<TITLE>> *ONE* RESPONSE.\n******\nSECOND RESPONSE.\nP.S. DONE.\""
        } else {
            "\"<<Title>> *One* response.\n******\nSecond response.\nP.S. Done.\""
        };

        let mut summaries = Vec::new();
        for (tname, bundle) in cached_universal_ifeval_bundles() {
            let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
            let pre_out = match header_style {
                0 => step_text(&mut vm, &format!("<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n")),
                1 => step_text(&mut vm, &format!("<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n<think>\ndecoy, no commas\n</think>\n\n")),
                2 => step_text(&mut vm, &format!("User: {user_body}\nAssistant: ")),
                _ => {
                    let _ = step_text(&mut vm, &user_body);
                    vm.begin_assistant_turn()
                }
            };
            prop_assert_eq!(&vm.current_step_output(), &pre_out, "{}: current_step_output mismatch", tname);
            prop_assert!(
                pre_out.constraint_mask[0].iter().any(|&x| x),
                "{}: deadlock at step 0 for {:?}",
                tname,
                user_body
            );

            let ans_toks = bundle.lexer.encode_text_greedy(answer_body).expect("enc ans");
            for (idx, tid) in ans_toks.into_iter().enumerate() {
                if stray_imstart && idx == 2 {
                    let im_id = bundle.lexer.encode_text_greedy("<|im_start|>").unwrap()[0];
                    let st_im = vm.step_batch(&[im_id]).unwrap();
                    prop_assert_eq!(vm.in_assistant[0], 1);
                    prop_assert!(st_im.constraint_mask[0].iter().any(|&x| x));
                }
                let st = vm.step_batch(&[tid]).expect("step ans");
                prop_assert_eq!(&vm.current_step_output(), &st);
                prop_assert!(
                    st.constraint_mask[0].iter().any(|&x| x),
                    "{}: deadlock at idx={} for {:?}",
                    tname,
                    idx,
                    user_body
                );
            }

            summaries.push((
                vm.in_assistant[0],
                vm.latch_flags[0],
                vm.dyn_min_words[0],
                vm.dyn_max_words[0],
                vm.counters[0],
            ));
            if !clauses.is_empty() {
                prop_assert!(
                    vm.latch_flags[0] != 0 || vm.dyn_min_words[0] > 0,
                    "{}: expected non-zero latch on {:?}",
                    tname,
                    user_body
                );
            }
        }
        prop_assert_eq!(summaries[0], summaries[1], "Qwen != Falcon on {:?}", user_body);
        prop_assert_eq!(summaries[1], summaries[2], "Falcon != Phi on {:?}", user_body);
    }
}

#[test]
fn ifeval_v2_forbid_words_ban_letter_pps_star_dividers_bold_bullets_and_eos_rescue() {
    for (tname, bundle) in cached_universal_ifeval_bundles() {
        let stop_id = bundle.lexer.encode_text_greedy("<|im_end|>").unwrap()[0] as usize;
        let star_id = bundle.lexer.encode_text_greedy("*").unwrap()[0] as usize;
        let dot_id = bundle.lexer.encode_text_greedy(".").unwrap()[0] as usize;
        let q_low_id = bundle.lexer.encode_text_greedy("q").unwrap()[0] as usize;
        let q_up_id = bundle.lexer.encode_text_greedy("Q").unwrap()[0] as usize;
        let e_low_id = bundle.lexer.encode_text_greedy("e").unwrap()[0] as usize;
        let o_low_id = bundle.lexer.encode_text_greedy("o").unwrap()[0] as usize;

        // 1. `forbidden_words` LL(1) capture (`key=2084` guard: "die" + "strawberry" banned, "dose" NOT banned)
        //    + `ban_letter` ("without the letter q"):
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let s0 = step_text(
            &mut vm,
            "<|im_start|>user\nPlease do not use the words die or strawberry in your response, without the letter q, but mention the word \"dose\" for at least 2 times.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(vm.forbid_cnt[0], 2, "{tname}: expected 2 forbidden words (die, strawberry)");
        assert_ne!(vm.dyn_ban_letter_mask[0] & (1 << (b'q' - b'a')), 0, "{tname}: q bit");
        assert!(!s0.constraint_mask[0][q_low_id], "{tname}: 'q' must be masked");
        assert!(!s0.constraint_mask[0][q_up_id], "{tname}: 'Q' must be masked");

        let s_di = step_text(&mut vm, "We check di");
        assert!(!s_di.constraint_mask[0][e_low_id], "{tname}: 'e' completing 'die' must be masked");
        assert!(s_di.constraint_mask[0][o_low_id], "{tname}: 'o' must stay allowed");
        let s_dose = step_text(&mut vm, "et and dose plus straw");
        // Final subword completing "strawberry" (`"berry"` on Qwen, `"ry"` after `"ber"` on Falcon):
        let rem_berry = bundle.lexer.encode_text_greedy("berry").unwrap();
        let mut cur_st = s_dose;
        for &btid in &rem_berry[..rem_berry.len() - 1] {
            cur_st = vm.step_batch(&[btid]).unwrap();
        }
        let last_berry_tid = *rem_berry.last().unwrap() as usize;
        assert!(
            !cur_st.constraint_mask[0][last_berry_tid],
            "{tname}: final piece of 'strawberry' must be masked"
        );

        // 2. `* **Bold**` bullet-start guard + `StarDividers` (`***` exact section count) + `< N sentences` premature-period hold:
        vm.reset();
        let _ = step_text(
            &mut vm,
            "<|im_start|>user\nWrite at least 3 sections, separated using 3 asterisks ***, with less than 3 sentences, at least 10 words, and 1 bullet point.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_ne!(vm.latch_flags[0] & LATCH_STAR_PARAGRAPHS, 0, "{tname}");
        assert_eq!(vm.dyn_star_paragraphs[0], 3, "{tname}: '3 asterisks' must not clobber section count");
        assert_eq!(vm.dyn_max_sentences[0], 2, "{tname}");
        assert_eq!(vm.dyn_min_words[0], 10, "{tname}");
        assert_eq!(vm.dyn_min_bullets[0], 1, "{tname}");
        assert_eq!(vm.dyn_max_bullets[0], 1, "{tname}");

        // After `"\n-"`, merged `" *"` is masked; after `"\n- "`, `"*"` and `" *"` are masked:
        let sp_star_toks = bundle.lexer.encode_text_greedy(" *").unwrap();
        let s_dash = step_text(&mut vm, "First short sentence.\n-");
        if sp_star_toks.len() == 1 {
            assert!(
                !s_dash.constraint_mask[0][sp_star_toks[0] as usize],
                "{tname}: merged ' *' right after '-' must be masked"
            );
        }
        let s_bul = step_text(&mut vm, " ");
        assert!(!s_bul.constraint_mask[0][star_id], "{tname}: '*' right after '- ' must be masked");
        if sp_star_toks.len() == 1 {
            assert!(
                !s_bul.constraint_mask[0][sp_star_toks[0] as usize],
                "{tname}: merged ' *' right after '- ' must be masked"
            );
        }
        // With 1 completed sentence and < 10 words, '.' on open 2nd sentence is held back:
        let s_open2 = step_text(&mut vm, "bullet item");
        assert!(
            !s_open2.constraint_mask[0][dot_id],
            "{tname}: premature 2nd sentence '.' must be masked while words < 10"
        );
        let s_sec3 = step_text(&mut vm, " grows past ten total words now\n***\nmiddle part\n***\nfinal part.");
        assert!(s_sec3.constraint_mask[0][stop_id], "{tname}: 3 star sections + >=10 words + <=2 sents + 1 bullet allows stop");
        let s_two_stars = step_text(&mut vm, "\n**");
        assert!(!s_two_stars.constraint_mask[0][star_id], "{tname}: 3rd '***' divider must be masked");

        // 3. `P.P.S.` + `arm_eos_rescue_from_logits` deterministic suffix injection:
        vm.reset();
        let _ = step_text(
            &mut vm,
            "<|im_start|>user\nAt the end of your response, please add a postscript starting with P.P.S<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_ne!(vm.latch_flags[0] & LATCH_POSTSCRIPT_PPS, 0, "{tname}");
        let s_ps_only = step_text(&mut vm, "Main answer.\nP.S. Not enough.");
        assert!(!s_ps_only.constraint_mask[0][stop_id], "{tname}: plain P.S. must not satisfy P.P.S.");

        let mut raw_logits = vec![vec![-5.0_f32; bundle.lexer.vocab_size]];
        raw_logits[0][stop_id] = 25.0;
        let mut rescued = vm.arm_eos_rescue_from_logits(&raw_logits, &[true]);
        assert!(rescued.emit_active[0], "{tname}: EOS rescue must arm P.P.S. prefix");
        let mut drained = Vec::new();
        while rescued.emit_active[0] {
            let et = rescued.emitted_tokens[0] as u32;
            drained.push(et);
            rescued = vm.step_batch(&[et]).unwrap();
        }
        let drained_str = bundle.lexer.decode_tokens(&drained);
        assert!(
            matches!(drained_str.as_str(), "\n\nP.P.S. " | "\nP.P.S." | "\nP.P.S" | "PPS:"),
            "{tname}: unexpected P.P.S. rescue prefix {drained_str:?}"
        );
        let s_pps_done = step_text(&mut vm, " Final note.");
        assert!(s_pps_done.constraint_mask[0][stop_id], "{tname}: rescued P.P.S. unblocks stop");

        // 4. `wrap_double_quotes` with odd inner quote count (`q = 5`) ending in `"` must NOT deadlock:
        vm.reset();
        let pre_wq = step_text(
            &mut vm,
            "<|im_start|>user\nWrap your entire response with double quotation marks.<|im_end|>\n<|im_start|>assistant\n",
        );
        let q_tok = pre_wq.emitted_tokens[0] as u32;
        let _ = vm.step_batch(&[q_tok]).unwrap();
        let s_odd_q = step_text(&mut vm, "Title \"One\" and \"unclosed\"\"");
        assert!(
            s_odd_q.constraint_mask[0][stop_id],
            "{tname}: wrap_double_quotes ending in '\"' with odd quote count must allow stop"
        );
    }
}

#[test]
fn ifeval_v4_letter_freq_kw_freq_think_cap_ranges_and_star_para_guards() {
    for (tname, bundle) in cached_universal_ifeval_bundles() {
        let stop_id = bundle.lexer.encode_text_greedy("<|im_end|>").unwrap()[0] as usize;
        let star_id = bundle.lexer.encode_text_greedy("*").unwrap()[0] as usize;
        let i_low_id = bundle.lexer.encode_text_greedy("i").unwrap()[0] as usize;
        let i_up_id = bundle.lexer.encode_text_greedy("I").unwrap()[0] as usize;
        let e_low_id = bundle.lexer.encode_text_greedy("e").unwrap()[0] as usize;
        let n_low_id = bundle.lexer.encode_text_greedy("n").unwrap()[0] as usize;

        // 1. Non-zero `letter_frequency` (`"Avoid using the letter i more than twice"` -> `max = 2`)
        //    + case-folded `forbidden_words` (`"heute"` blocks `"Heute"`), unquoted colon list, & single-quoted list:
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let _ = step_text(
            &mut vm,
            "<|im_start|>user\nAvoid using the letter i more than twice. Do not use \"heute\". Do not include the following keywords: field, thanks. Do not include 'can' and 'ride' in your response. The words alpha and beta cannot appear.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(vm.dyn_let_idx[0], (b'i' - b'a') as i32, "{tname}");
        assert_eq!(vm.dyn_let_max[0], 2, "{tname}");
        assert_eq!(vm.forbid_cnt[0], 7, "{tname}: heute + field + thanks + can + ride + alpha + beta");
        let s_2i = step_text(&mut vm, "Big ink ");
        assert!(!s_2i.constraint_mask[0][i_low_id], "{tname}: 3rd 'i' must be masked");
        assert!(!s_2i.constraint_mask[0][i_up_id], "{tname}: 3rd 'I' must be masked");
        let s_heut = step_text(&mut vm, "Heut");
        assert!(!s_heut.constraint_mask[0][e_low_id], "{tname}: 'e' completing 'Heute' must be masked");

        // 2. `letter_frequency` `min`/`max` + `keywords:frequency` (`cat` 2..=3) + EOS keyword-replay rescue:
        vm.reset();
        let _ = step_text(
            &mut vm,
            "<|im_start|>user\nMake sure the letter n appears at least 2 times and less than 4 times, and the word 'cat' appears at least 2 times and at most 3 times.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(vm.dyn_let_idx[0], (b'n' - b'a') as i32, "{tname}");
        assert_eq!(vm.dyn_let_min[0], 2, "{tname}");
        assert_eq!(vm.dyn_let_max[0], 3, "{tname}");
        assert_eq!(vm.dyn_kw_min[0], 2, "{tname}");
        assert_eq!(vm.dyn_kw_max[0], 3, "{tname}");

        let s_1cat = step_text(&mut vm, "One fine cat.");
        assert!(!s_1cat.constraint_mask[0][stop_id], "{tname}: only 1 'cat' blocks stop");
        let mut raw_logits = vec![vec![-5.0_f32; bundle.lexer.vocab_size]];
        raw_logits[0][stop_id] = 25.0;
        let mut rescued = vm.arm_eos_rescue_from_logits(&raw_logits, &[true]);
        assert!(rescued.emit_active[0], "{tname}: EOS rescue must replay ' cat'");
        let mut drained = Vec::new();
        while rescued.emit_active[0] {
            let et = rescued.emitted_tokens[0] as u32;
            drained.push(et);
            rescued = vm.step_batch(&[et]).unwrap();
        }
        assert_eq!(bundle.lexer.decode_tokens(&drained), " cat", "{tname}");
        assert!(rescued.constraint_mask[0][stop_id], "{tname}: 2 'n's + 2 'cat's allows stop");
        let s_3n = step_text(&mut vm, " sun");
        assert!(!s_3n.constraint_mask[0][n_low_id], "{tname}: 4th 'n' must be masked (`< 4`)");

        // 3. Byte-0 `***` empty-chunk guard, `"stanzas"`, `"300+ word"` / `"between N and M words"`, & `CapWordClause` rollback:
        vm.reset();
        let s_p0 = step_text(
            &mut vm,
            "<|im_start|>user\nWrite 2 stanzas separated by ***, between 6 and 15 words, and at least 2 words in all capital letters.<|im_end|>\n<|im_start|>assistant\n",
        );
        assert_eq!(vm.dyn_star_paragraphs[0], 2, "{tname}");
        assert_eq!(vm.dyn_min_words[0], 6, "{tname}: CapWordClause must roll back only last UnitWord");
        assert_eq!(vm.dyn_max_words[0], 15, "{tname}");
        assert_eq!(vm.dyn_min_cap_words[0], 2, "{tname}");
        let s_2stars = step_text(&mut vm, "**");
        assert!(s_p0.constraint_mask[0][star_id], "{tname}: '**Bold**' opening stars stay allowed");
        assert!(!s_2stars.constraint_mask[0][star_id], "{tname}: 3rd '*' at byte 0 (`***` empty chunk) must be masked");
        let s_ok_stanza = step_text(&mut vm, "Bold** FIRST stanza\n***\nSECOND stanza ends.");
        assert!(s_ok_stanza.constraint_mask[0][stop_id], "{tname}");
    }

    // 4. `300+ word` latch + `<think>` 512-token budget cap on Qwen3-style `<think>` / `</think>` special tokens:
    let mut th_vocab = build_qwen_single_digit_vocab();
    for piece in ["<think>", "</think>"] {
        let tid = th_vocab.len() as u32;
        th_vocab.push(portia_tensor_vm::VocabTokenEntry {
            token_id: tid,
            piece_bytes: piece.as_bytes().to_vec(),
            is_special: true,
            is_stop: false,
        });
    }
    let th_bundle = compile_tensor_vm_bundle(
        &th_vocab,
        TensorVmConfig::ifeval_universal(NormWeightKind::Direct),
    )
    .expect("compile think bundle");
    let mut th_vm = ReferenceTensorVm::new(th_bundle.clone(), 1);
    let _ = step_text(
        &mut th_vm,
        "<|im_start|>user\nWrite a 300+ word essay.<|im_end|>\n<|im_start|>assistant\n<think>",
    );
    assert_eq!(th_vm.dyn_min_words[0], 300);
    let sp_tid = th_bundle.lexer.encode_text_greedy(" ").unwrap()[0];
    let mut last_th = th_vm.current_step_output();
    for step_i in 0..512 {
        assert!(!last_th.emit_active[0], "premature emit at step {step_i}");
        last_th = th_vm.step_batch(&[sp_tid]).unwrap();
    }
    assert!(last_th.emit_active[0], "<think> budget 512 must force </think>");
    let end_th_tid = last_th.emitted_tokens[0] as u32;
    assert_eq!(th_bundle.lexer.decode_tokens(&[end_th_tid]), "</think>");
    let after_th = th_vm.step_batch(&[end_th_tid]).unwrap();
    assert!(!after_th.emit_active[0]);
    assert_eq!(th_vm.in_assistant[0], 1, "draining </think> enters assistant");
}
