use super::*;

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
