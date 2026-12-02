use super::*;

// Stems of the group and identifier nouns in the partition inventories, in locale
// order. Looking for these declared content stems in the opposite *rendered*
// vocabulary also checks compounds and scripts without whitespace boundaries.
fn content_stems(domain: Domain, language: Language) -> (&'static str, &'static str) {
    let stems = match domain {
        Domain::CloudUsageAndBilling => [
            ("virtual", "invoice"),
            ("virtual", "factur"),
            ("virtuell", "factur"),
            ("virtuell", "rechnung"),
            ("仮想", "請求書"),
            ("虚拟", "发票"),
        ],
        Domain::WarehouseAndFreight => [
            ("pallet", "dock"),
            ("palé", "muelle"),
            ("palett", "quai"),
            ("palett", "rampen"),
            ("パレット", "搬入口"),
            ("托盘", "装货口"),
        ],
        Domain::ClinicalAndLabReagents => [
            ("assay", "vial"),
            ("ensayo", "vial"),
            ("dosage", "flacon"),
            ("testplatt", "ampull"),
            ("検査プレート", "試薬瓶"),
            ("检测板", "试剂瓶"),
        ],
        Domain::FleetAndTransitDispatch => [
            ("relief", "depot"),
            ("refuerzo", "dársena"),
            ("renfort", "dépôt"),
            ("ersatzlin", "stellplatz"),
            ("代行", "車庫"),
            ("接驳", "车库"),
        ],
        Domain::BatchManufacturing => [
            ("wafer", "etcher"),
            ("oblea", "grabadora"),
            ("tranche", "graveuse"),
            ("wafer", "ätzanlag"),
            ("ウエハー", "エッチャー"),
            ("晶圆", "刻蚀"),
        ],
        Domain::TreasuryAndSettlement => [
            ("wire", "clearing"),
            ("transferen", "compensa"),
            ("virement", "compensa"),
            ("überweis", "clearing"),
            ("送金", "決済"),
            ("汇款", "清算"),
        ],
        Domain::SolarAndGridTelemetry => [
            ("inverter", "substation"),
            ("inversor", "subestación"),
            ("onduleur", "poste électrique"),
            ("wechselricht", "umspann"),
            ("インバーター", "変電"),
            ("逆变", "变电"),
        ],
        Domain::RetailPromotionsAndInventory => [
            ("display", "promotion"),
            ("expositor", "promoci"),
            ("présentoir", "promotion"),
            ("aktionsst", "aktionsc"),
            ("特設", "販促"),
            ("展架", "促销"),
        ],
        Domain::CadastralSurvey => [
            ("travers", "cairn"),
            ("poligonal", "mojón"),
            ("cheminement", "bornage"),
            ("polygonz", "grenzstein"),
            ("多角路線", "境界標"),
            ("导线", "界桩"),
        ],
        Domain::MusicEngraving => [
            ("instrumental", "rehearsal"),
            ("instrumental", "de sección"),
            ("instrumental", "répétition"),
            ("instrumental", "probenzeichen"),
            ("楽器声部", "練習記号"),
            ("器乐声部", "排练记号"),
        ],
        Domain::Bookbinding => [
            ("gathering", "collation"),
            ("cuadernill", "plegado"),
            ("cahier", "pliage"),
            ("buchlag", "falzsignatur"),
            ("折丁", "丁合"),
            ("书帖", "配帖"),
        ],
        Domain::Typesetting => [
            ("galley", "composing stick"),
            ("galerad", "componedor"),
            ("galée", "composteur"),
            ("satzschiff", "winkelhaken"),
            ("組版ゲラ", "植字ステッキ"),
            ("排字盘", "排字尺"),
        ],
    };
    stems[language_index(language)]
}

#[test]
fn partitions_do_not_share_declared_entity_stems_or_measurement_units() {
    for language in Language::ALL {
        for (origin, other) in [
            (Domain::FIT, Domain::DEV), (Domain::DEV, Domain::FIT),
            (Domain::FRESH, Domain::FIT), (Domain::FIT, Domain::FRESH),
            (Domain::FRESH, Domain::DEV), (Domain::DEV, Domain::FRESH),
        ] {
            for domain in origin {
                let source = vocabulary(domain, language);
                let (group_root, identifier_root) = content_stems(domain, language);
                assert!(source.group.to_lowercase().contains(group_root));
                assert!(source.reference.to_lowercase().contains(identifier_root));
                for held_out in other {
                    let dest = vocabulary(held_out, language);
                    let (inc, out) = domains::posting_labels(held_out, language_index(language));
                    let inventory = [
                        dest.setting,
                        dest.group,
                        dest.unit,
                        dest.bundle,
                        dest.reference,
                        inc,
                        out,
                    ]
                    .join(" ")
                    .to_lowercase();
                    for root in [group_root, identifier_root] {
                        assert!(
                            !inventory.contains(root),
                            "{root} leaks from {domain:?} into {held_out:?} in {language:?}"
                        );
                    }
                    let target_units =
                        [dest.unit, dest.bundle, one_bundle(held_out, language, dest)];
                    for unit in [
                        source.unit,
                        source.bundle,
                        one_bundle(domain, language, source),
                    ] {
                        assert!(
                            !target_units.contains(&unit),
                            "{unit} is shared in {language:?}"
                        );
                    }
                }
            }
        }
    }
}

fn numbers(prompt: &str) -> Vec<i64> {
    prompt
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

fn characters(prompt: &str) -> Vec<char> {
    let mut chars: Vec<_> = prompt.chars().collect();
    chars.sort_unstable();
    chars
}

#[test]
fn postings_conversion_and_references_are_observable_one_at_a_time() {
    let n = Operands {
        opening: 15,
        credit: 320,
        debit: 48,
        extra: 25,
        inbound_count: 4,
        outbound_count: 3,
        divisor: 7,
        percent: 75,
    };
    for domain in Domain::FIT.into_iter().chain(Domain::DEV).chain(Domain::FRESH) {
        for language in Language::ALL {
            let words = vocabulary(domain, language);
            let (credit, debit) = domains::posting_labels(domain, language_index(language));
            for framing in Framing::ALL {
                for (dag, skin) in ComputationDag::ALL.into_iter().flat_map(|dag| NarrativeSkin::ALL.map(|skin| (dag, skin))) {
                    let prompt = |debit_first, scaled, reference| {
                        render(
                            domain,
                            language,
                            framing,
                            skin,
                            dag,
                            &n,
                            debit_first,
                            scaled,
                            reference,
                        )
                    };
                    let normal = prompt(false, false, None);
                    let reordered = prompt(true, false, None);
                    assert!(normal.find(credit).unwrap() < normal.find(debit).unwrap());
                    assert!(reordered.find(debit).unwrap() < reordered.find(credit).unwrap());
                    assert_eq!(characters(&normal), characters(&reordered));

                    let scaled = prompt(false, true, None);
                    assert!(scaled.contains(words.unit));
                    assert!(numbers(&scaled).contains(&(n.debit * domain.conversion_factor())));
                    assert!(!numbers(&scaled).contains(&n.debit));
                    assert!(numbers(&normal).contains(&n.debit));
                    assert!(!normal.contains(words.reference));
                    let noisy = prompt(false, false, Some(21851));
                    assert!(noisy.contains(words.reference));
                    let mut noisy_numbers = numbers(&noisy);
                    noisy_numbers.retain(|n| *n != 21851);
                    assert_eq!(numbers(&normal), noisy_numbers);
                }
            }
        }
    }
}

#[test]
fn both_registers_omit_a_zero_opening_but_disclose_a_measured_opening() {
    let n = Operands { opening: 91, credit: 8, debit: 3, extra: 2, inbound_count: 4,
        outbound_count: 2, divisor: 2, percent: 25 };
    for language in Language::ALL {
        for skin in NarrativeSkin::ALL {
            let prompt = |n| render(Domain::CloudUsageAndBilling, language, Framing::Report,
                skin, ComputationDag::Accumulation, n, false, false, None);
            assert!(numbers(&prompt(&n)).contains(&91));
            let zero = Operands { opening: 0, ..n };
            assert!(!numbers(&prompt(&zero)).contains(&0));
        }
    }
}
