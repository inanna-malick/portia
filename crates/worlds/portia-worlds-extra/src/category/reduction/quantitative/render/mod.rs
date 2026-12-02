//! Render operational bookings from their typed operands. The two postings are independent
//! clauses so changing their order changes only the order, including for grouped postings.

mod domains;
mod narrative;
mod handover;

use super::{ComputationDag, Domain, Framing, Language, NarrativeSkin, Operands};
use domains::DomainWords;
use narrative::{Clause, Narrative};

fn vocabulary(domain: Domain, language: Language) -> DomainWords {
    let words = match domain {
        Domain::CloudUsageAndBilling => domains::CLOUD,
        Domain::WarehouseAndFreight => domains::FREIGHT,
        Domain::ClinicalAndLabReagents => domains::CLINICAL,
        Domain::FleetAndTransitDispatch => domains::TRANSIT,
        Domain::BatchManufacturing => domains::MANUFACTURING,
        Domain::TreasuryAndSettlement => domains::TREASURY,
        Domain::SolarAndGridTelemetry => domains::SOLAR,
        Domain::RetailPromotionsAndInventory => domains::RETAIL,
        Domain::CadastralSurvey => domains::SURVEY,
        Domain::MusicEngraving => domains::MUSIC,
        Domain::Bookbinding => domains::BINDING,
        Domain::Typesetting => domains::TYPESETTING,
    };
    words[language_index(language)]
}

fn language_index(language: Language) -> usize {
    match language {
        Language::En => 0,
        Language::Es => 1,
        Language::Fr => 2,
        Language::De => 3,
        Language::Ja => 4,
        Language::Zh => 5,
    }
}

fn one_bundle(domain: Domain, language: Language, words: DomainWords) -> &'static str {
    match (domain, language) {
        (Domain::BatchManufacturing, Language::En) => "inspection tray",
        (Domain::BatchManufacturing, Language::Es) => "bandeja de inspección",
        (Domain::BatchManufacturing, Language::Fr) => "plateau de contrôle",
        (Domain::BatchManufacturing, Language::De) => "Prüftray",
        (Domain::TreasuryAndSettlement, Language::En | Language::Fr) => "dollar",
        (Domain::TreasuryAndSettlement, Language::Es) => "dólar",
        (Domain::RetailPromotionsAndInventory, Language::En) => "case",
        (Domain::RetailPromotionsAndInventory, Language::Es) => "caja de bebida",
        (Domain::RetailPromotionsAndInventory, Language::Fr) => "caisse de boissons",
        (Domain::RetailPromotionsAndInventory, Language::De) => "Getränkekiste",
        (Domain::CadastralSurvey, Language::En) => "chain",
        (Domain::CadastralSurvey, Language::Es) => "cadena de agrimensor",
        (Domain::CadastralSurvey, Language::Fr) => "chaîne d’arpenteur",
        (Domain::CadastralSurvey, Language::De) => "Messkette",
        (Domain::MusicEngraving, Language::En) => "semibreve",
        (Domain::MusicEngraving, Language::Es) => "redonda",
        (Domain::MusicEngraving, Language::Fr) => "ronde",
        (Domain::MusicEngraving, Language::De) => "ganze Note",
        (Domain::Bookbinding, Language::En) => "quire",
        (Domain::Bookbinding, Language::Es) => "mano de papel",
        (Domain::Bookbinding, Language::Fr) => "main de papier",
        (Domain::Typesetting, Language::En) => "point",
        (Domain::Typesetting, Language::Es) => "punto tipográfico",
        (Domain::Typesetting, Language::Fr) => "point typographique",
        (Domain::Typesetting, Language::De) => "Satzpunkt",
        _ => words.bundle,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render(
    domain: Domain,
    language: Language,
    framing: Framing,
    skin: NarrativeSkin,
    dag: ComputationDag,
    n: &Operands,
    debit_first: bool,
    scaled: bool,
    distractor: Option<i64>,
) -> String {
    let words = vocabulary(domain, language);
    let one = one_bundle(domain, language, words);
    let (incoming, outgoing) = domains::posting_labels(domain, language_index(language));
    let narrative = Narrative {
        skin,
        language,
        words,
        one,
        incoming,
        outgoing,
    };
    let amount = |value| narrative.amount(value, if value == 1 { one } else { words.bundle });

    let credit = match dag {
        ComputationDag::TwoBranchDifference | ComputationDag::EqualLot => {
            narrative.say(Clause::GroupCredit(n.inbound_count, &amount(n.credit)))
        }
        ComputationDag::RateScaling => {
            narrative.say(Clause::RateCredit(n.inbound_count, &amount(n.credit)))
        }
        ComputationDag::Accumulation | ComputationDag::SignedLedger | ComputationDag::Retention => {
            narrative.say(Clause::Credit(&amount(n.credit)))
        }
    };
    let debit_amount = if scaled {
        narrative.amount(n.debit * domain.conversion_factor(), words.unit)
    } else {
        amount(n.debit)
    };
    let debit = if dag == ComputationDag::TwoBranchDifference {
        narrative.say(Clause::GroupDebit(n.outbound_count, &debit_amount))
    } else {
        narrative.say(Clause::Debit(&debit_amount))
    };
    let question = match dag {
        ComputationDag::EqualLot => narrative.say(Clause::ShareQuestion),
        ComputationDag::Retention => narrative.say(Clause::RetainedQuestion),
        _ => narrative.say(Clause::NetQuestion),
    };
    let mut clauses = Vec::with_capacity(10);
    if framing == Framing::Report {
        clauses.push(narrative.say(Clause::Heading));
    }
    clauses.push(words.setting.to_string());
    if framing == Framing::Question {
        clauses.push(question.clone());
    }
    if n.opening != 0 { clauses.push(narrative.say(Clause::Opening(&amount(n.opening)))); }
    if scaled {
        clauses.push(narrative.say(Clause::Conversion(domain.conversion_factor())));
    }
    if debit_first {
        clauses.extend([debit, credit]);
    } else {
        clauses.extend([credit, debit]);
    }
    match dag {
        ComputationDag::Accumulation => {
            clauses.push(narrative.say(Clause::Extra(&amount(n.extra))))
        }
        ComputationDag::EqualLot => clauses.push(narrative.say(Clause::Split(n.divisor))),
        ComputationDag::Retention => clauses.push(narrative.say(Clause::Retain(n.percent))),
        _ => {}
    }
    if let Some(number) = distractor {
        clauses.push(narrative.say(Clause::Reference(number)));
    }
    if framing == Framing::Report {
        clauses.push(question);
    }
    let separator = match language {
        Language::Ja | Language::Zh => "",
        _ => " ",
    };
    clauses.join(separator)
}

#[cfg(test)]
mod tests;
