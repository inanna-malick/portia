//! Localized sentences for signed postings, group rates, and settlement. Numbers
//! arise only from the quantitative world, unit definition, or reference identifier.

use super::{DomainWords, Language, NarrativeSkin};

pub(super) struct Narrative {
    pub skin: NarrativeSkin,
    pub language: Language,
    pub words: DomainWords,
    pub one: &'static str,
    pub incoming: &'static str,
    pub outgoing: &'static str,
}

#[derive(Clone, Copy)]
pub(super) enum Clause<'a> {
    Heading,
    Opening(&'a str),
    Credit(&'a str),
    Debit(&'a str),
    GroupCredit(i64, &'a str),
    GroupDebit(i64, &'a str),
    RateCredit(i64, &'a str),
    Conversion(i64),
    Extra(&'a str),
    Split(i64),
    Retain(i64),
    Reference(i64),
    NetQuestion,
    ShareQuestion,
    RetainedQuestion,
}

impl Narrative {
    pub(super) fn amount(&self, n: i64, unit: &str) -> String {
        match self.language {
            Language::Ja | Language::Zh => format!("{n}{unit}"),
            _ => format!("{n} {unit}"),
        }
    }

    pub(super) fn say(&self, clause: Clause<'_>) -> String {
        if self.skin == NarrativeSkin::Handover { return super::handover::say(self, clause); }
        match self.language {
            Language::En => self.english(clause),
            Language::Es => self.spanish(clause),
            Language::Fr => self.french(clause),
            Language::De => self.german(clause),
            Language::Ja => self.japanese(clause),
            Language::Zh => self.mandarin(clause),
        }
    }

    fn english(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "Shift reconciliation.".into(),
            Clause::Opening(q) => format!("The running total of adjustments opened at {q}."),
            Clause::Credit(q) => format!("The entry for {inc} added {q}."),
            Clause::Debit(q) => format!("The entry for {out} deducted {q}."),
            Clause::GroupCredit(n, q) => format!("For {inc}, the clerk added {q} each for {n} {group}."),
            Clause::GroupDebit(n, q) => format!("For {out}, the clerk deducted {q} each for {n} {group}."),
            Clause::RateCredit(n, q) => format!("The entry for {inc} covers {n} {group}, credited proportionally at {q} per hundred."),
            Clause::Conversion(n) => format!("In these records, one {one} corresponds to {n} {unit}."),
            Clause::Extra(q) => format!("A separate adjustment added another {q}."),
            Clause::Split(n) => format!("The net balance was divided into {n} equal shares."),
            Clause::Retain(n) => format!("The amount carried forward is {n}% of the resulting balance."),
            Clause::Reference(v) => format!("The slip also lists the {reference} as {v}."),
            Clause::NetQuestion => format!("What is the closing net adjustment in {bundle}?"),
            Clause::ShareQuestion => format!("What net amount is booked to each share, in {bundle}?"),
            Clause::RetainedQuestion => format!("How much is carried forward, in {bundle}?"),
        }
    }

    fn spanish(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "Conciliación del turno.".into(),
            Clause::Opening(q) => format!("El saldo inicial de los ajustes era de {q}."),
            Clause::Credit(q) => format!("La partida «{inc}» suma {q}."),
            Clause::Debit(q) => format!("La partida «{out}» resta {q}."),
            Clause::GroupCredit(n, q) => format!("En «{inc}» figuran {n} {group}, con un abono de {q} por grupo."),
            Clause::GroupDebit(n, q) => format!("En «{out}» figuran {n} {group}, con un cargo de {q} por grupo."),
            Clause::RateCredit(n, q) => format!("En «{inc}» figuran {n} {group}. El abono es proporcional, a razón de {q} por cada cien."),
            Clause::Conversion(n) => format!("La equivalencia usada en el registro es 1 {one} = {n} {unit}."),
            Clause::Extra(q) => format!("Un ajuste independiente añade {q} más."),
            Clause::Split(n) => format!("El saldo neto se reparte en {n} partes iguales."),
            Clause::Retain(n) => format!("Al siguiente período se traslada el {n}% del saldo resultante."),
            Clause::Reference(v) => format!("En el comprobante también consta «{reference}», con el valor {v}."),
            Clause::NetQuestion => format!("¿Cuál es el ajuste neto final en {bundle}?"),
            Clause::ShareQuestion => format!("¿Qué cantidad corresponde a una parte, expresada en {bundle}?"),
            Clause::RetainedQuestion => format!("¿Qué cantidad se traslada, expresada en {bundle}?"),
        }
    }

    fn french(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "Rapprochement de fin de service.".into(),
            Clause::Opening(q) => format!("Au départ, le cumul des mouvements s’élevait à {q}."),
            Clause::Credit(q) => format!("La rubrique « {inc} » ajoute {q}."),
            Clause::Debit(q) => format!("La rubrique « {out} » déduit {q}."),
            Clause::GroupCredit(n, q) => format!("Pour « {inc} », le registre compte {n} {group}, avec un crédit de {q} par groupe."),
            Clause::GroupDebit(n, q) => format!("Pour « {out} », le registre compte {n} {group}, avec un débit de {q} par groupe."),
            Clause::RateCredit(n, q) => format!("L’écriture « {inc} » porte sur {n} {group}. Le crédit est proportionnel, à raison de {q} par centaine."),
            Clause::Conversion(n) => format!("Le registre utilise l’équivalence 1 {one} = {n} {unit}."),
            Clause::Extra(q) => format!("Une régularisation distincte ajoute encore {q}."),
            Clause::Split(n) => format!("Le solde net est réparti en {n} parts égales."),
            Clause::Retain(n) => format!("Le montant reporté représente {n} % du solde obtenu."),
            Clause::Reference(v) => format!("Le bordereau porte aussi la mention « {reference} » suivie de {v}."),
            Clause::NetQuestion => format!("Quelle est la variation nette finale, en {bundle} ?"),
            Clause::ShareQuestion => format!("Quelle quantité revient à une part, en {bundle} ?"),
            Clause::RetainedQuestion => format!("Quelle quantité est reportée, en {bundle} ?"),
        }
    }

    fn german(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "Abrechnung zum Schichtende.".into(),
            Clause::Opening(q) => format!("Der laufende Saldo der Änderungen beginnt bei {q}."),
            Clause::Credit(q) => format!("Unter „{inc}“ wurden {q} gutgeschrieben."),
            Clause::Debit(q) => format!("Unter „{out}“ wurden {q} abgezogen."),
            Clause::GroupCredit(n, q) => format!("Unter „{inc}“ sind {n} {group} erfasst, mit einer Gutschrift von jeweils {q}."),
            Clause::GroupDebit(n, q) => format!("Unter „{out}“ sind {n} {group} erfasst, mit einem Abzug von jeweils {q}."),
            Clause::RateCredit(n, q) => format!("Unter „{inc}“ sind {n} {group} erfasst. Die anteilige Gutschrift beträgt {q} je hundert."),
            Clause::Conversion(n) => format!("Für die Buchung gilt die Umrechnung 1 {one} = {n} {unit}."),
            Clause::Extra(q) => format!("Eine getrennte Korrekturbuchung schreibt weitere {q} gut."),
            Clause::Split(n) => format!("Der Nettosaldo wird in {n} gleich große Anteile aufgeteilt."),
            Clause::Retain(n) => format!("Vom errechneten Saldo werden {n} % in die nächste Periode übertragen."),
            Clause::Reference(v) => format!("Auf dem Beleg steht außerdem unter „{reference}“ die Nummer {v}."),
            Clause::NetQuestion => format!("Wie hoch ist die Nettoänderung am Ende, gemessen in {bundle}?"),
            Clause::ShareQuestion => format!("Welche Menge entfällt auf einen Anteil, gemessen in {bundle}?"),
            Clause::RetainedQuestion => format!("Welche Menge wird übertragen, gemessen in {bundle}?"),
        }
    }

    fn japanese(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "勤務終了時の照合記録。".into(),
            Clause::Opening(q) => format!("調整分の累計は{q}から始まった。"),
            Clause::Credit(q) => format!("「{inc}」の項目で{q}を加算した。"),
            Clause::Debit(q) => format!("「{out}」の項目で{q}を差し引いた。"),
            Clause::GroupCredit(n, q) => format!("「{inc}」の対象となる{group}の数は{n}で、それぞれ{q}を加算した。"),
            Clause::GroupDebit(n, q) => format!("「{out}」の対象となる{group}の数は{n}で、それぞれ{q}を差し引いた。"),
            Clause::RateCredit(n, q) => format!("「{inc}」の対象となる{group}の数は{n}だった。加算量はその数に比例し、100当たり{q}とする。"),
            Clause::Conversion(n) => format!("この帳簿では1{one}を{n}{unit}として換算する。"),
            Clause::Extra(q) => format!("別の調整伝票でさらに{q}を加算した。"),
            Clause::Split(n) => format!("差し引き後の残高を{n}等分した。"),
            Clause::Retain(n) => format!("差し引き後の残高の{n}%を次期に繰り越す。"),
            Clause::Reference(v) => format!("伝票に記載された{reference}は{v}だった。"),
            Clause::NetQuestion => format!("最終的な調整分の合計を{bundle}単位で求めるといくらか。"),
            Clause::ShareQuestion => format!("等分した一口分は{bundle}単位でいくらか。"),
            Clause::RetainedQuestion => format!("繰越量は{bundle}単位でいくらか。"),
        }
    }

    fn mandarin(&self, clause: Clause<'_>) -> String {
        let DomainWords {
            group,
            unit,
            bundle,
            reference,
            ..
        } = self.words;
        let (inc, out, one) = (self.incoming, self.outgoing, self.one);
        match clause {
            Clause::Heading => "交班核对记录。".into(),
            Clause::Opening(q) => format!("期初累计调整量为{q}。"),
            Clause::Credit(q) => format!("“{inc}”一项计入{q}。"),
            Clause::Debit(q) => format!("“{out}”一项扣除{q}。"),
            Clause::GroupCredit(n, q) => format!("“{inc}”项下的{group}数量为{n}，每组计入{q}。"),
            Clause::GroupDebit(n, q) => format!("“{out}”项下的{group}数量为{n}，每组扣除{q}。"),
            Clause::RateCredit(n, q) => {
                format!("“{inc}”项下的{group}数量为{n}，按照每百组{q}的比例计入。")
            }
            Clause::Conversion(n) => format!("本账簿按1{one}相当于{n}{unit}换算。"),
            Clause::Extra(q) => format!("另一张调整单又计入了{q}。"),
            Clause::Split(n) => format!("将净结余平均分成{n}份。"),
            Clause::Retain(n) => format!("将净结余的{n}%结转到下期。"),
            Clause::Reference(v) => format!("凭单上登记的{reference}为{v}。"),
            Clause::NetQuestion => format!("以{bundle}为单位，最终的净调整量是多少？"),
            Clause::ShareQuestion => format!("以{bundle}为单位，每份分到多少？"),
            Clause::RetainedQuestion => format!("以{bundle}为单位，结转量是多少？"),
        }
    }
}
