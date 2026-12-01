//! A shift handover describes operational changes directly. Amounts and actor names
//! come from the same premises as the reconciliation register.
use super::narrative::{Clause, Narrative};
use super::Language;

pub(super) fn say(n: &Narrative, clause: Clause<'_>) -> String {
    use Clause::*;
    let inc = n.incoming;
    let out = n.outgoing;
    let g = n.words.group;
    let u = n.words.unit;
    let qty = n.words.bundle;
    let id = n.words.reference;
    let one = n.one;
    match n.language {
        Language::En => match clause {
            Heading => "Shift handover.".into(),
            Opening(q) => format!("We started with {q}."),
            Credit(q) => format!("{inc} increased the total by {q}."),
            Debit(q) => format!("{out} reduced it by {q}."),
            GroupCredit(k,q) => format!("{inc} increased the total by {q} for each of {k} {g}."),
            GroupDebit(k,q) => format!("{out} reduced it by {q} for each of {k} {g}."),
            RateCredit(k,q) => format!("{inc} added {q} per hundred {g}, prorated over {k} {g}."),
            Conversion(k) => format!("Here, one {one} is {k} {u}."),
            Extra(q) => format!("A later change increased the total by another {q}."),
            Split(k) => format!("Divide what's left equally between {k} teams."),
            Retain(k) => format!("The next shift gets {k}% of what's left."),
            Reference(k) => format!("The team used {id}: {k}."),
            NetQuestion => format!("What is the net total now in {qty}?"),
            ShareQuestion => format!("How much does each team get, in {qty}?"),
            RetainedQuestion => format!("How much does the next shift get, in {qty}?"),
        },
        Language::Es => match clause {
            Heading => "Relevo de turno.".into(),
            Opening(q) => format!("Empezamos con {q}."),
            Credit(q) => format!("Por «{inc}», el total aumentó en {q}."),
            Debit(q) => format!("Por «{out}», disminuyó en {q}."),
            GroupCredit(k,q) => format!("Por «{inc}», el total aumentó en {q} por grupo ({k} {g} en total)."),
            GroupDebit(k,q) => format!("Por «{out}», disminuyó en {q} por grupo ({k} {g} en total)."),
            RateCredit(k,q) => format!("«{inc}» aporta {q} por cada cien {g}, en proporción a los {k} del turno."),
            Conversion(k) => format!("La equivalencia es 1 {one} = {k} {u}."),
            Extra(q) => format!("Luego se sumaron otros {q}."),
            Split(k) => format!("Lo que queda se reparte por igual entre {k} equipos."),
            Retain(k) => format!("Al siguiente turno le corresponde el {k}% de lo que queda."),
            Reference(k) => format!("El equipo usó esta referencia ({id}): {k}."),
            NetQuestion => format!("¿Cuál es el total neto ahora, en {qty}?"),
            ShareQuestion => format!("¿Cuánto recibe cada equipo, en {qty}?"),
            RetainedQuestion => format!("¿Cuánto recibe el siguiente turno, en {qty}?"),
        },
        Language::Fr => match clause {
            Heading => "Relève d’équipe.".into(),
            Opening(q) => format!("Au départ, nous avions {q}."),
            Credit(q) => format!("« {inc} » a fait augmenter le total de {q}."),
            Debit(q) => format!("« {out} » l’a fait baisser de {q}."),
            GroupCredit(k,q) => format!("Pour « {inc} », la hausse est de {q} par groupe, sur {k} {g}."),
            GroupDebit(k,q) => format!("Pour « {out} », la baisse est de {q} par groupe, sur {k} {g}."),
            RateCredit(k,q) => format!("« {inc} » ajoute {q} pour un lot de cent {g}, au prorata des {k} concernés."),
            Conversion(k) => format!("Ici, 1 {one} équivaut à {k} {u}."),
            Extra(q) => format!("Une dernière modification a ajouté {q}."),
            Split(k) => format!("Le reste est réparti à parts égales entre {k} équipes."),
            Retain(k) => format!("L’équipe suivante reçoit {k} % du reste."),
            Reference(k) => format!("La référence utilisée est « {id} » : {k}."),
            NetQuestion => format!("Quel est le total net à présent, en {qty} ?"),
            ShareQuestion => format!("Combien revient à chaque équipe, en {qty} ?"),
            RetainedQuestion => format!("Combien revient à la prochaine équipe, en {qty} ?"),
        },
        Language::De => match clause {
            Heading => "Schichtübergabe.".into(),
            Opening(q) => format!("Zu Beginn hatten wir {q}."),
            Credit(q) => format!("Durch „{inc}“ stieg die Gesamtmenge um {q}."),
            Debit(q) => format!("Durch „{out}“ sank sie um {q}."),
            GroupCredit(k,q) => format!("„{inc}“ erhöhte die Menge um je {q} ({k} {g})."),
            GroupDebit(k,q) => format!("„{out}“ verringerte die Menge um je {q} ({k} {g})."),
            RateCredit(k,q) => format!("„{inc}“ brachte {q} pro hundert {g}. Bei {k} gilt der anteilige Wert."),
            Conversion(k) => format!("Hier gilt: 1 {one} = {k} {u}."),
            Extra(q) => format!("Später kamen weitere {q} hinzu."),
            Split(k) => format!("Der Rest wird gleichmäßig auf {k} Teams verteilt."),
            Retain(k) => format!("Die nächste Schicht bekommt {k} Prozent des Rests."),
            Reference(k) => format!("Als Kennung verwendete das Team „{id}“: {k}."),
            NetQuestion => format!("Wie groß ist die Nettomenge jetzt in {qty}?"),
            ShareQuestion => format!("Wie viel erhält jedes Team in {qty}?"),
            RetainedQuestion => format!("Wie viel erhält die nächste Schicht in {qty}?"),
        },
        Language::Ja => match clause {
            Heading => "交代時の申し送り。".into(),
            Opening(q) => format!("開始時点は{q}だった。"),
            Credit(q) => format!("「{inc}」で全体が{q}増えた。"),
            Debit(q) => format!("「{out}」で{q}減った。"),
            GroupCredit(k,q) => format!("「{inc}」では{k}組の{g}について、各組{q}ずつ増えた。"),
            GroupDebit(k,q) => format!("「{out}」では{k}組の{g}について、各組{q}ずつ減った。"),
            RateCredit(k,q) => format!("「{inc}」の増加量は{g}百組当たり{q}で、対象の{k}組分を比例計算する。"),
            Conversion(k) => format!("ここでは1{one}は{k}{u}に相当する。"),
            Extra(q) => format!("その後、さらに{q}増えた。"),
            Split(k) => format!("残った量を{k}チームで均等に分ける。"),
            Retain(k) => format!("次の班は残りの{k}％を引き継ぐ。"),
            Reference(k) => format!("使った{id}は{k}。"),
            NetQuestion => format!("差し引き後の合計は何{qty}になるか。"),
            ShareQuestion => format!("各チームの分は何{qty}か。"),
            RetainedQuestion => format!("次の班が引き継ぐのは何{qty}か。"),
        },
        Language::Zh => match clause {
            Heading => "交接班记录。".into(),
            Opening(q) => format!("开始时有{q}。"),
            Credit(q) => format!("“{inc}”使总量增加了{q}。"),
            Debit(q) => format!("“{out}”使总量减少了{q}。"),
            GroupCredit(k,q) => format!("“{inc}”涉及{k}组{g}，每组增加{q}。"),
            GroupDebit(k,q) => format!("“{out}”涉及{k}组{g}，每组减少{q}。"),
            RateCredit(k,q) => format!("“{inc}”每百组{g}增加{q}，本班的{k}组按比例计算。"),
            Conversion(k) => format!("此处1{one}等于{k}{u}。"),
            Extra(q) => format!("后来又增加了{q}。"),
            Split(k) => format!("剩余的量由{k}个小组平分。"),
            Retain(k) => format!("下一班接手剩余量的{k}%。"),
            Reference(k) => format!("当班使用的{id}是{k}。"),
            NetQuestion => format!("现在的净总量是多少{qty}？"),
            ShareQuestion => format!("每个小组分得多少{qty}？"),
            RetainedQuestion => format!("下一班接手多少{qty}？"),
        }
    }
}
