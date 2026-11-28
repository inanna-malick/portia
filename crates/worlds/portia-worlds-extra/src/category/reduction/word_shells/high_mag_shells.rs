//! High-magnitude (`10^4..10^7` `GSM-Hard` band) technical & scientific ontology shell bank
//! (`360` deterministic templates = `2` partitions × `6` languages × `5` framings × `6` DAG shapes).

use std::sync::OnceLock;

use super::{
    validate_word_problem_shell_bank, WordProblemDagShape, WordProblemFraming, WordProblemShell,
    WordProblemShellBank, WordShellLanguage, LUNA_WORD_SHELL_BANK_SCHEMA_VERSION,
};
use crate::category::tape::CategoryPartition;

static EMBEDDED_HIGH_MAG_BANK: OnceLock<WordProblemShellBank> = OnceLock::new();

const FIT_EN_CONT: [&str; 6] = ["ingestors", "correlators", "multiplexers", "quantizers", "accumulators", "digitizers"];
const FIT_EN_UNIT: [&str; 6] = ["datagrams", "kilobytes", "nanoseconds", "microcents", "photoelectrons", "wavepackets"];
const FIT_EN_AUX: [&str; 6] = ["thermocouples", "oscilloscopes", "collimators", "chronographs", "attenuators", "preamplifiers"];
const DEV_EN_CONT: [&str; 6] = ["aggregators", "demodulators", "synthesizers", "scintillators", "transceivers", "channelizers"];
const DEV_EN_UNIT: [&str; 6] = ["picoseconds", "femtojoules", "millicredits", "terabits", "millivolts", "kilohertz"];
const DEV_EN_AUX: [&str; 6] = ["pyrometers", "actinometers", "waveguides", "optocouplers", "circulators", "duplexers"];

fn localized_triple(
    partition: CategoryPartition,
    lang: WordShellLanguage,
    c_idx: usize,
    u_idx: usize,
    a_idx: usize,
) -> (&'static str, &'static str, &'static str) {
    let is_fit = partition == CategoryPartition::CalibrationFit;
    match (lang, is_fit) {
        (WordShellLanguage::En, true) => (FIT_EN_CONT[c_idx], FIT_EN_UNIT[u_idx], FIT_EN_AUX[a_idx]),
        (WordShellLanguage::En, false) => (DEV_EN_CONT[c_idx], DEV_EN_UNIT[u_idx], DEV_EN_AUX[a_idx]),
        (WordShellLanguage::Es, true) => (
            ["colectores", "correladores", "multiplexores", "cuantificadores", "acumuladores", "digitalizadores"][c_idx],
            ["datagramas", "kilobytes", "nanosegundos", "microcentavos", "fotoelectrones", "paquetes"][u_idx],
            ["termopares", "osciloscopios", "colimadores", "cronógrafos", "atenuadores", "preamplificadores"][a_idx],
        ),
        (WordShellLanguage::Es, false) => (
            ["agregadores", "demoduladores", "sintetizadores", "centelleadores", "transceptores", "canalizadores"][c_idx],
            ["picosegundos", "femtojulios", "milicréditos", "terabits", "milivoltios", "kilohercios"][u_idx],
            ["pirómetros", "actinómetros", "guías", "acopladores", "circuladores", "duplexores"][a_idx],
        ),
        (WordShellLanguage::Fr, true) => (
            ["collecteurs", "corrélateurs", "multiplexeurs", "quantificateurs", "accumulateurs", "numériseurs"][c_idx],
            ["datagrammes", "kilooctets", "nanosecondes", "microcentimes", "photoélectrons", "paquets"][u_idx],
            ["thermocouples", "oscilloscopes", "collimateurs", "chronographes", "atténuateurs", "préamplificateurs"][a_idx],
        ),
        (WordShellLanguage::Fr, false) => (
            ["agrégateurs", "démodulateurs", "synthétiseurs", "scintillateurs", "émetteurs", "canaliseurs"][c_idx],
            ["picosecondes", "femtojoules", "millicrédits", "térabits", "millivolts", "kilohertz"][u_idx],
            ["pyromètres", "actinomètres", "guides", "optocoupleurs", "circulateurs", "duplexeurs"][a_idx],
        ),
        (WordShellLanguage::De, true) => (
            ["Sammler", "Korrelatoren", "Multiplexer", "Quantisierer", "Akkumulatoren", "Digitalisierer"][c_idx],
            ["Datagramme", "Kilobyte", "Nanosekunden", "Mikrocent", "Photoelektronen", "Wellenpakete"][u_idx],
            ["Thermoelemente", "Oszilloskope", "Kollimatoren", "Chronographen", "Dämpfungsglieder", "Vorverstärker"][a_idx],
        ),
        (WordShellLanguage::De, false) => (
            ["Aggregatoren", "Demodulatoren", "Synthesizer", "Szintillatoren", "Transceiver", "Kanalisierer"][c_idx],
            ["Pikosekunden", "Femtojoule", "Millikredite", "Terabit", "Millivolt", "Kilohertz"][u_idx],
            ["Pyrometer", "Aktinometer", "Hohlleiter", "Optokoppler", "Zirkulatoren", "Duplexer"][a_idx],
        ),
        (WordShellLanguage::Ja, true) => (
            ["収集器", "相関器", "多重化器", "量子化器", "累積器", "変換器"][c_idx],
            ["データグラム", "バイト", "ナノ秒", "マイクロセント", "光電子", "パケット"][u_idx],
            ["熱電温度計", "波形観測器", "平行化器", "記録計", "減衰器", "前置増幅器"][a_idx],
        ),
        (WordShellLanguage::Ja, false) => (
            ["集約器", "復調器", "合成器", "発光検出器", "送受信器", "分波器"][c_idx],
            ["ピコ秒", "フェムトジュール", "ミリクレジット", "テラビット", "ミリボルト", "ヘルツ"][u_idx],
            ["高温計", "放射計", "導波管", "光結合器", "循環器", "分波素子"][a_idx],
        ),
        (WordShellLanguage::Zh, true) => (
            ["采集器", "相关器", "复用器", "量化器", "累加器", "数字化仪"][c_idx],
            ["数据报", "字节", "纳秒", "微美分", "光电子", "波包"][u_idx],
            ["热敏探头", "示波器", "准直器", "计时仪", "衰减器", "前置放大器"][a_idx],
        ),
        (WordShellLanguage::Zh, false) => (
            ["聚合器", "解调器", "合成器", "闪烁探测器", "收发信机", "信道化器"][c_idx],
            ["皮秒", "飞焦耳", "毫积分", "太比特", "毫伏特", "赫兹"][u_idx],
            ["高温计", "辐射计", "波导管", "光耦合器", "环行器", "分路器"][a_idx],
        ),
    }
}

fn render_high_mag_template(
    lang: WordShellLanguage,
    framing: WordProblemFraming,
    shape: WordProblemDagShape,
    c: &str,
    u: &str,
    aux: &str,
) -> String {
    let f_i = match framing {
        WordProblemFraming::ConversationalChat => 0,
        WordProblemFraming::ShopkeeperLedger => 1,
        WordProblemFraming::CraftLabNotebook => 2,
        WordProblemFraming::ClassicSchoolProblem => 3,
        WordProblemFraming::NoisyNarrativeRedHerring => 4,
    };
    match lang {
        WordShellLanguage::En => {
            let lead = ["Ops telemetry ping:", "Metering audit log:", "Instrumentation bench trace:", "In a high-throughput telemetry array,", "Telemetry capture report:"][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead} {c} operate across {{A}} active {c}, recording {{B}} {u} per unit, plus {{C}} overflow {u} buffered separately."),
                WordProblemDagShape::MulSub => format!("{lead} {{A}} active {c} each record {{B}} {u}, after which {{C}} {u} are pruned during checksum filtering."),
                WordProblemDagShape::TwoTermSum => format!("{lead} cluster alpha runs {{A}} {c} logging {{B}} {u} each, while cluster beta runs {{C}} {c} logging {{D}} {u} each."),
                WordProblemDagShape::DiffMul => format!("{lead} each unit among {c} starts with {{A}} {u} before {{B}} {u} are trimmed from each unit across {{C}} active {c}."),
                WordProblemDagShape::MulAddDiv => format!("{lead} {{A}} upstream {c} each emit {{B}} {u}, combined with {{C}} buffered {u}, then partitioned equally across {{D}} output shards."),
                WordProblemDagShape::ChainSub => format!("{lead} the {c} pool starts at {{A}} {u}, then flushes {{B}} {u} in an early burst followed by {{C}} {u} in a later burst."),
            };
            let noise = if framing.requires_distractor() { format!(" A separate diagnostic rack lists {{U}} {aux} having no effect on {u}.") } else { String::new() };
            let ask = match shape {
                WordProblemDagShape::MulAddDiv => format!(" What is the exact count of {u} assigned to each output shard?"),
                WordProblemDagShape::MulSub | WordProblemDagShape::DiffMul | WordProblemDagShape::ChainSub => format!(" What is the exact remaining count of {u}?"),
                WordProblemDagShape::MulAdd | WordProblemDagShape::TwoTermSum => format!(" What is the exact total count of {u}?"),
            };
            format!("{core}{noise}{ask}")
        }
        WordShellLanguage::Es => {
            let lead = ["Aviso de telemetría:", "Registro de medición:", "Bitácora de instrumentación:", "En la red de telemetría,", "Informe técnico de captura:"][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead} operan {{A}} {c} registrando {{B}} {u} por módulo más {{C}} {u} adicionales en reserva."),
                WordProblemDagShape::MulSub => format!("{lead} operan {{A}} {c} con {{B}} {u} por módulo, descontando luego {{C}} {u} descartados."),
                WordProblemDagShape::TwoTermSum => format!("{lead} el bloque norte usa {{A}} {c} con {{B}} {u} cada cual y el bloque sur usa {{C}} {c} con {{D}} {u} cada cual."),
                WordProblemDagShape::DiffMul => format!("{lead} cada módulo de {c} capta {{A}} {u} menos {{B}} {u} depurados en cada módulo a través de {{C}} {c}."),
                WordProblemDagShape::MulAddDiv => format!("{lead} {{A}} {c} generan {{B}} {u} por módulo más {{C}} {u} acumulados, repartidos por igual entre {{D}} canales."),
                WordProblemDagShape::ChainSub => format!("{lead} el banco de {c} inicia con {{A}} {u}, exporta {{B}} {u} iniciales y luego exporta {{C}} {u} posteriores."),
            };
            let noise = if framing.requires_distractor() { format!(" El bastidor auxiliar enumera {{U}} {aux} ajenos al cálculo de {u}.") } else { String::new() };
            let ask = if shape == WordProblemDagShape::MulAddDiv { format!(" ¿Cuántos {u} recibe cada canal?") } else { format!(" ¿Cuál es la cantidad exacta resultante de {u}?") };
            format!("{core}{noise}{ask}")
        }
        WordShellLanguage::Fr => {
            let lead = ["Message de télémétrie :", "Journal de métrologie :", "Cahier de banc optique :", "Sur la grappe de mesure,", "Rapport de relevé système :"][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead} {{A}} {c} enregistrent {{B}} {u} chacun, plus {{C}} {u} supplémentaires en tampon."),
                WordProblemDagShape::MulSub => format!("{lead} {{A}} {c} produisent {{B}} {u} chacun avant le retrait de {{C}} {u} filtrés."),
                WordProblemDagShape::TwoTermSum => format!("{lead} la baie alpha compte {{A}} {c} à {{B}} {u} chacun et la baie bêta compte {{C}} {c} à {{D}} {u} chacun."),
                WordProblemDagShape::DiffMul => format!("{lead} chaque module des {c} reçoit {{A}} {u} moins {{B}} {u} purgés par module sur l'ensemble des {{C}} {c}."),
                WordProblemDagShape::MulAddDiv => format!("{lead} {{A}} {c} livrent {{B}} {u} chacun plus {{C}} {u} en réserve, répartis également entre {{D}} files."),
                WordProblemDagShape::ChainSub => format!("{lead} le tampon des {c} débute à {{A}} {u}, évacue {{B}} {u} initiaux puis évacue {{C}} {u} ultérieurs."),
            };
            let noise = if framing.requires_distractor() { format!(" Le châssis voisin indique {{U}} {aux} sans incidence sur les {u}.") } else { String::new() };
            let ask = if shape == WordProblemDagShape::MulAddDiv { format!(" Combien de {u} reçoit chaque file exactement ?") } else { format!(" Quel est le nombre exact résultant de {u} ?") };
            format!("{core}{noise}{ask}")
        }
        WordShellLanguage::De => {
            let lead = ["Telemetrie-Notiz:", "Messstellen-Protokoll:", "Laborbuch der Messwarte:", "Im Hochleistungs-Messnetz", "Systembericht der Erfassung:"][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead} erfassen {{A}} {c} jeweils {{B}} {u} zuzüglich {{C}} zusätzlicher {u} im Puffer."),
                WordProblemDagShape::MulSub => format!("{lead} erfassen {{A}} {c} jeweils {{B}} {u}, wovon anschließend {{C}} {u} verworfen werden."),
                WordProblemDagShape::TwoTermSum => format!("{lead} betreibt Sektor Nord {{A}} {c} mit jeweils {{B}} {u} und Sektor Süd {{C}} {c} mit jeweils {{D}} {u}."),
                WordProblemDagShape::DiffMul => format!("{lead} startet jedes Modul mit {{A}} {u} abzüglich {{B}} bereinigter {u} je Modul über alle {{C}} {c}."),
                WordProblemDagShape::MulAddDiv => format!("{lead} liefern {{A}} {c} jeweils {{B}} {u} plus {{C}} gepufferte {u}, gleichmäßig verteilt auf {{D}} Ausgabekanäle."),
                WordProblemDagShape::ChainSub => format!("{lead} hält der Speicher der {c} anfangs {{A}} {u}, überträgt {{B}} frühere {u} und danach {{C}} spätere {u}."),
            };
            let noise = if framing.requires_distractor() { format!(" Das Nebenregal verzeichnet {{U}} unabhängige {aux} ohne Einfluss.") } else { String::new() };
            let ask = if shape == WordProblemDagShape::MulAddDiv { format!(" Wie viele {u} entfallen exakt auf jeden Ausgabekanal?") } else { format!(" Wie lautet die exakte Anzahl der {u}?") };
            format!("{core}{noise}{ask}")
        }
        WordShellLanguage::Ja => {
            let lead = ["計測連絡メモ：", "遠隔測定台帳：", "実験計測ノート：", "高速計測設備において、", "システム監視記録："][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead}{{A}}台の{c}が各台{{B}}{u}を記録し、さらに予備領域に{{C}}{u}が保持されている。"),
                WordProblemDagShape::MulSub => format!("{lead}{{A}}台の{c}が各台{{B}}{u}を記録した後、検算処理で{{C}}{u}が除外された。"),
                WordProblemDagShape::TwoTermSum => format!("{lead}系統甲の{{A}}台の{c}は各台{{B}}{u}を記録し、系統乙の{{C}}台の{c}は各台{{D}}{u}を記録する。"),
                WordProblemDagShape::DiffMul => format!("{lead}各{c}は初期値{{A}}{u}から各台{{B}}{u}を除去し、その{c}が全部で{{C}}台稼働している。"),
                WordProblemDagShape::MulAddDiv => format!("{lead}{{A}}台の{c}が各台{{B}}{u}を出力し、保留分の{{C}}{u}を加えた全量を{{D}}本の出力経路へ均等に分配する。"),
                WordProblemDagShape::ChainSub => format!("{lead}{c}の蓄積領域にある{{A}}{u}から先行転送で{{B}}{u}を送出し、続く転送で{{C}}{u}を送出した。"),
            };
            let noise = if framing.requires_distractor() { format!("なお別棚には無関係な{aux}が{{U}}基保管されている。") } else { String::new() };
            let ask = if shape == WordProblemDagShape::MulAddDiv { format!("各出力経路に割り当てられる{u}の正確な数はいくつか？") } else { format!("最終的な{u}の正確な数はいくつか？") };
            format!("{core}{noise}{ask}")
        }
        WordShellLanguage::Zh => {
            let lead = ["遥测群消息：", "计量核查台账：", "仪器实验记录：", "在高速遥测阵列中，", "系统采集报告："][f_i];
            let core = match shape {
                WordProblemDagShape::MulAdd => format!("{lead}{{A}}台{c}每台记录{{B}}个{u}，缓存区另有{{C}}个溢出{u}。"),
                WordProblemDagShape::MulSub => format!("{lead}{{A}}台{c}每台采集{{B}}个{u}，校验过滤后剔除了{{C}}个{u}。"),
                WordProblemDagShape::TwoTermSum => format!("{lead}甲组有{{A}}台{c}每台记录{{B}}个{u}，乙组有{{C}}台{c}每台记录{{D}}个{u}。"),
                WordProblemDagShape::DiffMul => format!("{lead}每台{c}原有{{A}}个{u}并各自扣除{{B}}个{u}，共有{{C}}台此类{c}运行。"),
                WordProblemDagShape::MulAddDiv => format!("{lead}{{A}}台{c}每台输出{{B}}个{u}，加上缓存的{{C}}个{u}后平均分配到{{D}}条输出通道。"),
                WordProblemDagShape::ChainSub => format!("{lead}{c}缓冲池初始存有{{A}}个{u}，前批次发出{{B}}个{u}，后批次又发出{{C}}个{u}。"),
            };
            let noise = if framing.requires_distractor() { format!("旁侧机架另列有{{U}}件无关的{aux}。") } else { String::new() };
            let ask = if shape == WordProblemDagShape::MulAddDiv { format!("每条输出通道分得多少个{u}？") } else { format!("最终准确的{u}数量是多少？") };
            format!("{core}{noise}{ask}")
        }
    }
}

fn build_high_magnitude_shell_bank() -> WordProblemShellBank {
    let mut shells = Vec::with_capacity(360);
    for (p_idx, partition) in [CategoryPartition::CalibrationFit, CategoryPartition::InternalDev].into_iter().enumerate() {
        let p_slug = if p_idx == 0 { "fit" } else { "dev" };
        let mut idx = 0usize;
        for (s_idx, dag_shape) in WordProblemDagShape::ALL.into_iter().enumerate() {
            for (l_idx, language) in WordShellLanguage::ALL.into_iter().enumerate() {
                for (f_idx, framing) in WordProblemFraming::ALL.into_iter().enumerate() {
                    let (c_i, u_i, a_i) = ((s_idx + f_idx) % 6, (s_idx * 2 + l_idx + f_idx) % 6, (s_idx + l_idx * 2 + f_idx) % 6);
                    let en_triple = if partition == CategoryPartition::CalibrationFit {
                        [FIT_EN_CONT[c_i].to_owned(), FIT_EN_UNIT[u_i].to_owned(), FIT_EN_AUX[a_i].to_owned()]
                    } else {
                        [DEV_EN_CONT[c_i].to_owned(), DEV_EN_UNIT[u_i].to_owned(), DEV_EN_AUX[a_i].to_owned()]
                    };
                    let (loc_c, loc_u, loc_aux) = localized_triple(partition, language, c_i, u_i, a_i);
                    shells.push(WordProblemShell {
                        shell_id: format!("hm_{p_slug}_{idx:03}"),
                        partition,
                        language,
                        framing,
                        dag_shape,
                        has_distractor: framing.requires_distractor(),
                        noun_triple: en_triple,
                        template: render_high_mag_template(language, framing, dag_shape, loc_c, loc_u, loc_aux),
                    });
                    idx += 1;
                }
            }
        }
    }
    let bank = WordProblemShellBank {
        schema_version: LUNA_WORD_SHELL_BANK_SCHEMA_VERSION.to_owned(),
        generator_model: "portia-luna-high-mag-telemetry-v1".to_owned(),
        total_shells: shells.len(),
        shells,
    };
    validate_word_problem_shell_bank(&bank)
        .expect("embedded high-magnitude technical Luna word-shell bank must pass validation");
    bank
}

/// Access the compile-time validated `360`-shell high-magnitude (`GSM-Hard` `10^4..10^7`) bank (`0` I/O).
#[must_use]
pub fn embedded_high_magnitude_word_shell_bank() -> &'static WordProblemShellBank {
    EMBEDDED_HIGH_MAG_BANK.get_or_init(build_high_magnitude_shell_bank)
}
