//! Domain facts shared by all framings of a given story. Localized group names are
//! ledger labels; measurement symbols and pack sizes keep their physical meaning.

#[derive(Clone, Copy)]
pub(super) struct DomainWords {
    pub setting: &'static str,
    pub group: &'static str,
    pub unit: &'static str,
    pub bundle: &'static str,
    pub reference: &'static str,
}

impl DomainWords {
    /// These SI and compute symbols are invariant across the six narrative languages.
    const fn measured(domain: super::Domain, setting: &'static str, group: &'static str, reference: &'static str) -> Self {
        use super::super::UnitScale;
        Self::new(setting, group, domain.symbol(UnitScale::Subdivision), domain.symbol(UnitScale::Native), reference)
    }

    const fn new(
        setting: &'static str,
        group: &'static str,
        unit: &'static str,
        bundle: &'static str,
        reference: &'static str,
    ) -> Self {
        Self {
            setting,
            group,
            unit,
            bundle,
            reference,
        }
    }
}

// Each localized row keeps the same metered quantity, grouping, and identifier.
// Order within each row: English, Spanish, French, German, Japanese, Mandarin.
use DomainWords as W;

pub(super) const CLOUD: [W; 6] = [
    W::measured(super::Domain::CloudUsageAndBilling, "A hosting provider is settling reserved compute time after an overnight workload.", "virtual machines", "invoice number"),
    W::measured(super::Domain::CloudUsageAndBilling, "Un proveedor de alojamiento liquida el tiempo de cómputo reservado tras una carga nocturna.", "máquinas virtuales", "número de factura"),
    W::measured(super::Domain::CloudUsageAndBilling, "Un hébergeur solde le temps de calcul réservé pour un traitement de nuit.", "machines virtuelles", "numéro de facture"),
    W::measured(super::Domain::CloudUsageAndBilling, "Ein Cloudanbieter rechnet die reservierte Rechenzeit eines nächtlichen Auftrags ab.", "virtuelle Maschinen", "Rechnungsnummer"),
    W::measured(super::Domain::CloudUsageAndBilling, "クラウド事業者が、夜間処理に予約した計算時間を精算している。", "仮想マシン", "請求書番号"),
    W::measured(super::Domain::CloudUsageAndBilling, "云服务商正在结算夜间任务预留的计算时间。", "虚拟机", "发票编号"),
];

pub(super) const FREIGHT: [W; 6] = [
    W::measured(super::Domain::WarehouseAndFreight, "At a freight terminal, the dispatch clerk reconciles the net mass cleared for shipment.", "pallets", "dock bay number"),
    W::measured(super::Domain::WarehouseAndFreight, "En una terminal de carga se comprueba la masa neta autorizada para el envío.", "palés", "número de muelle"),
    W::measured(super::Domain::WarehouseAndFreight, "À la gare de fret, le service expédition vérifie la masse nette autorisée au départ.", "palettes", "numéro de quai"),
    W::measured(super::Domain::WarehouseAndFreight, "Am Güterterminal prüft die Disposition die für den Versand freigegebene Nettomasse.", "Paletten", "Rampenkennung"),
    W::measured(super::Domain::WarehouseAndFreight, "貨物ターミナルの担当者が出荷許可済みの貨物の正味質量を照合している。", "パレット", "搬入口番号"),
    W::measured(super::Domain::WarehouseAndFreight, "货运站正在核对获准发运的货物净重。", "托盘", "装货口编号"),
];

pub(super) const CLINICAL: [W; 6] = [
    W::measured(super::Domain::ClinicalAndLabReagents, "A clinical lab is reconciling the volume of control reagent earmarked for quality checks.", "assay plates", "vial barcode"),
    W::measured(super::Domain::ClinicalAndLabReagents, "Un laboratorio clínico verifica el volumen de reactivo de control reservado para las pruebas de calidad.", "placas de ensayo", "código del vial"),
    W::measured(super::Domain::ClinicalAndLabReagents, "Un laboratoire d’analyses vérifie le volume de réactif témoin réservé aux contrôles de qualité.", "plaques de dosage", "étiquette du flacon"),
    W::measured(super::Domain::ClinicalAndLabReagents, "Ein Diagnostiklabor prüft das für Qualitätskontrollen vorgesehene Volumen an Kontrollreagenz.", "Testplatten", "Ampullenkennung"),
    W::measured(super::Domain::ClinicalAndLabReagents, "臨床検査室で、品質管理用に確保した対照試薬の容量を照合している。", "検査プレート", "試薬瓶のバーコード"),
    W::measured(super::Domain::ClinicalAndLabReagents, "检验科正在核对为质量检查预留的质控试剂用量。", "检测板", "试剂瓶条码"),
];

pub(super) const TRANSIT: [W; 6] = [
    W::new("A bus dispatcher reconciles vehicle time booked for replacement services.", "relief routes", "bus·min", "bus·h", "depot berth number"),
    W::new("Una central de autobuses revisa el tiempo de vehículo reservado para servicios de refuerzo.", "rutas de refuerzo", "bus·min", "bus·h", "número de dársena"),
    W::new("Un centre de régulation vérifie le temps de circulation réservé aux services de renfort.", "lignes de renfort", "bus·min", "bus·h", "numéro de stationnement au dépôt"),
    W::new("Eine Busleitstelle gleicht die für Ersatzfahrten gebuchte Einsatzzeit ab.", "Ersatzlinien", "Bus·min", "Bus·h", "Stellplatznummer"),
    W::new("バスの運行指令所が代行便に割り当てた車両時間を照合している。", "代行路線", "車両分", "車両時", "車庫の区画番号"),
    W::new("公交调度室正在核对为接驳服务预订的车辆使用时间。", "接驳线路", "车分钟", "车小时", "车库泊位编号"),
];

pub(super) const MANUFACTURING: [W; 6] = [
    W::new("A chipmaker is reconciling the tested dies released from a fabrication line.", "wafer lots", "dies", "inspection trays", "etcher designation"),
    W::new("Una fábrica de semiconductores coteja los chips verificados que salen de una línea.", "lotes de obleas", "chips", "bandejas de inspección", "identificador de la grabadora"),
    W::new("Un fabricant de semi-conducteurs contrôle la quantité de puces testées en sortie de ligne.", "lots de tranches", "puces", "plateaux de contrôle", "repère de la graveuse"),
    W::new("Ein Halbleiterwerk prüft die Zahl der getesteten Chips, die zur Auslieferung freigegeben wurden.", "Waferlose", "Chips", "Prüftrays", "Ätzanlagenkennung"),
    W::new("半導体工場で、製造ラインから出荷判定を受けた検査済みチップ数を照合している。", "ウエハーロット", "チップ", "検査トレー", "エッチャー識別子"),
    W::new("半导体厂正在核对产线上通过检测并获准出厂的芯片数量。", "晶圆批次", "芯片", "芯片匣", "刻蚀机标识"),
];

pub(super) const TREASURY: [W; 6] = [
    W::new("A treasury desk is reconciling the amounts booked in a dollar settlement account.", "wire batches", "cents", "dollars", "clearing reference"),
    W::new("Una mesa de tesorería concilia los importes anotados en una cuenta de liquidación en dólares.", "remesas de transferencias", "centavos", "dólares", "referencia de compensación"),
    W::new("Un service de trésorerie rapproche les montants enregistrés sur un compte de règlement en dollars.", "lots de virements", "cents", "dollars", "référence de compensation"),
    W::new("Eine Treasury-Abteilung gleicht die Buchungen auf einem Dollar-Clearingkonto ab.", "Überweisungsstapel", "Cent", "Dollar", "Clearingreferenz"),
    W::new("財務部がドル建て決済口座の記帳額を照合している。", "送金バッチ", "セント", "ドル", "決済照会番号"),
    W::new("资金结算部门正在核对美元清算账户的入账金额。", "汇款批次", "美分", "美元", "清算参考号"),
];

pub(super) const SOLAR: [W; 6] = [
    W::measured(super::Domain::SolarAndGridTelemetry, "A solar operator reconciles the electrical energy its meters credited to the grid.", "inverter strings", "substation identifier"),
    W::measured(super::Domain::SolarAndGridTelemetry, "Una planta solar concilia la energía eléctrica que sus contadores registraron para la red.", "ramales de inversores", "identificador de subestación"),
    W::measured(super::Domain::SolarAndGridTelemetry, "Une centrale solaire vérifie l’énergie électrique comptabilisée par ses compteurs pour le réseau.", "branches d’onduleurs", "identifiant du poste électrique"),
    W::measured(super::Domain::SolarAndGridTelemetry, "Ein Solarpark gleicht die für das Netz verbuchte elektrische Energie seiner Zähler ab.", "Wechselrichterstränge", "Umspannwerkskennung"),
    W::measured(super::Domain::SolarAndGridTelemetry, "太陽光発電所で、系統への供給分として計量した電力量を照合している。", "インバーター系統", "変電所識別番号"),
    W::measured(super::Domain::SolarAndGridTelemetry, "光伏电站正在核对电表记录的上网电量。", "逆变器组串", "变电站标识号"),
];

pub(super) const RETAIL: [W; 6] = [
    W::new(
        "A drinks retailer is reconciling the inventory allocated to an in-store promotion.",
        "display stands",
        "bottles",
        "cases",
        "promotion code",
    ),
    W::new(
        "Una tienda de bebidas concilia las existencias asignadas a una promoción en su local.",
        "expositores",
        "botellas",
        "cajas de bebida",
        "código de promoción",
    ),
    W::new(
        "Un détaillant en boissons vérifie le stock affecté à une promotion en magasin.",
        "présentoirs",
        "bouteilles",
        "caisses de boissons",
        "code promotionnel",
    ),
    W::new(
        "Ein Getränkemarkt gleicht den für eine Verkaufsaktion vorgesehenen Bestand ab.",
        "Aktionsstände",
        "Flaschen",
        "Getränkekisten",
        "Aktionscode",
    ),
    W::new(
        "飲料店が店頭キャンペーン用の在庫数を照合している。",
        "特設売り場",
        "本",
        "ケース",
        "販促コード",
    ),
    W::new(
        "一家饮品店正在核对为店内促销调拨的瓶装饮料库存。",
        "促销展架",
        "瓶",
        "整箱",
        "促销代码",
    ),
];

pub(super) const SURVEY: [W; 6] = [
    W::new("A cadastral surveyor is updating the measured length of parcel boundaries.", "traverses", "yards", "chains", "cairn mark"),
    W::new("Un equipo de agrimensura actualiza la longitud de los linderos de las parcelas.", "poligonales", "yardas", "cadenas de agrimensor", "marca del mojón"),
    W::new("Un géomètre met à jour la longueur des limites cadastrales.", "cheminements", "yards", "chaînes d’arpenteur", "repère de bornage"),
    W::new("Das Vermessungsamt gleicht die vermessenen Längen der Flurstücksgrenzen ab.", "Polygonzüge", "Yards", "Messketten", "Grenzsteinmarke"),
    W::new("測量班が地籍図に記す境界線の長さを更新している。", "多角路線", "ヤード", "チェーン", "境界標の刻印"),
    W::new("地籍测量队正在更新地块边界的实测长度。", "导线", "码", "测链", "界桩刻号"),
];

pub(super) const MUSIC: [W; 6] = [
    W::new("A music engraver is revising the written duration of parts in an orchestral score.", "instrumental voices", "semiquavers", "semibreves", "rehearsal mark"),
    W::new("Una copista revisa la duración escrita de las partes de una partitura.", "voces instrumentales", "semicorcheas", "redondas", "letra de sección"),
    W::new("Une éditrice musicale révise les durées notées dans une partition d’orchestre.", "voix instrumentales", "doubles croches", "rondes", "lettre de répétition"),
    W::new("Die Notenstecherin überarbeitet die notierte Dauer einzelner Orchesterstimmen.", "Instrumentalstimmen", "Sechzehntelnoten", "ganze Noten", "Probenzeichen"),
    W::new("楽譜の浄書担当が総譜に記された各声部の音価を見直している。", "楽器声部", "十六分音符", "全音符", "練習記号"),
    W::new("制谱员正在核对总谱中各声部写出的时值。", "器乐声部", "十六分音符", "全音符", "排练记号"),
];

pub(super) const BINDING: [W; 6] = [
    W::new("A bindery counts the blank paper set aside for sewing gatherings. It uses modern printers’ quires.", "gatherings", "sheets", "quires", "binder’s collation mark"),
    W::new("Un taller de encuadernación cuenta el papel en blanco reservado para coser los cuadernillos.", "cuadernillos", "hojas", "manos de papel", "signatura de plegado"),
    W::new("Un atelier de reliure décompte le papier blanc réservé à la couture des cahiers.", "cahiers cousus", "feuilles", "mains de papier", "signature de pliage"),
    W::new("Eine Buchbinderei zählt das zum Heften der Buchlagen bereitgelegte Papier.", "Buchlagen", "Bogen", "Buch Papier", "Falzsignatur"),
    W::new("製本所が、折丁をかがるために確保した用紙を数えている。", "折丁", "枚", "クワイア", "丁合記号"),
    W::new("装订车间正在清点为锁线装订预留的白纸。", "书帖", "张", "帖", "配帖标记"),
];

pub(super) const TYPESETTING: [W; 6] = [
    W::new("A compositor is adjusting the vertical depth of columns in a page layout.", "galleys", "twips", "points", "composing stick number"),
    W::new("Una tipógrafa ajusta la profundidad de las columnas en la maqueta de una página.", "galeradas", "twips", "puntos tipográficos", "número de componedor"),
    W::new("Une typographe règle la hauteur des colonnes dans la mise en pages.", "galées", "twips", "points typographiques", "numéro de composteur"),
    W::new("Ein Schriftsetzer korrigiert die Satzhöhe der Spalten im Seitenumbruch.", "Satzschiffe", "Twips", "Satzpunkte", "Winkelhakennummer"),
    W::new("組版担当が紙面の段組みの高さを調整している。", "組版ゲラ", "ツイップ", "ポイント", "植字ステッキの番号"),
    W::new("排字工正在调整版面上各栏的纵向高度。", "排字盘", "缇", "磅", "排字尺编号"),
];

/// Posting labels describe why the measured quantity enters or leaves this account.
pub(super) fn posting_labels(domain: super::Domain, locale: usize) -> (&'static str, &'static str) {
    use super::Domain;
    let labels = match domain {
        Domain::CloudUsageAndBilling => [
            ("new reservations", "released reservations"),
            ("nuevas reservas", "reservas liberadas"),
            ("nouvelles réservations", "réservations libérées"),
            ("neue Reservierungen", "freigegebene Reservierungen"),
            ("新規予約", "予約解放"),
            ("新增预留", "释放预留"),
        ],
        Domain::WarehouseAndFreight => [
            ("incoming consignments", "withdrawn freight"),
            ("consignaciones recibidas", "carga retirada"),
            ("arrivages", "fret retiré"),
            ("Wareneingang", "entnommenes Frachtgut"),
            ("受入貨物", "引取済み貨物"),
            ("到货", "提走的货物"),
        ],
        Domain::ClinicalAndLabReagents => [
            ("reagent replenishment", "control aliquots used"),
            ("reposición de reactivo", "alícuotas de control utilizadas"),
            (
                "réapprovisionnement en réactif",
                "aliquotes témoins utilisées",
            ),
            ("Reagenznachschub", "verbrauchte Kontrollaliquote"),
            ("試薬補充", "対照試料の使用"),
            ("试剂补充", "质控消耗"),
        ],
        Domain::FleetAndTransitDispatch => [
            ("additional service bookings", "cancelled duties"),
            ("refuerzos contratados", "servicios cancelados"),
            ("renforts commandés", "services annulés"),
            ("gebuchte Zusatzfahrten", "ausgefallene Dienste"),
            ("増便予約", "運休便"),
            ("增派班次", "取消班次"),
        ],
        Domain::BatchManufacturing => [
            ("accepted output", "quality rejects"),
            ("producción aprobada", "rechazos de calidad"),
            ("production acceptée", "rebuts de contrôle"),
            ("freigegebene Produktion", "Qualitätsausschuss"),
            ("合格品", "検査不合格品"),
            ("合格产出", "质检剔除"),
        ],
        Domain::TreasuryAndSettlement => [
            ("incoming remittances", "outgoing payments"),
            ("remesas recibidas", "pagos emitidos"),
            ("remises reçues", "paiements émis"),
            ("Geldeingänge", "Zahlungsausgänge"),
            ("入金", "支払い"),
            ("入款", "付款"),
        ],
        Domain::SolarAndGridTelemetry => [
            ("gross generation", "curtailment losses"),
            ("generación bruta", "recortes de generación"),
            ("production brute", "pertes par écrêtement"),
            ("Bruttoerzeugung", "Abregelungsverluste"),
            ("総発電量", "出力抑制分"),
            ("总发电量", "限电损失"),
        ],
        Domain::RetailPromotionsAndInventory => [
            ("promotion deliveries", "recalled drinks"),
            ("entregas promocionales", "bebidas retiradas"),
            ("livraisons promotionnelles", "boissons rappelées"),
            ("Aktionslieferungen", "zurückgerufene Getränke"),
            ("販促用入荷", "回収飲料"),
            ("促销到货", "召回饮品"),
        ],
        Domain::CadastralSurvey => [
            ("surveyed extensions", "excluded stretches"),
            ("tramos medidos", "tramos excluidos"),
            ("extensions arpentées", "segments exclus"),
            ("neu vermessene Abschnitte", "ausgenommene Strecken"),
            ("延長した測線", "除外した区間"),
            ("新测延伸段", "剔除区段"),
        ],
        Domain::MusicEngraving => [
            ("inserted passages", "excised passages"),
            ("pasajes añadidos", "pasajes suprimidos"),
            ("passages insérés", "passages supprimés"),
            ("eingefügte Passagen", "gestrichene Passagen"),
            ("追加した楽節", "削除した楽節"),
            ("增补乐段", "删去乐段"),
        ],
        Domain::Bookbinding => [
            ("paper drawn for sewing", "spoiled paper"),
            ("papel reservado", "papel estropeado"),
            ("papier réservé", "papier gâché"),
            ("bereitgelegtes Papier", "Makulaturabzüge"),
            ("取り置きした用紙", "損紙"),
            ("预留用纸", "损纸"),
        ],
        Domain::Typesetting => [
            ("inserted leading", "removed leading"),
            ("interlineado añadido", "interlineado retirado"),
            ("interlignes ajoutées", "interlignes retirées"),
            ("eingefügter Durchschuss", "entfernter Durchschuss"),
            ("追加した行間", "取り除いた行間"),
            ("增加的行距", "删除的行距"),
        ],
    };
    labels[locale]
}
