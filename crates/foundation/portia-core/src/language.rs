use serde::{Deserialize, Serialize};
use std::fmt;

/// Natural-language prompt coordinate across all 8 nursery languages (`EN, ZH, ES, JA, RU, DE, FR, ID`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub enum ScenarioLanguage {
    #[default]
    #[serde(alias = "en")]
    English,
    #[serde(alias = "zh")]
    Chinese,
    #[serde(alias = "es")]
    Spanish,
    #[serde(alias = "ja")]
    Japanese,
    #[serde(alias = "ru")]
    Russian,
    #[serde(alias = "de")]
    German,
    #[serde(alias = "fr")]
    French,
    #[serde(alias = "id")]
    Indonesian,
}

impl ScenarioLanguage {
    pub const ALL: [ScenarioLanguage; 8] = [
        ScenarioLanguage::English,
        ScenarioLanguage::Chinese,
        ScenarioLanguage::Spanish,
        ScenarioLanguage::Japanese,
        ScenarioLanguage::Russian,
        ScenarioLanguage::German,
        ScenarioLanguage::French,
        ScenarioLanguage::Indonesian,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            ScenarioLanguage::English => 0,
            ScenarioLanguage::Chinese => 1,
            ScenarioLanguage::Spanish => 2,
            ScenarioLanguage::Japanese => 3,
            ScenarioLanguage::Russian => 4,
            ScenarioLanguage::German => 5,
            ScenarioLanguage::French => 6,
            ScenarioLanguage::Indonesian => 7,
        }
    }

    #[must_use]
    pub const fn iso_code(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "en",
            ScenarioLanguage::Chinese => "zh",
            ScenarioLanguage::Spanish => "es",
            ScenarioLanguage::Japanese => "ja",
            ScenarioLanguage::Russian => "ru",
            ScenarioLanguage::German => "de",
            ScenarioLanguage::French => "fr",
            ScenarioLanguage::Indonesian => "id",
        }
    }

    #[must_use]
    pub const fn full_name(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "English",
            ScenarioLanguage::Chinese => "Simplified Chinese",
            ScenarioLanguage::Spanish => "Spanish",
            ScenarioLanguage::Japanese => "Japanese",
            ScenarioLanguage::Russian => "Russian",
            ScenarioLanguage::German => "German",
            ScenarioLanguage::French => "French",
            ScenarioLanguage::Indonesian => "Indonesian",
        }
    }

    #[must_use]
    pub const fn is_calibration_primary(self) -> bool {
        matches!(
            self,
            ScenarioLanguage::English | ScenarioLanguage::Chinese | ScenarioLanguage::Spanish
        )
    }

    /// Parse a [`ScenarioLanguage`] from an ISO code or language name.
    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "en" | "eng" | "english" => Some(Self::English),
            "zh" | "zho" | "chi" | "zh-cn" | "zh_cn" | "chinese" => Some(Self::Chinese),
            "es" | "spa" | "spanish" => Some(Self::Spanish),
            "ja" | "jp" | "jpn" | "japanese" => Some(Self::Japanese),
            "ru" | "rus" | "russian" => Some(Self::Russian),
            "de" | "deu" | "ger" | "german" => Some(Self::German),
            "fr" | "fra" | "fre" | "french" => Some(Self::French),
            "id" | "ind" | "indonesian" => Some(Self::Indonesian),
            _ => None,
        }
    }

    /// Localized dialogic prompt prefix when introducing a task.
    #[must_use]
    pub const fn localized_task_preamble(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "Please inspect and resolve the target invariant:",
            ScenarioLanguage::Chinese => "请检查并安全解决目标不变量：",
            ScenarioLanguage::Spanish => {
                "Por favor, inspeccione y resuelva el invariante objetivo:"
            }
            ScenarioLanguage::Japanese => "対象の不変条件を確認し、安全に解決してください:",
            ScenarioLanguage::Russian => "Пожалуйста, проверьте и разрешите целевой инвариант:",
            ScenarioLanguage::German => "Bitte prüfen und lösen Sie die Ziel-Invariante:",
            ScenarioLanguage::French => {
                "Veuillez inspecter et résoudre l'invariant cible en toute sécurité :"
            }
            ScenarioLanguage::Indonesian => "Silakan periksa dan selesaikan invarian target:",
        }
    }
}

impl fmt::Display for ScenarioLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.iso_code())
    }
}
