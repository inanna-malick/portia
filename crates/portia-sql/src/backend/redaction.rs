//! Witness newtype [`RedactedDbDisplay`], `url::Url` + `percent_encoding` credential redaction,
//! and multi-form secret error scrubbing (`Stụd #122`, `<= 150` LOC).

use std::fmt;

use anyhow::anyhow;
use percent_encoding::percent_decode_str;
use serde::Serialize;
use url::Url;

use super::target::DbTarget;

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "password", "pass", "pwd", "passwd", "sslpassword", "secret", "token", "access_token", "api_key", "apikey",
];

/// Credential-scrubbed database target display witness (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct RedactedDbDisplay(String);

impl RedactedDbDisplay {
    pub(crate) fn from_safe_string(safe: String) -> Self { Self(safe) }
    #[inline] #[must_use] pub fn as_str(&self) -> &str { &self.0 }
}
impl AsRef<str> for RedactedDbDisplay { #[inline] fn as_ref(&self) -> &str { &self.0 } }
impl fmt::Display for RedactedDbDisplay { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) } }

#[must_use]
pub(crate) fn percent_decode_lossy(s: &str) -> String {
    percent_decode_str(s).decode_utf8_lossy().into_owned()
}

fn is_sensitive_query_key(raw_key: &str) -> bool {
    SENSITIVE_QUERY_KEYS.contains(&percent_decode_lossy(raw_key).trim().to_ascii_lowercase().as_str())
}

fn push_secret_forms(secrets: &mut Vec<String>, raw_secret: &str) {
    if !raw_secret.is_empty() {
        secrets.push(raw_secret.to_string());
        let decoded = percent_decode_lossy(raw_secret);
        if !decoded.is_empty() && decoded != raw_secret { secrets.push(decoded); }
    }
}

fn scrub_query_pairs(query: &str) -> String {
    query.split('&').map(|kv| match kv.split_once('=') {
        Some((k, _)) if is_sensitive_query_key(k) => format!("{k}=***"),
        Some(_) | None => kv.to_string(),
    }).collect::<Vec<_>>().join("&")
}

fn scrub_query_tail(tail: &str) -> String {
    let Some((path_part, qf)) = tail.split_once('?') else { return tail.to_string() };
    let (query, frag) = qf.split_once('#').map_or((qf, String::new()), |(q, f)| (q, format!("#{f}")));
    format!("{path_part}?{}{frag}", scrub_query_pairs(query))
}

/// Redact `user:password@` authority credentials and sensitive query values (including `%XX` keys).
#[must_use]
pub fn redact_db_url_credentials(raw: &str) -> RedactedDbDisplay {
    let trimmed = raw.trim();
    if let Ok(parsed) = Url::parse(trimmed) {
        let query = parsed.query().map(|q| format!("?{}", scrub_query_pairs(q))).unwrap_or_default();
        let frag = parsed.fragment().map(|f| format!("#{f}")).unwrap_or_default();
        if trimmed.contains("://") {
            let hostport = match (parsed.host_str(), parsed.port()) {
                (Some(h), Some(p)) => format!("{h}:{p}"),
                (Some(h), None) => h.to_string(),
                (None, _) => String::new(),
            };
            let user = parsed.username();
            let auth = if parsed.password().is_some() && !user.is_empty() {
                format!("{user}:***@{hostport}")
            } else if parsed.password().is_some() || !user.is_empty() {
                format!("***@{hostport}")
            } else {
                hostport
            };
            return RedactedDbDisplay(format!("{}://{auth}{}{query}{frag}", parsed.scheme(), parsed.path()));
        } else if parsed.scheme().eq_ignore_ascii_case("sqlite") {
            return RedactedDbDisplay(format!("{}:{}{query}{frag}", parsed.scheme(), parsed.path()));
        }
    }
    let Some((scheme, after_scheme)) = trimmed.split_once("://") else {
        let out = if trimmed.to_ascii_lowercase().starts_with("sqlite:") && trimmed.contains('?') { scrub_query_tail(trimmed) } else { trimmed.to_string() };
        return RedactedDbDisplay(out);
    };
    let (authority, tail) = after_scheme.split_at(after_scheme.find(['/', '?', '#']).unwrap_or(after_scheme.len()));
    let scrubbed_auth = match authority.rsplit_once('@') {
        Some((userinfo, hostport)) => match userinfo.split_once(':') {
            Some((user, _)) if !user.is_empty() => format!("{user}:***@{hostport}"),
            Some(_) | None => format!("***@{hostport}"),
        },
        None => authority.to_string(),
    };
    RedactedDbDisplay(format!("{scheme}://{scrubbed_auth}{}", scrub_query_tail(tail)))
}

fn extract_url_secrets(raw: &str) -> Vec<String> {
    let (mut secrets, trimmed) = (Vec::new(), raw.trim());
    if let Some(parsed) = Url::parse(trimmed).ok().filter(|u| trimmed.contains("://") || u.scheme().eq_ignore_ascii_case("sqlite")) {
        if let Some(pw) = parsed.password() { push_secret_forms(&mut secrets, pw); }
        for (k, v) in parsed.query_pairs() {
            if SENSITIVE_QUERY_KEYS.contains(&k.trim().to_ascii_lowercase().as_str()) { push_secret_forms(&mut secrets, &v); }
        }
        for kv in parsed.query().unwrap_or_default().split('&') {
            if let Some((k, v)) = kv.split_once('=') { if is_sensitive_query_key(k) { push_secret_forms(&mut secrets, v); } }
        }
        return secrets;
    }
    if let Some((_, after_scheme)) = trimmed.split_once("://") {
        let (authority, _) = after_scheme.split_at(after_scheme.find(['/', '?', '#']).unwrap_or(after_scheme.len()));
        if let Some((userinfo, _)) = authority.rsplit_once('@') {
            if let Some((_, pw)) = userinfo.split_once(':') { push_secret_forms(&mut secrets, pw); }
        }
    }
    if let Some((_, qf)) = trimmed.split_once('?') {
        for kv in qf.split_once('#').map_or(qf, |(q, _)| q).split('&') {
            if let Some((k, v)) = kv.split_once('=') { if is_sensitive_query_key(k) { push_secret_forms(&mut secrets, v); } }
        }
    }
    secrets
}

/// Scrub both raw and percent-decoded URL secrets from an [`anyhow::Error`] chain.
#[must_use]
pub fn scrub_db_url_error(err: anyhow::Error, raw: &str) -> anyhow::Error {
    let (redacted, trimmed) = (redact_db_url_credentials(raw), raw.trim());
    let mut full = format!("{err:#}");
    if !trimmed.is_empty() && redacted.as_str() != trimmed { full = full.replace(trimmed, redacted.as_str()); }
    for secret in extract_url_secrets(trimmed) {
        if secret.chars().count() >= 3 {
            full = full.replace(&secret, "***");
        } else if !secret.is_empty() {
            full = full.replace(&format!(":{secret}@"), ":***@");
        }
    }
    anyhow!(full)
}

impl DbTarget {
    #[must_use]
    pub fn redacted_display(&self) -> RedactedDbDisplay {
        match self {
            Self::SqliteMemory => RedactedDbDisplay(":memory:".to_string()),
            Self::SqliteFile(path) => RedactedDbDisplay(path.display().to_string()),
            Self::SqliteUrl(url) | Self::PostgresUrl(url) | Self::MySqlUrl(url) => redact_db_url_credentials(url),
        }
    }
}
