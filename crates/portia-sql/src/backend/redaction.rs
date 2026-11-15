//! Witness newtype [`RedactedDbDisplay`], RFC-3986 percent-decoding URL credential redaction,
//! and multi-form secret error scrubbing (`Stụd #122`, `<= 160` LOC).

use std::fmt;

use anyhow::anyhow;
use serde::Serialize;

use super::target::DbTarget;

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "password", "pass", "pwd", "passwd", "sslpassword",
    "secret", "token", "access_token", "api_key", "apikey",
];

/// Credential-scrubbed database target display witness (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct RedactedDbDisplay(String);

impl RedactedDbDisplay {
    pub(crate) fn from_safe_string(safe: String) -> Self { Self(safe) }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str { &self.0 }
}

impl AsRef<str> for RedactedDbDisplay {
    #[inline]
    fn as_ref(&self) -> &str { &self.0 }
}

impl fmt::Display for RedactedDbDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) }
}

#[must_use]
pub(crate) fn percent_decode_lossy(s: &str) -> String {
    let (bytes, mut out, mut i) = (s.as_bytes(), Vec::with_capacity(s.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = ((bytes[i + 1] as char).to_digit(16), (bytes[i + 2] as char).to_digit(16)) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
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

fn scrub_query_tail(tail: &str) -> String {
    let Some((path_part, query_and_frag)) = tail.split_once('?') else { return tail.to_string() };
    let (query, frag) = query_and_frag.split_once('#').map_or((query_and_frag, String::new()), |(q, f)| (q, format!("#{f}")));
    let pairs: Vec<String> = query.split('&').map(|kv| match kv.split_once('=') {
        Some((k, _)) if is_sensitive_query_key(k) => format!("{k}=***"),
        Some(_) | None => kv.to_string(),
    }).collect();
    format!("{path_part}?{}{frag}", pairs.join("&"))
}

/// Redact `user:password@` authority credentials and sensitive query values (including `%XX` keys).
#[must_use]
pub fn redact_db_url_credentials(raw: &str) -> RedactedDbDisplay {
    let trimmed = raw.trim();
    let Some((scheme, after_scheme)) = trimmed.split_once("://") else {
        let out = if trimmed.to_ascii_lowercase().starts_with("sqlite:") && trimmed.contains('?') {
            scrub_query_tail(trimmed)
        } else {
            trimmed.to_string()
        };
        return RedactedDbDisplay(out);
    };
    let auth_end = after_scheme.find(['/', '?', '#']).unwrap_or(after_scheme.len());
    let (authority, tail) = after_scheme.split_at(auth_end);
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
    if let Some((_, after_scheme)) = trimmed.split_once("://") {
        let (authority, _) = after_scheme.split_at(after_scheme.find(['/', '?', '#']).unwrap_or(after_scheme.len()));
        if let Some((userinfo, _)) = authority.rsplit_once('@') {
            if let Some((_, pw)) = userinfo.split_once(':') { push_secret_forms(&mut secrets, pw); }
        }
    }
    if let Some((_, query_and_frag)) = trimmed.split_once('?') {
        let query = query_and_frag.split_once('#').map_or(query_and_frag, |(q, _)| q);
        for kv in query.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                if is_sensitive_query_key(k) { push_secret_forms(&mut secrets, v); }
            }
        }
    }
    secrets
}

/// Scrub both raw and percent-decoded URL secrets from an [`anyhow::Error`] chain.
#[must_use]
pub fn scrub_db_url_error(err: anyhow::Error, raw: &str) -> anyhow::Error {
    let (redacted, trimmed) = (redact_db_url_credentials(raw), raw.trim());
    let mut full = format!("{err:#}");
    if !trimmed.is_empty() && redacted.as_str() != trimmed {
        full = full.replace(trimmed, redacted.as_str());
    }
    for secret in extract_url_secrets(trimmed) { full = full.replace(&secret, "***"); }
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
