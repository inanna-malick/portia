//! Bind a captured tokenizer to the exact bytes returned by the worker.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, ErrorKind, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerBinding {
    effective_tokenizer: String,
    effective_tokenizer_sha256: String,
}

impl TokenizerBinding {
    pub fn filename(&self) -> &str {
        &self.effective_tokenizer
    }

    pub fn sha256(&self) -> &str {
        &self.effective_tokenizer_sha256
    }

    /// Publish the worker's bytes beside the capture. Existing references remain immutable
    /// when another capture in the same directory uses a different backend.
    pub fn publish(capture: &Path, bytes: &[u8]) -> Result<Self> {
        let dir = capture
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let digest = format!("{:x}", Sha256::digest(bytes));
        let canonical = "effective_tokenizer.json";
        let versioned = format!("{digest}.effective_tokenizer.json");
        ensure!(
            ![canonical, &versioned]
                .iter()
                .any(|name| capture.file_name() == Some(name.as_ref())),
            "capture output is reserved for its tokenizer artifact"
        );
        let mut staged = tempfile::NamedTempFile::new_in(dir)?;
        staged.write_all(bytes)?;
        staged.as_file().sync_all()?;
        for name in [canonical, versioned.as_str()] {
            let path = dir.join(name);
            match staged.persist_noclobber(&path) {
                Ok(_) => {}
                Err(e) if e.error.kind() == ErrorKind::AlreadyExists => {
                    staged = e.file;
                    let mut hash = Sha256::new();
                    std::io::copy(&mut File::open(&path)?, &mut hash)?;
                    if format!("{:x}", hash.finalize()) != digest {
                        ensure!(
                            name == canonical,
                            "published tokenizer checksum mismatch at {}",
                            path.display()
                        );
                        continue;
                    }
                }
                Err(e) => return Err(e.error.into()),
            }
            return Ok(Self {
                effective_tokenizer: name.to_owned(),
                effective_tokenizer_sha256: digest,
            });
        }
        anyhow::bail!("could not publish effective tokenizer")
    }

    /// Older headers can omit the binding entirely. An incomplete or malformed binding
    /// is an error. Return the very bytes that were verified, alongside their sibling path.
    pub fn open_optional(capture: &Path) -> Result<Option<(PathBuf, Vec<u8>)>> {
        #[derive(Deserialize)]
        struct Header {
            #[serde(default, deserialize_with = "present_string")]
            effective_tokenizer: Option<String>,
            #[serde(default, deserialize_with = "present_string")]
            effective_tokenizer_sha256: Option<String>,
        }
        fn present_string<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
            String::deserialize(d).map(Some)
        }

        let header: Header = serde_json::from_reader(BufReader::new(File::open(capture)?))
            .with_context(|| format!("reading tokenizer binding from {}", capture.display()))?;
        let (name, digest) = match (
            header.effective_tokenizer,
            header.effective_tokenizer_sha256,
        ) {
            (None, None) => return Ok(None),
            (Some(name), Some(digest)) => (name, digest),
            _ => anyhow::bail!("capture tokenizer binding requires both a filename and a SHA-256"),
        };
        let name = Path::new(&name);
        ensure!(
            name.file_name() == Some(name.as_os_str()) && name.file_name() != capture.file_name(),
            "capture tokenizer must be a sibling filename"
        );
        let path = capture.with_file_name(name);
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading bound tokenizer {}", path.display()))?;
        ensure!(
            digest == format!("{:x}", Sha256::digest(&bytes)),
            "published effective tokenizer checksum mismatch"
        );
        Ok(Some((path, bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_binding_is_distinct_from_corrupt_or_incomplete_metadata() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("capture.json");
        let bytes = b"the measured worker backend";
        let binding = TokenizerBinding::publish(&path, bytes)?;
        std::fs::write(&path, b"{}")?;
        assert!(TokenizerBinding::open_optional(&path)?.is_none());
        for invalid in [
            serde_json::json!({"effective_tokenizer":binding.filename()}),
            serde_json::json!({"effective_tokenizer_sha256":binding.effective_tokenizer_sha256}),
            serde_json::json!({"effective_tokenizer":null,"effective_tokenizer_sha256":null}),
            serde_json::json!({"effective_tokenizer":"../other","effective_tokenizer_sha256":"bad"}),
        ] {
            std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
            assert!(TokenizerBinding::open_optional(&path).is_err());
        }
        std::fs::write(&path, serde_json::to_vec(&binding)?)?;
        assert_eq!(
            TokenizerBinding::open_optional(&path)?,
            Some((dir.path().join(binding.filename()), bytes.to_vec()))
        );
        std::fs::write(dir.path().join(binding.filename()), b"substitution")?;
        assert!(TokenizerBinding::open_optional(&path).is_err());
        Ok(())
    }
}
