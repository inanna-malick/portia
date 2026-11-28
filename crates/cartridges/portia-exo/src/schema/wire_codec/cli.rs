use super::*;
use crate::schema::{defs::DEFAULT_RG_MAX_HITS, is_trivial_verify_cmd};
use std::collections::BTreeSet;

pub struct PosixCliFlagsCodec;
pub struct GitTrailerCodec;

fn quote(channel: ExoChannel, word: &str) -> WireResult<String> {
    shlex::try_quote(text(channel, word)?)
        .map(|quoted| quoted.into_owned())
        .map_err(|err| invalid(channel, err))
}

fn rg_spec() -> CliFlagsSpec {
    use CliFlagArity::{GlobArg, Switch, UsizeArg};
    CliFlagsSpec {
        min_positionals: 1,
        max_positionals: 2,
        flags: [
            (Some('F'), "fixed-strings", Switch, "literal pattern"),
            (Some('i'), "ignore-case", Switch, "case insensitive"),
            (Some('C'), "context", UsizeArg, "context lines"),
            (Some('g'), "glob", GlobArg, "file glob"),
            (Some('m'), "max-count", UsizeArg, "positive hit limit"),
            (None, "offset", UsizeArg, "skip hits"),
        ]
        .into_iter()
        .map(|(short, long, arity, help)| CliFlagSpec {
            short,
            long: long.into(),
            arity,
            help: help.into(),
        })
        .collect(),
    }
}

impl WireFormatCodec<RgRequest> for PosixCliFlagsCodec {
    native_surface!(
        RgRequest,
        WireCodecAst::PosixCliFlags(rg_spec()),
        "[-F] [-i] [-C n] [-g glob] [-m n] [--offset n] [--] pattern [path]"
    );

    fn encode_wire(req: &RgRequest) -> WireResult<String> {
        const CH: ExoChannel = ExoChannel::Rg;
        let mut words = Vec::new();
        if req.case_insensitive {
            words.push("-i".into());
        }
        if req.context_lines != 0 {
            words.extend(["-C".into(), req.context_lines.to_string()]);
        }
        if let Some(glob) = &req.glob {
            words.extend(["-g".into(), quote(CH, glob)?]);
        }
        if req.max_hits == 0 {
            return Err(invalid(CH, "max-count must be positive"));
        }
        if req.max_hits != DEFAULT_RG_MAX_HITS {
            words.extend(["-m".into(), req.max_hits.to_string()]);
        }
        if req.offset != 0 {
            words.extend(["--offset".into(), req.offset.to_string()]);
        }
        if req.pat.starts_with('-') {
            words.push("--".into());
        }
        words.push(quote(CH, &req.pat)?);
        if req.path.as_str() != "." {
            words.push(quote(CH, req.path.as_str())?);
        }
        Ok(words.join(" "))
    }

    fn decode_wire(raw: &str) -> WireResult<RgRequest> {
        const CH: ExoChannel = ExoChannel::Rg;
        let words =
            shlex::split(text(CH, raw)?).ok_or_else(|| invalid(CH, "invalid POSIX quoting"))?;
        let spec = rg_spec();
        let mut words = words.into_iter().peekable();
        let mut seen = BTreeSet::new();
        let mut fixed = false;
        let mut req = RgRequest {
            pat: String::new(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: DEFAULT_RG_MAX_HITS,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        };
        while words.peek().is_some_and(|word| word.starts_with('-')) {
            let flag = words.next().ok_or_else(|| invalid(CH, "missing flag"))?;
            if flag == "--" {
                break;
            }
            let def = spec
                .flags
                .iter()
                .find(|def| {
                    flag.strip_prefix("--") == Some(&def.long)
                        || def.short.is_some_and(|short| flag == format!("-{short}"))
                })
                .ok_or_else(|| {
                    invalid(CH, format!("unknown flag {flag}; use -- <pattern> for a dash-leading pattern"))
                })?;
            if !seen.insert(&def.long) {
                return Err(invalid(CH, format!("duplicate flag {flag}")));
            }
            let mut arg = || {
                words
                    .next()
                    .ok_or_else(|| invalid(CH, format!("missing argument for {flag}")))
            };
            match def.long.as_str() {
                "fixed-strings" => fixed = true,
                "ignore-case" => req.case_insensitive = true,
                "context" => req.context_lines = number(CH, &arg()?)?,
                "glob" => req.glob = Some(text(CH, &arg()?)?.to_owned()),
                "offset" => req.offset = number(CH, &arg()?)?,
                "max-count" => req.max_hits = number::<NonZeroUsize>(CH, &arg()?)?.get(),
                unknown => return Err(invalid(CH, format!("unsupported flag {unknown}"))),
            }
        }
        let pattern = words.next().ok_or_else(|| invalid(CH, "missing pattern"))?;
        text(CH, &pattern)?;
        req.pat = if fixed {
            regex::escape(&pattern)
        } else {
            pattern
        };
        if let Some(path) = words.next() {
            req.path = literal_path(&path)?;
        }
        if words.next().is_some() {
            return Err(invalid(CH, "unexpected third positional argument"));
        }
        Ok(req)
    }
}

fn check_commit(req: &CommitRequest) -> WireResult<()> {
    text(ExoChannel::Commit, &req.message)?;
    for arg in req.verify_cmd.as_slice() {
        text(ExoChannel::Commit, arg)?;
    }
    if is_trivial_verify_cmd(req.verify_cmd.as_slice()) {
        return Err(ModelVisibleToolError::CommitVerificationFailed {
            exit_code: None,
            output_preview: "verify: requires a non-trivial verification command".into(),
        });
    }
    Ok(())
}

impl WireFormatCodec<CommitRequest> for GitTrailerCodec {
    native_surface!(
        CommitRequest,
        WireCodecAst::GitTrailerBlock(TrailerBlockSpec {
            required_trailers: vec!["verify".into()],
            optional_trailers: vec![],
        }),
        "message ↵ verify: argv…"
    );

    fn encode_wire(req: &CommitRequest) -> WireResult<String> {
        check_commit(req)?;
        let words = req
            .verify_cmd
            .as_slice()
            .iter()
            .map(|word| quote(ExoChannel::Commit, word))
            .collect::<WireResult<Vec<_>>>()?;
        Ok(format!(
            "{}\nverify: {}",
            req.message,
            words.join(" ").replace('\n', "\n ")
        ))
    }

    fn decode_wire(raw: &str) -> WireResult<CommitRequest> {
        const CH: ExoChannel = ExoChannel::Commit;
        let (message, trailer) = text(CH, raw)?
            .rsplit_once("\nverify: ")
            .ok_or_else(|| invalid(CH, "missing final verify: trailer"))?;
        if trailer
            .split('\n')
            .skip(1)
            .any(|line| !line.starts_with(' '))
        {
            return Err(invalid(CH, "indent each verify: continuation line with a space, or put the entire command on one line"));
        }
        let words = shlex::split(&trailer.replace("\n ", "\n"))
            .ok_or_else(|| invalid(CH, "invalid argv quoting"))?;
        let req = CommitRequest {
            message: message.into(),
            verify_cmd: nonempty(CH, words)?,
        };
        check_commit(&req)?;
        Ok(req)
    }
}
