use super::*;

pub struct UnescapedBodyCodec;
pub struct RawCommandCodec;

pub(super) const META: &str = "# @exo ";
pub(super) const SEPARATOR: &str = "# @exo ---\n";

fn header_error(channel: ExoChannel, detail: impl std::fmt::Display) -> ModelVisibleToolError {
    invalid(channel, format!("{detail}; expected `# @exo key: value` followed by newline, or `# @exo ---` on its own line before a literal body"))
}

fn required_body(channel: ExoChannel, body: &str) -> WireResult<&str> {
    if body.trim().is_empty() {
        return Err(invalid(channel, "missing body: expected non-whitespace text"));
    }
    text(channel, body)
}

#[derive(Default)]
struct Writer(String);

impl Writer {
    fn push(&mut self, channel: ExoChannel, key: &str, value: &str) -> WireResult<()> {
        let value = field(text(channel, value)?);
        self.header(key, &value);
        Ok(())
    }

    fn header(&mut self, key: &str, value: &str) {
        self.0.push_str(&format!("{META}{key}: {value}\n"));
    }

    fn finish(mut self, channel: ExoChannel, body: &str) -> WireResult<String> {
        required_body(channel, body)?;
        if body.starts_with(META) {
            self.0.push_str(SEPARATOR);
        }
        self.0.push_str(body);
        Ok(self.0)
    }
}

struct Reader<'a> {
    channel: ExoChannel,
    rest: &'a str,
}

impl<'a> Reader<'a> {
    fn header(&mut self, key: &str) -> WireResult<Option<&'a str>> {
        let Some(raw) = self
            .rest
            .strip_prefix(META)
            .and_then(|s| s.strip_prefix(key))
            .and_then(|s| s.strip_prefix(": "))
        else {
            return Ok(None);
        };
        let (val, tail) = raw
            .split_once('\n')
            .ok_or_else(|| header_error(self.channel, "unterminated header"))?;
        if val.is_empty() || val.contains(['\r', '\0']) {
            return Err(header_error(self.channel, format!("invalid {key} value")));
        }
        self.rest = tail;
        Ok(Some(val))
    }

    fn optional(&mut self, key: &str) -> WireResult<Option<String>> {
        self.header(key)?
            .map(|value| {
                unfield(self.channel, value).map_err(|err| header_error(self.channel, err))
            })
            .transpose()
    }

    fn many<T, E: std::fmt::Display>(
        &mut self,
        key: &str,
        parse: impl Fn(&str) -> Result<T, E>,
    ) -> WireResult<Vec<T>> {
        let mut values = Vec::new();
        while let Some(val) = self.header(key)? {
            values.push(parse(val).map_err(|err| header_error(self.channel, err))?);
        }
        Ok(values)
    }

    fn paths(&mut self, key: &str) -> WireResult<Vec<WorkspaceRelPath>> {
        let mut paths = Vec::new();
        while let Some(value) = self.header(key)? {
            paths.push(
                path_field(self.channel, value).map_err(|err| header_error(self.channel, err))?,
            );
        }
        Ok(paths)
    }

    fn body(self) -> WireResult<String> {
        let body = if let Some(raw) = self.rest.strip_prefix(SEPARATOR) {
            raw
        } else if self.rest.starts_with(META) {
            return Err(header_error(
                self.channel,
                "unknown, repeated or misplaced metadata header",
            ));
        } else {
            self.rest
        };
        Ok(required_body(self.channel, body)?.into())
    }
}

fn timed_encode(channel: ExoChannel, body: &str, timeout: Option<u64>) -> WireResult<String> {
    let mut out = Writer::default();
    if let Some(ms) = timeout {
        if ms == 0 {
            return Err(invalid(channel, "timeout_ms must be positive"));
        }
        out.push(channel, "timeout_ms", &ms.to_string())?;
    }
    out.finish(channel, body)
}

fn timed_decode(channel: ExoChannel, raw: &str) -> WireResult<(String, Option<u64>)> {
    let mut reader = Reader { channel, rest: raw };
    let ms = reader
        .header("timeout_ms")?
        .map(|s| {
            number::<std::num::NonZeroU64>(channel, s)
                .map(|ms| ms.get())
                .map_err(|_| header_error(channel, "timeout_ms must be a positive integer"))
        })
        .transpose()?;
    Ok((reader.body()?, ms))
}

impl WireFormatCodec<BashRequest> for RawCommandCodec {
    native_surface!(
        BashRequest,
        WireCodecAst::RawCommandLine(RawCommandSpec {
            allow_multiline: true,
            max_bytes: NonZeroUsize::MAX,
        }),
        "[# @exo timeout_ms: n ↵] raw command"
    );
    fn encode_wire(req: &BashRequest) -> WireResult<String> {
        timed_encode(ExoChannel::Bash, &req.cmd, req.timeout_ms)
    }
    fn decode_wire(raw: &str) -> WireResult<BashRequest> {
        let (cmd, timeout_ms) = timed_decode(ExoChannel::Bash, raw)?;
        Ok(BashRequest { cmd, timeout_ms })
    }
}

macro_rules! body_surface {
    ($req:ty, $syntax:literal) => {
        native_surface!(
            $req,
            WireCodecAst::UnescapedBody(UnescapedBodySpec {
                forbid_empty: true,
                max_bytes: NonZeroUsize::MAX,
            }),
            $syntax
        );
    };
}

impl WireFormatCodec<PythonRequest> for UnescapedBodyCodec {
    body_surface!(PythonRequest, "[# @exo timeout_ms: n ↵] raw source");
    fn encode_wire(req: &PythonRequest) -> WireResult<String> {
        timed_encode(ExoChannel::Python, &req.source, req.timeout_ms)
    }
    fn decode_wire(raw: &str) -> WireResult<PythonRequest> {
        let (source, timeout_ms) = timed_decode(ExoChannel::Python, raw)?;
        Ok(PythonRequest { source, timeout_ms })
    }
}

impl WireFormatCodec<RespondRequest> for UnescapedBodyCodec {
    body_surface!(RespondRequest, "[# @exo changed_path: path ↵]* summary");
    fn encode_wire(req: &RespondRequest) -> WireResult<String> {
        let mut out = Writer::default();
        for path in &req.changed_paths {
            out.header("changed_path", &quote_path(path));
        }
        out.finish(ExoChannel::Respond, &req.summary)
    }
    fn decode_wire(raw: &str) -> WireResult<RespondRequest> {
        let mut reader = Reader {
            channel: ExoChannel::Respond,
            rest: raw,
        };
        Ok(RespondRequest {
            changed_paths: reader.paths("changed_path")?,
            summary: reader.body()?,
        })
    }
}

impl WireFormatCodec<RewindRequest> for UnescapedBodyCodec {
    body_surface!(RewindRequest, "# @exo to_turn: tN ↵ lesson");
    fn encode_wire(req: &RewindRequest) -> WireResult<String> {
        let mut out = Writer::default();
        out.push(ExoChannel::Rewind, "to_turn", &req.to_turn.to_slug())?;
        out.finish(ExoChannel::Rewind, &req.lesson)
    }
    fn decode_wire(raw: &str) -> WireResult<RewindRequest> {
        let mut reader = Reader {
            channel: ExoChannel::Rewind,
            rest: raw,
        };
        let slug = reader
            .header("to_turn")?
            .ok_or_else(|| header_error(ExoChannel::Rewind, "missing to_turn header"))?;
        let to_turn = TurnId::parse_slug(slug)
            .filter(|turn| turn.to_slug() == slug)
            .ok_or_else(|| {
                header_error(ExoChannel::Rewind, "to_turn must be a turn slug, e.g. t3")
            })?;
        Ok(RewindRequest {
            to_turn,
            lesson: reader.body()?,
        })
    }
}

impl WireFormatCodec<MsgSubagentRequest> for UnescapedBodyCodec {
    body_surface!(
        MsgSubagentRequest,
        "# @exo to: actor ↵ … [# @exo grant_path: path ↵]* directive"
    );
    fn encode_wire(req: &MsgSubagentRequest) -> WireResult<String> {
        const CH: ExoChannel = ExoChannel::MsgSubagent;
        let mut out = Writer::default();
        for actor in req.to.as_slice() {
            out.push(CH, "to", actor.as_str())?;
        }
        for path in &req.grant_paths {
            out.header("grant_path", &quote_path(path));
        }
        out.finish(CH, &req.directive)
    }
    fn decode_wire(raw: &str) -> WireResult<MsgSubagentRequest> {
        const CH: ExoChannel = ExoChannel::MsgSubagent;
        let mut reader = Reader {
            channel: CH,
            rest: raw,
        };
        let actors = reader.many("to", |value| ActorId::new(value))?;
        Ok(MsgSubagentRequest {
            to: nonempty(CH, actors).map_err(|_| header_error(CH, "missing to header"))?,
            grant_paths: reader.paths("grant_path")?,
            directive: reader.body()?,
        })
    }
}

impl WireFormatCodec<MsgParentRequest> for UnescapedBodyCodec {
    body_surface!(
        MsgParentRequest,
        "[# @exo symbol: … ↵] [# @exo sig: … ↵] [# @exo blocking: true ↵] intent"
    );
    fn encode_wire(req: &MsgParentRequest) -> WireResult<String> {
        const CH: ExoChannel = ExoChannel::MsgParent;
        let mut out = Writer::default();
        if let Some(symbol) = &req.symbol {
            out.push(CH, "symbol", symbol)?;
        }
        if let Some(sig) = &req.sig {
            out.push(CH, "sig", sig)?;
        }
        if req.blocking {
            out.push(CH, "blocking", "true")?;
        }
        out.finish(CH, &req.intent)
    }
    fn decode_wire(raw: &str) -> WireResult<MsgParentRequest> {
        const CH: ExoChannel = ExoChannel::MsgParent;
        let mut reader = Reader {
            channel: CH,
            rest: raw,
        };
        let symbol = reader.optional("symbol")?;
        let sig = reader.optional("sig")?;
        let blocking = reader
            .header("blocking")?
            .map(|s| {
                s.parse::<bool>()
                    .map_err(|_| header_error(CH, "blocking must be true or false"))
            })
            .transpose()?
            .unwrap_or(false);
        Ok(MsgParentRequest {
            symbol,
            sig,
            blocking,
            intent: reader.body()?,
        })
    }
}

impl WireFormatCodec<EscalateRequest> for UnescapedBodyCodec {
    body_surface!(EscalateRequest, "# @exo option: resolution ↵ … blocker");
    fn encode_wire(req: &EscalateRequest) -> WireResult<String> {
        const CH: ExoChannel = ExoChannel::Escalate;
        let mut out = Writer::default();
        for option in req.options.as_slice() {
            out.push(CH, "option", option)?;
        }
        out.finish(CH, &req.blocker)
    }
    fn decode_wire(raw: &str) -> WireResult<EscalateRequest> {
        const CH: ExoChannel = ExoChannel::Escalate;
        let mut reader = Reader {
            channel: CH,
            rest: raw,
        };
        Ok(EscalateRequest {
            options: nonempty(CH, reader.many("option", |value| unfield(CH, value))?)
                .map_err(|_| header_error(CH, "missing option header"))?,
            blocker: reader.body()?,
        })
    }
}
