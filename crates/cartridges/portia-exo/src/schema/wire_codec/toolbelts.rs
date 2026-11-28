use super::*;
use frunk_core::HList;
use std::marker::PhantomData;

pub struct ChannelTool<Request, Codec>(PhantomData<(Request, Codec)>);

macro_rules! bind {
    ($variant:ident, $request:ty, $codec:ty) => {
        type $variant = ChannelTool<$request, $codec>;
        impl<C: WireFormatCodec<$request>> TypedChannelTool for ChannelTool<$request, C> {
            const CHANNEL: ExoChannel = <$request as ExoToolSpec>::CHANNEL;
            const DESCRIPTION: &'static str = <$request as ExoToolSpec>::DESCRIPTION;
            type Request = $request;
            type Codec = C;
            fn into_exo_call(req: Self::Request) -> ExoToolCall {
                ExoToolCall::$variant(req)
            }
            fn try_borrow_exo_call(call: &ExoToolCall) -> Option<&Self::Request> {
                if let ExoToolCall::$variant(req) = call {
                    Some(req)
                } else {
                    None
                }
            }
        }
    };
}

bind!(Read, ReadRequest, FileLocusCodec);
bind!(Rg, RgRequest, PosixCliFlagsCodec);
bind!(Edit, EditRequest, ConflictPatchCodec);
bind!(Bash, BashRequest, RawCommandCodec);
bind!(Python, PythonRequest, UnescapedBodyCodec);
bind!(Fold, FoldRequest, FluentFoldCodec);
bind!(Commit, CommitRequest, GitTrailerCodec);
bind!(Rewind, RewindRequest, UnescapedBodyCodec);
bind!(Fork, ForkRequest, MarkdownSectionCodec);
bind!(MsgSubagent, MsgSubagentRequest, UnescapedBodyCodec);
bind!(MsgParent, MsgParentRequest, UnescapedBodyCodec);
bind!(Escalate, EscalateRequest, UnescapedBodyCodec);
bind!(Respond, RespondRequest, UnescapedBodyCodec);

impl<T, P> TypedChannelTool for JsonTool<T, P>
where
    T: ExoToolSpec + Serialize + Clone + std::fmt::Debug + Eq,
    P: TypedChannelTool<Request = T>,
{
    const CHANNEL: ExoChannel = T::CHANNEL;
    const DESCRIPTION: &'static str = T::DESCRIPTION;
    type Request = T;
    type Codec = JsonObjectCodec<T>;
    fn into_exo_call(req: T) -> ExoToolCall {
        P::into_exo_call(req)
    }
    fn try_borrow_exo_call(call: &ExoToolCall) -> Option<&T> {
        P::try_borrow_exo_call(call)
    }
}

type Json<P> = JsonTool<<P as TypedChannelTool>::Request, P>;

pub type NativeCodingToolset = HList![
    Read,
    Rg,
    Edit,
    Bash,
    Python,
    Fold,
    Commit,
    Rewind,
    Fork,
    MsgSubagent,
    MsgParent,
    Escalate,
    Respond
];
pub type ReviewerReadOnlyToolset =
    HList![Read, Rg, Bash, Python, Fold, MsgParent, Escalate, Respond];

pub struct LegacyPythonCodec;

impl WireFormatCodec<PythonRequest> for LegacyPythonCodec {
    fn wire_ast() -> WireCodecAst {
        WireCodecAst::Unconstrained
    }
    fn compile_grammar() -> Result<GrammarCartridgeSpec, HarnessInternalError> {
        Self::wire_ast().grammar(ExoChannel::Python)
    }
    fn render_synopsis(channel: ExoChannel, description: &'static str) -> String {
        format!("- `{channel}` (raw source): {description}")
    }
    fn encode_wire(req: &PythonRequest) -> WireResult<String> {
        text(ExoChannel::Python, &req.source)?;
        if req.timeout_ms == Some(0) {
            return Err(invalid(ExoChannel::Python, "timeout_ms must be positive"));
        }
        if req.timeout_ms.is_some()
            || req.source.trim_start().starts_with('{')
            || req.source.trim().is_empty()
        {
            JsonObjectCodec::encode_wire(req)
        } else {
            Ok(req.source.clone())
        }
    }
    fn decode_wire(raw: &str) -> WireResult<PythonRequest> {
        if raw.contains('\0') || raw.trim().is_empty() {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "python payload must be non-blank and NUL-free".into(),
            });
        }
        if raw.trim_start().starts_with('{') {
            if let Ok(args) = portia_core::exo::decode_strict_json_object(raw) {
                if args.contains_key("source") {
                    return PythonRequest::decode_strict(&args);
                }
            }
        }
        Ok(PythonRequest {
            source: raw.to_owned(),
            timeout_ms: None,
        })
    }
}

pub type LegacyJsonToolset = HList![Json<Read>, Json<Rg>, Json<Edit>, Json<Bash>, ChannelTool<PythonRequest, LegacyPythonCodec>, ChannelTool<FoldRequest, sections::LegacyCompatFoldCodec>, Json<Commit>, Json<Rewind>, Json<Fork>, Json<MsgSubagent>, Json<MsgParent>, Json<Escalate>, Json<Respond>];
