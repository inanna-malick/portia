//! `frunk_core::hlist` (`HCons` / `HNil`) heterogeneous toolbelt composition with compile-time
//! duplicate-`ExoChannel` bitmask rejection and generic `JsonTool<T: ExoToolSpec>` interoperability.

use super::WireCodecAst;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::ExoToolSpec;
use crate::types::ExoToolCall;
use frunk_core::hlist::{HCons, HNil};
use portia_core::exo::{decode_strict_json_object, ExoChannel};
use portia_core::GrammarCartridgeSpec;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::marker::PhantomData;

/// Compiled runtime entry for a single [`ExoChannel`] produced from a [`TypedChannelTool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledChannelWire {
    pub channel: ExoChannel,
    pub ast: WireCodecAst,
    pub synopsis_line: String,
    pub grammar: GrammarCartridgeSpec,
}

/// Bidirectional wire codec binding an algebraic [`WireCodecAst`] to its `llguidance` grammar,
/// compact Byte-0 synopsis, canonical encoder, and strict parser.
pub trait WireFormatCodec<Req> {
    fn wire_ast() -> WireCodecAst;

    fn compile_grammar() -> Result<GrammarCartridgeSpec, HarnessInternalError>;

    fn render_synopsis(channel: ExoChannel, description: &'static str) -> String;

    fn encode_wire(req: &Req) -> Result<String, ModelVisibleToolError>;

    fn decode_wire(raw: &str) -> Result<Req, ModelVisibleToolError>;
}

/// Single-channel typed tool specification composable into a `frunk_core::HList!` toolbelt.
pub trait TypedChannelTool {
    const CHANNEL: ExoChannel;
    const DESCRIPTION: &'static str;

    type Request: Clone + Debug + PartialEq + Eq;
    type Codec: WireFormatCodec<Self::Request>;

    fn into_exo_call(req: Self::Request) -> ExoToolCall;

    fn try_borrow_exo_call(call: &ExoToolCall) -> Option<&Self::Request>;

    fn compile_channel_wire() -> Result<CompiledChannelWire, HarnessInternalError> {
        Ok(CompiledChannelWire {
            channel: Self::CHANNEL,
            ast: Self::Codec::wire_ast(),
            synopsis_line: Self::Codec::render_synopsis(Self::CHANNEL, Self::DESCRIPTION),
            grammar: Self::Codec::compile_grammar()?,
        })
    }
}

/// First-class adapter lifting any `T: ExoToolSpec + Serialize` (`JSON-Schema / Web-API / DTO`)
/// into [`WireFormatCodec<T>`].
pub struct JsonObjectCodec<T>(PhantomData<T>);

impl<T: ExoToolSpec + Serialize> WireFormatCodec<T> for JsonObjectCodec<T> {
    fn wire_ast() -> WireCodecAst {
        WireCodecAst::JsonObject(T::args_schema())
    }

    fn compile_grammar() -> Result<GrammarCartridgeSpec, HarnessInternalError> {
        Self::wire_ast().grammar(T::CHANNEL)
    }

    fn render_synopsis(channel: ExoChannel, description: &'static str) -> String {
        format!("- `{channel}` (json): {description}")
    }

    fn encode_wire(req: &T) -> Result<String, ModelVisibleToolError> {
        let wire =
            serde_json::to_string(req).map_err(|err| ModelVisibleToolError::InvalidToolJson {
                detail: err.to_string(),
            })?;
        Self::decode_wire(&wire)?;
        Ok(wire)
    }

    fn decode_wire(raw: &str) -> Result<T, ModelVisibleToolError> {
        let map = decode_strict_json_object(raw).map_err(|err| {
            ModelVisibleToolError::InvalidToolJson {
                detail: err.to_string(),
            }
        })?;
        T::decode_strict(&map)
    }
}

/// Generic marker pairing a JSON-Schema `T: ExoToolSpec` with a channel projection tag `P`.
pub struct JsonTool<T, P>(PhantomData<(T, P)>);

#[inline]
const fn channel_bit_index(ch: ExoChannel) -> u8 {
    match ch {
        ExoChannel::Read => 0,
        ExoChannel::Rg => 1,
        ExoChannel::Edit => 2,
        ExoChannel::Bash => 3,
        ExoChannel::Python => 4,
        ExoChannel::Fold => 5,
        ExoChannel::Commit => 6,
        ExoChannel::Rewind => 7,
        ExoChannel::Fork => 8,
        ExoChannel::MsgSubagent => 9,
        ExoChannel::MsgParent => 10,
        ExoChannel::Escalate => 11,
        ExoChannel::Respond => 12,
    }
}

/// Type-level heterogeneous toolset implemented over `frunk_core::hlist::{HNil, HCons}`.
pub trait ToolsetHList {
    /// Compile-time uniqueness witness: duplicate `ExoChannel` entries fail `const` evaluation!
    const CHANNEL_MASK: u16;

    fn collect_compiled_wires(
        out: &mut BTreeMap<ExoChannel, CompiledChannelWire>,
    ) -> Result<(), HarnessInternalError>;

    fn append_byte0_legend(out: &mut String);

    fn encode_exo_call(call: &ExoToolCall) -> Result<String, ModelVisibleToolError>;

    fn decode_exo_call(
        channel: ExoChannel,
        raw: &str,
    ) -> Result<ExoToolCall, ModelVisibleToolError>;
}

impl ToolsetHList for HNil {
    const CHANNEL_MASK: u16 = 0;

    fn collect_compiled_wires(
        _out: &mut BTreeMap<ExoChannel, CompiledChannelWire>,
    ) -> Result<(), HarnessInternalError> {
        Ok(())
    }

    fn append_byte0_legend(_out: &mut String) {}

    fn encode_exo_call(call: &ExoToolCall) -> Result<String, ModelVisibleToolError> {
        Err(ModelVisibleToolError::IllegalToolCall {
            tool: call.channel().to_string(),
            detail: "channel is not mounted in active ToolsetHList".to_string(),
        })
    }

    fn decode_exo_call(
        channel: ExoChannel,
        _raw: &str,
    ) -> Result<ExoToolCall, ModelVisibleToolError> {
        Err(ModelVisibleToolError::IllegalToolCall {
            tool: channel.to_string(),
            detail: "channel is not mounted in active ToolsetHList".to_string(),
        })
    }
}

impl<H: TypedChannelTool, T: ToolsetHList> ToolsetHList for HCons<H, T> {
    const CHANNEL_MASK: u16 = {
        let bit = 1u16 << channel_bit_index(H::CHANNEL);
        assert!(
            (T::CHANNEL_MASK & bit) == 0,
            "duplicate ExoChannel mounted in frunk HList toolset"
        );
        T::CHANNEL_MASK | bit
    };

    fn collect_compiled_wires(
        out: &mut BTreeMap<ExoChannel, CompiledChannelWire>,
    ) -> Result<(), HarnessInternalError> {
        let _ = Self::CHANNEL_MASK;
        out.insert(H::CHANNEL, H::compile_channel_wire()?);
        T::collect_compiled_wires(out)
    }

    fn append_byte0_legend(out: &mut String) {
        let _ = Self::CHANNEL_MASK;
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&H::Codec::render_synopsis(H::CHANNEL, H::DESCRIPTION));
        T::append_byte0_legend(out);
    }

    fn encode_exo_call(call: &ExoToolCall) -> Result<String, ModelVisibleToolError> {
        let _ = Self::CHANNEL_MASK;
        if let Some(req) = H::try_borrow_exo_call(call) {
            return H::Codec::encode_wire(req);
        }
        T::encode_exo_call(call)
    }

    fn decode_exo_call(
        channel: ExoChannel,
        raw: &str,
    ) -> Result<ExoToolCall, ModelVisibleToolError> {
        let _ = Self::CHANNEL_MASK;
        if channel == H::CHANNEL {
            let req = H::Codec::decode_wire(raw)?;
            return Ok(H::into_exo_call(req));
        }
        T::decode_exo_call(channel, raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BashRequest, LineSpanSpec, NonEmptyVec, ReadRequest, WorkspaceRelPath};
    use frunk_core::HList;

    enum ReadJsonProj {}
    impl TypedChannelTool for JsonTool<ReadRequest, ReadJsonProj> {
        const CHANNEL: ExoChannel = ReadRequest::CHANNEL;
        const DESCRIPTION: &'static str = ReadRequest::DESCRIPTION;
        type Request = ReadRequest;
        type Codec = JsonObjectCodec<ReadRequest>;

        fn into_exo_call(req: Self::Request) -> ExoToolCall {
            ExoToolCall::Read(req)
        }

        fn try_borrow_exo_call(call: &ExoToolCall) -> Option<&Self::Request> {
            match call {
                ExoToolCall::Read(r) => Some(r),
                ExoToolCall::Rg(_)
                | ExoToolCall::Edit(_)
                | ExoToolCall::Bash(_)
                | ExoToolCall::Python(_)
                | ExoToolCall::Fold(_)
                | ExoToolCall::Commit(_)
                | ExoToolCall::Rewind(_)
                | ExoToolCall::Fork(_)
                | ExoToolCall::MsgSubagent(_)
                | ExoToolCall::MsgParent(_)
                | ExoToolCall::Escalate(_)
                | ExoToolCall::Respond(_) => None,
            }
        }
    }

    enum BashJsonProj {}
    impl TypedChannelTool for JsonTool<BashRequest, BashJsonProj> {
        const CHANNEL: ExoChannel = BashRequest::CHANNEL;
        const DESCRIPTION: &'static str = BashRequest::DESCRIPTION;
        type Request = BashRequest;
        type Codec = JsonObjectCodec<BashRequest>;

        fn into_exo_call(req: Self::Request) -> ExoToolCall {
            ExoToolCall::Bash(req)
        }

        fn try_borrow_exo_call(call: &ExoToolCall) -> Option<&Self::Request> {
            match call {
                ExoToolCall::Bash(b) => Some(b),
                ExoToolCall::Read(_)
                | ExoToolCall::Rg(_)
                | ExoToolCall::Edit(_)
                | ExoToolCall::Python(_)
                | ExoToolCall::Fold(_)
                | ExoToolCall::Commit(_)
                | ExoToolCall::Rewind(_)
                | ExoToolCall::Fork(_)
                | ExoToolCall::MsgSubagent(_)
                | ExoToolCall::MsgParent(_)
                | ExoToolCall::Escalate(_)
                | ExoToolCall::Respond(_) => None,
            }
        }
    }

    type TwoJsonTools = HList![
        JsonTool<ReadRequest, ReadJsonProj>,
        JsonTool<BashRequest, BashJsonProj>,
    ];

    #[test]
    fn frunk_hlist_toolbelt_roundtrips_and_seals_unmounted_channels() {
        let mut wires = BTreeMap::new();
        TwoJsonTools::collect_compiled_wires(&mut wires).expect("compile wires");
        assert_eq!(wires.len(), 2);
        assert!(matches!(
            wires[&ExoChannel::Read].ast,
            WireCodecAst::JsonObject(_)
        ));

        let call = ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/lib.rs").expect("valid path"),
                lo: Some(10),
                hi: Some(40),
            }),
        });
        let wire = TwoJsonTools::encode_exo_call(&call).expect("encode");
        let decoded = TwoJsonTools::decode_exo_call(ExoChannel::Read, &wire).expect("decode");
        assert_eq!(decoded, call);

        let err = TwoJsonTools::decode_exo_call(ExoChannel::Edit, "{}")
            .expect_err("unmounted channel must reject");
        assert!(matches!(err, ModelVisibleToolError::IllegalToolCall { .. }));
    }
}
