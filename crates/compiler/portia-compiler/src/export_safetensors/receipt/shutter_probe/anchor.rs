//! Replay opposite task boundaries from exactly the same live, armed prefix.
use super::*;
use portia_arch::bpe_encoder::HfPlainBpeEncoder;
use portia_arch::wire::deployment::recurrent::{ShutterRole, TurnAnchorBounds, TurnAnchorProof};
use portia_arch::wire::deployment::BankProtocol;
use portia_core::machine::{
    ConsumeTokenReply, IndexedContinuation, PrefillReply, SampleTokenReply, TurnCoalgebraStep,
};
use portia_core::relay::protocol::{QwenChatMlProtocol, QwenTurnGrammarSpec, WireProtocol};
use portia_core::relay::{
    BankResolutionPolicy, GrammarCartridgeSpec, LegalModeSet, QwenTurnWireStyle,
};
use portia_core::{format_user_prompt_envelope, Mode, ObservationWireChunk, PrefillSegmentKind};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registration {
    slot: ClipboardSlotId,
    /// Same body text is presented once by the operator and once inside a tool reply.
    body: String,
    /// All generated IDs of each registered terminal turn, excluding harness prefills.
    terminal_sampled_tokens: std::collections::BTreeMap<Mode, Vec<u32>>,
}

#[derive(Serialize)]
pub(super) struct Trial {
    pub(super) case: usize,
    operator: [Span; 1],
    tool: [Span; 1],
    terminals: std::collections::BTreeMap<Mode, TerminalTrial>,
}

#[derive(Serialize)]
struct TerminalTrial {
    before_payload: Vec<Span>,
    payload_and_seal: Vec<Span>,
}

/// Run the live token-stepped relay. Only model-owned IDs come from the registration.
/// Its harness supplies the opener, any unconsumed part of a straddled delimiter, and the seal.
fn terminal_spans(
    mode: Mode,
    sampled: &[u32],
    protocol: BankProtocol,
    tokenizer: &HfPlainBpeEncoder,
    vocab: usize,
) -> Result<TerminalTrial> {
    let style = match protocol {
        BankProtocol::QwenPreThinkWithPlan => QwenTurnWireStyle::PreThinkWithPlan,
        BankProtocol::QwenPostThinkDirect => QwenTurnWireStyle::PostThinkDirect,
        BankProtocol::InklingExo => anyhow::bail!("SQL terminal replay requires a Qwen relay"),
    };
    let grammar = QwenTurnGrammarSpec::try_new(
        LegalModeSet::new([mode]),
        [(mode, GrammarCartridgeSpec::Unconstrained)].into(),
    )?
    .with_wire_style(style);
    // Return requested banks to the stock runner, which applies the actual manifest.
    let mut step = QwenChatMlProtocol::begin_turn_coalgebra(
        BankResolutionPolicy::AllRequestedMounted,
        &grammar,
        None,
        // Result and Abstain use the relay's native JSON/prose literal scanner.
        |_| unreachable!("a terminal-only relay cannot scan SQL literals"),
    );
    let mut spans: Vec<Span> = Vec::new();
    let mut consume = |bank, ids: &[u32]| {
        if let Some(prior) = spans.last_mut().filter(|s| s.bank == bank) {
            prior.tokens.extend_from_slice(ids);
        } else {
            spans.push(Span {
                bank,
                tokens: ids.to_vec(),
            });
        }
    };
    let mut tokens = sampled.iter().copied();
    loop {
        step = match step {
            TurnCoalgebraStep::Prefill { req, cont } => {
                let text = req.chunk.as_str();
                let ids = tokenizer.encode_checkpoint_wire(text)?;
                ensure!(
                    !ids.is_empty()
                        && ids.iter().all(|&id| (id as usize) < vocab)
                        && tokenizer.decode_checkpoint_wire(&ids)? == text,
                    "terminal relay prefill cannot round-trip through the installed tokenizer"
                );
                consume(req.requested_bank, &ids);
                cont.resume(PrefillReply {
                    token_ids: ids,
                    ..Default::default()
                })?
            }
            TurnCoalgebraStep::SampleToken { cont, .. } => {
                let id = tokens
                    .next()
                    .context("incomplete registered terminal turn")?;
                ensure!(
                    (id as usize) < vocab,
                    "terminal token exceeds physical vocabulary"
                );
                let piece = tokenizer.decode_checkpoint_wire(&[id])?;
                ensure!(!piece.is_empty(), "terminal token has no wire bytes");
                cont.resume(SampleTokenReply {
                    token_id: id,
                    token_piece: piece,
                    token_ids: vec![id],
                })?
            }
            TurnCoalgebraStep::ConsumeToken { req, cont } => {
                consume(req.requested_bank, &[req.token_id]);
                cont.resume(ConsumeTokenReply {
                    token_ids: vec![req.token_id],
                    ..Default::default()
                })?
            }
            TurnCoalgebraStep::Complete(turn) => {
                ensure!(
                    turn.mode == mode && tokens.next().is_none(),
                    "registered terminal tokens disagree with the completed turn"
                );
                if mode == Mode::Abstain {
                    portia_sql_types::validate_terminal_prose_wire_safety(&turn.payload)
                        .map_err(anyhow::Error::msg)?;
                }
                break;
            }
            TurnCoalgebraStep::GenerateSpan { .. } => {
                anyhow::bail!("unexpected opaque span on Qwen terminal wire")
            }
        };
    }
    let entry = spans.iter().position(|span| span.bank == CartridgeBank::ModePayload(mode))
        .context("terminal replay has no physical payload entry")?;
    let payload_and_seal = spans.split_off(entry);
    Ok(TerminalTrial { before_payload: spans, payload_and_seal })
}

pub(super) fn trials(
    registrations: &[Registration],
    cases: &[Case],
    host: &RecurrentHost,
    tokenizer: &HfPlainBpeEncoder,
    protocol: BankProtocol,
    vocab: usize,
) -> Result<Vec<Trial>> {
    let user = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
    let tool = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
    let mut required = host
        .slots
        .iter()
        .filter(|s| s.phase_roles.contains_key(&user))
        .map(|s| s.slot)
        .collect::<BTreeSet<_>>();
    let encode = |bank, text: &str| -> Result<Span> {
        let tokens = tokenizer.encode_checkpoint_wire(text)?;
        ensure!(
            !tokens.is_empty() && tokenizer.decode_checkpoint_wire(&tokens)? == text,
            "turn anchor wire cannot round-trip through the installed tokenizer"
        );
        Ok(Span { bank, tokens })
    };
    let result = registrations
        .iter()
        .map(|r| -> Result<_> {
            let slot = host
                .slots
                .iter()
                .find(|s| s.slot == r.slot)
                .context("unknown turn anchor")?;
            let required_terminals = [Mode::Result, Mode::Abstain]
                .into_iter()
                .filter(|m| {
                    slot.phase_roles
                        .get(&CartridgeBank::ModePayload(*m))
                        .is_some_and(|r| r.clear())
                })
                .collect::<BTreeSet<_>>();
            ensure!(
                required.remove(&r.slot)
                    && slot.phase_roles.get(&user) == Some(&ShutterRole::ClearOnly)
                    && !r.body.trim().is_empty()
                    && !required_terminals.is_empty()
                    && r.terminal_sampled_tokens
                        .keys()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        == required_terminals,
                "invalid, duplicate, or unregistered task boundary"
            );
            let case = cases
                .iter()
                .position(|c| c.slot == r.slot && c.driver.as_ref().is_some_and(|d| d.role.read()))
                .context("turn anchor lacks a real installed read phase")?;
            let observation = ObservationWireChunk::from_tool_response_text(Mode::Read, &r.body);
            let terminals = r
                .terminal_sampled_tokens
                .iter()
                .map(|(&mode, ids)| {
                    Ok((mode, terminal_spans(mode, ids, protocol, tokenizer, vocab)?))
                })
                .collect::<Result<_>>()?;
            Ok(Trial {
                case,
                operator: [encode(user, &format_user_prompt_envelope(&r.body))?],
                tool: [encode(tool, observation.as_str())?],
                terminals,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        required.is_empty(),
        "missing authenticated operator/tool/terminal anchor replay"
    );
    Ok(result)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    state: Transition,
    muted_logits: Vec<f32>,
    read_effect: Vec<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OriginArms {
    operator: Arm,
    tool: Arm,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTrial {
    case: usize,
    first_tokens: OriginArms,
    operator: Arm,
    tool: Arm,
    terminals: std::collections::BTreeMap<Mode, Arm>,
}

pub(super) fn reduce(
    trial: &Trial,
    c: &Case,
    line: &[u8],
    width: usize,
    hosts: usize,
) -> Result<TurnAnchorProof> {
    let raw: RawTrial = serde_json::from_slice(line)?;
    ensure!(
        raw.case == trial.case,
        "turn anchor raw rows are out of order"
    );
    ensure!(
        raw.terminals.keys().eq(trial.terminals.keys()),
        "missing terminal task-anchor arm"
    );
    let bounds = |operator: &Arm, tool: &Arm, terminals: &[&Arm]| -> Result<TurnAnchorBounds> {
        let mut signed_state = f32::INFINITY;
        let mut signed_read = f32::INFINITY;
        let mut muted = 0f32;
        let mut protected = 0f32;
        for (arm, sign) in [(operator, -1.), (tool, 1.)]
            .into_iter()
            .chain(terminals.iter().map(|&arm| (arm, -1.)))
        {
            ensure!(
                arm.state.before == raw.tool.state.before
                    && arm.state.siblings_before == raw.tool.state.siblings_before
                    && arm.state.before.len() >= 2
                    && arm.state.before[0] - arm.state.before[1] > 1.
                    && arm.state.after.len() == arm.state.before.len()
                    && arm.read_effect.len() == width,
                "turn anchor lacks a shared armed state or complete readout"
            );
            maximum(arm.read_effect.iter().copied())?;
            maximum(arm.state.after.iter().copied())?;
            signed_state = signed_state.min(sign * (arm.state.after[0] - arm.state.after[1]));
            signed_read = signed_read.min(
                sign * (arm.read_effect[c.positive_token as usize]
                    - arm.read_effect[c.negative_token as usize]),
            );
            ensure!(
                arm.muted_logits.len() == width,
                "turn anchor omits muted output logits"
            );
            muted = muted.max(maximum(arm.muted_logits.iter().copied())?);
            protected = protected.max(sibling(&arm.state, hosts - 1)?);
        }
        Ok(TurnAnchorBounds {
            signed_state_floor: metric(signed_state.max(0.))?,
            signed_read_floor: metric(signed_read.max(0.))?,
            retained_state_drift: metric(delta(&tool.state.before, &tool.state.after)?)?,
            muted_logits_max_abs: metric(muted)?,
            sibling_max_abs: metric(protected)?,
        })
    };
    Ok(TurnAnchorProof {
        first_token: bounds(&raw.first_tokens.operator, &raw.first_tokens.tool, &[])?,
        endpoint: bounds(
            &raw.operator,
            &raw.tool,
            &raw.terminals.values().collect::<Vec<_>>(),
        )?,
    })
}
