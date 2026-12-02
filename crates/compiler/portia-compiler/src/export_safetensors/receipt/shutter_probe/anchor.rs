//! Replay opposite task boundaries from exactly the same live, armed prefix.
use super::*;
use portia_arch::wire::deployment::recurrent::{ShutterRole, TurnAnchorProof};
use portia_core::{format_user_prompt_envelope, Mode, ObservationWireChunk, PrefillSegmentKind};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registration {
    slot: ClipboardSlotId,
    /// Same body text is presented once by the operator and once inside a tool reply.
    body: String,
    /// Each installed terminal scope supplies its own model-generated payload.
    terminal_bodies: std::collections::BTreeMap<Mode, String>,
}

#[derive(Serialize)]
pub(super) struct Trial {
    pub(super) case: usize,
    operator: [Span; 1],
    tool: [Span; 1],
    terminals: std::collections::BTreeMap<Mode, [Span; 2]>,
}

pub(super) fn trials(
    registrations: &[Registration],
    cases: &[Case],
    host: &RecurrentHost,
    tokenizer: &portia_arch::bpe_encoder::HfPlainBpeEncoder,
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
                    && r.terminal_bodies.keys().copied().collect::<BTreeSet<_>>()
                        == required_terminals,
                "invalid, duplicate, or unregistered task boundary"
            );
            let case = cases
                .iter()
                .position(|c| c.slot == r.slot && c.driver.as_ref().is_some_and(|d| d.role.read()))
                .context("turn anchor lacks a real installed read phase")?;
            let observation = ObservationWireChunk::from_tool_response_text(Mode::Read, &r.body);
            let terminals = r
                .terminal_bodies
                .iter()
                .map(|(&mode, body)| -> Result<_> {
                    match mode {
                        Mode::Result => {
                            portia_sql_types::ResultPayload::parse_wire_commit(body)?;
                        }
                        Mode::Abstain => {
                            portia_sql_types::validate_terminal_prose_wire_safety(body)
                                .map_err(anyhow::Error::msg)?;
                        }
                        _ => anyhow::bail!("nonterminal return from a task scope"),
                    }
                    let closing = format!("{}<|im_end|>\n", mode.route_tag().close_tag());
                    Ok((
                        mode,
                        [
                            encode(CartridgeBank::ModePayload(mode), body)?,
                            encode(CartridgeBank::Base, &closing)?,
                        ],
                    ))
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
struct RawTrial {
    case: usize,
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
    let mut signed_state = f32::INFINITY;
    let mut signed_read = f32::INFINITY;
    let mut muted = 0f32;
    let mut protected = 0f32;
    ensure!(
        raw.terminals.keys().eq(trial.terminals.keys()),
        "missing terminal task-anchor arm"
    );
    for (arm, sign) in [(&raw.operator, -1.), (&raw.tool, 1.)]
        .into_iter()
        .chain(raw.terminals.values().map(|arm| (arm, -1.)))
    {
        ensure!(
            arm.state.before == raw.tool.state.before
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
    Ok(TurnAnchorProof {
        signed_state_floor: metric(signed_state.max(0.))?,
        signed_read_floor: metric(signed_read.max(0.))?,
        retained_state_drift: metric(delta(&raw.tool.state.before, &raw.tool.state.after)?)?,
        muted_logits_max_abs: metric(muted)?,
        sibling_max_abs: metric(protected)?,
    })
}
