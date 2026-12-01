//! Fixed-width integer ALU over one-hot decimal token wires. Numerators and
//! denominators are computed from token positions. Quotient stages compare and
//! subtract decimal multiples of the divisor inside the native SwiGLUs.
use super::{zeros, TensorVmError};
mod carry;
mod integer;
mod long_division;
mod physical;
mod ports;
pub use integer::lower_integer_arithmetic;
pub use long_division::{lower_digit_serial_division, DivisionRegisters};
use physical::{scaled, Circuit};

use safetensors_surgeon::{
    OutputStrategy, Qwen35AttentionPayload, Qwen35DeltaPayload, Qwen35GeometryWitness,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};

// Layout of the lexical bus at each token. Exactly one bit is active on a
// recognized token. The checkpoint's lexer supplies the input basis.
const DIGITS: usize = 10;
const ADD: usize = 10;
const SUB: usize = 11;
const MUL: usize = 12;
const DIV: usize = 13;
const EQUALS: usize = 14;
const SPACE: usize = 15;
const OTHER: usize = 16;
const LINE_START: usize = 17;
const SYMBOLS: usize = 18;

/// Residual coordinates and scales of a bounded arithmetic deployment. The
/// supplied unit and constant are the physical values at the input to the norms.
#[derive(Clone, Copy, Debug)]
pub struct DecimalPorts {
    pub constant: usize,
    pub lexical_start: usize,
    pub workspace_start: usize,
    pub readout: DecimalReadout,
    pub unit: f32,
    pub constant_level: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DecimalReadout {
    pub digit: usize,
    pub emitting_digit: usize,
    pub minus: usize,
    pub space: usize,
}

/// Supported lexical forms in the positional decimal bus.
pub fn decimal_symbol(piece: &[u8]) -> usize {
    match piece {
        [digit @ b'0'..=b'9'] => (digit - b'0') as usize,
        b"+" | b" +" => ADD,
        b"-" | b" -" => SUB,
        b"*" | b" *" => MUL,
        b"/" | b" /" => DIV,
        b"=" | b" =" => EQUALS,
        b" " => SPACE,
        b"\n" => LINE_START,
        _ => OTHER,
    }
}

fn check_ports(g: &Qwen35GeometryWitness, p: DecimalPorts) -> Result<(), TensorVmError> {
    if p.unit <= 0.0
        || !p.unit.is_finite()
        || p.constant_level <= 0.0
        || !p.constant_level.is_finite()
        || p.constant >= g.hidden_size()
        || p.lexical_start.checked_add(SYMBOLS).is_none_or(|end| {
            end > p.workspace_start || (p.lexical_start..end).contains(&p.constant)
        })
        || p.constant >= p.workspace_start
        || p.workspace_start >= g.hidden_size()
    {
        return Err(TensorVmError::InvalidConfig(
            "invalid decimal precision or residual layout".into(),
        ));
    }
    let destination = [
        p.readout.digit,
        p.readout.emitting_digit,
        p.readout.space,
        p.readout.minus,
    ];
    if destination.iter().enumerate().any(|(i, wire)| {
        *wire >= p.workspace_start
            || *wire == p.constant
            || (p.lexical_start..p.lexical_start + SYMBOLS).contains(wire)
            || destination[..i].contains(wire)
    }) {
        return Err(TensorVmError::InvalidConfig(
            "decimal readout overlaps reserved residual coordinates".into(),
        ));
    }
    Ok(())
}

fn check_digit_emissions(lexer: &crate::CompiledLexerTables) -> Result<(), TensorVmError> {
    let emit = &lexer.digit_emit;
    for n in 0..1000 {
        let text = n.to_string();
        for (buf, space) in [(&emit.head_nospace, false), (&emit.head_space, true)] {
            let start = n * crate::EMIT_ROW_WIDTH;
            let row = buf
                .get(start..start + crate::EMIT_ROW_WIDTH)
                .ok_or_else(|| {
                    TensorVmError::InvalidVocabulary("truncated decimal emitter".into())
                })?;
            let bytes = space.then_some(b' ').into_iter().chain(text.bytes());
            if row[0] as usize != bytes.clone().count()
                || !row[1..].iter().zip(bytes).all(|(&id, byte)| {
                    lexer
                        .piece_bytes_by_id
                        .get(id as usize)
                        .is_some_and(|s| s.as_slice() == [byte])
                })
            {
                return Err(TensorVmError::InvalidVocabulary(
                    "decimal output bus requires one token per digit and a separate leading space"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

/// Calibrated operand precision of the fixed-width FP32 binary ALU.
#[derive(Debug, Clone, Copy)]
pub enum IntegerOperandWidth {
    OneDigit,
    TwoDigits,
}

/// Calibrated FP32 integer microkernels, each bounded by its token-history window.
#[derive(Debug, Clone, Copy)]
pub enum DecimalProgram {
    /// Two unsigned input operands of one or two digit tokens, signed results.
    IntegerAlu { operand_digits: IntegerOperandWidth },
    /// Finite dividend window, one nonzero digit divisor, exact integral results.
    DigitSerialDivision {
        dividend_digits: std::num::NonZeroUsize,
    },
}

pub enum DecimalDeployment {
    IntegerAlu,
    DigitSerialDivision(DivisionRegisters),
}

impl crate::TensorVmBundle {
    /// Publish an FP32 stock HF checkpoint with a physically witnessed calibrated residual bus. Recompile
    /// the source checkpoint's lexical tables to verify its token IDs before
    /// binding the ports and publishing the streaming surgeon plan.
    pub fn export_qwen35_decimal(
        &self,
        source: &std::path::Path,
        destination: &std::path::Path,
        ports: DecimalPorts,
        program: DecimalProgram,
    ) -> Result<DecimalDeployment, TensorVmError> {
        let cfg = &self.manifest.config;
        if cfg.mode != crate::VmMode::Arithmetic || cfg.enable_ifeval_prompt_latches {
            return Err(TensorVmError::InvalidConfig(
                "an arithmetic bundle is required for decimal deployment".into(),
            ));
        }
        let lexer = crate::compile_bpe_chunk_lexer_from_tokenizer_json(
            &source.join("tokenizer.json"),
            &cfg.extra_stop_token_ids,
        )?;
        // A reloaded bundle intentionally omits raw token strings. The compiled
        // emission rows stay present and bind the vocabulary to each numeric ID.
        if self.lexer.digit_emit != lexer.digit_emit
            || self.lexer.vocab_size != lexer.vocab_size
            || self.lexer.lexer_table.len() != lexer.lexer_table.len()
            || self
                .lexer
                .lexer_table
                .chunks_exact(crate::NUM_LEX_ATTRS)
                .zip(lexer.lexer_table.chunks_exact(crate::NUM_LEX_ATTRS))
                .any(|(a, b)| {
                    a[..crate::lexer::COL_LAYOUT_MEALY_CLASS]
                        != b[..crate::lexer::COL_LAYOUT_MEALY_CLASS]
                })
            || (self.lexer.piece_bytes_by_id.iter().any(|s| !s.is_empty())
                && self.lexer.piece_bytes_by_id != lexer.piece_bytes_by_id)
        {
            return Err(TensorVmError::InvalidVocabulary(
                "checkpoint vocabulary differs from the compiled VM".into(),
            ));
        }
        // Verify the header inventory before allocating any geometry-sized payload.
        Qwen35HybridWidenPlan::zero_widen_identity(0, 0, 0, OutputStrategy::CopyUnmodifiedShards)
            .into_patch_plan(source)?;
        let geometry = Qwen35GeometryWitness::read(source)?;
        check_digit_emissions(&lexer)?;
        ports::verify_source(source, &geometry, ports, &lexer)?;
        let (plan, receipt) = match program {
            DecimalProgram::IntegerAlu { operand_digits } => (
                lower_integer_arithmetic(&geometry, ports, operand_digits, &lexer)?,
                DecimalDeployment::IntegerAlu,
            ),
            DecimalProgram::DigitSerialDivision { dividend_digits } => {
                let (plan, registers) =
                    lower_digit_serial_division(&geometry, ports, dividend_digits, &lexer)?;
                (plan, DecimalDeployment::DigitSerialDivision(registers))
            }
        };
        safetensors_surgeon::apply_checkpoint_patch(
            source,
            destination,
            &plan.into_patch_plan(source)?,
        )?;
        Ok(receipt)
    }
}
