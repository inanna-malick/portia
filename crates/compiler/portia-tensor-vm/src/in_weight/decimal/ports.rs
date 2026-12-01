//! Bind the decimal lexical basis and output classifier to the physical checkpoint bus.
use super::{check_ports, decimal_symbol, DecimalPorts};
use crate::in_weight::ports::{config, invalid, io, verify_calibrated_fp32_bus};
use crate::{CompiledLexerTables, MicroOpKind, TensorVmError, NUM_LEX_ATTRS};
use safetensors_surgeon::Qwen35GeometryWitness;
use serde_json::Value;
use std::path::Path;

pub(super) fn verify_source(
    source: &Path,
    geometry: &Qwen35GeometryWitness,
    ports: DecimalPorts,
    lexer: &CompiledLexerTables,
) -> Result<(), TensorVmError> {
    check_ports(geometry, ports)?;
    let width = geometry.hidden_size();
    let unit = ports.unit;
    // Stock input RMSNorm must leave these amplitudes unchanged. The four
    // readouts have a fixed classification margin over the EOS bias.
    let rms = ((ports.constant_level.powi(2) + unit.powi(2)) / width as f32
        + geometry.rms_norm_eps())
    .sqrt();
    if (rms - 1.0).abs() > 1e-6 || unit != 1e-6 {
        return Err(invalid(
            "decimal port amplitudes exceed the calibrated native FP32 precision envelope",
        ));
    }
    let cfg = config(&source.join("config.json"))?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let eos = text
        .get("eos_token_id")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&id| {
            id < lexer.vocab_size
                && lexer.lexer_table[id * NUM_LEX_ATTRS] == MicroOpKind::Stop.code()
        })
        .ok_or_else(|| invalid("decimal checkpoint requires one witnessed lexer EOS"))?;
    let generation = source.join("generation_config.json");
    if generation.try_exists().map_err(|e| io(&generation, e))? {
        let gen = config(&generation)?;
        if gen
            .get("eos_token_id")
            .is_some_and(|v| v.as_u64() != Some(eos as u64))
        {
            return Err(invalid(
                "generation_config EOS disagrees with the physical stop readout",
            ));
        }
    }
    let ids = &lexer.digit_emit;
    let digits: Vec<_> = (0..10)
        .map(|d| ids.head_nospace[d * crate::EMIT_ROW_WIDTH + 1] as usize)
        .collect();
    let space = ids.head_space[1] as usize;
    let signs = &ids.symbols[crate::lexer::SYM_NEG_SPACE * crate::EMIT_ROW_WIDTH..];
    let minus = signs[usize::try_from(signs[0])
        .ok()
        .filter(|n| matches!(n, 1 | 2))
        .ok_or_else(|| invalid("expected a one- or two-token sign emitter"))?]
        as usize;
    let symbols: Vec<_> = lexer
        .piece_bytes_by_id
        .iter()
        .map(|s| decimal_symbol(s))
        .collect();
    verify_calibrated_fp32_bus(
        source,
        geometry,
        lexer.vocab_size,
        |row, col, actual| {
            let wanted = if col == ports.constant {
                ports.constant_level
            } else if col == ports.lexical_start + symbols[row] {
                unit
            } else {
                0.0
            };
            actual == wanted
        },
        |row, col, actual| {
            let wanted = if row == eos && col == ports.constant {
                0.125 / ports.constant_level
            } else if row == minus && col == ports.readout.minus
                || row == space && col == ports.readout.space
            {
                1.0 / unit
            } else if col == ports.readout.digit || col == ports.readout.emitting_digit {
                digits.iter().position(|&id| id == row).map_or(0.0, |d| {
                    let digit = d as f32;
                    if col == ports.readout.digit {
                        2.0 * digit / unit
                    } else {
                        (1.0 - digit * digit) / unit
                    }
                })
            } else {
                0.0
            };
            actual == wanted
        },
    )
}
