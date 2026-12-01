//! Bounded binary integer operations on a decimal token stream.
use super::*;
/// Compile the fixed-point integer sublanguage whose two input operands each
/// contain at most two decimal digits. Reads the same space-prefixed digit
/// emission convention as the Qwen single-digit reference lexer.
pub fn lower_integer_arithmetic(
    g: &Qwen35GeometryWitness,
    p: DecimalPorts,
    operand_digits: IntegerOperandWidth,
    lexer: &crate::CompiledLexerTables,
) -> Result<Qwen35HybridWidenPlan, TensorVmError> {
    let operand_digits = match operand_digits {
        IntegerOperandWidth::OneDigit => 1,
        IntegerOperandWidth::TwoDigits => 2,
    };
    check_ports(g, p)?;
    check_digit_emissions(lexer)?;
    let neg_row = lexer
        .digit_emit
        .symbols
        .get(crate::lexer::SYM_NEG_SPACE * crate::EMIT_ROW_WIDTH)
        .ok_or_else(|| TensorVmError::InvalidVocabulary("missing sign emission".into()))?;
    let split_sign = match neg_row {
        1 => false,
        2 => true,
        _ => {
            return Err(TensorVmError::InvalidVocabulary(
                "unrepresentable negative emission prefix".into(),
            ))
        }
    };
    let places = operand_digits * 2;
    let cursors = places + 2;
    let mut c = Circuit {
        g: g.clone(),
        ports: p,
        next_wire: p.workspace_start,
        layers: Vec::new(),
        history: vec![p.lexical_start],
        plan: Qwen35HybridWidenPlan::zero_widen_identity(
            3,
            1,
            0,
            OutputStrategy::CopyUnmodifiedShards,
        ),
    };
    c.delay_line(cursors + operand_digits * 2 + 2)?;
    let r = c.wire();
    let d = c.wire();
    let mul_l = c.wire();
    let mul_r = c.wire();
    let active = c.wire();
    let timing: Vec<_> = (0..cursors).map(|_| c.wire()).collect();
    for (b, &tick) in timing.iter().enumerate() {
        for lhs in 1..=operand_digits {
            for rhs in 1..=operand_digits {
                for gap in 0..=1 {
                    let rhs_start = b + 1;
                    let op_pos = rhs_start + rhs + gap;
                    for op in [ADD, SUB, MUL, DIV] {
                        let mut gate = c.token(b, EQUALS);
                        gate.extend(c.token(op_pos, op));
                        if gap == 1 {
                            gate.extend(c.token(op_pos - 1, SPACE));
                        }
                        for i in 0..lhs {
                            gate.extend(c.is_digit(op_pos + 1 + i));
                        }
                        for i in 0..rhs {
                            gate.extend(c.is_digit(b + 1 + i));
                        }
                        // A longer left operand is a distinct layout.
                        gate.extend(scaled(c.prior_token_in_expression(op_pos + lhs + 1), -1.0));
                        gate.extend(c.bias(-((2 + lhs + rhs + gap) as f32) + 0.5));
                        let mut constant = c.output(active, 1.0);
                        constant.extend(c.output(tick, 1.0));
                        if op != DIV {
                            constant.extend(c.output(d, 1.0));
                        }
                        c.relu(gate.clone(), c.bias(1.0), scaled(constant, 2.0));
                        let a = c.number(op_pos + 1, lhs);
                        let mut b_sig = c.number(b + 1, rhs);
                        if op == SUB {
                            b_sig = scaled(b_sig, -1.0);
                        }
                        c.relu(
                            gate.clone(),
                            a,
                            c.output(if op == MUL { mul_l } else { r }, 2.0),
                        );
                        c.relu(
                            gate,
                            b_sig,
                            c.output(
                                match op {
                                    MUL => mul_r,
                                    DIV => d,
                                    _ => r,
                                },
                                2.0,
                            ),
                        );
                    }
                }
            }
        }
    }
    c.next_layer();
    c.relu(c.term(mul_l, 1.0), c.term(mul_r, 1.0), c.output(r, 1.0));
    c.next_layer();
    let sign = c.wire();
    c.relu(c.term(r, -1.0), c.bias(1.0), c.output(r, 2.0));
    let mut neg = c.term(r, -1.0);
    neg.extend(c.bias(-1.0));
    c.step(neg, c.bias(1.0), c.output(sign, 1.0));
    let mut digits = Vec::new();
    for power in (0..places).rev() {
        digits.push(c.quotient_digit(r, d, 10usize.pow(power as u32) as f32)?);
    }
    c.next_layer();
    let valid = c.wire();
    // A resumed or edited answer must agree with the numeric prefix already
    // visible in the model's history. Otherwise the host model keeps the pen.
    let mut observed_matches = Vec::new();
    for &expected in &digits {
        let mut offsets = Vec::new();
        for offset in 0..places {
            let matched = c.wire();
            let mut difference = c.term(expected, 1.0);
            difference.extend(scaled(c.number(offset, 1), -1.0));
            c.equals_integer(difference, 0, c.is_digit(offset), c.output(matched, 1.0));
            offsets.push(matched);
        }
        observed_matches.push(offsets);
    }
    let nonzero: Vec<_> = digits.iter().map(|_| c.wire()).collect();
    // Require a nonzero denominator and exactly zero remainder. The two
    // controls also silence division by zero and nonintegral quotients.
    let d_ok = c.wire();
    let mut denom = c.term(d, 1.0);
    denom.extend(c.bias(-1.0));
    c.step(denom, c.bias(1.0), c.output(d_ok, 1.0));
    let exact = c.wire();
    c.step(c.term(r, -1.0), c.bias(1.0), c.output(exact, 1.0));
    for (&digit, &nz) in digits.iter().zip(&nonzero) {
        let mut expr = c.term(digit, 1.0);
        expr.extend(c.bias(-1.0));
        c.step(expr, c.bias(1.0), c.output(nz, 1.0));
    }
    c.next_layer();
    let mut certified = c.term(d_ok, 1.0);
    certified.extend(c.term(exact, 1.0));
    certified.extend(c.term(active, 1.0));
    certified.extend(c.bias(-2.5));
    c.relu(certified, c.bias(1.0), c.output(valid, 2.0));
    let leaders: Vec<_> = (0..places).map(|_| c.wire()).collect();
    for (j, &leader) in leaders.iter().enumerate() {
        let mut expr = if j + 1 == places {
            c.bias(1.0)
        } else {
            c.term(nonzero[j], 1.0)
        };
        for &above in &nonzero[..j] {
            expr.extend(c.term(above, -1.0));
        }
        expr.extend(c.bias(-0.5));
        c.relu(expr, c.bias(1.0), c.output(leader, 2.0));
    }
    c.next_layer();
    let result = p.readout;
    let mut space = c.term(valid, 1.0);
    if !split_sign {
        space.extend(c.term(sign, -1.0));
    }
    space.extend(c.term(timing[0], 1.0));
    space.extend(c.bias(-1.5));
    c.relu(space, c.bias(1.0), c.output(result.space, 2.0));
    if !split_sign {
        let mut prefix = c.term(valid, 1.0);
        prefix.extend(c.term(timing[0], 1.0));
        prefix.extend(c.term(sign, 1.0));
        prefix.extend(c.bias(-2.5));
        c.relu(prefix, c.bias(1.0), c.output(result.minus, 2.0));
    }
    for (b, &tick) in timing.iter().enumerate().skip(1) {
        for (j, &leader) in leaders.iter().enumerate() {
            for negative in [false, true] {
                let mut gate = c.term(valid, 1.0);
                gate.extend(c.term(tick, 1.0));
                gate.extend(c.term(leader, 1.0));
                gate.extend(c.term(sign, if negative { 1.0 } else { -1.0 }));
                gate.extend(c.bias(if negative { -3.5 } else { -2.5 }));
                gate.extend(c.token(b - 1, if negative && !split_sign { SUB } else { SPACE }));
                gate.extend(c.bias(-1.0));
                let sign_slots = usize::from(negative && split_sign);
                if sign_slots == 1 && b >= 2 {
                    gate.extend(c.token(b - 2, SUB));
                    gate.extend(c.bias(-1.0));
                }
                let emitted_digits = b.saturating_sub(1 + sign_slots);
                if j + emitted_digits > places {
                    continue;
                }
                for (i, matches) in observed_matches[j..j + emitted_digits].iter().enumerate() {
                    gate.extend(c.term(matches[emitted_digits - 1 - i], 1.0));
                    gate.extend(c.bias(-1.0));
                }
                if split_sign && negative && b == 1 {
                    c.relu(gate, c.bias(1.0), c.output(result.minus, 2.0));
                } else if let Some(&digit) =
                    digits.get(j + b - 1 - usize::from(split_sign && negative))
                {
                    c.relu(
                        gate.clone(),
                        c.term(digit, 1.0),
                        c.output(result.digit, 2.0),
                    );
                    c.relu(gate, c.bias(1.0), c.output(result.emitting_digit, 2.0));
                }
            }
        }
    }
    c.finish()
}
