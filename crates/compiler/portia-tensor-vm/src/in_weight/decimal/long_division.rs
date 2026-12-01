//! Sampled-digit long division with a reusable two-lane remainder and a sticky invalid-prefix bit.
use super::*;

impl Circuit {
    pub(super) fn next_linear_layer(&mut self) -> Result<usize, TensorVmError> {
        loop {
            self.next_layer();
            let layer = self.layers.len() - 1;
            match self.g.layer_type(layer) {
                Some(Qwen35LayerType::LinearAttention) => return Ok(layer),
                Some(Qwen35LayerType::FullAttention) => (),
                None => {
                    return Err(TensorVmError::InvalidConfig(
                        "insufficient DeltaNet stages for sampled division carries".into(),
                    ))
                }
            }
        }
    }

    fn invalid_prefix_latch(
        &mut self,
        write: usize,
        marker: usize,
    ) -> Result<(usize, usize), TensorVmError> {
        let layer = self.next_linear_layer()?;
        let present = self.wire();
        let h = self.g.hidden_size();
        let v = self.g.linear_value_head_dim();
        let k = self.g.linear_key_head_dim();
        let group = self.g.linear_num_value_heads() / self.g.linear_num_key_heads();
        let added = 3 * group * v;
        if present >= h || v < 2 {
            return Err(TensorVmError::InvalidConfig(
                "insufficient native lanes for the invalid-prefix latch".into(),
            ));
        }
        let mut q = zeros(3 * k, h)?;
        let mut key = zeros(3 * k, h)?;
        let mut value = zeros(added, h)?;
        let mut ck = zeros(3 * k, self.g.linear_conv_kernel_dim())?;
        let mut cv = zeros(added, self.g.linear_conv_kernel_dim())?;
        let taps = self.g.linear_conv_kernel_dim();
        ck[taps - 1] = 1.0;
        q[self.ports.constant] = 12.0 / self.ports.constant_level;
        key[write] = 12.0 / self.ports.unit;
        let mut beta = zeros(3 * group, h)?;
        beta[write] = 24.0 / self.ports.unit;
        let mut z = zeros(added, h)?;
        let mut out = zeros(h, added)?;
        // Duplicate a single latched bit into value and ballast. A zero
        // marker on an equals token resets the previous expression's latch.
        value[marker] = 1.0 / self.ports.unit;
        value[h + marker] = 1.0 / self.ports.unit;
        z[self.ports.constant] = 1.0 / self.ports.constant_level;
        out[present * added] = self.class_readout_gain() * self.ports.unit;
        cv[taps - 1] = 1.0;
        cv[2 * taps - 1] = 1.0;
        self.plan.attention_payloads.insert(
            layer,
            Qwen35AttentionPayload::Delta(Qwen35DeltaPayload {
                qkv: [Some(q), Some(key), Some(value)],
                conv1d: [Some(ck.clone()), Some(ck), Some(cv)],
                a_log: Some(vec![-20.0; 3 * group]),
                in_proj_b: Some(beta),
                in_proj_z: Some(z),
                out_cols: Some(out),
                ..Default::default()
            }),
        );
        Ok((present, layer))
    }
}

/// Physical locations of the carry and permanent invalid-prefix registers.
pub struct DivisionRegisters {
    pub remainder_layer: usize,
    pub invalid_prefix_layer: usize,
    /// Multiply the difference of the two signed native cache lanes by this
    /// gain to decode the unnormalized integer sum before reduction modulo 99.
    pub cache_sum_gain: f32,
}

/// Decimal digits arrive on the lexical bus. The divisor is a single digit.
/// The quotient grammar emits the reference's space followed by one token per
/// digit. Nonintegral and zero-divisor expressions leave the emitter disarmed.
pub fn lower_digit_serial_division(
    geometry: &Qwen35GeometryWitness,
    ports: DecimalPorts,
    max_digits: std::num::NonZeroUsize,
    lexer: &crate::CompiledLexerTables,
) -> Result<(Qwen35HybridWidenPlan, DivisionRegisters), TensorVmError> {
    check_ports(geometry, ports)?;
    let max_digits = max_digits.get();
    let max_offset = max_digits
        .checked_mul(2)
        .and_then(|n| n.checked_add(5))
        .ok_or_else(|| TensorVmError::InvalidConfig("division history width overflows".into()))?;
    let available = (geometry.hidden_size() - ports.workspace_start) / SYMBOLS;
    if max_offset > available {
        return Err(TensorVmError::InvalidConfig(format!(
            "division needs {max_offset} token positions, {available} available"
        )));
    }
    check_digit_emissions(lexer)?;
    let mut c = Circuit {
        g: geometry.clone(),
        ports,
        next_wire: ports.workspace_start,
        layers: Vec::new(),
        history: vec![ports.lexical_start],
        plan: Qwen35HybridWidenPlan::zero_widen_identity(
            3,
            1,
            0,
            OutputStrategy::CopyUnmodifiedShards,
        ),
    };
    let cursors = max_digits + 2;
    c.delay_line(max_offset)?;

    let active = c.wire();
    let divisor = c.wire();
    let multiple_digits = c.wire();
    let lhs: Vec<_> = (0..max_digits).map(|_| c.wire()).collect();
    let lengths: Vec<_> = (0..max_digits).map(|_| c.wire()).collect();
    let timing: Vec<_> = (0..cursors).map(|_| c.wire()).collect();
    let divisor_class: Vec<_> = (0..10).map(|_| c.wire()).collect();
    let residues: Vec<_> = (0..10).map(|_| c.wire()).collect();
    for (cursor, &tick) in timing.iter().enumerate() {
        for len in 1..=max_digits {
            for gap in 0..=1 {
                let rhs = cursor + 1;
                let last = cursor + 3 + gap;
                let first = last + len - 1;
                let mut match_layout = c.token(cursor, EQUALS);
                match_layout.extend(c.token(cursor + 2 + gap, DIV));
                if gap == 1 {
                    match_layout.extend(c.token(cursor + 2, SPACE));
                }
                if cursor > 0 {
                    match_layout.extend(c.token(cursor - 1, SPACE));
                    for position in 0..cursor - 1 {
                        match_layout.extend(c.is_digit(position));
                    }
                    match_layout.extend(c.bias(-(cursor as f32)));
                }
                match_layout.extend(c.is_digit(rhs));
                match_layout.extend(scaled(c.token(rhs, 0), -1.0));
                for index in last..=first {
                    match_layout.extend(c.is_digit(index));
                }
                match_layout.extend(scaled(c.prior_token_in_expression(first + 1), -1.0));
                if len > 1 {
                    match_layout.extend(scaled(c.token(first, 0), -1.0));
                }
                match_layout.extend(c.bias(-((len + 3 + gap) as f32) + 0.5));
                let mut observed = c.output(active, 2.0);
                observed.extend(c.output(tick, 2.0));
                if len > 1 {
                    observed.extend(c.output(multiple_digits, 2.0));
                }
                for &length in &lengths[..len] {
                    observed.extend(c.output(length, 2.0));
                }
                c.relu(match_layout.clone(), c.bias(1.0), observed);
                c.relu(
                    match_layout.clone(),
                    c.number(rhs, 1),
                    c.output(divisor, 2.0),
                );
                for (j, &wire) in lhs.iter().take(len).enumerate() {
                    c.relu(
                        match_layout.clone(),
                        c.number(first - j, 1),
                        c.output(wire, 2.0),
                    );
                }
                for d in 1..=9 {
                    c.relu(
                        match_layout.clone(),
                        c.token(rhs, d),
                        c.output(divisor_class[d], 2.0),
                    );
                    // Divisibility is checked before emitting any claim. Reduce
                    // the place coefficients modulo d; no full-width FP32 integer.
                    let mut sum = Vec::new();
                    let mut coefficient = 1 % d;
                    for j in 0..len {
                        sum.extend(scaled(c.number(last + j, 1), coefficient as f32));
                        coefficient = (10 * coefficient) % d;
                    }
                    c.relu(match_layout.clone(), sum, c.output(residues[d], 2.0));
                }
            }
        }
    }
    c.next_layer();
    let integral = c.wire();
    for d in 1..=9 {
        let mut coefficient = 1 % d;
        let mut upper = 0;
        for _ in 0..max_digits {
            upper += 9 * coefficient;
            coefficient = 10 * coefficient % d;
        }
        for total in (0..=upper).step_by(d) {
            c.equals_integer(
                c.term(residues[d], 1.0),
                total,
                c.term(divisor_class[d], 1.0),
                c.output(integral, 1.0),
            );
        }
    }
    let below = c.wire();
    let mut comparison = c.term(divisor, 1.0);
    comparison.extend(c.term(lhs[0], -1.0));
    comparison.extend(c.bias(-1.0));
    c.step(
        comparison,
        c.term(multiple_digits, 1.0),
        c.output(below, 1.0),
    );
    let product = c.wire();
    c.relu(c.number(0, 1), c.term(divisor, 1.0), c.output(product, 1.0));
    c.next_layer();
    let aligned: Vec<_> = (0..max_digits).map(|_| c.wire()).collect();
    let live: Vec<_> = (0..max_digits).map(|_| c.wire()).collect();
    let initial = c.wire();
    // If the first dividend digit is below the divisor, it is the initial
    // remainder; the first quoted digit consumes the next dividend digit.
    for j in 0..max_digits {
        let mut use_first = c.bias(1.0);
        use_first.extend(c.term(below, -1.0));
        c.relu(
            use_first.clone(),
            c.term(lhs[j], 1.0),
            c.output(aligned[j], 1.0),
        );
        c.relu(use_first, c.term(lengths[j], 1.0), c.output(live[j], 1.0));
        if j + 1 < max_digits {
            c.relu(
                c.term(below, 1.0),
                c.term(lhs[j + 1], 1.0),
                c.output(aligned[j], 1.0),
            );
            c.relu(
                c.term(below, 1.0),
                c.term(lengths[j + 1], 1.0),
                c.output(live[j], 1.0),
            );
        }
    }
    c.relu(
        c.term(below, 1.0),
        c.term(lhs[0], 1.0),
        c.output(initial, 1.0),
    );
    c.next_layer();
    // Accumulate x - qD *after* the sampled q reaches the model. Alternate
    // decimal place coefficients to exploit 10^2 == 1 (mod 99).
    let sampled = c.wire();
    let sums = [c.wire(), c.wire()];
    let parity = [c.wire(), c.wire()];
    for i in 0..max_digits {
        let mut live_sample = c.term(timing[i + 2], 1.0);
        live_sample.extend(c.term(live[i], 1.0));
        live_sample.extend(c.term(integral, 1.0));
        live_sample.extend(c.is_digit(0));
        live_sample.extend(c.bias(-3.5));
        let mut flags = c.output(sampled, 2.0);
        flags.extend(c.output(parity[i % 2], 2.0));
        c.relu(live_sample.clone(), c.bias(1.0), flags);
        let mut delta = c.term(aligned[i], 1.0);
        delta.extend(c.term(product, -1.0));
        if i == 0 {
            delta.extend(c.term(initial, 10.0));
        }
        let mut destinations = c.output(sums[i % 2], 2.0);
        destinations.extend(c.output(sums[1 - i % 2], 20.0));
        c.relu(live_sample, delta, destinations);
    }
    let (sums, remainder_layer) = carry::accumulate(&mut c, timing[0], sampled, sums)?;
    let signed = c.wire();
    for i in 0..2 {
        c.relu(
            c.term(parity[i], 1.0),
            c.term(sums[i], 1.0),
            c.output(signed, 1.0),
        );
    }
    c.next_layer();
    // For a valid prefix followed by any digit, the exact candidate before
    // reduction is in [-81,89]. Intermediate parity sums can be farther
    // away by at most 99 * 8 per completed pair of previous carries.
    let remainder = c.wire();
    c.relu(
        c.term(sampled, 1.0),
        c.term(signed, 1.0),
        c.output(remainder, 1.0),
    );
    for m in 0..=(8 * max_digits.div_ceil(2) + 1) {
        let mut below = c.term(signed, -1.0);
        below.extend(c.bias(-(99.0 * m as f32) - 1.0));
        c.step(below, c.term(sampled, 1.0), c.output(remainder, 99.0));
    }
    let mut wraps = c.term(signed, 1.0);
    wraps.extend(c.bias(-99.0));
    c.step(wraps, c.term(sampled, 1.0), c.output(remainder, -99.0));
    c.next_layer();
    // Since D <= 9, [0,D) is disjoint from a negative candidate modulo 99.
    // Latch an incorrect sampled digit before a later prefix could alias it.
    let invalid = c.wire();
    let mut outside = c.term(remainder, 1.0);
    outside.extend(c.term(divisor, -1.0));
    c.step(outside, c.term(sampled, 1.0), c.output(invalid, 1.0));
    c.next_layer();
    let key = c.wire();
    let marker = c.wire();
    let mut reject = c.term(invalid, 1.0);
    reject.extend(c.bias(-0.5));
    let mut write = c.output(key, 2.0);
    write.extend(c.output(marker, 2.0));
    c.relu(reject, c.bias(1.0), write);
    c.relu(c.term(timing[0], 1.0), c.bias(1.0), c.output(key, 1.0));
    let (poisoned, invalid_prefix_layer) = c.invalid_prefix_latch(key, marker)?;
    let numerator = c.wire();
    let emit = c.wire();
    let mut space = c.term(integral, 1.0);
    space.extend(c.term(timing[0], 1.0));
    space.extend(c.bias(-1.5));
    c.relu(space, c.bias(1.0), c.output(ports.readout.space, 2.0));
    for i in 0..max_digits {
        let mut tmp = c.term(if i == 0 { initial } else { remainder }, 10.0);
        tmp.extend(c.term(aligned[i], 1.0));
        let mut ready = c.term(timing[i + 1], 1.0);
        ready.extend(c.term(live[i], 1.0));
        ready.extend(c.term(integral, 1.0));
        ready.extend(c.term(poisoned, -1.0));
        ready.extend(c.bias(-2.5));
        c.relu(ready.clone(), tmp, c.output(numerator, 2.0));
        c.relu(ready, c.bias(1.0), c.output(emit, 2.0));
    }
    let regs = DivisionRegisters {
        remainder_layer,
        invalid_prefix_layer,
        cache_sum_gain: (1.0 + (-carry::BETA_LOGIT).exp()) / carry::INPUT_GAIN,
    };
    let digit = c.quotient_digit(numerator, divisor, 1.0)?;
    c.next_layer();
    c.relu(
        c.term(emit, 1.0),
        c.term(digit, 1.0),
        c.output(ports.readout.digit, 1.0),
    );
    c.relu(
        c.term(emit, 1.0),
        c.bias(1.0),
        c.output(ports.readout.emitting_digit, 1.0),
    );
    Ok((c.finish()?, regs))
}
