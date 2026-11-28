use super::{
    CompiledAluTables, BASE, FRAC_LIMBS, INT_LIMBS, MAX_EMIT_TOKENS, NUM_LIMBS, OP_DIV, OP_MOD,
};

use crate::lexer::{DigitEmitTables, EMIT_ROW_WIDTH, SYM_DOT, SYM_NEG_NOSPACE, SYM_NEG_SPACE};

use crate::DivisionMode;

use serde::{Deserialize, Serialize};

/// Signed `10`-limb `Base-1000` fixed-point value (`scale = 10^6`, `limbs[0..2]` fractional, `limbs[2..10]` integer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Base1000Value {
    pub sign: i64,
    pub limbs: [i64; NUM_LIMBS],
}

impl Default for Base1000Value {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Base1000Value {
    pub const ZERO: Self = Self {
        sign: 1,
        limbs: [0; NUM_LIMBS],
    };

    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&x| x == 0)
    }

    #[inline]
    #[must_use]
    pub fn normalized_zero_sign(mut self) -> Self {
        if self.is_zero() {
            self.sign = 1;
        }
        self
    }

    /// Convert from an `i128` already scaled by `10^6` (`raw = val * 1_000_000`).
    #[must_use]
    pub fn from_scaled_i128(raw: i128) -> Self {
        if raw == 0 {
            return Self::ZERO;
        }
        let sign = if raw < 0 { -1 } else { 1 };
        let mut mag = raw.unsigned_abs();
        let mut limbs = [0i64; NUM_LIMBS];
        for slot in &mut limbs {
            *slot = (mag % 1000) as i64;
            mag /= 1000;
        }
        Self { sign, limbs }.normalized_zero_sign()
    }

    /// Convert to an exact `i128` scaled by `10^6` (`10^30 < i128::MAX`).
    #[must_use]
    pub fn to_scaled_i128(&self) -> i128 {
        let mut mag = 0i128;
        for &limb in self.limbs.iter().rev() {
            mag = mag * 1000 + i128::from(limb);
        }
        if self.sign < 0 && mag != 0 {
            -mag
        } else {
            mag
        }
    }
}

pub const RAT_MAX_NUM: i64 = 2_000_000_000;
pub const RAT_MAX_DEN: i64 = 1_000_000_000;
pub const RAT_PRIMES: [i64; 13] = [1000, 100, 10, 2, 2, 2, 3, 3, 5, 5, 7, 11, 13];
const P6_SCALES: [i64; 6] = [
    1,
    1_000,
    1_000_000,
    1_000_000_000,
    1_000_000_000_000,
    1_000_000_000_000_000,
];

/// Branchless-equivalent bounded `i64` rational canonicalizer matching `worker_common.tensor_vm.alu`.
/// Returns `(0, 0)` whenever `!valid`, `rd <= 0`, or the reduced numerator/denominator exceeds bounds.
#[must_use]
pub fn reduce_rat_pair(rn: i64, rd: i64, valid: bool) -> (i64, i64) {
    if !valid || rd <= 0 {
        return (0, 0);
    }
    if rn == 0 {
        return (0, 1);
    }
    let sgn = if rn < 0 { -1i64 } else { 1i64 };
    let mut an = rn.abs();
    let mut ad = rd;
    if an % ad == 0 {
        an /= ad;
        ad = 1;
    } else {
        for p in RAT_PRIMES {
            if ad > 1 && (an % p == 0) && (ad % p == 0) {
                an /= p;
                ad /= p;
            }
        }
    }
    if an <= RAT_MAX_NUM && ad <= RAT_MAX_DEN {
        (sgn * an, ad)
    } else {
        (0, 0)
    }
}

/// Convert a bounded exact rational `(rn, rd)` (`|rn| <= 2e9`, `1 <= rd <= 1e9`) into a
/// half-up rounded `10^-6` `Base1000Value`.
#[must_use]
pub fn rat_to_base1000(rn: i64, rd: i64) -> Base1000Value {
    if rd <= 0 || rn == 0 {
        return Base1000Value::ZERO;
    }
    let sign = if rn < 0 { -1 } else { 1 };
    let an = rn.abs();
    let scaled = (an * 1_000_000 + (rd / 2)) / rd;
    if scaled == 0 {
        return Base1000Value::ZERO;
    }
    let mut limbs = [0i64; NUM_LIMBS];
    let mut cur = scaled;
    for slot in limbs.iter_mut().take(6) {
        *slot = cur % 1000;
        cur /= 1000;
    }
    Base1000Value { sign, limbs }
}

/// Lift an exact `10^-6` `Base1000Value` into a bounded `(rn, rd)` pair when `limbs[6..10] == 0`.
#[must_use]
pub fn base1000_to_rat_pair(v: Base1000Value) -> (i64, i64) {
    if v.limbs[6..NUM_LIMBS].iter().any(|&x| x != 0) {
        return (0, 0);
    }
    let mut mag = 0i64;
    for (&limb, &scale) in v.limbs[..6].iter().zip(P6_SCALES.iter()) {
        mag += limb * scale;
    }
    let signed_mag = if mag == 0 { 0 } else { v.sign * mag };
    reduce_rat_pair(signed_mag, 1_000_000, true)
}

#[inline]
pub(super) fn cmp_mag_ge(a: &[i64; NUM_LIMBS], b: &[i64; NUM_LIMBS]) -> bool {
    let mut ge = true;
    for k in 0..NUM_LIMBS {
        if a[k] != b[k] {
            ge = a[k] > b[k];
        }
    }
    ge
}

#[inline]
fn cmp_slice_ge<const N: usize>(a: &[i64; N], b: &[i64; N]) -> bool {
    let mut ge = true;
    for k in 0..N {
        if a[k] != b[k] {
            ge = a[k] > b[k];
        }
    }
    ge
}

/// Exact table-driven Base-1000 signed addition (`(a ± b, overflow)`).
#[must_use]
pub fn signed_add_base1000(
    a: Base1000Value,
    b: Base1000Value,
    tables: &CompiledAluTables,
) -> (Base1000Value, bool) {
    if a.sign == b.sign {
        let mut out = [0i64; NUM_LIMBS];
        let mut carry = 0i64;
        for (k, out_slot) in out.iter_mut().enumerate() {
            let sum = (a.limbs[k] + b.limbs[k] + carry) as usize;
            carry = i64::from(tables.div_mod_3000[sum * 2]);
            *out_slot = i64::from(tables.div_mod_3000[sum * 2 + 1]);
        }
        let val = Base1000Value {
            sign: a.sign,
            limbs: out,
        }
        .normalized_zero_sign();
        (val, carry > 0)
    } else {
        let a_ge_b = cmp_mag_ge(&a.limbs, &b.limbs);
        let (hi, lo, res_sign) = if a_ge_b {
            (&a.limbs, &b.limbs, a.sign)
        } else {
            (&b.limbs, &a.limbs, b.sign)
        };
        let mut out = [0i64; NUM_LIMBS];
        let mut borrow = 0i64;
        for (k, out_slot) in out.iter_mut().enumerate() {
            let shifted = (hi[k] - lo[k] - borrow + 1000) as usize;
            let q = i64::from(tables.div_mod_3000[shifted * 2]);
            *out_slot = i64::from(tables.div_mod_3000[shifted * 2 + 1]);
            borrow = 1 - q;
        }
        (
            Base1000Value {
                sign: res_sign,
                limbs: out,
            }
            .normalized_zero_sign(),
            false,
        )
    }
}

/// Exact fixed-point Base-1000 multiplication (`((a * b) / 10^6, overflow)`).
#[must_use]
pub fn signed_mul_base1000(a: Base1000Value, b: Base1000Value) -> (Base1000Value, bool) {
    let mut conv = [0i64; NUM_LIMBS * 2];
    for i in 0..NUM_LIMBS {
        for j in 0..NUM_LIMBS {
            conv[i + j] += a.limbs[i] * b.limbs[j];
        }
    }
    let mut carry = 0i64;
    for slot in &mut conv {
        let cur = *slot + carry;
        *slot = cur % BASE;
        carry = cur / BASE;
    }
    let overflow = carry > 0 || conv[FRAC_LIMBS + NUM_LIMBS..].iter().any(|&x| x != 0);
    let mut limbs = [0i64; NUM_LIMBS];
    limbs.copy_from_slice(&conv[FRAC_LIMBS..FRAC_LIMBS + NUM_LIMBS]);
    let res = Base1000Value {
        sign: a.sign * b.sign,
        limbs,
    }
    .normalized_zero_sign();
    (res, overflow)
}

fn mul_10_by_scalar_to_11(b: &[i64; NUM_LIMBS], scalar: i64) -> [i64; 11] {
    let mut out = [0i64; 11];
    let mut carry = 0i64;
    for k in 0..NUM_LIMBS {
        let cur = b[k] * scalar + carry;
        out[k] = cur % BASE;
        carry = cur / BASE;
    }
    out[10] = carry;
    out
}

fn sub_11_in_place(rem: &mut [i64; 11], sub: &[i64; 11]) {
    let mut borrow = 0i64;
    for k in 0..11 {
        let d = rem[k] - sub[k] - borrow;
        if d < 0 {
            rem[k] = d + BASE;
            borrow = 1;
        } else {
            rem[k] = d;
            borrow = 0;
        }
    }
}

/// Bitwise Base-1000 multi-limb division/modulo matching the branchless PyTorch algorithm bit-for-bit.
#[must_use]
pub fn signed_div_mod_base1000(
    a: Base1000Value,
    b: Base1000Value,
    op_code: i64,
    division_mode: DivisionMode,
    tables: &CompiledAluTables,
) -> (Base1000Value, bool) {
    if b.is_zero() {
        return (Base1000Value::ZERO, true);
    }
    let exact_decimal = op_code == OP_DIV && division_mode == DivisionMode::ExactDecimal;
    if exact_decimal {
        // Dividend = `|a| * 10^6` (`12` Base-1000 limbs: `[0, 0, a_0 .. a_9]`).
        let mut div12 = [0i64; 12];
        div12[2..12].copy_from_slice(&a.limbs);
        let mut rem = [0i64; 11];
        let mut q = [0i64; 12];
        for idx in (0..12).rev() {
            for k in (1..11).rev() {
                rem[k] = rem[k - 1];
            }
            rem[0] = div12[idx];
            let mut qk = 0i64;
            for bit in [512i64, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
                let cand = qk + bit;
                if cand < BASE {
                    let prod = mul_10_by_scalar_to_11(&b.limbs, cand);
                    if cmp_slice_ge(&rem, &prod) {
                        qk = cand;
                    }
                }
            }
            let taken = mul_10_by_scalar_to_11(&b.limbs, qk);
            sub_11_in_place(&mut rem, &taken);
            q[idx] = qk;
        }
        let overflow = q[10] != 0 || q[11] != 0;
        let mut limbs = [0i64; NUM_LIMBS];
        limbs.copy_from_slice(&q[..NUM_LIMBS]);
        let res = Base1000Value {
            sign: a.sign * b.sign,
            limbs,
        }
        .normalized_zero_sign();
        (res, overflow)
    } else {
        // Euclidean floor integer division `//` (or `/` under `FloorInteger`) and `%`:
        // Divide `10`-limb `|a|` by `10`-limb `|b|` -> integer quotient `q_int[0..10]` and scaled remainder `rem[0..10]`.
        let mut rem = [0i64; 11];
        let mut q_int = [0i64; NUM_LIMBS];
        for idx in (0..NUM_LIMBS).rev() {
            for k in (1..11).rev() {
                rem[k] = rem[k - 1];
            }
            rem[0] = a.limbs[idx];
            let mut qk = 0i64;
            for bit in [512i64, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
                let cand = qk + bit;
                if cand < BASE {
                    let prod = mul_10_by_scalar_to_11(&b.limbs, cand);
                    if cmp_slice_ge(&rem, &prod) {
                        qk = cand;
                    }
                }
            }
            let taken = mul_10_by_scalar_to_11(&b.limbs, qk);
            sub_11_in_place(&mut rem, &taken);
            q_int[idx] = qk;
        }
        let mut rem10 = [0i64; NUM_LIMBS];
        rem10.copy_from_slice(&rem[..NUM_LIMBS]);
        let rem_nonzero = rem10.iter().any(|&x| x != 0);
        let opp_signs = !a.is_zero() && (a.sign != b.sign);

        // Euclidean floor adjustment when `a` and `b` have opposite signs and `rem != 0`:
        // `floor(-7 / 2) = -4` (`|q| + 1`), `(-7) % 2 = +1` (`|b| - rem` with sign of `b`).
        if opp_signs && rem_nonzero {
            let mut carry = 1i64;
            for slot in &mut q_int {
                let s = *slot + carry;
                *slot = s % BASE;
                carry = s / BASE;
            }
            let (adj_rem, _) = signed_add_base1000(
                Base1000Value {
                    sign: 1,
                    limbs: b.limbs,
                },
                Base1000Value {
                    sign: -1,
                    limbs: rem10,
                },
                tables,
            );
            rem10 = adj_rem.limbs;
        }

        if op_code == OP_MOD {
            let res = Base1000Value {
                sign: b.sign,
                limbs: rem10,
            }
            .normalized_zero_sign();
            (res, false)
        } else {
            let overflow = q_int[INT_LIMBS..].iter().any(|&x| x != 0);
            let mut scaled_q = [0i64; NUM_LIMBS];
            scaled_q[FRAC_LIMBS..NUM_LIMBS].copy_from_slice(&q_int[..INT_LIMBS]);
            let q_sign = if opp_signs { -1 } else { 1 };
            let res = Base1000Value {
                sign: q_sign,
                limbs: scaled_q,
            }
            .normalized_zero_sign();
            (res, overflow)
        }
    }
}

pub(super) fn append_emit_row(queue: &mut [i64], cur_len: &mut usize, row: &[i32]) {
    let n = row[0].max(0) as usize;
    for k in 0..n {
        if *cur_len < MAX_EMIT_TOKENS {
            queue[*cur_len] = i64::from(row[1 + k]);
            *cur_len += 1;
        }
    }
}

/// Format a `Base1000Value` into `emit_queue` via `DigitEmitTables` (suppressing `.0` on exact integers).
pub fn format_base1000_into_queue(
    val: Base1000Value,
    need_leading_space: bool,
    emit: &DigitEmitTables,
    queue: &mut [i64],
    cur_len: &mut usize,
) {
    let v = val.normalized_zero_sign();
    let mut space_for_head = need_leading_space;
    if v.sign < 0 {
        let sym = if need_leading_space {
            SYM_NEG_SPACE
        } else {
            SYM_NEG_NOSPACE
        };
        append_emit_row(
            queue,
            cur_len,
            &emit.symbols[sym * EMIT_ROW_WIDTH..(sym + 1) * EMIT_ROW_WIDTH],
        );
        space_for_head = false;
    }

    let mut msb = FRAC_LIMBS;
    for k in (FRAC_LIMBS + 1)..NUM_LIMBS {
        if v.limbs[k] != 0 {
            msb = k;
        }
    }
    let head_val = v.limbs[msb] as usize;
    let head_tbl = if space_for_head {
        &emit.head_space
    } else {
        &emit.head_nospace
    };
    append_emit_row(
        queue,
        cur_len,
        &head_tbl[head_val * EMIT_ROW_WIDTH..(head_val + 1) * EMIT_ROW_WIDTH],
    );

    for k in (FRAC_LIMBS..msb).rev() {
        let lv = v.limbs[k] as usize;
        append_emit_row(
            queue,
            cur_len,
            &emit.full3[lv * EMIT_ROW_WIDTH..(lv + 1) * EMIT_ROW_WIDTH],
        );
    }

    if v.limbs[0] != 0 || v.limbs[1] != 0 {
        append_emit_row(
            queue,
            cur_len,
            &emit.symbols[SYM_DOT * EMIT_ROW_WIDTH..(SYM_DOT + 1) * EMIT_ROW_WIDTH],
        );
        let l1 = v.limbs[1] as usize;
        if v.limbs[0] != 0 {
            append_emit_row(
                queue,
                cur_len,
                &emit.full3[l1 * EMIT_ROW_WIDTH..(l1 + 1) * EMIT_ROW_WIDTH],
            );
            let l0 = v.limbs[0] as usize;
            append_emit_row(
                queue,
                cur_len,
                &emit.frac_tail[l0 * EMIT_ROW_WIDTH..(l0 + 1) * EMIT_ROW_WIDTH],
            );
        } else {
            append_emit_row(
                queue,
                cur_len,
                &emit.frac_tail[l1 * EMIT_ROW_WIDTH..(l1 + 1) * EMIT_ROW_WIDTH],
            );
        }
    }
}
