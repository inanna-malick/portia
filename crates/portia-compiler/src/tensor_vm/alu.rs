//! Multi-Limb `Base-1000` Fixed-Point Shunting-Yard ALU & Symbolic `BBH` Stack Engine (`tensor_vm::alu`).
//!
//! Executes signed `10`-limb `Base-1000` (`8` integer limbs = `24` decimal digits + `2` fractional
//! limbs = `6` decimal digits, scale `10^6`) arithmetic (`+`, `-`, `*`, `/`, `//`, `%`), nested
//! parentheses, chained `=`, `.0`-safe sentence-period disambiguation, and symbolic `BBH` stack
//! modes (`Boolean`, `Dyck`, `SequenceSort`) over a unified `[Batch, STACK_DEPTH, STACK_WIDTH]`
//! one-hot-indexed register file.

use crate::tensor_vm::{
    lexer::{
        CompiledLexerTables, DigitEmitTables, MicroOp, MicroOpKind, BOOL_KW_STATE_AND,
        BOOL_KW_STATE_FALSE, BOOL_KW_STATE_NOT, BOOL_KW_STATE_OR, BOOL_KW_STATE_OTHER_WORD,
        BOOL_KW_STATE_START, BOOL_KW_STATE_TRUE, EMIT_ROW_WIDTH, SYM_COMMA_SPACE, SYM_DOT,
        SYM_FALSE_NOSPACE, SYM_FALSE_SPACE, SYM_INVALID_NOSPACE, SYM_INVALID_SPACE,
        SYM_NEG_NOSPACE, SYM_NEG_SPACE, SYM_RBRACE_NOSPACE, SYM_RBRACE_SPACE, SYM_RBRACK_NOSPACE,
        SYM_RBRACK_SPACE, SYM_RPAREN_NOSPACE, SYM_RPAREN_SPACE, SYM_TRUE_NOSPACE, SYM_TRUE_SPACE,
        SYM_VALID_NOSPACE, SYM_VALID_SPACE,
    },
    DivisionMode, DyckOutputKind, SortSeparator, TensorVmConfig, VmMode,
};
use serde::{Deserialize, Serialize};

pub const BASE: i64 = 1_000;
pub const FRAC_LIMBS: usize = 2;
pub const INT_LIMBS: usize = 8;
pub const NUM_LIMBS: usize = FRAC_LIMBS + INT_LIMBS; // 10 limbs = 30 decimal digits
pub const STACK_DEPTH: usize = 16;
pub const STACK_WIDTH: usize = NUM_LIMBS + 2; // [sign_or_sym, limb_0 .. limb_9, op_slot]
pub const MAX_EMIT_TOKENS: usize = 128;

/// ALU finite-state machine codes (`0..=6`).
pub const ALU_IDLE: i32 = 0;
pub const ALU_EXPECT_OPERAND: i32 = 1;
pub const ALU_IN_INT: i32 = 2;
pub const ALU_IN_FRAC_DOT: i32 = 3;
pub const ALU_IN_FRAC: i32 = 4;
pub const ALU_AFTER_VALUE: i32 = 5;
pub const ALU_AFTER_EQ_DRAIN: i32 = 6;

/// Operator codes stored in `stack_ram[slot, 11]`.
pub const OP_NONE: i64 = 0;
pub const OP_LPAREN_POS: i64 = 1;
pub const OP_LPAREN_NEG: i64 = 2;
pub const OP_ADD: i64 = 3; // also `or` in Boolean mode
pub const OP_SUB: i64 = 4;
pub const OP_MUL: i64 = 5; // also `and` in Boolean mode
pub const OP_DIV: i64 = 6;
pub const OP_FLOORDIV: i64 = 7;
pub const OP_MOD: i64 = 8;

/// Precompiled `.safetensors` lookup tables for Base-1000 carry/borrow, operator precedence, & FSM microcode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledAluTables {
    /// `[3000, 2]` `i32`: `[x / 1000, x % 1000]` for `x in 0..3000` (covers `a + b + carry` and `a - b - borrow + 1000`).
    pub div_mod_3000: Vec<i32>,
    /// `[1000, 3]` `i32`: `[x / 100, (x / 10) % 10, x % 10]`.
    pub limb_digits_3: Vec<i32>,
    /// `[5]` `i32`: `[1, 10, 100, 1000, 10000]`.
    pub pow10_table: [i32; 5],
    /// `[7]` `i32`: `[1_000_000, 100_000, 10_000, 1_000, 100, 10, 1]`.
    pub frac_scale_table: [i32; 7],
    /// `[9]` `i32`: precedence for `OP_NONE..=OP_MOD` (`[0, 0, 0, 1, 1, 2, 2, 2, 2]`).
    pub op_prec: [i32; 9],
    /// `[112, 38, 9]` `i32`: compiled microcode transition table for `Arithmetic` / `Boolean` modes.
    pub uop_fsm: Vec<i32>,
}

impl Default for CompiledAluTables {
    fn default() -> Self {
        Self::new(VmMode::Arithmetic)
    }
}

fn build_uop_fsm_row(mode: VmMode, ctrl_idx: usize, in_idx: usize) -> [i32; 9] {
    let mut slash = (ctrl_idx & 1) as i32;
    let mut hop = ((ctrl_idx >> 1) & 1) as i32;
    let mut par_nz = ((ctrl_idx >> 2) & 1) as i32;
    let mut u_neg = ((ctrl_idx >> 3) & 1) as i32;
    let mut st = (ctrl_idx >> 4) as i32;

    let kind = (in_idx / 2) as i32;
    let a0_eq_1 = (in_idx & 1) == 1;
    let reset_row = [1, 0, 0, 0, 0, 0, 1, 0, 2];

    if kind == 0 {
        return [0, 0, 0, 0, 0, -1, 0, 0, 0];
    }

    let mut pre_reset = 0i32;
    if mode == VmMode::Arithmetic && st == ALU_IN_FRAC_DOT && kind != 3 {
        if matches!(kind, 1 | 2 | 5 | 16) {
            return reset_row;
        }
        pre_reset = 1;
        st = 0;
        u_neg = 0;
        par_nz = 0;
        hop = 0;
        slash = 0;
    }

    match kind {
        1 => [pre_reset, 0, 0, 0, 0, -1, 0, 0, 0],
        3 if mode == VmMode::Arithmetic => match st {
            0 | 1 => [pre_reset, 1, 1, 0, 0, 2, 0, 0, 0],
            2 => [pre_reset, 0, 1, 0, 0, 2, 0, 0, 0],
            3 | 4 => [0, 0, 2, 0, 0, 4, 0, 0, 0],
            _ => [1, 1, 1, 0, 0, 2, 0, 0, 0],
        },
        4 if mode == VmMode::Arithmetic => match st {
            0 | 1 => [pre_reset, 1, 0, 0, 0, 3, 0, 0, 0],
            2 => [pre_reset, 2, 0, 0, 0, 3, 0, 0, 0],
            _ => reset_row,
        },
        13 => {
            if !a0_eq_1 {
                return reset_row;
            }
            if st != 0 && st != 1 {
                pre_reset = 1;
                u_neg = 0;
            }
            let hop_act = if u_neg != 0 { 1 } else { 0 };
            [pre_reset, 0, 0, 2, u_neg, 1, 1, 1, hop_act]
        }
        14 => {
            if a0_eq_1 && par_nz != 0 && st == 5 {
                [0, 0, 0, 3, 0, 5, 0, -1, 0]
            } else {
                reset_row
            }
        }
        6..=11 if mode == VmMode::Arithmetic => {
            if kind == 9 && slash == 1 && st == 1 && u_neg == 0 {
                return [0, 0, 0, 1, 0, -1, 0, 0, 0];
            }
            if st == 0 || st == 1 {
                if kind == 7 {
                    [pre_reset, 0, 0, 0, 0, 1, 2, 0, 1]
                } else if kind == 6 {
                    [pre_reset, 0, 0, 0, 0, 1, 0, 0, 0]
                } else {
                    reset_row
                }
            } else if st == 5 {
                let hs = 1 | if kind == 9 { 4 } else { 0 };
                [pre_reset, 0, 0, 4, 0, 1, 1, 0, hs]
            } else {
                reset_row
            }
        }
        12 => {
            let hop_ok = mode == VmMode::Boolean || hop == 1;
            if st == 5 && par_nz == 0 && hop_ok {
                [0, 0, 0, 5, 0, 6, 1, 0, 2]
            } else {
                reset_row
            }
        }
        _ => reset_row,
    }
}

impl CompiledAluTables {
    #[must_use]
    pub fn new(mode: VmMode) -> Self {
        let mut div_mod_3000 = Vec::with_capacity(3000 * 2);
        for x in 0..3000i32 {
            div_mod_3000.push(x / 1000);
            div_mod_3000.push(x % 1000);
        }
        let mut limb_digits_3 = Vec::with_capacity(1000 * 3);
        for x in 0..1000i32 {
            limb_digits_3.push(x / 100);
            limb_digits_3.push((x / 10) % 10);
            limb_digits_3.push(x % 10);
        }
        let mut uop_fsm = Vec::with_capacity(112 * 38 * 9);
        for ctrl_idx in 0..112usize {
            for in_idx in 0..38usize {
                uop_fsm.extend_from_slice(&build_uop_fsm_row(mode, ctrl_idx, in_idx));
            }
        }
        Self {
            div_mod_3000,
            limb_digits_3,
            pow10_table: [1, 10, 100, 1_000, 10_000],
            frac_scale_table: [1_000_000, 100_000, 10_000, 1_000, 100, 10, 1],
            op_prec: [0, 0, 0, 1, 1, 2, 2, 2, 2],
            uop_fsm,
        }
    }
}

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

#[inline]
fn cmp_mag_ge(a: &[i64; NUM_LIMBS], b: &[i64; NUM_LIMBS]) -> bool {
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

fn append_emit_row(queue: &mut [i64], cur_len: &mut usize, row: &[i32]) {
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

/// Complete per-lane register state of the Tensor-Register VM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AluLaneState {
    /// Unified `[STACK_DEPTH, STACK_WIDTH]` one-hot-indexed stack RAM (`cols 0..11` = value, `col 11` = op).
    pub stack_ram: [[i64; STACK_WIDTH]; STACK_DEPTH],
    pub sp_val: i32,
    pub sp_op: i32,
    pub acc: Base1000Value,
    pub alu_state: i32,
    /// `+1` or `-1` in `Arithmetic`/`SequenceSort`; `0` or `1` (`not` parity) in `Boolean`; `dyck_invalid` in `Dyck`.
    pub unary_flag: i64,
    pub paren_depth: i32,
    pub has_op: i32,
    pub err_flag: i32,
    pub frac_digits: i32,
    pub prev_was_slash: i32,
    pub bool_kw_state: i32,
    pub emit_queue: Vec<i64>,
    pub emit_len: i32,
    pub emit_pos: i32,
    pub draining_emit: i32,
    pub last_emitted_tok: i64,
}

impl Default for AluLaneState {
    fn default() -> Self {
        Self::new(VmMode::Arithmetic)
    }
}

impl AluLaneState {
    #[must_use]
    pub fn new(mode: VmMode) -> Self {
        let init_unary = match mode {
            VmMode::Arithmetic | VmMode::SequenceSort => 1,
            VmMode::Boolean | VmMode::Dyck => 0,
        };
        Self {
            stack_ram: [[0; STACK_WIDTH]; STACK_DEPTH],
            sp_val: 0,
            sp_op: 0,
            acc: Base1000Value::ZERO,
            alu_state: ALU_IDLE,
            unary_flag: init_unary,
            paren_depth: 0,
            has_op: 0,
            err_flag: 0,
            frac_digits: 0,
            prev_was_slash: 0,
            bool_kw_state: BOOL_KW_STATE_START,
            emit_queue: vec![0; MAX_EMIT_TOKENS],
            emit_len: 0,
            emit_pos: 0,
            draining_emit: 0,
            last_emitted_tok: -1,
        }
    }

    pub fn reset_expr(&mut self, mode: VmMode) {
        for slot in &mut self.stack_ram {
            *slot = [0; STACK_WIDTH];
        }
        self.sp_val = 0;
        self.sp_op = 0;
        self.acc = Base1000Value::ZERO;
        self.alu_state = ALU_IDLE;
        self.unary_flag = match mode {
            VmMode::Arithmetic | VmMode::SequenceSort => 1,
            VmMode::Boolean | VmMode::Dyck => 0,
        };
        self.paren_depth = 0;
        self.has_op = 0;
        self.err_flag = 0;
        self.frac_digits = 0;
        self.prev_was_slash = 0;
    }

    fn push_val(&mut self, v: Base1000Value) {
        if (self.sp_val as usize) >= STACK_DEPTH {
            self.err_flag = 1;
            return;
        }
        let s = self.sp_val as usize;
        self.stack_ram[s][0] = v.sign;
        self.stack_ram[s][1..1 + NUM_LIMBS].copy_from_slice(&v.limbs);
        self.sp_val += 1;
    }

    fn pop_val(&mut self) -> Base1000Value {
        if self.sp_val <= 0 {
            self.err_flag = 1;
            return Base1000Value::ZERO;
        }
        self.sp_val -= 1;
        let s = self.sp_val as usize;
        let mut limbs = [0i64; NUM_LIMBS];
        limbs.copy_from_slice(&self.stack_ram[s][1..1 + NUM_LIMBS]);
        Base1000Value {
            sign: self.stack_ram[s][0],
            limbs,
        }
    }

    fn push_op(&mut self, op: i64) {
        if (self.sp_op as usize) >= STACK_DEPTH {
            self.err_flag = 1;
            return;
        }
        self.stack_ram[self.sp_op as usize][11] = op;
        self.sp_op += 1;
    }

    fn peek_op(&self) -> i64 {
        if self.sp_op <= 0 {
            OP_NONE
        } else {
            self.stack_ram[(self.sp_op - 1) as usize][11]
        }
    }

    fn pop_op(&mut self) -> i64 {
        if self.sp_op <= 0 {
            self.err_flag = 1;
            return OP_NONE;
        }
        self.sp_op -= 1;
        self.stack_ram[self.sp_op as usize][11]
    }

    fn reduce_one_arith(&mut self, min_prec: i32, cfg: &TensorVmConfig, tables: &CompiledAluTables) {
        let top_op = self.peek_op();
        let prec = tables.op_prec[top_op as usize];
        if prec < min_prec || prec == 0 || self.sp_val < 2 {
            return;
        }
        let op = self.pop_op();
        let rhs = self.pop_val();
        let lhs = self.pop_val();
        let (res, ovf) = match op {
            OP_ADD => signed_add_base1000(lhs, rhs, tables),
            OP_SUB => signed_add_base1000(
                lhs,
                Base1000Value {
                    sign: -rhs.sign,
                    limbs: rhs.limbs,
                }
                .normalized_zero_sign(),
                tables,
            ),
            OP_MUL => signed_mul_base1000(lhs, rhs),
            OP_DIV | OP_FLOORDIV | OP_MOD => {
                signed_div_mod_base1000(lhs, rhs, op, cfg.division_mode, tables)
            }
            _ => (Base1000Value::ZERO, true),
        };
        if ovf {
            self.err_flag = 1;
        }
        self.push_val(res);
    }

    fn reduce_one_bool(&mut self, min_prec: i32, tables: &CompiledAluTables) {
        let top_op = self.peek_op();
        let prec = tables.op_prec[top_op as usize];
        if prec < min_prec || prec == 0 || self.sp_val < 2 {
            return;
        }
        let op = self.pop_op();
        let rhs = self.pop_val().sign != 0;
        let lhs = self.pop_val().sign != 0;
        let out = match op {
            OP_ADD => lhs || rhs,
            OP_MUL => lhs && rhs,
            _ => false,
        };
        self.push_val(Base1000Value {
            sign: i64::from(out),
            limbs: [0; NUM_LIMBS],
        });
    }

    fn append_int_digits(&mut self, val: i32, num_digits: i32, tables: &CompiledAluTables) {
        let p10 = i64::from(tables.pow10_table[num_digits.clamp(0, 4) as usize]);
        let mut carry = i64::from(val);
        for k in FRAC_LIMBS..NUM_LIMBS {
            let cur = self.acc.limbs[k] * p10 + carry;
            self.acc.limbs[k] = cur % BASE;
            carry = cur / BASE;
        }
        if carry > 0 {
            self.err_flag = 1;
        }
    }

    fn append_frac_digits(&mut self, val: i32, num_digits: i32, tables: &CompiledAluTables) {
        let avail = (6 - self.frac_digits).clamp(0, 6);
        if avail == 0 {
            return;
        }
        let d = num_digits.clamp(1, 4);
        let (eff_val, used) = if d <= avail {
            (i64::from(val), d)
        } else {
            let drop = (d - avail) as usize;
            (i64::from(val) / i64::from(tables.pow10_table[drop]), avail)
        };
        let scale = i64::from(tables.frac_scale_table[(self.frac_digits + used) as usize]);
        let cur_frac = self.acc.limbs[1] * BASE + self.acc.limbs[0] + eff_val * scale;
        self.acc.limbs[0] = cur_frac % BASE;
        self.acc.limbs[1] = (cur_frac / BASE) % BASE;
        self.frac_digits += used;
    }

    fn finish_active_number(&mut self) {
        if matches!(self.alu_state, ALU_IN_INT | ALU_IN_FRAC) {
            self.acc.sign = self.unary_flag;
            self.acc = self.acc.normalized_zero_sign();
            self.unary_flag = 1;
            self.alu_state = ALU_AFTER_VALUE;
        }
    }

    fn step_uop_arithmetic(
        &mut self,
        uop: MicroOp,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        bool_kw_trans: &[i32],
        num_bool_cls: usize,
        emit: &DigitEmitTables,
    ) {
        if uop.kind == MicroOpKind::Nop {
            return;
        }
        // Handle identifier continuity (`x1`, `utf-8`, `v1.2`) before processing numbers/ops!
        if uop.kind == MicroOpKind::WordChunk {
            let cls = uop.arg0 as usize;
            self.bool_kw_state =
                bool_kw_trans[(self.bool_kw_state as usize) * num_bool_cls + cls];
            self.reset_expr(VmMode::Arithmetic);
            return;
        }
        if self.bool_kw_state != BOOL_KW_STATE_START {
            if matches!(
                uop.kind,
                MicroOpKind::Digits | MicroOpKind::Dot | MicroOpKind::OpSub
            ) {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
            self.bool_kw_state = BOOL_KW_STATE_START;
            self.reset_expr(VmMode::Arithmetic);
        }

        // Handle two-token `"/"` + `"/"` -> `OP_FLOORDIV` upgrade!
        if uop.kind == MicroOpKind::OpDiv
            && self.prev_was_slash == 1
            && self.alu_state == ALU_EXPECT_OPERAND
            && self.unary_flag == 1
            && self.peek_op() == OP_DIV
        {
            let _ = self.pop_op();
            self.push_op(OP_FLOORDIV);
            self.prev_was_slash = 0;
            return;
        }
        self.prev_was_slash = 0;

        // `.0`-safe sentence-period disambiguation: `IN_FRAC_DOT` (`"12."` / `"Step 1."`) followed by
        // anything EXCEPT bare `Digits` was a sentence period, so reset cleanly!
        if self.alu_state == ALU_IN_FRAC_DOT && uop.kind != MicroOpKind::Digits {
            self.reset_expr(VmMode::Arithmetic);
            if matches!(
                uop.kind,
                MicroOpKind::Space
                    | MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
            ) {
                return;
            }
        }

        match uop.kind {
            MicroOpKind::Nop | MicroOpKind::WordChunk => {}
            MicroOpKind::Space => {
                self.finish_active_number();
            }
            MicroOpKind::Newline
            | MicroOpKind::SentencePeriod
            | MicroOpKind::Comma
            | MicroOpKind::Colon
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::Arithmetic);
            }
            MicroOpKind::Digits => match self.alu_state {
                ALU_IDLE | ALU_EXPECT_OPERAND => {
                    self.acc = Base1000Value::ZERO;
                    self.frac_digits = 0;
                    self.alu_state = ALU_IN_INT;
                    self.append_int_digits(uop.arg0, uop.arg1, tables);
                }
                ALU_IN_INT => {
                    self.append_int_digits(uop.arg0, uop.arg1, tables);
                }
                ALU_IN_FRAC_DOT => {
                    self.alu_state = ALU_IN_FRAC;
                    self.append_frac_digits(uop.arg0, uop.arg1, tables);
                }
                ALU_IN_FRAC => {
                    self.append_frac_digits(uop.arg0, uop.arg1, tables);
                }
                _ => {
                    // `ALU_AFTER_VALUE` followed by a new space-separated number -> start fresh!
                    self.reset_expr(VmMode::Arithmetic);
                    self.alu_state = ALU_IN_INT;
                    self.append_int_digits(uop.arg0, uop.arg1, tables);
                }
            },
            MicroOpKind::Dot => match self.alu_state {
                ALU_IDLE | ALU_EXPECT_OPERAND => {
                    self.acc = Base1000Value::ZERO;
                    self.frac_digits = 0;
                    self.alu_state = ALU_IN_FRAC_DOT;
                }
                ALU_IN_INT => {
                    self.frac_digits = 0;
                    self.alu_state = ALU_IN_FRAC_DOT;
                }
                _ => {
                    self.reset_expr(VmMode::Arithmetic);
                }
            },
            MicroOpKind::LParen => {
                if uop.arg0 != 1 {
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                if !matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    self.reset_expr(VmMode::Arithmetic);
                }
                let lp_op = if self.unary_flag < 0 {
                    self.has_op = 1;
                    OP_LPAREN_NEG
                } else {
                    OP_LPAREN_POS
                };
                self.unary_flag = 1;
                self.push_op(lp_op);
                self.paren_depth += 1;
                self.alu_state = ALU_EXPECT_OPERAND;
            }
            MicroOpKind::RParen => {
                self.finish_active_number();
                if uop.arg0 != 1 || self.paren_depth <= 0 || self.alu_state != ALU_AFTER_VALUE {
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                self.push_val(self.acc);
                self.reduce_one_arith(1, cfg, tables);
                self.reduce_one_arith(1, cfg, tables);
                let lp = self.pop_op();
                let mut inner = self.pop_val();
                if lp == OP_LPAREN_NEG {
                    inner.sign = -inner.sign;
                    inner = inner.normalized_zero_sign();
                }
                self.acc = inner;
                self.paren_depth -= 1;
                self.alu_state = ALU_AFTER_VALUE;
            }
            MicroOpKind::OpAdd
            | MicroOpKind::OpSub
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod => {
                self.finish_active_number();
                if matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    if uop.kind == MicroOpKind::OpSub {
                        self.unary_flag = -self.unary_flag;
                        self.has_op = 1;
                        self.alu_state = ALU_EXPECT_OPERAND;
                    } else if uop.kind == MicroOpKind::OpAdd {
                        self.alu_state = ALU_EXPECT_OPERAND;
                    } else {
                        self.reset_expr(VmMode::Arithmetic);
                    }
                    return;
                }
                if self.alu_state != ALU_AFTER_VALUE {
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                let op_code = match uop.kind {
                    MicroOpKind::OpAdd => OP_ADD,
                    MicroOpKind::OpSub => OP_SUB,
                    MicroOpKind::OpMul => OP_MUL,
                    MicroOpKind::OpDiv => OP_DIV,
                    MicroOpKind::OpFloorDiv => OP_FLOORDIV,
                    MicroOpKind::OpMod => OP_MOD,
                    MicroOpKind::Nop
                    | MicroOpKind::Space
                    | MicroOpKind::Newline
                    | MicroOpKind::Digits
                    | MicroOpKind::Dot
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::OpEq
                    | MicroOpKind::LParen
                    | MicroOpKind::RParen
                    | MicroOpKind::Comma
                    | MicroOpKind::Colon
                    | MicroOpKind::WordChunk
                    | MicroOpKind::Stop => OP_NONE,
                };
                let min_prec = tables.op_prec[op_code as usize];
                self.push_val(self.acc);
                self.reduce_one_arith(min_prec, cfg, tables);
                self.reduce_one_arith(min_prec, cfg, tables);
                self.push_op(op_code);
                self.has_op = 1;
                self.unary_flag = 1;
                self.alu_state = ALU_EXPECT_OPERAND;
                if uop.kind == MicroOpKind::OpDiv {
                    self.prev_was_slash = 1;
                }
            }
            MicroOpKind::OpEq => {
                self.finish_active_number();
                if self.alu_state == ALU_AFTER_VALUE
                    && self.paren_depth == 0
                    && self.has_op == 1
                    && self.err_flag == 0
                {
                    self.push_val(self.acc);
                    self.reduce_one_arith(1, cfg, tables);
                    self.reduce_one_arith(1, cfg, tables);
                    let final_val = self.pop_val();
                    if self.err_flag == 0 && self.sp_val == 0 && self.sp_op == 0 {
                        let mut q = vec![0i64; MAX_EMIT_TOKENS];
                        let mut q_len = 0usize;
                        let need_space = uop.arg0 == 0;
                        format_base1000_into_queue(final_val, need_space, emit, &mut q, &mut q_len);
                        self.acc = final_val;
                        self.has_op = 0;
                        self.unary_flag = 1;
                        self.alu_state = ALU_AFTER_EQ_DRAIN;
                        self.emit_queue = q;
                        self.emit_len = q_len as i32;
                        self.emit_pos = 0;
                        self.draining_emit = i32::from(q_len > 0);
                        return;
                    }
                }
                self.reset_expr(VmMode::Arithmetic);
            }
        }
    }

    fn flush_bool_kw(&mut self, tables: &CompiledAluTables) {
        let kw = self.bool_kw_state;
        if kw == BOOL_KW_STATE_START {
            return;
        }
        self.bool_kw_state = BOOL_KW_STATE_START;
        match kw {
            BOOL_KW_STATE_TRUE | BOOL_KW_STATE_FALSE => {
                let raw_b = i64::from(kw == BOOL_KW_STATE_TRUE);
                let v = raw_b ^ self.unary_flag;
                if !matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    self.reset_expr(VmMode::Boolean);
                    let v2 = raw_b;
                    self.acc = Base1000Value {
                        sign: v2,
                        limbs: [0; NUM_LIMBS],
                    };
                    self.alu_state = ALU_AFTER_VALUE;
                    return;
                }
                self.acc = Base1000Value {
                    sign: v,
                    limbs: [0; NUM_LIMBS],
                };
                self.unary_flag = 0;
                self.alu_state = ALU_AFTER_VALUE;
            }
            BOOL_KW_STATE_NOT => {
                if matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    self.unary_flag ^= 1;
                    self.has_op = 1;
                    self.alu_state = ALU_EXPECT_OPERAND;
                } else {
                    self.reset_expr(VmMode::Boolean);
                    self.unary_flag = 1;
                    self.has_op = 1;
                    self.alu_state = ALU_EXPECT_OPERAND;
                }
            }
            BOOL_KW_STATE_AND | BOOL_KW_STATE_OR => {
                if self.alu_state != ALU_AFTER_VALUE {
                    self.reset_expr(VmMode::Boolean);
                    return;
                }
                let op_code = if kw == BOOL_KW_STATE_AND {
                    OP_MUL
                } else {
                    OP_ADD
                };
                let min_prec = tables.op_prec[op_code as usize];
                self.push_val(self.acc);
                self.reduce_one_bool(min_prec, tables);
                self.reduce_one_bool(min_prec, tables);
                self.push_op(op_code);
                self.has_op = 1;
                self.unary_flag = 0;
                self.alu_state = ALU_EXPECT_OPERAND;
            }
            _ => {
                self.reset_expr(VmMode::Boolean);
            }
        }
    }

    fn step_uop_boolean(
        &mut self,
        uop: MicroOp,
        tables: &CompiledAluTables,
        bool_kw_trans: &[i32],
        num_bool_cls: usize,
        emit: &DigitEmitTables,
    ) {
        if uop.kind == MicroOpKind::Nop {
            return;
        }
        if uop.kind == MicroOpKind::WordChunk {
            let cls = uop.arg0 as usize;
            self.bool_kw_state =
                bool_kw_trans[(self.bool_kw_state as usize) * num_bool_cls + cls];
            return;
        }
        self.flush_bool_kw(tables);

        match uop.kind {
            MicroOpKind::Space => {}
            MicroOpKind::LParen => {
                if uop.arg0 != 1 {
                    self.reset_expr(VmMode::Boolean);
                    return;
                }
                if !matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    self.reset_expr(VmMode::Boolean);
                }
                let lp = if self.unary_flag != 0 {
                    self.has_op = 1;
                    OP_LPAREN_NEG
                } else {
                    OP_LPAREN_POS
                };
                self.unary_flag = 0;
                self.push_op(lp);
                self.paren_depth += 1;
                self.alu_state = ALU_EXPECT_OPERAND;
            }
            MicroOpKind::RParen => {
                if uop.arg0 != 1 || self.paren_depth <= 0 || self.alu_state != ALU_AFTER_VALUE {
                    self.reset_expr(VmMode::Boolean);
                    return;
                }
                self.push_val(self.acc);
                self.reduce_one_bool(1, tables);
                self.reduce_one_bool(1, tables);
                let lp = self.pop_op();
                let mut inner = self.pop_val();
                if lp == OP_LPAREN_NEG {
                    inner.sign ^= 1;
                }
                self.acc = inner;
                self.paren_depth -= 1;
                self.alu_state = ALU_AFTER_VALUE;
            }
            MicroOpKind::OpEq => {
                // Allow both compound (`has_op == 1`) and atomic (`True =`, `False =`) boolean evaluations!
                if self.alu_state == ALU_AFTER_VALUE && self.paren_depth == 0 && self.err_flag == 0
                {
                    self.push_val(self.acc);
                    self.reduce_one_bool(1, tables);
                    self.reduce_one_bool(1, tables);
                    let final_val = self.pop_val();
                    if self.err_flag == 0 && self.sp_val == 0 && self.sp_op == 0 {
                        let need_space = uop.arg0 == 0;
                        let sym = match (final_val.sign != 0, need_space) {
                            (true, true) => SYM_TRUE_SPACE,
                            (true, false) => SYM_TRUE_NOSPACE,
                            (false, true) => SYM_FALSE_SPACE,
                            (false, false) => SYM_FALSE_NOSPACE,
                        };
                        let mut q = vec![0i64; MAX_EMIT_TOKENS];
                        let mut q_len = 0usize;
                        append_emit_row(
                            &mut q,
                            &mut q_len,
                            &emit.symbols[sym * EMIT_ROW_WIDTH..(sym + 1) * EMIT_ROW_WIDTH],
                        );
                        self.acc = final_val;
                        self.has_op = 0;
                        self.unary_flag = 0;
                        self.alu_state = ALU_AFTER_EQ_DRAIN;
                        self.emit_queue = q;
                        self.emit_len = q_len as i32;
                        self.emit_pos = 0;
                        self.draining_emit = i32::from(q_len > 0);
                        return;
                    }
                }
                self.reset_expr(VmMode::Boolean);
            }
            MicroOpKind::Nop
            | MicroOpKind::WordChunk => {}
            MicroOpKind::Newline
            | MicroOpKind::Digits
            | MicroOpKind::Dot
            | MicroOpKind::SentencePeriod
            | MicroOpKind::OpAdd
            | MicroOpKind::OpSub
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod
            | MicroOpKind::Comma
            | MicroOpKind::Colon
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::Boolean);
            }
        }
    }

    fn step_uop_dyck(&mut self, uop: MicroOp, cfg: &TensorVmConfig, emit: &DigitEmitTables) {
        match uop.kind {
            MicroOpKind::Nop | MicroOpKind::Space => {}
            MicroOpKind::LParen => {
                self.has_op = 1;
                if (self.sp_val as usize) < STACK_DEPTH {
                    self.stack_ram[self.sp_val as usize][0] = i64::from(uop.arg0);
                    self.sp_val += 1;
                } else {
                    self.unary_flag = 1; // overflow -> invalid
                }
            }
            MicroOpKind::RParen => {
                self.has_op = 1;
                if self.sp_val <= 0 {
                    self.unary_flag = 1;
                } else {
                    let top = self.stack_ram[(self.sp_val - 1) as usize][0];
                    if top != i64::from(uop.arg0) {
                        self.unary_flag = 1;
                    } else {
                        self.sp_val -= 1;
                    }
                }
            }
            MicroOpKind::OpEq => {
                if self.has_op == 0 {
                    self.reset_expr(VmMode::Dyck);
                    return;
                }
                let mut q = vec![0i64; MAX_EMIT_TOKENS];
                let mut q_len = 0usize;
                let mut need_space = uop.arg0 == 0;
                match cfg.dyck_output {
                    DyckOutputKind::CompleteClosing => {
                        if self.unary_flag == 0 && self.sp_val > 0 {
                            for idx in (0..self.sp_val as usize).rev() {
                                let code = self.stack_ram[idx][0];
                                let sym = match (code, need_space) {
                                    (1, true) => SYM_RPAREN_SPACE,
                                    (1, false) => SYM_RPAREN_NOSPACE,
                                    (2, true) => SYM_RBRACK_SPACE,
                                    (2, false) => SYM_RBRACK_NOSPACE,
                                    (_, true) => SYM_RBRACE_SPACE,
                                    (_, false) => SYM_RBRACE_NOSPACE,
                                };
                                append_emit_row(
                                    &mut q,
                                    &mut q_len,
                                    &emit.symbols[sym * EMIT_ROW_WIDTH..(sym + 1) * EMIT_ROW_WIDTH],
                                );
                                need_space = false;
                            }
                        }
                    }
                    DyckOutputKind::ValidInvalid => {
                        let is_valid = self.unary_flag == 0 && self.sp_val == 0;
                        let sym = match (is_valid, need_space) {
                            (true, true) => SYM_VALID_SPACE,
                            (true, false) => SYM_VALID_NOSPACE,
                            (false, true) => SYM_INVALID_SPACE,
                            (false, false) => SYM_INVALID_NOSPACE,
                        };
                        append_emit_row(
                            &mut q,
                            &mut q_len,
                            &emit.symbols[sym * EMIT_ROW_WIDTH..(sym + 1) * EMIT_ROW_WIDTH],
                        );
                    }
                }
                self.reset_expr(VmMode::Dyck);
                self.emit_queue = q;
                self.emit_len = q_len as i32;
                self.emit_pos = 0;
                self.draining_emit = i32::from(q_len > 0);
            }
            MicroOpKind::Newline
            | MicroOpKind::Digits
            | MicroOpKind::Dot
            | MicroOpKind::SentencePeriod
            | MicroOpKind::OpAdd
            | MicroOpKind::OpSub
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod
            | MicroOpKind::Comma
            | MicroOpKind::Colon
            | MicroOpKind::WordChunk
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::Dyck);
            }
        }
    }

    fn commit_sort_item(&mut self) {
        if self.alu_state == ALU_IN_INT {
            self.acc.sign = self.unary_flag;
            self.acc = self.acc.normalized_zero_sign();
            self.push_val(self.acc);
            self.acc = Base1000Value::ZERO;
            self.unary_flag = 1;
            self.alu_state = ALU_IDLE;
            self.has_op = 1;
        }
    }

    fn sort_stack_odd_even(&mut self) {
        let count = self.sp_val.max(0) as usize;
        for stage in 0..STACK_DEPTH {
            let start = stage & 1;
            let mut i = start;
            while i + 1 < STACK_DEPTH {
                let valid_a = i < count;
                let valid_b = (i + 1) < count;
                let swap = if !valid_a && valid_b {
                    true
                } else if valid_a && valid_b {
                    let sa = self.stack_ram[i][0];
                    let sb = self.stack_ram[i + 1][0];
                    let mut la = [0i64; NUM_LIMBS];
                    let mut lb = [0i64; NUM_LIMBS];
                    la.copy_from_slice(&self.stack_ram[i][1..1 + NUM_LIMBS]);
                    lb.copy_from_slice(&self.stack_ram[i + 1][1..1 + NUM_LIMBS]);
                    if sa != sb {
                        sa > sb
                    } else if sa > 0 {
                        !cmp_mag_ge(&lb, &la)
                    } else {
                        !cmp_mag_ge(&la, &lb)
                    }
                } else {
                    false
                };
                if swap {
                    self.stack_ram.swap(i, i + 1);
                }
                i += 2;
            }
        }
    }

    fn step_uop_sort(
        &mut self,
        uop: MicroOp,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        emit: &DigitEmitTables,
    ) {
        match uop.kind {
            MicroOpKind::Nop => {}
            MicroOpKind::Space | MicroOpKind::Comma => {
                self.commit_sort_item();
            }
            MicroOpKind::LParen => {
                if self.sp_val == 0 && self.alu_state == ALU_IDLE {
                    // Allow leading `[` or `(` around list `[42, 7, -3] =`.
                } else {
                    self.reset_expr(VmMode::SequenceSort);
                }
            }
            MicroOpKind::RParen => {
                self.commit_sort_item();
            }
            MicroOpKind::OpSub => {
                if self.alu_state == ALU_IDLE {
                    self.unary_flag = -self.unary_flag;
                } else {
                    self.reset_expr(VmMode::SequenceSort);
                }
            }
            MicroOpKind::Digits => {
                if self.alu_state != ALU_IN_INT {
                    self.acc = Base1000Value::ZERO;
                    self.alu_state = ALU_IN_INT;
                }
                self.append_int_digits(uop.arg0, uop.arg1, tables);
            }
            MicroOpKind::OpEq => {
                self.commit_sort_item();
                if self.sp_val > 0 && self.err_flag == 0 {
                    self.sort_stack_odd_even();
                    let count = self.sp_val as usize;
                    let mut q = vec![0i64; MAX_EMIT_TOKENS];
                    let mut q_len = 0usize;
                    let first_space = uop.arg0 == 0;
                    for idx in 0..count {
                        let mut limbs = [0i64; NUM_LIMBS];
                        limbs.copy_from_slice(&self.stack_ram[idx][1..1 + NUM_LIMBS]);
                        let v = Base1000Value {
                            sign: self.stack_ram[idx][0],
                            limbs,
                        };
                        if idx == 0 {
                            format_base1000_into_queue(v, first_space, emit, &mut q, &mut q_len);
                        } else {
                            match cfg.sort_separator {
                                SortSeparator::Space => {
                                    format_base1000_into_queue(v, true, emit, &mut q, &mut q_len);
                                }
                                SortSeparator::CommaSpace => {
                                    append_emit_row(
                                        &mut q,
                                        &mut q_len,
                                        &emit.symbols[SYM_COMMA_SPACE * EMIT_ROW_WIDTH
                                            ..(SYM_COMMA_SPACE + 1) * EMIT_ROW_WIDTH],
                                    );
                                    format_base1000_into_queue(v, false, emit, &mut q, &mut q_len);
                                }
                            }
                        }
                    }
                    self.reset_expr(VmMode::SequenceSort);
                    self.emit_queue = q;
                    self.emit_len = q_len as i32;
                    self.emit_pos = 0;
                    self.draining_emit = i32::from(q_len > 0);
                    return;
                }
                self.reset_expr(VmMode::SequenceSort);
            }
            MicroOpKind::Newline
            | MicroOpKind::Dot
            | MicroOpKind::SentencePeriod
            | MicroOpKind::OpAdd
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod
            | MicroOpKind::Colon
            | MicroOpKind::WordChunk
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::SequenceSort);
            }
        }
    }

    /// Step one token's `[MICRO_SLOTS]` micro-operations and return `(emit_active, emitted_token)`.
    pub fn step_token_uops(
        &mut self,
        token_id: u32,
        uops: &[MicroOp],
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        lexer: &CompiledLexerTables,
    ) -> (bool, i64) {
        let bool_kw_trans = &lexer.bool_kw_trans;
        let num_bool_cls = lexer.num_bool_chunk_classes;
        let emit = &lexer.digit_emit;
        if self.draining_emit != 0 {
            if i64::from(token_id) == self.last_emitted_tok {
                // Echoed back our previously emitted token!
                if self.emit_pos < self.emit_len {
                    let tok = self.emit_queue[self.emit_pos as usize];
                    self.emit_pos += 1;
                    self.last_emitted_tok = tok;
                    return (true, tok);
                }
                self.draining_emit = 0;
                self.last_emitted_tok = -1;
                if self.alu_state == ALU_AFTER_EQ_DRAIN {
                    self.alu_state = ALU_AFTER_VALUE;
                }
                return (false, 0);
            }
            // Teacher-forced mismatch during prefill: cancel pending drain and lex `token_id` cleanly.
            self.draining_emit = 0;
            self.emit_pos = 0;
            self.emit_len = 0;
            self.last_emitted_tok = -1;
            self.reset_expr(cfg.mode);
        }

        for &uop in uops {
            // If an earlier micro-slot inside the SAME compound token (e.g. `"=5"`) triggered `draining_emit`
            // and a subsequent non-Nop micro-slot follows inside the same token, cancel `draining_emit`!
            if self.draining_emit != 0 && uop.kind != MicroOpKind::Nop {
                self.draining_emit = 0;
                self.emit_pos = 0;
                self.emit_len = 0;
                self.reset_expr(cfg.mode);
            }
            match cfg.mode {
                VmMode::Arithmetic => {
                    self.step_uop_arithmetic(uop, cfg, tables, bool_kw_trans, num_bool_cls, emit);
                }
                VmMode::Boolean => {
                    self.step_uop_boolean(uop, tables, bool_kw_trans, num_bool_cls, emit);
                }
                VmMode::Dyck => {
                    self.step_uop_dyck(uop, cfg, emit);
                }
                VmMode::SequenceSort => {
                    self.step_uop_sort(uop, cfg, tables, emit);
                }
            }
        }

        if self.draining_emit != 0 && self.emit_pos < self.emit_len {
            let tok = self.emit_queue[self.emit_pos as usize];
            self.emit_pos += 1;
            self.last_emitted_tok = tok;
            (true, tok)
        } else {
            self.draining_emit = 0;
            self.last_emitted_tok = -1;
            (false, 0)
        }
    }
}
