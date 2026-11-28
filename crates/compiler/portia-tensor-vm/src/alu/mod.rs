//! Multi-Limb `Base-1000` Fixed-Point Shunting-Yard ALU & Symbolic `BBH` Stack Engine (`tensor_vm::alu`).
//!
//! Executes signed `10`-limb `Base-1000` (`8` integer limbs = `24` decimal digits + `2` fractional
//! limbs = `6` decimal digits, scale `10^6`) arithmetic (`+`, `-`, `*`, `/`, `//`, `%`), nested
//! parentheses, chained `=`, `.0`-safe sentence-period disambiguation, and symbolic `BBH` stack
//! modes (`Boolean`, `Dyck`, `SequenceSort`) over a unified `[Batch, STACK_DEPTH, STACK_WIDTH]`
//! one-hot-indexed register file.

mod arith_guards;
mod arithmetic;
mod base1000;
mod symbolic;

pub use base1000::{
    base1000_to_rat_pair, format_base1000_into_queue, rat_to_base1000, reduce_rat_pair,
    signed_add_base1000, signed_div_mod_base1000, signed_mul_base1000, Base1000Value, RAT_MAX_DEN,
    RAT_MAX_NUM,
};

use crate::lexer::{CompiledLexerTables, MicroOp, MicroOpKind, BOOL_KW_STATE_START};

use crate::{TensorVmConfig, VmMode};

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

/// Post-drain `bool_kw_state` markers blocking `<int>.<digits>` / `<int>,<digits>` tail mutation.
pub const BOOL_KW_JUST_LEFT_DRAIN: i32 = 56;
pub const BOOL_KW_AFTER_DRAIN_PUNCT: i32 = 57;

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
            let hop_act = if mode == VmMode::Boolean && u_neg != 0 {
                1
            } else {
                0
            };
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
                    [pre_reset, 0, 0, 0, 0, 1, 2, 0, 0]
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
        let fsm_mode = if mode == VmMode::Auto {
            VmMode::Arithmetic
        } else {
            mode
        };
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
                uop_fsm.extend_from_slice(&build_uop_fsm_row(fsm_mode, ctrl_idx, in_idx));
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
    pub grp_state: i32,
    pub lead_int_digits: i32,
    pub c3_latch: i32,
    pub pct_state: i32,
    pub acc_rat: [i64; 2],
    pub stack_rat: [[i64; 2]; STACK_DEPTH],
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
            VmMode::Arithmetic | VmMode::SequenceSort | VmMode::Auto => 1,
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
            grp_state: 0,
            lead_int_digits: 0,
            c3_latch: 0,
            pct_state: 0,
            acc_rat: [0, 1],
            stack_rat: [[0, 0]; STACK_DEPTH],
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
        for rslot in &mut self.stack_rat {
            *rslot = [0, 0];
        }
        self.sp_val = 0;
        self.sp_op = 0;
        self.acc = Base1000Value::ZERO;
        self.alu_state = ALU_IDLE;
        self.unary_flag = match mode {
            VmMode::Arithmetic | VmMode::SequenceSort | VmMode::Auto => 1,
            VmMode::Boolean | VmMode::Dyck => 0,
        };
        self.paren_depth = 0;
        self.has_op = 0;
        self.err_flag = 0;
        self.frac_digits = 0;
        self.prev_was_slash = 0;
        self.grp_state = 0;
        self.lead_int_digits = 0;
        self.c3_latch = 0;
        self.pct_state = 0;
        self.acc_rat = [0, 1];
    }

    fn push_val(&mut self, v: Base1000Value) {
        self.push_val_with_rat(v, [0, 0]);
    }

    pub(super) fn push_val_with_rat(&mut self, v: Base1000Value, rat: [i64; 2]) {
        if (self.sp_val as usize) >= STACK_DEPTH {
            self.err_flag = 1;
            return;
        }
        let s = self.sp_val as usize;
        self.stack_ram[s][0] = v.sign;
        self.stack_ram[s][1..1 + NUM_LIMBS].copy_from_slice(&v.limbs);
        self.stack_rat[s] = rat;
        self.sp_val += 1;
    }

    fn pop_val(&mut self) -> Base1000Value {
        self.pop_val_with_rat().0
    }

    pub(super) fn pop_val_with_rat(&mut self) -> (Base1000Value, [i64; 2]) {
        if self.sp_val <= 0 {
            self.err_flag = 1;
            return (Base1000Value::ZERO, [0, 0]);
        }
        self.sp_val -= 1;
        let s = self.sp_val as usize;
        let mut limbs = [0i64; NUM_LIMBS];
        limbs.copy_from_slice(&self.stack_ram[s][1..1 + NUM_LIMBS]);
        (
            Base1000Value {
                sign: self.stack_ram[s][0],
                limbs,
            },
            self.stack_rat[s],
        )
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

    /// Step one token's `[MICRO_SLOTS]` micro-operations and return `(emit_active, emitted_token)`.
    pub fn step_token_uops(
        &mut self,
        token_id: u32,
        uops: &[MicroOp],
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        lexer: &CompiledLexerTables,
    ) -> (bool, i64) {
        self.step_token_uops_with_mode(cfg.mode, token_id, uops, cfg, tables, lexer)
    }

    /// Step one token's `[MICRO_SLOTS]` micro-operations under an explicit per-lane `eff_mode`.
    pub fn step_token_uops_with_mode(
        &mut self,
        eff_mode: VmMode,
        token_id: u32,
        uops: &[MicroOp],
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        lexer: &CompiledLexerTables,
    ) -> (bool, i64) {
        let eff_mode = if eff_mode == VmMode::Auto {
            VmMode::Arithmetic
        } else {
            eff_mode
        };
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
                if eff_mode != VmMode::Arithmetic && self.alu_state == ALU_AFTER_EQ_DRAIN {
                    self.alu_state = ALU_AFTER_VALUE;
                }
                return (false, 0);
            }
            // Teacher-forced mismatch during prefill: cancel pending drain and lex `token_id` cleanly.
            self.draining_emit = 0;
            self.emit_pos = 0;
            self.emit_len = 0;
            self.last_emitted_tok = -1;
            self.reset_expr(eff_mode);
        }
        if eff_mode == VmMode::Arithmetic && self.alu_state == ALU_AFTER_EQ_DRAIN {
            self.alu_state = ALU_AFTER_VALUE;
            if self.bool_kw_state == BOOL_KW_STATE_START {
                self.bool_kw_state = BOOL_KW_JUST_LEFT_DRAIN;
            }
        }

        for &uop in uops {
            // If an earlier micro-slot inside the SAME compound token (e.g. `"=5"`) triggered `draining_emit`
            // and a subsequent non-Nop micro-slot follows inside the same token, cancel `draining_emit`!
            if self.draining_emit != 0 && uop.kind != MicroOpKind::Nop {
                self.draining_emit = 0;
                self.emit_pos = 0;
                self.emit_len = 0;
                self.reset_expr(eff_mode);
            }
            match eff_mode {
                VmMode::Arithmetic | VmMode::Auto => {
                    self.step_uop_arithmetic(uop, cfg, tables, bool_kw_trans, num_bool_cls, emit);
                }
                VmMode::Boolean => {
                    self.step_uop_boolean(uop, tables, bool_kw_trans, num_bool_cls, emit);
                }
                VmMode::Dyck => {
                    self.step_uop_dyck(uop, cfg, bool_kw_trans, num_bool_cls, emit);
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
