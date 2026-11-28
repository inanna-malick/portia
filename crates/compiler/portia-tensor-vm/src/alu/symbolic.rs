use super::{
    format_base1000_into_queue, AluLaneState, Base1000Value, CompiledAluTables, ALU_AFTER_EQ_DRAIN,
    ALU_AFTER_VALUE, ALU_EXPECT_OPERAND, ALU_IDLE, ALU_IN_INT, MAX_EMIT_TOKENS, NUM_LIMBS, OP_ADD,
    OP_LPAREN_NEG, OP_LPAREN_POS, OP_MUL, STACK_DEPTH,
};

use super::base1000::{append_emit_row, cmp_mag_ge};

use crate::lexer::{
    DigitEmitTables, MicroOp, MicroOpKind, BOOL_KW_STATE_AND, BOOL_KW_STATE_ANSWER,
    BOOL_KW_STATE_FALSE, BOOL_KW_STATE_INPUT, BOOL_KW_STATE_IS, BOOL_KW_STATE_NOT,
    BOOL_KW_STATE_OR, BOOL_KW_STATE_START, BOOL_KW_STATE_TRUE, EMIT_ROW_WIDTH, SYM_COMMA_SPACE,
    SYM_FALSE_NOSPACE, SYM_FALSE_SPACE, SYM_INVALID_NOSPACE, SYM_INVALID_SPACE, SYM_RANGLE_NOSPACE,
    SYM_RANGLE_SPACE, SYM_RBRACE_NOSPACE, SYM_RBRACE_SPACE, SYM_RBRACK_NOSPACE, SYM_RBRACK_SPACE,
    SYM_RPAREN_NOSPACE, SYM_RPAREN_SPACE, SYM_TRUE_NOSPACE, SYM_TRUE_SPACE, SYM_VALID_NOSPACE,
    SYM_VALID_SPACE,
};

use crate::{DyckOutputKind, SortSeparator, TensorVmConfig, VmMode};

pub(super) const MAX_DYCK_DEPTH: usize = STACK_DEPTH * 2;

impl AluLaneState {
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

    fn flush_bool_kw(&mut self, tables: &CompiledAluTables) {
        let kw = self.bool_kw_state;
        if kw == BOOL_KW_STATE_START {
            return;
        }
        self.bool_kw_state = BOOL_KW_STATE_START;
        if self.pct_state == 1 {
            return;
        }
        match kw {
            BOOL_KW_STATE_TRUE | BOOL_KW_STATE_FALSE => {
                self.pct_state = 0;
                let raw_b = i64::from(kw == BOOL_KW_STATE_TRUE);
                let v = raw_b ^ self.unary_flag;
                if !matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    self.reset_expr(VmMode::Boolean);
                    self.acc = Base1000Value {
                        sign: raw_b,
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
                self.pct_state = 0;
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
                    let was_after_word = self.pct_state == 2;
                    self.reset_expr(VmMode::Boolean);
                    if was_after_word {
                        self.pct_state = 1;
                    }
                    return;
                }
                self.pct_state = 0;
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
                let in_active_expr = self.alu_state != ALU_IDLE || self.paren_depth > 0;
                self.reset_expr(VmMode::Boolean);
                self.pct_state = if in_active_expr { 1 } else { 2 };
            }
        }
    }

    pub(super) fn step_uop_boolean(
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
        let uop = if (uop.kind == MicroOpKind::Space && uop.arg0 >= 2)
            || (matches!(uop.kind, MicroOpKind::OpMul | MicroOpKind::OpDiv) && uop.arg0 == 2)
        {
            MicroOp {
                kind: MicroOpKind::WordChunk,
                arg0: 1,
                arg1: 0,
            }
        } else {
            uop
        };
        if uop.kind == MicroOpKind::WordChunk {
            let cls = uop.arg0 as usize;
            let nbk = bool_kw_trans[(self.bool_kw_state as usize) * num_bool_cls + cls];
            if self.pct_state == 0
                && nbk == BOOL_KW_STATE_IS
                && self.has_op == 1
                && self.alu_state == ALU_AFTER_VALUE
                && self.paren_depth == 0
                && self.err_flag == 0
            {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.push_val(self.acc);
                self.reduce_one_bool(1, tables);
                self.reduce_one_bool(1, tables);
                let final_val = self.pop_val();
                if self.err_flag == 0 && self.sp_val == 0 && self.sp_op == 0 {
                    let sym = if final_val.sign != 0 {
                        SYM_TRUE_SPACE
                    } else {
                        SYM_FALSE_SPACE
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
                    self.pct_state = 0;
                    self.alu_state = ALU_AFTER_EQ_DRAIN;
                    self.emit_queue = q;
                    self.emit_len = q_len as i32;
                    self.emit_pos = 0;
                    self.draining_emit = i32::from(q_len > 0);
                    return;
                }
                self.reset_expr(VmMode::Boolean);
                return;
            }
            self.bool_kw_state = nbk;
            return;
        }
        self.flush_bool_kw(tables);

        if self.pct_state == 1 {
            match uop.kind {
                MicroOpKind::Space
                | MicroOpKind::LParen
                | MicroOpKind::RParen
                | MicroOpKind::Nop
                | MicroOpKind::WordChunk => {
                    return;
                }
                MicroOpKind::OpEq
                | MicroOpKind::Newline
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
                    return;
                }
            }
        }

        match uop.kind {
            MicroOpKind::Space => {}
            MicroOpKind::LParen => {
                self.pct_state = 0;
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
                let was_after_word = self.pct_state == 2;
                self.pct_state = 0;
                if uop.arg0 != 1 || self.paren_depth <= 0 || self.alu_state != ALU_AFTER_VALUE {
                    self.reset_expr(VmMode::Boolean);
                    if was_after_word {
                        self.pct_state = 1;
                    }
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
                        self.pct_state = 0;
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
            MicroOpKind::Nop | MicroOpKind::WordChunk => {}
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

    fn emit_dyck_current_stack(
        &mut self,
        mut need_space: bool,
        cfg: &TensorVmConfig,
        emit: &DigitEmitTables,
    ) {
        let mut q = vec![0i64; MAX_EMIT_TOKENS];
        let mut q_len = 0usize;
        match cfg.dyck_output {
            DyckOutputKind::CompleteClosing | DyckOutputKind::CompleteClosingSpaced => {
                let spaced = cfg.dyck_output == DyckOutputKind::CompleteClosingSpaced;
                if self.unary_flag == 0 && self.sp_val > 0 {
                    for idx in (0..self.sp_val as usize).rev() {
                        let code = self.stack_ram[idx / 2][idx % 2];
                        let sym = match (code, need_space) {
                            (1, true) => SYM_RPAREN_SPACE,
                            (1, false) => SYM_RPAREN_NOSPACE,
                            (2, true) => SYM_RBRACK_SPACE,
                            (2, false) => SYM_RBRACK_NOSPACE,
                            (3, true) => SYM_RBRACE_SPACE,
                            (3, false) => SYM_RBRACE_NOSPACE,
                            (_, true) => SYM_RANGLE_SPACE,
                            (_, false) => SYM_RANGLE_NOSPACE,
                        };
                        append_emit_row(
                            &mut q,
                            &mut q_len,
                            &emit.symbols[sym * EMIT_ROW_WIDTH..(sym + 1) * EMIT_ROW_WIDTH],
                        );
                        need_space = spaced;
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
        self.bool_kw_state = BOOL_KW_STATE_START;
        self.emit_queue = q;
        self.emit_len = q_len as i32;
        self.emit_pos = 0;
        self.draining_emit = i32::from(q_len > 0);
    }

    pub(super) fn step_uop_dyck(
        &mut self,
        uop: MicroOp,
        cfg: &TensorVmConfig,
        bool_kw_trans: &[i32],
        num_bool_cls: usize,
        emit: &DigitEmitTables,
    ) {
        if uop.kind == MicroOpKind::Nop {
            return;
        }
        if (uop.kind == MicroOpKind::Space && uop.arg0 >= 2)
            || (matches!(uop.kind, MicroOpKind::OpMul | MicroOpKind::OpDiv) && uop.arg0 == 2)
        {
            if self.pct_state >= 2 {
                self.pct_state = 2;
                self.bool_kw_state = BOOL_KW_STATE_START;
            } else {
                self.reset_expr(VmMode::Dyck);
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
            return;
        }

        // Sealed `Input: <brackets>\n` stack (`pct_state == 2` waiting `"answer"` / `"Input:"`,
        // `pct_state == 3` saw `"answer "` waiting `"is"`): immune to intermediate CoT brackets!
        if self.pct_state >= 2 {
            match uop.kind {
                MicroOpKind::Nop => {}
                MicroOpKind::WordChunk => {
                    let cls = uop.arg0 as usize;
                    let nbk = bool_kw_trans[(self.bool_kw_state as usize) * num_bool_cls + cls];
                    if self.pct_state == 3 && nbk == BOOL_KW_STATE_IS {
                        self.emit_dyck_current_stack(true, cfg, emit);
                    } else if self.pct_state == 3 && nbk == 23 {
                        self.bool_kw_state = nbk;
                    } else {
                        self.pct_state = 2;
                        self.bool_kw_state = nbk;
                    }
                }
                MicroOpKind::Space => {
                    if self.pct_state == 2 && self.bool_kw_state == BOOL_KW_STATE_ANSWER {
                        self.pct_state = 3;
                    } else if self.pct_state == 3 && self.bool_kw_state == BOOL_KW_STATE_START {
                        // stay in `pct_state == 3` across extra spaces
                    } else {
                        self.pct_state = 2;
                    }
                    self.bool_kw_state = BOOL_KW_STATE_START;
                }
                MicroOpKind::Colon => {
                    if uop.arg0 == 1 && self.bool_kw_state == BOOL_KW_STATE_INPUT {
                        self.reset_expr(VmMode::Dyck);
                        self.pct_state = 1;
                    } else {
                        self.pct_state = 2;
                    }
                    self.bool_kw_state = BOOL_KW_STATE_START;
                }
                MicroOpKind::Stop => {
                    self.reset_expr(VmMode::Dyck);
                    self.bool_kw_state = BOOL_KW_STATE_START;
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
                | MicroOpKind::OpEq
                | MicroOpKind::LParen
                | MicroOpKind::RParen
                | MicroOpKind::Comma => {
                    self.pct_state = 2;
                    self.bool_kw_state = BOOL_KW_STATE_START;
                }
            }
            return;
        }

        match uop.kind {
            MicroOpKind::Nop => {}
            MicroOpKind::Space => {
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
            MicroOpKind::WordChunk => {
                let cls = uop.arg0 as usize;
                let prev_kw = if self.pct_state == 1 {
                    BOOL_KW_STATE_START
                } else {
                    self.bool_kw_state
                };
                self.reset_expr(VmMode::Dyck);
                self.bool_kw_state = bool_kw_trans[(prev_kw as usize) * num_bool_cls + cls];
            }
            MicroOpKind::Colon => {
                let was_input = uop.arg0 == 1 && self.bool_kw_state == BOOL_KW_STATE_INPUT;
                self.reset_expr(VmMode::Dyck);
                self.bool_kw_state = BOOL_KW_STATE_START;
                if was_input {
                    self.pct_state = 1;
                }
            }
            MicroOpKind::LParen => {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.has_op = 1;
                if (self.sp_val as usize) < MAX_DYCK_DEPTH {
                    let s = self.sp_val as usize;
                    self.stack_ram[s / 2][s % 2] = i64::from(uop.arg0);
                    self.sp_val += 1;
                } else {
                    self.unary_flag = 1; // overflow -> invalid
                }
            }
            MicroOpKind::RParen => {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.has_op = 1;
                if self.sp_val <= 0 {
                    self.unary_flag = 1;
                } else {
                    let top_idx = (self.sp_val - 1) as usize;
                    let top = self.stack_ram[top_idx / 2][top_idx % 2];
                    if top != i64::from(uop.arg0) {
                        self.unary_flag = 1;
                    } else {
                        self.sp_val -= 1;
                    }
                }
            }
            MicroOpKind::Newline => {
                self.bool_kw_state = BOOL_KW_STATE_START;
                if self.pct_state == 1
                    && self.has_op == 1
                    && self.unary_flag == 0
                    && (self.sp_val > 0 || cfg.dyck_output == DyckOutputKind::ValidInvalid)
                {
                    self.pct_state = 2;
                } else {
                    self.reset_expr(VmMode::Dyck);
                }
            }
            MicroOpKind::OpEq => {
                self.bool_kw_state = BOOL_KW_STATE_START;
                if self.has_op == 0 {
                    self.reset_expr(VmMode::Dyck);
                    return;
                }
                self.emit_dyck_current_stack(uop.arg0 == 0, cfg, emit);
            }
            MicroOpKind::Digits
            | MicroOpKind::Dot
            | MicroOpKind::SentencePeriod
            | MicroOpKind::OpAdd
            | MicroOpKind::OpSub
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod
            | MicroOpKind::Comma
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::Dyck);
                self.bool_kw_state = BOOL_KW_STATE_START;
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

    pub(super) fn step_uop_sort(
        &mut self,
        uop: MicroOp,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        emit: &DigitEmitTables,
    ) {
        if (uop.kind == MicroOpKind::Space && uop.arg0 >= 2)
            || (matches!(uop.kind, MicroOpKind::OpMul | MicroOpKind::OpDiv) && uop.arg0 == 2)
        {
            self.reset_expr(VmMode::SequenceSort);
            return;
        }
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
}
