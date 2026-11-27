use super::{
    format_base1000_into_queue, signed_add_base1000, signed_div_mod_base1000, signed_mul_base1000,
    AluLaneState, Base1000Value, CompiledAluTables, ALU_AFTER_EQ_DRAIN, ALU_AFTER_VALUE,
    ALU_EXPECT_OPERAND, ALU_IDLE, ALU_IN_FRAC, ALU_IN_FRAC_DOT, ALU_IN_INT, BASE, FRAC_LIMBS,
    MAX_EMIT_TOKENS, NUM_LIMBS, OP_ADD, OP_DIV, OP_FLOORDIV, OP_LPAREN_NEG, OP_LPAREN_POS, OP_MOD,
    OP_MUL, OP_NONE, OP_SUB,
};

use crate::lexer::{
    DigitEmitTables, MicroOp, MicroOpKind, BOOL_KW_STATE_OTHER_WORD, BOOL_KW_STATE_START,
};

use crate::{TensorVmConfig, VmMode};

impl AluLaneState {
    fn reduce_one_arith(
        &mut self,
        min_prec: i32,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
    ) {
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

    pub(super) fn append_int_digits(
        &mut self,
        val: i32,
        num_digits: i32,
        tables: &CompiledAluTables,
    ) {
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

    pub(super) fn step_uop_arithmetic(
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
            self.bool_kw_state = bool_kw_trans[(self.bool_kw_state as usize) * num_bool_cls + cls];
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
}
