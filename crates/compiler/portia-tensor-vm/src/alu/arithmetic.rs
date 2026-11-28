use super::{
    base1000_to_rat_pair, format_base1000_into_queue, rat_to_base1000, reduce_rat_pair,
    signed_add_base1000, signed_div_mod_base1000, signed_mul_base1000, AluLaneState, Base1000Value,
    CompiledAluTables, ALU_AFTER_EQ_DRAIN, ALU_AFTER_VALUE, ALU_EXPECT_OPERAND, ALU_IDLE,
    ALU_IN_FRAC, ALU_IN_FRAC_DOT, ALU_IN_INT, BASE, FRAC_LIMBS, MAX_EMIT_TOKENS, NUM_LIMBS, OP_ADD,
    OP_DIV, OP_FLOORDIV, OP_LPAREN_NEG, OP_LPAREN_POS, OP_MOD, OP_MUL, OP_NONE, OP_SUB,
    RAT_MAX_DEN, RAT_MAX_NUM,
};

use crate::lexer::{
    DigitEmitTables, MicroOp, MicroOpKind, BOOL_KW_STATE_OTHER_WORD, BOOL_KW_STATE_START,
    NUM_BOOL_KW_STATES,
};

use crate::{DivisionMode, TensorVmConfig, VmMode};

const MAX_DFA_KW_STATE: i32 = (NUM_BOOL_KW_STATES as i32) - 1;
const BOOL_KW_AFTER_WORD_SPACE: i32 = 29;
const BOOL_KW_AFTER_WORD_SPACE_MINUS: i32 = 30;
const BOOL_KW_POISON_CLAUSE: i32 = 31;
const BOOL_KW_POISON_DOT: i32 = 32;
const BOOL_KW_PENDING_XMUL_WORD: i32 = 33;
const BOOL_KW_PENDING_XMUL_SPACE: i32 = 34;
const BOOL_KW_UNIT_W1: i32 = 35;
const BOOL_KW_UNIT_S4: i32 = 42;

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
        let (rhs, [r_rn, r_rd]) = self.pop_val_with_rat();
        let (lhs, [l_rn, l_rd]) = self.pop_val_with_rat();
        let (mut res, ovf) = match op {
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

        let rat_inputs_ok = l_rd > 0
            && r_rd > 0
            && l_rn.abs() <= RAT_MAX_NUM
            && r_rn.abs() <= RAT_MAX_NUM
            && l_rd <= RAT_MAX_DEN
            && r_rd <= RAT_MAX_DEN;
        let use_rat_op = matches!(op, OP_ADD | OP_SUB | OP_MUL)
            || (op == OP_DIV && cfg.division_mode == DivisionMode::ExactDecimal);

        let out_rat = if ovf {
            [0, 0]
        } else if use_rat_op && rat_inputs_ok {
            let (raw_n, raw_d, valid) = match op {
                OP_ADD => (l_rn * r_rd + r_rn * l_rd, l_rd * r_rd, true),
                OP_SUB => (l_rn * r_rd - r_rn * l_rd, l_rd * r_rd, true),
                OP_MUL => (l_rn * r_rn, l_rd * r_rd, true),
                OP_DIV => {
                    if r_rn == 0 {
                        (0, 0, false)
                    } else {
                        let sgn = if r_rn < 0 { -1 } else { 1 };
                        (l_rn * r_rd * sgn, l_rd * r_rn.abs(), true)
                    }
                }
                _ => (0, 0, false),
            };
            let (rn, rd) = reduce_rat_pair(raw_n, raw_d, valid);
            if rd > 0 {
                res = rat_to_base1000(rn, rd);
            }
            [rn, rd]
        } else {
            let (rn, rd) = base1000_to_rat_pair(res);
            [rn, rd]
        };

        if ovf {
            self.err_flag = 1;
        }
        self.push_val_with_rat(res, out_rat);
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
            let (rn, rd) = base1000_to_rat_pair(self.acc);
            self.acc_rat = [rn, rd];
            self.unary_flag = 1;
            self.grp_state = 0;
            self.lead_int_digits = 0;
            self.alu_state = ALU_AFTER_VALUE;
        }
    }

    fn commit_implicit_mul(&mut self, cfg: &TensorVmConfig, tables: &CompiledAluTables) {
        self.push_val_with_rat(self.acc, self.acc_rat);
        self.reduce_one_arith(2, cfg, tables);
        self.reduce_one_arith(2, cfg, tables);
        self.push_op(OP_MUL);
        self.has_op = 1;
        self.unary_flag = 1;
        self.prev_was_slash = 0;
        self.alu_state = ALU_EXPECT_OPERAND;
    }

    fn scale_acc_percent(&mut self) {
        let mut shifted = [0i64; NUM_LIMBS];
        for (k, dst) in shifted.iter_mut().enumerate() {
            let hi = if k + 1 < NUM_LIMBS {
                self.acc.limbs[k + 1]
            } else {
                0
            };
            *dst = (hi % 100) * 10 + (self.acc.limbs[k] / 100);
        }
        let mut res = Base1000Value {
            sign: self.acc.sign,
            limbs: shifted,
        }
        .normalized_zero_sign();
        let [rn, rd] = self.acc_rat;
        let rat_ok = rd > 0 && rn.abs() <= RAT_MAX_NUM && rd <= RAT_MAX_DEN / 100;
        self.acc_rat = if rat_ok {
            let (orn, ord) = reduce_rat_pair(rn, rd * 100, true);
            if ord > 0 {
                res = rat_to_base1000(orn, ord);
                [orn, ord]
            } else {
                let (brn, brd) = base1000_to_rat_pair(res);
                [brn, brd]
            }
        } else {
            let (brn, brd) = base1000_to_rat_pair(res);
            [brn, brd]
        };
        self.acc = res;
    }

    pub(super) fn step_uop_arithmetic(
        &mut self,
        raw_uop: MicroOp,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        bool_kw_trans: &[i32],
        num_bool_cls: usize,
        emit: &DigitEmitTables,
    ) {
        if raw_uop.kind == MicroOpKind::Nop {
            return;
        }

        // 1. Resolve cross-token UTF-8 `[..., 0xC3]` + `[0x97 | 0xB7]` (`'×'` / `'÷'`) split.
        let prev_c3 = self.c3_latch != 0;
        self.c3_latch = 0;
        let mut uop = raw_uop;
        if matches!(uop.kind, MicroOpKind::OpMul | MicroOpKind::OpDiv) && uop.arg0 == 2 {
            if prev_c3 {
                uop.arg0 = 0;
            } else {
                uop = MicroOp {
                    kind: MicroOpKind::WordChunk,
                    arg0: 1,
                    arg1: 0,
                };
            }
        } else if prev_c3 {
            if self.bool_kw_state < BOOL_KW_POISON_CLAUSE {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
            }
            self.reset_expr(VmMode::Arithmetic);
        }

        // 2. Clause-level poison (`2x + 3 * 4 = 20`, `3,5 * 2 + 4 = 11`): ignore until clause end.
        if self.bool_kw_state == BOOL_KW_POISON_DOT {
            if matches!(
                uop.kind,
                MicroOpKind::Space
                    | MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
                    | MicroOpKind::OpEq
                    | MicroOpKind::Stop
            ) && !(uop.kind == MicroOpKind::Space && uop.arg0 == 2)
            {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                if uop.kind == MicroOpKind::Space && uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return;
            }
            self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
        }
        if self.bool_kw_state == BOOL_KW_POISON_CLAUSE {
            if uop.kind == MicroOpKind::Dot {
                self.bool_kw_state = BOOL_KW_POISON_DOT;
            } else if matches!(
                uop.kind,
                MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
                    | MicroOpKind::OpEq
                    | MicroOpKind::Stop
            ) {
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
            self.reset_expr(VmMode::Arithmetic);
            return;
        }

        // 2b. Adjacent `<number>%`: disambiguate compact binary modulo (`12%5`) vs postfix `* 0.01` (`80 * 25% = 20`)
        //     while poisoning ambiguous additive percentage (`100 + 20% = `, `20% + 100 = `) and `25% of ...`.
        if self.pct_state != 0 {
            let ps = self.pct_state;
            if ps == 1
                && (uop.kind == MicroOpKind::Digits
                    || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1))
            {
                self.pct_state = 0;
                self.push_val_with_rat(self.acc, self.acc_rat);
                self.reduce_one_arith(2, cfg, tables);
                self.reduce_one_arith(2, cfg, tables);
                self.push_op(OP_MOD);
                self.has_op = 1;
                self.unary_flag = 1;
                self.prev_was_slash = 0;
                self.alu_state = ALU_EXPECT_OPERAND;
            } else {
                if ps == 1 {
                    if matches!(
                        uop.kind,
                        MicroOpKind::Newline
                            | MicroOpKind::SentencePeriod
                            | MicroOpKind::Dot
                            | MicroOpKind::Colon
                            | MicroOpKind::Comma
                            | MicroOpKind::Stop
                    ) || (uop.kind == MicroOpKind::LParen && uop.arg0 != 1)
                    {
                        self.pct_state = 0;
                    } else if cfg.division_mode != DivisionMode::ExactDecimal {
                        self.bool_kw_state = if uop.kind == MicroOpKind::OpEq {
                            BOOL_KW_STATE_START
                        } else {
                            BOOL_KW_POISON_CLAUSE
                        };
                        self.reset_expr(VmMode::Arithmetic);
                        return;
                    } else {
                        self.scale_acc_percent();
                        self.pct_state = 2;
                    }
                }
                if self.pct_state == 2 {
                    let top_op = self.peek_op();
                    let top_is_add_sub = matches!(top_op, OP_ADD | OP_SUB);
                    match uop.kind {
                        MicroOpKind::Space => {
                            self.prev_was_slash = 0;
                            if uop.arg0 == 3 {
                                self.c3_latch = 1;
                            }
                            return;
                        }
                        MicroOpKind::OpMul | MicroOpKind::OpDiv | MicroOpKind::OpFloorDiv => {
                            self.pct_state = 0;
                        }
                        MicroOpKind::RParen
                            if uop.arg0 == 1
                                && self.paren_depth > 0
                                && self.alu_state == ALU_AFTER_VALUE =>
                        {
                            if top_is_add_sub {
                                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                                self.reset_expr(VmMode::Arithmetic);
                                return;
                            }
                            let still_bare_pct =
                                matches!(top_op, OP_LPAREN_POS | OP_LPAREN_NEG);
                            self.pct_state = if still_bare_pct { 2 } else { 0 };
                        }
                        MicroOpKind::OpEq => {
                            if top_is_add_sub {
                                self.bool_kw_state = BOOL_KW_STATE_START;
                                self.reset_expr(VmMode::Arithmetic);
                                return;
                            }
                            self.pct_state = 0;
                        }
                        MicroOpKind::OpAdd
                        | MicroOpKind::OpSub
                        | MicroOpKind::OpMod
                        | MicroOpKind::WordChunk => {
                            self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                            self.reset_expr(VmMode::Arithmetic);
                            return;
                        }
                        MicroOpKind::Nop
                        | MicroOpKind::Newline
                        | MicroOpKind::Digits
                        | MicroOpKind::Dot
                        | MicroOpKind::SentencePeriod
                        | MicroOpKind::LParen
                        | MicroOpKind::RParen
                        | MicroOpKind::Comma
                        | MicroOpKind::Colon
                        | MicroOpKind::Stop => {
                            self.pct_state = 0;
                        }
                    }
                }
            }
        }

        // 3. Post-value infix `'x'` (`"6 x 7077300 + 67 ="`) & unit words (`"$1616598 / 40 hours ="`),
        //    plus identifier continuity (`x1`, `utf-8`, `v1.2`) and `<ident> <op>` algebraic equation guard.
        if self.bool_kw_state == BOOL_KW_PENDING_XMUL_WORD {
            let is_cur = uop.kind == MicroOpKind::Space && uop.arg0 == 2;
            if uop.kind == MicroOpKind::Space && !is_cur {
                self.bool_kw_state = BOOL_KW_PENDING_XMUL_SPACE;
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return;
            }
            if is_cur || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1) {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.commit_implicit_mul(cfg, tables);
            } else if uop.kind == MicroOpKind::WordChunk && uop.arg1 >= 1 {
                // Glued alphabetic continuation onto `'x'` (`"x" + "tra"` -> `"xtra"` unit word, BPE-homomorphic!).
                self.bool_kw_state = BOOL_KW_UNIT_W1;
                return;
            } else if matches!(
                uop.kind,
                MicroOpKind::WordChunk | MicroOpKind::Digits | MicroOpKind::Dot
            ) {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                self.reset_expr(VmMode::Arithmetic);
                return;
            } else if matches!(
                uop.kind,
                MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
                    | MicroOpKind::OpEq
                    | MicroOpKind::Stop
            ) {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                return;
            } else {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
        } else if self.bool_kw_state == BOOL_KW_PENDING_XMUL_SPACE {
            if uop.kind == MicroOpKind::Space {
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return;
            }
            if matches!(
                uop.kind,
                MicroOpKind::Digits | MicroOpKind::Dot | MicroOpKind::OpSub
            ) || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1)
            {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.commit_implicit_mul(cfg, tables);
            } else if matches!(
                uop.kind,
                MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
                    | MicroOpKind::OpEq
                    | MicroOpKind::Stop
            ) {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                return;
            } else {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
        } else if (BOOL_KW_UNIT_W1..=BOOL_KW_UNIT_S4).contains(&self.bool_kw_state) {
            let bk = self.bool_kw_state;
            let is_cur = uop.kind == MicroOpKind::Space && uop.arg0 == 2;
            if (bk & 1) == 1 {
                // Odd `25, 27, 29, 31` (`UNIT_Wk`, inside word `k` before trailing space;
                // inline `-` / `/` handles compound rate units like `"six-packs"` and `"days/week"`):
                if (uop.kind == MicroOpKind::WordChunk && uop.arg1 >= 1)
                    || matches!(uop.kind, MicroOpKind::OpSub | MicroOpKind::OpDiv)
                {
                    return;
                }
                if (uop.kind == MicroOpKind::WordChunk && uop.arg1 == 0)
                    || uop.kind == MicroOpKind::Digits
                {
                    self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                if uop.kind == MicroOpKind::Space && !is_cur {
                    self.bool_kw_state = bk + 1;
                    if uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                    return;
                }
                if matches!(
                    uop.kind,
                    MicroOpKind::OpAdd
                        | MicroOpKind::OpMul
                        | MicroOpKind::OpDiv
                        | MicroOpKind::OpFloorDiv
                        | MicroOpKind::OpEq
                ) || (uop.kind == MicroOpKind::RParen && uop.arg0 == 1)
                {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                } else {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                    self.reset_expr(VmMode::Arithmetic);
                    if !(is_cur || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1)) {
                        return;
                    }
                }
            } else {
                // Even `26, 28, 30, 32` (`UNIT_Sk`, after word `k` + space):
                if uop.kind == MicroOpKind::Space && !is_cur {
                    if uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                    return;
                }
                if uop.kind == MicroOpKind::WordChunk {
                    if uop.arg1 == 1 {
                        self.bool_kw_state = BOOL_KW_PENDING_XMUL_WORD;
                        return;
                    }
                    if uop.arg1 == 2 && bk < BOOL_KW_UNIT_S4 {
                        self.bool_kw_state = bk + 1;
                        return;
                    }
                    let cls = uop.arg0 as usize;
                    self.bool_kw_state = bool_kw_trans[cls];
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                if matches!(
                    uop.kind,
                    MicroOpKind::OpAdd
                        | MicroOpKind::OpSub
                        | MicroOpKind::OpMul
                        | MicroOpKind::OpDiv
                        | MicroOpKind::OpFloorDiv
                        | MicroOpKind::OpEq
                ) || (uop.kind == MicroOpKind::RParen && uop.arg0 == 1)
                {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                } else if matches!(uop.kind, MicroOpKind::Digits | MicroOpKind::Dot)
                    || is_cur
                    || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1)
                {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                    self.reset_expr(VmMode::Arithmetic);
                } else {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
            }
        }

        if uop.kind == MicroOpKind::WordChunk {
            if self.bool_kw_state == BOOL_KW_STATE_START && self.alu_state == ALU_AFTER_VALUE {
                if uop.arg1 == 1 {
                    self.bool_kw_state = BOOL_KW_PENDING_XMUL_WORD;
                    return;
                }
                if uop.arg1 == 2 {
                    self.bool_kw_state = BOOL_KW_UNIT_W1;
                    return;
                }
            }
            let cls = uop.arg0 as usize;
            let base_st = if (0..=MAX_DFA_KW_STATE).contains(&self.bool_kw_state) {
                self.bool_kw_state as usize
            } else {
                0
            };
            self.bool_kw_state = bool_kw_trans[base_st * num_bool_cls + cls];
            self.reset_expr(VmMode::Arithmetic);
            return;
        }
        if (1..=MAX_DFA_KW_STATE).contains(&self.bool_kw_state) {
            if matches!(
                uop.kind,
                MicroOpKind::Digits | MicroOpKind::Dot | MicroOpKind::OpSub
            ) || (uop.kind == MicroOpKind::Space && uop.arg0 == 2)
            {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
            if uop.kind == MicroOpKind::Space {
                self.bool_kw_state = BOOL_KW_AFTER_WORD_SPACE;
                self.reset_expr(VmMode::Arithmetic);
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return;
            }
            if matches!(
                uop.kind,
                MicroOpKind::OpAdd
                    | MicroOpKind::OpMul
                    | MicroOpKind::OpDiv
                    | MicroOpKind::OpFloorDiv
                    | MicroOpKind::OpMod
            ) {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
            self.bool_kw_state = BOOL_KW_STATE_START;
            self.reset_expr(VmMode::Arithmetic);
        } else if self.bool_kw_state == BOOL_KW_AFTER_WORD_SPACE {
            if uop.kind == MicroOpKind::Space {
                if uop.arg0 == 2 {
                    self.bool_kw_state = BOOL_KW_STATE_START;
                } else if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return;
            }
            if uop.kind == MicroOpKind::OpSub {
                self.bool_kw_state = BOOL_KW_AFTER_WORD_SPACE_MINUS;
            } else if matches!(
                uop.kind,
                MicroOpKind::OpAdd
                    | MicroOpKind::OpMul
                    | MicroOpKind::OpDiv
                    | MicroOpKind::OpFloorDiv
                    | MicroOpKind::OpMod
            ) {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return;
            } else {
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
        } else if self.bool_kw_state == BOOL_KW_AFTER_WORD_SPACE_MINUS {
            if uop.kind == MicroOpKind::Space && uop.arg0 != 2 {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return;
            }
            self.bool_kw_state = BOOL_KW_STATE_START;
        }

        // 4. Two-token `"/"` + `"/"` -> `OP_FLOORDIV` upgrade.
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

        // 5. `.0`-safe sentence-period disambiguation (`"Step 1. "` vs `"12.5"`).
        if self.alu_state == ALU_IN_FRAC_DOT && uop.kind != MicroOpKind::Digits {
            self.reset_expr(VmMode::Arithmetic);
            if uop.kind == MicroOpKind::Space && uop.arg0 == 3 {
                self.c3_latch = 1;
            }
            if matches!(
                uop.kind,
                MicroOpKind::Space
                    | MicroOpKind::Newline
                    | MicroOpKind::SentencePeriod
                    | MicroOpKind::Colon
            ) && !(uop.kind == MicroOpKind::Space && uop.arg0 == 2)
            {
                return;
            }
        }

        // 6. Thousands-grouped integer (`1,234,567`) vs prose comma (`"In 2024, "`) vs decimal comma (`"3,5"`).
        if self.alu_state == ALU_IN_INT && self.grp_state != 0 {
            let gs = self.grp_state;
            if gs == 5 {
                if matches!(
                    uop.kind,
                    MicroOpKind::Space
                        | MicroOpKind::Newline
                        | MicroOpKind::SentencePeriod
                        | MicroOpKind::Colon
                        | MicroOpKind::OpEq
                        | MicroOpKind::Stop
                ) && !(uop.kind == MicroOpKind::Space && uop.arg0 == 2)
                {
                    self.reset_expr(VmMode::Arithmetic);
                    if uop.kind == MicroOpKind::Space && uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                } else {
                    self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                    self.reset_expr(VmMode::Arithmetic);
                }
                return;
            }
            if (1..=3).contains(&gs) {
                if uop.kind == MicroOpKind::Digits {
                    let d = uop.arg1.clamp(1, 4);
                    if d <= 4 - gs {
                        self.grp_state = gs + d;
                    } else {
                        self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                        self.reset_expr(VmMode::Arithmetic);
                        return;
                    }
                } else if gs == 1
                    && matches!(
                        uop.kind,
                        MicroOpKind::Space
                            | MicroOpKind::Newline
                            | MicroOpKind::SentencePeriod
                            | MicroOpKind::Colon
                    )
                    && !(uop.kind == MicroOpKind::Space && uop.arg0 == 2)
                {
                    self.reset_expr(VmMode::Arithmetic);
                    if uop.kind == MicroOpKind::Space && uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                    return;
                } else if matches!(
                    uop.kind,
                    MicroOpKind::Newline
                        | MicroOpKind::SentencePeriod
                        | MicroOpKind::Colon
                        | MicroOpKind::OpEq
                        | MicroOpKind::Stop
                ) {
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                } else {
                    self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
            } else if gs == 4 {
                if uop.kind == MicroOpKind::Comma {
                    self.grp_state = 1;
                    return;
                }
                if uop.kind == MicroOpKind::Digits {
                    self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                    self.reset_expr(VmMode::Arithmetic);
                    return;
                }
                self.grp_state = 0;
                self.lead_int_digits = 0;
            }
        }

        // 6b. Compact implicit parenthesis multiplication (`4(9913180) + 22 =`).
        if uop.kind == MicroOpKind::LParen
            && uop.arg0 == 1
            && matches!(self.alu_state, ALU_IN_INT | ALU_IN_FRAC)
        {
            self.finish_active_number();
            self.commit_implicit_mul(cfg, tables);
        }

        match uop.kind {
            MicroOpKind::Nop | MicroOpKind::WordChunk => {}
            MicroOpKind::Space => {
                if uop.arg0 == 2 {
                    // Currency (`$`, `€`, `£`, `¥`): finishes active number (`50$`), no-op before operand (`$50`, `-$50`).
                    self.finish_active_number();
                } else {
                    self.finish_active_number();
                    if uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                }
            }
            MicroOpKind::Comma => {
                if self.alu_state == ALU_IN_INT {
                    if (1..=3).contains(&self.lead_int_digits) && !self.acc.is_zero() {
                        self.grp_state = 1;
                    } else {
                        self.grp_state = 5;
                    }
                } else {
                    self.reset_expr(VmMode::Arithmetic);
                }
            }
            MicroOpKind::Newline
            | MicroOpKind::SentencePeriod
            | MicroOpKind::Colon
            | MicroOpKind::Stop => {
                self.reset_expr(VmMode::Arithmetic);
            }
            MicroOpKind::Digits => match self.alu_state {
                ALU_IDLE | ALU_EXPECT_OPERAND => {
                    self.acc = Base1000Value::ZERO;
                    self.acc_rat = [0, 1];
                    self.frac_digits = 0;
                    self.grp_state = 0;
                    self.lead_int_digits = uop.arg1.clamp(1, 4);
                    self.alu_state = ALU_IN_INT;
                    self.append_int_digits(uop.arg0, uop.arg1, tables);
                }
                ALU_IN_INT => {
                    if self.grp_state == 0 {
                        self.lead_int_digits = (self.lead_int_digits + uop.arg1.clamp(1, 4)).min(4);
                    }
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
                    self.reset_expr(VmMode::Arithmetic);
                    self.lead_int_digits = uop.arg1.clamp(1, 4);
                    self.alu_state = ALU_IN_INT;
                    self.append_int_digits(uop.arg0, uop.arg1, tables);
                }
            },
            MicroOpKind::Dot => match self.alu_state {
                ALU_IDLE | ALU_EXPECT_OPERAND => {
                    self.acc = Base1000Value::ZERO;
                    self.acc_rat = [0, 1];
                    self.frac_digits = 0;
                    self.grp_state = 0;
                    self.lead_int_digits = 0;
                    self.alu_state = ALU_IN_FRAC_DOT;
                }
                ALU_IN_INT => {
                    self.frac_digits = 0;
                    self.grp_state = 0;
                    self.lead_int_digits = 0;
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
                self.push_val_with_rat(self.acc, self.acc_rat);
                self.reduce_one_arith(1, cfg, tables);
                self.reduce_one_arith(1, cfg, tables);
                let lp = self.pop_op();
                let (mut inner, [mut irn, ird]) = self.pop_val_with_rat();
                if lp == OP_LPAREN_NEG {
                    inner.sign = -inner.sign;
                    inner = inner.normalized_zero_sign();
                    if irn != 0 {
                        irn = -irn;
                    }
                }
                self.acc = inner;
                self.acc_rat = [irn, ird];
                self.paren_depth -= 1;
                self.alu_state = ALU_AFTER_VALUE;
            }
            MicroOpKind::OpAdd
            | MicroOpKind::OpSub
            | MicroOpKind::OpMul
            | MicroOpKind::OpDiv
            | MicroOpKind::OpFloorDiv
            | MicroOpKind::OpMod => {
                if uop.kind == MicroOpKind::OpMod
                    && matches!(self.alu_state, ALU_IN_INT | ALU_IN_FRAC)
                {
                    self.finish_active_number();
                    self.pct_state = 1;
                    return;
                }
                self.finish_active_number();
                if matches!(self.alu_state, ALU_IDLE | ALU_EXPECT_OPERAND) {
                    if uop.kind == MicroOpKind::OpSub {
                        self.unary_flag = -self.unary_flag;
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
                self.push_val_with_rat(self.acc, self.acc_rat);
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
                    self.push_val_with_rat(self.acc, self.acc_rat);
                    self.reduce_one_arith(1, cfg, tables);
                    self.reduce_one_arith(1, cfg, tables);
                    let (final_val, _) = self.pop_val_with_rat();
                    if self.err_flag == 0 && self.sp_val == 0 && self.sp_op == 0 {
                        let mut q = vec![0i64; MAX_EMIT_TOKENS];
                        let mut q_len = 0usize;
                        let need_space = uop.arg0 == 0;
                        format_base1000_into_queue(final_val, need_space, emit, &mut q, &mut q_len);
                        let (frn, frd) = base1000_to_rat_pair(final_val);
                        self.acc = final_val;
                        self.acc_rat = [frn, frd];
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
