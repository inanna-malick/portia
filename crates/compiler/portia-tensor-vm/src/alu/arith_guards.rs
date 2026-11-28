use super::{
    AluLaneState, CompiledAluTables, ALU_AFTER_VALUE, ALU_EXPECT_OPERAND, ALU_IN_FRAC, ALU_IN_INT,
    BOOL_KW_AFTER_DRAIN_PUNCT, BOOL_KW_JUST_LEFT_DRAIN, OP_ADD, OP_DIV, OP_FLOORDIV,
    OP_LPAREN_NEG, OP_LPAREN_POS, OP_MOD, OP_MUL, OP_NONE, OP_SUB,
};

use crate::lexer::{
    MicroOp, MicroOpKind, BOOL_KW_STATE_OTHER_WORD, BOOL_KW_STATE_START, NUM_BOOL_KW_STATES,
};

use crate::{DivisionMode, TensorVmConfig, VmMode};

const MAX_DFA_KW_STATE: i32 = (NUM_BOOL_KW_STATES as i32) - 1;
const BOOL_KW_AFTER_WORD_SPACE: i32 = 29;
const BOOL_KW_AFTER_WORD_SPACE_MINUS: i32 = 30;
pub(super) const BOOL_KW_POISON_CLAUSE: i32 = 31;
const BOOL_KW_POISON_DOT: i32 = 32;
const BOOL_KW_PENDING_XMUL_WORD: i32 = 33;
const BOOL_KW_PENDING_XMUL_SPACE: i32 = 34;
const BOOL_KW_UNIT_W1: i32 = 35;
const BOOL_KW_UNIT_S6: i32 = 46;
const BOOL_KW_PCT_W1: i32 = 48;
const BOOL_KW_PCT_S1: i32 = 49;
const BOOL_KW_PCT_W2: i32 = 50;
const BOOL_KW_PCT_S2: i32 = 51;
const BOOL_KW_PCT_NUM: i32 = 52;
const BOOL_KW_PCT_NUM_COMMA: i32 = 53;
const BOOL_KW_PCT_AFTER_NUM_SPACE: i32 = 54;
const BOOL_KW_PCT_POST_WORDS: i32 = 55;
const BOOL_KW_GLUED_UNIT_CH1: i32 = 58;

impl AluLaneState {
    /// Run UTF-8 split resolution, post-drain punctuation guard, clause-poison & `%` prose guards,
    /// infix `'x'`, and inline/glued/slashed unit-noun pre-guards.
    ///
    /// Returns `Some(uop)` if execution should continue to core shunting-yard dispatch, or `None` if consumed.
    pub(super) fn step_arith_pre_guards(
        &mut self,
        raw_uop: MicroOp,
        cfg: &TensorVmConfig,
        tables: &CompiledAluTables,
        bool_kw_trans: &[i32],
        num_bool_cls: usize,
    ) -> Option<MicroOp> {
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

        // 1b. Post-drain `.` / `,` guard (`27.50`, `144000,000` blocked while `27.\n` and `. Next` allowed).
        if self.bool_kw_state == BOOL_KW_AFTER_DRAIN_PUNCT {
            self.bool_kw_state = BOOL_KW_STATE_START;
        } else if self.bool_kw_state == BOOL_KW_JUST_LEFT_DRAIN {
            self.bool_kw_state = BOOL_KW_STATE_START;
            if matches!(uop.kind, MicroOpKind::Dot | MicroOpKind::Comma) {
                self.bool_kw_state = BOOL_KW_AFTER_DRAIN_PUNCT;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
        }

        // 2. Clause-level poison (`2x + 3 * 4 = 20`, `3,5 * 2 + 4 = 11`): ignore until clause end.
        let is_end_delim = matches!(
            uop.kind,
            MicroOpKind::Newline
                | MicroOpKind::SentencePeriod
                | MicroOpKind::Colon
                | MicroOpKind::OpEq
                | MicroOpKind::Stop
        );
        if self.bool_kw_state == BOOL_KW_POISON_DOT {
            if (uop.kind == MicroOpKind::Space && uop.arg0 != 2) || is_end_delim {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                if uop.kind == MicroOpKind::Space && uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return None;
            }
            self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
        }
        if self.bool_kw_state == BOOL_KW_POISON_CLAUSE {
            if matches!(uop.kind, MicroOpKind::Dot | MicroOpKind::Comma) {
                self.bool_kw_state = BOOL_KW_POISON_DOT;
            } else if is_end_delim {
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
            self.reset_expr(VmMode::Arithmetic);
            return None;
        }

        // 2a. `<number>% <prose>` clause guard (`48..=55`): blocks `"25% of 80 + 10 ="` while
        //     allowing downstream clauses (`"40% of 809341 castles is 0.4 x 809341 ="`).
        if (BOOL_KW_PCT_W1..=BOOL_KW_PCT_POST_WORDS).contains(&self.bool_kw_state) {
            let pbk = self.bool_kw_state;
            let is_cur = uop.kind == MicroOpKind::Space && uop.arg0 == 2;
            let sp_plain = uop.kind == MicroOpKind::Space && !is_cur;
            if is_end_delim {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
            if uop.kind == MicroOpKind::Comma {
                self.bool_kw_state = if pbk == BOOL_KW_PCT_NUM {
                    BOOL_KW_PCT_NUM_COMMA
                } else {
                    BOOL_KW_POISON_DOT
                };
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
            let mut fallthrough_post_words = false;
            match pbk {
                BOOL_KW_PCT_W1 | BOOL_KW_PCT_W2 => {
                    self.bool_kw_state = if matches!(
                        uop.kind,
                        MicroOpKind::WordChunk | MicroOpKind::OpSub | MicroOpKind::OpDiv
                    ) {
                        pbk
                    } else if sp_plain {
                        pbk + 1
                    } else if matches!(uop.kind, MicroOpKind::Digits | MicroOpKind::Dot) || is_cur {
                        BOOL_KW_PCT_NUM
                    } else {
                        BOOL_KW_POISON_CLAUSE
                    };
                }
                BOOL_KW_PCT_S1 | BOOL_KW_PCT_S2 => {
                    self.bool_kw_state = if uop.kind == MicroOpKind::Space {
                        pbk
                    } else if matches!(uop.kind, MicroOpKind::Digits | MicroOpKind::Dot) {
                        BOOL_KW_PCT_NUM
                    } else if uop.kind == MicroOpKind::WordChunk {
                        if pbk == BOOL_KW_PCT_S1 {
                            BOOL_KW_PCT_W2
                        } else {
                            BOOL_KW_STATE_OTHER_WORD
                        }
                    } else {
                        BOOL_KW_POISON_CLAUSE
                    };
                }
                BOOL_KW_PCT_NUM => {
                    self.bool_kw_state =
                        if matches!(uop.kind, MicroOpKind::Digits | MicroOpKind::Dot) || is_cur {
                            BOOL_KW_PCT_NUM
                        } else if sp_plain {
                            BOOL_KW_PCT_AFTER_NUM_SPACE
                        } else if uop.kind == MicroOpKind::WordChunk {
                            BOOL_KW_PCT_POST_WORDS
                        } else {
                            BOOL_KW_POISON_CLAUSE
                        };
                }
                BOOL_KW_PCT_NUM_COMMA => {
                    self.bool_kw_state = if uop.kind == MicroOpKind::Digits {
                        BOOL_KW_PCT_NUM
                    } else if sp_plain {
                        BOOL_KW_STATE_START
                    } else {
                        BOOL_KW_POISON_CLAUSE
                    };
                }
                BOOL_KW_PCT_AFTER_NUM_SPACE => {
                    self.bool_kw_state = if sp_plain {
                        BOOL_KW_PCT_AFTER_NUM_SPACE
                    } else if uop.kind == MicroOpKind::WordChunk {
                        BOOL_KW_PCT_POST_WORDS
                    } else {
                        BOOL_KW_POISON_CLAUSE
                    };
                }
                _ => {
                    if uop.kind == MicroOpKind::WordChunk || sp_plain {
                        self.bool_kw_state = BOOL_KW_PCT_POST_WORDS;
                    } else if matches!(uop.kind, MicroOpKind::Digits | MicroOpKind::Dot)
                        || is_cur
                        || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1)
                    {
                        self.bool_kw_state = BOOL_KW_STATE_START;
                        fallthrough_post_words = true;
                    } else {
                        self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                    }
                }
            }
            self.reset_expr(VmMode::Arithmetic);
            if sp_plain && uop.arg0 == 3 {
                self.c3_latch = 1;
            }
            if !fallthrough_post_words {
                return None;
            }
        }

        // 2b. Adjacent `<number>%`: disambiguate compact binary modulo (`12%5`) vs postfix `* 0.01` (`80 * 25% = 20`)
        //     while poisoning ambiguous additive percentage (`100 + 20% = `, `20% + 100 = `) and `25% of 80 + 10 =`.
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
                    } else if cfg.division_mode != DivisionMode::ExactDecimal
                        || (self.peek_op() == OP_MUL
                            && self.acc.sign == 1
                            && self.acc.limbs[0] == 0
                            && self.acc.limbs[1] == 0
                            && self.acc.limbs[3..].iter().all(|&x| x == 0)
                            && (self.acc.limbs[2] == 100
                                || (self.sp_val > 0 && {
                                    let tr = &self.stack_ram[(self.sp_val - 1) as usize];
                                    tr[0] == 1
                                        && tr[1] == 0
                                        && tr[2] == 0
                                        && tr[4..11].iter().all(|&x| x == 0)
                                        && (1..=19).contains(&tr[3])
                                        && tr[3] * self.acc.limbs[2] < 100
                                })))
                    {
                        self.bool_kw_state = if uop.kind == MicroOpKind::OpEq {
                            BOOL_KW_STATE_START
                        } else {
                            BOOL_KW_POISON_CLAUSE
                        };
                        self.reset_expr(VmMode::Arithmetic);
                        return None;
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
                            return None;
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
                                return None;
                            }
                            let still_bare_pct =
                                matches!(top_op, OP_LPAREN_POS | OP_LPAREN_NEG);
                            self.pct_state = if still_bare_pct { 2 } else { 0 };
                        }
                        MicroOpKind::OpEq => {
                            if top_is_add_sub {
                                self.bool_kw_state = BOOL_KW_STATE_START;
                                self.reset_expr(VmMode::Arithmetic);
                                return None;
                            }
                            self.pct_state = 0;
                        }
                        MicroOpKind::WordChunk => {
                            if !top_is_add_sub && uop.arg1 == 1 {
                                self.pct_state = 0;
                                self.bool_kw_state = BOOL_KW_PENDING_XMUL_WORD;
                                return None;
                            }
                            if matches!(top_op, OP_MUL | OP_DIV | OP_FLOORDIV) && uop.arg1 >= 2 {
                                self.pct_state = 0;
                                self.bool_kw_state = BOOL_KW_UNIT_W1;
                                return None;
                            }
                            self.bool_kw_state = if top_op == OP_NONE {
                                BOOL_KW_PCT_W1
                            } else {
                                BOOL_KW_POISON_CLAUSE
                            };
                            self.reset_expr(VmMode::Arithmetic);
                            return None;
                        }
                        MicroOpKind::OpAdd | MicroOpKind::OpSub | MicroOpKind::OpMod => {
                            self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                            self.reset_expr(VmMode::Arithmetic);
                            return None;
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

        if self.bool_kw_state == BOOL_KW_GLUED_UNIT_CH1 {
            if uop.kind == MicroOpKind::WordChunk && uop.arg1 >= 1 {
                self.bool_kw_state = BOOL_KW_UNIT_W1;
                return None;
            }
            self.bool_kw_state = if is_end_delim {
                BOOL_KW_STATE_START
            } else if matches!(uop.kind, MicroOpKind::Dot | MicroOpKind::Comma) {
                BOOL_KW_POISON_DOT
            } else {
                BOOL_KW_POISON_CLAUSE
            };
            self.reset_expr(VmMode::Arithmetic);
            return None;
        }

        // 3. Post-value infix `'x'` (`"6 x 7077300 + 67 ="`) & unit words (`"$1616598 / 40 hours ="`),
        //    plus glued/slashed units (`"82701ft"`, `"$1575034/car"`) and `<ident> <op>` equation guard.
        if self.bool_kw_state == BOOL_KW_PENDING_XMUL_WORD {
            let is_cur = uop.kind == MicroOpKind::Space && uop.arg0 == 2;
            if uop.kind == MicroOpKind::Space && !is_cur {
                self.bool_kw_state = BOOL_KW_PENDING_XMUL_SPACE;
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return None;
            }
            if is_cur || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1) {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.commit_implicit_mul(cfg, tables);
            } else if uop.kind == MicroOpKind::WordChunk && uop.arg1 >= 1 {
                self.bool_kw_state = BOOL_KW_UNIT_W1;
                return None;
            } else if matches!(
                uop.kind,
                MicroOpKind::WordChunk | MicroOpKind::Digits | MicroOpKind::Dot
            ) {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            } else if is_end_delim {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            } else {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
        } else if self.bool_kw_state == BOOL_KW_PENDING_XMUL_SPACE {
            if uop.kind == MicroOpKind::Space {
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return None;
            }
            if matches!(
                uop.kind,
                MicroOpKind::Digits | MicroOpKind::Dot | MicroOpKind::OpSub
            ) || (uop.kind == MicroOpKind::LParen && uop.arg0 == 1)
            {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.commit_implicit_mul(cfg, tables);
            } else if is_end_delim {
                self.bool_kw_state = BOOL_KW_STATE_START;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            } else {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
        } else if (BOOL_KW_UNIT_W1..=BOOL_KW_UNIT_S6).contains(&self.bool_kw_state) {
            let bk = self.bool_kw_state;
            let is_cur = uop.kind == MicroOpKind::Space && uop.arg0 == 2;
            if (bk & 1) == 1 {
                if (uop.kind == MicroOpKind::WordChunk && uop.arg1 >= 1)
                    || matches!(uop.kind, MicroOpKind::OpSub | MicroOpKind::OpDiv)
                {
                    return None;
                }
                if (uop.kind == MicroOpKind::WordChunk && uop.arg1 == 0)
                    || uop.kind == MicroOpKind::Digits
                {
                    self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                    self.reset_expr(VmMode::Arithmetic);
                    return None;
                }
                if uop.kind == MicroOpKind::Space && !is_cur {
                    self.bool_kw_state = bk + 1;
                    if uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                    return None;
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
                        return None;
                    }
                }
            } else {
                if uop.kind == MicroOpKind::Space && !is_cur {
                    if uop.arg0 == 3 {
                        self.c3_latch = 1;
                    }
                    return None;
                }
                if uop.kind == MicroOpKind::WordChunk {
                    if uop.arg1 == 1 {
                        self.bool_kw_state = BOOL_KW_PENDING_XMUL_WORD;
                        return None;
                    }
                    if uop.arg1 >= 2 && bk < BOOL_KW_UNIT_S6 {
                        self.bool_kw_state = bk + 1;
                        return None;
                    }
                    let cls = uop.arg0 as usize;
                    self.bool_kw_state = bool_kw_trans[cls];
                    self.reset_expr(VmMode::Arithmetic);
                    return None;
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
                    return None;
                }
            }
        }

        if uop.kind == MicroOpKind::WordChunk {
            if self.bool_kw_state == BOOL_KW_STATE_START {
                if self.alu_state == ALU_AFTER_VALUE {
                    if uop.arg1 == 1 {
                        self.bool_kw_state = BOOL_KW_PENDING_XMUL_WORD;
                        return None;
                    }
                    if uop.arg1 >= 2 {
                        self.bool_kw_state = BOOL_KW_UNIT_W1;
                        return None;
                    }
                } else if matches!(self.alu_state, ALU_IN_INT | ALU_IN_FRAC)
                    && matches!(self.grp_state, 0 | 4)
                    && uop.arg1 >= 2
                {
                    self.finish_active_number();
                    self.bool_kw_state = if uop.arg1 == 2 {
                        BOOL_KW_UNIT_W1
                    } else {
                        BOOL_KW_GLUED_UNIT_CH1
                    };
                    return None;
                } else if self.alu_state == ALU_EXPECT_OPERAND
                    && self.unary_flag == 1
                    && self.prev_was_slash > 0
                    && self.err_flag == 0
                    && self.sp_val > 0
                    && self.sp_op > 0
                    && self.peek_op() == OP_DIV
                    && uop.arg1 >= 2
                {
                    let prev_hop = self.prev_was_slash - 1;
                    let _ = self.pop_op();
                    let (v, r) = self.pop_val_with_rat();
                    self.acc = v;
                    self.acc_rat = r;
                    self.has_op = prev_hop;
                    self.prev_was_slash = 0;
                    self.alu_state = ALU_AFTER_VALUE;
                    self.bool_kw_state = if uop.arg1 == 2 {
                        BOOL_KW_UNIT_W1
                    } else {
                        BOOL_KW_GLUED_UNIT_CH1
                    };
                    return None;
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
            return None;
        }
        if (1..=MAX_DFA_KW_STATE).contains(&self.bool_kw_state) {
            if matches!(
                uop.kind,
                MicroOpKind::Digits | MicroOpKind::Dot | MicroOpKind::OpSub
            ) || (uop.kind == MicroOpKind::Space && uop.arg0 == 2)
            {
                self.bool_kw_state = BOOL_KW_STATE_OTHER_WORD;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
            if uop.kind == MicroOpKind::Space {
                self.bool_kw_state = BOOL_KW_AFTER_WORD_SPACE;
                self.reset_expr(VmMode::Arithmetic);
                if uop.arg0 == 3 {
                    self.c3_latch = 1;
                }
                return None;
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
                return None;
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
                return None;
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
                return None;
            } else {
                self.bool_kw_state = BOOL_KW_STATE_START;
            }
        } else if self.bool_kw_state == BOOL_KW_AFTER_WORD_SPACE_MINUS {
            if uop.kind == MicroOpKind::Space && uop.arg0 != 2 {
                self.bool_kw_state = BOOL_KW_POISON_CLAUSE;
                self.reset_expr(VmMode::Arithmetic);
                return None;
            }
            self.bool_kw_state = BOOL_KW_STATE_START;
        }

        Some(uop)
    }
}
