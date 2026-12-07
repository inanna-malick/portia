from copy import deepcopy
import unittest


class NativePhysicalChronologyTests(unittest.TestCase):
    def fixture(self, post):
        from hashlib import sha256
        from tests.mech_interp.test_operational_replay import native_capture, settled_turn
        meta = native_capture(post)
        raw = meta['operational_tape']
        raw['driver_replies'] = {}
        first = meta['oracle_decisions'][0]
        first.update(tree_id='tree', expected_mode='Ask')
        turn = first['tape']['turn']
        terminal = deepcopy(first)
        terminal_spans = deepcopy([raw['spans'][i] for i in turn])
        for i in turn:
            span = raw['spans'][i]
            span['requested_bank'] = span['requested_bank'].replace('Abstain', 'Ask')
            span['text'] = (span['text'].replace('Hold', 'Ask').replace('不明', 'Who?')
                            .replace('理由を示す。', 'RETURN evidence.'))
            span['token_ids'] = list(span['text'].encode())
        text = '<|im_start|>user\n<tool_response>Operator reply</tool_response><|im_end|>\n'
        digest = sha256(text.encode()).hexdigest()
        reply = dict(kind='ask', visible_rows=0, rows_affected=1, wire_sha256=digest)
        raw['driver_replies'][digest] = text
        ask_payload = first['tape']['payload']
        ask_stop = ask_payload['tokens'][0] + len('Who?'.encode())
        ask_payload['tokens'][1] = ask_payload['bytes'][1] = ask_stop
        first.update(generated_plan_line='RETURN evidence.')
        first['tape'].update(capture_positions={}, driver_reply=reply)

        def intern(span):
            i = len(raw['spans'])
            raw['spans'].append(span)
            return i
        def push(span, receipt=None):
            i = len(raw['prefixes'])
            raw['prefixes'].append(dict(parent=i - 1, span=span, observation=receipt))
            return i
        obs = intern(dict(kind={'ToolObservation': dict(turn_index=0, event_id='', route='ToInquirer')},
                          requested_bank='Prefill:ToolObs', resolved_bank='Base', pen='HarnessPen',
                          text=text, token_ids=list(text.encode())))
        historical_turn = settled_turn(raw, turn)
        for n in (0, 1):  # Reference step 1 ran in the driver without producing an activation row.
            for i in historical_turn:
                cloned = deepcopy(raw['spans'][i])
                cloned['kind']['AssistantCollapsedSpan']['turn_index'] = 20 + n
                push(intern(cloned))
            history = push(obs, deepcopy(reply))
        later = terminal
        later.update(reference_step=2, router_row=8, expected_mode='Abstain')
        terminal_ids = [intern(s) for s in terminal_spans]
        later['tape'].update(history=history, turn=terminal_ids, driver_reply=None, capture_positions={})
        later['tape']['router']['span'] = terminal_ids[1]
        later['tape']['payload']['span'] = terminal_ids[3]
        for i in settled_turn(raw, later['tape']['turn']):
            push(i)
        warm = deepcopy(later)
        warm.update(trajectory_id='followup', entry='warm', reference_step=0, router_row=12)
        warm['tape']['history'] = push(0)
        meta['oracle_decisions'] = [first, later, warm]
        return meta

    @staticmethod
    def verify(meta):
        from mech_interp.sql_organs.operational_replay import _verify_native_chronology, _decode_spans
        from tests.mech_interp.test_operational_replay import ByteTokenizer
        raw = meta['operational_tape']
        paths = []
        for node in raw['prefixes']:
            prior = () if node['parent'] is None else paths[node['parent']]
            paths.append(prior + ((node['span'], node.get('observation')),))
        _verify_native_chronology(raw, _decode_spans(raw['spans'], ByteTokenizer()), paths, meta['oracle_decisions'])

    def test_exact_bpe_prior_turns_allow_reinterning_and_uncaptured_driver_steps(self):
        for post in (False, True):
            with self.subTest(post=post):
                self.verify(self.fixture(post))

    def test_completed_room_cannot_gain_a_physical_tool_reply(self):
        from hashlib import sha256
        for post in (False, True):
            with self.subTest(post=post):
                meta = self.fixture(post)
                first, later, warm = meta['oracle_decisions']
                later['tape']['driver_reply'] = {'terminal': {'abstain': {
                    'payload_sha256': sha256('不明'.encode()).hexdigest()}}}
                self.verify(meta)
                prefixes = meta['operational_tape']['prefixes']
                next_room = prefixes.pop()
                first_reply = next(node for node in prefixes if node.get('observation') == first['tape']['driver_reply'])
                prefixes.append(dict(first_reply, parent=next_room['parent']))
                next_room['parent'] = len(prefixes) - 1
                prefixes.append(next_room)
                warm['tape']['history'] = len(prefixes) - 1
                with self.assertRaisesRegex(ValueError, 'physical ancestor'):
                    self.verify(meta)

    def test_deleted_history_swapped_actors_and_foreign_ancestor_cannot_replay(self):
        for post in (False, True):
            for change, error in [('empty', 'nonempty'), ('gap', 'reference step'), ('actor', 'contradicts physical'),
                                  ('digest', 'contradicts physical'), ('typed_reply', 'contradicts physical'),
                                  ('same_bytes_other_bpe', 'contradicts physical'),
                                  ('dropped', 'missing physical reply'),
                                  ('world', 'physical ancestor'), ('root', 'room entry'), ('positions', 'capture_positions')]:
                with self.subTest(post=post, change=change):
                    data = self.fixture(post)
                    raw = data['operational_tape']
                    first, later, warm = data['oracle_decisions']
                    if change == 'empty':
                        later['tape']['history'] = None
                    elif change == 'gap':
                        later['reference_step'] -= 1
                    elif change == 'actor':
                        span = raw['spans'][raw['prefixes'][3]['span']]
                        span['text'] += '!'
                        span['token_ids'] = list(span['text'].encode())
                    elif change == 'same_bytes_other_bpe':
                        plan = raw['spans'][raw['prefixes'][3]['span']]
                        head, tail = plan['text'].split('RETURN')
                        plan['token_ids'] = [*head.encode(), 256, *tail.encode()]
                    elif change == 'dropped':
                        # Link the second turn directly to its predecessor's close, skipping the actual reply.
                        raw['prefixes'][7]['parent'] = 5
                    elif change == 'digest':
                        first['tape']['driver_reply']['wire_sha256'] = '0' * 64
                    elif change == 'typed_reply':
                        first['tape']['driver_reply']['rows_affected'] += 1
                    elif change == 'world':
                        warm['world_id'] += 1
                    elif change == 'root':
                        warm['tape']['history'] = 0
                    elif change == 'positions':
                        del later['tape']['capture_positions']
                    with self.assertRaisesRegex(ValueError, error):
                        self.verify(data)


class _AtPToyTokenizer:
    _SPECIAL = {
        "<think>": 1,
        "</think>": 2,
        "Wait": 3,
        " Read": 4,
        " Write": 5,
        " Probe": 6,
        " Ask": 7,
        " Result": 8,
        " Hold": 9,
        "]": 10,
    }

    def __init__(self) -> None:
        self._vocab = dict(self._SPECIAL)
        for code in range(32, 127):
            ch = chr(code)
            if ch not in self._vocab:
                self._vocab[ch] = 16 + (code - 32)
        self._rev = {v: k for k, v in self._vocab.items()}
        self._pieces = sorted(self._SPECIAL, key=len, reverse=True)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, 16)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = next((p for p in self._pieces if text.startswith(p, i)), None)
            if matched is not None:
                out.append(self._vocab[matched])
                i += len(matched)
            else:
                out.append(self._vocab.get(text[i], 16))
                i += 1
        return out or [16]

    def decode(self, ids: list[int], **_: object) -> str:
        return "".join(self._rev.get(int(idx), "?") for idx in ids)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        from types import SimpleNamespace
        import torch

        assert return_tensors == "pt"
        ids = torch.tensor([self.encode(text, add_special_tokens=add_special_tokens)], dtype=torch.long)
        return SimpleNamespace(input_ids=ids, to=lambda _dev: SimpleNamespace(input_ids=ids))


class AtPLogitsToKeepParityTests(unittest.TestCase):
    def _build_models(self):
        from types import SimpleNamespace
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _RMS(nn.Module):
            def __init__(self, d: int, eps: float = 1e-6) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(d))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
                return ((x.float() / rms) * self.weight.float()).to(x.dtype)

        class _Attn(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.q_proj = nn.Linear(d, d, bias=False)
                self.k_proj = nn.Linear(d, d, bias=False)
                self.v_proj = nn.Linear(d, d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, t, d = x.shape
                q = self.q_proj(x).view(b, t, 2, d // 2).transpose(1, 2)
                k = self.k_proj(x).view(b, t, 2, d // 2).transpose(1, 2)
                v = self.v_proj(x).view(b, t, 2, d // 2).transpose(1, 2)
                sc = (q @ k.transpose(-2, -1)) * ((d // 2) ** -0.5)
                mask = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
                probs = torch.softmax(sc.masked_fill(mask, float("-inf")), dim=-1)
                return self.o_proj((probs @ v).transpose(1, 2).contiguous().view(b, t, d))

        class _MLP(nn.Module):
            def __init__(self, d: int, ff: int) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(d, ff, bias=False)
                self.up_proj = nn.Linear(d, ff, bias=False)
                self.down_proj = nn.Linear(ff, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _Block(nn.Module):
            def __init__(self, d: int, ff: int) -> None:
                super().__init__()
                self.input_layernorm = _RMS(d)
                self.self_attn = _Attn(d)
                self.post_attention_layernorm = _RMS(d)
                self.mlp = _MLP(d, ff)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.self_attn(self.input_layernorm(x))
                return x + self.mlp(self.post_attention_layernorm(x))

        class _FastModel(nn.Module):
            def __init__(self, n_layers: int = 4, d: int = 16, ff: int = 24, vocab: int = 128) -> None:
                super().__init__()
                torch.manual_seed(7)
                self.config = SimpleNamespace(
                    model_type="qwen3", hidden_size=d, intermediate_size=ff,
                    num_attention_heads=2, num_key_value_heads=2, head_dim=d // 2, rms_norm_eps=1e-6,
                )
                self.model = nn.Module()
                self.model.config = self.config
                self.model.embed_tokens = nn.Embedding(vocab, d)
                self.model.layers = nn.ModuleList([_Block(d, ff) for _ in range(n_layers)])
                self.model.norm = _RMS(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.lm_head_seq_lengths: list[int] = []

            def get_input_embeddings(self): return self.model.embed_tokens
            def get_output_embeddings(self): return self.lm_head

            def _run(self, input_ids, inputs_embeds, output_hidden_states: bool, logits_to_keep: int):
                h = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
                hs = [h] if output_hidden_states else None
                for blk in self.model.layers:
                    h = blk(h)
                    if hs is not None:
                        hs.append(h)
                h_n = self.model.norm(h)
                h_head = h_n[:, -int(logits_to_keep) :, :] if int(logits_to_keep) > 0 else h_n
                self.lm_head_seq_lengths.append(int(h_head.shape[1]))
                return SimpleNamespace(
                    logits=self.lm_head(h_head),
                    hidden_states=tuple(hs) if hs is not None else None,
                    cache=None,
                )

            def forward(self, input_ids=None, inputs_embeds=None, output_hidden_states=False,
                        use_cache=False, cache=None, logits_to_keep: int = 0):
                del use_cache, cache
                return self._run(input_ids, inputs_embeds, output_hidden_states, logits_to_keep)

        class _FullWrapper(nn.Module):
            def __init__(self, inner: _FastModel) -> None:
                super().__init__()
                self._inner, self.config, self.model, self.lm_head = inner, inner.config, inner.model, inner.lm_head

            def get_input_embeddings(self): return self._inner.get_input_embeddings()
            def get_output_embeddings(self): return self._inner.get_output_embeddings()

            def forward(self, input_ids=None, inputs_embeds=None, output_hidden_states=False,
                        use_cache=False, cache=None):
                del use_cache, cache
                return self._inner._run(input_ids, inputs_embeds, output_hidden_states, logits_to_keep=0)

        fast = _FastModel().eval()
        return fast, _FullWrapper(fast).eval(), _AtPToyTokenizer()

    def test_all_four_atp_sites_match_full_logits_on_final_and_interior_positions(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import torch
        from mech_interp.branch_tree_xray import (
            BranchWireSpan,
            _compute_branch_forward_and_span_atp,
            render_neuron_atp_and_multitoken_patchscopes_card,
        )
        from mech_interp.scopes.attribution_patching import _run_single_pass_with_backprop_hooks, compute_atp_star
        from mech_interp.scopes.latent_scope import LatentScorer
        from mech_interp.workbench.attribution import run_atp_and_deltanet_xray

        fast_model, full_model, tok = self._build_models()
        fast_scorer = LatentScorer(model=fast_model, tokenizer=tok)
        full_scorer = LatentScorer(model=full_model, tokenizer=tok)

        seq = torch.tensor([[17, 19, 23, 27, 31, 35, 39]], dtype=torch.long)
        for pos in (-1, 3):
            fast_model.lm_head_seq_lengths.clear()
            p_fast = _run_single_pass_with_backprop_hooks(fast_scorer, seq, 5, 4, target_pos=pos)
            self.assertEqual(fast_model.lm_head_seq_lengths, [1])
            seq_ref = seq if pos == -1 else seq[:, : pos + 1]
            fast_model.lm_head_seq_lengths.clear()
            p_full = _run_single_pass_with_backprop_hooks(full_scorer, seq_ref, 5, 4)
            self.assertEqual(fast_model.lm_head_seq_lengths, [int(seq_ref.shape[1])])
            self.assertAlmostEqual(p_fast["metric"], p_full["metric"], places=6)
            for l_i in range(fast_scorer.n_layers):
                torch.testing.assert_close(p_fast["attn_grad"][l_i], p_full["attn_grad"][l_i], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(p_fast["mlp_grad"][l_i], p_full["mlp_grad"][l_i], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(p_fast["act_grad"][l_i], p_full["act_grad"][l_i], rtol=1e-5, atol=1e-6)

        fast_model.lm_head_seq_lengths.clear()
        rep_fast = compute_atp_star(fast_scorer, "abcdefghij", "klmnopqrst", t_flow=4, t_flinch=5, cand_a_id=5, cand_b_id=4)
        self.assertTrue(all(n == 1 for n in fast_model.lm_head_seq_lengths))
        rep_full = compute_atp_star(full_scorer, "abcdefghij", "klmnopqrst", t_flow=4, t_flinch=5, cand_a_id=5, cand_b_id=4)
        self.assertAlmostEqual(rep_fast.metric_diff, rep_full.metric_diff, places=6)
        self.assertAlmostEqual(rep_fast.total_summed_atp_star, rep_full.total_summed_atp_star, places=6)

        p3 = [18, 21, 24, 27, 30, 33]
        p4 = [18, 21, 24, 36, 39, 42, 45]
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            (tmp_p / "wb_fast").mkdir()
            (tmp_p / "wb_full").mkdir()
            for t3_pos, t4_pos in ((-1, -1), (2, 4)):
                fast_model.lm_head_seq_lengths.clear()
                wb_fast = run_atp_and_deltanet_xray(
                    fast_model, tok, p3, p4, tmp_p / "wb_fast", turn3_pos=t3_pos, turn4_pos=t4_pos
                )
                self.assertTrue(all(n == 1 for n in fast_model.lm_head_seq_lengths))
                wb_full = run_atp_and_deltanet_xray(
                    full_model, tok, p3, p4, tmp_p / "wb_full", turn3_pos=t3_pos, turn4_pos=t4_pos
                )
                self.assertAlmostEqual(wb_fast["turn3_write_minus_read"], wb_full["turn3_write_minus_read"], places=6)
                self.assertAlmostEqual(wb_fast["turn4_write_minus_read"], wb_full["turn4_write_minus_read"], places=6)
                for a, b in zip(wb_fast["atp_attn_by_layer"], wb_full["atp_attn_by_layer"]):
                    self.assertAlmostEqual(a, b, places=6)
                for a, b in zip(wb_fast["atp_mlp_by_layer"], wb_full["atp_mlp_by_layer"]):
                    self.assertAlmostEqual(a, b, places=6)

            spans_p = [
                BranchWireSpan("Base", "Base", "abc", "user_prompt", tuple(tok.encode("abc"))),
                BranchWireSpan("OrientTrunk", "OrientTrunk", "def", "plan", tuple(tok.encode("def"))),
            ]
            spans_f = [
                BranchWireSpan("Base", "Base", "abc", "user_prompt", tuple(tok.encode("abc"))),
                BranchWireSpan("OrientTrunk", "OrientTrunk", "xyz", "read_obs", tuple(tok.encode("xyz"))),
            ]
            fast_model.lm_head_seq_lengths.clear()
            ov_fast = _compute_branch_forward_and_span_atp(fast_model, tok, spans_f, 5, 4, None)
            self.assertTrue(all(n == 1 for n in fast_model.lm_head_seq_lengths))
            ov_full = _compute_branch_forward_and_span_atp(full_model, tok, spans_f, 5, 4, None)
            self.assertIsNone(ov_fast.get("span_atp_error"))
            self.assertGreater(sum(ov_fast["span_attribution"].values()), 0.99)
            self.assertAlmostEqual(ov_fast["final_layer_margin"], ov_full["final_layer_margin"], places=6)
            for key in ov_fast["span_attribution"]:
                self.assertAlmostEqual(ov_fast["span_attribution"][key], ov_full["span_attribution"][key], places=6)

            pm = {
                "tree_id": "t0", "episode_index": 0, "pass_node_id": 1, "fail_node_id": 2,
                "pos_mode": "Write", "neg_mode": "Read", "cartridge_header": "Stock",
            }
            c2_fast = render_neuron_atp_and_multitoken_patchscopes_card(
                fast_model, tok, pm, "abcdef", "abcxyz", 5, 4, None, tmp_p / "c2_fast.png",
                pass_spans=spans_p, fail_spans=spans_f,
            )
            c2_full = render_neuron_atp_and_multitoken_patchscopes_card(
                full_model, tok, pm, "abcdef", "abcxyz", 5, 4, None, tmp_p / "c2_full.png",
                pass_spans=spans_p, fail_spans=spans_f,
            )
            self.assertAlmostEqual(c2_fast["pass_margin"], c2_full["pass_margin"], places=6)
            self.assertAlmostEqual(c2_fast["fail_margin"], c2_full["fail_margin"], places=6)
            self.assertEqual(len(c2_fast["top_atp_neurons"]), len(c2_full["top_atp_neurons"]))
            for nf, nr in zip(c2_fast["top_atp_neurons"], c2_full["top_atp_neurons"]):
                self.assertEqual(nf["neuron"], nr["neuron"])
                self.assertAlmostEqual(nf["atp_star"], nr["atp_star"], places=6)

