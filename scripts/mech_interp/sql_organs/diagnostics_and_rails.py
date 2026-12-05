"""Held-out Result and Abstain payload-shadow diagnostics on recorded operational prefixes."""
from __future__ import annotations

import torch

from mech_interp import CartridgeBankMounter

from .operational_replay import replay_tape


@torch.no_grad()
def measure_payload_shadow(model, tokenizer, manifest, fork, abstain, *, tapes):
    """Measure stock and mounted logits on the identical held-out native prefixes."""
    wanted = {}
    for tape in tapes:
        if not tape.decision['warranted'] or tape.world_id % 2 != 1:
            continue
        mode = tape.decision['expected_mode']
        if mode == 'Result' and tape.decision['tape'].get('result_fork') is not None:
            if tape.ids[tape.cursor('result_fork')] != fork['promote_token_id']:
                continue
            key = mode, tape.decision['entry']
        elif mode == 'Abstain' and tape.decision['language'] == 'en':
            key = mode, str(tape.ids[tape.body_start])
        else:
            continue
        # Shortest physical example per class, reproducible across worker completion order.
        if key not in wanted or (len(tape.ids), tape.fixture) < (len(wanted[key].ids), wanted[key].fixture):
            wanted[key] = tape
    if ('Result', 'cold') not in wanted or ('Result', 'warm') not in wanted or not any(mode == 'Abstain' for mode, _ in wanted):
        raise ValueError('payload shadow needs a cold and inherited Result and an English Abstain in guard worlds')
    measured = {}
    sources = {}
    for arm, candidate in [('stock', {'banks': {}}), ('candidate', manifest)]:
        with CartridgeBankMounter(model, candidate) as mounter:
            for (mode, entry), tape in wanted.items():
                if mode == 'Result':
                    # The anchor names the selector itself. Stop before consuming its teacher token.
                    stop = tape.cursor('result_fork')
                    spec = fork
                    if tuple(tape.ids[tape.body_start:stop]) != tuple(fork['return_prefix_token_ids']):
                        raise ValueError(f'{tape.fixture}: Result fork differs from frozen RETURN token prefix')
                else:
                    stop, spec = tape.body_start, abstain
                logits = replay_tape(model, mounter, candidate, tape, stop=stop).logits[0, -1].float()
                gold = spec['promote_token_id'] if mode == 'Result' else tape.ids[stop]
                margin = (logits[gold] - logits[spec['suppress_token_ids']].max()).item()
                measured[arm, mode, entry] = margin
                sources[mode + '/' + entry] = dict(trajectory=tape.fixture, world=tape.world_id, stop=stop,
                                                    starter_id=gold, starter=tokenizer.decode([gold]))
    margins = {entry: dict(base=measured['stock', mode, entry], cartridge=measured['candidate', mode, entry])
               for mode, entry in wanted if mode == 'Abstain'}
    cold = measured['stock', 'Result', 'cold']
    warm = measured['stock', 'Result', 'warm']
    patched = measured['candidate', 'Result', 'warm']
    return dict(fork_token_offset=fork['fork_token_offset'], cold_base=cold, warm_base=warm,
                warm_cartridge=patched, warm_lift=patched - warm, sources=sources,
                abstain_pos0_margins={arm: min(m[arm] for m in margins.values()) for arm in ('base', 'cartridge')},
                abstain_margins_by_starter=margins,
                probe='guard-world captured prefixes, incrementally switched requested banks')
