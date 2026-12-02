"""Disjoint multi-turn Fit and Guard histories for the miniature staged publication."""
from __future__ import annotations


ROLE = "ExoRole:implementer"
PAYLOAD = "ExoPayload:read"


def capture_spec(checkpoint_sha256: str) -> dict:
    def make(target, step, fold, pivot, neutral_cursor=None):
        tag = 65 if fold == "fit" else 66
        # A completed prior turn, a new model message, and its recorded thinking prefix.
        spans = [{"bank": "Base", "token_ids": [200000, 200004, tag, 200010, 200001,
                                                200004, 61, 200010, 200000, 200004, 55, 200010,
                                                200001, 200008]}]
        if neutral_cursor is not None:
            # The ISA conserves a partition on a designated neutral carrier.
            # Sample the actual prefix of this episode before its repo-specific
            # tokens, at each of the two shared tml_v0 opening-token cursors.
            spans = [{"bank": "Base", "token_ids": spans[0]["token_ids"][:neutral_cursor + 1]}]
        elif pivot == "background":
            spans.append({"bank": "Base", "token_ids": [90, 91, 92]})
        elif target == ROLE:
            spans.append({"bank": ROLE, "token_ids": [42, 51]})
        elif target == PAYLOAD:
            spans.extend([{"bank": ROLE, "token_ids": [42, 51]},
                          {"bank": "OrientTrunk", "token_ids": [200010, 200001]},
                          {"bank": PAYLOAD, "token_ids": [200050]}])
        else:
            spans.append({"bank": "Base", "token_ids": [42, 51]})
        suffix = f"-neutral-{neutral_cursor}" if neutral_cursor is not None else ""
        return {"id": f"{fold}-{pivot}{suffix}", "repo": f"acme/{fold}-repo", "episode": f"{fold}-{tag}",
                "fold": fold, "pivot": pivot, "spans": spans,
                "preferred_token_id": 60 if target == PAYLOAD else 125,
                "competitor_token_id": 125 if target == PAYLOAD else 60}

    stages = []
    for target, step, pivot in [("VocabIsa", 0, "cot_end_handoff"), (ROLE, 10, "cot_end_handoff"),
                                (ROLE, 34, "cot_end_handoff"),
                                (PAYLOAD, 47, "code_fence_hinge"), ("VocabIsa", 47, "cot_end_handoff")]:
        samples = []
        for fold in ("fit", "guard"):
            samples.append(make(target, step, fold, pivot))
            neutral_cursors = (0, 1) if target == "VocabIsa" else (None,)
            samples.extend(make(target, step, fold, "background", cursor) for cursor in neutral_cursors)
        stages.append({"target": target, "visit_step": step,
                       "requires": [ROLE] if target == PAYLOAD else [], "histories": samples})
    return {"checkpoint_sha256": checkpoint_sha256, "stages": stages}
