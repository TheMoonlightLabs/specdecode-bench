"""Speculative decoding acceptance rate & speedup calculations."""

from __future__ import annotations

import math
from typing import List, Sequence


def softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def acceptance_prob(p_target: Sequence[float], p_draft: Sequence[float]) -> float:
    """Exact single-token speculative decoding acceptance probability: sum_v min(p_t, p_d)."""
    return sum(min(pt, pd) for pt, pd in zip(p_target, p_draft))


def expected_accepted_tokens(alpha: float, block_size: int = 8) -> float:
    """Expected tokens generated per verification step (including bonus token): (1 - a^(K+1)) / (1 - a)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if alpha >= 1.0 - 1e-9:
        return float(block_size + 1)
    if alpha <= 0.0:
        return 1.0
    return (1.0 - (alpha ** (block_size + 1))) / (1.0 - alpha)


def theoretical_speedup(alpha: float, block_size: int = 8, target_to_draft_cost: float = 10.0) -> float:
    """Expected wall-clock speedup assuming parallel verification costs 1 target step and K drafts cost K/c."""
    e_tok = expected_accepted_tokens(alpha, block_size=block_size)
    step_cost = 1.0 + (block_size / target_to_draft_cost)
    return e_tok / step_cost
