"""CLI benchmark runner for DraftPort (arXiv:2612.39087v1) cross-model drafter transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from typing import Any, Dict, List, Sequence

from .linalg import apply_affine, fit_ridge_affine
from .specdecode import acceptance_prob, expected_accepted_tokens, softmax, theoretical_speedup


def _project_logits(hidden: Sequence[float], lm_head: Sequence[Sequence[float]]) -> List[float]:
    return [sum(h * w for h, w in zip(hidden, col)) for col in lm_head]


def run_draftport_benchmark(
    calib_sizes: Sequence[int] = (32, 128, 512),
    hidden_dim: int = 24,
    vocab_size: int = 32,
    block_size: int = 8,
    eval_samples: int = 128,
    seeds: int = 6,
    base_seed: int = 202639,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []

    for n_cal in calib_sizes:
        method_alphas: Dict[str, List[float]] = {
            "unaligned_direct": [],
            "draftport_affine": [],
            "oracle_native": [],
        }

        for s in range(seeds):
            rng = random.Random(base_seed + n_cal * 100 + s)
            # True cross-model hidden-state transform: h_src = h_tgt @ A_true + b_true + noise
            scale = 1.0 / (hidden_dim ** 0.5)
            a_true = [[rng.gauss(0.0, scale) for _ in range(hidden_dim)] for _ in range(hidden_dim)]
            b_true = [rng.gauss(0.0, 0.5) for _ in range(hidden_dim)]
            # Shared semantic LM head in source drafter space (vocab_size x hidden_dim)
            lm_head = [[rng.gauss(0.0, 0.8) for _ in range(hidden_dim)] for _ in range(vocab_size)]

            def gen_pair(noise_std: float = 0.08):
                h_tgt = [rng.gauss(0.0, 1.0) for _ in range(hidden_dim)]
                h_src_clean = [
                    b_true[j] + sum(h_tgt[i] * a_true[i][j] for i in range(hidden_dim))
                    for j in range(hidden_dim)
                ]
                h_src_noisy = [x + rng.gauss(0.0, noise_std) for x in h_src_clean]
                return h_tgt, h_src_clean, h_src_noisy

            cal_x, cal_y = [], []
            for _ in range(n_cal):
                ht, _, hs_noisy = gen_pair()
                cal_x.append(ht)
                cal_y.append(hs_noisy)

            w_hat, b_hat = fit_ridge_affine(cal_x, cal_y, ridge=1e-1)

            eval_x, eval_y_clean = [], []
            for _ in range(eval_samples):
                ht, hs_clean, _ = gen_pair()
                eval_x.append(ht)
                eval_y_clean.append(hs_clean)

            mapped = apply_affine(eval_x, w_hat, b_hat)

            a_un, a_dp, a_or = [], [], []
            for ht, hs_clean, hs_map in zip(eval_x, eval_y_clean, mapped):
                p_tgt = softmax(_project_logits(hs_clean, lm_head))
                p_un = softmax(_project_logits(ht, lm_head))
                p_dp = softmax(_project_logits(hs_map, lm_head))
                # Oracle native drafter has small irreducible capacity gap (noise_std=0.08)
                hs_oracle = [x + rng.gauss(0.0, 0.08) for x in hs_clean]
                p_or = softmax(_project_logits(hs_oracle, lm_head))

                a_un.append(acceptance_prob(p_tgt, p_un))
                a_dp.append(acceptance_prob(p_tgt, p_dp))
                a_or.append(acceptance_prob(p_tgt, p_or))

            method_alphas["unaligned_direct"].append(sum(a_un) / len(a_un))
            method_alphas["draftport_affine"].append(sum(a_dp) / len(a_dp))
            method_alphas["oracle_native"].append(sum(a_or) / len(a_or))

        for method, vals in method_alphas.items():
            mean_alpha = sum(vals) / len(vals)
            e_tok = expected_accepted_tokens(mean_alpha, block_size=block_size)
            spd = theoretical_speedup(mean_alpha, block_size=block_size, target_to_draft_cost=10.0)
            records.append({
                "calib_size": n_cal,
                "method": method,
                "mean_alpha": round(mean_alpha, 4),
                "expected_tokens_per_step": round(e_tok, 3),
                "theoretical_speedup_x": round(spd, 3),
                "seeds": seeds,
            })

    elapsed_s = round(time.perf_counter() - t0, 3)
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": "0.1.0",
        "reference": {
            "id": "arXiv:2612.39087v1",
            "title": "Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding (DraftPort)",
        },
        "config": {
            "calib_sizes": list(calib_sizes),
            "hidden_dim": hidden_dim,
            "vocab_size": vocab_size,
            "block_size": block_size,
            "eval_samples": eval_samples,
            "seeds": seeds,
            "base_seed": base_seed,
        },
        "elapsed_s": elapsed_s,
        "provenance_sha256": hashlib.sha256(canonical).hexdigest(),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DraftPort cross-model speculative decoding benchmark.")
    parser.add_argument("--out", default="results/draftport_results.json")
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    res = run_draftport_benchmark(seeds=args.seeds)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, separators=(",", ":"))
    print(f"Wrote {args.out} (sha256={res['provenance_sha256'][:16]}..., elapsed={res['elapsed_s']}s)")
    for r in res["records"]:
        print(f"  N={r['calib_size']:>3} | {r['method']:<18} | alpha={r['mean_alpha']:.4f} | E[tok]={r['expected_tokens_per_step']:.2f} | speedup={r['theoretical_speedup_x']:.2f}x")


if __name__ == "__main__":
    main()
