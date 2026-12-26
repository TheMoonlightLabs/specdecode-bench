"""Unit tests for specdecode_bench (DraftPort arXiv:2612.39087v1)."""

import random
import unittest

from specdecode_bench.linalg import apply_affine, fit_ridge_affine
from specdecode_bench.runner import run_draftport_benchmark
from specdecode_bench.specdecode import acceptance_prob, expected_accepted_tokens, theoretical_speedup


class TestSpecDecodeBench(unittest.TestCase):
    def test_exact_affine_recovery(self) -> None:
        rng = random.Random(7)
        w_true = [[1.5, -0.5], [0.25, 2.0]]
        b_true = [0.7, -1.2]
        x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(40)]
        y = apply_affine(x, w_true, b_true)
        w_hat, b_hat = fit_ridge_affine(x, y, ridge=1e-9)
        for i in range(2):
            self.assertAlmostEqual(b_hat[i], b_true[i], places=5)
            for j in range(2):
                self.assertAlmostEqual(w_hat[i][j], w_true[i][j], places=5)

    def test_acceptance_and_speedup_bounds(self) -> None:
        self.assertAlmostEqual(acceptance_prob([0.5, 0.5], [0.5, 0.5]), 1.0, places=9)
        self.assertAlmostEqual(expected_accepted_tokens(1.0, block_size=8), 9.0, places=6)
        self.assertGreater(theoretical_speedup(0.85, block_size=8, target_to_draft_cost=10.0), 2.5)

    def test_draftport_beats_unaligned_and_is_deterministic(self) -> None:
        r1 = run_draftport_benchmark(calib_sizes=(128,), hidden_dim=12, vocab_size=16, eval_samples=32, seeds=2)
        r2 = run_draftport_benchmark(calib_sizes=(128,), hidden_dim=12, vocab_size=16, eval_samples=32, seeds=2)
        self.assertEqual(r1["provenance_sha256"], r2["provenance_sha256"])
        by_m = {r["method"]: r["mean_alpha"] for r in r1["records"]}
        self.assertGreater(by_m["draftport_affine"], by_m["unaligned_direct"] + 0.2)


if __name__ == "__main__":
    unittest.main()
