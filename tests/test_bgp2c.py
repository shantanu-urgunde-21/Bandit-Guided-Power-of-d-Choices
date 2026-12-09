"""Verification tests for BG-P2C, multiplicative UCB, and multi-seed evaluator."""

from __future__ import annotations

import math
import unittest

import numpy as np

from sim import (
    BGP2C,
    OracleWeightedP2C,
    PeakEWMAP2C,
    RegimeShift,
    ServiceRateEstimator,
    run_simulation,
)
from sim.experiments import PolicySpec, evaluate_policies


class TestBGP2C(unittest.TestCase):
    def test_multiplicative_ucb_scale_invariance(self) -> None:
        samples = [
            (0, 0.4),
            (1, 2.0),
            (0, 0.5),
            (2, 1.0),
            (1, 2.5),
            (0, 0.3),
        ]
        for window_size, discount in ((None, 0.99), (4, 1.0)):
            est_1 = ServiceRateEstimator(
                3, discount=discount, ucb_c=0.25, n_floor=0.5, window_size=window_size
            )
            est_100 = ServiceRateEstimator(
                3, discount=discount, ucb_c=0.25, n_floor=0.5, window_size=window_size
            )
            for srv, st in samples:
                est_1.update(srv, 0, st, st)
                est_100.update(srv, 0, 100.0 * st, 100.0 * st)

            mu_1, sc_1 = est_1.estimates(use_ucb=True)
            mu_100, sc_100 = est_100.estimates(use_ucb=True)
            for k in range(3):
                self.assertAlmostEqual(mu_100[k], 0.01 * mu_1[k], places=11)
                self.assertAlmostEqual(sc_100[k], 0.01 * sc_1[k], places=11)

        # Verify n_floor keeps discounted UCB finite after 5,000 updates on another arm.
        est_decay = ServiceRateEstimator(2, discount=0.99, ucb_c=0.25, n_floor=0.5)
        est_decay.update(0, 0, 1.0, 1.0)
        for _ in range(5_000):
            est_decay.update(1, 0, 1.0, 1.0)
        mu_hat, scores = est_decay.estimates(use_ucb=True)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in mu_hat))
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in scores))

    def test_bgp2c_static_skew_regime_a_and_b(self) -> None:
        rates = np.array([0.2] * 3 + [1.0] * 7)
        lam = 0.8 * float(np.sum(rates))  # 6.08

        res_oracle = run_simulation(
            OracleWeightedP2C(), 10, 25_000, lam, rates, seed=5, warmup_jobs=5_000
        )
        res_pewma = run_simulation(
            PeakEWMAP2C(), 10, 25_000, lam, rates, seed=5, warmup_jobs=5_000
        )

        for regime in ("A", "B"):
            for pol in (BGP2C(discount=0.995), BGP2C(window_size=500)):
                res = run_simulation(
                    pol,
                    10,
                    25_000,
                    lam,
                    rates,
                    seed=5,
                    regime=regime,
                    warmup_jobs=5_000,
                )
                self.assertLess(res.p99_sojourn, 0.60 * res_pewma.p99_sojourn)
                self.assertLess(res.p99_sojourn, 1.50 * res_oracle.p99_sojourn)

    def test_bgp2c_nonstationary_degradation_and_recovery(self) -> None:
        initial = np.ones(10, dtype=np.float64)
        shifts = [
            RegimeShift(time=1000.0, rates=np.array([0.2] * 3 + [1.0] * 7)),
            RegimeShift(time=2500.0, rates=np.ones(10, dtype=np.float64)),
        ]

        res_pewma = run_simulation(
            PeakEWMAP2C(),
            10,
            30_000,
            6.0,
            initial,
            seed=3,
            regime_shifts=shifts,
            warmup_jobs=2_000,
        )
        res_d = run_simulation(
            BGP2C(discount=0.995),
            10,
            30_000,
            6.0,
            initial,
            seed=3,
            regime_shifts=shifts,
            warmup_jobs=2_000,
        )
        res_sw = run_simulation(
            BGP2C(window_size=500),
            10,
            30_000,
            6.0,
            initial,
            seed=3,
            regime_shifts=shifts,
            warmup_jobs=2_000,
        )

        self.assertLess(res_d.p99_sojourn, 0.75 * res_pewma.p99_sojourn)
        self.assertLess(res_sw.p99_sojourn, 0.75 * res_pewma.p99_sojourn)

        tail = res_sw.assigned_servers[res_sw.arrival_times > 3500.0]
        rec_share = float(np.mean(tail < 3))
        self.assertGreaterEqual(rec_share, 0.24)
        self.assertLessEqual(rec_share, 0.36)

    def test_experiments_evaluator_and_recovery_metric(self) -> None:
        initial = np.ones(4, dtype=np.float64)
        shifts = [
            RegimeShift(time=200.0, rates=np.array([0.2, 1.0, 1.0, 1.0])),
            RegimeShift(time=500.0, rates=np.ones(4, dtype=np.float64)),
        ]
        summaries = evaluate_policies(
            specs=[
                PolicySpec("Oracle", OracleWeightedP2C(), "A"),
                PolicySpec("BG-P2C", BGP2C(window_size=200), "A"),
            ],
            n_servers=4,
            n_jobs=3_000,
            arrival_rate=2.4,
            initial_rates=initial,
            n_seeds=2,
            regime_shifts=shifts,
            warmup_jobs=200,
            recovery_cfg=(500.0, (0,), 0.18, 100),
            workers=1,
        )

        self.assertEqual(len(summaries), 2)
        oracle_sum, bg_sum = summaries
        self.assertAlmostEqual(oracle_sum.queue_regret.mean, 0.0, places=12)
        self.assertIsNotNone(oracle_sum.recovery_time)
        self.assertIsNotNone(bg_sum.recovery_time)
        assert oracle_sum.recovery_time is not None and bg_sum.recovery_time is not None
        self.assertTrue(math.isfinite(oracle_sum.recovery_time.mean))
        self.assertGreaterEqual(oracle_sum.recovery_time.mean, 0.0)
        self.assertTrue(math.isfinite(bg_sum.recovery_time.mean))
        self.assertGreaterEqual(bg_sum.recovery_time.mean, 0.0)


if __name__ == "__main__":
    unittest.main()
