"""Verification tests for Week 2 baselines and diagnostic reproductions."""

from __future__ import annotations

import unittest

import numpy as np

from sim import (
    ChoudhuryWeightedRandom,
    OracleWeightedP2C,
    PeakEWMAP2C,
    PureBandit,
    RegimeShift,
    UniformP2C,
    run_simulation,
)
from sim.policies import _waterfill_probs


class TestBaselines(unittest.TestCase):
    def test_waterfilling_kkt_analytical(self) -> None:
        p1 = _waterfill_probs([4.0, 1.0], arrival_rate=2.0, gamma=0.0)
        self.assertAlmostEqual(p1[0], 1.0, places=9)
        self.assertAlmostEqual(p1[1], 0.0, places=9)

        p2 = _waterfill_probs([4.0, 1.0], arrival_rate=4.0, gamma=0.0)
        self.assertAlmostEqual(p2[0], 5.0 / 6.0, places=9)
        self.assertAlmostEqual(p2[1], 1.0 / 6.0, places=9)

        p3 = _waterfill_probs([2.0, 1.0], arrival_rate=4.0, gamma=0.0)
        self.assertAlmostEqual(p3[0], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(p3[1], 1.0 / 3.0, places=9)

    def test_choudhury_learns_skew_regime_a_and_b(self) -> None:
        rates = np.array([0.2] * 3 + [1.0] * 7)
        lam = 0.8 * float(np.sum(rates))  # 6.08

        res_oracle = run_simulation(
            OracleWeightedP2C(), 10, 25_000, lam, rates, seed=7, warmup_jobs=5_000
        )

        for regime in ("A", "B"):
            policy = ChoudhuryWeightedRandom()
            res = run_simulation(
                policy,
                10,
                25_000,
                lam,
                rates,
                seed=7,
                regime=regime,
                warmup_jobs=5_000,
            )
            est = policy.estimated_rates
            slow_mean = float(np.mean(est[:3]))
            fast_mean = float(np.mean(est[3:]))
            self.assertGreaterEqual(slow_mean, 0.12)
            self.assertLessEqual(slow_mean, 0.30)
            self.assertGreaterEqual(fast_mean, 0.85)
            self.assertLessEqual(fast_mean, 1.15)

            post_assigned = res.assigned_servers[5_000:]
            slow_share = float(np.mean(post_assigned < 3))
            self.assertLess(slow_share, 0.12)
            self.assertLess(res.mean_sojourn, 6.60)
            self.assertLess(res_oracle.mean_sojourn, res.mean_sojourn)

    def test_peak_ewma_p2c_static_skew_and_recovery(self) -> None:
        rates = np.array([0.2] * 3 + [1.0] * 7)
        lam = 0.8 * float(np.sum(rates))  # 6.08

        res_u = run_simulation(UniformP2C(), 10, 25_000, lam, rates, seed=11, warmup_jobs=5_000)
        res_p = run_simulation(PeakEWMAP2C(), 10, 25_000, lam, rates, seed=11, warmup_jobs=5_000)
        res_o = run_simulation(OracleWeightedP2C(), 10, 25_000, lam, rates, seed=11, warmup_jobs=5_000)

        self.assertLess(res_p.mean_sojourn, res_u.mean_sojourn)
        self.assertLess(res_p.p95_sojourn, 0.60 * res_u.p95_sojourn)
        self.assertLess(res_p.p99_sojourn, 0.75 * res_u.p99_sojourn)
        self.assertLess(res_o.p99_sojourn, 0.50 * res_p.p99_sojourn)

        # Degradation then recovery: idle decay prevents permanent sinkholing.
        res_rec = run_simulation(
            policy=PeakEWMAP2C(),
            n_servers=6,
            n_jobs=24_000,
            arrival_rate=3.0,
            initial_rates=np.array([1.0] * 6),
            seed=11,
            regime_shifts=[
                RegimeShift(time=1500.0, rates=np.array([0.15, 0.15, 1.0, 1.0, 1.0, 1.0])),
                RegimeShift(time=4000.0, rates=np.array([1.0] * 6)),
            ],
        )
        tail_mask = res_rec.arrival_times > 5500.0
        tail_assigned = res_rec.assigned_servers[tail_mask]
        self.assertGreater(len(tail_assigned), 1_000)
        for srv in (0, 1):
            share = float(np.mean(tail_assigned == srv))
            self.assertGreater(share, 0.10)

    def test_pure_bandit_herding_reproduction(self) -> None:
        rates = np.array([1.0] * 10)
        res_b = run_simulation(PureBandit(), 10, 15_000, 8.0, rates, seed=21, warmup_jobs=3_000)
        res_u = run_simulation(UniformP2C(), 10, 15_000, 8.0, rates, seed=21, warmup_jobs=3_000)

        assigned_b = res_b.assigned_servers[3_000:]
        assigned_u = res_u.assigned_servers[3_000:]
        repeat_b = float(np.mean(assigned_b[1:] == assigned_b[:-1]))
        repeat_u = float(np.mean(assigned_u[1:] == assigned_u[:-1]))

        self.assertGreater(repeat_b, 0.35)
        self.assertLess(repeat_u, 0.12)
        self.assertGreater(res_b.p99_sojourn, 2.5 * res_u.p99_sojourn)

    def test_uniform_p2c_slow_server_trapping_reproduction(self) -> None:
        rates = np.array([0.15] * 3 + [1.0] * 7)
        lam = 0.8 * float(np.sum(rates))  # 5.96

        res_u = run_simulation(UniformP2C(), 10, 20_000, lam, rates, seed=33, warmup_jobs=4_000)
        res_p = run_simulation(PeakEWMAP2C(), 10, 20_000, lam, rates, seed=33, warmup_jobs=4_000)
        res_o = run_simulation(OracleWeightedP2C(), 10, 20_000, lam, rates, seed=33, warmup_jobs=4_000)

        slow_share_u = float(np.mean(res_u.assigned_servers[4_000:] < 3))
        slow_share_o = float(np.mean(res_o.assigned_servers[4_000:] < 3))
        self.assertGreater(slow_share_u, slow_share_o)
        self.assertGreater(res_u.p99_sojourn, 3.0 * res_o.p99_sojourn)
        self.assertLess(res_p.p99_sojourn, res_u.p99_sojourn)


if __name__ == "__main__":
    unittest.main()
