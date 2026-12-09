"""Verification tests for the virtual-time DES engine and P2C baselines."""

from __future__ import annotations

import unittest
from collections.abc import Callable

import numpy as np

from sim import OracleWeightedP2C, Policy, RegimeShift, Trace, UniformP2C, run_simulation


class _OverProbingPolicy(Policy):
    max_probes = 2

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        probe_queue(0)
        probe_queue(1)
        probe_queue(2)  # Exceeds max_probes=2
        return 0


class _RecordingPolicy(Policy):
    max_probes = 1

    def __init__(self) -> None:
        self.observed_service_times: list[float | None] = []
        self.observed_sojourns: list[float] = []
        self.rates_updated_called = False

    def reset(self, n_servers: int) -> None:
        self.observed_service_times.clear()
        self.observed_sojourns.clear()
        self.rates_updated_called = False

    def on_rates_updated(self, rates: np.ndarray) -> None:
        self.rates_updated_called = True

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        probe_queue(0)
        probe_queue(0)  # Repeat probe of same server must not double-count
        return 0

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        self.observed_service_times.append(service_time)
        self.observed_sojourns.append(sojourn_time)


class TestDES(unittest.TestCase):
    def test_mm1_analytical_steady_state(self) -> None:
        lam = 0.7
        mu = 1.0
        rho = lam / mu
        expected_w = 1.0 / (mu - lam)
        expected_q = rho / (1.0 - rho)

        res = run_simulation(
            policy=UniformP2C(d=1),
            n_servers=1,
            n_jobs=60_000,
            arrival_rate=lam,
            initial_rates=[mu],
            seed=42,
            warmup_jobs=10_000,
        )

        self.assertAlmostEqual(res.mean_sojourn, expected_w, delta=0.05 * expected_w)
        self.assertAlmostEqual(res.time_avg_total_queue, expected_q, delta=0.05 * expected_q)
        littles_q = lam * res.mean_sojourn
        self.assertAlmostEqual(littles_q, res.time_avg_total_queue, delta=0.02 * res.time_avg_total_queue)

    def test_crn_exact_trace_identity(self) -> None:
        rates = np.array([0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        res_u1 = run_simulation(UniformP2C(), 10, 5_000, 5.0, rates, seed=123, warmup_jobs=500)
        res_u2 = run_simulation(UniformP2C(), 10, 5_000, 5.0, rates, seed=123, warmup_jobs=500)
        res_o = run_simulation(OracleWeightedP2C(), 10, 5_000, 5.0, rates, seed=123, warmup_jobs=500)

        self.assertTrue(np.array_equal(res_u1.arrival_times, res_o.arrival_times))
        self.assertTrue(np.array_equal(res_u1.sojourn_times, res_u2.sojourn_times))
        self.assertTrue(np.array_equal(res_u1.assigned_servers, res_u2.assigned_servers))

    def test_regime_shift_inflight_rescheduling_slowdown_and_speedup(self) -> None:
        trace = Trace(arrival_times=np.array([0.0]), works=np.array([10.0]))

        # Slowdown: 4 work units done in [0, 4] at mu=1.0; remaining 6 units at mu=0.5 -> +12s -> t_dep=16.0
        res_slow = run_simulation(
            policy=UniformP2C(d=1),
            n_servers=1,
            n_jobs=1,
            arrival_rate=0.1,
            initial_rates=[1.0],
            seed=0,
            regime_shifts=[RegimeShift(time=4.0, rates=np.array([0.5]))],
            trace=trace,
        )
        self.assertAlmostEqual(float(res_slow.departure_times[0]), 16.0, places=12)
        self.assertAlmostEqual(float(res_slow.service_times[0]), 16.0, places=12)

        # Slowdown + speedup (tests multiple lazy deletions on the same active job):
        # [0, 4] at mu=1.0 (4 work); [4, 8] at mu=0.5 (2 work); remaining 4 work at mu=2.0 -> +2s -> t_dep=10.0
        res_multi = run_simulation(
            policy=UniformP2C(d=1),
            n_servers=1,
            n_jobs=1,
            arrival_rate=0.1,
            initial_rates=[1.0],
            seed=0,
            regime_shifts=[
                RegimeShift(time=4.0, rates=np.array([0.5])),
                RegimeShift(time=8.0, rates=np.array([2.0])),
                RegimeShift(time=50.0, rates=np.array([1.0])),  # Trailing shift past final departure
            ],
            trace=trace,
        )
        self.assertAlmostEqual(float(res_multi.departure_times[0]), 10.0, places=12)
        self.assertAlmostEqual(float(res_multi.horizon), 10.0, places=12)

    def test_observability_contract_enforced(self) -> None:
        with self.assertRaises(RuntimeError):
            run_simulation(_OverProbingPolicy(), 4, 10, 1.0, [1.0, 1.0, 1.0, 1.0], seed=1)

        rec_a = _RecordingPolicy()
        run_simulation(rec_a, 2, 20, 0.8, [1.0, 1.0], seed=2, regime="A")
        self.assertFalse(rec_a.rates_updated_called)
        self.assertEqual(len(rec_a.observed_service_times), 20)
        self.assertTrue(all(x is not None and x > 0.0 for x in rec_a.observed_service_times))

        rec_b = _RecordingPolicy()
        run_simulation(rec_b, 2, 20, 0.8, [1.0, 1.0], seed=2, regime="B")
        self.assertFalse(rec_b.rates_updated_called)
        self.assertEqual(len(rec_b.observed_service_times), 20)
        self.assertTrue(all(x is None for x in rec_b.observed_service_times))
        self.assertTrue(all(w > 0.0 for w in rec_b.observed_sojourns))

    def test_stability_validation(self) -> None:
        with self.assertRaises(ValueError):
            run_simulation(UniformP2C(), 2, 10, 2.0, [1.0, 1.0], seed=0)

        with self.assertRaises(ValueError):
            run_simulation(
                UniformP2C(),
                2,
                10,
                1.5,
                [1.0, 1.0],
                seed=0,
                regime_shifts=[RegimeShift(time=5.0, rates=np.array([0.5, 1.0]))],
            )

    def test_static_skew_oracle_beats_uniform_p2c(self) -> None:
        rates = np.array([0.2] * 3 + [1.0] * 7)
        lam = 0.8 * float(np.sum(rates))  # 6.08

        for seed in range(5):
            u = run_simulation(UniformP2C(), 10, 20_000, lam, rates, seed=seed, warmup_jobs=4_000)
            o = run_simulation(OracleWeightedP2C(), 10, 20_000, lam, rates, seed=seed, warmup_jobs=4_000)
            self.assertLess(o.mean_sojourn, u.mean_sojourn)
            self.assertLess(o.p95_sojourn, u.p95_sojourn)
            self.assertLess(o.p99_sojourn, 0.5 * u.p99_sojourn)


if __name__ == "__main__":
    unittest.main()
