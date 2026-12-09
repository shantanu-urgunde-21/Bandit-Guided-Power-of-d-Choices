"""Multi-seed CRN evaluation harness and Week 3 parameter sweeps for BG-P2C."""

from __future__ import annotations

import argparse
import copy
import math
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from sim.des import Policy, RegimeShift, run_simulation
from sim.policies import (
    BGP2C,
    ChoudhuryWeightedRandom,
    OracleWeightedP2C,
    PeakEWMAP2C,
    UniformP2C,
)


@dataclass(frozen=True)
class CIStat:
    """Sample mean and 95% normal-approximation confidence interval half-width."""

    mean: float
    ci95: float

    def fmt(self, decimals: int = 2) -> str:
        return f"{self.mean:.{decimals}f}±{self.ci95:.{decimals}f}"


@dataclass(frozen=True)
class PolicySpec:
    """Named policy configuration paired with its departure observability regime."""

    name: str
    policy: Policy
    regime: Literal["A", "B"] = "A"


@dataclass(frozen=True)
class PolicySummary:
    """Aggregated multi-seed metrics with 95% CIs for one policy."""

    name: str
    mean_sojourn: CIStat
    p95_sojourn: CIStat
    p99_sojourn: CIStat
    queue_regret: CIStat
    recovery_time: CIStat | None = None


def summarize_ci(values: Sequence[float]) -> CIStat:
    """Compute sample mean and 95% CI half-width (1.96 * s / sqrt(n))."""
    n = len(values)
    if n == 0:
        return CIStat(0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n < 2:
        return CIStat(mean, 0.0)
    ci95 = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(n)
    return CIStat(mean, ci95)


def compute_recovery_time(
    arrival_times: np.ndarray,
    assigned_servers: np.ndarray,
    recovery_shift_time: float,
    recovered_servers: Sequence[int],
    target_share: float,
    window_jobs: int = 300,
) -> float:
    """Elapsed time after recovery_shift_time until rolling traffic share hits target_share."""
    mask = arrival_times >= recovery_shift_time
    post_times = arrival_times[mask]
    post_assigned = assigned_servers[mask]
    if len(post_times) == 0:
        return 0.0
    if len(post_times) < window_jobs:
        return float(post_times[-1] - recovery_shift_time)

    is_rec = np.isin(post_assigned, recovered_servers).astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(is_rec)))
    rolling_share = (csum[window_jobs:] - csum[:-window_jobs]) / float(window_jobs)
    hits = np.flatnonzero(rolling_share >= target_share)
    if len(hits) == 0:
        return float(post_times[-1] - recovery_shift_time)
    idx = int(hits[0])
    return float(post_times[idx + window_jobs // 2] - recovery_shift_time)


def _eval_single_seed(
    args: tuple[
        int,
        Sequence[PolicySpec],
        int,
        int,
        float,
        np.ndarray,
        Literal["exponential", "pareto"],
        float,
        Sequence[RegimeShift],
        int,
        tuple[float, Sequence[int], float, int] | None,
    ],
) -> list[tuple[float, float, float, float, float | None]]:
    (
        seed,
        specs,
        n_servers,
        n_jobs,
        arrival_rate,
        initial_rates,
        work_dist,
        pareto_alpha,
        regime_shifts,
        warmup_jobs,
        recovery_cfg,
    ) = args

    oracle_res = run_simulation(
        policy=OracleWeightedP2C(),
        n_servers=n_servers,
        n_jobs=n_jobs,
        arrival_rate=arrival_rate,
        initial_rates=initial_rates,
        seed=seed,
        regime="A",
        work_dist=work_dist,
        pareto_alpha=pareto_alpha,
        regime_shifts=regime_shifts,
        warmup_jobs=warmup_jobs,
    )
    oracle_q = oracle_res.time_avg_total_queue

    rows: list[tuple[float, float, float, float, float | None]] = []
    for spec in specs:
        res = run_simulation(
            policy=copy.deepcopy(spec.policy),
            n_servers=n_servers,
            n_jobs=n_jobs,
            arrival_rate=arrival_rate,
            initial_rates=initial_rates,
            seed=seed,
            regime=spec.regime,
            work_dist=work_dist,
            pareto_alpha=pareto_alpha,
            regime_shifts=regime_shifts,
            warmup_jobs=warmup_jobs,
        )
        rec_time: float | None = None
        if recovery_cfg is not None:
            shift_t, rec_servers, target_share, win_jobs = recovery_cfg
            rec_time = compute_recovery_time(
                res.arrival_times,
                res.assigned_servers,
                shift_t,
                rec_servers,
                target_share,
                window_jobs=win_jobs,
            )
        rows.append(
            (
                res.mean_sojourn,
                res.p95_sojourn,
                res.p99_sojourn,
                res.time_avg_total_queue - oracle_q,
                rec_time,
            )
        )
    return rows


def evaluate_policies(
    specs: Sequence[PolicySpec],
    n_servers: int,
    n_jobs: int,
    arrival_rate: float,
    initial_rates: Sequence[float] | np.ndarray,
    n_seeds: int = 20,
    base_seed: int = 0,
    work_dist: Literal["exponential", "pareto"] = "exponential",
    pareto_alpha: float = 2.1,
    regime_shifts: Sequence[RegimeShift] = (),
    warmup_jobs: int = 0,
    recovery_cfg: tuple[float, Sequence[int], float, int] | None = None,
    workers: int | None = None,
) -> list[PolicySummary]:
    """Evaluate policies across n_seeds with CRN and return 95% CI summaries."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
    init_arr = np.asarray(initial_rates, dtype=np.float64)
    if workers is None:
        workers = min(8, os.cpu_count() or 1)

    tasks = [
        (
            base_seed + offset,
            specs,
            n_servers,
            n_jobs,
            arrival_rate,
            init_arr,
            work_dist,
            pareto_alpha,
            regime_shifts,
            warmup_jobs,
            recovery_cfg,
        )
        for offset in range(n_seeds)
    ]

    if workers > 1 and n_seeds > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            seed_outputs = list(pool.map(_eval_single_seed, tasks))
    else:
        seed_outputs = [_eval_single_seed(t) for t in tasks]

    summaries: list[PolicySummary] = []
    for idx, spec in enumerate(specs):
        means = [out[idx][0] for out in seed_outputs]
        p95s = [out[idx][1] for out in seed_outputs]
        p99s = [out[idx][2] for out in seed_outputs]
        regrets = [out[idx][3] for out in seed_outputs]
        rec_stat: CIStat | None = None
        if recovery_cfg is not None:
            recs = [float(out[idx][4]) for out in seed_outputs if out[idx][4] is not None]
            rec_stat = summarize_ci(recs)
        summaries.append(
            PolicySummary(
                name=spec.name,
                mean_sojourn=summarize_ci(means),
                p95_sojourn=summarize_ci(p95s),
                p99_sojourn=summarize_ci(p99s),
                queue_regret=summarize_ci(regrets),
                recovery_time=rec_stat,
            )
        )
    return summaries


def _static_specs() -> list[PolicySpec]:
    return [
        PolicySpec("OracleWeightedP2C", OracleWeightedP2C(), "A"),
        PolicySpec("UniformP2C", UniformP2C(), "A"),
        PolicySpec("PeakEWMAP2C", PeakEWMAP2C(), "A"),
        PolicySpec("ChoudhuryWeightedRandom", ChoudhuryWeightedRandom(), "A"),
        PolicySpec("BG-P2C (D-Point)", BGP2C(use_ucb=False), "A"),
        PolicySpec("BG-P2C (D-UCB)", BGP2C(use_ucb=True), "A"),
        PolicySpec("BG-P2C (SW-UCB)", BGP2C(window_size=500, use_ucb=True), "A"),
        PolicySpec("BG-P2C (RegB D-UCB)", BGP2C(use_ucb=True), "B"),
        PolicySpec("BG-P2C (RegB SW-UCB)", BGP2C(window_size=500, use_ucb=True), "B"),
    ]


def run_skew_sweep(
    n_seeds: int = 20,
    n_jobs: int = 25_000,
    warmup_jobs: int = 5_000,
    workers: int | None = None,
) -> dict[str, list[PolicySummary]]:
    """Run Week 3 static skew sweep (5x and 10x slow servers at rho=0.80)."""
    specs = _static_specs()
    configs = {
        "5x_skew": np.array([0.2] * 3 + [1.0] * 7),
        "10x_skew": np.array([0.1] * 3 + [1.0] * 7),
    }
    results: dict[str, list[PolicySummary]] = {}
    for label, rates in configs.items():
        lam = 0.80 * float(np.sum(rates))
        results[label] = evaluate_policies(
            specs=specs,
            n_servers=10,
            n_jobs=n_jobs,
            arrival_rate=lam,
            initial_rates=rates,
            n_seeds=n_seeds,
            warmup_jobs=warmup_jobs,
            workers=workers,
        )
    return results


def run_load_sweep(
    n_seeds: int = 20,
    n_jobs: int = 25_000,
    warmup_jobs: int = 5_000,
    workers: int | None = None,
) -> dict[float, list[PolicySummary]]:
    """Run Week 3 load sweep across rho in {0.60, 0.80, 0.92} on 5x skew."""
    rates = np.array([0.2] * 3 + [1.0] * 7)
    specs = [
        PolicySpec("OracleWeightedP2C", OracleWeightedP2C(), "A"),
        PolicySpec("UniformP2C", UniformP2C(), "A"),
        PolicySpec("PeakEWMAP2C", PeakEWMAP2C(), "A"),
        PolicySpec("ChoudhuryWeightedRandom", ChoudhuryWeightedRandom(), "A"),
        PolicySpec("BG-P2C (D-UCB)", BGP2C(use_ucb=True), "A"),
        PolicySpec("BG-P2C (SW-UCB)", BGP2C(window_size=500, use_ucb=True), "A"),
    ]
    results: dict[float, list[PolicySummary]] = {}
    for rho in (0.60, 0.80, 0.92):
        lam = rho * float(np.sum(rates))
        results[rho] = evaluate_policies(
            specs=specs,
            n_servers=10,
            n_jobs=n_jobs,
            arrival_rate=lam,
            initial_rates=rates,
            n_seeds=n_seeds,
            warmup_jobs=warmup_jobs,
            workers=workers,
        )
    return results


def run_nonstationary_sweep(
    n_seeds: int = 20,
    n_jobs: int = 30_000,
    warmup_jobs: int = 2_000,
    workers: int | None = None,
) -> list[PolicySummary]:
    """Run Week 3 abrupt degradation and recovery sweep with recovery-time metric."""
    initial = np.ones(10, dtype=np.float64)
    shifts = [
        RegimeShift(time=1000.0, rates=np.array([0.2] * 3 + [1.0] * 7)),
        RegimeShift(time=2500.0, rates=np.ones(10, dtype=np.float64)),
    ]
    specs = [
        PolicySpec("OracleWeightedP2C", OracleWeightedP2C(), "A"),
        PolicySpec("UniformP2C", UniformP2C(), "A"),
        PolicySpec("PeakEWMAP2C", PeakEWMAP2C(), "A"),
        PolicySpec("Choudhury (stat)", ChoudhuryWeightedRandom(), "A"),
        PolicySpec(
            "Choudhury (disc)",
            ChoudhuryWeightedRandom(gamma=0.05, discount=0.995),
            "A",
        ),
        PolicySpec("BG-P2C (D-Point)", BGP2C(use_ucb=False), "A"),
        PolicySpec("BG-P2C (D-UCB)", BGP2C(use_ucb=True), "A"),
        PolicySpec("BG-P2C (SW-UCB)", BGP2C(window_size=500, use_ucb=True), "A"),
        PolicySpec("BG-P2C (RegB SW-UCB)", BGP2C(window_size=500, use_ucb=True), "B"),
    ]
    return evaluate_policies(
        specs=specs,
        n_servers=10,
        n_jobs=n_jobs,
        arrival_rate=6.0,
        initial_rates=initial,
        n_seeds=n_seeds,
        regime_shifts=shifts,
        warmup_jobs=warmup_jobs,
        recovery_cfg=(2500.0, (0, 1, 2), 0.24, 300),
        workers=workers,
    )


def format_summary_table(title: str, summaries: Sequence[PolicySummary]) -> str:
    """Format PolicySummary rows into a concise aligned ASCII table."""
    has_rec = any(s.recovery_time is not None for s in summaries)
    header = (
        f"{'Policy':24s} {'Mean':>14s} {'p95':>14s} {'p99':>14s} {'Q-Regret':>14s}"
        + (f" {'RecTime':>14s}" if has_rec else "")
    )
    lines = [f"\n=== {title} ===", header, "-" * len(header)]
    for s in summaries:
        row = (
            f"{s.name:24s} "
            f"{s.mean_sojourn.fmt():>14s} "
            f"{s.p95_sojourn.fmt():>14s} "
            f"{s.p99_sojourn.fmt():>14s} "
            f"{s.queue_regret.fmt():>14s}"
        )
        if has_rec:
            rec_str = s.recovery_time.fmt(1) if s.recovery_time is not None else "-"
            row += f" {rec_str:>14s}"
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 3 BG-P2C multi-seed sweeps.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of CRN seeds per sweep")
    parser.add_argument("--n-jobs", type=int, default=25_000, help="Jobs per static run")
    parser.add_argument("--warmup", type=int, default=5_000, help="Warmup jobs per static run")
    parser.add_argument("--workers", type=int, default=None, help="ProcessPool workers")
    args = parser.parse_args()

    skew_res = run_skew_sweep(
        n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
    )
    for label, summaries in skew_res.items():
        print(format_summary_table(f"Static Skew Sweep: {label} ({args.seeds} seeds)", summaries))

    load_res = run_load_sweep(
        n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
    )
    for rho, summaries in load_res.items():
        print(format_summary_table(f"Load Sweep: rho={rho:.2f} ({args.seeds} seeds)", summaries))

    ns_res = run_nonstationary_sweep(
        n_seeds=args.seeds,
        n_jobs=max(30_000, args.n_jobs),
        warmup_jobs=min(2_000, args.warmup),
        workers=args.workers,
    )
    print(format_summary_table(f"Non-Stationary Degradation & Recovery ({args.seeds} seeds)", ns_res))


if __name__ == "__main__":
    main()
