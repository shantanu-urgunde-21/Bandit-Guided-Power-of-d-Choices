"""Multi-seed CRN evaluation harness and Week 3/4 sweeps for BG-P2C."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sim.des import Policy, RegimeShift, generate_trace, run_simulation
from sim.policies import (
    BGP2C,
    ChoudhuryWeightedRandom,
    OracleWeightedP2C,
    PeakEWMAP2C,
    PureBandit,
    UniformP2C,
)


@dataclass(frozen=True)
class CIStat:
    """Sample mean, 95% CI half-width, median, and IQR across seeds."""

    mean: float
    ci95: float
    median: float = 0.0
    iqr: float = 0.0

    def fmt(self, decimals: int = 2) -> str:
        return f"{self.mean:.{decimals}f}±{self.ci95:.{decimals}f}"

    def fmt_med(self, decimals: int = 2) -> str:
        return f"{self.median:.{decimals}f}[{self.iqr:.{decimals}f}]"

    def to_dict(self) -> dict[str, float]:
        return {
            "mean": self.mean,
            "ci95": self.ci95,
            "median": self.median,
            "iqr": self.iqr,
        }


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


def summary_to_dict(s: PolicySummary) -> dict[str, Any]:
    """Serialize a PolicySummary into a JSON-compatible dictionary."""
    return {
        "name": s.name,
        "mean_sojourn": s.mean_sojourn.to_dict(),
        "p95_sojourn": s.p95_sojourn.to_dict(),
        "p99_sojourn": s.p99_sojourn.to_dict(),
        "queue_regret": s.queue_regret.to_dict(),
        "recovery_time": s.recovery_time.to_dict() if s.recovery_time is not None else None,
    }


def summarize_ci(values: Sequence[float]) -> CIStat:
    """Compute sample mean, 95% CI half-width, median, and IQR."""
    n = len(values)
    if n == 0:
        return CIStat(0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n < 2:
        return CIStat(mean, 0.0, mean, 0.0)
    ci95 = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(n)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return CIStat(mean, ci95, float(med), float(q75 - q25))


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

    ss_arrival, ss_work, _ = np.random.SeedSequence(seed).spawn(3)
    trace = generate_trace(
        n_jobs=n_jobs,
        arrival_rate=arrival_rate,
        arrival_rng=np.random.default_rng(ss_arrival),
        work_rng=np.random.default_rng(ss_work),
        work_dist=work_dist,
        pareto_alpha=pareto_alpha,
    )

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
        trace=trace,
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
            trace=trace,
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
    base_specs = _static_specs()
    configs = {
        "5x_skew": (np.array([0.2] * 3 + [1.0] * 7), base_specs + [PolicySpec("PureBandit", PureBandit(), "A")]),
        "10x_skew": (np.array([0.1] * 3 + [1.0] * 7), base_specs),
    }
    results: dict[str, list[PolicySummary]] = {}
    for label, (rates, specs) in configs.items():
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
        PolicySpec("BG-P2C (RegB D-UCB)", BGP2C(use_ucb=True), "B"),
        PolicySpec("BG-P2C (RegB SW-UCB)", BGP2C(window_size=500, use_ucb=True), "B"),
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


def run_gamma_ablation(
    n_seeds: int = 20,
    n_jobs: int = 25_000,
    warmup_jobs: int = 5_000,
    workers: int | None = None,
) -> dict[str, list[PolicySummary]]:
    """Sweep exploration floor gamma in [0, 1] on 10x skew and non-stationary recovery."""
    gammas = (0.00, 0.02, 0.05, 0.15, 0.30, 0.60, 0.85, 1.00)
    specs: list[PolicySpec] = [PolicySpec("OracleWeightedP2C", OracleWeightedP2C(), "A")]
    for g in gammas:
        specs.append(
            PolicySpec(
                f"BG-P2C (D-UCB, g={g:.2f})",
                BGP2C(discount=0.995, use_ucb=True, gamma=g),
                "A",
            )
        )
        specs.append(
            PolicySpec(
                f"BG-P2C (D-Point, g={g:.2f})",
                BGP2C(discount=0.995, use_ucb=False, gamma=g),
                "A",
            )
        )
        specs.append(
            PolicySpec(
                f"BG-P2C (SW-UCB, g={g:.2f})",
                BGP2C(window_size=500, use_ucb=True, gamma=g),
                "A",
            )
        )

    rates_10x = np.array([0.1] * 3 + [1.0] * 7)
    res_10x = evaluate_policies(
        specs=specs,
        n_servers=10,
        n_jobs=n_jobs,
        arrival_rate=0.80 * float(np.sum(rates_10x)),
        initial_rates=rates_10x,
        n_seeds=n_seeds,
        warmup_jobs=warmup_jobs,
        workers=workers,
    )

    ns_jobs = max(30_000, n_jobs)
    ns_warmup = min(2_000, warmup_jobs)
    shifts = [
        RegimeShift(time=1000.0, rates=np.array([0.2] * 3 + [1.0] * 7)),
        RegimeShift(time=2500.0, rates=np.ones(10, dtype=np.float64)),
    ]
    res_ns = evaluate_policies(
        specs=specs,
        n_servers=10,
        n_jobs=ns_jobs,
        arrival_rate=6.0,
        initial_rates=np.ones(10, dtype=np.float64),
        n_seeds=n_seeds,
        regime_shifts=shifts,
        warmup_jobs=ns_warmup,
        recovery_cfg=(2500.0, (0, 1, 2), 0.24, 300),
        workers=workers,
    )
    return {
        "skew_10x_rho080": res_10x,
        "nonstationary_recovery": res_ns,
    }


def run_fanout_and_scale_ablation(
    n_seeds: int = 20,
    n_jobs: int = 25_000,
    warmup_jobs: int = 5_000,
    workers: int | None = None,
) -> dict[str, list[PolicySummary]]:
    """Compare probe fan-out d in {2, 3} and fleet sizes N in {10, 20, 50}."""
    rates_10 = np.array([0.2] * 3 + [1.0] * 7)
    specs_fanout: list[PolicySpec] = []
    for d in (2, 3):
        specs_fanout.extend(
            [
                PolicySpec(f"OracleWeightedP2C (d={d})", OracleWeightedP2C(d=d), "A"),
                PolicySpec(f"UniformP2C (d={d})", UniformP2C(d=d), "A"),
                PolicySpec(f"PeakEWMAP2C (d={d})", PeakEWMAP2C(d=d), "A"),
                PolicySpec(f"BG-P2C (D-UCB, d={d})", BGP2C(d=d, discount=0.995), "A"),
                PolicySpec(
                    f"BG-P2C (SW-UCB, d={d})", BGP2C(d=d, window_size=500), "A"
                ),
            ]
        )

    res_fanout = evaluate_policies(
        specs=specs_fanout,
        n_servers=10,
        n_jobs=n_jobs,
        arrival_rate=0.80 * float(np.sum(rates_10)),
        initial_rates=rates_10,
        n_seeds=n_seeds,
        warmup_jobs=warmup_jobs,
        workers=workers,
    )

    def _scale_specs(n_srv: int) -> list[PolicySpec]:
        disc = 1.0 - 1.0 / (20 * n_srv)
        win = 50 * n_srv
        return [
            PolicySpec("OracleWeightedP2C (d=2)", OracleWeightedP2C(d=2), "A"),
            PolicySpec("UniformP2C (d=2)", UniformP2C(d=2), "A"),
            PolicySpec("PeakEWMAP2C (d=2)", PeakEWMAP2C(d=2), "A"),
            PolicySpec("ChoudhuryWeightedRandom", ChoudhuryWeightedRandom(), "A"),
            PolicySpec("BG-P2C (D-UCB, d=2)", BGP2C(d=2, discount=disc), "A"),
            PolicySpec("BG-P2C (SW-UCB, d=2)", BGP2C(d=2, window_size=win), "A"),
            PolicySpec("OracleWeightedP2C (d=3)", OracleWeightedP2C(d=3), "A"),
            PolicySpec("BG-P2C (D-UCB, d=3)", BGP2C(d=3, discount=disc), "A"),
        ]

    rates_20 = np.array([0.2] * 6 + [1.0] * 14)
    res_n20 = evaluate_policies(
        specs=_scale_specs(20),
        n_servers=20,
        n_jobs=max(25_000, n_jobs),
        arrival_rate=0.80 * float(np.sum(rates_20)),
        initial_rates=rates_20,
        n_seeds=n_seeds,
        warmup_jobs=5_000,
        workers=workers,
    )

    rates_50 = np.array([0.2] * 15 + [1.0] * 35)
    res_n50 = evaluate_policies(
        specs=_scale_specs(50),
        n_servers=50,
        n_jobs=max(35_000, n_jobs),
        arrival_rate=0.80 * float(np.sum(rates_50)),
        initial_rates=rates_50,
        n_seeds=n_seeds,
        warmup_jobs=7_000,
        workers=workers,
    )

    return {
        "fanout_N10": res_fanout,
        "scale_N20": res_n20,
        "scale_N50": res_n50,
    }


def run_pareto_and_observability_ablation(
    n_seeds: int = 20,
    n_jobs: int = 25_000,
    warmup_jobs: int = 5_000,
    workers: int | None = None,
) -> dict[str, list[PolicySummary]]:
    """Stress-test heavy-tailed Pareto jobs (alpha=2.1, 1.5) in Regime A vs Regime B."""
    rates = np.array([0.2] * 3 + [1.0] * 7)
    lam = 0.80 * float(np.sum(rates))
    specs = [
        PolicySpec("OracleWeightedP2C", OracleWeightedP2C(), "A"),
        PolicySpec("UniformP2C", UniformP2C(), "A"),
        PolicySpec("PeakEWMAP2C", PeakEWMAP2C(), "A"),
        PolicySpec("Choudhury (RegA)", ChoudhuryWeightedRandom(), "A"),
        PolicySpec("Choudhury (RegB)", ChoudhuryWeightedRandom(), "B"),
        PolicySpec("BG-P2C (RegA D-UCB)", BGP2C(discount=0.995), "A"),
        PolicySpec("BG-P2C (RegB D-UCB)", BGP2C(discount=0.995), "B"),
        PolicySpec("BG-P2C (RegA SW-UCB)", BGP2C(window_size=500), "A"),
        PolicySpec("BG-P2C (RegB SW-UCB)", BGP2C(window_size=500), "B"),
    ]
    results: dict[str, list[PolicySummary]] = {}
    for alpha in (2.1, 1.5):
        results[f"pareto_alpha_{alpha:.1f}"] = evaluate_policies(
            specs=specs,
            n_servers=10,
            n_jobs=n_jobs,
            arrival_rate=lam,
            initial_rates=rates,
            n_seeds=n_seeds,
            work_dist="pareto",
            pareto_alpha=alpha,
            warmup_jobs=warmup_jobs,
            workers=workers,
        )
    return results


def format_summary_table(
    title: str,
    summaries: Sequence[PolicySummary],
    show_median: bool = False,
) -> str:
    """Format PolicySummary rows into a concise aligned ASCII table."""
    has_rec = any(s.recovery_time is not None for s in summaries)
    header = (
        f"{'Policy':29s} {'Mean':>14s} {'p95':>14s} {'p99':>14s} {'Q-Regret':>14s}"
        + (f" {'p99 Med[IQR]':>16s}" if show_median else "")
        + (f" {'RecTime':>14s}" if has_rec else "")
    )
    lines = [f"\n=== {title} ===", header, "-" * len(header)]
    for s in summaries:
        row = (
            f"{s.name:29s} "
            f"{s.mean_sojourn.fmt():>14s} "
            f"{s.p95_sojourn.fmt():>14s} "
            f"{s.p99_sojourn.fmt():>14s} "
            f"{s.queue_regret.fmt():>14s}"
        )
        if show_median:
            row += f" {s.p99_sojourn.fmt_med():>16s}"
        if has_rec:
            rec_str = s.recovery_time.fmt(1) if s.recovery_time is not None else "-"
            row += f" {rec_str:>14s}"
        lines.append(row)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 3/4 BG-P2C multi-seed sweeps.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of CRN seeds per sweep")
    parser.add_argument("--n-jobs", type=int, default=25_000, help="Jobs per static run")
    parser.add_argument("--warmup", type=int, default=5_000, help="Warmup jobs per static run")
    parser.add_argument("--workers", type=int, default=None, help="ProcessPool workers")
    parser.add_argument(
        "--suite",
        choices=("week3", "week4", "all"),
        default="all",
        help="Which sweep suite to run",
    )
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    payload: dict[str, Any] = {
        "n_seeds": args.seeds,
        "n_jobs": args.n_jobs,
        "warmup_jobs": args.warmup,
    }

    if args.suite in ("week3", "all"):
        skew_res = run_skew_sweep(
            n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
        )
        payload["skew_sweep"] = {
            k: [summary_to_dict(s) for s in v] for k, v in skew_res.items()
        }
        for label, summaries in skew_res.items():
            print(format_summary_table(f"Static Skew Sweep: {label} ({args.seeds} seeds)", summaries))

        load_res = run_load_sweep(
            n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
        )
        payload["load_sweep"] = {
            f"{rho:.2f}": [summary_to_dict(s) for s in v] for rho, v in load_res.items()
        }
        for rho, summaries in load_res.items():
            print(format_summary_table(f"Load Sweep: rho={rho:.2f} ({args.seeds} seeds)", summaries))

        ns_res = run_nonstationary_sweep(
            n_seeds=args.seeds,
            n_jobs=max(30_000, args.n_jobs),
            warmup_jobs=min(2_000, args.warmup),
            workers=args.workers,
        )
        payload["nonstationary_sweep"] = [summary_to_dict(s) for s in ns_res]
        print(format_summary_table(f"Non-Stationary Degradation & Recovery ({args.seeds} seeds)", ns_res))

    if args.suite in ("week4", "all"):
        gamma_res = run_gamma_ablation(
            n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
        )
        payload["gamma_ablation"] = {
            k: [summary_to_dict(s) for s in v] for k, v in gamma_res.items()
        }
        for label, summaries in gamma_res.items():
            print(format_summary_table(f"Gamma Ablation: {label} ({args.seeds} seeds)", summaries))

        scale_res = run_fanout_and_scale_ablation(
            n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
        )
        payload["fanout_scale_ablation"] = {
            k: [summary_to_dict(s) for s in v] for k, v in scale_res.items()
        }
        for label, summaries in scale_res.items():
            print(format_summary_table(f"Fanout & Scale Ablation: {label} ({args.seeds} seeds)", summaries))

        pareto_res = run_pareto_and_observability_ablation(
            n_seeds=args.seeds, n_jobs=args.n_jobs, warmup_jobs=args.warmup, workers=args.workers
        )
        payload["pareto_ablation"] = {
            k: [summary_to_dict(s) for s in v] for k, v in pareto_res.items()
        }
        for label, summaries in pareto_res.items():
            print(
                format_summary_table(
                    f"Pareto & Observability: {label} ({args.seeds} seeds)",
                    summaries,
                    show_median=True,
                )
            )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
