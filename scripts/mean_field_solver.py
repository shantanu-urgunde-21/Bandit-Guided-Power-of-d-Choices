#!/usr/bin/env python3
"""Mean-field (N -> inf) fixed-point solver for two-class heterogeneous P2C (d=2).

Computes the Kurtz fluid-limit equilibrium via vectorized RK4 integration,
evaluates exact Erlang-mixture sojourn quantiles, checks Proposition 1 slow-set
collision stability and Proposition 2 fast-pool dilution bounds, and overlays
the N -> inf limit against finite-N DES results from sweeps_20seeds.json.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class FluidResult:
    """Equilibrium solution and summary metrics for two-class fluid P2C."""

    sF: np.ndarray
    sS: np.ndarray
    sF_prop2_tight: np.ndarray
    sF_prop2_loose: np.ndarray
    qF: float
    qS: float
    rho_slow_coll: float
    mean_W: float
    p95_W: float
    p99_W: float
    slow_share: float
    residual: float


def _get(arr: np.ndarray, idx: int) -> float:
    return float(arr[idx]) if 0 <= idx < len(arr) else 0.0


def _precompute_win_map(
    K: int,
    r_cmp: float,
    eta: float,
    fast: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute vectorized index/weight arrays for P_F(i) and P_S(j)."""
    hi = np.zeros(K, dtype=int)
    lo = np.zeros(K, dtype=int)
    w = np.zeros(K, dtype=float)
    for idx in range(1, K + 1):
        val = (idx / r_cmp) if fast else (r_cmp * idx)
        vr = round(val)
        if abs(val - vr) < 1e-12:
            k = int(vr)
            hi[idx - 1] = min(k, K + 1)
            lo[idx - 1] = min(max(k - 1, 0), K + 1)
            w[idx - 1] = eta if fast else (1.0 - eta)
        else:
            k = int(math.floor(val))
            hi[idx - 1] = min(k, K + 1)
            lo[idx - 1] = min(k, K + 1)
            w[idx - 1] = 0.0
    return hi, lo, w


def _erlang_sf(k: int, mu: float, w: float) -> float:
    """Exact P(Erlang(k+1, mu) > w) evaluated in log-space."""
    if w <= 0.0:
        return 1.0
    x = mu * w
    log_x = math.log(x)
    total = 0.0
    for m in range(k + 1):
        val = -x + m * log_x - math.lgamma(m + 1)
        if val > -740.0:
            total += math.exp(val)
    return min(1.0, total)


def solve_fluid_p2c(
    alpha_S: float = 0.3,
    mu_F: float = 1.0,
    mu_S: float = 0.2,
    rho: float = 0.80,
    gamma: float = 0.0,
    dispatch: str = "sed",
    eta: float = 0.5,
    K: int = 400,
    dt: float = 0.1,
    max_steps: int = 100_000,
    tol: float = 1e-11,
    qS_override: float | None = None,
) -> FluidResult:
    """Solve the two-class d=2 fluid-limit ODEs to fixed-point equilibrium."""
    if dispatch not in ("sed", "sq"):
        raise ValueError(f"dispatch must be 'sed' or 'sq', got {dispatch!r}")

    alpha_F = 1.0 - alpha_S
    mu_bar = alpha_F * mu_F + alpha_S * mu_S
    lam = rho * mu_bar

    if qS_override is None:
        qS = (1.0 - gamma) * (alpha_S * mu_S / mu_bar) + gamma * alpha_S
    else:
        qS = float(qS_override)
    qF = 1.0 - qS

    rho_slow_coll = (lam * qS * qS) / (alpha_S * mu_S)
    if rho_slow_coll >= 1.0:
        raise ValueError(
            f"Unstable by Proposition 1: rho_slow_coll={rho_slow_coll:.4f} >= 1.0"
        )

    r_cmp = (mu_F / mu_S) if dispatch == "sed" else 1.0
    f_hi, f_lo, f_w = _precompute_win_map(K, r_cmp, eta, fast=True)
    s_hi, s_lo, s_w = _precompute_win_map(K, r_cmp, eta, fast=False)

    sF = np.zeros(K + 2, dtype=np.float64)
    sS = np.zeros(K + 2, dtype=np.float64)
    sF[0] = 1.0
    sS[0] = 1.0

    cFF = lam * qF * qF / alpha_F
    cFS = 2.0 * lam * qF * qS / alpha_F
    cSS = lam * qS * qS / alpha_S
    cSF = 2.0 * lam * qS * qF / alpha_S

    def rhs(arrF: np.ndarray, arrS: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dF = np.zeros_like(arrF)
        dS = np.zeros_like(arrS)
        pF = arrS[f_hi] + f_w * (arrS[f_lo] - arrS[f_hi])
        dF[1 : K + 1] = (
            cFF * (arrF[0:K] ** 2 - arrF[1 : K + 1] ** 2)
            + cFS * (arrF[0:K] - arrF[1 : K + 1]) * pF
            - mu_F * (arrF[1 : K + 1] - arrF[2 : K + 2])
        )
        pS = arrF[s_hi] + s_w * (arrF[s_lo] - arrF[s_hi])
        dS[1 : K + 1] = (
            cSS * (arrS[0:K] ** 2 - arrS[1 : K + 1] ** 2)
            + cSF * (arrS[0:K] - arrS[1 : K + 1]) * pS
            - mu_S * (arrS[1 : K + 1] - arrS[2 : K + 2])
        )
        return dF, dS

    res = math.inf
    for step in range(max_steps):
        k1F, k1S = rhs(sF, sS)
        if step % 200 == 0:
            res = float(max(np.max(np.abs(k1F)), np.max(np.abs(k1S))))
            if res < tol:
                break
        k2F, k2S = rhs(sF + 0.5 * dt * k1F, sS + 0.5 * dt * k1S)
        k3F, k3S = rhs(sF + 0.5 * dt * k2F, sS + 0.5 * dt * k2S)
        k4F, k4S = rhs(sF + dt * k3F, sS + dt * k3S)

        sF = np.clip(sF + (dt / 6.0) * (k1F + 2.0 * k2F + 2.0 * k3F + k4F), 0.0, 1.0)
        sS = np.clip(sS + (dt / 6.0) * (k1S + 2.0 * k2S + 2.0 * k3S + k4S), 0.0, 1.0)
        sF[0] = 1.0
        sS[0] = 1.0
        sF[K + 1] = 0.0
        sS[K + 1] = 0.0

    dep_F = alpha_F * mu_F * float(sF[1])
    dep_S = alpha_S * mu_S * float(sS[1])
    assert abs((dep_F + dep_S) - lam) < 1e-5, (
        f"Conservation mismatch: dep={dep_F + dep_S:.6f} vs lam={lam:.6f} "
        f"(sF[K]={sF[K]:.2e}, sS[K]={sS[K]:.2e})"
    )

    piF = alpha_F * mu_F * (sF[1 : K + 1] - sF[2 : K + 2]) / lam
    piS = alpha_S * mu_S * (sS[1 : K + 1] - sS[2 : K + 2]) / lam
    active_F = np.where(piF > 1e-14)[0]
    active_S = np.where(piS > 1e-14)[0]

    def sojourn_sf(w: float) -> float:
        total = 0.0
        for k in active_F:
            total += float(piF[k]) * _erlang_sf(int(k), mu_F, w)
        for k in active_S:
            total += float(piS[k]) * _erlang_sf(int(k), mu_S, w)
        return total

    def quantile(target_sf: float) -> float:
        lo_w, hi_w = 0.0, 10.0
        while sojourn_sf(hi_w) > target_sf:
            hi_w *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo_w + hi_w)
            if sojourn_sf(mid) > target_sf:
                lo_w = mid
            else:
                hi_w = mid
        return 0.5 * (lo_w + hi_w)

    mean_W = (alpha_F * float(np.sum(sF[1 : K + 1])) + alpha_S * float(np.sum(sS[1 : K + 1]))) / lam
    p95_W = quantile(0.05)
    p99_W = quantile(0.01)
    slow_share = dep_S / lam

    rho1 = (2.0 * lam * qF * qS) / (alpha_F * mu_F)
    rho2 = (lam * qF * qF) / (alpha_F * mu_F)
    sF_tight = np.ones(K + 1, dtype=np.float64)
    sF_loose = np.ones(K + 1, dtype=np.float64)
    r_phys = mu_F / mu_S
    for i in range(1, K + 1):
        m = max(0, math.ceil(i / r_phys) - 1)
        sF_tight[i] = min(1.0, rho1 * _get(sS, m) * sF_tight[i - 1] + rho2 * sF_tight[i - 1] ** 2)
        sF_loose[i] = min(1.0, rho1 * sF_loose[i - 1] + rho2 * sF_loose[i - 1] ** 2)

    return FluidResult(
        sF=sF[: K + 1],
        sS=sS[: K + 1],
        sF_prop2_tight=sF_tight,
        sF_prop2_loose=sF_loose,
        qF=qF,
        qS=qS,
        rho_slow_coll=rho_slow_coll,
        mean_W=mean_W,
        p95_W=p95_W,
        p99_W=p99_W,
        slow_share=slow_share,
        residual=res,
    )


def _by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["name"]: r for r in rows}


def _plot_convergence_figure(
    sweeps_data: dict[str, Any] | None,
    r_oracle: FluidResult,
    r_floor: FluidResult,
    r_uniform: FluidResult,
    r_pruned: FluidResult,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): Finite-N DES (N=10, 20, 50) vs N -> inf Fluid Limit
    if sweeps_data is not None and "fanout_scale_ablation" in sweeps_data:
        scale_ab = sweeps_data["fanout_scale_ablation"]
        ns = [10, 20, 50]
        rows = [
            _by_name(scale_ab["fanout_N10"]),
            _by_name(scale_ab["scale_N20"]),
            _by_name(scale_ab["scale_N50"]),
        ]
        des_series = [
            ("UniformP2C (d=2)", "DES Uniform P2C (d=2)", "#d62728", "v", "-"),
            ("BG-P2C (D-UCB, d=2)", "DES BG-P2C D-UCB (d=2)", "#2ca02c", "s", "-"),
            ("OracleWeightedP2C (d=2)", "DES Oracle P2C (d=2)", "#1f77b4", "o", "-"),
        ]
        for key, label, color, marker, ls in des_series:
            means = [r[key]["p99_sojourn"]["mean"] for r in rows]
            cis = [r[key]["p99_sojourn"]["ci95"] for r in rows]
            ax1.errorbar(
                ns,
                means,
                yerr=cis,
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.8,
                capsize=3,
            )

    ax1.axhline(
        r_uniform.p99_W,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Fluid Uniform (N->inf): {r_uniform.p99_W:.2f}",
    )
    ax1.axhline(
        r_floor.p99_W,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.6,
        label=f"Fluid Sed+Floor (gamma=0.05): {r_floor.p99_W:.2f}",
    )
    ax1.axhline(
        r_oracle.p99_W,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.5,
        label=f"Fluid Oracle (N->inf): {r_oracle.p99_W:.2f}",
    )
    ax1.set_title("(a) Finite-N DES vs. N -> inf Fluid Limit (5x Skew, d=2)")
    ax1.set_xlabel("Number of Servers (N)")
    ax1.set_ylabel("p99 Sojourn Time")
    ax1.set_xticks([10, 20, 50])
    ax1.set_ylim(5, 62)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.4, loc="center right")

    # Panel (b): Fast-Pool Tail s_i^(F) vs. Proposition 2 Bounds
    idx = np.arange(1, 9)
    ax2.semilogy(
        idx,
        r_oracle.sF_prop2_loose[1:9],
        color="#ff7f0e",
        marker="^",
        linestyle=":",
        linewidth=1.7,
        label="Prop. 2 Loose Bound (1 + beta dilution)",
    )
    ax2.semilogy(
        idx,
        r_oracle.sF_prop2_tight[1:9],
        color="#9467bd",
        marker="D",
        linestyle="-.",
        linewidth=1.7,
        label="Prop. 2 Tight Bound (ceil(i/r)-1)",
    )
    ax2.semilogy(
        idx,
        np.maximum(r_oracle.sF[1:9], 1e-9),
        color="#1f77b4",
        marker="o",
        linestyle="-",
        linewidth=2.0,
        label="Exact Fluid s_i^(F) (Oracle, gamma=0)",
    )
    ax2.semilogy(
        idx,
        np.maximum(r_pruned.sF[1:9], 1e-9),
        color="#2ca02c",
        marker="s",
        linestyle="--",
        linewidth=1.7,
        label="Pruned Slow Pool (q_S=0, base-2 decay)",
    )
    ax2.axvline(5.0, color="#555555", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.text(5.12, 3e-7, "i = r = 5\n(tail regime)", fontsize=7.6, color="#444444")
    ax2.set_title("(b) Fast-Pool Queue Tail & Prop. 2 Bounds (5x Skew)")
    ax2.set_xlabel("Queue Threshold (i)")
    ax2.set_ylabel("Fast-Pool Fraction s_i^(F) (log scale)")
    ax2.set_xticks(idx)
    ax2.set_ylim(1e-8, 2.0)
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=7.4, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve N -> inf fluid limit for heterogeneous P2C.")
    parser.add_argument("--json", type=str, default="results/sweeps_20seeds.json")
    parser.add_argument("--out-fig", type=str, default="notes/figures/fig5_mean_field_convergence.png")
    args = parser.parse_args()

    r_oracle = solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.00, dispatch="sed")
    r_floor = solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.05, dispatch="sed")
    r_uniform = solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=1.00, dispatch="sq")
    r_pruned = solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.2, rho=0.80, gamma=0.00, dispatch="sed", qS_override=0.0)

    print("=== N -> inf Mean-Field vs. DES Scaling (5x Skew, alpha_S=0.3, rho=0.80) ===")
    fluid_rows = [
        ("Fluid: Oracle (gamma=0.00)", r_oracle),
        ("Fluid: Sed+Floor (gamma=0.05)", r_floor),
        ("Fluid: UniformP2C (gamma=1.00)", r_uniform),
        ("Fluid: Pruned (q_S=0.00)", r_pruned),
    ]
    for label, res in fluid_rows:
        print(
            f"{label:32s} | mean={res.mean_W:6.3f} | p95={res.p95_W:6.3f} | "
            f"p99={res.p99_W:6.3f} | slow={res.slow_share:.4f} | "
            f"rho_coll={res.rho_slow_coll:.3f} | res={res.residual:.1e}"
        )

    sweeps_data: dict[str, Any] | None = None
    json_path = Path(args.json)
    if json_path.exists():
        sweeps_data = json.loads(json_path.read_text(encoding="utf-8"))
        print("\n=== Observed DES Finite-N Progression (results/sweeps_20seeds.json) ===")
        for label, key in [
            ("N=10", "fanout_N10"),
            ("N=20", "scale_N20"),
            ("N=50", "scale_N50"),
        ]:
            by_pol = _by_name(sweeps_data["fanout_scale_ablation"][key])
            o = by_pol["OracleWeightedP2C (d=2)"]
            b = by_pol["BG-P2C (D-UCB, d=2)"]
            u = by_pol["UniformP2C (d=2)"]
            print(
                f"{label:4s} | Oracle p99={o['p99_sojourn']['mean']:5.2f}+-{o['p99_sojourn']['ci95']:.2f} "
                f"| BG-P2C p99={b['p99_sojourn']['mean']:5.2f}+-{b['p99_sojourn']['ci95']:.2f} "
                f"| Uniform p99={u['p99_sojourn']['mean']:5.2f}+-{u['p99_sojourn']['ci95']:.2f}"
            )

    print("\n=== Fast-Pool Tail vs. Proposition 2 Bounds (Oracle, gamma=0.00, 5x Skew) ===")
    print(f"{'i':>3s} | {'Exact s_i^(F)':>14s} | {'Prop 2 Tight':>14s} | {'Prop 2 Loose':>14s} | {'Pruned s_i^(F)':>14s}")
    for i in range(1, 9):
        print(
            f"{i:3d} | {r_oracle.sF[i]:14.6f} | {r_oracle.sF_prop2_tight[i]:14.6f} | "
            f"{r_oracle.sF_prop2_loose[i]:14.6f} | {r_pruned.sF[i]:14.6f}"
        )

    print("\n=== Exploration Floor gamma Sweep (10x Skew, alpha_S=0.3, rho=0.80, N -> inf) ===")
    for g in [0.00, 0.02, 0.05, 0.15, 0.30, 0.60, 0.70, 0.75, 0.80]:
        try:
            r = solve_fluid_p2c(alpha_S=0.3, mu_F=1.0, mu_S=0.1, rho=0.80, gamma=g, dispatch="sed")
            print(
                f"gamma={g:.2f} | mean={r.mean_W:6.3f} | p99={r.p99_W:7.3f} | "
                f"slow={r.slow_share:.4f} | rho_coll={r.rho_slow_coll:.3f}"
            )
        except ValueError as exc:
            print(f"gamma={g:.2f} | {exc}")

    if args.out_fig:
        out_path = Path(args.out_fig)
        _plot_convergence_figure(sweeps_data, r_oracle, r_floor, r_uniform, r_pruned, out_path)
        print(f"\nWrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
