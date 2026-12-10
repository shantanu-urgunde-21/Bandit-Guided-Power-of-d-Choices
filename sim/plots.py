"""Generate publication figures for BG-P2C from 20-seed sweep JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["name"]: r for r in rows}


def _plot_fig1_skew_and_load(data: dict[str, Any], out_path: Path) -> None:
    load = data["load_sweep"]
    rhos = [0.60, 0.80, 0.92]
    rho_keys = ["0.60", "0.80", "0.92"]
    policies_load = [
        ("OracleWeightedP2C", "Oracle Weighted P2C", "#1f77b4", "o", "-"),
        ("BG-P2C (D-UCB)", "BG-P2C (D-UCB)", "#2ca02c", "s", "-"),
        ("BG-P2C (RegB D-UCB)", "BG-P2C (RegB D-UCB)", "#98df8a", "P", ":"),
        ("BG-P2C (SW-UCB)", "BG-P2C (SW-UCB)", "#17becf", "^", "--"),
        ("PeakEWMAP2C", "P2C + Peak EWMA", "#ff7f0e", "D", "-."),
        ("UniformP2C", "Uniform P2C", "#d62728", "v", ":"),
        ("ChoudhuryWeightedRandom", "Choudhury et al.", "#9467bd", "x", "--"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for key, label, color, marker, ls in policies_load:
        means = [_by_name(load[rk])[key]["p99_sojourn"]["mean"] for rk in rho_keys]
        cis = [_by_name(load[rk])[key]["p99_sojourn"]["ci95"] for rk in rho_keys]
        ax1.errorbar(
            rhos,
            means,
            yerr=cis,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.8,
            capsize=3,
        )
    ax1.set_title("(a) Load Sweep (5x Skew, N=10)")
    ax1.set_xlabel("System Load ($\\rho$)")
    ax1.set_ylabel("p99 Sojourn Time")
    ax1.set_xticks(rhos)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left")

    skew = data["skew_sweep"]
    policies_skew = [
        ("OracleWeightedP2C", "Oracle"),
        ("BG-P2C (D-UCB)", "BG-P2C\n(D-UCB)"),
        ("BG-P2C (RegB D-UCB)", "BG-P2C\n(RegB)"),
        ("BG-P2C (SW-UCB)", "BG-P2C\n(SW-UCB)"),
        ("PeakEWMAP2C", "Peak\nEWMA"),
        ("UniformP2C", "Uniform\nP2C"),
        ("ChoudhuryWeightedRandom", "Choudhury"),
    ]
    x = np.arange(len(policies_skew))
    w = 0.36
    m5 = [_by_name(skew["5x_skew"])[k]["p99_sojourn"]["mean"] for k, _ in policies_skew]
    c5 = [_by_name(skew["5x_skew"])[k]["p99_sojourn"]["ci95"] for k, _ in policies_skew]
    m10 = [_by_name(skew["10x_skew"])[k]["p99_sojourn"]["mean"] for k, _ in policies_skew]
    c10 = [_by_name(skew["10x_skew"])[k]["p99_sojourn"]["ci95"] for k, _ in policies_skew]

    ax2.bar(x - w / 2, m5, w, yerr=c5, label="5x Skew ($\\mu_{slow}=0.2$)", color="#4c72b0", capsize=2.5)
    ax2.bar(x + w / 2, m10, w, yerr=c10, label="10x Skew ($\\mu_{slow}=0.1$)", color="#dd8452", capsize=2.5)
    ax2.set_yscale("log")
    ax2.set_title("(b) Static Skew Comparison ($\\rho=0.80$, log scale)")
    ax2.set_ylabel("p99 Sojourn Time (log)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in policies_skew], fontsize=7.5)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig2_nonstationary(data: dict[str, Any], out_path: Path) -> None:
    rows = _by_name(data["nonstationary_sweep"])
    order = [
        ("OracleWeightedP2C", "Oracle P2C", "#1f77b4"),
        ("BG-P2C (SW-UCB)", "BG-P2C (SW-UCB)", "#17becf"),
        ("BG-P2C (RegB SW-UCB)", "BG-P2C (RegB SW)", "#2ca02c"),
        ("BG-P2C (D-UCB)", "BG-P2C (D-UCB)", "#66c2a5"),
        ("BG-P2C (D-Point)", "BG-P2C (D-Point)", "#a6d854"),
        ("PeakEWMAP2C", "P2C + Peak EWMA", "#ff7f0e"),
        ("UniformP2C", "Uniform P2C", "#d62728"),
        ("Choudhury (disc)", "Choudhury (Disc.)", "#9467bd"),
        ("Choudhury (stat)", "Choudhury (Stat.)", "#8c564b"),
    ]
    y = np.arange(len(order))
    labels = [lbl for _, lbl, _ in order]
    colors = [col for _, _, col in order]

    p99_m = [rows[k]["p99_sojourn"]["mean"] for k, _, _ in order]
    p99_c = [rows[k]["p99_sojourn"]["ci95"] for k, _, _ in order]
    rec_m = [rows[k]["recovery_time"]["mean"] for k, _, _ in order]
    rec_c = [rows[k]["recovery_time"]["ci95"] for k, _, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)

    ax1.barh(y, p99_m, xerr=p99_c, color=colors, capsize=2.5)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("p99 Sojourn Time (log scale)")
    ax1.set_title("(a) Tail Latency Across Shifts")
    ax1.grid(True, axis="x", alpha=0.3)

    ax2.barh(y, rec_m, xerr=rec_c, color=colors, capsize=2.5)
    ax2.set_xscale("log")
    ax2.set_xlabel("Post-Recovery Time (virtual time units, log)")
    ax2.set_title("(b) Recovery Time After t=2500 Restoration")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig3_gamma_ablation(data: dict[str, Any], out_path: Path) -> None:
    gammas = [0.00, 0.02, 0.05, 0.15, 0.30, 0.60, 0.85, 1.00]
    ticks = [0.00, 0.15, 0.30, 0.60, 0.85, 1.00]
    skew10 = _by_name(data["gamma_ablation"]["skew_10x_rho080"])
    ns = _by_name(data["gamma_ablation"]["nonstationary_recovery"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for variant, label, color, marker, ls in (
        ("D-UCB", "BG-P2C (D-UCB)", "#2ca02c", "s", "-"),
        ("SW-UCB", "BG-P2C (SW-UCB)", "#17becf", "o", "--"),
    ):
        p99_m = [skew10[f"BG-P2C ({variant}, g={g:.2f})"]["p99_sojourn"]["mean"] for g in gammas]
        p99_c = [skew10[f"BG-P2C ({variant}, g={g:.2f})"]["p99_sojourn"]["ci95"] for g in gammas]
        ax1.errorbar(
            gammas, p99_m, yerr=p99_c, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, capsize=3
        )

    oracle_p99 = skew10["OracleWeightedP2C"]["p99_sojourn"]["mean"]
    ax1.axhline(oracle_p99, color="#1f77b4", linestyle="--", linewidth=1.4, label="Oracle p99")
    ax1.axvline(0.883, color="#d62728", linestyle=":", linewidth=1.6, label="Prop. 1 Cliff ($\\gamma^*\\approx 0.88$)")
    ax1.set_yscale("log")
    ax1.set_title("(a) 10x Skew Tail Latency vs. $\\gamma$ ($\\rho=0.80$)")
    ax1.set_xlabel("Exploration Floor ($\\gamma$)")
    ax1.set_ylabel("p99 Sojourn Time (log)")
    ax1.set_xticks(ticks)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.8, loc="upper left")

    for variant, label, color, marker, ls in (
        ("D-Point", "BG-P2C (D-Point)", "#ff7f0e", "D", "-."),
        ("D-UCB", "BG-P2C (D-UCB)", "#2ca02c", "s", "-"),
        ("SW-UCB", "BG-P2C (SW-UCB)", "#17becf", "o", "--"),
    ):
        rec_m = [ns[f"BG-P2C ({variant}, g={g:.2f})"]["recovery_time"]["mean"] for g in gammas]
        rec_c = [ns[f"BG-P2C ({variant}, g={g:.2f})"]["recovery_time"]["ci95"] for g in gammas]
        ax2.errorbar(
            gammas, rec_m, yerr=rec_c, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, capsize=3
        )

    oracle_rec = ns["OracleWeightedP2C"]["recovery_time"]["mean"]
    ax2.axhline(oracle_rec, color="#1f77b4", linestyle="--", linewidth=1.4, label="Oracle Recovery")
    ax2.set_yscale("log")
    ax2.set_title("(b) Non-Stationary Recovery Time vs. $\\gamma$")
    ax2.set_xlabel("Exploration Floor ($\\gamma$)")
    ax2.set_ylabel("Post-Shift Recovery Time (log)")
    ax2.set_xticks(ticks)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_fig4_pareto_and_scale(data: dict[str, Any], out_path: Path) -> None:
    pareto = data["pareto_ablation"]
    policies_p = [
        ("OracleWeightedP2C", "Oracle"),
        ("BG-P2C (RegA D-UCB)", "BG-P2C\nRegA D"),
        ("BG-P2C (RegB D-UCB)", "BG-P2C\nRegB D"),
        ("BG-P2C (RegA SW-UCB)", "BG-P2C\nRegA SW"),
        ("BG-P2C (RegB SW-UCB)", "BG-P2C\nRegB SW"),
        ("UniformP2C", "Uniform\nP2C"),
        ("PeakEWMAP2C", "Peak\nEWMA"),
    ]
    x = np.arange(len(policies_p))
    w = 0.36
    p21_m = [_by_name(pareto["pareto_alpha_2.1"])[k]["p99_sojourn"]["median"] for k, _ in policies_p]
    p21_iqr = [_by_name(pareto["pareto_alpha_2.1"])[k]["p99_sojourn"]["iqr"] / 2.0 for k, _ in policies_p]
    p15_m = [_by_name(pareto["pareto_alpha_1.5"])[k]["p99_sojourn"]["median"] for k, _ in policies_p]
    p15_iqr = [_by_name(pareto["pareto_alpha_1.5"])[k]["p99_sojourn"]["iqr"] / 2.0 for k, _ in policies_p]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.bar(x - w / 2, p21_m, w, yerr=p21_iqr, label="Pareto $\\alpha=2.1$", color="#4c72b0", capsize=2.5)
    ax1.bar(x + w / 2, p15_m, w, yerr=p15_iqr, label="Pareto $\\alpha=1.5$", color="#c44e52", capsize=2.5)
    ax1.set_yscale("log")
    ax1.set_title("(a) Pareto Heavy Tails: Median p99 ($\\pm$IQR/2)")
    ax1.set_ylabel("Median p99 Sojourn Time (log)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in policies_p], fontsize=7.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    n10 = _by_name(data["fanout_scale_ablation"]["fanout_N10"])
    n20 = _by_name(data["fanout_scale_ablation"]["scale_N20"])
    n50 = _by_name(data["fanout_scale_ablation"]["scale_N50"])
    scales = [10, 20, 50]
    scale_rows = [n10, n20, n50]

    scale_lines = [
        ("OracleWeightedP2C (d=3)", "Oracle (d=3)", "#1f77b4", "^", "--"),
        ("BG-P2C (D-UCB, d=3)", "BG-P2C (D-UCB, d=3)", "#17becf", "^", "-"),
        ("OracleWeightedP2C (d=2)", "Oracle (d=2)", "#1f77b4", "o", ":"),
        ("BG-P2C (D-UCB, d=2)", "BG-P2C (D-UCB, d=2)", "#2ca02c", "s", "-"),
        ("PeakEWMAP2C (d=2)", "Peak EWMA (d=2)", "#ff7f0e", "D", "-."),
        ("UniformP2C (d=2)", "Uniform P2C (d=2)", "#d62728", "v", ":"),
    ]
    for key, label, color, marker, ls in scale_lines:
        means = [sr[key]["p99_sojourn"]["mean"] for sr in scale_rows]
        cis = [sr[key]["p99_sojourn"]["ci95"] for sr in scale_rows]
        ax2.errorbar(
            scales, means, yerr=cis, label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, capsize=3
        )
    ax2.set_title("(b) Fleet Scale ($N$) & Probe Fan-Out ($d$)")
    ax2.set_xlabel("Number of Servers ($N$)")
    ax2.set_ylabel("p99 Sojourn Time")
    ax2.set_xticks(scales)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.3, loc="center right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots(json_path: Path, out_dir: Path) -> list[Path]:
    """Read sweeps JSON and write all 4 publication figures to out_dir."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        out_dir / "fig1_skew_and_load.png",
        out_dir / "fig2_nonstationary_recovery.png",
        out_dir / "fig3_gamma_ablation.png",
        out_dir / "fig4_pareto_and_scale.png",
    ]
    _plot_fig1_skew_and_load(data, outputs[0])
    _plot_fig2_nonstationary(data, outputs[1])
    _plot_fig3_gamma_ablation(data, outputs[2])
    _plot_fig4_pareto_and_scale(data, outputs[3])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BG-P2C paper figures from JSON.")
    parser.add_argument("--json", type=str, default="results/sweeps_20seeds.json")
    parser.add_argument("--out-dir", type=str, default="paper/figures")
    args = parser.parse_args()
    paths = generate_all_plots(Path(args.json), Path(args.out_dir))
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
