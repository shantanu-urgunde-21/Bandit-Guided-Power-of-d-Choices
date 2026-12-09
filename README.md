# Bandit-Guided Power-of-$d$-Choices (BG-P2C)

Two-stage adaptive load-balancing policy and virtual-time discrete-event simulator for parallel FIFO queues with unknown, heterogeneous, and non-stationary service rates $\mu_1(t), \dots, \mu_N(t)$.

## Repository Layout

- `SPEC.md`: Mathematical specification, CRN rules, `REGIME_SHIFT` processor-rate scaling, Regime A/B observability contract, and baseline definitions.
- `sim/des.py`: Virtual-time min-heap DES (`run_simulation`, `generate_trace`, `Policy`, `RegimeShift`) with $O(N)$ streaming arrivals, lazy departure deletion, and enforced probe/rate isolation.
- `sim/policies.py`: `BGP2C`, `ServiceRateEstimator` (Discounted & Sliding-Window multiplicative UCB), `UniformP2C`, `OracleWeightedP2C`, `ChoudhuryWeightedRandom`, `PeakEWMAP2C`, and `PureBandit`.
- `sim/experiments.py`: Parallel multi-seed CRN evaluation and Week 3/4 sweep runner.
- `sim/plots.py`: Generates publication figures in `paper/figures/` from sweep JSON output.
- `tests/`: Unit test suites (`test_des.py`, `test_baselines.py`, `test_bgp2c.py`).
- `results/sweeps_20seeds.json`: Saved 20-seed benchmark results.
- `paper/`: Workshop paper draft (`paper.tex`, `paper.md`) and generated figures.

## Quick Start

Requires Python 3.12+, `numpy`, and `matplotlib` (for figures).

Run the full verification test suite:
```bash
python -m unittest discover -s tests -v
```

Run the 20-seed benchmark suite and save JSON results:
```bash
python -m sim.experiments --seeds 20 --suite all --out-json results/sweeps_20seeds.json
```

Regenerate paper figures from JSON:
```bash
python -m sim.plots --json results/sweeps_20seeds.json --out-dir paper/figures
```
