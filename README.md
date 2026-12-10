# Bandit-Guided Power-of-$d$-Choices (BG-P2C)

Exploratory research note (notes/study.xx), discrete-event simulator, and mean-field fluid analysis for two-stage adaptive load balancing across parallel FIFO queues with unknown, heterogeneous, and non-stationary service rates $\mu_1(t), \dots, \mu_N(t)$.

## Repository Layout

- `SPEC.md`: Mathematical specification, CRN rules, `REGIME_SHIFT` processor-rate scaling, Regime A/B observability contract, and baseline definitions.
- `sim/des.py`: Virtual-time min-heap DES (`run_simulation`, `generate_trace`, `Policy`, `RegimeShift`) with $O(N)$ streaming arrivals, lazy departure deletion, and enforced probe/rate isolation.
- `sim/policies.py`: `BGP2C`, `ServiceRateEstimator` (Discounted & Sliding-Window multiplicative UCB), `UniformP2C`, `OracleWeightedP2C`, `ChoudhuryWeightedRandom`, `PeakEWMAP2C`, and `PureBandit`.
- `sim/experiments.py`: Parallel multi-seed CRN evaluation and parameter sweep runner.
- `sim/plots.py`: Generates DES study figures in `notes/figures/` from sweep JSON output.
- `scripts/mean_field_solver.py`: Vectorized RK4 Kurtz fluid-limit ($N \to \infty$) fixed-point solver, Proposition 2 dilution bound verifier, and finite-$N$ convergence plot generator (`fig5_mean_field_convergence.png`).
- `tests/`: Unit test suites (`test_des.py`, `test_baselines.py`, `test_bgp2c.py`, `test_mean_field.py`).
- `results/sweeps_20seeds.json`: Saved 20-seed benchmark results.
- `notes/`: Technical research note (`study.md`, `study.tex`) and generated figures (`figures/`).
- Companion Go L7 HTTP proxy testbed: [`BG-P2C-L7-HTTP-Proxy`](https://github.com/shantanu-urgunde-21/BG-P2C-L7-HTTP-Proxy).

## Quick Start

Requires Python 3.12+, `numpy`, and `matplotlib` (for figures).

Run the full verification test suite:

```bash
python -m unittest discover -s tests -v
```

Run the 20-seed DES benchmark suite and save JSON results:

```bash
python -m sim.experiments --seeds 20 --suite all --out-json results/sweeps_20seeds.json
```

Regenerate DES study figures and the $N \to \infty$ mean-field convergence plot:

```bash
python -m sim.plots --json results/sweeps_20seeds.json --out-dir notes/figures
python scripts/mean_field_solver.py --json results/sweeps_20seeds.json --out-fig notes/figures/fig5_mean_field_convergence.png
```
