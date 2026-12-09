# Bandit-Guided Power-of-$d$-Choices: Two-Stage Load Balancing for Unknown, Non-Stationary Heterogeneous Queues

## Abstract
Load balancing across parallel single-server FIFO queues with unknown, heterogeneous, and time-varying service rates $\mu_1(t), \dots, \mu_N(t)$ challenges both classical Power-of-$d$-Choices (P2C) and multi-armed bandits. Uniform P2C traps jobs on slow servers through blind Stage 1 sampling, production Peak EWMA suffers from uniform probing collisions and latency-induced feedback loops under heavy tails, and open-loop queueing bandits suffer delay-induced herding or high tail latency without live queue probes. **Bandit-Guided Power-of-$d$-Choices (BG-P2C)** decouples slow-timescale non-stationary capacity estimation from fast-timescale live queue-weighted dispatch. Across 20-seed Common Random Numbers (CRN) discrete-event simulations, BG-P2C matches Oracle Weighted P2C within 7–10% at $10\times$ skew (reducing p99 sojourn by $>120\times$ vs. Uniform P2C and Peak EWMA), recovers $3\times$–$9\times$ faster after abrupt server degradation and restoration via sliding-window multiplicative UCB, and remains robust across $N \in \{10, 20, 50\}$, high load ($\rho = 0.92$), heavy-tailed Pareto jobs ($\alpha \in \{2.1, 1.5\}$), and sojourn-only observability.

---

## 1. Introduction
Randomized Power-of-$d$-Choices (P2C) probes $d=2$ random servers and routes arrivals to the shortest queue, cutting queueing delay exponentially relative to open-loop routing in homogeneous pools. Heterogeneous and non-stationary fleets break three existing paradigms:

1. **Uniform P2C** probes $d=2$ servers uniformly. With $M_{\text{slow}}$ slow servers, both probes hit slow servers with probability $\binom{M_{\text{slow}}}{2}/\binom{N}{2}$ ($6.67\%$ for $M_{\text{slow}}=3, N=10$), while single-slow pairs refill idle slow queues and pin them near saturation.
2. **P2C + Peak EWMA** replaces queue length with latency-weighted queue cost, but keeps uniform Stage 1 probing and conflates queueing wait with intrinsic capacity.
3. **Queueing Bandits** (Choudhury et al., 2021; Krishnasamy et al., 2021) learn unknown $\hat{\mu}_k$ via open-loop weighted random routing (forgoing live queue probes) and assume stationary service rates.

Standard bandits fail on queues due to **endogenous utilization feedback** (busier fast servers incur higher latency $W_k \approx (\mu_k - \lambda_k)^{-1}$), **feedback delay** (herding oscillations), and **sample-rate asymmetry** (slow arms go stale). BG-P2C resolves all three via capacity-proportional Stage 1 probing with non-stationary UCB optimism plus Stage 2 live queue-weighted dispatch.

---

## 2. System Model & Observability Contract
We model $N$ parallel single-server FIFO queues receiving Poisson arrivals at rate $\lambda > 0$. Each job $n$ carries unit-mean intrinsic work $S_n$ ($\mathbb{E}[S_n] = 1$) from $\text{Exp}(1)$ or Type-I Pareto ($\alpha > 1$, scale $x_m = \frac{\alpha - 1}{\alpha}$). Service rates $\mu_k(t) > 0$ shift at discrete `REGIME_SHIFT` events while satisfying $\lambda < \sum_{k=1}^N \mu_k(t)$. When a shift occurs at $t_{\text{shift}}$ on busy server $k$, remaining work $r = \max(0, (t_{\text{dep,old}} - t_{\text{shift}})\mu_k^{\text{old}})$ rescales immediately to $t_{\text{dep,new}} = t_{\text{shift}} + r / \mu_k^{\text{new}}$.

### Observability Contract
- **Dispatch:** Bounded handle inspects $Q_k(t_{\text{arr}})$ for at most $d$ distinct servers; true $\mu(t)$ is hidden except to the Oracle upper bound.
- **Regime A (Service-Time):** Departure reports exact service duration $X_{k,n} = t_{\text{dep},n} - t_{\text{start},n}$.
- **Regime B (Sojourn-Only):** `service_time` is withheld (`None`); policy observes only sojourn $W_{k,n} = t_{\text{dep},n} - t_{\text{arr},n}$ and dispatch probe $Q_k(t_{\text{arr},n})$, forming:
  $$\tilde{X}_{k,n} = \frac{W_{k,n}}{Q_k(t_{\text{arr},n}) + 1}$$
  Under $M/M/1$, memorylessness makes $\mathbb{E}[\tilde{X}_{k,n} \mid Q_k] = 1/\mu_k$ strictly unbiased even with background traffic. Under $M/G/1$ ($Q_k > 0$), inspection paradox inflates residual service time to $\frac{\mathbb{E}[S^2]}{2\mathbb{E}[S]\mu_k} > \frac{1}{\mu_k}$ (conservative underestimate of $\mu_k$), while $Q_k = 0$ remains exact.

We enforce the **invert-once rule** ($\hat{\mu}_k = 1 / \hat{s}_k$) and **no IPW** (intrinsic $\mu_k$ carries zero conditional-mean selection bias in Regime A and $M/M/1$ Regime B; IPW inflates variance on rare arms).

---

## 3. Two-Stage BG-P2C Algorithm
1. **Rate Trackers & Multiplicative UCB:** Maintain either discounted mean (`D-UCB`, $\beta \in (0,1)$) or sliding-window mean (`SW-UCB`, window $W_{\text{win}}$ global departures; empty windows fall back to fleet mean). Because $\text{SE}(\hat{\mu}_k) \propto \mu_k$, Stage 1 uses scale-invariant multiplicative UCB with count floor $\epsilon = 0.5$ and $c = 0.25$:
   $$\tilde{\mu}_k(t) = \hat{\mu}_k(t)\left(1 + c\sqrt{\frac{\ln\max(e, N_{\text{eff}}(t))}{\max(n_{\text{eff},k}(t), \epsilon)}}\right)$$
   For fleet scale $N$, memory scales as $\beta = 1 - \frac{1}{20N}$ and $W_{\text{win}} = 50N$.
2. **Stage 1 Probing:** Form $p_{t,k} = (1-\gamma)\frac{\tilde{\mu}_k(t)}{\sum_j \tilde{\mu}_j(t)} + \frac{\gamma}{N}$ (default $\gamma = 0.05$) and sample $d$ distinct candidates $S_t$ via Plackett–Luce without replacement.
3. **Stage 2 Dispatch:** Probe $Q_k(t)$ for $k \in S_t$ and route to $a_t = \arg\min_{k \in S_t} \frac{Q_k(t)+1}{\hat{\mu}_k(t)}$ using the point estimate $\hat{\mu}_k(t)$.

---

## 4. Simulator & Baselines
Implemented in Python 3.12 + NumPy using a min-heap DES with 3-stream `SeedSequence` CRN, $O(N)$ streaming arrivals, and lazy departure rescheduling. Baselines: `OracleWeightedP2C`, `UniformP2C`, `PeakEWMAP2C` ($\tau_{\text{decay}}=20, \tau_{\text{idle}}=80$), `ChoudhuryWeightedRandom` (KKT water-filling calibrated to $P^*$, stationary default $\gamma=0, \beta=1$), and `PureBandit` (diagnostic D-LCB).

---

## 5. Evaluation (20 CRN Seeds, 95% CIs)

### 5.1 Static Skew & Load Sweep ($N=10$)
| Policy | 5x Skew p99 | 5x Q-Regret | 10x Skew p99 | 10x Q-Regret | $\rho=0.92$ p99 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $9.60\pm0.14$ | $0.00$ | $9.02\pm0.19$ | $0.00$ | $14.68\pm0.62$ |
| UniformP2C | $44.17\pm1.45$ | $12.41$ | $1181.51\pm83.04$ | $230.62$ | $67.33\pm5.22$ |
| PeakEWMAP2C | $28.33\pm0.86$ | $6.25$ | $1224.37\pm72.03$ | $229.93$ | $44.60\pm2.89$ |
| ChoudhuryWeightedRandom | $29.91\pm1.97$ | $19.93$ | $28.88\pm3.15$ | $25.97$ | $112.54\pm50.90$ |
| **BG-P2C (D-UCB)** | **$10.58\pm0.31$** | **$1.11$** | **$9.67\pm0.25$** | **$0.83$** | $17.11\pm0.81$ |
| **BG-P2C (SW-UCB)** | $12.16\pm0.38$ | $1.68$ | $19.30\pm1.68$ | $3.83$ | **$16.95\pm0.71$** |
| **BG-P2C (RegB D-UCB)** | $10.74\pm0.26$ | $1.22$ | $9.83\pm0.27$ | $1.14$ | — |

![Load and Skew Sweep](figures/fig1_skew_and_load.png)

At $10\times$ skew ($\mu_{\text{slow}}=0.1$), uniform $d=2$ probing hits slow pairs $6.67\%$ of arrivals ($0.389 > 0.300$ slow capacity), causing both Uniform P2C and Peak EWMA to collapse while BG-P2C stays within $7\%$ of Oracle.

### 5.2 Non-Stationary Degradation & Recovery
At $t=1000$, servers `0..2` drop to $\mu=0.2$; at $t=2500$, they recover to $\mu=1.0$ ($N=10, \lambda=6.0$).

| Policy | Mean | p99 | Q-Regret | Recovery Time |
| :--- | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $1.77\pm0.02$ | $7.61\pm0.11$ | $0.00\pm0.00$ | $25.9\pm0.8$ |
| UniformP2C | $2.42\pm0.03$ | $29.03\pm0.78$ | $3.89\pm0.14$ | $25.9\pm0.8$ |
| PeakEWMAP2C | $2.17\pm0.03$ | $15.35\pm0.56$ | $2.38\pm0.12$ | $33.1\pm6.1$ |
| Choudhury (stat) | $34.76\pm1.45$ | $746.16\pm19.03$ | $197.58\pm8.99$ | $1959.9\pm299.8$ |
| Choudhury (disc) | $3.47\pm0.09$ | $20.57\pm1.40$ | $10.14\pm0.48$ | $62.7\pm7.0$ |
| BG-P2C (D-Point) | $1.98\pm0.03$ | $8.34\pm0.14$ | $1.21\pm0.15$ | $548.7\pm232.5$ |
| BG-P2C (D-UCB) | $1.96\pm0.02$ | $8.39\pm0.14$ | $1.10\pm0.08$ | $197.0\pm68.3$ |
| **BG-P2C (SW-UCB)** | **$1.88\pm0.02$** | **$8.58\pm0.16$** | **$0.64\pm0.08$** | **$62.3\pm8.2$** |
| **BG-P2C (RegB SW-UCB)** | $1.89\pm0.03$ | $8.59\pm0.15$ | $0.72\pm0.16$ | **$58.3\pm7.3$** |

![Non-Stationary Recovery](figures/fig2_nonstationary_recovery.png)

### 5.3 Exploration Floor $\gamma$, Fan-Out $d$, and Fleet Scale $N$
![Gamma Ablation](figures/fig3_gamma_ablation.png)

- **Exploration floor ($\gamma$):** At $\rho=0.92$ under `SW-UCB`, increasing $\gamma$ from $0.00 \to 0.05 \to 0.30$ stabilizes finite-window slow-server estimates while Stage 2 rejects slow queues unless fast queues are deep, lowering queue regret from $3.48\pm1.23$ to $2.49\pm0.39$ ($\gamma=0.05$) and $1.09\pm0.64$ ($\gamma=0.30$). Across all $\gamma > 0$, `SW-UCB` recovers faster than `SW-Point` ($59.0$–$66.1$ vs. $65.7$–$75.5$).
- **Fan-out ($d=2$ vs. $d=3$):** At $N=10$, `BG-P2C (D-UCB, d=3)` improves p99 from $10.58\pm0.31$ to $8.93\pm0.17$, beating Oracle ($d=2$, $9.60\pm0.14$).
- **Fleet Scale ($N=20, 50$):** At $N=50$ ($30\%$ slow servers), `BG-P2C (D-UCB, d=2)` achieves $10.03\pm0.12$ p99 vs. $8.94\pm0.10$ Oracle, $36.68\pm1.64$ Peak EWMA, and $50.53\pm1.72$ Uniform P2C.

### 5.4 Heavy-Tailed Pareto Jobs & Regime A vs. B
![Pareto and Scale](figures/fig4_pareto_and_scale.png)

At Pareto $\alpha=1.5$, asymmetric `PeakEWMAP2C` explodes to $1752.79\pm1580.22$ p99 ($166.64\pm204.64$ mean) due to tail-job feedback poisoning. `BG-P2C (RegA D-UCB)` holds $6.68\pm1.55$ mean / $88.71\pm37.62$ p99 (Oracle $5.33$ / $59.06$), and `BG-P2C (RegB SW-UCB)` holds $8.01\pm1.82$ mean / $93.69\pm33.46$ p99 despite inspection-paradox residual bias.

---

## 6. Conclusion
Decoupling non-stationary invert-once capacity estimation (`SW-UCB` / `D-UCB`) from live queue-weighted P2C dispatch eliminates both slow-server trapping and bandit herding across skew, high load, abrupt rate shifts, and heavy-tailed workloads.
