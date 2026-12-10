# Bandit-Guided Power-of-$d$-Choices: Two-Stage Load Balancing for Unknown, Non-Stationary Heterogeneous Queues

## Abstract
Load balancing across parallel single-server FIFO queues with unknown, heterogeneous, and time-varying service rates $\mu_1(t), \dots, \mu_N(t)$ challenges both classical Power-of-$d$-Choices (P2C) and multi-armed bandits. Uniform P2C traps jobs on slow servers through blind Stage 1 sampling, production Peak EWMA suffers from uniform probing collisions and latency-induced feedback loops under heavy tails, and open-loop queueing bandits suffer delay-induced herding or high tail latency without live queue probes. **Bandit-Guided Power-of-$d$-Choices (BG-P2C)** decouples slow-timescale non-stationary capacity estimation from fast-timescale live queue-weighted dispatch. Across 20-seed Common Random Numbers (CRN) discrete-event simulations, BG-P2C stays within $7$–$10\%$ of Oracle Weighted P2C at $10\times$ skew (reducing p99 sojourn by $>120\times$ vs. Uniform P2C and Peak EWMA), recovers $3.2\times$–$8.8\times$ faster after abrupt server degradation and restoration via sliding-window multiplicative UCB, and remains robust across $N \in \{10, 20, 50\}$, high load ($\rho = 0.92$), heavy-tailed Pareto jobs ($\alpha \in \{2.1, 1.5\}$), and sojourn-only observability.

---

## 1. Introduction
Randomized Power-of-$d$-Choices (P2C) load balancers probe $d=2$ random servers and route arrivals to the shortest queue, cutting queueing delay exponentially relative to open-loop routing in homogeneous pools. Real server clusters, however, exhibit persistent heterogeneity (mixed hardware SKUs) and abrupt non-stationary capacity shifts (noisy neighbors, thermal throttling, and recovery). Standard multi-armed bandits fail directly on queues due to three structural obstacles:

1. **Endogenous Utilization Feedback:** Routing more arrivals to a fast server raises its utilization $\rho_k = \lambda_k / \mu_k$ and queueing latency ($\mathbb{E}[W_k] \approx (\mu_k - \lambda_k)^{-1}$); optimizing raw end-to-end latency mistakenly penalizes fast servers for being busy.
2. **Feedback Delay & Herding:** Under completion-time lag $\Delta$, deterministic bandit selection herds arrivals onto a single arm before delayed departures reflect congestion, triggering severe latency oscillations.
3. **Sample-Rate Asymmetry:** Stage 2 queue-weighted routing naturally starves slow servers of completions, causing slow-server rate estimates to go stale without active exploration.

BG-P2C resolves these issues by pairing capacity-proportional non-stationary Stage 1 probing (with multiplicative UCB optimism and exploration floor $\gamma$) with Stage 2 live queue-weighted dispatch using point rate estimates.

---

## 2. Related Work
- **Supermarket & Heterogeneous P2C Theory:** Mitzenmacher (2001) established the double-exponential queue-length decay of uniform P2C in homogeneous systems and analyzed stale-information herding. Subsequent fluid and mean-field studies (Foss & Chernova, 1998; Mukhopadhyay et al., 2015) showed that blind uniform probing in heterogeneous systems causes instability or severe tail inflation when slow servers are over-sampled, motivating capacity-weighted routing when rates $\mu_k$ are known a priori.
- **Production Latency-Weighted Probing:** Linkerd and Twitter Finagle combine uniform $d=2$ probing with Peak EWMA (an asymmetric exponentially weighted moving average of observed latency with idle decay). Prequal (Wydrowski et al., 2024) demonstrates that latency-based routing can sinkhole or amplify tail spikes under bursty/heavy-tailed load and advocates direct requests-in-flight (RIF) probing.
- **Queueing Bandits & Non-Stationary UCB:** Krishnasamy et al. (2021) and Choudhury et al. (2021) learn unknown service rates online via open-loop weighted random routing (forgoing live queue probes) and assume stationary rates. Garivier & Moulines (2008) introduced Discounted-UCB (`D-UCB`) and Sliding-Window UCB (`SW-UCB`) for abrupt non-stationary rewards, which we adapt to invert-once queueing rate estimation.

---

## 3. System Model & Observability Contract
We model $N$ parallel single-server non-preemptive FIFO queues indexed $k \in \{1, \dots, N\}$ receiving Poisson arrivals at total rate $\lambda > 0$. Each job $n$ carries unit-mean intrinsic work $S_n$ ($\mathbb{E}[S_n] = 1$), drawn either from $\text{Exp}(1)$ or Type-I Pareto ($\alpha > 1$, scale $x_m = \frac{\alpha - 1}{\alpha}$). Server $k$ processes work at piecewise-constant rate $\mu_k(t) > 0$, changing only at discrete `REGIME_SHIFT` events while maintaining global stability $\lambda < \sum_{k=1}^N \mu_k(t)$.

When a rate shift occurs at $t_{\text{shift}}$ on a busy server $k$ scheduled to depart at $t_{\text{dep,old}}$, remaining work $r = \max(0, (t_{\text{dep,old}} - t_{\text{shift}})\mu_k^{\text{old}})$ is rescaled immediately to depart at:
$$t_{\text{dep,new}} = t_{\text{shift}} + \frac{r}{\mu_k^{\text{new}}}.$$

### 3.1 Structural Observability Contract
The simulator enforces strict separation between policy inputs and ground truth:
- **At Dispatch:** A policy may inspect live queue lengths $Q_k(t_{\text{arr}})$ (in-service plus waiting jobs immediately prior to arrival) for at most $d$ distinct servers; exceeding $d$ raises a runtime violation. Ground-truth rates $\mu(t)$ are hidden except to the Oracle upper bound.
- **At Departure — Regime A (Service-Time):** Policy observes exact realized service duration $X_{k,n} = t_{\text{dep},n} - t_{\text{start},n}$.
- **At Departure — Regime B (Sojourn-Only):** Realized service time is withheld (`None`); policy observes only end-to-end sojourn time $W_{k,n} = t_{\text{dep},n} - t_{\text{arr},n}$ alongside its dispatch-time probe $Q_k(t_{\text{arr},n})$.

### 3.2 Regime B Estimation, Invert-Once Rule, and No IPW
Rather than relying on single-dispatcher Lindley inter-departure reconstruction (which recovers $X_{k,n}$ exactly and collapses Regime B back into Regime A whenever there is no background traffic), Regime B forms the queue-normalized service-time proxy:
$$\tilde{X}_{k,n} = \frac{W_{k,n}}{Q_k(t_{\text{arr},n}) + 1}.$$
Its behavior separates sharply by workload tail class:
- **$M/M/1$ (Exponential):** By memorylessness, the active job's residual service time has mean $1/\mu_k$, so $\mathbb{E}[\tilde{X}_{k,n} \mid Q_k(t_{\text{arr},n})] = 1/\mu_k$ is strictly unbiased even under unobserved background traffic.
- **$M/G/1$ Finite-Variance Heavy Tails ($\alpha > 2$, e.g., $\alpha = 2.1$):** When $Q_k(t_{\text{arr},n}) > 0$, the inspection paradox inflates expected residual service time to $\frac{\mathbb{E}[S^2]}{2\mathbb{E}[S]\mu_k} = \frac{(\alpha - 1)^2}{2\alpha(\alpha - 2)\mu_k}$ ($2.88/\mu_k$ at $\alpha = 2.1$), causing $\tilde{X}_{k,n}$ to conservatively underestimate $\mu_k$, while empty-queue arrivals ($Q_k = 0$) remain exact.
- **$M/G/1$ Infinite-Variance Heavy Tails ($1 < \alpha \le 2$, e.g., $\alpha = 1.5$):** $\mathbb{E}[S^2] = \infty$, so expected residual service time diverges and cross-seed sample means converge to an $\alpha$-stable law rather than a Gaussian CLT limit. We therefore report non-parametric across-seed **median [IQR]** alongside **mean $\pm$ 95% CI** for Pareto evaluations.

We enforce two estimator invariants: (1) **Invert once**—maintain a non-stationary mean $\hat{s}_k(t)$ over samples $Y_{k,m} \in \{X_{k,m}, \tilde{X}_{k,m}\}$ and set $\hat{\mu}_k(t) = 1/\hat{s}_k(t)$ rather than averaging $1/Y_{k,m}$; (2) **No IPW**—because $\mu_k$ is an intrinsic server property independent of dispatch choice, $\mathbb{E}[Y_{k,m} \mid a_t = k] = 1/\mu_k$ carries zero conditional-mean selection bias in Regime A and $M/M/1$ Regime B, whereas IPW inflates variance on rarely sampled slow arms.

---

## 4. Two-Stage BG-P2C & Collision Instability

### 4.1 Non-Stationary Trackers & Multiplicative UCB
We study two trackers indexed by global departure count $m$:
- **D-UCB ($\beta \in (0, 1)$):** Maintains an underflow-safe running mean $\hat{s}_k$ and lazily decayed effective count $n_{\text{eff},k} \leftarrow \beta^{\Delta m} n_{\text{eff},k}$ in $O(1)$ per departure.
- **SW-UCB (window $W_{\text{win}}$):** Averages arm $k$'s samples within the most recent $W_{\text{win}}$ global departures. If arm $k$'s window empties ($n_{\text{eff},k} = 0$), $\hat{s}_k$ reverts to the active fleet mean until re-sampled.

By delta-method inversion of $\hat{s}_k$, $\text{SE}(\hat{\mu}_k) \propto \mu_k$, so an additive UCB radius over-inflates slow servers relative to fast ones. We use a scale-invariant multiplicative UCB score with count floor $\epsilon = 0.5$ and exploration constant $c = 0.25$:
$$\tilde{\mu}_k(t) = \hat{\mu}_k(t)\left(1 + c\sqrt{\frac{\ln \max(e, N_{\text{eff}}(t))}{\max(n_{\text{eff}, k}(t), \epsilon)}}\right), \quad N_{\text{eff}}(t) = \sum_{j=1}^N n_{\text{eff},j}(t).$$
For fleet scaling across $N$, memory scales linearly with $N$ ($\beta = 1 - \frac{1}{20N}$, $W_{\text{win}} = 50N$).

### 4.2 Stage 1 Probing, Stage 2 Dispatch, & Collision Bound
1. **Stage 1:** Form $p_{t,k} = (1 - \gamma)\frac{\tilde{\mu}_k(t)}{\sum_{j=1}^N \tilde{\mu}_j(t)} + \frac{\gamma}{N}$ with exploration floor $\gamma \in [0, 1]$ (default $\gamma = 0.05$), and sample $d$ distinct candidates $S_t$ sequentially without replacement (Plackett–Luce).
2. **Stage 2:** Probe $Q_k(t)$ only for $k \in S_t$, and dispatch using the point estimate $\hat{\mu}_k(t)$ (keeping UCB out of $\arg\min$ to avoid overloading uncertain slow arms near saturation):
$$a_t = \arg\min_{k \in S_t} \frac{Q_k(t) + 1}{\hat{\mu}_k(t)}.$$

**Proposition 1 (Slow-Set Collision Instability of Stage-1 Probing).** *Let $\mathcal{S}_{\text{slow}} \subset \{1, \dots, N\}$ contain $M_{\text{slow}} \ge d$ slow servers with total capacity $\mu_{\text{slow}}^{\text{tot}} = \sum_{k \in \mathcal{S}_{\text{slow}}} \mu_k$. Under Stage 1 sampling without replacement with exploration floor $\gamma \in [0, 1]$, every arrival lands exclusively inside $\mathcal{S}_{\text{slow}}$ ($S_t \subseteq \mathcal{S}_{\text{slow}}$) with probability at least:*
$$P_{\text{coll}}(\gamma) \ge \prod_{r=0}^{d-1} \frac{\gamma(M_{\text{slow}} - r)}{N - r\gamma},$$
*which equals $\binom{M_{\text{slow}}}{d}/\binom{N}{d}$ under uniform probing ($\gamma = 1$). Whenever $\lambda \cdot P_{\text{coll}}(\gamma) \ge \mu_{\text{slow}}^{\text{tot}}$, the slow subset is transient/unstable regardless of Stage 2 queue comparison.*

*Proof sketch.* Because $p_{t,k} \ge \gamma/N$ for every $k \in \mathcal{S}_{\text{slow}}$, after $r$ slow draws the remaining total probability mass is at most $1 - r\gamma/N = (N - r\gamma)/N$ while remaining slow mass is at least $\gamma(M_{\text{slow}} - r)/N$. Multiplying conditional draw bounds over $r = 0, \dots, d-1$ yields the product bound. When $S_t \subseteq \mathcal{S}_{\text{slow}}$, Stage 2 must pick a server in $\mathcal{S}_{\text{slow}}$, imposing an unavoidable arrival rate $\ge \lambda P_{\text{coll}}(\gamma)$ onto $\mathcal{S}_{\text{slow}}$. $\square$

For $N=10, M_{\text{slow}}=3, \mu_{\text{slow}}=0.1, d=2, \rho=0.80$ ($\lambda = 5.84, \mu_{\text{slow}}^{\text{tot}} = 0.30$), uniform probing ($\gamma = 1$) forces $5.84 \times \frac{3\cdot 2}{10\cdot 9} = 0.389 > 0.300$ onto slow servers, while the lower bound hits $\mu_{\text{slow}}^{\text{tot}}$ at critical floor $\gamma^* \approx 0.883$ ($\approx 0.83$–$0.85$ when including Stage 1's small positive weight on slow servers).

---

## 5. Simulator, Baselines, & Metric Definitions
Implemented in Python 3.12 + NumPy using a virtual-time min-heap DES (`heapq`) with 3-stream `SeedSequence` CRN, $O(N)$ streaming arrivals, and lazy versioned departure rescheduling. We compare BG-P2C against five baselines:
1. **Oracle Weighted P2C:** Ground-truth $\mu_k(t)$ in Stage 1 ($\gamma = 0$) and Stage 2.
2. **Uniform P2C:** Uniform $d$-probing, $\arg\min Q_k(t)$.
3. **P2C + Peak EWMA:** Uniform $d$-probing with cost $L_k^{\text{PEWMA}}(t)(Q_k(t)+1)$, asymmetric EWMA update, and idle decay. To avoid an under-tuned baseline, we grid-tuned $(\tau_{\text{decay}}, \tau_{\text{idle}})$ on static $5\times$ skew over $\tau_{\text{decay}} \in [5, 20], \tau_{\text{idle}} \in [20, 100]$, selecting $(\tau_{\text{decay}} = 20, \tau_{\text{idle}} = 80)$, which lowers Peak EWMA p99 from $0.93\times$ to $0.64\times$ `UniformP2C` while preserving post-shift recovery.
4. **Choudhury et al. (2021):** Open-loop (`max_probes=0`) KKT water-filling $p_k \propto \max(0, \tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k})$ solving $\sum_k (\tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k}) = \lambda$ (stationary default $\gamma=0, \beta=1$ calibrated to $P^*$; configurable $\gamma=0.05, \beta=0.995$ discounted variant).
5. **Pure Non-Stationary Bandit (`PureBandit`, Diagnostic):** Open-loop D-LCB over sojourn times (`max_probes=0`).

### Evaluation Metrics
All experiments average 20 CRN seeds over post-warmup jobs ($25{,}000$ jobs with $5{,}000$ warmup for static sweeps; $30{,}000$ with $2{,}000$ warmup for non-stationary sweeps).
- **Queue-Length Regret ($R(T)$):** Exact event-integrated time-average excess in-system jobs relative to `OracleWeightedP2C (d=2)` after warmup start $t_0$:
  $$R(T) = \frac{1}{T - t_0}\int_{t_0}^T \sum_{k=1}^N \big(Q_k^\pi(t) - Q_k^{\text{Oracle}}(t)\big)\,dt.$$
- **Post-Shift Recovery Time (`RecTime`):** Given restoration time $t_{\text{rec}}$ and restored server set $\mathcal{R}$, let $I_n = \mathbf{1}[a_n \in \mathcal{R}]$ over arrivals $t_n \ge t_{\text{rec}}$ and rolling share $\bar{I}_m = \frac{1}{M}\sum_{j=m}^{m+M-1} I_j$ with window $M = 300$ arrivals. `RecTime` is $t_{m^* + \lfloor M/2 \rfloor} - t_{\text{rec}}$ at the first window index $m^*$ with $\bar{I}_{m^*} \ge \theta$ ($\theta = 0.24$, i.e., $80\%$ of the ideal $0.30$ share). Because the metric reports the window midpoint, even an instantaneous Oracle faces a deterministic measurement floor of $\frac{M/2}{\lambda} = \frac{150}{6.0} = 25.0$ virtual time units (`25.9±0.8` empirically).

---

## 6. Evaluation (20 CRN Seeds, 95% CIs)

### 6.1 Static Skew, Load Sweep, & Diagnostic Herding

| Policy | 5x Skew ($\rho=0.80$) p99 | 10x Skew ($\rho=0.80$) p99 | $\rho=0.60$ p99 | $\rho=0.92$ p99 | $\rho=0.92$ Q-Regret |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $9.60\pm0.14$ | $9.02\pm0.19$ | $6.95\pm0.08$ | $14.68\pm0.62$ | $0.00\pm0.00$ |
| UniformP2C | $44.17\pm1.45$ | $1181.51\pm83.04$ | $29.42\pm0.67$ | $67.33\pm5.22$ | $18.81\pm1.12$ |
| PeakEWMAP2C | $28.33\pm0.86$ | $1224.37\pm72.03$ | $20.14\pm0.40$ | $44.60\pm2.89$ | $9.53\pm0.85$ |
| ChoudhuryWeightedRandom | $29.91\pm1.97$ | $28.88\pm3.15$ | $13.37\pm0.36$ | $112.54\pm50.90$ | $73.51\pm10.92$ |
| **BG-P2C (D-UCB)** | **$10.58\pm0.31$** | **$9.67\pm0.25$** | **$7.48\pm0.09$** | $17.11\pm0.81$ | $4.70\pm0.67$ |
| **BG-P2C (SW-UCB)** | $12.16\pm0.38$ | $19.30\pm1.68$ | $9.31\pm0.50$ | **$16.95\pm0.71$** | **$2.49\pm0.39$** |
| **BG-P2C (RegB D-UCB)** | $10.74\pm0.26$ | $9.83\pm0.27$ | $7.53\pm0.13$ | $17.94\pm0.96$ | $7.20\pm1.58$ |
| **BG-P2C (RegB SW-UCB)** | $12.75\pm0.46$ | $20.92\pm2.23$ | $9.32\pm0.36$ | $17.09\pm0.71$ | $2.61\pm0.42$ |

![Load and Skew Sweep](figures/fig1_skew_and_load.png)

On $5\times$ skew ($\rho=0.80$), `PureBandit` collapses under delay-induced herding with `1137.80±197.61` mean, `6781.78±1848.12` p99, and `2584.49±192.22` Q-Regret. At $10\times$ skew, confirming Proposition 1, both `UniformP2C` ($1181.51\pm83.04$ p99) and `PeakEWMAP2C` ($1224.37\pm72.03$ p99) blow up, whereas `BG-P2C (D-UCB)` achieves $9.67\pm0.25$ ($1.07\times$ Oracle) and `BG-P2C (RegB D-UCB)` achieves $9.83\pm0.27$. At $\rho=0.92$, `SW-UCB` matches Regime A and Regime B cleanly ($16.95\pm0.71$ vs. $17.09\pm0.71$ p99), cutting tail latency by $2.6\times$ vs. Peak EWMA and $6.6\times$ vs. Choudhury et al.

### 6.2 Non-Stationary Degradation & Recovery
At $t=1000$, servers `0..2` drop from $\mu=1.0$ to $0.2$; at $t=2500$, they recover to $\mu=1.0$ ($N=10, \lambda=6.0$).

| Policy | Mean | p99 | Q-Regret | RecTime |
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

**`D-UCB` vs. `SW-UCB` Regime Split:** Under stationary $10\times$ skew, `D-UCB` outperforms `SW-UCB` ($9.67$ vs. $19.30$ p99) because exponential discounting retains a larger effective memory of slow-server samples. Under abrupt non-stationary shifts, however, `SW-UCB` dominates recovery: evicting expired slow samples cuts `RecTime` from $548.7$ (`D-Point`) and $197.0$ (`D-UCB`) down to $62.3\pm8.2$ (a net learning lag of $36.4$ time units above Oracle's $25.9$ window floor), beating `Choudhury (disc)` by $2.4\times$ on p99 ($8.58$ vs. $20.57$) at identical recovery speed.

### 6.3 Exploration Floor $\gamma \in [0, 1]$, Fan-Out $d \in \{2, 3\}$, & Fleet Scale $N$
![Gamma Ablation](figures/fig3_gamma_ablation.png)

Figure 3 demonstrates the full exploration trade-off across $\gamma \in [0, 1]$:
- **U-Shaped Static Trade-Off ($10\times$ skew, $\rho=0.80$):** On `SW-UCB`, small $\gamma$ reduces finite-window estimation variance (`19.88±2.60` at $\gamma=0.00 \to 18.54\pm2.95$ at $\gamma=0.02$ and `18.97±1.26` at $\gamma=0.30$), whereas approaching Proposition 1's critical threshold ($\gamma^* \approx 0.883$) triggers slow-set overload: p99 explodes from $23.08\pm0.98$ ($\gamma=0.60$) to $136.47\pm30.56$ ($\gamma=0.85$) and $1209.25\pm94.99$ ($\gamma=1.00$). `D-UCB` avoids finite-window depletion, rising smoothly from $9.42\pm0.20$ ($\gamma=0$) to $11.40\pm0.31$ ($\gamma=0.30$) before hitting the same cliff at $\gamma=0.85$ ($139.52\pm30.11$).
- **Non-Stationary Recovery:** At small $\gamma \le 0.05$, `D-Point` suffers severe staleness (`675.0` at $\gamma=0.00$, `823.4` at $\gamma=0.02$, `548.7` at $\gamma=0.05$). Multiplicative UCB (`D-UCB`) cuts recovery lag $2.8\times$–$3.2\times$ (`254.4` at $\gamma=0.02$, `197.0` at $\gamma=0.05$), while `SW-UCB` stays fast across the entire range ($59.0$–$71.3$). Setting $\gamma \in [0.02, 0.05]$ sits safely inside the optimal trough.

| Scale / Fan-Out | Oracle (d=2) p99 | Uniform (d=2) p99 | PeakEWMA (d=2) p99 | BG-P2C D-UCB (d=2) p99 | Oracle (d=3) p99 | BG-P2C D-UCB (d=3) p99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $N=10$ (5x Skew) | $9.60\pm0.14$ | $44.17\pm1.45$ | $28.33\pm0.86$ | $10.58\pm0.31$ | $8.43\pm0.16$ | $8.93\pm0.17$ |
| $N=20$ (5x Skew) | $9.11\pm0.12$ | $48.40\pm1.33$ | $32.79\pm1.17$ | $10.15\pm0.17$ | $7.68\pm0.12$ | $8.07\pm0.10$ |
| $N=50$ (5x Skew) | $8.94\pm0.10$ | $50.53\pm1.72$ | $36.68\pm1.64$ | $10.03\pm0.12$ | $7.40\pm0.07$ | $7.95\pm0.23$ |

With $N$-scaled memory ($\beta = 1 - \frac{1}{20N}$), `BG-P2C (D-UCB)` holds within $1.07\times$–$1.12\times$ of the **probe-matched** Oracle across both $d=2$ and $d=3$ up to $N=50$ (`7.95±0.23` vs. `7.40±0.07` at $N=50, d=3$). Practically, adding one extra queue probe ($d=2 \to d=3$) more than compensates for unknown $\mu_k$, beating `OracleWeightedP2C (d=2)` ($7.95$ vs. $8.94$ at $N=50$).

### 6.4 Heavy-Tailed Pareto ($\alpha \in \{2.1, 1.5\}$) & Regime A vs. B
![Pareto and Scale](figures/fig4_pareto_and_scale.png)

| Policy | $\alpha=2.1$ Mean | $\alpha=2.1$ p99 | $\alpha=2.1$ p99 Med[IQR] | $\alpha=1.5$ Mean | $\alpha=1.5$ Mean Med[IQR] | $\alpha=1.5$ p99 | $\alpha=1.5$ p99 Med[IQR] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $2.40\pm0.07$ | $12.03\pm0.62$ | $11.73[1.43]$ | $5.33\pm1.36$ | $3.96[2.01]$ | $59.06\pm25.30$ | $38.16[24.74]$ |
| UniformP2C | $4.59\pm0.18$ | $47.50\pm3.71$ | $46.67[11.53]$ | $19.33\pm7.46$ | $11.62[10.18]$ | $276.51\pm99.82$ | $167.67[213.70]$ |
| PeakEWMAP2C | $4.97\pm1.80$ | $74.00\pm60.46$ | $38.02[10.67]$ | $166.64\pm204.64$ | $16.68[51.16]$ | $1752.79\pm1580.22$ | $388.03[857.87]$ |
| Choudhury (RegA) | $7.45\pm0.81$ | $74.37\pm17.31$ | $58.16[56.75]$ | $47.28\pm18.67$ | $24.74[32.23]$ | $762.53\pm402.24$ | $356.56[762.48]$ |
| Choudhury (RegB) | $7.54\pm0.77$ | $70.47\pm14.57$ | $57.41[42.84]$ | $60.08\pm26.30$ | $34.01[30.34]$ | $884.98\pm525.15$ | $426.71[663.83]$ |
| **BG-P2C (RegA D-UCB)** | **$2.61\pm0.11$** | **$13.46\pm0.82$** | **$12.97[1.99]$** | **$6.68\pm1.55$** | **$4.91[2.92]$** | **$88.71\pm37.62$** | **$53.83[47.40]$** |
| **BG-P2C (RegB D-UCB)** | $3.12\pm0.42$ | $15.74\pm1.99$ | $14.58[2.87]$ | $8.90\pm1.87$ | $6.99[4.31]$ | $109.17\pm45.52$ | $59.85[77.01]$ |
| **BG-P2C (RegA SW-UCB)** | $2.61\pm0.10$ | $13.85\pm0.81$ | $13.47[2.10]$ | $7.19\pm1.82$ | $5.53[3.29]$ | $101.91\pm44.41$ | $55.70[65.13]$ |
| **BG-P2C (RegB SW-UCB)** | $2.77\pm0.12$ | $14.69\pm0.97$ | $13.88[2.91]$ | $8.01\pm1.82$ | $6.55[3.06]$ | $93.69\pm33.46$ | $67.80[36.05]$ |

Under finite-variance Pareto ($\alpha=2.1$), `BG-P2C` closely tracks Oracle in both Regime A ($12.97[1.99]$ vs. $11.73[1.43]$ median p99) and Regime B ($13.88[2.91]$ `SW-UCB`), while `PeakEWMAP2C` already exhibits tail spikes ($74.00\pm60.46$ mean p99). Under infinite-variance Pareto ($\alpha=1.5$), `PeakEWMAP2C` suffers catastrophic latency feedback poisoning ($388.03[857.87]$ median p99; $1752.79$ mean p99) because a single giant job spikes $L_k^{\text{PEWMA}}$ on a fast server. By averaging service times before inverting, `BG-P2C` holds median p99 to $53.83[47.40]$ (Regime A `D-UCB`) and $59.85[77.01]$ (Regime B `D-UCB`) vs. $38.16[24.74]$ Oracle and $167.67[213.70]$ Uniform P2C.

---

## 7. Limitations & Conclusion
**Limitations.** Our study evaluates (1) a single centralized dispatcher (no multi-dispatcher race conditions or cross-dispatcher queue interference), (2) zero probe-RTT lag ($\Delta_{\text{probe}} = 0$), (3) single-server non-preemptive FIFO queues (excluding processor-sharing workloads), and (4) $O(N)$ per-dispatcher state with fixed horizon parameters ($\beta, W_{\text{win}}$); for large clusters ($N \ge 10^3$), maintaining Stage 1 sampling weights in a Fenwick tree reduces per-request selection and weight updates from $O(N)$ to $O(\log N)$ without altering the algorithm. Adapting $W_{\text{win}}$ online to detected shift rates and proving finite-time queue-length regret bounds for two-stage non-stationary P2C remain open directions.

**Conclusion.** Decoupling non-stationary invert-once capacity estimation (`D-UCB` / `SW-UCB`) from live queue-weighted P2C dispatch eliminates both slow-server trapping and delay-induced bandit herding across $10\times$ skew, $\rho = 0.92$ load, abrupt capacity shifts, heavy-tailed jobs, and sojourn-only observability.

---

## References
1. M. Mitzenmacher, "The power of two choices in randomized load balancing," *IEEE TPDS*, 12(10):1094–1104, 2001.
2. S. Foss and N. Chernova, "On the stability of a partially accessible multi-station queue with state-dependent routing," *Queueing Systems*, 29(1):55–73, 1998.
3. A. Mukhopadhyay, A. Karthik, and R. R. Mazumdar, "Randomized assignment of jobs to servers in heterogeneous clusters of shared servers for low delay," *Stochastic Systems*, 6(1):90–131, 2016.
4. B. Wydrowski et al., "Load is not what you should balance: Introducing Prequal," *USENIX NSDI*, 2024.
5. T. Choudhury, G. Joshi, W. Wang, and S. Shakkottai, "Job dispatching policies for queueing systems with unknown service rates," *ACM MobiHoc*, 2021.
6. S. Krishnasamy, R. Sen, R. Johari, and S. Shakkottai, "Learning unknown service rates in queues," *Operations Research*, 69(1):315–330, 2021.
7. A. Garivier and E. Moulines, "On upper-confidence bound policies for non-stationary bandit problems," *arXiv:0805.3415*, 2008.
8. Twitter Finagle / Linkerd Documentation, "Aperture / Peak EWMA load balancer," 2023.
