# Bandit-Guided Power-of-$d$-Choices: An Empirical Study of Two-Stage Load Balancing in Unknown, Non-Stationary Queues

## Research Note Summary
This technical note investigates load balancing across parallel single-server FIFO queues when server service rates $\mu_1(t), \dots, \mu_N(t)$ are heterogeneous, unknown a priori, and subject to abrupt step shifts. Uniform Power-of-$d$-Choices (P2C) routes excess arrivals to slow servers via blind Stage 1 sampling, Peak EWMA retains uniform probing collisions and reacts asymmetrically to tail-latency spikes, and open-loop queueing bandits experience delay-induced herding or inflated tail latency without live queue probes. **Bandit-Guided Power-of-$d$-Choices (BG-P2C)** separates slow-timescale non-stationary capacity estimation from fast-timescale live queue-weighted dispatch. Across 20-seed Common Random Numbers (CRN) discrete-event simulations, BG-P2C operates within $7$–$12\%$ of Oracle Weighted P2C in p99 sojourn time under $5\times$ and $10\times$ static skew (while Uniform P2C and Peak EWMA cross the Stage-1 collision instability threshold at $10\times$ skew), trades off stationary vs. non-stationary responsiveness between discounted (`D-UCB`) and sliding-window (`SW-UCB`) estimators, and remains consistent across $N \in \{10, 20, 50\}$, $\rho = 0.92$, Pareto heavy tails ($\alpha \in \{2.1, 1.5\}$), and sojourn-only (Regime B) observability. A companion Kurtz mean-field ($N \to \infty$) fluid model explains both finite-$N$ scaling trends and why mixed fast–slow probing imposes an exploration dilution tax on fast servers.

---

## 1. Motivation & Problem Setting
Randomized Power-of-$d$-Choices (P2C) load balancers probe $d=2$ random servers and route arrivals to the shortest queue, cutting queueing delay relative to open-loop routing in homogeneous pools. Heterogeneous deployments (mixed hardware SKUs) and abrupt non-stationary capacity changes (noisy neighbors, thermal throttling, and recovery) complicate standard multi-armed bandits on queues through three mechanisms:

1. **Endogenous Utilization Feedback:** Routing more arrivals to a fast server raises its utilization $\rho_k = \lambda_k / \mu_k$ and queueing latency ($\mathbb{E}[W_k] \approx (\mu_k - \lambda_k)^{-1}$); treating raw end-to-end latency directly as an arm loss penalizes fast servers for carrying higher load.
2. **Feedback Delay & Herding:** Under completion-time lag $\Delta$, deterministic bandit selection concentrates arrivals onto a single arm before delayed departures reflect congestion, producing latency oscillations.
3. **Sample-Rate Asymmetry:** Stage 2 queue-weighted routing allocates fewer completions to slow servers, causing slow-server rate estimates to lag behind abrupt capacity changes unless explicit exploration or window eviction is present.

Motivated by these dynamics, we examine pairing capacity-proportional non-stationary Stage 1 probing (with multiplicative UCB optimism and exploration floor $\gamma$) with Stage 2 live queue-weighted dispatch using point rate estimates.

---

## 2. Related Work
- **Supermarket & Heterogeneous P2C Theory:** Mitzenmacher (2001) established the double-exponential queue-length decay of uniform P2C in homogeneous systems and analyzed stale-information herding. Subsequent fluid and mean-field studies (Foss & Chernova, 1998; Mukhopadhyay et al., 2016) showed that blind uniform probing in heterogeneous systems causes instability or severe tail inflation when slow servers are over-sampled, motivating capacity-weighted routing when rates $\mu_k$ are known a priori.
- **Production Latency-Weighted Probing:** Linkerd and Twitter Finagle combine uniform $d=2$ probing with Peak EWMA (an asymmetric exponentially weighted moving average of observed latency with idle decay). Prequal (Wydrowski et al., 2024) notes that latency-based routing can sinkhole or amplify tail spikes under bursty load and uses direct requests-in-flight (RIF) probing.
- **Queueing Bandits & Non-Stationary UCB:** Krishnasamy et al. (2021) and Choudhury et al. (2021) learn unknown service rates online via open-loop weighted random routing (forgoing live queue probes) under stationary rates. Garivier & Moulines (2008) introduced Discounted-UCB (`D-UCB`) and Sliding-Window UCB (`SW-UCB`) for non-stationary rewards, which we adapt to invert-once queueing rate estimation.

---

## 3. System Model & Observability Contract
We model $N$ parallel single-server non-preemptive FIFO queues indexed $k \in \{1, \dots, N\}$ receiving Poisson arrivals at total rate $\lambda > 0$. Each job $n$ carries unit-mean intrinsic work $S_n$ ($\mathbb{E}[S_n] = 1$), drawn either from $\text{Exp}(1)$ or Type-I Pareto ($\alpha > 1$, scale $x_m = \frac{\alpha - 1}{\alpha}$). Server $k$ processes work at piecewise-constant rate $\mu_k(t) > 0$, changing only at discrete `REGIME_SHIFT` events while maintaining global stability $\lambda < \sum_{k=1}^N \mu_k(t)$.

When a rate shift occurs at $t_{\text{shift}}$ on a busy server $k$ scheduled to depart at $t_{\text{dep,old}}$, remaining work $r = \max(0, (t_{\text{dep,old}} - t_{\text{shift}})\mu_k^{\text{old}})$ is rescaled immediately to depart at:
$$t_{\text{dep,new}} = t_{\text{shift}} + \frac{r}{\mu_k^{\text{new}}}.$$

### 3.1 Structural Observability Contract
The simulator enforces strict separation between policy inputs and ground truth:
- **At Dispatch:** A policy may inspect live queue lengths $Q_k(t_{\text{arr}})$ (in-service plus waiting jobs immediately prior to arrival) for at most $d$ distinct servers; exceeding $d$ raises a runtime violation. Ground-truth rates $\mu(t)$ are hidden except to the Oracle reference policy.
- **At Departure — Regime A (Service-Time):** Policy observes exact realized service duration $X_{k,n} = t_{\text{dep},n} - t_{\text{start},n}$.
- **At Departure — Regime B (Sojourn-Only):** Realized service time is withheld (`None`); policy observes only end-to-end sojourn time $W_{k,n} = t_{\text{dep},n} - t_{\text{arr},n}$ alongside its dispatch-time probe $Q_k(t_{\text{arr},n})$.

### 3.2 Regime B Estimation, Invert-Once Rule, and No IPW
Rather than relying on single-dispatcher Lindley inter-departure reconstruction (which recovers $X_{k,n}$ exactly and collapses Regime B back into Regime A whenever there is no background traffic), Regime B forms the queue-normalized service-time proxy:
$$\tilde{X}_{k,n} = \frac{W_{k,n}}{Q_k(t_{\text{arr},n}) + 1}.$$
Its behavior separates by workload tail class:
- **$M/M/1$ (Exponential):** By memorylessness, the active job's residual service time has mean $1/\mu_k$, so $\mathbb{E}[\tilde{X}_{k,n} \mid Q_k(t_{\text{arr},n})] = 1/\mu_k$ is strictly unbiased even under unobserved background traffic.
- **$M/G/1$ Finite-Variance Heavy Tails ($\alpha > 2$, e.g., $\alpha = 2.1$):** When $Q_k(t_{\text{arr},n}) > 0$, the inspection paradox inflates expected residual service time to $\frac{\mathbb{E}[S^2]}{2\mathbb{E}[S]\mu_k} = \frac{(\alpha - 1)^2}{2\alpha(\alpha - 2)\mu_k}$ ($2.88/\mu_k$ at $\alpha = 2.1$), causing $\tilde{X}_{k,n}$ to underestimate $\mu_k$ when queues are non-empty, while empty-queue arrivals ($Q_k = 0$) remain exact.
- **$M/G/1$ Infinite-Variance Heavy Tails ($1 < \alpha \le 2$, e.g., $\alpha = 1.5$):** $\mathbb{E}[S^2] = \infty$, so expected residual service time diverges and cross-seed sample means converge to an $\alpha$-stable law rather than a Gaussian CLT limit. We therefore report non-parametric across-seed **median [IQR]** alongside **mean $\pm$ 95% CI** for Pareto evaluations.

We enforce two estimator invariants: (1) **Invert once**—maintain a non-stationary mean $\hat{s}_k(t)$ over samples $Y_{k,m} \in \{X_{k,m}, \tilde{X}_{k,m}\}$ and set $\hat{\mu}_k(t) = 1/\hat{s}_k(t)$ rather than averaging $1/Y_{k,m}$; (2) **No IPW**—because $\mu_k$ is an intrinsic server property independent of dispatch choice, $\mathbb{E}[Y_{k,m} \mid a_t = k] = 1/\mu_k$ carries zero conditional-mean selection bias in Regime A and $M/M/1$ Regime B, whereas IPW inflates variance on rarely sampled slow arms.

---

## 4. Two-Stage BG-P2C & Analytical Characterization

### 4.1 Non-Stationary Trackers & Multiplicative UCB
We examine two trackers indexed by global departure count $m$:
- **D-UCB ($\beta \in (0, 1)$):** Maintains an underflow-safe running mean $\hat{s}_k$ and lazily decayed effective count $n_{\text{eff},k} \leftarrow \beta^{\Delta m} n_{\text{eff},k}$ in $O(1)$ per departure.
- **SW-UCB (window $W_{\text{win}}$):** Averages arm $k$'s samples within the most recent $W_{\text{win}}$ global departures. If arm $k$'s window empties ($n_{\text{eff},k} = 0$), $\hat{s}_k$ reverts to the active fleet mean until re-sampled.

By delta-method inversion of $\hat{s}_k$, $\text{SE}(\hat{\mu}_k) \propto \mu_k$, so an additive UCB radius inflates slow servers disproportionately relative to fast ones. We use a scale-invariant multiplicative UCB score with count floor $\epsilon = 0.5$ and exploration constant $c = 0.25$:
$$\tilde{\mu}_k(t) = \hat{\mu}_k(t)\left(1 + c\sqrt{\frac{\ln \max(e, N_{\text{eff}}(t))}{\max(n_{\text{eff}, k}(t), \epsilon)}}\right), \quad N_{\text{eff}}(t) = \sum_{j=1}^N n_{\text{eff},j}(t).$$
For fleet scaling across $N$, memory scales linearly with $N$ ($\beta = 1 - \frac{1}{20N}$, $W_{\text{win}} = 50N$).

### 4.2 Stage 1 Probing, Stage 2 Dispatch, & Slow-Set Collision Bound
1. **Stage 1:** Form $p_{t,k} = (1 - \gamma)\frac{\tilde{\mu}_k(t)}{\sum_{j=1}^N \tilde{\mu}_j(t)} + \frac{\gamma}{N}$ with exploration floor $\gamma \in [0, 1]$ (default $\gamma = 0.05$), and sample $d$ distinct candidates $S_t$ sequentially without replacement (Plackett–Luce).
2. **Stage 2:** Probe $Q_k(t)$ only for $k \in S_t$, and dispatch using the point estimate $\hat{\mu}_k(t)$ (keeping UCB out of $\arg\min$ to avoid overloading uncertain slow arms near saturation):
$$a_t = \arg\min_{k \in S_t} \frac{Q_k(t) + 1}{\hat{\mu}_k(t)}.$$

**Proposition 1 (Slow-Set Collision Instability of Stage-1 Probing).** *Let $\mathcal{S}_{\text{slow}} \subset \{1, \dots, N\}$ contain $M_{\text{slow}} \ge d$ slow servers with total capacity $\mu_{\text{slow}}^{\text{tot}} = \sum_{k \in \mathcal{S}_{\text{slow}}} \mu_k$. Under Stage 1 sampling without replacement with exploration floor $\gamma \in [0, 1]$, every arrival lands exclusively inside $\mathcal{S}_{\text{slow}}$ ($S_t \subseteq \mathcal{S}_{\text{slow}}$) with probability at least:*
$$P_{\text{coll}}(\gamma) \ge \prod_{r=0}^{d-1} \frac{\gamma(M_{\text{slow}} - r)}{N - r\gamma},$$
*which equals $\binom{M_{\text{slow}}}{d}/\binom{N}{d}$ under uniform probing ($\gamma = 1$). Whenever $\lambda \cdot P_{\text{coll}}(\gamma) \ge \mu_{\text{slow}}^{\text{tot}}$, the slow subset is unstable (non-positive-recurrent) regardless of Stage 2 queue comparison.*

*Proof sketch.* Because $p_{t,k} \ge \gamma/N$ for every $k \in \mathcal{S}_{\text{slow}}$, after $r$ slow draws the remaining total probability mass is at most $1 - r\gamma/N = (N - r\gamma)/N$ while remaining slow mass is at least $\gamma(M_{\text{slow}} - r)/N$. Multiplying conditional draw bounds over $r = 0, \dots, d-1$ yields the product bound. When $S_t \subseteq \mathcal{S}_{\text{slow}}$, Stage 2 must pick a server in $\mathcal{S}_{\text{slow}}$, imposing an unavoidable arrival rate $\ge \lambda P_{\text{coll}}(\gamma)$ onto $\mathcal{S}_{\text{slow}}$. $\square$

For $N=10, M_{\text{slow}}=3, \mu_{\text{slow}}=0.1, d=2, \rho=0.80$ ($\lambda = 5.84, \mu_{\text{slow}}^{\text{tot}} = 0.30$), uniform probing ($\gamma = 1$) forces $5.84 \times \frac{3\cdot 2}{10\cdot 9} = 0.389 > 0.300$ onto slow servers, while the lower bound hits $\mu_{\text{slow}}^{\text{tot}}$ at critical floor $\gamma^* \approx 0.883$ ($\approx 0.83$–$0.85$ when including Stage 1's small positive weight on slow servers).

### 4.3 Mean-Field Fluid Limit & Fast-Pool Exploration Tax ($N \to \infty$)
Consider a two-class stationary $M/M/1$ fleet with fast fraction $\alpha_F$ (rate $\mu_F$) and slow fraction $\alpha_S = 1 - \alpha_F$ (rate $\mu_S$), skew $r = \mu_F / \mu_S \ge 1$, and per-server arrival rate $\bar{\lambda} = \rho(\alpha_F \mu_F + \alpha_S \mu_S)$ with $\rho < 1$. In the converged two-timescale limit ($\hat{\mu}_c = \mu_c$) as $N \to \infty$, Stage 1 without-replacement sampling converges to independent sampling with class probabilities
$$q_S(\gamma) = (1 - \gamma)\frac{\alpha_S \mu_S}{\alpha_F \mu_F + \alpha_S \mu_S} + \gamma \alpha_S, \qquad q_F(\gamma) = 1 - q_S(\gamma).$$
Let $s_i^{(F)}(t)$ and $s_j^{(S)}(t)$ denote the fraction of fast and slow servers with queue length $\ge i$ and $\ge j$ ($s_0^{(F)} = s_0^{(S)} = 1$). Under Stage 2 dispatch $\arg\min \frac{Q_k+1}{\mu_k}$ with fast-favoring tie-breaking probability $\eta \in [0, 1]$ whenever $Q_F + 1 = r(Q_S + 1)$ (our DES uses symmetric $\eta = 0.5$), the fluid-limit ODEs are:
$$\alpha_F \frac{ds_i^{(F)}}{dt} = \bar{\lambda}\!\left[q_F^2\big((s_{i-1}^{(F)})^2 - (s_i^{(F)})^2\big) + 2q_F q_S (s_{i-1}^{(F)} - s_i^{(F)}) P_F(i)\right] - \alpha_F \mu_F (s_i^{(F)} - s_{i+1}^{(F)}),$$
$$\alpha_S \frac{ds_j^{(S)}}{dt} = \bar{\lambda}\!\left[q_S^2\big((s_{j-1}^{(S)})^2 - (s_j^{(S)})^2\big) + 2q_S q_F (s_{j-1}^{(S)} - s_j^{(S)}) P_S(j)\right] - \alpha_S \mu_S (s_j^{(S)} - s_{j+1}^{(S)}),$$
where $P_F(i) = s_{\lfloor i/r \rfloor}^{(S)}$ if $r \nmid i$ (and $s_{i/r}^{(S)} + \eta(s_{i/r - 1}^{(S)} - s_{i/r}^{(S)})$ if $r \mid i$), and $P_S(j) = s_{\lfloor rj \rfloor}^{(F)}$ if $rj \notin \mathbb{Z}$ (and $s_{rj}^{(F)} + (1-\eta)(s_{rj-1}^{(F)} - s_{rj}^{(F)})$ if $rj \in \mathbb{Z}$).

**Proposition 2 (Fast-Pool Wasted-Probe Dilution & Exploration Tax).** *At any stable equilibrium $(s^{(F)}, s^{(S)})$ of the two-class $d=2$ fluid limit under any tie-breaking rule $\eta \in [0, 1]$, define*
$$\rho_1(\gamma) = \frac{2\bar{\lambda} q_F(\gamma) q_S(\gamma)}{\alpha_F \mu_F}, \qquad \rho_2(\gamma) = \frac{\bar{\lambda} q_F(\gamma)^2}{\alpha_F \mu_F}.$$
*Then for every $i \ge 1$:*
$$s_i^{(F)} \le \rho_1(\gamma)\, s_{\lceil i/r \rceil - 1}^{(S)}\, s_{i-1}^{(F)} + \rho_2(\gamma)\,(s_{i-1}^{(F)})^2 \le \rho_1(\gamma)\, s_{i-1}^{(F)} + \rho_2(\gamma)\,(s_{i-1}^{(F)})^2.$$
*Furthermore, by level-crossing balance at equilibrium, the probability that an arriving job joins a class-$c$ server with $Q_c = k$ is $\pi_c(k) = \frac{\alpha_c \mu_c (s_{k+1}^{(c)} - s_{k+2}^{(c)})}{\bar{\lambda}}$, yielding the exact $N \to \infty$ sojourn survival function $\mathbb{P}(W > w) = \sum_{c \in \{F, S\}} \sum_{k=0}^\infty \pi_c(k)\, e^{-\mu_c w} \sum_{m=0}^k \frac{(\mu_c w)^m}{m!}$.*

*Proof.* Setting $\frac{ds_k^{(F)}}{dt} = 0$ and summing from $k = i$ to $\infty$ telescopes both the departure sum to $\alpha_F \mu_F s_i^{(F)}$ and the fast-fast sum to $\bar{\lambda} q_F^2 (s_{i-1}^{(F)})^2$. For every $k \ge i$, monotonicity of $s_m^{(S)}$ gives $P_F(k) \le s_{\lceil k/r \rceil - 1}^{(S)} \le s_{\lceil i/r \rceil - 1}^{(S)} \le 1$, so the mixed-probe sum is bounded above by $2\bar{\lambda} q_F q_S s_{\lceil i/r \rceil - 1}^{(S)} \sum_{k=i}^\infty (s_{k-1}^{(F)} - s_k^{(F)}) = 2\bar{\lambda} q_F q_S s_{\lceil i/r \rceil - 1}^{(S)} s_{i-1}^{(F)}$. Dividing by $\alpha_F \mu_F$ yields both inequalities. Level-crossing balance $\text{inflow}(Q_c = k) = \alpha_c \mu_c(s_{k+1}^{(c)} - s_{k+2}^{(c)})$ follows directly from $\frac{ds_{k+1}^{(c)}}{dt} = 0$, and an arrival seeing $Q_c = k$ experiences an $\text{Erlang}(k+1, \mu_c)$ sojourn time. $\square$

**Implications.** (1) Across the operational regime $1 \le i \le r$ (which holds virtually all probability mass up through p99 under $5\times$ and $10\times$ skew), $s_{\lceil i/r \rceil - 1}^{(S)} = s_0^{(S)} = 1$, so mixed $(F, S)$ probes act like $d=1$ random routing on the fast pool (Mitzenmacher's $(1+\beta)$-choices dilution), inflating the fast tail linearly in $\rho_1(\gamma)$. Beyond $i > r$, as $s_{\lceil i/r \rceil - 1}^{(S)} \to 0$, the asymptotic fast tail recovers doubly-exponential decay with degraded base $2^{1/r}$ rather than $2$. (2) Raising $\gamma$ simultaneously worsens slow-pool collisions ($\propto q_S^2$) and fast-pool dilution ($\propto 2 q_F q_S$). (3) Whenever $\bar{\lambda} < \alpha_F \mu_F$, pruning slow servers ($q_S = 0$) sets $\rho_1 = 0$ and restores full base-$2$ doubly-exponential decay—showing analytically that `OracleWeightedP2C` ($q_S > 0$) is within-class optimal rather than globally optimal.

---

## 5. Simulator, Baselines, & Metric Definitions
Implemented in Python 3.12 + NumPy using a virtual-time min-heap DES (`heapq`) with 3-stream `SeedSequence` CRN, $O(N)$ streaming arrivals, and lazy versioned departure rescheduling. We compare BG-P2C against five baselines:
1. **Oracle Weighted P2C:** Ground-truth $\mu_k(t)$ in Stage 1 ($\gamma = 0$) and Stage 2.
2. **Uniform P2C:** Uniform $d$-probing, $\arg\min Q_k(t)$.
3. **P2C + Peak EWMA:** Uniform $d$-probing with cost $L_k^{\text{PEWMA}}(t)(Q_k(t)+1)$, asymmetric EWMA update, and idle decay. To avoid an under-tuned baseline, we grid-tuned $(\tau_{\text{decay}}, \tau_{\text{idle}})$ on static $5\times$ skew over $\tau_{\text{decay}} \in [5, 20], \tau_{\text{idle}} \in [20, 100]$, selecting $(\tau_{\text{decay}} = 20, \tau_{\text{idle}} = 80)$, which lowers Peak EWMA p99 from $0.93\times$ to $0.64\times$ `UniformP2C` while preserving post-shift recovery.
4. **Choudhury et al. (2021):** Open-loop (`max_probes=0`) KKT water-filling $p_k \propto \max(0, \tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k})$ solving $\sum_k (\tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k}) = \lambda$ (stationary default $\gamma=0, \beta=1$ calibrated to $P^*$; configurable $\gamma=0.05, \beta=0.995$ discounted variant).
5. **Pure Non-Stationary Bandit (`PureBandit`, Diagnostic):** Open-loop D-LCB over sojourn times (`max_probes=0`).

### Evaluation Metrics
All DES experiments average 20 CRN seeds over post-warmup jobs ($25{,}000$ jobs with $5{,}000$ warmup for static sweeps; $30{,}000$ with $2{,}000$ warmup for non-stationary sweeps).
- **Queue-Length Regret ($R(T)$):** Exact event-integrated time-average excess in-system jobs relative to `OracleWeightedP2C (d=2)` after warmup start $t_0$:
  $$R(T) = \frac{1}{T - t_0}\int_{t_0}^T \sum_{k=1}^N \big(Q_k^\pi(t) - Q_k^{\text{Oracle}}(t)\big)\,dt.$$
- **Post-Shift Recovery Time (`RecTime`):** Given restoration time $t_{\text{rec}}$ and restored server set $\mathcal{R}$, let $I_n = \mathbf{1}[a_n \in \mathcal{R}]$ over arrivals $t_n \ge t_{\text{rec}}$ and rolling share $\bar{I}_m = \frac{1}{M}\sum_{j=m}^{m+M-1} I_j$ with window $M = 300$ arrivals. `RecTime` is $t_{m^* + \lfloor M/2 \rfloor} - t_{\text{rec}}$ at the first window index $m^*$ with $\bar{I}_{m^*} \ge \theta$ ($\theta = 0.24$, i.e., $80\%$ of the ideal $0.30$ share). Because the metric reports the window midpoint, even an instantaneous Oracle faces a deterministic measurement floor of $\frac{M/2}{\lambda} = \frac{150}{6.0} = 25.0$ virtual time units (`25.9±0.8` empirically).

---

## 6. Empirical Evaluation (20 CRN Seeds, 95% CIs)

### 6.1 Static Skew, Load Sweep, & Diagnostic Herding

| Policy | 5x Skew ($\rho=0.80$) p99 | 10x Skew ($\rho=0.80$) p99 | $\rho=0.60$ p99 | $\rho=0.92$ p99 | $\rho=0.92$ Q-Regret |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $9.60\pm0.14$ | $9.02\pm0.19$ | $6.95\pm0.08$ | $14.68\pm0.62$ | $0.00\pm0.00$ |
| UniformP2C | $44.17\pm1.45$ | $1181.51\pm83.04$ | $29.42\pm0.67$ | $67.33\pm5.22$ | $18.81\pm1.12$ |
| PeakEWMAP2C | $28.33\pm0.86$ | $1224.37\pm72.03$ | $20.14\pm0.40$ | $44.60\pm2.89$ | $9.53\pm0.85$ |
| ChoudhuryWeightedRandom | $29.91\pm1.97$ | $28.88\pm3.15$ | $13.37\pm0.36$ | $112.54\pm50.90$ | $73.51\pm10.92$ |
| **BG-P2C (D-UCB)** | $10.58\pm0.31$ | $9.67\pm0.25$ | $7.48\pm0.09$ | $17.11\pm0.81$ | $4.70\pm0.67$ |
| **BG-P2C (SW-UCB)** | $12.16\pm0.38$ | $19.30\pm1.68$ | $9.31\pm0.50$ | $16.95\pm0.71$ | $2.49\pm0.39$ |
| **BG-P2C (RegB D-UCB)** | $10.74\pm0.26$ | $9.83\pm0.27$ | $7.53\pm0.13$ | $17.94\pm0.96$ | $7.20\pm1.58$ |
| **BG-P2C (RegB SW-UCB)** | $12.75\pm0.46$ | $20.92\pm2.23$ | $9.32\pm0.36$ | $17.09\pm0.71$ | $2.61\pm0.42$ |

![Load and Skew Sweep](figures/fig1_skew_and_load.png)

On $5\times$ skew ($\rho=0.80$), `PureBandit` exhibits severe delay-induced herding with `1137.80±197.61` mean, `6781.78±1848.12` p99, and `2584.49±192.22` Q-Regret. At $10\times$ skew, consistent with Proposition 1, both `UniformP2C` ($1181.51\pm83.04$ p99) and `PeakEWMAP2C` ($1224.37\pm72.03$ p99) experience tail blow-up, whereas `BG-P2C (D-UCB)` remains at $9.67\pm0.25$ ($1.07\times$ Oracle) and `BG-P2C (RegB D-UCB)` at $9.83\pm0.27$. At $\rho=0.92$, `SW-UCB` yields consistent Regime A and Regime B performance ($16.95\pm0.71$ vs. $17.09\pm0.71$ p99), lower than Peak EWMA ($44.60\pm2.89$) and Choudhury et al. ($112.54\pm50.90$), while trailing Oracle ($14.68\pm0.62$) by $\approx 15\%$.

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
| BG-P2C (SW-UCB) | $1.88\pm0.02$ | $8.58\pm0.16$ | $0.64\pm0.08$ | $62.3\pm8.2$ |
| BG-P2C (RegB SW-UCB) | $1.89\pm0.03$ | $8.59\pm0.15$ | $0.72\pm0.16$ | $58.3\pm7.3$ |

![Non-Stationary Recovery](figures/fig2_nonstationary_recovery.png)

**`D-UCB` vs. `SW-UCB` Trade-Off:** Each estimator favors a different regime. Under stationary $10\times$ skew, `D-UCB` achieves lower p99 than `SW-UCB` ($9.67$ vs. $19.30$) because exponential discounting retains a larger effective sample count on slow servers. Under abrupt non-stationary shifts, however, `D-UCB` retains stale history and recovers more slowly (`197.0±68.3`) than `UniformP2C` (`25.9±0.8`) and `PeakEWMAP2C` (`33.1±6.1`). Evicting expired slow samples via `SW-UCB` reduces `RecTime` to $62.3\pm8.2$ (`58.3±7.3` in Regime B)—a $36.4$-unit learning lag above Oracle's $25.9$-unit window floor—matching `Choudhury (disc)` on recovery speed (`62.7`) while achieving lower p99 ($8.58$ vs. $20.57$).

### 6.3 Exploration Floor $\gamma \in [0, 1]$, Fan-Out $d \in \{2, 3\}$, & Fleet Scale $N$
![Gamma Ablation](figures/fig3_gamma_ablation.png)

Figure 3 illustrates the exploration trade-off across $\gamma \in [0, 1]$:
- **U-Shaped Static Trade-Off ($10\times$ skew, $\rho=0.80$):** On `SW-UCB`, a small non-zero floor reduces finite-window estimation variance (`19.88±2.60` at $\gamma=0.00 \to 18.54\pm2.95$ at $\gamma=0.02$ and `18.97±1.26` at $\gamma=0.30$), whereas approaching Proposition 1's critical threshold ($\gamma^* \approx 0.883$) triggers slow-set overload: p99 rises from $23.08\pm0.98$ ($\gamma=0.60$) to $136.47\pm30.56$ ($\gamma=0.85$) and $1209.25\pm94.99$ ($\gamma=1.00$). `D-UCB` avoids finite-window depletion, increasing gradually from $9.42\pm0.20$ ($\gamma=0$) to $11.40\pm0.31$ ($\gamma=0.30$) before reaching the same cliff at $\gamma=0.85$ ($139.52\pm30.11$).
- **Non-Stationary Recovery:** At small $\gamma \le 0.05$, `D-Point` exhibits long staleness lag (`675.0` at $\gamma=0.00$, `823.4` at $\gamma=0.02$, `548.7` at $\gamma=0.05$). Multiplicative UCB (`D-UCB`) shortens recovery lag by $2.8\times$–$3.2\times$ (`254.4` at $\gamma=0.02$, `197.0` at $\gamma=0.05$), while `SW-UCB` stays around $59.0$–$71.3$ across the range. Values in $\gamma \in [0.02, 0.05]$ sit near the empirical knee of both curves.

| Scale / Fan-Out | Oracle (d=2) p99 | Uniform (d=2) p99 | PeakEWMA (d=2) p99 | BG-P2C D-UCB (d=2) p99 | Oracle (d=3) p99 | BG-P2C D-UCB (d=3) p99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $N=10$ (5x Skew) | $9.60\pm0.14$ | $44.17\pm1.45$ | $28.33\pm0.86$ | $10.58\pm0.31$ | $8.43\pm0.16$ | $8.93\pm0.17$ |
| $N=20$ (5x Skew) | $9.11\pm0.12$ | $48.40\pm1.33$ | $32.79\pm1.17$ | $10.15\pm0.17$ | $7.68\pm0.12$ | $8.07\pm0.10$ |
| $N=50$ (5x Skew) | $8.94\pm0.10$ | $50.53\pm1.72$ | $36.68\pm1.64$ | $10.03\pm0.12$ | $7.40\pm0.07$ | $7.95\pm0.23$ |

With $N$-scaled memory ($\beta = 1 - \frac{1}{20N}$), `BG-P2C (D-UCB)` remains within $1.07\times$–$1.12\times$ of its **probe-matched** Oracle across both $d=2$ and $d=3$ up to $N=50$ (`7.95±0.23` vs. `7.40±0.07` at $N=50, d=3$). Viewed as a resource trade-off, adding one extra queue probe ($d=2 \to d=3$) offsets the cost of unknown $\mu_k$ relative to `OracleWeightedP2C (d=2)` ($7.95$ vs. $8.94$ at $N=50$).

### 6.4 Heavy-Tailed Pareto ($\alpha \in \{2.1, 1.5\}$) & Regime A vs. B
![Pareto and Scale](figures/fig4_pareto_and_scale.png)

| Policy | $\alpha=2.1$ Mean | $\alpha=2.1$ p99 | $\alpha=2.1$ p99 Med[IQR] | $\alpha=1.5$ Mean | $\alpha=1.5$ Mean Med[IQR] | $\alpha=1.5$ p99 | $\alpha=1.5$ p99 Med[IQR] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OracleWeightedP2C | $2.40\pm0.07$ | $12.03\pm0.62$ | $11.73[1.43]$ | $5.33\pm1.36$ | $3.96[2.01]$ | $59.06\pm25.30$ | $38.16[24.74]$ |
| UniformP2C | $4.59\pm0.18$ | $47.50\pm3.71$ | $46.67[11.53]$ | $19.33\pm7.46$ | $11.62[10.18]$ | $276.51\pm99.82$ | $167.67[213.70]$ |
| PeakEWMAP2C | $4.97\pm1.80$ | $74.00\pm60.46$ | $38.02[10.67]$ | $166.64\pm204.64$ | $16.68[51.16]$ | $1752.79\pm1580.22$ | $388.03[857.87]$ |
| Choudhury (RegA) | $7.45\pm0.81$ | $74.37\pm17.31$ | $58.16[56.75]$ | $47.28\pm18.67$ | $24.74[32.23]$ | $762.53\pm402.24$ | $356.56[762.48]$ |
| Choudhury (RegB) | $7.54\pm0.77$ | $70.47\pm14.57$ | $57.41[42.84]$ | $60.08\pm26.30$ | $34.01[30.34]$ | $884.98\pm525.15$ | $426.71[663.83]$ |
| BG-P2C (RegA D-UCB) | $2.61\pm0.11$ | $13.46\pm0.82$ | $12.97[1.99]$ | $6.68\pm1.55$ | $4.91[2.92]$ | $88.71\pm37.62$ | $53.83[47.40]$ |
| BG-P2C (RegB D-UCB) | $3.12\pm0.42$ | $15.74\pm1.99$ | $14.58[2.87]$ | $8.90\pm1.87$ | $6.99[4.31]$ | $109.17\pm45.52$ | $59.85[77.01]$ |
| BG-P2C (RegA SW-UCB) | $2.61\pm0.10$ | $13.85\pm0.81$ | $13.47[2.10]$ | $7.19\pm1.82$ | $5.53[3.29]$ | $101.91\pm44.41$ | $55.70[65.13]$ |
| BG-P2C (RegB SW-UCB) | $2.77\pm0.12$ | $14.69\pm0.97$ | $13.88[2.91]$ | $8.01\pm1.82$ | $6.55[3.06]$ | $93.69\pm33.46$ | $67.80[36.05]$ |

Under finite-variance Pareto ($\alpha=2.1$), `BG-P2C` remains close to Oracle in both Regime A ($12.97[1.99]$ vs. $11.73[1.43]$ median p99) and Regime B ($13.88[2.91]$ `SW-UCB`), while `PeakEWMAP2C` already displays tail spikes ($74.00\pm60.46$ mean p99). Under infinite-variance Pareto ($\alpha=1.5$), `PeakEWMAP2C` suffers severe latency feedback poisoning ($388.03[857.87]$ median p99; $1752.79$ mean p99) because a single giant job spikes $L_k^{\text{PEWMA}}$ on a fast server. By averaging service times before inverting once, `BG-P2C` holds median p99 to $53.83[47.40]$ (Regime A `D-UCB`) and $59.85[77.01]$ (Regime B `D-UCB`), compared with $38.16[24.74]$ for Oracle and $167.67[213.70]$ for Uniform P2C. Notice that under $\alpha=1.5$, Regime B adds $\approx 11$–$22\%$ median p99 overhead above Regime A (`59.85` vs. `53.83` for `D-UCB`) due to inspection-paradox residual inflation.

### 6.5 Mean-Field ($N \to \infty$) Validation & Model Scope

| Policy / Limit ($5\times$ skew, $\alpha_S=0.3, \rho=0.80, d=2$) | Mean | p95 | p99 | Slow Share | $\rho_{\text{coll}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fluid Limit: Pruned ($q_S = 0.00$, fast pool only) | $2.338$ | $5.915$ | $8.230$ | $0.0000$ | $0.000$ |
| Fluid Limit: Oracle ($\gamma = 0.00$) | $2.416$ | $6.172$ | $8.850$ | $0.0162$ | $0.063$ |
| Fluid Limit: SED + Floor ($\gamma = 0.05$) | $2.426$ | $6.210$ | $8.961$ | $0.0191$ | $0.082$ |
| Fluid Limit: Uniform P2C ($\gamma = 1.00$) | $5.470$ | $31.740$ | $53.537$ | $0.0987$ | $0.912$ |
| DES Finite-$N$ Oracle ($N=10 \to 20 \to 50$) | $2.58 \to 2.48 \to 2.44$ | — | $9.60 \to 9.11 \to 8.94$ | — | — |
| DES Finite-$N$ BG-P2C D-UCB ($N=10 \to 20 \to 50$) | $2.76 \to 2.65 \to 2.61$ | — | $10.58 \to 10.15 \to 10.03$ | — | — |
| DES Finite-$N$ Uniform P2C ($N=10 \to 20 \to 50$) | $4.66 \to 4.98 \to 5.22$ | — | $44.17 \to 48.40 \to 50.53$ | — | — |

![Mean-Field Convergence and Prop 2 Bounds](figures/fig5_mean_field_convergence.png)

Solving the coupled ODEs (`scripts/mean_field_solver.py`, vectorized RK4 residual $< 10^{-11}$) clarifies four finite-$N$ patterns observed in Section 6.3:
- **Opposite-Direction $O(1/N)$ Convergence:** `OracleWeightedP2C` converges downward (`9.60` $\to$ `9.11` $\to$ `8.94 ± 0.10` $\to$ `8.850`, where the $N=50$ 95% CI `[8.84, 9.04]` contains `8.850`). Conversely, `UniformP2C` converges upward (`44.17` $\to$ `48.40` $\to$ `50.53 ± 1.72` $\to$ `53.537`) because without-replacement sampling protects small fleets ($\frac{M_S(M_S-1)}{N(N-1)} = \alpha_S^2 - \frac{\alpha_S(1-\alpha_S)}{N-1} < \alpha_S^2$), raising slow-pair collision load $\rho_{\text{coll}}$ monotonically from `0.676` ($N=10$) $\to$ `0.800` ($N=20$) $\to$ `0.869` ($N=50$) $\to$ `0.912` ($N \to \infty$).
- **Three-Part Gap Decomposition at $N = 50$:** Comparing `BG-P2C (D-UCB, N=50)` (`10.03`) to `Fluid Oracle` (`8.850`) decomposes the `+1.18`-unit total gap into: (1) **`+0.09`** (`~8%`) finite-$N$ diffusion (`8.94 - 8.85`), (2) **`+0.11`** (`~9%`, `+1.25%` above Oracle) $\gamma = 0.05$ exploration floor tax (`8.961 - 8.850`), and (3) **`+0.98`** (`~83%`) online estimation and UCB variance.
- **Proposition 2 & `Pruned` vs. `Oracle` Crossover ($5\times$ skew, $\gamma=0$):** Across $1 \le i \le r = 5$, $s_{\lceil i/r \rceil - 1}^{(S)} = 1$ makes both Proposition 2 bounds coincide (`0.863, 0.658, 0.402, 0.170, 0.0428` vs. exact $s_i^{(F)}$ `0.855, 0.637, 0.371, 0.140, 0.0234`). For $i > r$, $s_{\lceil i/r \rceil - 1}^{(S)} < 1$ restores super-exponential decay at degraded base $2^{1/r}$ (`i = 6, 7`: exact `0.000890, 0.000019` tracked by tight `0.002231, 0.000050` vs. loose `0.006748, 0.000886`). When slow servers are pruned ($q_S = 0$, $\rho_F = 0.608/0.70 = 0.868571$), $s_i^{(F)}$ follows Mitzenmacher's $\rho_F^{2^i - 1}$ (`0.868571, 0.655264, 0.372940, 0.120804, 0.012676, 0.000140`), overtaking Oracle between $i=3$ and $i=4$ so Oracle's $i=6$ fast-pool tail is $6.4\times$ larger (`0.000890` vs. `0.000140`) and pruning cuts fluid p99 from `8.850` to `8.230`.
- **$10\times$ Skew $\gamma_\infty^*$ Cliff & Scope Boundaries:** Setting $\bar{\lambda} q_S(\gamma)^2 = \alpha_S \mu_S$ ($\bar{\lambda} = 0.584, \alpha_S \mu_S = 0.03$) yields $q_S(\gamma_\infty^*) = \sqrt{0.03 / 0.584} = 0.22665 \implies \gamma_\infty^* = \frac{0.22665 - 0.04110}{0.25890} = \mathbf{0.717}$, matching the solver's transition between $\gamma=0.70$ (`rho_coll=0.962, p99=55.416`) and $\gamma=0.75$ (`rho_coll=1.0776`, unstable). Operating in $\gamma \in [0.02, 0.05]$ costs `< 2.0%` p99 (`8.131` $\to$ `8.293`) with $>14\times$ headroom. The scalar ODE model applies strictly to converged stationary two-class $M/M/1$ queues ($\hat{\mu}_c = \mu_c$) and does not capture estimation variance, non-memoryless heavy tails, or OS/HTTP transport overhead.

---

## 7. Limitations & Conclusion
**Limitations.** This study evaluates (1) a single centralized dispatcher (no multi-dispatcher race conditions or cross-dispatcher queue interference), (2) zero probe-RTT lag ($\Delta_{\text{probe}} = 0$), (3) single-server non-preemptive FIFO queues (excluding processor-sharing workloads), and (4) $O(N)$ per-dispatcher state with fixed horizon parameters ($\beta, W_{\text{win}}$); for large clusters ($N \ge 10^3$), maintaining Stage 1 sampling weights in a Fenwick tree reduces per-request selection and weight updates from $O(N)$ to $O(\log N)$ without altering the algorithm. Furthermore, comparing against `OracleWeightedP2C` leaves open whether explicit slow-server admission control ($q_S \to 0$) is preferable when fast capacity suffices ($\bar{\lambda} < \alpha_F \mu_F$). Adapting $W_{\text{win}}$ online to detected shift rates and proving finite-time queue-length regret bounds for two-stage non-stationary P2C remain open directions.

**Conclusion.** Decoupling non-stationary invert-once capacity estimation (`D-UCB` / `SW-UCB`) from live queue-weighted P2C dispatch avoids the slow-set collision instability of uniform probing and the herding of open-loop bandits across $10\times$ skew, $\rho = 0.92$ load, abrupt capacity shifts, heavy-tailed jobs, and sojourn-only observability, while revealing quantifiable accuracy/responsiveness trade-offs across estimators and a fluid-limit exploration tax quantified by Proposition 2.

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
