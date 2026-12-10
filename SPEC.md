# BG-P2C Mathematical & Simulator Specification

## 1. System Model & Stability

- **Topology:** $N$ parallel single-server FIFO queues indexed $k \in \{1, \dots, N\}$ (`0..N-1` in code).
- **Arrivals:** Poisson process with total rate $\lambda > 0$. Inter-arrival times $\Delta t_n \sim \text{Exp}(\lambda)$, arrival timestamps $t_{\text{arr}, n} = \sum_{m=1}^n \Delta t_m$.
- **Service Rates & Stability:** Each server $k$ has piecewise-constant service rate $\mu_k(t) > 0$, changing only at discrete `REGIME_SHIFT` events. Instantaneous system load is:
  $$\rho(t) = \frac{\lambda}{\sum_{k=1}^N \mu_k(t)}$$
  **Strict stability invariant:** $\lambda < \sum_{k=1}^N \mu_k(t)$ must hold at $t = 0$ and after every `REGIME_SHIFT` (enforced at initialization unless `allow_unstable=True`).
- **Intrinsic Job Work:** Each job $n$ carries unit-mean work $S_n$ ($\mathbb{E}[S_n] = 1$):
  - *Exponential (baseline):* $S_n \sim \text{Exp}(1)$.
  - *Type-I Pareto (heavy-tailed, $\alpha > 1$):* Minimum scale $x_m = \frac{\alpha - 1}{\alpha}$ so $\mathbb{E}[S_n] = 1$, generated as $(U_{\text{pareto}}(\alpha) + 1)\,\frac{\alpha - 1}{\alpha}$.

---

## 2. Common Random Numbers (CRN) & DES Semantics

- **Three-Stream CRN:** A master integer `seed` spawns three independent RNG streams via `SeedSequence(seed).spawn(3)`: `arrival_rng`, `work_rng`, and `policy_rng`. Every policy evaluated on the same `(seed, n_jobs, arrival_rate, work_dist)` faces the exact same sequence $\{(t_{\text{arr}, n}, S_n)\}_{n=1}^{n_{\text{jobs}}}$.
- **Event Priority Tie-Breaking:** Min-heap keys `(time, priority, seq_id, payload)` with exact timestamp precedence:
  $$\text{DEPARTURE } (0) < \text{REGIME\_SHIFT } (1) < \text{ARRIVAL } (2)$$
  and monotonic `seq_id` breaking residual ties.
- **In-Flight `REGIME_SHIFT` Processor-Rate Scaling:** When server $k$ shifts from $\mu_k^{\text{old}}$ to $\mu_k^{\text{new}}$ at $t_{\text{shift}}$ while serving a job previously scheduled to depart at $t_{\text{dep, old}}$, remaining work is $r = \max\!\big(0,\,(t_{\text{dep, old}} - t_{\text{shift}})\,\mu_k^{\text{old}}\big)$ and departure is rescheduled immediately to:
  $$t_{\text{dep, new}} = t_{\text{shift}} + \frac{r}{\mu_k^{\text{new}}}$$
- **Lazy Heap Deletion:** Each server maintains a monotonic counter `event_version[k]`. Every `DEPARTURE` event embeds `event_version[k]`; rescheduling increments `event_version[k]` and pushes a new event. Popped `DEPARTURE` events with `ver != event_version[k]` are discarded in $O(1)$.
- **Termination:** Simulation terminates immediately when all $n_{\text{jobs}}$ have departed (`departed_count == n_jobs`), ignoring any trailing `REGIME_SHIFT` events beyond the last departure.

---

## 3. Observability Contract & Capacity Estimation

### 3.1 Structural Contract
- **At Dispatch:** Router may inspect live queue length $Q_k(t_{\text{arr}})$ (in-service + waiting jobs immediately prior to dispatch) for at most `max_probes` ($d$) distinct servers via a bounded `probe_queue(k)` handle. Exceeding `max_probes` raises `RuntimeError`. Ground-truth rates $\mu(t)$ are hidden unless `policy.is_oracle == True`.
- **At Departure — Regime A (Service-Time):** Policy receives realized service duration $X_{k,n} = t_{\text{dep}, n} - t_{\text{start}, n}$, alongside `t_arr`, `t_dep`, `q_at_arrival`, and `sojourn_time`.
- **At Departure — Regime B (Sojourn-Only):** `service_time` is `None`; policy receives only end-to-end sojourn time $W_{k,n} = t_{\text{dep}, n} - t_{\text{arr}, n}$ and `q_at_arrival` $= Q_k(t_{\text{arr}, n})$.

### 3.2 Regime B Estimator & Properties
Using the Stage 2 probe $Q_k(t_{\text{arr}, n})$, form the queue-normalized service-time proxy:
$$\tilde{X}_{k,n} = \frac{W_{k,n}}{Q_k(t_{\text{arr}, n}) + 1}$$
- **$M/M/1$ (Exponential):** By memorylessness, the active job's residual service time has mean $1/\mu_k$, so $\mathbb{E}[\tilde{X}_{k,n} \mid Q_k(t_{\text{arr}, n})] = 1/\mu_k$ is strictly unbiased without relying on single-dispatcher Lindley inter-departure reconstruction.
- **$M/G/1$ (Pareto / Heavy-Tailed):** Distinguish finite-variance heavy tails ($\alpha > 2$, where $\mathbb{E}[S^2] < \infty$) from infinite-variance heavy tails ($1 < \alpha \le 2$, where $\mathbb{E}[S^2] = \infty$). When $Q_k(t_{\text{arr}, n}) > 0$ and $\alpha > 2$, the inspection paradox inflates expected residual service time to $\frac{\mathbb{E}[S^2]}{2\mathbb{E}[S]\mu_k} > \frac{1}{\mu_k}$, causing $\tilde{X}_{k,n}$ to overestimate $1/\mu_k$ (conservative underestimate of $\mu_k$); for $\alpha \le 2$, expected residual time diverges while empirical cross-seed distributions follow an $\alpha$-stable law rather than a Gaussian CLT limit (report non-parametric median/IQR alongside mean $\pm$ CI). When $Q_k(t_{\text{arr}, n}) = 0$, $\tilde{X}_{k,n} = W_{k,n} = X_{k,n}$ is exact.

### 3.3 Invert-Once Rule, No IPW, & Non-Stationary Trackers
- **Invert-Once Rule:** Maintain the non-stationary mean of service-time observations $Y_{k,m} \in \{X_{k,m}, \tilde{X}_{k,m}\}$ as $\hat{s}_k(t) \approx 1/\mu_k$, and invert once: $\hat{\mu}_k(t) = 1 / \hat{s}_k(t)$. Never average per-sample reciprocals $1/Y_{k,m}$.
- **No IPW:** Because $\mu_k$ is an intrinsic server parameter rather than an arm's policy-dependent average latency, $\mathbb{E}[Y_{k,m} \mid a_t = k] = 1/\mu_k$ carries zero conditional-mean selection bias (Regime A, and $M/M/1$ Regime B). Stage 2 selection induces sample-rate asymmetry (staleness on slow servers), handled via the exploration floor $\gamma$ and optional Stage 1 UCB optimism rather than high-variance IPW.
- **Discounted Estimator (D-UCB, $\beta \in (0,1)$ over global departure index $m$):** Lazy $O(1)$ decay $\beta^{\Delta m}$ on effective count $n_{\text{eff}, k}$ with underflow-safe running mean $\hat{s}_k$ and count floor $\epsilon > 0$ (`n_floor`) to bound UCB radii under heavy decay:
  $$\hat{s}_k(t) = \frac{S_k(t)}{n_{\text{eff}, k}(t)}, \quad N_{\text{eff}}(t) = \sum_{j=1}^N n_{\text{eff}, j}(t)$$
- **Sliding-Window Estimator (SW-UCB, window $W_{\text{win}}$ global departures):** Sample mean over arm $k$'s observations falling within the most recent $W_{\text{win}}$ global departures. If arm $k$'s active window empties ($n_{\text{eff},k}(t) = 0$), its point estimate reverts to the active population mean $\bar{s}(t)$ until re-sampled.

---

## 4. Two-Stage BG-P2C Policy

1. **Stage 1 (Non-Stationary Probing Distribution):**
   Compute score $\tilde{\mu}_k(t) = \hat{\mu}_k(t)$ (`use_ucb=False`) or the scale-invariant multiplicative UCB score (`use_ucb=True`, matching $\text{SE}(\hat{\mu}_k) \propto \mu_k$):
   $$\tilde{\mu}_k(t) = \hat{\mu}_k(t)\left(1 + c\sqrt{\frac{\ln \max(e, N_{\text{eff}}(t))}{\max(n_{\text{eff}, k}(t), \epsilon)}}\right)$$
   Form probing probabilities with exploration floor $\gamma \in [0, 1]$ ($\gamma = 1$ recovers uniform Stage 1 probing):
   $$p_{t, k} = (1 - \gamma)\frac{\tilde{\mu}_k(t)}{\sum_{j=1}^N \tilde{\mu}_j(t)} + \frac{\gamma}{N}$$
   Sample $d$ distinct candidates $S_t$ sequentially without replacement from $p_t$ (Plackett-Luce).
2. **Stage 2 (Live Queue-Weighted Dispatch):**
   Probe $Q_k(t)$ only for $k \in S_t$, and dispatch using the **point estimate** $\hat{\mu}_k(t)$:
   $$a_t = \arg\min_{k \in S_t} \frac{Q_k(t) + 1}{\hat{\mu}_k(t)}$$
   with uniform random tie-breaking.

---

## 5. Mandatory Baselines

1. **Uniform P2C:** Sample $d = 2$ distinct servers uniformly without replacement; dispatch $a_t = \arg\min_{k \in \{i,j\}} Q_k(t)$ (uniform random tie-break).
2. **Oracle Weighted P2C:** Exact $\mu_k(t)$ in Stage 1 ($p_{t,k}^* = \mu_k(t) / \sum_j \mu_j(t)$, $\gamma = 0$) and Stage 2 ($\arg\min_{k \in \{i,j\}} \frac{Q_k(t) + 1}{\mu_k(t)}$).
3. **Choudhury et al. (2021) Weighted Random Routing:** `max_probes = 0`. Solves KKT water-filling $p_k \propto \max\big(0, \tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k}\big)$ satisfying $\sum_{k \in \mathcal{A}} (\tilde{\mu}_k - \nu\sqrt{\tilde{\mu}_k}) = \lambda$ (mixed with $\gamma/N$ floor), then samples $a_t \sim p_t$. Stationary Choudhury defaults to $\gamma = 0, \beta = 1$, while keeping $\gamma \in [0, 1)$ and $\beta \in (0, 1]$ configurable for non-stationary ablations.
4. **P2C + Peak EWMA:** Uniform $d = 2$ without replacement; dispatch $a_t = \arg\min_{k \in \{i,j\}} L_k^{\text{PEWMA}}(t) \cdot (Q_k(t) + 1)$. Asymmetric update at departure: $L_k \leftarrow W_{k,n}$ if $W_{k,n} > L_k$, else $w L_k + (1 - w) W_{k,n}$ with $w = e^{-\Delta t / \tau_{\text{decay}}}$, plus idle decay.
5. **Pure Non-Stationary Bandit (Diagnostic):** `max_probes = 0`; selects $a_t = \arg\min_{k \in \{1,\dots,N\}} \hat{W}_k^{\text{LCB}}(t)$ directly from discounted/windowed sojourn estimates.

---

## 6. Evaluation Metrics

- **Post-warmup Sojourn Statistics:** Mean, p95, and p99 sojourn times over jobs $n \ge \text{warmup\_jobs}$, reported as mean and 95% confidence intervals across 20–30 seeds.
- **Queue-Length Regret vs. Oracle Weighted P2C:**
  $$R(T) = \frac{1}{T - t_0} \int_{t_0}^{T} \sum_{k=1}^N \big(Q_k^\pi(t) - Q_k^{\text{Oracle}}(t)\big)\,dt$$
  computed via exact event-driven queue-area integration.
- **Post-Shift Recovery Time:** Time elapsed after a `REGIME_SHIFT` until rolling sojourn time (or probing weights) re-converges within tolerance of post-shift Oracle performance.
