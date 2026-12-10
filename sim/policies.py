"""Load-balancing dispatch policies for BG-P2C and baselines."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from sim.des import Policy


def sample_without_replacement(
    probs: Sequence[float] | np.ndarray,
    d: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample d distinct indices sequentially without replacement (Plackett-Luce)."""
    n = len(probs)
    if not (1 <= d <= n):
        raise ValueError(f"d must satisfy 1 <= d <= {n}, got {d}")

    rem_mass = float(sum(float(p) for p in probs))
    if rem_mass <= 0.0:
        raise ValueError("Probability weights must sum to a positive value")

    chosen: list[int] = []
    for _ in range(d):
        u = rng.random() * rem_mass
        acc = 0.0
        selected = -1
        last_valid = -1
        for idx in range(n):
            if idx in chosen:
                continue
            last_valid = idx
            acc += float(probs[idx])
            if acc > u:
                selected = idx
                break
        if selected == -1:
            selected = last_valid
        chosen.append(selected)
        rem_mass -= float(probs[selected])
    return chosen


def _sample_uniform_without_replacement(
    n: int,
    d: int,
    rng: np.random.Generator,
) -> list[int]:
    if d == 1:
        return [int(rng.integers(n))]
    if d == 2:
        i = int(rng.integers(n))
        j = int(rng.integers(n - 1))
        if j >= i:
            j += 1
        return [i, j]
    if d <= n // 2:
        chosen: list[int] = []
        while len(chosen) < d:
            c = int(rng.integers(n))
            if c not in chosen:
                chosen.append(c)
        return chosen
    return [int(x) for x in rng.choice(n, size=d, replace=False)]


def _pick_min_cost(
    candidates: Sequence[int],
    costs: Sequence[float],
    rng: np.random.Generator,
    tol: float = 1e-12,
) -> int:
    best_cost = costs[0]
    ties = [candidates[0]]
    for idx in range(1, len(candidates)):
        c = costs[idx]
        if c < best_cost - tol:
            best_cost = c
            ties = [candidates[idx]]
        elif abs(c - best_cost) <= tol:
            ties.append(candidates[idx])
    if len(ties) == 1:
        return ties[0]
    return ties[int(rng.integers(len(ties)))]


class ServiceRateEstimator:
    """Invert-once non-stationary service rate estimator (Discounted or Sliding-Window)."""

    def __init__(
        self,
        n_servers: int,
        discount: float = 1.0,
        ucb_c: float = 0.25,
        n_floor: float = 0.5,
        window_size: int | None = None,
    ) -> None:
        if n_servers < 1:
            raise ValueError(f"n_servers must be >= 1, got {n_servers}")
        if not (0.0 < discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        if ucb_c < 0.0:
            raise ValueError(f"ucb_c must be >= 0, got {ucb_c}")
        if n_floor <= 0.0:
            raise ValueError(f"n_floor must be > 0, got {n_floor}")
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1 when set, got {window_size}")
        self.n_servers = n_servers
        self.discount = discount
        self.ucb_c = ucb_c
        self.n_floor = n_floor
        self.window_size = window_size
        self._mean_s = [1.0] * n_servers
        self._n_eff = [0.0] * n_servers
        self._has_sample = [False] * n_servers
        self._last_step = [0] * n_servers
        self._step = 0
        self._windows: list[deque[tuple[int, float]]] | None = (
            [deque() for _ in range(n_servers)] if window_size is not None else None
        )
        self._win_sum_s = [0.0] * n_servers

    @staticmethod
    def extract_service_sample(
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> float:
        """Extract raw service time (Regime A) or queue-normalized proxy (Regime B)."""
        if service_time is not None:
            return max(1e-12, service_time)
        return max(1e-12, sojourn_time / (q_at_arrival + 1))

    def _evict_expired(self, k: int) -> None:
        assert self._windows is not None and self.window_size is not None
        min_step = self._step - self.window_size
        dq = self._windows[k]
        while dq and dq[0][0] <= min_step:
            _, old_y = dq.popleft()
            self._win_sum_s[k] -= old_y
        if not dq:
            self._win_sum_s[k] = 0.0
        self._n_eff[k] = float(len(dq))

    def _sync_all(self) -> None:
        if self._windows is not None:
            for k in range(self.n_servers):
                self._evict_expired(k)
            return
        if self.discount >= 1.0:
            return
        step = self._step
        for k in range(self.n_servers):
            if self._has_sample[k] and self._last_step[k] < step:
                self._n_eff[k] *= self.discount ** (step - self._last_step[k])
                self._last_step[k] = step

    def update(
        self,
        server: int,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        """Update server service-time statistics on a job departure."""
        y = self.extract_service_sample(q_at_arrival, service_time, sojourn_time)
        self._step += 1
        if self._windows is not None:
            self._windows[server].append((self._step, y))
            self._win_sum_s[server] += y
            self._has_sample[server] = True
            self._evict_expired(server)
            return

        if not self._has_sample[server]:
            self._has_sample[server] = True
            self._mean_s[server] = y
            self._n_eff[server] = 1.0
        else:
            decay = (
                self.discount ** (self._step - self._last_step[server])
                if self.discount < 1.0
                else 1.0
            )
            n_old = self._n_eff[server] * decay
            n_new = n_old + 1.0
            self._mean_s[server] = (n_old * self._mean_s[server] + y) / n_new
            self._n_eff[server] = n_new
        self._last_step[server] = self._step

    def estimates(self, use_ucb: bool = False) -> tuple[list[float], list[float]]:
        """Return (point_mu_hat, score_mu) across all servers."""
        n = self.n_servers
        if self._step == 0:
            return ([1.0] * n, [1.0] * n)

        self._sync_all()
        total_n_eff = sum(self._n_eff)
        log_term = math.log(max(math.e, total_n_eff))

        mu_hat = [0.0] * n
        scores = [0.0] * n
        active = [False] * n
        active_mu: list[float] = []
        active_scores: list[float] = []

        for k in range(n):
            n_k = self._n_eff[k]
            if self._windows is not None:
                if n_k <= 0.0:
                    continue
                s_k = max(1e-12, self._win_sum_s[k] / n_k)
            else:
                if not self._has_sample[k]:
                    continue
                s_k = max(1e-12, self._mean_s[k])

            active[k] = True
            mu_k = 1.0 / s_k
            if use_ucb:
                radius = self.ucb_c * math.sqrt(log_term / max(n_k, self.n_floor))
                score_k = mu_k * (1.0 + radius)
            else:
                score_k = mu_k
            mu_hat[k] = mu_k
            scores[k] = score_k
            active_mu.append(mu_k)
            active_scores.append(score_k)

        if not active_mu:
            return ([1.0] * n, [1.0] * n)

        if len(active_mu) < n:
            mean_active_mu = sum(active_mu) / len(active_mu)
            max_active_score = max(active_scores)
            inactive_radius = self.ucb_c * math.sqrt(log_term / self.n_floor)
            for k in range(n):
                if active[k]:
                    continue
                mu_hat[k] = mean_active_mu
                if not use_ucb:
                    scores[k] = mean_active_mu
                else:
                    base_score = mean_active_mu * (1.0 + inactive_radius)
                    scores[k] = (
                        max(base_score, 2.0 * max_active_score)
                        if not self._has_sample[k]
                        else base_score
                    )

        return (mu_hat, scores)


def _waterfill_probs(
    mu_scores: Sequence[float],
    arrival_rate: float,
    gamma: float,
) -> list[float]:
    """Solve Choudhury et al. (2021) KKT water-filling routing probabilities."""
    n = len(mu_scores)
    total_mu = float(sum(mu_scores))
    if arrival_rate <= 0.0 or total_mu <= arrival_rate:
        raw = [float(m) / total_mu for m in mu_scores]
    else:
        order = sorted(range(n), key=lambda i: mu_scores[i], reverse=True)
        sum_mu = 0.0
        sum_sqrt = 0.0
        best_k = 0
        best_nu = 0.0
        for k, idx in enumerate(order, start=1):
            m = float(mu_scores[idx])
            sum_mu += m
            sum_sqrt += math.sqrt(m)
            if sum_mu > arrival_rate:
                nu = (sum_mu - arrival_rate) / sum_sqrt
                if math.sqrt(m) > nu:
                    best_k = k
                    best_nu = nu
        raw = [0.0] * n
        for r in range(best_k):
            idx = order[r]
            m = float(mu_scores[idx])
            raw[idx] = (m - best_nu * math.sqrt(m)) / arrival_rate

    return [(1.0 - gamma) * p + (gamma / n) for p in raw]


class UniformP2C(Policy):
    """Uniform Power-of-d-Choices: sample d distinct servers uniformly, pick min queue."""

    def __init__(self, d: int = 2) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        self.d = d
        self.max_probes = d
        self.is_oracle = False
        self._n_servers = 0

    def reset(self, n_servers: int) -> None:
        if self.d > n_servers:
            raise ValueError(f"d={self.d} cannot exceed n_servers={n_servers}")
        self._n_servers = n_servers

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        if self.d == 1:
            return int(rng.integers(self._n_servers))
        candidates = _sample_uniform_without_replacement(self._n_servers, self.d, rng)
        costs = [float(probe_queue(c)) for c in candidates]
        return _pick_min_cost(candidates, costs, rng, tol=0.0)


class OracleWeightedP2C(Policy):
    """Upper-bound policy using true rates mu(t) for Stage 1 probing and Stage 2 tie-break."""

    def __init__(self, d: int = 2, gamma: float = 0.0) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        self.d = d
        self.gamma = gamma
        self.max_probes = d
        self.is_oracle = True
        self._n_servers = 0
        self._rates: list[float] = []
        self._probs: list[float] = []

    def reset(self, n_servers: int) -> None:
        if self.d > n_servers:
            raise ValueError(f"d={self.d} cannot exceed n_servers={n_servers}")
        self._n_servers = n_servers
        self._rates = []
        self._probs = []

    def on_rates_updated(self, rates: np.ndarray) -> None:
        total = float(np.sum(rates))
        n = len(rates)
        self._rates = [float(r) for r in rates]
        self._probs = [
            (1.0 - self.gamma) * (r / total) + (self.gamma / n) for r in self._rates
        ]

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        candidates = sample_without_replacement(self._probs, self.d, rng)
        costs = [(probe_queue(c) + 1) / self._rates[c] for c in candidates]
        return _pick_min_cost(candidates, costs, rng)


class ChoudhuryWeightedRandom(Policy):
    """Choudhury et al. (2021) weighted random routing without live queue probing."""

    def __init__(
        self,
        gamma: float = 0.0,
        discount: float = 1.0,
        use_ucb: bool = True,
        ucb_c: float = 0.25,
        n_floor: float = 0.5,
        window_size: int | None = None,
        arrival_rate: float | None = None,
    ) -> None:
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not (0.0 < discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        if ucb_c < 0.0:
            raise ValueError(f"ucb_c must be >= 0, got {ucb_c}")
        if n_floor <= 0.0:
            raise ValueError(f"n_floor must be > 0, got {n_floor}")
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1 when set, got {window_size}")
        if arrival_rate is not None and arrival_rate <= 0.0:
            raise ValueError(f"arrival_rate must be > 0 when set, got {arrival_rate}")
        self.gamma = gamma
        self.discount = discount
        self.use_ucb = use_ucb
        self.ucb_c = ucb_c
        self.n_floor = n_floor
        self.window_size = window_size
        self.arrival_rate = arrival_rate
        self.max_probes = 0
        self.is_oracle = False
        self._estimator: ServiceRateEstimator | None = None
        self._probs: list[float] = []
        self._arrival_count = 0

    def reset(self, n_servers: int) -> None:
        self._estimator = ServiceRateEstimator(
            n_servers,
            discount=self.discount,
            ucb_c=self.ucb_c,
            n_floor=self.n_floor,
            window_size=self.window_size,
        )
        self._probs = [1.0 / n_servers] * n_servers
        self._arrival_count = 0

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        self._arrival_count += 1
        return sample_without_replacement(self._probs, 1, rng)[0]

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        assert self._estimator is not None
        self._estimator.update(server, q_at_arrival, service_time, sojourn_time)
        lam = (
            self.arrival_rate
            if self.arrival_rate is not None
            else (self._arrival_count / t_dep if t_dep > 1e-9 else 0.0)
        )
        _, scores = self._estimator.estimates(use_ucb=self.use_ucb)
        self._probs = _waterfill_probs(scores, lam, self.gamma)

    @property
    def estimated_rates(self) -> list[float]:
        """Return current point estimates of service rates mu_hat."""
        if self._estimator is None:
            return []
        return self._estimator.estimates(use_ucb=False)[0]


class BGP2C(Policy):
    """Two-stage Bandit-Guided Power-of-d-Choices load-balancing policy."""

    def __init__(
        self,
        d: int = 2,
        gamma: float = 0.05,
        discount: float = 0.995,
        window_size: int | None = None,
        use_ucb: bool = True,
        ucb_c: float = 0.25,
        n_floor: float = 0.5,
        stage2_use_ucb: bool = False,
    ) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not (0.0 < discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1 when set, got {window_size}")
        if ucb_c < 0.0:
            raise ValueError(f"ucb_c must be >= 0, got {ucb_c}")
        if n_floor <= 0.0:
            raise ValueError(f"n_floor must be > 0, got {n_floor}")
        self.d = d
        self.gamma = gamma
        self.discount = discount
        self.window_size = window_size
        self.use_ucb = use_ucb
        self.ucb_c = ucb_c
        self.n_floor = n_floor
        self.stage2_use_ucb = stage2_use_ucb
        self.max_probes = d
        self.is_oracle = False
        self._n_servers = 0
        self._estimator: ServiceRateEstimator | None = None
        self._probs: list[float] = []
        self._stage2_mu: list[float] = []

    def reset(self, n_servers: int) -> None:
        if self.d > n_servers:
            raise ValueError(f"d={self.d} cannot exceed n_servers={n_servers}")
        self._n_servers = n_servers
        self._estimator = ServiceRateEstimator(
            n_servers,
            discount=self.discount,
            ucb_c=self.ucb_c,
            n_floor=self.n_floor,
            window_size=self.window_size,
        )
        self._probs = [1.0 / n_servers] * n_servers
        self._stage2_mu = [1.0] * n_servers

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        assert self._estimator is not None
        self._estimator.update(server, q_at_arrival, service_time, sojourn_time)
        mu_hat, scores = self._estimator.estimates(use_ucb=self.use_ucb)
        total_score = sum(scores)
        n = self._n_servers
        self._probs = [
            (1.0 - self.gamma) * (s / total_score) + (self.gamma / n) for s in scores
        ]
        self._stage2_mu = scores if self.stage2_use_ucb else mu_hat

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        candidates = sample_without_replacement(self._probs, self.d, rng)
        if self.d == 1:
            return candidates[0]
        costs = [(probe_queue(c) + 1) / self._stage2_mu[c] for c in candidates]
        return _pick_min_cost(candidates, costs, rng)

    @property
    def estimated_rates(self) -> list[float]:
        """Return current point estimates of service rates mu_hat."""
        if self._estimator is None:
            return []
        return self._estimator.estimates(use_ucb=False)[0]


class PeakEWMAP2C(Policy):
    """Uniform d=2 probing with asymmetric Peak EWMA latency and idle decay."""

    def __init__(
        self,
        d: int = 2,
        tau_decay: float = 20.0,
        tau_idle: float = 80.0,
    ) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if tau_decay <= 0.0:
            raise ValueError(f"tau_decay must be > 0, got {tau_decay}")
        if tau_idle <= 0.0:
            raise ValueError(f"tau_idle must be > 0, got {tau_idle}")
        self.d = d
        self.tau_decay = tau_decay
        self.tau_idle = tau_idle
        self.max_probes = d
        self.is_oracle = False
        self._n_servers = 0
        self._pewma: list[float] = []
        self._last_t: list[float] = []
        self._has_sample: list[bool] = []
        self._num_observed = 0
        self._sum_pewma = 0.0

    def reset(self, n_servers: int) -> None:
        if self.d > n_servers:
            raise ValueError(f"d={self.d} cannot exceed n_servers={n_servers}")
        self._n_servers = n_servers
        self._pewma = [0.0] * n_servers
        self._last_t = [0.0] * n_servers
        self._has_sample = [False] * n_servers
        self._num_observed = 0
        self._sum_pewma = 0.0

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        if not self._has_sample[server]:
            self._has_sample[server] = True
            self._num_observed += 1
            self._pewma[server] = sojourn_time
            self._sum_pewma += sojourn_time
            self._last_t[server] = t_dep
            return

        old_val = self._pewma[server]
        if sojourn_time > old_val:
            new_val = sojourn_time
        else:
            dt = max(0.0, t_dep - self._last_t[server])
            w = math.exp(-dt / self.tau_decay)
            new_val = w * old_val + (1.0 - w) * sojourn_time
        self._pewma[server] = new_val
        self._sum_pewma += new_val - old_val
        self._last_t[server] = t_dep

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        if self.d == 1:
            return int(rng.integers(self._n_servers))

        candidates = _sample_uniform_without_replacement(self._n_servers, self.d, rng)
        default_lat = (
            self._sum_pewma / self._num_observed if self._num_observed > 0 else 1.0
        )
        costs: list[float] = []
        for c in candidates:
            if self._has_sample[c]:
                dt_idle = max(0.0, t - self._last_t[c])
                lat = max(1e-9, self._pewma[c] * math.exp(-dt_idle / self.tau_idle))
            else:
                lat = max(1e-9, default_lat)
            costs.append(lat * (probe_queue(c) + 1))
        return _pick_min_cost(candidates, costs, rng)


class PureBandit(Policy):
    """Diagnostic non-stationary D-LCB sojourn bandit without live queue probing."""

    def __init__(self, discount: float = 0.995, lcb_c: float = 0.5) -> None:
        if not (0.0 < discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        if lcb_c < 0.0:
            raise ValueError(f"lcb_c must be >= 0, got {lcb_c}")
        self.discount = discount
        self.lcb_c = lcb_c
        self.max_probes = 0
        self.is_oracle = False
        self._n_servers = 0
        self._sum_w: list[float] = []
        self._n_eff: list[float] = []
        self._last_step: list[int] = []
        self._step = 0

    def reset(self, n_servers: int) -> None:
        self._n_servers = n_servers
        self._sum_w = [0.0] * n_servers
        self._n_eff = [0.0] * n_servers
        self._last_step = [0] * n_servers
        self._step = 0

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        self._step += 1
        if self.discount < 1.0 and self._n_eff[server] > 0.0:
            decay = self.discount ** (self._step - self._last_step[server])
            self._sum_w[server] = self._sum_w[server] * decay + sojourn_time
            self._n_eff[server] = self._n_eff[server] * decay + 1.0
        else:
            self._sum_w[server] += sojourn_time
            self._n_eff[server] += 1.0
        self._last_step[server] = self._step

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        unobserved = [k for k in range(self._n_servers) if self._n_eff[k] == 0.0]
        if unobserved:
            return unobserved[int(rng.integers(len(unobserved)))]

        if self.discount < 1.0:
            step = self._step
            for k in range(self._n_servers):
                if self._last_step[k] < step:
                    decay = self.discount ** (step - self._last_step[k])
                    self._sum_w[k] *= decay
                    self._n_eff[k] *= decay
                    self._last_step[k] = step

        total_n_eff = sum(self._n_eff)
        log_term = math.log(max(math.e, total_n_eff))
        candidates = list(range(self._n_servers))
        costs = [
            (self._sum_w[k] / self._n_eff[k])
            - self.lcb_c * math.sqrt(log_term / self._n_eff[k])
            for k in candidates
        ]
        return _pick_min_cost(candidates, costs, rng)
