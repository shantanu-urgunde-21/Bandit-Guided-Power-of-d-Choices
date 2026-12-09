"""Virtual-time discrete-event simulator (DES) for parallel FIFO queues."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

PRIORITY_DEPARTURE = 0
PRIORITY_REGIME_SHIFT = 1
PRIORITY_ARRIVAL = 2


@dataclass(frozen=True)
class RegimeShift:
    """Piecewise-constant service rate change at a given virtual time."""

    time: float
    rates: np.ndarray


@dataclass(frozen=True)
class Trace:
    """Pre-generated arrival timestamps and unit-mean job works for CRN."""

    arrival_times: np.ndarray
    works: np.ndarray


@dataclass(frozen=True)
class SimResult:
    """Outputs and post-warmup metrics from a single DES run."""

    arrival_times: np.ndarray
    departure_times: np.ndarray
    sojourn_times: np.ndarray
    service_times: np.ndarray
    assigned_servers: np.ndarray
    q_at_arrival: np.ndarray
    time_avg_total_queue: float
    horizon: float
    mean_sojourn: float
    p95_sojourn: float
    p99_sojourn: float


class Policy:
    """Base interface for dispatch policies with enforced observability."""

    max_probes: int = 0
    is_oracle: bool = False

    def reset(self, n_servers: int) -> None:
        """Reset policy state for a fresh simulation with n_servers queues."""

    def on_rates_updated(self, rates: np.ndarray) -> None:
        """Notify oracle policies when true server rates initialize or shift."""

    def select_server(
        self,
        t: float,
        probe_queue: Callable[[int], int],
        rng: np.random.Generator,
    ) -> int:
        """Choose a server index in [0, n_servers) for an arriving job at time t."""
        raise NotImplementedError

    def on_departure(
        self,
        server: int,
        t_arr: float,
        t_dep: float,
        q_at_arrival: int,
        service_time: float | None,
        sojourn_time: float,
    ) -> None:
        """Observe feedback on job departure under Regime A or Regime B."""


def generate_trace(
    n_jobs: int,
    arrival_rate: float,
    arrival_rng: np.random.Generator,
    work_rng: np.random.Generator,
    work_dist: Literal["exponential", "pareto"] = "exponential",
    pareto_alpha: float = 2.1,
) -> Trace:
    """Generate CRN arrival timestamps and unit-mean job works."""
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    if arrival_rate <= 0.0:
        raise ValueError(f"arrival_rate must be > 0, got {arrival_rate}")

    inter_arrivals = arrival_rng.exponential(1.0 / arrival_rate, size=n_jobs)
    arrival_times = np.cumsum(inter_arrivals)

    if work_dist == "exponential":
        works = work_rng.exponential(1.0, size=n_jobs)
    elif work_dist == "pareto":
        if pareto_alpha <= 1.0:
            raise ValueError(f"pareto_alpha must be > 1.0 for finite mean, got {pareto_alpha}")
        xm = (pareto_alpha - 1.0) / pareto_alpha
        works = (work_rng.pareto(pareto_alpha, size=n_jobs) + 1.0) * xm
    else:
        raise ValueError(f"Unknown work_dist {work_dist!r}; expected 'exponential' or 'pareto'")

    return Trace(arrival_times=arrival_times, works=works)


def _validate_rates(
    rates: np.ndarray,
    n_servers: int,
    arrival_rate: float,
    allow_unstable: bool,
    label: str,
) -> np.ndarray:
    arr = np.asarray(rates, dtype=np.float64)
    if arr.shape != (n_servers,):
        raise ValueError(f"{label} must have shape ({n_servers},), got {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{label} must be finite and strictly > 0")
    if not allow_unstable and arrival_rate >= float(np.sum(arr)):
        raise ValueError(
            f"Stability violated at {label}: arrival_rate={arrival_rate} >= sum(rates)={float(np.sum(arr))}"
        )
    return arr.copy()


def run_simulation(
    policy: Policy,
    n_servers: int,
    n_jobs: int,
    arrival_rate: float,
    initial_rates: Sequence[float] | np.ndarray,
    seed: int,
    regime: Literal["A", "B"] = "A",
    work_dist: Literal["exponential", "pareto"] = "exponential",
    pareto_alpha: float = 2.1,
    regime_shifts: Sequence[RegimeShift] = (),
    warmup_jobs: int = 0,
    allow_unstable: bool = False,
    trace: Trace | None = None,
) -> SimResult:
    """Run virtual-time min-heap DES and return per-job traces and summary stats."""
    if regime not in ("A", "B"):
        raise ValueError(f"regime must be 'A' or 'B', got {regime!r}")
    if n_servers < 1:
        raise ValueError(f"n_servers must be >= 1, got {n_servers}")
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    if not (0 <= warmup_jobs < n_jobs):
        raise ValueError(f"warmup_jobs must satisfy 0 <= warmup_jobs < n_jobs ({n_jobs}), got {warmup_jobs}")
    if arrival_rate <= 0.0:
        raise ValueError(f"arrival_rate must be > 0, got {arrival_rate}")

    rates = _validate_rates(initial_rates, n_servers, arrival_rate, allow_unstable, "initial_rates")
    validated_shifts: list[tuple[float, np.ndarray]] = []
    for idx, shift in enumerate(regime_shifts):
        if shift.time < 0.0:
            raise ValueError(f"regime_shifts[{idx}].time must be >= 0, got {shift.time}")
        shift_rates = _validate_rates(
            shift.rates, n_servers, arrival_rate, allow_unstable, f"regime_shifts[{idx}].rates"
        )
        validated_shifts.append((float(shift.time), shift_rates))

    ss_arrival, ss_work, ss_policy = np.random.SeedSequence(seed).spawn(3)
    arrival_rng = np.random.default_rng(ss_arrival)
    work_rng = np.random.default_rng(ss_work)
    policy_rng = np.random.default_rng(ss_policy)

    if trace is None:
        trace = generate_trace(
            n_jobs=n_jobs,
            arrival_rate=arrival_rate,
            arrival_rng=arrival_rng,
            work_rng=work_rng,
            work_dist=work_dist,
            pareto_alpha=pareto_alpha,
        )
    else:
        if len(trace.arrival_times) != n_jobs or len(trace.works) != n_jobs:
            raise ValueError("Provided trace length must match n_jobs")

    policy.reset(n_servers)
    if policy.is_oracle:
        policy.on_rates_updated(rates.copy())

    arrival_times = trace.arrival_times
    works = trace.works

    departure_times = np.empty(n_jobs, dtype=np.float64)
    sojourn_times = np.empty(n_jobs, dtype=np.float64)
    service_times = np.empty(n_jobs, dtype=np.float64)
    assigned_servers = np.empty(n_jobs, dtype=np.int64)
    q_at_arrival = np.empty(n_jobs, dtype=np.int64)

    active_job: list[int | None] = [None] * n_servers
    active_t_start = np.zeros(n_servers, dtype=np.float64)
    active_t_dep = np.zeros(n_servers, dtype=np.float64)
    wait_queues: list[deque[int]] = [deque() for _ in range(n_servers)]
    event_versions = [0] * n_servers

    total_in_system = 0
    t_measure_start = float(arrival_times[warmup_jobs]) if warmup_jobs > 0 else 0.0
    last_t = 0.0
    area = 0.0
    departed_count = 0

    heap: list[tuple[float, int, int, object]] = []
    seq = 0

    # Stream arrivals one-at-a-time to keep heap size O(N + |shifts|) instead of O(n_jobs).
    heapq.heappush(heap, (float(arrival_times[0]), PRIORITY_ARRIVAL, seq, 0))
    seq += 1

    for idx, (shift_time, _) in enumerate(validated_shifts):
        heapq.heappush(heap, (shift_time, PRIORITY_REGIME_SHIFT, seq, idx))
        seq += 1

    max_probes = policy.max_probes
    is_regime_a = regime == "A"

    while heap:
        t, kind, _, payload = heapq.heappop(heap)

        if t > last_t:
            if t > t_measure_start:
                dt = t - (last_t if last_t > t_measure_start else t_measure_start)
                if dt > 0.0:
                    area += total_in_system * dt
            last_t = t

        if kind == PRIORITY_DEPARTURE:
            k, ver = payload  # type: ignore[misc]
            if ver != event_versions[k]:
                continue

            done_job = active_job[k]
            assert done_job is not None
            t_start = float(active_t_start[k])
            t_arr = float(arrival_times[done_job])
            x_service = t - t_start
            w_sojourn = t - t_arr

            departure_times[done_job] = t
            service_times[done_job] = x_service
            sojourn_times[done_job] = w_sojourn

            total_in_system -= 1
            departed_count += 1

            policy.on_departure(
                server=k,
                t_arr=t_arr,
                t_dep=t,
                q_at_arrival=int(q_at_arrival[done_job]),
                service_time=x_service if is_regime_a else None,
                sojourn_time=w_sojourn,
            )

            wq = wait_queues[k]
            if wq:
                next_job = wq.popleft()
                active_job[k] = next_job
                active_t_start[k] = t
                t_dep = t + float(works[next_job]) / float(rates[k])
                active_t_dep[k] = t_dep
                new_ver = event_versions[k] + 1
                event_versions[k] = new_ver
                heapq.heappush(heap, (t_dep, PRIORITY_DEPARTURE, seq, (k, new_ver)))
                seq += 1
            else:
                active_job[k] = None

            if departed_count == n_jobs:
                break

        elif kind == PRIORITY_REGIME_SHIFT:
            shift_idx = int(payload)  # type: ignore[arg-type]
            _, new_rates = validated_shifts[shift_idx]
            for k in range(n_servers):
                if active_job[k] is not None and new_rates[k] != rates[k]:
                    rem_work = max(0.0, (float(active_t_dep[k]) - t) * float(rates[k]))
                    new_t_dep = t + rem_work / float(new_rates[k])
                    active_t_dep[k] = new_t_dep
                    new_ver = event_versions[k] + 1
                    event_versions[k] = new_ver
                    heapq.heappush(heap, (new_t_dep, PRIORITY_DEPARTURE, seq, (k, new_ver)))
                    seq += 1
            rates = new_rates.copy()
            if policy.is_oracle:
                policy.on_rates_updated(rates.copy())

        else:  # PRIORITY_ARRIVAL
            job_idx = int(payload)  # type: ignore[arg-type]
            probed: set[int] = set()

            def probe_queue(server_id: int) -> int:
                if not (0 <= server_id < n_servers):
                    raise ValueError(f"Probed server {server_id} out of range [0, {n_servers})")
                if server_id not in probed:
                    if len(probed) >= max_probes:
                        raise RuntimeError(
                            f"Observability violation: policy probed > max_probes={max_probes} servers"
                        )
                    probed.add(server_id)
                return (1 if active_job[server_id] is not None else 0) + len(wait_queues[server_id])

            k = policy.select_server(t, probe_queue, policy_rng)
            if not (0 <= k < n_servers):
                raise ValueError(f"Selected server {k} out of range [0, {n_servers})")

            q_arr = (1 if active_job[k] is not None else 0) + len(wait_queues[k])
            assigned_servers[job_idx] = k
            q_at_arrival[job_idx] = q_arr
            total_in_system += 1

            if active_job[k] is None:
                active_job[k] = job_idx
                active_t_start[k] = t
                t_dep = t + float(works[job_idx]) / float(rates[k])
                active_t_dep[k] = t_dep
                new_ver = event_versions[k] + 1
                event_versions[k] = new_ver
                heapq.heappush(heap, (t_dep, PRIORITY_DEPARTURE, seq, (k, new_ver)))
                seq += 1
            else:
                wait_queues[k].append(job_idx)

            next_job_idx = job_idx + 1
            if next_job_idx < n_jobs:
                heapq.heappush(heap, (float(arrival_times[next_job_idx]), PRIORITY_ARRIVAL, seq, next_job_idx))
                seq += 1

    horizon = last_t
    measure_duration = horizon - t_measure_start
    time_avg_total_queue = area / measure_duration if measure_duration > 0.0 else 0.0

    post_sojourn = sojourn_times[warmup_jobs:]
    return SimResult(
        arrival_times=arrival_times,
        departure_times=departure_times,
        sojourn_times=sojourn_times,
        service_times=service_times,
        assigned_servers=assigned_servers,
        q_at_arrival=q_at_arrival,
        time_avg_total_queue=time_avg_total_queue,
        horizon=horizon,
        mean_sojourn=float(np.mean(post_sojourn)),
        p95_sojourn=float(np.percentile(post_sojourn, 95)),
        p99_sojourn=float(np.percentile(post_sojourn, 99)),
    )
