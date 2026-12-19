"""The Markov chain: constrained Riemannian Hamiltonian Monte Carlo with dynamic step size.

Ports of ``Sampler.m`` and the modules ``MixingTimeEstimator``, ``MemoryStorage``,
``DynamicRegularizer``, ``DynamicStepSize`` and ``DynamicWeight``, and of ``sample.m``. A
:class:`Sampler` runs ``simd_len`` (four) chains in the lanes of the solver at once; several
samplers on several processes share their estimates of the sampling rate and stop together
(:func:`sample`).
"""
from __future__ import annotations

import contextlib
import math
import multiprocessing
import os
import pickle
import queue as _queue
import re
import signal
import tempfile
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from raven_toolbox.analysis._polytope.barrier import WeightedTwoSidedBarrier
from raven_toolbox.analysis._polytope.diagnostics import effective_sample_size, nanmax, nanmin, rhat
from raven_toolbox.analysis._polytope.hamiltonian import Hamiltonian, implicit_midpoint
from raven_toolbox.analysis._polytope.options import Options, default_options
from raven_toolbox.analysis._polytope.polytope import Polytope, PolytopeNumerical

__all__ = ["SampleResult", "Sampler", "SamplingWarning", "sample"]

TERMINATE_REASONS = {
    1: "samples",
    2: "maxTime",  # or maxStep or the memory limit, see terminate_reason
    3: "stepSize",
}


class SamplingWarning(UserWarning):
    """The sampler stopped early or the samples violate a constraint."""


class _ChainStore:
    """The recorded states ``(lanes, n, draws)`` of a sampler, with amortised appends."""

    def __init__(self, lanes: int, n: int, memory_limit: float = math.inf):
        self.lanes, self.n = lanes, n
        self._buf = np.empty((16, lanes, n))
        self.count = 0
        # the number of records at which the memory limit is exceeded (and the sampler thins or stops); the buffer
        # does not grow beyond it, so that its capacity does not double past the limit
        self._max_records = max(16, int(memory_limit // (lanes * n * 8)) + 2) if math.isfinite(memory_limit) else None

    def append(self, x) -> None:
        if self.count == self._buf.shape[0]:
            capacity = 2 * self._buf.shape[0]
            if self._max_records is not None and self.count < self._max_records:
                capacity = min(capacity, self._max_records)
            bigger = np.empty((capacity, self.lanes, self.n))
            bigger[: self.count] = self._buf[: self.count]
            self._buf = bigger
        self._buf[self.count] = x
        self.count += 1

    @property
    def array(self) -> np.ndarray:
        """View of shape ``(lanes, n, draws)``."""
        return np.moveaxis(self._buf[: self.count], 0, 2)

    @property
    def nbytes(self) -> int:
        return self.count * self.lanes * self.n * 8

    def reset(self) -> None:
        self.count = 0

    def thin_even(self) -> None:
        """Keep every second draw, starting with the second."""
        kept = self._buf[1: self.count: 2].copy()
        self._buf[: kept.shape[0]] = kept
        self.count = kept.shape[0]

    def drop_first(self, first: int) -> None:
        """Keep the draws from the 1-based index ``first`` on."""
        kept = self._buf[first - 1: self.count].copy()
        self._buf[: kept.shape[0]] = kept
        self.count = kept.shape[0]

    def mean(self) -> np.ndarray:
        """Mean over lanes and draws."""
        return self._buf[: self.count].mean(axis=(0, 1))


class _Shared:
    """State that the samplers of several processes share (estimates of the sampling rate, stop code)."""

    def __init__(self, ctx, n_workers: int):
        self.est = ctx.Array("d", [math.nan] * n_workers, lock=False)
        self.rate = ctx.Array("d", [math.nan] * n_workers, lock=False)
        self.stop = ctx.Value("i", 0, lock=False)
        self.n_workers = n_workers


class Sampler:
    """Chains in the lanes of one solver, with the dynamic modules of the MATLAB package.

    Parameters
    ----------
    problem : Polytope
        The prepared polytope.
    opts : Options
        Options; ``opts.n`` is the number of effective samples that the chains together should reach.
    rng : numpy.random.Generator
        Random source of this sampler (independent of the other samplers).
    start_time : float
        ``time.time()`` of the start of the run; ``opts.max_time`` counts from it. The sampling time of the
        output counts from the construction of the sampler, as in the MATLAB package (two clocks).
    index, shared :
        Position of this sampler among ``opts.n_workers`` samplers and their shared state.
    """

    def __init__(self, problem: Polytope, opts: Options, n: int, rng: np.random.Generator, start_time: float,
                 index: int = 0, shared: _Shared | None = None):
        self.problem = problem
        self.opts = opts
        self.N = n
        self.rng = rng
        self.start_time = start_time  # of the run: ``opts.max_time`` counts from it
        self.t0 = time.time()  # of this sampler: ``sample_time`` counts from it (without the preparation)
        self.n_workers = opts.n_workers
        self.index = index
        self.shared = shared
        self._share_cache: dict[str, float] = {}
        self._last_broadcast = time.time()
        self.terminate = 0  # 0 running, 1 enough samples, 2 time / steps / memory, 3 step size too small, < 0 other worker
        self.terminate_reason = ""
        self.freezed = False

        # HMC
        self.ham = Hamiltonian(problem, opts, rng)
        self.step_size = opts.inital_step_size
        self.momentum = 1 - min(1.0, self.step_size / opts.effective_step_size)
        self.x = np.ones((opts.simd_len, 1)) * problem.center[None, :]
        self.i = 1
        self.prob = np.zeros(opts.simd_len)
        self.accept = np.zeros(opts.simd_len, dtype=bool)
        self.ode_step = 0
        self.accumulated_momentum = 0.0
        self.n_effective_step: Any = 0.0
        self.accepted_step: Any = 0.0

        # mixing time
        self.chains = _ChainStore(opts.simd_len, self.ham.n, opts.memory_storage.memory_limit)
        self.mixing_time = math.nan
        self.sample_rate = math.nan
        self.total_num_samples = 0.0
        self.iter_per_record = 1

        self._seen: dict[int, tuple[float, float]] = {}
        self.output: dict = {}

        # modules (the step order of the MATLAB package)
        names = list(dict.fromkeys(("MixingTimeEstimator", "MemoryStorage", *opts.module)))
        classes = {
            "MixingTimeEstimator": _MixingTimeEstimator,
            "MemoryStorage": _MemoryStorage,
            "DynamicRegularizer": _DynamicRegularizer,
            "DynamicStepSize": _DynamicStepSize,
            "DynamicWeight": _DynamicWeight,
        }
        self.module: list[Any] = [classes[name](self) for name in names if name in classes]

        self.v = self.ham.resample(self.x, np.zeros_like(self.x))

    # ------------------------------------------------------------------ #
    def step(self) -> None:
        opts = self.opts
        # v step
        self.v_ = self.ham.resample(self.x, self.v, self.momentum)

        # x step
        h1 = self.ham.h(self.x, self.v_)
        x_, v_, self.ode_step = opts_ode(self.x, self.v_, self.step_size, self.ham, opts)
        if x_ is None:  # the integrator failed: reject in every lane
            self.prob = np.zeros(opts.simd_len)
        else:
            feasible = self.ham.feasible(x_, v_)
            h2 = self.ham.h(x_, -v_)
            with np.errstate(over="ignore", invalid="ignore"):
                ratio = np.exp(h1 - h2)
            # MATLAB's min ignores NaN: min(1, NaN) = 1
            self.prob = np.fmin(1.0, ratio) * feasible
        self.accept = self.rng.random(opts.simd_len) < self.prob
        if x_ is not None:
            self.x = np.where(self.accept[:, None], x_, self.x)
            self.v = np.where(self.accept[:, None], v_, -self.v)
        else:
            self.v = -self.v

        self.accepted_step = self.accepted_step + self.prob
        self.accumulated_momentum = (
            float(np.mean(self.prob)) * self.momentum * self.accumulated_momentum + self.step_size
        )
        self.n_effective_step = self.n_effective_step + self.step_size * self.accumulated_momentum * self.accept
        for module in self.module:
            module.step(self)

        if time.time() - self.start_time > opts.max_time:
            self.terminate, self.terminate_reason = 2, "maxTime"
            return
        if self.i >= opts.max_step:
            self.terminate, self.terminate_reason = 2, "maxStep"
            return
        if self.n_workers > 1:
            self._receive()
            self._broadcast()
        self.i += 1

    def finalize(self) -> None:
        for module in self.module:
            if hasattr(module, "finalize"):
                module.finalize(self)
        if self.n_workers > 1 and self.terminate > 0:
            assert self.shared is not None
            self._broadcast(force=True)
            self.shared.stop.value = self.terminate
        self.output["sample_time"] = time.time() - self.t0
        self.output["terminate"] = self.terminate
        self.output["terminate_reason"] = self.terminate_reason

    # ------------------------------------------------------------------ #
    # sharing between samplers
    # ------------------------------------------------------------------ #
    def share(self, name: str, value: float) -> None:
        if self.n_workers > 1:
            self._share_cache[name] = value

    def _broadcast(self, force: bool = False) -> None:
        """Publish the cached values to the other samplers every ``broadcast_interval`` seconds."""
        if not self._share_cache:
            return
        if not force and time.time() - self._last_broadcast <= self.opts.broadcast_interval:
            return
        assert self.shared is not None
        for name, value in self._share_cache.items():
            (self.shared.est if name == "estNumSamples" else self.shared.rate)[self.index] = value
        self._share_cache = {}
        self._last_broadcast = time.time()

    def _receive(self) -> None:
        assert self.shared is not None
        updated = False
        for j in range(self.n_workers):
            if j == self.index:
                continue
            cur = (self.shared.est[j], self.shared.rate[j])
            if self._seen.get(j) != cur and not all(math.isnan(c) for c in cur):
                self._seen[j] = cur
                updated = True
        stop = self.shared.stop.value
        if stop:
            self.terminate = -stop
            self.terminate_reason = "other worker"
            updated = True
        if updated:
            for module in self.module:
                if hasattr(module, "sync"):
                    module.sync(self)

    def outside(self, name: str) -> float:
        """Sum of a shared quantity over the other samplers (missing values count as 0)."""
        assert self.shared is not None
        arr = self.shared.est if name == "estNumSamples" else self.shared.rate
        return float(sum(0.0 if math.isnan(arr[j]) else arr[j] for j in range(self.n_workers) if j != self.index))


def opts_ode(x, v, h, ham, opts):
    """The integrator of the options (the implicit midpoint rule)."""
    return implicit_midpoint(x, v, h, ham, opts)


# --------------------------------------------------------------------------- #
# modules
# --------------------------------------------------------------------------- #
class _MixingTimeEstimator:
    """Estimates the mixing time, and from it the number of effective samples drawn so far."""

    def __init__(self, s: Sampler):
        self.opts = s.opts.mixing_time_estimator
        self.removed_initial = False
        self.sample_rate = 0.0
        self.sample_rate_outside = 0.0
        self.est_num_samples = 0.0
        self.est_num_samples_outside = 0.0
        self.next_estimate_step = self.opts.initial_step

    def step(self, s: Sampler) -> None:
        if np.mean(s.n_effective_step) > self.next_estimate_step:
            ess = float(nanmin(effective_sample_size(s.chains.array)))
            if not self.removed_initial and ess > 2 * s.opts.n_remove_initial_samples:
                draws = s.chains.count
                k = math.ceil(s.opts.n_remove_initial_samples * (draws / ess))
                s.i = math.ceil(s.i * (1 - k / draws))
                s.accepted_step = s.accepted_step * (1 - k / draws)
                s.chains.drop_first(k)
                self.removed_initial = True
                ess = float(nanmin(effective_sample_size(s.chains.array)))
            s.mixing_time = s.iter_per_record * s.chains.count / ess
            self.sample_rate = s.chains.lanes / s.mixing_time
            self.est_num_samples = s.i * self.sample_rate
            s.share("sampleRate", self.sample_rate)
            s.share("estNumSamples", self.est_num_samples)
            self.update(s)

    def sync(self, s: Sampler) -> None:
        self.est_num_samples_outside = s.outside("estNumSamples")
        self.sample_rate_outside = s.outside("sampleRate")
        self.update(s)

    def update(self, s: Sampler) -> None:
        s.sample_rate = self.sample_rate + self.sample_rate_outside
        s.total_num_samples = self.est_num_samples + self.est_num_samples_outside
        if self.est_num_samples > s.opts.freeze_mcmc_after_samples:
            s.freezed = True
        if s.total_num_samples > s.N and self.removed_initial:
            s.share("estNumSamples", self.est_num_samples)
            s.terminate, s.terminate_reason = 1, "samples"
        elif self.removed_initial:
            ending = _divide(s.N, s.sample_rate) * (np.mean(s.n_effective_step) / s.i)
            self.next_estimate_step = min(self.next_estimate_step * self.opts.step_multiplier, ending)
        else:
            ending = _divide(2 * s.opts.n_remove_initial_samples * s.chains.lanes, self.sample_rate) * (
                np.mean(s.n_effective_step) / s.i
            )
            self.next_estimate_step = min(self.next_estimate_step * self.opts.step_multiplier, ending)


def _divide(a: float, b: float) -> float:
    """``a / b`` with ``inf`` for a zero divisor, as in MATLAB."""
    return math.inf if b == 0 else a / b


class _MemoryStorage:
    """Keeps the chains in memory, thinned so that about 20 records fall on one independent sample."""

    def __init__(self, s: Sampler):
        self.opts = s.opts.memory_storage
        s.chains = _ChainStore(s.opts.simd_len, s.ham.n, self.opts.memory_limit)

    def step(self, s: Sampler) -> None:
        if s.i % s.iter_per_record != 0:
            return
        s.chains.append(s.x)
        # thin the chain if it exceeds the memory limit or holds more records per independent sample than wanted
        if math.isnan(s.mixing_time):
            mixing_time: float = s.i
            record_max: float = 1
        else:
            mixing_time = s.mixing_time
            record_max = mixing_time / self.opts.max_records_per_independent_sample
            if s.chains.count * s.iter_per_record < 20 * mixing_time:
                record_max = record_max / 10  # with fewer than 20 effective samples, record more
        if s.chains.nbytes > self.opts.memory_limit or s.iter_per_record < record_max:
            if 2 * s.iter_per_record < mixing_time:
                s.chains.thin_even()
                s.iter_per_record *= 2
            else:
                s.terminate, s.terminate_reason = 2, "memory"

    def finalize(self, s: Sampler) -> None:
        chains = s.chains.array
        if s.opts.raw_output:
            s.output["chains"] = chains
            return
        count = chains.shape[2]
        lanes = chains.shape[0]
        if count == 0:
            s.output["chains"] = np.zeros((s.problem.T.shape[0], 0))
            s.output["n_draws"] = np.zeros(lanes, dtype=int)
            s.output["ess"] = np.zeros(lanes)
            return
        if self.opts.thin_output:
            ess = nanmin(effective_sample_size(chains), axis=0)
        else:
            ess = count * np.ones(lanes)
        out = []
        n_draws = np.zeros(lanes, dtype=int)
        ess_out = np.zeros(lanes)
        for i in range(lanes):
            gap = max(1, math.ceil(count / ess[i]))
            out_i = chains[i][:, ::gap]
            n_draws[i] = out_i.shape[1]
            ess_out[i] = nanmin(effective_sample_size(out_i))  # of the thinned chain
            out.append(s.problem.T @ out_i + s.problem.y[:, None])
        s.output["chains"] = np.hstack(out)
        s.output["n_draws"] = n_draws
        s.output["ess"] = ess_out


class _DynamicRegularizer:
    """Updates the term added to the Hessian of the barrier (needed for free variables)."""

    def __init__(self, s: Sampler):
        s.ham.barrier.extra_hessian = 1.0
        self.bound = 1.0

    def step(self, s: Sampler) -> None:
        self.bound = np.maximum(np.maximum(np.abs(s.x), 1), self.bound)
        if not s.freezed:
            # the n factor is due to the tv_ball example of the MATLAB package
            if np.any(2 / (self.bound * self.bound) < s.ham.n * s.ham.barrier.extra_hessian):
                s.ham.barrier.extra_hessian = 0.5 / (s.ham.n * self.bound * self.bound)
                s.ham.move(s.x, True)  # update the cache used in the barrier
                s.v = s.ham.resample(s.x, np.zeros_like(s.x))


class _DynamicStepSize:
    """Chooses the step size: a warm-up from small steps, then shrinking while steps fail."""

    def __init__(self, s: Sampler):
        self.opts = s.opts.dynamic_step_size
        self.consecutive_bad_step: Any = 0.0
        self.iter_since_shrink = 0
        self.reject_since_shrink: Any = 0.0
        self.ode_step_since_shrink: Any = 0.0
        self.warmup_finished = False
        if self.opts.warm_up_step > 0:
            s.step_size = 1e-3
        else:
            self.warmup_finished = True

    def step(self, s: Sampler) -> None:
        o = self.opts
        # warm-up phase
        bad_step = (s.prob < 0.5) | (s.ode_step == s.opts.max_ode_step)
        self.consecutive_bad_step = bad_step * self.consecutive_bad_step + bad_step
        warmup_ratio = np.mean(s.n_effective_step) / o.warm_up_step

        if warmup_ratio < 1 and not self.warmup_finished and np.max(self.consecutive_bad_step) < o.max_consecutive_bad_step:
            s.step_size = s.opts.inital_step_size * min(warmup_ratio + 1e-2, 1)
            s.momentum = 1 - min(1.0, s.step_size / s.opts.effective_step_size)
            return

        if not self.warmup_finished:
            s.i = 1
            s.accepted_step = 0.0
            s.n_effective_step = 0.0
            s.chains.reset()
            self.warmup_finished = True

        self.iter_since_shrink += 1
        self.reject_since_shrink = self.reject_since_shrink + 1 - s.prob
        self.ode_step_since_shrink += s.ode_step

        # shrink the step during the warm-up phase
        if not s.freezed:
            shrink = False
            shifted_iter = self.iter_since_shrink + 20 / (1 - s.momentum)
            target_probability = (1 - s.momentum) ** (2 / 3) / 4
            if np.max(self.reject_since_shrink) > target_probability * shifted_iter:
                shrink = True
            if np.max(self.consecutive_bad_step) > o.max_consecutive_bad_step:
                shrink = True
            if np.max(self.ode_step_since_shrink) > o.target_ode_step * shifted_iter:
                shrink = True
            if shrink:
                self.iter_since_shrink = 0
                self.reject_since_shrink = 0.0
                self.ode_step_since_shrink = 0.0
                self.consecutive_bad_step = 0.0
                s.step_size = s.step_size / o.shrink_factor
                s.momentum = 1 - min(0.999, s.step_size / s.opts.effective_step_size)
                if s.step_size < o.min_step_size:
                    s.terminate, s.terminate_reason = 3, "stepSize"
            self.iter_since_shrink += 1
        elif np.max(self.consecutive_bad_step) > o.max_consecutive_bad_step:
            s.x = np.ones((s.x.shape[0], 1)) * s.chains.mean()[None, :]
            s.v = s.ham.resample(s.x, np.zeros_like(s.x))
            self.iter_since_shrink = 0
            self.reject_since_shrink = 0.0
            self.ode_step_since_shrink = 0.0
            self.consecutive_bad_step = 0.0


class _DynamicWeight:
    """Raises the weights of the barrier terms whose leverage score is large."""

    def __init__(self, s: Sampler):
        extra = s.ham.barrier.extra_hessian
        s.ham.barrier = WeightedTwoSidedBarrier(s.ham.barrier.lb, s.ham.barrier.ub, s.problem.w)
        s.ham.barrier.extra_hessian = extra
        self.consecutive_bad_step = 0.0

    def step(self, s: Sampler) -> None:
        bad_step = (s.prob < 0.5) | (s.ode_step == s.opts.max_ode_step)
        self.consecutive_bad_step = bad_step * self.consecutive_bad_step + bad_step
        if not s.freezed and not np.all(s.accept):
            lsc = nanmax(s.ham.lsc, axis=0)
            w = s.ham.barrier.w
            threshold = 4 if np.max(self.consecutive_bad_step) > 2 else 16
            idx = np.flatnonzero(lsc > threshold * w)
            if idx.size:
                s.ham.barrier.w[idx] = np.minimum(s.ham.barrier.w[idx] * threshold, 1)
                s.ham.move(s.x, True)
                s.v = s.ham.resample(s.x, np.zeros_like(s.x))


# --------------------------------------------------------------------------- #
# sample
# --------------------------------------------------------------------------- #
@dataclass
class SampleResult:
    """Result of :func:`sample`.

    Attributes
    ----------
    samples : ndarray, shape (n_original, total_draws)
        The draws of all chains in the variables of the problem, chain after chain.
    n_draws : ndarray
        Draws of each chain (``samples`` holds them in consecutive blocks of this length).
    ess : ndarray
        Effective sample size of each chain after thinning (the smallest over the coordinates).
    terminate : list of int
        Why each chain group stopped: 1 enough effective samples, 2 maximum time, steps or
        memory, 3 step size too small, negative if another group stopped.
    terminate_reason : list of str
        The same as text: ``samples``, ``maxTime``, ``maxStep``, ``memory``, ``stepSize`` or ``other worker``.
    rhat : ndarray
        Split R-hat of every original variable.
    problem : Polytope
    opts : Options
    prepare_time, sample_time : float
        Seconds; the sampling time is summed over the workers.
    """

    samples: np.ndarray
    n_draws: np.ndarray
    ess: np.ndarray
    terminate: list[int]
    terminate_reason: list[str]
    rhat: np.ndarray
    problem: Polytope
    opts: Options
    prepare_time: float
    sample_time: float
    extra: dict = field(default_factory=dict)


def _run_sampler(problem, opts, n, seed_state, start_time, index, shared, parent=None):
    rng = np.random.Generator(np.random.PCG64(seed_state))
    s = Sampler(problem, opts, n, rng, start_time, index, shared)
    last_check = time.time()
    with np.errstate(all="ignore"):
        while s.terminate == 0:
            s.step()
            if parent is not None and time.time() - last_check > 1.0:
                # a worker whose parent has gone (killed, interrupted) stops instead of running to ``max_time``
                last_check = time.time()
                if not parent.is_alive():
                    return None
        s.finalize()
    return s.output


def _worker(blob_path, seed_state, start_time, index, shared, queue, folders):
    try:
        from raven_toolbox.analysis._polytope import solver

        solver.adopt_folders(folders)
        with open(blob_path, "rb") as fh:
            problem, opts, n = pickle.load(fh)  # noqa: S301 - written by the parent of this process
        parent = multiprocessing.parent_process()
        out = _run_sampler(problem, opts, n, seed_state, start_time, index, shared, parent)
        if out is not None:
            queue.put((index, out, None))
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        queue.put((index, None, f"{exc!r}\n{traceback.format_exc()}"))


def importing_main() -> bool:
    """Whether this process is a spawned or forkserver child that is importing the main script.

    ``multiprocessing`` marks such a process while it runs the script, and refuses to start processes from it.
    A script without ``if __name__ == "__main__":`` gets here when it starts workers.
    """
    return bool(getattr(multiprocessing.current_process(), "_inheriting", False))


MAIN_GUARD_MESSAGE = (
    "the call starts new processes, which import the main script again: put it into a function and call that "
    'under `if __name__ == "__main__":` (a Jupyter notebook or an interactive session needs no guard)'
)


def _check_main_guard() -> None:
    """Refuse to start workers from a script that is being imported by a worker (no ``__main__`` guard)."""
    if importing_main():
        raise RuntimeError(f"n_workers > 1: {MAIN_GUARD_MESSAGE}.")


@contextlib.contextmanager
def _sigterm_as_exit():
    """In the main thread, let SIGTERM end the run like an exception, so that the workers are stopped."""
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        yield
        return

    def handler(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


# the parent waits at most this long after ``max_time`` for the workers: the larger of the seconds and the fraction
_GRACE_MIN = 60.0
_GRACE_FRACTION = 0.5


def _remove_stale_blobs(max_age: float = 86400.0) -> None:
    """Remove the polytope files of runs that were killed: ``raven-crhmc-<pid>-*.pkl`` of a process that has
    ended, older than ``max_age`` seconds."""
    pattern = re.compile(r"raven-crhmc-(\d+)-.*\.pkl$")
    tmp = Path(tempfile.gettempdir())
    try:
        entries = list(tmp.glob("raven-crhmc-*.pkl"))
    except OSError:
        return
    for entry in entries:
        m = pattern.match(entry.name)
        if m is None:
            continue
        try:
            os.kill(int(m.group(1)), 0)
            continue  # the process is alive
        except ProcessLookupError:
            pass
        except OSError:
            continue
        try:
            if time.time() - entry.stat().st_mtime > max_age:
                entry.unlink()
        except OSError:
            continue


def _run_workers(polytope, opts, n, seeds, start, target=None):
    """Run ``opts.n_workers`` samplers in processes and collect their outputs (in the order of the workers).

    The processes are daemons and are stopped (and joined) whatever happens: an error of a worker, a worker that
    ends without a result (killed, out of memory), ``KeyboardInterrupt`` and SIGTERM of this process.
    """
    from raven_toolbox.analysis._polytope import solver

    ctx = multiprocessing.get_context("spawn")
    _remove_stale_blobs()
    fd, blob_path = tempfile.mkstemp(prefix=f"raven-crhmc-{os.getpid()}-", suffix=".pkl")
    procs: list = []
    queue = None
    results: dict[int, dict] = {}
    try:
        # The polytope is pickled once, into a file that the workers read: a process that gets it through its
        # start-up pipe makes the parent wait in ``start()`` until the child has imported the package and read
        # all of it, so that the workers would start one after the other.
        with os.fdopen(fd, "wb") as fh:
            pickle.dump((polytope, opts, n), fh, protocol=pickle.HIGHEST_PROTOCOL)
        shared = _Shared(ctx, opts.n_workers)
        queue = ctx.Queue()
        folders = solver.unpacked_folders()
        procs = [
            ctx.Process(target=_worker if target is None else target, args=(blob_path, seeds[j], start, j, shared, queue, folders), daemon=True)
            for j in range(opts.n_workers)
        ]
        with _sigterm_as_exit():
            for p in procs:
                p.start()
            # the samplers stop at ``max_time`` of the run clock; a worker that is still there a grace period later
            # is stalled
            deadline = math.inf
            if math.isfinite(opts.max_time):
                deadline = max(start + opts.max_time, time.time()) + max(_GRACE_MIN, _GRACE_FRACTION * opts.max_time)
            while len(results) < len(procs):
                try:
                    index, out, err = queue.get(timeout=1.0)
                except _queue.Empty:
                    gone = [j for j, p in enumerate(procs) if j not in results and p.exitcode is not None]
                    if not gone:
                        if time.time() > deadline:
                            late = [j for j in range(len(procs)) if j not in results]
                            raise RuntimeError(
                                f"sampler processes {late} did not finish within the time limit of {opts.max_time:g} s "
                                "plus a grace period (they are stopped)"
                            ) from None
                        continue
                    try:  # a result that was sent just before the process ended
                        index, out, err = queue.get(timeout=1.0)
                    except _queue.Empty:
                        j = gone[0]
                        raise RuntimeError(
                            f"sampler process {j} ended with exit code {procs[j].exitcode} without a result "
                            "(it was killed, ran out of memory, or could not start: a script that starts workers "
                            "needs `if __name__ == \"__main__\":`)"
                        ) from None
                if err is not None:
                    # A worker sends its error as text, not as an exception object (which may not pickle), so the
                    # class is recognised from the text; the class starts the fallback of sample_crhmc.
                    if err.startswith("PolytopeNumerical("):
                        raise PolytopeNumerical(f"a sampler process failed: {err}")
                    raise RuntimeError(f"a sampler process failed: {err}")
                results[index] = out
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(5)
        for p in procs:  # a stopped process or one that ignores SIGTERM
            if p.is_alive():
                p.kill()
                p.join(1)
        if queue is not None:
            queue.close()
            queue.cancel_join_thread()
        with contextlib.suppress(OSError):
            os.unlink(blob_path)
    return [results[j] for j in range(opts.n_workers)]


def _shuffle_seed() -> int:
    """A seed from the operating system, so that unseeded runs differ."""
    return int(np.random.SeedSequence().generate_state(1)[0] % 2**31)


def sample(problem: dict, n: int, opts: Options | None = None) -> SampleResult:
    """Sample the uniform distribution on a polytope until ``n`` effective samples are reached.

    Port of ``sample.m``. The polytope ``{aeq x = beq, aineq x <= bineq, lb <= x <= ub}`` is prepared
    (:class:`~raven_toolbox.analysis._polytope.polytope.Polytope`), and ``opts.n_workers`` samplers
    with four chains each run until the estimated effective sample sizes of all chains together exceed
    ``n``, the time ``opts.max_time`` has passed, ``opts.max_step`` steps are done, the memory limit is
    reached or the step size becomes too small. Samplers on several processes use independent random
    streams of the seed.

    Parameters
    ----------
    problem : dict
        ``aeq``, ``beq``, ``aineq``, ``bineq``, ``lb``, ``ub`` (see :class:`Polytope`).
    n : int
        Number of effective samples wanted.
    opts : Options, optional
        Default: :func:`default_options`.

    Returns
    -------
    SampleResult

    Warns
    -----
    SamplingWarning
        If the sampler stopped before ``n`` effective samples, or the samples violate a constraint.
    """
    start = time.time()
    t0 = time.perf_counter()
    opts = default_options() if opts is None else opts
    if opts.n_workers > 1 and multiprocessing.current_process().daemon:
        warnings.warn(
            "n_workers > 1 needs child processes, which a daemonic process (a worker of a multiprocessing pool) "
            "cannot start: one sampler runs.", SamplingWarning, stacklevel=2)
        opts.n_workers = 1
    if opts.n_workers > 1:
        _check_main_guard()
    if opts.seed is None:
        opts.seed = _shuffle_seed()
    if not (isinstance(opts.seed, (int, np.integer)) and 0 <= opts.seed < 2**32):
        raise ValueError("opts.seed must be a non-negative integer below 2^32.")
    with np.errstate(all="ignore"):
        polytope = Polytope(problem, opts)
    prepare_time = time.perf_counter() - t0

    if polytope.n == 0:
        warnings.warn("The domain consists only of a single point.", SamplingWarning, stacklevel=2)
        samples = polytope.y.reshape(-1, 1)
        # as in sample.m: one draw; R-hat is 1 and there is no effective sample size to report
        return SampleResult(samples, np.array([1]), np.zeros(0), [1], ["samples"], np.ones(samples.shape[0]),
                            polytope, opts, prepare_time, 0.0)

    seeds = np.random.SeedSequence(opts.seed).spawn(max(opts.n_workers, 1))
    if opts.n_workers == 1:
        outputs = [_run_sampler(polytope, opts, n, seeds[0], start, 0, None)]
    else:
        outputs = _run_workers(polytope, opts, n, seeds, start)

    samples = np.hstack([o["chains"] for o in outputs]) if not opts.raw_output else None
    n_draws = np.concatenate([o["n_draws"] for o in outputs])
    ess = np.concatenate([o["ess"] for o in outputs])
    result = SampleResult(
        samples=samples,
        n_draws=n_draws,
        ess=ess,
        terminate=[o["terminate"] for o in outputs],
        terminate_reason=[o["terminate_reason"] for o in outputs],
        rhat=rhat(samples, n_draws) if samples is not None else np.zeros(0),
        problem=polytope,
        opts=opts,
        prepare_time=prepare_time,
        sample_time=float(sum(o["sample_time"] for o in outputs)),
    )
    if not opts.raw_output:
        _check_output(result, n)
    return result


def _check_output(res: SampleResult, n: int) -> None:
    """Warn if the sampler stopped early or the samples violate the constraints (``check_output.m``)."""
    reasons = set(res.terminate_reason)
    stopped = reasons & {"maxTime", "maxStep", "memory", "stepSize"}
    if stopped:
        warnings.warn(
            f"Sampling stopped on {', '.join(sorted(reasons))} before {n} effective samples were reached "
            f"({np.sum(res.ess):.0f} effective samples after thinning, {int(np.sum(res.n_draws))} draws).",
            SamplingWarning,
            stacklevel=3,
        )
    p = res.problem.original
    s = res.samples
    tol = 1e-8
    r_eq = scale_eq = r_in = scale_in = 0.0
    r_bound = -np.inf
    max_s = 0.0
    block = 1000
    for first in range(0, s.shape[1], block):
        b = s[:, first:first + block]
        if p["aeq"].shape[0]:
            r_eq = max(r_eq, float(np.max(np.abs(p["aeq"] @ b - p["beq"][:, None]))))
            scale_eq = max(scale_eq, float(np.max(abs(p["aeq"]) @ np.abs(b) + np.abs(p["beq"])[:, None])))
        if p["aineq"].shape[0]:
            r_in = max(r_in, float(np.max(p["aineq"] @ b - p["bineq"][:, None])))
            scale_in = max(scale_in, float(np.max(abs(p["aineq"]) @ np.abs(b) + np.abs(p["bineq"])[:, None])))
        with np.errstate(invalid="ignore"):
            r_bound = max(r_bound, float(np.max(p["lb"][:, None] - b)), float(np.max(b - p["ub"][:, None])))
        max_s = max(max_s, float(np.max(np.abs(b))))
    if p["aeq"].shape[0] and r_eq > tol * (1 + scale_eq):
        warnings.warn(f"The samples violate Aeq x = beq by up to {r_eq:.2e}.", SamplingWarning, stacklevel=3)
    if p["aineq"].shape[0] and r_in > tol * (1 + scale_in):
        warnings.warn(f"The samples violate Aineq x <= bineq by up to {r_in:.2e}.", SamplingWarning, stacklevel=3)
    if r_bound > tol * (1 + max_s):
        warnings.warn(f"The samples violate lb <= x <= ub by up to {r_bound:.2e}.", SamplingWarning, stacklevel=3)
