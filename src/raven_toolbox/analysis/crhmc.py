"""Constrained Riemannian Hamiltonian Monte Carlo flux sampling (RAVEN's ``sampleCRHMC``).

:func:`sample_crhmc` draws near-uniform flux vectors from the flux polytope
``{v : S v = 0, lb <= v <= ub}`` with the algorithm of Kook, Lee, Shen and Vempala (2022, NeurIPS,
arXiv:2202.01908) as implemented in the MATLAB package PolytopeSampler (Chen et al. 2023,
https://github.com/ConstrainedSampler/PolytopeSamplerMatlab, GPL-3.0). The Python port of that
package is in :mod:`raven_toolbox.analysis._polytope`; the sparse Cholesky factorisations are done by
a compiled solver library (see :mod:`raven_toolbox.analysis._polytope.solver` for where it is found).

The chain moves in the subspace ``S v = 0`` with the Hessian of the logarithmic barrier of the bounds
as Riemannian metric, so the step shrinks near a bound and stretches along the long directions of
the polytope. The presolve removes reactions that are fixed by the stoichiometry and the bounds, the
step size and the regularisation are tuned while the chain runs, and the run stops when the estimated
effective sample size reaches ``n_samples``. The method needs neither rounding nor a nullspace basis
and works with the sparse stoichiometric matrix, which suits large and ill-conditioned polytopes such
as enzyme-constrained models.

Relation to RAVEN MATLAB
------------------------
:func:`sample_crhmc` follows ``sampleCRHMC.m`` option by option (the names are the snake-case forms:
``min_flux_width``, ``flux_bounds``, ``solver_threshold``, ``solver_build``, ``threads``, ``max_step``,
``run_parallel``, ``n_workers``, ``max_time``, ``seed``, ``fallback``), with the same defaults, the same
rule for thin reactions and the same fields in the information object. The draws differ from the draws
of MATLAB because the random number generators differ.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import math
import multiprocessing
import time
import warnings
from dataclasses import dataclass, field

import cobra
import numpy as np
import pandas as pd
import scipy.sparse as sp
from cobra.exceptions import OptimizationError

from raven_toolbox.analysis._polytope import sampler as _sampler
from raven_toolbox.analysis._polytope.diagnostics import effective_sample_size, nanmax, nanmin
from raven_toolbox.analysis._polytope.options import default_options
from raven_toolbox.analysis._polytope.polytope import PolytopeNumerical
from raven_toolbox.analysis._polytope.sampler import SamplingWarning
from raven_toolbox.analysis._polytope.solver import SolverNotAvailable, load_library
from raven_toolbox.utils.parallel import available_cpus
from raven_toolbox.utils.solver import set_raven_tolerance

__all__ = ["CRHMCInfo", "SamplingError", "SamplingWarning", "sample_crhmc", "select_crhmc_draws"]


class SamplingError(RuntimeError):
    """The sampler cannot produce draws for this model."""


@dataclass
class CRHMCInfo:
    """Information about a run of :func:`sample_crhmc`.

    Attributes
    ----------
    n_samples_drawn : int
        Draws of all chains before the selection of ``n_samples``.
    prepare_time, sample_time, fva_time : float
        Seconds; the sampling time is summed over the workers.
    n_dimensions : int
        Free variables after the removal of fixed reactions (not the dimension of the polytope: the
        equality constraints that remain are ignored).
    dimension : int
        ``n_dimensions`` minus the rank of the remaining equality constraints, the dimension of the polytope
        that is sampled (assuming that the remaining equality constraints have full rank).
    rhat : ndarray
        Split R-hat of every reaction over the chains, each chain cut in two halves; below 1.01 means
        that the chains agree. It uses all drawn columns, also those that are not returned.
    rhat_max : float
        Its maximum.
    ess : ndarray
        Smallest effective sample size over the free reactions, for each chain (of the returned draws when
        fewer than the drawn ones are returned).
    n_draws : ndarray
        Draws of each chain after thinning by the sampler and before the selection of ``n_samples``.
    n_returned : ndarray
        Draws of each chain in the returned samples.
    terminate : list of int
        1 if the effective sample size was reached, 2 for ``max_time``, ``max_step`` or the memory limit,
        3 if the step size became too small, negative if another worker stopped; one entry per worker.
    terminate_reason : list of str
        ``"samples"``, ``"maxTime"``, ``"maxStep"``, ``"memory"``, ``"stepSize"`` or ``"other worker"``.
    fixed_rxns : list of str
        Ids of the reactions fixed because of ``min_flux_width``.
    thin_free_rxns : list of str
        Reactions with a range below ``min_flux_width`` that stay free because they are coupled to a wider reaction.
    flux_bounds : pandas.DataFrame or None
        The flux ranges used (columns ``minimum`` and ``maximum``), ``None`` if ``min_flux_width`` is 0 and none
        were given.
    seed : int
        The seed of the sampler.
    solver_build : str
        ``"openmp"`` or ``"serial"``.
    threads : int
        Threads used by the solver.
    fallback : bool
        True if the run was repeated with the thin reactions fixed (see ``fallback`` of :func:`sample_crhmc`).
    fallback_reason : str
        Why the first run failed, empty if there was no fallback. With a fallback ``fixed_rxns`` and
        ``thin_free_rxns`` describe the repeated run.
    """

    n_samples_drawn: int
    prepare_time: float
    sample_time: float
    fva_time: float
    n_dimensions: int
    dimension: int
    rhat: np.ndarray
    rhat_max: float
    ess: np.ndarray
    n_draws: np.ndarray
    n_returned: np.ndarray
    terminate: list[int]
    terminate_reason: list[str]
    fixed_rxns: list[str]
    thin_free_rxns: list[str]
    flux_bounds: pd.DataFrame | None
    seed: int
    solver_build: str
    threads: int
    fallback: bool = False
    fallback_reason: str = ""
    extra: dict = field(default_factory=dict, repr=False)


# --------------------------------------------------------------------------- #
# selection of the draws
# --------------------------------------------------------------------------- #
def select_crhmc_draws(n_draws, n_samples: int) -> np.ndarray:
    """Choose the columns to return from the draws of several chains (``selectCRHMCDraws.m``).

    The chains made ``n_draws`` draws each and their columns are concatenated in chain order. If there are
    more than ``n_samples`` draws, exactly ``n_samples`` columns are chosen: a chain that made fewer draws
    than its share returns all of them, and the other chains share the rest, so that their numbers differ by
    at most one (a chain later in the order gets the larger number when the chains made the same number of
    draws). When ``n_samples`` is below the number of chains only some chains contribute. Within a chain the
    draws are evenly spaced and in draw order.

    Returns
    -------
    ndarray of int
        Zero-based column indices in increasing order; all columns if there are at most ``n_samples`` draws.
    """
    n_draws = np.asarray(n_draws, dtype=int)
    total = int(n_draws.sum())
    if total <= n_samples:
        return np.arange(total)
    order = np.argsort(n_draws, kind="stable")
    quota = np.zeros(n_draws.size, dtype=int)
    remaining = n_samples
    for k, c in enumerate(order):
        quota[c] = min(n_draws[c], remaining // (n_draws.size - k))
        remaining -= quota[c]
    edges = np.concatenate([[0], np.cumsum(n_draws)])
    cols = []
    for c in range(n_draws.size):
        q = quota[c]
        if q > 0:
            cols.append(edges[c] + np.floor((np.arange(1, q + 1) - 0.5) * n_draws[c] / q).astype(int))
    return np.concatenate(cols) if cols else np.zeros(0, dtype=int)


# --------------------------------------------------------------------------- #
# flux variability analysis and the rule for thin reactions
# --------------------------------------------------------------------------- #
# A pool of processes costs more than a few linear programs: a process that is forked is ready at once, one that is
# started (spawn, forkserver: the default on Windows, macOS and Python 3.14) imports the packages and the model first,
# which takes several seconds.
_POOL_MIN_REACTIONS = 100
_POOL_MIN_REACTIONS_STARTED = 700
# processes of the pool at most: every process holds a copy of the model
_POOL_MAX_PROCESSES = 16
# factor of the objective of the flux variability programs: the solver stops early when the gain of a step is tiny,
# which a flux range of 1e-7 gives with a unit coefficient (GLPK returned 60 % of the maximum)
_OBJECTIVE_SCALE = 1e3
# a linear program of the analysis that takes longer than this many seconds (the simplex method can stall on a
# degenerate vertex; the usual program takes milliseconds) is stopped and solved again with other scales of the objective
_PROGRAM_TIMEOUT = 5
_OBJECTIVE_SCALES_RETRY = (1e6, 1.0)
# tolerance of the verified ends (absolute, as the feasibility tolerance of the solvers)
_END_TOLERANCE = 1e-9


def _ranges_chunk(model, fwd, rev, chunk, lbv, ubv, verify):
    """Minimal and maximal flux of the reactions ``chunk`` (indices) of ``model``, which has no other objective.

    Returns ``(ranges, n_solved)``; a program that fails gives NaN. With GLPK all maxima come first and
    then all minima in the order of ``chunk``; with Gurobi each reaction has its maximum and then its minimum
    (as ``getAllowedBounds``). Every program maximises, with the
    coefficients ``K`` for the maximum and ``-K`` for the minimum (``K`` is ``_OBJECTIVE_SCALE``), and the value is
    divided by ``K``. A program that fails or takes longer than ``_PROGRAM_TIMEOUT`` seconds is solved again with
    the scales ``_OBJECTIVE_SCALES_RETRY``. With ``verify`` the solutions of the programs are used to close ends: if a solution has
    the flux of a reaction of the chunk at its model bound (within ``_END_TOLERANCE``), that end is the bound and its
    program is skipped (the rule of ``getAllowedBounds`` with ``verifyEnds``). Every chunk keeps its own state.
    """
    solver = model.solver
    objective = solver.objective
    objective.direction = "max"
    timeout = solver.configuration.timeout
    solver.configuration.timeout = _PROGRAM_TIMEOUT
    try:
        return _ranges_programs(model, fwd, rev, chunk, lbv, ubv, verify)
    finally:
        solver.configuration.timeout = timeout


def _ranges_programs(model, fwd, rev, chunk, lbv, ubv, verify):
    solver = model.solver
    objective = solver.objective
    out = np.full((len(chunk), 2), np.nan)
    known = np.zeros((len(chunk), 2), dtype=bool)  # column 0: minimum, column 1: maximum
    lb_c, ub_c = lbv[chunk], ubv[chunk]
    f_names = [fwd[i].name for i in chunk]
    r_names = [rev[i].name for i in chunk]
    n_solved = 0
    # GLPK needs less time when all maxima come first and then all minima (the next program starts near the last
    # solution); the reaction-by-reaction order of ``getAllowedBounds`` makes it stall on some programs. Gurobi
    # saves programs with it (the verified ends), and loses nothing.
    if "gurobi" in type(solver).__module__:
        sequence = [(k, col, sign) for k in range(len(chunk)) for col, sign in ((1, 1.0), (0, -1.0))]
    else:
        sequence = [(k, col, sign) for col, sign in ((1, 1.0), (0, -1.0)) for k in range(len(chunk))]
    for k, col, sign in sequence:
        i = chunk[k]
        if verify and known[k, col]:
            out[k, col] = ub_c[k] if col else lb_c[k]
            continue
        try:
            for scale in (_OBJECTIVE_SCALE, *_OBJECTIVE_SCALES_RETRY):
                objective.set_linear_coefficients({fwd[i]: sign * scale, rev[i]: -sign * scale})
                out[k, col] = sign * model.slim_optimize(error_value=math.nan) / scale
                if math.isfinite(out[k, col]):
                    break
            n_solved += 1
            if verify and math.isfinite(out[k, col]):
                pv = solver.primal_values
                x = np.array([pv[a] - pv[b] for a, b in zip(f_names, r_names, strict=True)])
                if np.all(np.isfinite(x)):
                    known[:, 0] |= np.isfinite(lb_c) & (x <= lb_c + _END_TOLERANCE)
                    known[:, 1] |= np.isfinite(ub_c) & (x >= ub_c - _END_TOLERANCE)
        finally:
            objective.set_linear_coefficients({fwd[i]: 0.0, rev[i]: 0.0})
    return out, n_solved


_WORKER: dict = {}


def _pool_init(model) -> None:
    _WORKER["model"] = model
    _WORKER["fwd"] = [r.forward_variable for r in model.reactions]
    _WORKER["rev"] = [r.reverse_variable for r in model.reactions]


def _pool_task(args):
    chunk, lbv, ubv, verify = args
    return _ranges_chunk(_WORKER["model"], _WORKER["fwd"], _WORKER["rev"], chunk, lbv, ubv, verify)


def _pool_threshold() -> int:
    """Number of reactions from which a pool pays: a pool of forked processes starts at once, the others do not."""
    return _POOL_MIN_REACTIONS if multiprocessing.get_start_method() == "fork" else _POOL_MIN_REACTIONS_STARTED


class _Fva:
    """Flux variability analysis of a model without objective, with bounds that can be replaced.

    The linear programs of a list of reactions run in a pool of processes (as ``getAllowedBounds`` uses ``parfor``)
    when ``run_parallel`` is true, there are at least 100 reactions (700 where the processes are started and not
    forked) and the process has more than one core; the pool
    has one process per core available to the process (at most 16), not the number of cores of the machine, and
    reaction ``k`` of the list goes to process ``k`` modulo the number of processes. Otherwise, and when the pool
    fails, they run in this process, with the coefficients of the one variable that a program needs set directly,
    which is much cheaper than replacing the objective of the model. A program that fails gives NaN, as in the
    MATLAB package. ``n_solved`` counts the linear programs that were solved.
    """

    def __init__(self, model: cobra.Model, run_parallel: bool):
        self.model = model
        self.run_parallel = run_parallel
        self.ids = [r.id for r in model.reactions]
        self.index = {rid: i for i, rid in enumerate(self.ids)}
        self.time = 0.0
        self.n_solved = 0
        # no objective: each program sets its own coefficients and resets them
        model.objective = {model.reactions[0]: 0.0}
        self._fwd = [r.forward_variable for r in model.reactions]
        self._rev = [r.reverse_variable for r in model.reactions]

    def _set_coefficients(self, coefficients: dict[int, float]) -> None:
        coefs = {}
        for i, c in coefficients.items():
            coefs[self._fwd[i]] = c
            coefs[self._rev[i]] = -c
        self.model.solver.objective.set_linear_coefficients(coefs)

    def ranges(self, idx=None, lb=None, ub=None, verify: bool = False) -> np.ndarray:
        """``(n, 2)`` array of the minimal and maximal flux of the reactions ``idx`` (default all); NaN where the
        program failed. With ``verify`` ends that a solution of another program already reaches at a bound of the
        model are not solved again (see ``_ranges_chunk``)."""
        t = time.perf_counter()
        model = self.model
        idx = np.arange(len(self.ids)) if idx is None else np.asarray(idx, dtype=int)
        workers = min(available_cpus(), _POOL_MAX_PROCESSES, idx.size)
        out = None
        with model:
            if lb is not None:
                self._set_bounds(lb, ub)
            lbv = np.array([r.lower_bound for r in model.reactions])
            ubv = np.array([r.upper_bound for r in model.reactions])
            if self.run_parallel and idx.size >= _pool_threshold() and workers > 1:
                out = self._try_pool(idx, lbv, ubv, verify, workers)
            if out is None:
                out, n = _ranges_chunk(model, self._fwd, self._rev, idx, lbv, ubv, verify)
                self.n_solved += n
        # LP noise can put the maximum of a reaction with a range of zero below its minimum
        out[:, 1] = np.where(out[:, 1] < out[:, 0], out[:, 0], out[:, 1])
        self.time += time.perf_counter() - t
        return out

    def _try_pool(self, idx, lbv, ubv, verify: bool, workers: int) -> np.ndarray | None:
        """The ranges from a pool of processes, or ``None`` (with a warning) when no pool can be used."""
        if multiprocessing.current_process().daemon:
            reason = "a daemonic process (a worker of a multiprocessing pool) cannot start processes"
        else:
            try:
                return self._ranges_pool(idx, lbv, ubv, verify, workers)
            except Exception as exc:  # noqa: BLE001 - a dead process, no pipe, a task that fails: the serial loop decides
                reason = f"the pool failed ({type(exc).__name__}: {exc}); if a process of the pool could not start, the script needs `if __name__ == \"__main__\":`"
        warnings.warn(
            f"sample_crhmc: the flux variability analysis runs in one process: {reason}.", SamplingWarning, stacklevel=4
        )
        return None

    def _ranges_pool(self, idx, lbv, ubv, verify: bool, workers: int) -> np.ndarray:
        chunks = [idx[c::workers] for c in range(workers)]
        with concurrent.futures.ProcessPoolExecutor(workers, initializer=_pool_init, initargs=(self.model,)) as pool:
            futures = [pool.submit(_pool_task, (chunk, lbv, ubv, verify)) for chunk in chunks]
            try:
                results = [f.result() for f in futures]
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        out = np.full((idx.size, 2), np.nan)
        for c, (part, n) in enumerate(results):
            out[c::workers] = part
            self.n_solved += n
        return out

    @contextlib.contextmanager
    def session(self, lb, ub, idx):
        """Bounds ``lb``, ``ub`` on the model and a function ``solve_end(j, sgn)`` that maximises (``sgn`` 1) or
        minimises (``sgn`` -1) the flux of reaction ``j`` and returns the fluxes of the reactions ``idx``
        (``None`` if the program fails). The programs start from the previous basis. The objective coefficient is
        ``sgn`` times ``_OBJECTIVE_SCALE``, as in :meth:`ranges`."""
        model = self.model
        solver = model.solver
        idx = np.asarray(idx, dtype=int)
        fwd = [self._fwd[int(i)].name for i in idx]
        rev = [self._rev[int(i)].name for i in idx]

        def solve_end(j: int, sgn: int):
            self._set_coefficients({j: float(sgn) * _OBJECTIVE_SCALE})
            try:
                if solver.optimize() != "optimal":
                    return None
                pv = solver.primal_values
                return np.array([pv[f] - pv[b] for f, b in zip(fwd, rev, strict=True)])
            finally:
                self._set_coefficients({j: 0.0})

        with model:
            self._set_bounds(lb, ub)
            solver.objective.direction = "max"
            yield solve_end

    def _set_bounds(self, lb, ub) -> None:
        for r, lo, hi in zip(self.model.reactions, lb, ub, strict=True):
            if r.lower_bound != lo or r.upper_bound != hi:
                r.bounds = (lo, hi)

    def solve(self, c: np.ndarray, lb, ub) -> np.ndarray | None:
        """A flux vector that minimises ``c . v`` with the bounds ``lb`` and ``ub`` (``None`` if infeasible)."""
        model = self.model
        solver = model.solver
        nz = np.flatnonzero(c)
        with model:
            self._set_bounds(lb, ub)
            self._set_coefficients({int(i): float(c[i]) for i in nz})
            solver.objective.direction = "min"
            try:
                if solver.optimize() != "optimal":
                    return None
                pv = solver.primal_values
                return np.array([pv[f.name] - pv[r.name] for f, r in zip(self._fwd, self._rev, strict=True)])
            except (OptimizationError, TypeError, ValueError):
                return None
            finally:
                self._set_coefficients({int(i): 0.0 for i in nz})


def _pin_at_vertex(fva: _Fva, fb: np.ndarray, idx, lb, ub):
    """Fix the reactions ``idx`` at the end of their range nearest to zero in one feasible flux vector ``x``.

    Returns ``(lb, ub, x)``; the values are clipped to the bounds.
    """
    lbf, ubf = lb.copy(), ub.copy()
    idx = np.asarray(idx, dtype=int)
    if idx.size == 0:
        return lbf, ubf, None
    c = np.zeros(lb.size)
    c[idx] = np.where(fb[idx].sum(axis=1) < 0, -1.0, 1.0)
    x = fva.solve(c, lb, ub)
    if x is None:
        x = fva.solve(np.zeros(lb.size), lb, ub)
    if x is None:
        raise SamplingError("sample_crhmc: no feasible flux distribution was found to fix the thin reactions.")
    v = np.minimum(np.maximum(x[idx], lbf[idx]), ubf[idx])
    lbf[idx] = v
    ubf[idx] = v
    return lbf, ubf, x


def _range_loss(fva: _Fva, lbf, ubf, idx, fb0, tol, any_only: bool) -> np.ndarray:
    """Range that the reactions ``idx`` lose with the bounds ``lbf``, ``ubf`` compared with ``fb0``.

    The value is exact for every reaction that loses more than ``tol``; for the others it is at most ``tol``.

    A flux variability analysis takes two linear programs per reaction. Here every solution is also inspected: a
    reaction that is within a twentieth of ``tol`` of its old minimum or maximum in it has that end verified, and the
    program for that end is skipped. The verified end of a reaction is solved after all if the loss of the other end
    plus the slack could exceed ``tol``. The programs continue from the basis of the previous one. With ``any_only``
    the search stops at the first reaction that loses more than ``tol`` (``rangeLoss`` of ``sampleCRHMC``).
    """
    idx = np.asarray(idx, dtype=int)
    k = idx.size
    loss = np.zeros(k)
    slack = 0.05 * tol
    ok_min = np.zeros(k, dtype=bool)
    ok_max = np.zeros(k, dtype=bool)
    with fva.session(lbf, ubf, idx) as solve_end:
        for a in range(k):
            loss_end = np.full(2, np.nan)  # loss at the maximum and at the minimum, NaN if verified
            failed = False
            for e in (1, 2):
                if (e == 1 and ok_max[a]) or (e == 2 and ok_min[a]):
                    continue
                x = solve_end(int(idx[a]), 3 - 2 * e)
                if x is None:
                    failed = True
                    break
                loss_end[e - 1] = fb0[a, 1] - x[a] if e == 1 else x[a] - fb0[a, 0]
                ok_max |= x >= fb0[:, 1] - slack
                ok_min |= x <= fb0[:, 0] + slack
            if failed:
                loss[a] = np.inf
            else:
                unknown = np.isnan(loss_end)
                if unknown.sum() == 1 and np.nansum(loss_end) + slack[a] > tol[a]:
                    # the verified end could decide the sum: solve it as well
                    e = int(np.flatnonzero(unknown)[0]) + 1
                    x = solve_end(int(idx[a]), 3 - 2 * e)
                    if x is None:
                        loss_end[e - 1] = np.inf
                    else:
                        loss_end[e - 1] = fb0[a, 1] - x[a] if e == 1 else x[a] - fb0[a, 0]
                loss[a] = np.nansum(loss_end)
                if not np.isfinite(loss[a]):
                    loss[a] = np.inf
            if any_only and loss[a] > tol[a]:
                break
    return loss


def _blocked_culprits(blocked: np.ndarray, loses) -> np.ndarray:
    """The reactions of ``blocked`` to free so that the rest no longer takes range from a wider reaction.

    ``loses(part)`` tells whether fixing ``part`` makes a wider reaction lose range. While the whole remaining set
    loses range, the shortest prefix that does is found by bisection (about ``log2(n)`` tests) and its last
    element, which turns the prefix from harmless into harmful, is freed. Reactions that act together are found
    one after the other.
    """
    current = np.asarray(blocked, dtype=int)
    freed: list[int] = []
    while current.size and loses(current):
        lo, hi = 1, current.size  # the prefix current[:hi] loses range
        while lo < hi:
            mid = (lo + hi) // 2
            if loses(current[:mid]):
                hi = mid
            else:
                lo = mid + 1
        freed.append(int(current[hi - 1]))
        current = np.delete(current, hi - 1)
    return np.array(freed, dtype=int)


def _fix_thin_reactions(fva: _Fva, lb0, ub0, fb, min_flux_width: float):
    """Fix the reactions whose flux range is below ``min_flux_width``, as far as that takes no range from a wider one.

    A reaction with a range below 1e-9 is blocked and is fixed. A reaction with a range between that and
    ``min_flux_width`` is fixed to the end of its range nearest to zero (one feasible flux vector gives consistent
    values), but only if a flux variability analysis of the wider reactions with it fixed shows that none of them
    loses range; a reaction that is coupled to a wider one through a small stoichiometric ratio would take its range
    with it. The analysis stops at the first batch of wider reactions in which one loses range (the narrowest ones and
    the suspects come first). The reactions that cause a loss are found by splitting the set in halves, and the set that
    is left is checked over all wider reactions. A wider reaction that keeps its range with a set fixed keeps it with a
    part of the set. When the blocked reactions themselves take range from a wider reaction (a program that missed a
    range of 1e-7 gave one of them), only those that do are freed (:func:`_blocked_culprits`) and appear in
    ``thin_free``; the other blocked reactions stay fixed. A loss that is not found again in that search comes from
    the tolerance of the solver, and all of them stay fixed.

    Returns ``(lb, ub, fixed, thin_free)``.
    """
    w = fb[:, 1] - fb[:, 0]
    # a range that equals min_flux_width up to the rounding of an LP solution (1e-6 of it) counts as below it, so the
    # result does not depend on which side of the threshold the last digit of a solver falls
    thin = (w < min_flux_width * (1 + 1e-6)) & (ub0 > lb0)
    blocked_width = min(1e-9, min_flux_width)
    blocked = np.flatnonzero(thin & (w < blocked_width))
    cand = np.flatnonzero(thin & (w >= blocked_width))
    wide = np.flatnonzero((w >= min_flux_width * (1 + 1e-6)) & (ub0 > lb0))
    wide = wide[np.argsort(w[wide], kind="stable")]  # narrowest first: the most likely to be affected
    n_quick = 25

    def pin(idx):
        lbf, ubf, _ = _pin_at_vertex(fva, fb, np.asarray(idx, dtype=int), lb0, ub0)
        return lbf, ubf

    def range_lost(set1, set2, check, quick, any_only=False):
        """The reactions of ``check`` that lose range when ``set1`` and ``set2`` are fixed, most loss first."""
        check = np.asarray(check, dtype=int)
        if check.size == 0:
            return np.zeros(0, dtype=int)
        lbf, ubf = pin(np.concatenate([set1, set2]).astype(int))
        for part in (check[:quick], check[quick:]):
            if part.size == 0:
                continue
            tol = 1e-3 * w[part] + 0.1 * min_flux_width
            loss = _range_loss(fva, lbf, ubf, part, fb[part], tol, any_only)
            hit = loss > tol
            if hit.any():
                order = np.argsort(-loss[hit], kind="stable")
                return part[hit][order]
        return np.zeros(0, dtype=int)

    def resolve(set2, check):
        """The reactions of ``set2`` (which lose range together) that can be fixed, tested on ``check``."""
        if len(set2) == 1:
            return np.zeros(0, dtype=int)
        half = len(set2) // 2
        acc = []
        for part in (set2[:half], set2[half:]):
            if range_lost(blocked, part, check, 10, True).size == 0:
                acc.extend(part)
            else:
                acc.extend(resolve(part, check))
        return np.array(acc, dtype=int)

    accepted = cand
    freed: list[int] = []
    if cand.size:
        suspects = np.zeros(0, dtype=int)  # wider reactions known to lose range with some set
        for it in range(1, 7):
            order = np.concatenate([suspects, wide[~np.isin(wide, suspects)]])
            lost = range_lost(blocked, accepted, order, n_quick)
            if lost.size == 0:
                break
            suspects = np.concatenate([lost, suspects[~np.isin(suspects, lost)]])
            if accepted.size == 0:
                # the blocked reactions themselves take range away (a program that missed a range of 1e-7 gave one of
                # them): free the ones that do, and keep the others fixed. Every pass frees at least one reaction;
                # at the sixth iteration the rest of the blocked reactions is freed without being listed, as before.
                culprits = _blocked_culprits(blocked, lambda part, s=suspects: range_lost(np.zeros(0, dtype=int), part, s, 10, True).size > 0)
                if culprits.size == 0:
                    break  # the loss is not found again: an error of the solver, not of the fixed set
                freed.extend(culprits.tolist())
                blocked = blocked[~np.isin(blocked, culprits)]
                if it == 6:
                    blocked = np.zeros(0, dtype=int)
                    break
                continue
            resolved = resolve(accepted, suspects)
            if np.array_equal(resolved, accepted) or it == 6:
                resolved = np.zeros(0, dtype=int)  # the effects of the parts add up: leave all of them free
            accepted = resolved
    fixed = np.sort(np.concatenate([blocked, accepted]).astype(int))
    thin_free = np.unique(np.concatenate([cand[~np.isin(cand, accepted)], np.array(freed, dtype=int)])).astype(int)
    lb, ub = pin(fixed)
    return lb, ub, fixed, thin_free


# --------------------------------------------------------------------------- #
# the sampler run
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _wrap_errors(stage: str):
    """Report an error of a stage before the sampler as a :class:`SamplingError`; ``MemoryError`` and the
    ``SamplingError`` of the stage stay as they are."""
    try:
        yield
    except (SamplingError, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - as RAVEN:sampling in MATLAB, every error of a stage is reported as one
        detail = str(exc) if isinstance(exc, (ValueError, RuntimeError)) and str(exc) else f"{type(exc).__name__}: {exc}"
        raise SamplingError(f"sample_crhmc: the {stage} failed: {detail}") from exc


def _attempt(model_s, problem, n_samples, opts, thin_free_count):
    """Run the sampler and check the draws against ``S v = 0``.

    Returns ``(result, reason)``: ``reason`` is empty if there are draws, otherwise it says why there are none (a
    numerical failure of the sampler or draws that miss the mass balances). Other errors are raised.
    """
    try:
        out = _sampler.sample(problem, n_samples, opts)
    except PolytopeNumerical as exc:
        msg = (
            f"{exc} The flux ranges of the model are extremely small or very different between reactions "
            "(for example a reaction that is forced to carry a flux at the edge of what the others allow)."
        )
        if thin_free_count:
            msg += (
                f" {thin_free_count} reactions with a range below min_flux_width stay free, because fixing them "
                "would take range from wider reactions."
            )
        return None, "the sampler failed: " + msg
    except SolverNotAvailable as exc:
        raise SamplingError(f"the compiled solver of the PolytopeSampler is not available: {exc}") from exc
    except MemoryError:
        raise  # the caller can free memory or use fewer workers
    except Exception as exc:  # noqa: BLE001 - as RAVEN:sampling in MATLAB, every error of the sampler is reported as one
        detail = str(exc) if isinstance(exc, (ValueError, RuntimeError)) and str(exc) else f"{type(exc).__name__}: {exc}"
        raise SamplingError(f"the sampler failed: {detail}") from exc
    if not np.all(np.isfinite(out.samples)):
        return None, "the draws contain values that are not finite. The solver cannot keep the constraints for this model."
    # samples that miss the mass balances are not returned
    resid = 0.0
    abs_s = abs(model_s)
    for first in range(0, out.samples.shape[1], 1000):
        b = out.samples[:, first:first + 1000]
        scale = 1 + abs_s @ np.abs(b)
        r = float(np.max(np.abs(model_s @ b) / scale)) if b.size and model_s.shape[0] else 0.0
        if not math.isfinite(r):
            return None, "the residual of the mass balances is not finite. The solver cannot keep the constraints for this model."
        resid = max(resid, r)
    if resid > 1e-4:
        return None, (
            f"the draws miss the mass balances (largest residual {resid:.1e} relative to the size of the terms). "
            "The solver cannot keep the constraints for this model; the flux ranges are probably extremely small "
            "or very different between reactions."
        )
    return out, ""


def _returned_ess(t: sp.spmatrix, solutions: np.ndarray, n_returned) -> np.ndarray:
    """Smallest effective sample size over the free variables for each chain of the returned draws."""
    t = sp.csc_matrix(t)
    has = np.diff(t.indptr) > 0
    rows = t.indices[t.indptr[:-1][has]]
    edges = np.concatenate([[0], np.cumsum(n_returned)])
    if rows.size == 0:
        return np.asarray(n_returned, dtype=float)  # no free variables: nothing to estimate
    ess = np.zeros(len(n_returned))
    for c, n in enumerate(n_returned):
        ess[c] = n if n < 4 else nanmin(effective_sample_size(solutions[rows, edges[c]:edges[c + 1]]))
    return ess


def _is_bool(x) -> bool:
    return isinstance(x, (bool, np.bool_))


def sample_crhmc(
    model: cobra.Model,
    n_samples: int = 1000,
    *,
    seed: int | None = None,
    max_time: float = 28800.0,
    n_workers: int = 1,
    min_flux_width: float = 1e-6,
    flux_bounds=None,
    solver_threshold: float = 1e-1,
    solver_build: str = "auto",
    threads: int | None = None,
    max_step: float = math.inf,
    memory_limit: float = 4 * 1024**3,
    run_parallel: bool = True,
    fallback: bool = True,
) -> tuple[np.ndarray, CRHMCInfo]:
    """Draw near-uniform flux vectors with Constrained Riemannian Hamiltonian Monte Carlo.

    Draws from the flux polytope ``{v : S v = 0, lb <= v <= ub}`` of the model with the sampler of the
    PolytopeSampler package (Kook et al. 2022; Chen et al. 2023), the Python counterpart of RAVEN's
    ``sampleCRHMC``. Constraints to condition on (a biomass lower bound, measured exchange fluxes) are set on
    the model before the call. The sampler stops when the estimated effective sample sizes of all chains together
    exceed ``n_samples``, so the returned columns are close to independent.

    Reactions whose flux range is below ``min_flux_width`` are fixed before sampling, unless fixing them takes range
    away from a reaction that is wider than ``min_flux_width``. A reaction with a range of almost zero slows the
    sampler down when it is sampled exactly. A reaction that is blocked (range below 1e-9) is fixed at once. A
    reaction with a small range above that is fixed to the end of its range nearest to zero only after a second flux
    variability analysis of the wider reactions shows that none of them loses range. A reaction that is coupled to a
    wider one (for example an enzyme usage that is 1e-7 times the flux through its reaction) stays free and is sampled
    exactly (``info.thin_free_rxns``). The ranges come from flux variability analysis, which takes two LPs per
    reaction; pass ``flux_bounds`` from an earlier run (``info.flux_bounds``) to skip the first analysis (the second
    one still runs when thin reactions exist).

    Parameters
    ----------
    model : cobra.Model
        Model to sample. Every reaction must have a finite range, either from its own bounds or implied by the other
        constraints. The right-hand side of the mass balances is taken as zero.
    n_samples : int, optional
        Number of flux vectors to return (default 1000). The sampler runs until the estimated effective sample
        sizes of all chains (four lanes in each of ``n_workers`` processes) together exceed this number. The draws that
        it keeps can be a few percent fewer than ``n_samples`` (``info.n_samples_drawn``), in which case all of them are
        returned; if there are more, exactly ``n_samples`` columns are returned, and the numbers of draws of the chains
        (``info.n_returned``) differ by at most one (:func:`select_crhmc_draws`).
    seed : int, optional
        Seed, a non-negative integer below 2**32 (default: a new seed from the operating system, returned in
        ``info.seed``). The chains of several workers use independent random streams of this seed. With one worker the same seed gives
        the same samples with the same solver files on the same processor; with several workers the number of draws
        depends on when the workers stop, so the samples vary. They are never the samples of MATLAB.
    max_time : float, optional
        Longest run time of the sampler in seconds (default 28800, 8 hours). If the effective sample size has not reached
        ``n_samples`` by then, the draws made so far are returned with a warning.
    n_workers : int, optional
        Number of processes, each with four chains (default 1). The samples come from all chains.
    memory_limit : float, optional
        Memory for the stored draws of all samplers together in bytes (default 4 GiB); every one of the ``n_workers``
        samplers gets an equal part. When a sampler reaches its part it keeps every second draw, and stops when that
        does not help; the draws made so far are returned with a warning.
    min_flux_width : float, optional
        Reactions with a flux range below this value are fixed if that takes no range away from a wider reaction
        (default 1e-6); 0 samples the exact polytope, which can be slower when some reactions have a very small range.
    flux_bounds : pandas.DataFrame or ndarray, optional
        Minimal and maximal flux of every reaction: a DataFrame with the columns ``minimum`` and ``maximum`` indexed by
        reaction id (as returned by cobra's ``flux_variability_analysis`` and in ``info.flux_bounds``), or an array of
        shape ``(n_reactions, 2)`` in the order of the model. Default: calculated by flux variability analysis when
        ``min_flux_width`` is above 0.
    solver_threshold : float, optional
        The sampler recomputes a lane of its linear algebra in double-double precision when the accuracy estimate of
        the double-precision result is above this value (default 1e-1). A larger value is faster and less accurate. On
        Human-GEM, 1e-1 lets 28 % of the lanes use the double-precision result instead of 4 % at 1e-2; the
        log-density error over all lanes is about 0.04 (standard deviation) and the acceptance rate does not change.
        Use 1e-2 for the most accurate steps.
    solver_build : {"auto", "openmp", "serial"}, optional
        Which compiled solver to use. ``"openmp"`` runs the double-double lanes in parallel threads and is available
        for Linux on x86_64; ``"serial"`` is available on every platform; ``"auto"`` (default) takes ``"openmp"`` where
        it is available. Both give the same numbers bit by bit.
    threads : int, optional
        Threads of the ``"openmp"`` build (at most 4, the number of lanes). Default: the number of cores available
        to the process for one worker, 1 for several workers.
    max_step : float, optional
        Largest number of steps of the sampler (default infinity), for runs of fixed length.
    run_parallel : bool, optional
        Run the flux variability analysis in a pool of processes (default True): one process per core that is
        available to this process, at most 16, and only for at least 100 reactions (700 with the ``spawn`` and
        ``forkserver`` start methods, where the processes need seconds to start). Every process holds a copy of the
        model, so use False for a very large model with little memory. With the ``spawn`` and ``forkserver`` start
        methods of multiprocessing (the default on Windows, macOS and Python 3.14) a script needs
        ``if __name__ == "__main__":`` around the call, or False here; a script without it gets an error in the
        child processes and the analysis runs in one process with a warning, as it does in a daemonic process.
    fallback : bool, optional
        If the exact treatment of thin reactions that are coupled to wider ones makes the problem numerically
        unsamplable, repeat the run with these reactions fixed (default True). The condition is the failure of the
        sampler because the flux ranges are too small or too different for the solver, or draws that miss the mass
        balances by more than 1e-4 of the size of the terms. The reactions are then fixed to the end of their range
        nearest to zero in one feasible flux vector, and the reactions that they leave with a range below
        ``min_flux_width`` are fixed at the same flux vector. The run is repeated (with the same ``max_time``), the
        draws are checked again, and a :class:`SamplingWarning` names the number of fixed reactions. The reactions that
        are coupled to the fixed ones can lose range in this run (the draws are skewed), and ``info.fallback`` is true.
        With False the function stops with a :class:`SamplingError` after the first failure, so that only the exact
        treatment is used.

    Returns
    -------
    samples : ndarray, shape (n_reactions, n_returned)
        Flux vectors as columns (the layout of MATLAB's ``sampleCRHMC``), in the order of the reactions of the model;
        the columns of one chain are consecutive. If the reactions that are left free have no range (the domain is a
        single point), there is one column, as in ``sampleCRHMC``, whatever ``n_samples`` is.
    info : CRHMCInfo
        Convergence diagnostics and the settings that were used.

    Raises
    ------
    ValueError
        For an option that is not valid.
    SamplingError
        If the model has no feasible flux vector, a reaction has an infinite bound, the solver files are not
        available, or the sampler fails (also after the fallback).

    Warns
    -----
    SamplingWarning
        If the sampler stopped before ``n_samples`` effective samples were reached, the samples violate a constraint, or
        the fallback was used.

    Notes
    -----
    A chain is serial in its main loop; the solver threads speed up only the double-double part. For many chains, run
    independent chains with one core each (``n_workers`` with ``threads=1``), which gives the most effective samples
    per core-second. To get one long chain on a large model (several thousand reactions) quickly, use the ``"openmp"``
    build with up to 4 threads on 4 cores. Do not ask for more threads or workers than cores. Check
    ``info.rhat_max`` (below 1.01) and ``info.terminate_reason`` (``"samples"``).

    Examples
    --------
    >>> samples, info = sample_crhmc(model, 1000, seed=1)  # doctest: +SKIP
    >>> # exact polytope, then reuse of the flux ranges
    >>> _, info = sample_crhmc(model, 500, seed=1, min_flux_width=0)  # doctest: +SKIP
    """
    # ---- option checks --------------------------------------------------------------------------
    def is_int(x):
        return isinstance(x, (int, np.integer)) and not _is_bool(x)

    if not is_int(n_samples) or n_samples < 1:
        raise ValueError("sample_crhmc: n_samples must be a positive integer.")
    if seed is not None and not (is_int(seed) and 0 <= seed < 2**32):
        raise ValueError("sample_crhmc: the seed must be a non-negative integer below 2^32.")
    if not isinstance(max_time, (int, float, np.number)) or _is_bool(max_time) or not max_time > 0:
        raise ValueError("sample_crhmc: max_time must be a positive number of seconds.")
    if not is_int(n_workers) or n_workers < 1:
        raise ValueError("sample_crhmc: n_workers must be a positive integer.")
    if not isinstance(max_step, (int, float, np.number)) or _is_bool(max_step) or not max_step >= 1:
        raise ValueError("sample_crhmc: max_step must be a number of at least 1 (inf for no limit).")
    if not isinstance(memory_limit, (int, float, np.number)) or _is_bool(memory_limit) or not memory_limit > 0:
        raise ValueError("sample_crhmc: memory_limit must be a positive number of bytes.")
    if threads is not None and (_is_bool(threads) or not isinstance(threads, (int, float, np.number))
                                or not math.isfinite(threads) or threads < 1):
        raise ValueError("sample_crhmc: threads must be a finite number of at least 1.")
    if not isinstance(min_flux_width, (int, float, np.number)) or _is_bool(min_flux_width) \
            or not math.isfinite(min_flux_width) or min_flux_width < 0:
        raise ValueError("sample_crhmc: min_flux_width must be a finite non-negative number.")
    if not isinstance(solver_threshold, (int, float, np.number)) or _is_bool(solver_threshold) \
            or not solver_threshold >= 0:
        raise ValueError("sample_crhmc: solver_threshold must be a non-negative number.")
    if not _is_bool(run_parallel):
        raise ValueError("sample_crhmc: run_parallel must be True or False.")
    if solver_build not in ("auto", "openmp", "serial"):
        raise ValueError("sample_crhmc: solver_build must be 'auto', 'openmp' or 'serial'.")
    if not _is_bool(fallback):
        raise ValueError("sample_crhmc: fallback must be True or False.")

    if _sampler.importing_main():
        # a script without `if __name__ == "__main__":` that a worker or a pool process runs again
        raise SamplingError(f"sample_crhmc: {_sampler.MAIN_GUARD_MESSAGE}.")
    rxn_ids = [r.id for r in model.reactions]
    n_rxns = len(rxn_ids)
    if n_rxns == 0:
        raise ValueError("sample_crhmc: the model has no reactions.")
    lb = np.array([r.lower_bound for r in model.reactions], dtype=float)
    ub = np.array([r.upper_bound for r in model.reactions], dtype=float)
    if np.any(lb > ub):
        raise ValueError("sample_crhmc: some reactions have a lower bound above the upper bound.")
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise SamplingError(
            "sample_crhmc: every reaction needs finite lower and upper bounds. "
            "Set the unbounded reactions to the largest flux that is possible."
        )
    fb = None
    if flux_bounds is not None:
        if isinstance(flux_bounds, pd.DataFrame):
            fb = flux_bounds.reindex(rxn_ids)[["minimum", "maximum"]].to_numpy(dtype=float)
        else:
            fb = np.array(flux_bounds, dtype=float)
        if fb.shape != (n_rxns, 2) or not np.all(np.isfinite(fb)):
            raise ValueError("sample_crhmc: flux_bounds must be a finite array with one row per reaction and two columns.")
        # ends that cross by the noise of the solver (as in ranges that an earlier call returned) are made equal
        if np.any(fb[:, 0] - fb[:, 1] > _END_TOLERANCE):
            raise ValueError(
                "sample_crhmc: flux_bounds has reactions with a minimal flux above the maximal flux."
            )
        fb[:, 1] = np.maximum(fb[:, 1], fb[:, 0])

    # ---- the model ---------------------------------------------------------------------------------
    # the sampler works with S v = 0; a right-hand side of the mass balances is not used
    if any(m.constraint.lb != 0 or m.constraint.ub != 0 for m in model.metabolites):
        warnings.warn(
            "sample_crhmc: the model has mass balances that are not S v = 0. The sampler uses S v = 0.",
            SamplingWarning,
            stacklevel=2,
        )
    work = model.copy()
    set_raven_tolerance(work)
    for m in work.metabolites:
        m.constraint.lb = 0.0
        m.constraint.ub = 0.0
    fva = _Fva(work, run_parallel)
    s_mat = _stoichiometry(model)

    with _wrap_errors("flux variability analysis"):
        # a feasible flux vector; the sampler would fail without a clear message
        if fva.solve(np.zeros(n_rxns), lb, ub) is None:
            raise SamplingError("sample_crhmc: the model has no feasible flux distribution with its bounds.")

        # fix the reactions with a range below min_flux_width
        fixed = np.zeros(0, dtype=int)
        thin_free = np.zeros(0, dtype=int)
        lb_s, ub_s = lb.copy(), ub.copy()
        if min_flux_width > 0:
            if fb is None:
                fb = fva.ranges(verify=True)
                if not np.all(np.isfinite(fb)):
                    raise SamplingError("sample_crhmc: the flux ranges of some reactions could not be calculated.")
            lb_s, ub_s, fixed, thin_free = _fix_thin_reactions(fva, lb, ub, fb, min_flux_width)

    # ---- the solver and the options ------------------------------------------------------------------
    try:
        lib = load_library(4, solver_build)
    except SolverNotAvailable as exc:
        raise SamplingError(f"sample_crhmc: the compiled solver of the PolytopeSampler is not available: {exc}") from exc
    build = "openmp" if lib.has_openmp else "serial"
    if solver_build == "openmp" and build != "openmp":
        raise SamplingError("sample_crhmc: the OpenMP build of the solver is not available. Use solver_build='serial' or 'auto'.")
    if threads is None:
        threads = available_cpus() if n_workers == 1 else 1
    threads = max(1, min(4, int(math.floor(threads))))
    if build != "openmp":
        threads = 1
    if n_workers > 1 and threads > 1:
        warnings.warn(
            f"sample_crhmc: every one of the {n_workers} workers opens {threads} solver threads. "
            "Keep n_workers*threads at or below the number of cores.",
            SamplingWarning,
            stacklevel=2,
        )

    problem = {"aeq": s_mat, "beq": np.zeros(s_mat.shape[0]), "lb": lb_s, "ub": ub_s}
    opts = default_options()
    opts.seed = seed
    opts.max_time = float(max_time)
    opts.max_step = max_step
    opts.n_workers = n_workers
    opts.memory_storage.memory_limit = float(memory_limit) / n_workers
    opts.solver_threshold = float(solver_threshold)
    opts.threads = threads
    opts.solver_build = build

    out, reason = _attempt(s_mat, problem, n_samples, opts, thin_free.size)
    did_fallback = False
    fallback_reason = ""
    if reason:
        if not fallback or thin_free.size == 0:
            if not fallback and thin_free.size:
                reason += " The fallback that fixes the thin reactions is switched off."
            raise SamplingError(f"sample_crhmc: {reason}")
        # the old rule: fix the thin reactions at the end of their range nearest to zero in one feasible flux
        # vector, and sample again
        did_fallback = True
        fallback_reason = reason
        n_free = thin_free.size
        fixed = np.sort(np.concatenate([fixed, thin_free]))
        thin_free = np.zeros(0, dtype=int)
        with _wrap_errors("flux variability analysis of the fallback"):
            lb_f, ub_f, vertex = _pin_at_vertex(fva, fb, fixed, lb, ub)
            # the reactions that are coupled to the fixed ones lose range: those that are left with a range below
            # min_flux_width are fixed at the same flux vector (which satisfies all the fixed values)
            for _ in range(10):
                # the reactions that are fixed already have no range to check; a program that failed (NaN) ends the loop
                free = np.flatnonzero(ub_f > lb_f)
                r = fva.ranges(free, lb_f, ub_f, verify=True)
                more = free[r[:, 1] - r[:, 0] < min_flux_width]
                if more.size == 0:
                    break
                lb_f[more] = np.minimum(np.maximum(vertex[more], lb_f[more]), ub_f[more])
                ub_f[more] = lb_f[more]
                fixed = np.sort(np.concatenate([fixed, more]))
        problem["lb"], problem["ub"] = lb_f, ub_f
        warnings.warn(
            f"sample_crhmc: sampling with {n_free} thin reactions that are coupled to wider reactions left free failed: "
            f"{reason} The run is repeated with {fixed.size} reactions fixed in total (the thin ones, and the reactions "
            "that they leave with a range below min_flux_width), each at the end of its range nearest to zero in one "
            "feasible flux distribution. Reactions that are coupled to them can lose range, so the draws are skewed. "
            "Use fallback=False to keep the exact treatment and stop with an error instead.",
            SamplingWarning,
            stacklevel=2,
        )
        out, reason2 = _attempt(s_mat, problem, n_samples, opts, 0)
        if reason2:
            raise SamplingError(
                "sample_crhmc: sampling failed with the thin reactions free and after fixing them. "
                f"First run: {reason} Second run, with {fixed.size} reactions fixed: {reason2}"
            )

    # ---- the draws -----------------------------------------------------------------------------------
    drawn = out.samples.shape[1]
    n_draws = np.asarray(out.n_draws, dtype=int)
    # The columns come chain by chain. When more than n_samples were drawn, the chains contribute the same
    # number of draws, up to one (spread evenly over its length, in draw order), so that no chain is cut off.
    cols = select_crhmc_draws(n_draws, n_samples)
    solutions = out.samples[:, cols]
    edges = np.concatenate([[0], np.cumsum(n_draws)])
    n_returned = np.array([np.count_nonzero((cols >= edges[c]) & (cols < edges[c + 1])) for c in range(n_draws.size)])

    rhat = out.rhat if out.rhat.size == n_rxns else np.ones(n_rxns)
    ess = out.ess
    if ess.size and cols.size < drawn:
        ess = _returned_ess(out.problem.T, solutions, n_returned)
    polytope = out.problem
    flux_bounds_df = (
        pd.DataFrame(fb, index=rxn_ids, columns=["minimum", "maximum"]) if fb is not None else None
    )
    info = CRHMCInfo(
        n_samples_drawn=drawn,
        prepare_time=out.prepare_time,
        sample_time=out.sample_time,
        fva_time=fva.time,
        n_dimensions=int(polytope.n),
        dimension=int(polytope.n - polytope.A.shape[0]),
        rhat=rhat,
        rhat_max=float(nanmax(rhat)) if rhat.size else math.nan,
        ess=ess,
        n_draws=n_draws,
        n_returned=n_returned,
        terminate=list(out.terminate),
        terminate_reason=list(out.terminate_reason),
        fixed_rxns=[rxn_ids[i] for i in fixed],
        thin_free_rxns=[rxn_ids[i] for i in thin_free],
        flux_bounds=flux_bounds_df,
        seed=int(out.opts.seed),
        solver_build=build,
        threads=threads,
        fallback=did_fallback,
        fallback_reason=fallback_reason,
    )
    return solutions, info


def _stoichiometry(model: cobra.Model) -> sp.csr_matrix:
    """The stoichiometric matrix of the model as a sparse matrix (metabolites by reactions)."""
    m_index = {m.id: i for i, m in enumerate(model.metabolites)}
    rows, cols, vals = [], [], []
    for j, rxn in enumerate(model.reactions):
        for met, coef in rxn.metabolites.items():
            rows.append(m_index[met.id])
            cols.append(j)
            vals.append(coef)
    s = sp.csr_matrix((vals, (rows, cols)), shape=(len(model.metabolites), len(model.reactions)), dtype=float)
    s.eliminate_zeros()  # a coefficient of 0 is no entry (sparse matrices of MATLAB do not store zeros)
    return s
