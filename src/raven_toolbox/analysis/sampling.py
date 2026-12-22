"""Flux sampling: RAVEN's ``randomSampling``.

:func:`random_sampling` is the entry point for every sampling method and, like
RAVEN's ``randomSampling``, dispatches on ``method``:

* ``"crhmc"`` (default) is Constrained Riemannian Hamiltonian Monte Carlo, see below. Without
  a ``method``, :func:`random_sampling` runs ``"achr"`` with a warning if the solver library of
  ``"crhmc"`` cannot be provided.
* ``"achr"`` and ``"chrr"`` draw a (near-)uniform Markov-chain sample
  of the polytope interior; they are implemented in
  :mod:`raven_toolbox.analysis.flux_sampling`.
* ``"crhmc"``: the sampler of the PolytopeSampler package and of RAVEN's ``sampleCRHMC``,
  implemented in :mod:`raven_toolbox.analysis.crhmc`. It needs a compiled solver library (see
  :func:`~raven_toolbox.analysis.crhmc.sample_crhmc`).
* ``"random_objective"`` is the random-objective method of Bordel et al. (2010,
  PLoS Comput Biol, doi:10.1371/journal.pcbi.1000859), implemented here: each
  sample maximises a small random linear combination of reactions, so every
  sample is an extreme point (vertex) of the flux polytope. cobrapy has no
  equivalent. The method samples diverse optimal states; the uniform flux
  distribution is sampled by ``"achr"`` and ``"chrr"``.

Differences from RAVEN's random-objective method:

* **Reactions usable as random objectives** (``good_reactions``) come from one
  FVA pass, loopless by default (:func:`find_good_reactions`), which drops
  reactions that carry flux only through a loop. RAVEN runs
  ``getAllowedBounds`` and drops reactions that reach 0.999 × the model's
  largest bound, and on GECKO ecModels also the ``usage_prot_`` reactions.
* **Output**: a ``samples`` DataFrame shaped samples × reactions (matching
  ``cobra.sampling``), plus the reusable ``good_reactions`` list. RAVEN returns a
  reactions × samples matrix and a vector of reaction indexes.

``seed`` and ``n_objectives`` (default 2) behave as RAVEN's ``seed`` and
``nObjectives``.
"""
from __future__ import annotations

import logging
import pickle
import warnings
from collections.abc import Iterable

import cobra
import numpy as np
import pandas as pd
from cobra.exceptions import OptimizationError
from cobra.flux_analysis import flux_variability_analysis, pfba
from cobra.util import ProcessPool
from optlang.symbolics import add

from raven_toolbox.analysis._polytope.sampler import SamplingWarning
from raven_toolbox.analysis._polytope.solver import SolverNotAvailable, load_library
from raven_toolbox.analysis.crhmc import SamplingError, sample_crhmc
from raven_toolbox.analysis.flux_sampling import (
    FluxSamplingResult,
    _sample_achr,
    _sample_chrr,
)
from raven_toolbox.utils.solver import loopless_variability, replace_infinite_bounds

logger = logging.getLogger(__name__)

# Alias for the FluxSamplingResult returned by every sampling method; its
# ``good_reactions`` field is populated for method='random_objective' only.
RandomSamplingResult = FluxSamplingResult


def random_sampling(
    model: cobra.Model,
    n_samples: int = 1000,
    *,
    method: str | None = None,
    seed: int | None = None,
    thinning: int | None = None,
    warmup: int | None = None,
    fixed_width_tol: float = 1e-7,
    n_objectives: int = 2,
    good_reactions: Iterable[str] | None = None,
    replace_max_bound: bool = True,
    min_flux: bool = False,
    loopless_good_reactions: bool = True,
    exclude_reactions: Iterable[str] | None = None,
    max_attempts: int = 100,
    suppress_errors: bool = False,
    n_proc: int | None = None,
    **crhmc_options,
) -> FluxSamplingResult:
    """Sample ``model``'s flux space with any of the sampling methods.

    Dispatches on ``method``:

    * ``"achr"``: Artificially Centered Hit-and-Run; near-uniform MCMC
      sampling of the polytope interior (wraps :class:`cobra.sampling.ACHRSampler`).
    * ``"chrr"``: Coordinate Hit-and-Run with Rounding; near-uniform MCMC with
      maximum-volume-ellipsoid rounding, for better mixing on thin or ill-conditioned
      polytopes such as enzyme-constrained models.
    * ``"crhmc"`` (default): Constrained Riemannian Hamiltonian Monte Carlo (Kook et al. 2022), the
      algorithm of the PolytopeSampler package and of RAVEN's ``sampleCRHMC``. It adapts its steps
      to the shape of the polytope, works with the sparse stoichiometric matrix and stops when the
      estimated effective sample size reaches ``n_samples``, so the returned samples are close to
      independent; see :func:`~raven_toolbox.analysis.crhmc.sample_crhmc`.
    * ``"random_objective"``: the random-objective vertex method of Bordel et al.
      (2010): each sample maximises a small random objective, returning a polytope
      vertex.

    The ``"achr"``, ``"chrr"`` and ``"crhmc"`` methods draw the (near-)uniform interior
    distribution; ``"random_objective"`` draws diverse vertices. The samples are conditioned on the
    constraints set on the model before the call (for example a biomass lower bound, measured
    fluxes, enzyme-usage bounds).

    Parameters
    ----------
    model : cobra.Model
        Model to sample. Its current bounds and constraints define the sampled space.
    n_samples:
        Number of flux vectors to return.
    method:
        ``"crhmc"`` (default, was: ``"achr"``), ``"achr"``, ``"chrr"``, or ``"random_objective"``.
        If no method is given and the solver library of ``"crhmc"`` cannot be provided (no library
        for the platform, no network, downloads switched off with ``RAVEN_PYTHON_AUTOFETCH`` and
        no cached files, or files that cannot be loaded), a
        :class:`~raven_toolbox.analysis.crhmc.SamplingWarning` names the reason and ``"achr"``
        runs. An explicit ``"crhmc"`` raises :class:`~raven_toolbox.analysis.crhmc.SamplingError`
        then, and an explicit ``"achr"`` gives no warning.
    seed:
        Seed for reproducible chains and draws.
    thinning:
        ``achr`` and ``chrr``: Markov-chain steps between recorded samples (default 1000 for
        ``achr`` and 100 for ``chrr``).
        ``crhmc`` chooses its own thinning from the effective sample size and ignores this
        argument (with a warning if it is given, also when ``crhmc`` is the default method; add
        ``method="achr"`` to keep the former behaviour of a call that sets it).
        On genome-scale models (>2000 reactions) consecutive samples remain strongly
        correlated at the default, and independent chains can disagree. Options for
        genome-scale analyses are ``crhmc``, or assessing sample quality with an ESS or R-hat diagnostic (see the
        `sampling convergence calibration study
        <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/sampling-convergence-calibration.md>`_
        on raven-docs).
    warmup:
        ``chrr``: burn-in steps discarded before the first recorded sample (default 1000).
        ``crhmc`` tunes its step size during its own warm-up and ignores this argument
        (with a warning if it is given).
    fixed_width_tol:
        ``chrr``: a reaction whose FVA range is narrower than this is added to
        the equality system as fixed, which keeps the reduced polytope full-dimensional.
    n_objectives, good_reactions, loopless_good_reactions, exclude_reactions, max_attempts, suppress_errors:
        ``random_objective`` only: see the method's parameters; ``good_reactions``
        can be passed back from a previous result to skip the one-off FVA.
    replace_max_bound:
        ``random_objective`` only: replace the largest upper bound with ``+inf`` and the
        smallest negative lower bound with ``-inf`` before sampling. On by default, as in RAVEN
        (``replaceBoundsWithInf``). With finite bounds, HiGHS can return samples in which hundreds
        of reactions run in loops at their bounds (383 per sample on yeast-GEM). The bounds of the
        model are used, with a warning, when the objectives are unbounded without them.
    min_flux:
        ``random_objective`` only: re-solve each sample parsimoniously to
        minimise total flux at the optimum, which removes residual loop flux.
    n_proc:
        ``crhmc``: number of processes, each with four chains (``n_workers`` of
        :func:`~raven_toolbox.analysis.crhmc.sample_crhmc`; default 1). ``random_objective``:
        worker processes for drawing samples in
        parallel (each sample is an independent LP solve). Defaults to
        ``cobra.Configuration().processes``; 1 draws the samples serially in this process.
        The result is reproducible for a given ``seed`` regardless of ``n_proc``: each
        sample draws from its own independent RNG stream spawned from ``seed``.

    **crhmc_options:
        ``crhmc`` only: further options of :func:`~raven_toolbox.analysis.crhmc.sample_crhmc`
        (``max_time``, ``min_flux_width``, ``flux_bounds``, ``solver_threshold``, ``solver_build``,
        ``threads``, ``max_step``, ``run_parallel``, ``fallback``).

    Returns
    -------
    FluxSamplingResult
        With ``method="crhmc"`` its ``info`` holds the diagnostics of the run (split R-hat, effective
        sample sizes, stop reasons).

    Raises
    ------
    SamplingError
        If a reaction has an infinite bound and ``method`` is not ``"random_objective"``, or if
        ``"crhmc"`` fails.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if method is None:
        chosen = "crhmc"
        reason = _crhmc_unavailable()
        if reason is not None:
            ignored = f" (the options {sorted(crhmc_options)} are ignored)" if crhmc_options else ""
            warnings.warn(
                f"random_sampling: the default method 'crhmc' is not available ({reason}); sampling with "
                f"'achr'{ignored}. Give a method to choose one.",
                SamplingWarning,
                stacklevel=2,
            )
            chosen = "achr"
            crhmc_options = {}
    else:
        chosen = method.lower()
    if crhmc_options and chosen != "crhmc":
        raise TypeError(
            f"Unexpected keyword argument(s) {sorted(crhmc_options)}; they are options of method='crhmc'."
        )
    if chosen == "crhmc":
        return _random_sampling_crhmc(
            model, n_samples, seed=seed, thinning=thinning, warmup=warmup, n_proc=n_proc, options=crhmc_options,
        )
    if thinning is None:
        thinning = 1000 if chosen == "achr" else 100
    if warmup is None:
        warmup = 1000
    if chosen in ("achr", "chrr") and not np.isfinite([r.bounds for r in model.reactions]).all():
        raise SamplingError(
            f"random_sampling: every reaction needs finite lower and upper bounds with method={chosen!r}. "
            "Set the unbounded reactions to the largest flux that is possible."
        )
    if chosen == "achr":
        return _sample_achr(model, n_samples=n_samples, thinning=thinning, seed=seed)
    if chosen == "chrr":
        return _sample_chrr(
            model,
            n_samples=n_samples,
            thinning=thinning,
            warmup=warmup,
            seed=seed,
            fixed_width_tol=fixed_width_tol,
        )
    if chosen in ("random_objective", "objective"):
        return _random_objective(
            model,
            n_samples,
            n_objectives=n_objectives,
            good_reactions=good_reactions,
            replace_max_bound=replace_max_bound,
            min_flux=min_flux,
            loopless_good_reactions=loopless_good_reactions,
            exclude_reactions=exclude_reactions,
            max_attempts=max_attempts,
            suppress_errors=suppress_errors,
            seed=seed,
            n_proc=n_proc,
        )
    raise ValueError(
        f"Unknown method {method!r}; expected 'achr', 'chrr', 'crhmc', or 'random_objective'."
    )


def _crhmc_unavailable() -> str | None:
    """The reason why the solver library of ``crhmc`` cannot be provided, or None if it can."""
    try:
        for lanes in (0, 4):
            load_library(lanes)
    except SolverNotAvailable as exc:
        return str(exc)
    return None


def _random_sampling_crhmc(
    model: cobra.Model,
    n_samples: int,
    *,
    seed: int | None,
    thinning: int | None,
    warmup: int | None,
    n_proc: int | None,
    options: dict,
) -> FluxSamplingResult:
    """``random_sampling(method="crhmc")``: :func:`~raven_toolbox.analysis.crhmc.sample_crhmc` in a result object."""
    ignored = [name for name, value in (("thinning", thinning), ("warmup", warmup)) if value is not None]
    if ignored:
        warnings.warn(
            f"random_sampling: {' and '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} ignored by "
            "method='crhmc', which chooses its own thinning and tunes its step size during its own warm-up.",
            SamplingWarning,
            stacklevel=3,
        )
    options = dict(options)
    if n_proc is not None:
        if "n_workers" in options:
            raise TypeError("random_sampling: give n_proc or n_workers, not both.")
        options["n_workers"] = n_proc
    samples, info = sample_crhmc(model, n_samples, seed=seed, **options)
    return FluxSamplingResult(
        samples=pd.DataFrame(samples.T, columns=[r.id for r in model.reactions]),
        method="crhmc",
        n_dimensions=info.dimension,
        fixed_reactions=list(info.fixed_rxns),
        info=info,
    )


def find_good_reactions(
    model: cobra.Model,
    *,
    flux_tol: float = 1e-9,
    loopless: bool = True,
    exclude_reactions: Iterable[str] | None = None,
) -> list[str]:
    """Reactions usable as random objectives: those that carry non-loop flux.

    A reaction is kept if the larger of ``|minimum|`` and ``|maximum|`` of its FVA range
    exceeds ``flux_tol``. With ``loopless`` (default) the FVA is loopless
    (``cycleFreeFlux``), so reactions that can carry flux only through a
    thermodynamically infeasible cycle have a ~0 loopless range and are dropped. A fixed
    bound threshold would also drop legitimate reactions that reach the model's default
    (for example 1000) bound. With ``loopless=False`` the FVA is faster and keeps any
    flux-carrying reaction (loops included).

    Parameters
    ----------
    model : cobra.Model
        Model whose reactions are tested.
    flux_tol : float
        A reaction is kept when the larger of ``|minimum|`` and ``|maximum|`` of its FVA range
        exceeds this value. The default is 1e-9.
    loopless : bool
        Whether the FVA is loopless (``cycleFreeFlux``). The default is ``True``.
    exclude_reactions : Iterable[str] or None
        Identifiers of reactions dropped from the result. The default ``None`` excludes none.
    """
    with model:
        model.objective = model.problem.Objective(0)
        replace_infinite_bounds(model)
        variability = loopless_variability if loopless else flux_variability_analysis
        fva = variability(model, fraction_of_optimum=0.0)
    excluded = set(exclude_reactions or ())
    return [
        rxn_id
        for rxn_id, lo, hi in zip(fva.index, fva["minimum"], fva["maximum"], strict=True)
        if rxn_id not in excluded and max(abs(lo), abs(hi)) > flux_tol
    ]


def _forget_solves(model: cobra.Model) -> None:
    """Remove the basis of earlier solves, so that a solve depends on the problem alone.

    An objective of a few reactions has many optimal flux distributions, and a solver that starts
    from the previous basis returns one that depends on the previous objectives. The interfaces of
    HiGHS, GLPK and Gurobi are covered; other interfaces keep their state.
    """
    model.solver.update()
    problem = model.solver.problem
    interface = model.problem.__name__.rsplit(".", 1)[-1]
    if interface == "highs_interface":
        problem.forget_solves()
    elif interface == "glpk_interface":
        from swiglpk import glp_std_basis

        glp_std_basis(problem)
    elif interface == "gurobi_interface":
        problem.reset(1)


def _draw_one_sample(
    model: cobra.Model,
    good_rxn_objs: list,
    n_objectives: int,
    min_flux: bool,
    max_attempts: int,
    suppress_errors: bool,
    reaction_ids: list[str],
    seed_seq: np.random.SeedSequence,
    sample_index: int,
) -> np.ndarray:
    """Draw one random-objective sample, retrying on a degenerate objective.

    ``model``'s objective is modified and re-solved in place, so each concurrent
    caller needs its own model copy (``ProcessPool`` provides one for the parallel
    path; the serial path reuses one copy across samples).
    """
    rng = np.random.default_rng(seed_seq)
    _forget_solves(model)
    for attempt in range(1, max_attempts + 1):
        chosen = rng.choice(len(good_rxn_objs), size=n_objectives, replace=False)
        signs = rng.choice((-1.0, 1.0), size=n_objectives)
        weights = rng.random(n_objectives) * signs
        terms = [w * good_rxn_objs[j].flux_expression
                 for j, w in zip(chosen, weights, strict=True)]
        # add() (not sum()) builds the symbolic objective in one pass; sum()
        # re-canonicalises the optlang expression on every term (O(n^2)).
        model.objective = model.problem.Objective(add(terms), direction="max")
        value = model.slim_optimize(error_value=float("nan"))  # NaN when the flux is unbounded
        solved = model.solver.status == "optimal"
        if solved and abs(value) > 1e-8:
            sol = model.optimize()
            fluxes = (pfba(model) if min_flux else sol).fluxes.reindex(reaction_ids)
            if fluxes.isna().any():  # solver returned an unexpected reaction set
                missing = fluxes.index[fluxes.isna()].tolist()
                raise OptimizationError(
                    "solver returned fluxes missing reaction(s) "
                    f"{missing[:5]}; cannot assemble a NaN-free sample matrix."
                )
            return fluxes.to_numpy()
        if attempt == max_attempts:
            if not (suppress_errors and solved):
                raise OptimizationError(
                    "Could not find a non-zero, bounded solution after "
                    f"{max_attempts} attempts for sample {sample_index}. Review the "
                    "model's constraints, or set suppress_errors=True."
                )
            logger.warning("Sample %d: kept a degenerate solution after %d attempts.",
                           sample_index, max_attempts)
            return model.optimize().fluxes.reindex(reaction_ids).to_numpy()


# --------------------------------------------------------------------------- #
# Worker globals for the parallel path (n_proc > 1): populated once per
# worker process by _init_worker and reused for every sample it draws.
# --------------------------------------------------------------------------- #

_WORKER_MODEL: cobra.Model | None = None
_WORKER_GOOD_RXN_IDS: list[str] | None = None
_WORKER_REACTION_IDS: list[str] | None = None
_WORKER_N_OBJECTIVES: int | None = None
_WORKER_MIN_FLUX: bool | None = None
_WORKER_MAX_ATTEMPTS: int | None = None
_WORKER_SUPPRESS_ERRORS: bool | None = None


def _init_worker(
    model: cobra.Model,
    good_rxn_ids: list[str],
    reaction_ids: list[str],
    n_objectives: int,
    min_flux: bool,
    max_attempts: int,
    suppress_errors: bool,
) -> None:
    """Pool initialiser: store this worker's own model copy (deserialised by
    ``ProcessPool``) and everything else needed to draw a sample."""
    global _WORKER_MODEL, _WORKER_GOOD_RXN_IDS, _WORKER_REACTION_IDS
    global _WORKER_N_OBJECTIVES, _WORKER_MIN_FLUX, _WORKER_MAX_ATTEMPTS, _WORKER_SUPPRESS_ERRORS
    _WORKER_MODEL = model
    _WORKER_GOOD_RXN_IDS = good_rxn_ids
    _WORKER_REACTION_IDS = reaction_ids
    _WORKER_N_OBJECTIVES = n_objectives
    _WORKER_MIN_FLUX = min_flux
    _WORKER_MAX_ATTEMPTS = max_attempts
    _WORKER_SUPPRESS_ERRORS = suppress_errors


def _sample_worker(task: tuple[int, np.random.SeedSequence]) -> np.ndarray:
    assert _WORKER_MODEL is not None, "_sample_worker called before _init_worker"
    assert _WORKER_GOOD_RXN_IDS is not None
    assert _WORKER_REACTION_IDS is not None
    assert _WORKER_N_OBJECTIVES is not None
    assert _WORKER_MIN_FLUX is not None
    assert _WORKER_MAX_ATTEMPTS is not None
    assert _WORKER_SUPPRESS_ERRORS is not None
    sample_index, seed_seq = task
    good_rxn_objs = [_WORKER_MODEL.reactions.get_by_id(r) for r in _WORKER_GOOD_RXN_IDS]
    return _draw_one_sample(
        _WORKER_MODEL, good_rxn_objs, _WORKER_N_OBJECTIVES, _WORKER_MIN_FLUX,
        _WORKER_MAX_ATTEMPTS, _WORKER_SUPPRESS_ERRORS, _WORKER_REACTION_IDS,
        seed_seq, sample_index,
    )


def _random_objective(
    model: cobra.Model,
    n_samples: int = 1000,
    *,
    n_objectives: int = 2,
    good_reactions: Iterable[str] | None = None,
    replace_max_bound: bool = True,
    min_flux: bool = False,
    loopless_good_reactions: bool = True,
    exclude_reactions: Iterable[str] | None = None,
    max_attempts: int = 100,
    suppress_errors: bool = False,
    seed: int | None = None,
    n_proc: int | None = None,
) -> FluxSamplingResult:
    """Random-objective sampling of ``model``'s flux space (Bordel et al. 2010).

    Each sample maximises ``sum(w_i * v_i)`` over ``n_objectives`` reactions drawn at
    random from ``good_reactions``, with weights ``w_i = U(0,1) * (±1)`` (a random
    sign per reaction, as in RAVEN). The resulting flux vector is one sample.

    Parameters
    ----------
    n_samples
        Number of flux vectors to return.
    n_objectives
        Reactions combined into each random objective (default 2, as RAVEN's
        ``nObjectives``).
    good_reactions
        Reaction ids eligible as objectives. If ``None`` they are computed once with
        :func:`find_good_reactions` and returned for reuse.
    replace_max_bound
        RAVEN's ``replaceBoundsWithInf``: replace the largest upper bound with
        ``+inf`` (and the smallest negative lower bound with ``-inf``) before
        sampling (default, as in RAVEN), so a reaction whose biological maximum exceeds the
        model's arbitrary cap is not pinned at it. A loop then has no bounds at which an
        optimal solution could run: on yeast-GEM, HiGHS gave 383 reactions per sample with a
        flux of 900 or more with the finite bounds and none with infinite bounds. An objective
        that contains a loop is unbounded and is drawn again. When a sample finds no bounded
        objective in ``max_attempts`` draws, a warning is given and all samples are drawn with the
        bounds of the model. This is the case for Human-GEM with its exchange reactions open to the
        largest bound. The option applies only to the sampling phase (``good_reactions`` is always
        found on the finite bounds).
    min_flux
        After maximising the random objective, re-solve parsimoniously
        (:func:`cobra.flux_analysis.pfba`) to minimise total flux at that optimum,
        which removes residual loops from each sample.
    loopless_good_reactions, exclude_reactions
        Passed to :func:`find_good_reactions` when ``good_reactions`` is ``None``
        (loopless loop detection is on by default).
    max_attempts, suppress_errors
        A sample is retried if the random objective is degenerate (zero flux) or unbounded. After
        ``max_attempts`` failures this raises, unless ``suppress_errors`` (then the
        degenerate solution is kept with a warning).
    seed
        Seed for reproducible objective draws. Sample ``i`` always draws from
        the ``i``-th child stream of ``numpy.random.SeedSequence(seed)``,
        independent of every other sample and of ``n_proc``; a given seed
        therefore reproduces the same samples whether drawn serially or in parallel.
    n_proc
        Worker processes for drawing samples in parallel. Defaults to
        ``cobra.Configuration().processes``; set to 1 to sample serially in
        this process. Each sample is an independent LP solve (a fresh random
        objective, then optimise), so this parallelises via
        ``cobra.util.ProcessPool``, the same pool that cobrapy's own
        ``flux_variability_analysis`` and ``single_reaction_deletion`` use.

    Returns
    -------
    RandomSamplingResult
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    original, model = model, model.copy()

    model.objective = model.problem.Objective(0)
    if model.slim_optimize(error_value=None) is None:
        raise ValueError(
            "The model has no feasible solution, likely due to incompatible constraints."
        )

    # good_reactions must be found on the finite bounds (FVA cannot handle inf),
    # before any bound replacement.
    if good_reactions is None:
        good_reactions = find_good_reactions(
            model, loopless=loopless_good_reactions,
            exclude_reactions=exclude_reactions,
        )
    good_reactions = list(good_reactions)

    if replace_max_bound:
        max_ub = max(r.upper_bound for r in model.reactions)
        min_lb = min(r.lower_bound for r in model.reactions)
        for r in model.reactions:
            if r.upper_bound == max_ub:
                r.upper_bound = float("inf")
            if min_lb < 0 and r.lower_bound == min_lb:
                r.lower_bound = float("-inf")

    if len(good_reactions) < n_objectives:
        raise ValueError(
            f"Only {len(good_reactions)} usable reactions found, need at least "
            f"n_objectives={n_objectives}. Check the model's constraints."
        )

    # Worker processes that are not forked receive a serialised model, in which the solver can hold
    # the terms of the problem in another order and return another of several optimal solutions.
    # The serial path and forked workers use such a copy too.
    model = pickle.loads(pickle.dumps(model))

    reaction_ids = [r.id for r in model.reactions]
    samples = np.zeros((n_samples, len(reaction_ids)))

    # One independent, reproducible RNG stream per sample -- spawned once up
    # front so sample i's draws never depend on execution order, only on i.
    # That's what lets serial (n_proc=1) and parallel (n_proc>1) produce
    # identical output for the same seed.
    tasks = list(enumerate(np.random.SeedSequence(seed).spawn(n_samples)))

    if n_proc is None:
        n_proc = cobra.Configuration().processes
    n_proc = max(1, int(n_proc))

    try:
        if n_proc == 1:
            good_rxn_objs = [model.reactions.get_by_id(r) for r in good_reactions]
            for i, seed_seq in tasks:
                samples[i, :] = _draw_one_sample(
                    model, good_rxn_objs, n_objectives, min_flux, max_attempts,
                    suppress_errors, reaction_ids, seed_seq, i,
                )
        else:
            # ProcessPool (cobra.util.process_pool) handles serialising the
            # model to each worker -- including a Windows-specific performance
            # workaround -- so `model` is passed as-is, not pre-pickled.
            chunk = max(1, n_samples // (n_proc * 4))
            with ProcessPool(
                n_proc, initializer=_init_worker,
                initargs=(
                    model, good_reactions, reaction_ids, n_objectives, min_flux,
                    max_attempts, suppress_errors,
                ),
            ) as pool:
                for i, fluxes in enumerate(pool.map(_sample_worker, tasks, chunksize=chunk)):
                    samples[i, :] = fluxes
    except OptimizationError as error:
        if not replace_max_bound:
            raise
        warnings.warn(
            f"{error} The samples are drawn with the bounds of the model instead "
            "(replace_max_bound=False), because without its largest bounds the random objectives are "
            "unbounded, for example when the exchange reactions are open to these bounds. Fluxes in "
            "loops can then reach the bounds; min_flux=True removes them.", stacklevel=3)
        return _random_objective(
            original, n_samples, n_objectives=n_objectives, good_reactions=good_reactions,
            replace_max_bound=False, min_flux=min_flux, max_attempts=max_attempts,
            suppress_errors=suppress_errors, seed=seed, n_proc=n_proc,
        )

    return FluxSamplingResult(
        samples=pd.DataFrame(samples, columns=reaction_ids),
        method="random_objective",
        good_reactions=good_reactions,
    )
