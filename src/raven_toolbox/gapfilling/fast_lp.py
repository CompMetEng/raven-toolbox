"""LP-based gap-filling (fastGapFill).

For each blocked draft reaction, a single LP on the merged draft and template model
minimises the sum of the absolute fluxes of all other reactions while the blocked reaction
carries a flux of at least epsilon (FASTCORE, Vlassis 2014). A blocked reaction that carries this
flux in the solution for an earlier one is not solved again, as in RAVEN's ``gapFillFastLP``. The
union of all template reactions activated across all LP solves is returned.

Unlike :func:`~raven_toolbox.gapfilling.fill.connect_blocked_reactions`,
this function solves LPs only and no MILP. The returned template set is a union
over individual LP solutions and can contain more reactions than a minimal set.

Template metabolites are matched to the draft by ``name[compartment]`` (via
:func:`~raven_toolbox.manipulation.transfer.add_reactions_from_model`), so templates with a
different identifier namespace than the model are supported.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import cobra
from cobra.util import ProcessPool

from raven_toolbox.gapfilling.fill import carrying_flux
from raven_toolbox.gapfilling.templates import add_from_templates, as_models, unique_templates
from raven_toolbox.utils.solver import keep_infeasible, optimize_model

# error of a flux in the solution of a solver; the LP minimises the fluxes, so a larger one is needed
_ACTIVE_FLUX = 1e-7


@dataclass
class FastLPResult:
    """Result of an LP-based gap-fill.

    Parameters
    ----------
    added_reactions:
        Template reaction IDs selected by the LP solver (union across all
        per-blocked-reaction LP solves).
    newly_connected:
        Draft reaction IDs that were blocked in the draft and can carry a flux above
        ``epsilon`` when all template reactions are added. The reactions in
        ``added_reactions`` alone are not checked for this flux.
    cannot_connect:
        Blocked draft reaction IDs that remain blocked even with the full
        template database added.
    candidates_per_reaction:
        Per blocked reaction that can be connected, the template reactions of the LP solution in
        which it carries flux: its own, or the first one for another blocked reaction. Empty when
        the LP has no solution.
    model:
        Draft model with ``added_reactions`` incorporated.
    """

    added_reactions: list[str] = field(default_factory=list)
    newly_connected: list[str] = field(default_factory=list)
    cannot_connect: list[str] = field(default_factory=list)
    candidates_per_reaction: dict[str, list[str]] = field(default_factory=dict)
    model: cobra.Model = field(default_factory=cobra.Model)


def _minimise_total_flux(model: cobra.Model) -> None:
    """Set the sum of the absolute fluxes of all reactions as the objective, to be minimised."""
    model.objective = model.problem.Objective(0, direction="min")
    model.solver.update()
    model.solver.objective.set_linear_coefficients(
        {v: 1.0 for r in model.reactions for v in (r.forward_variable, r.reverse_variable)})


def _solve_core(
    working: cobra.Model,
    blocked_rid: str,
    template_ids: list[str],
    blocked_ids: list[str],
    *,
    epsilon: float,
) -> tuple[list[str], list[str]]:
    """Solve the LP of one blocked reaction.

    Returns the template reactions that carry flux, and the reactions among ``blocked_ids`` that
    carry a flux of ``epsilon`` in this solution. Both are empty when the LP has no solution.

    ``blocked_rid`` is forced to a flux of at least ``epsilon`` in its forward direction, and in its
    reverse direction when the forward one is not possible. The LP minimises the sum of the absolute
    fluxes of all other reactions; ``working`` has the objective of :func:`_minimise_total_flux`. A
    template reaction is returned when its absolute flux is above ``_ACTIVE_FLUX``. It can carry
    less than ``epsilon``, for example when it makes a metabolite with a small coefficient. A blocked
    reaction is returned when its absolute flux reaches ``epsilon``, less 1 % for the tolerance of
    the solver.
    """
    with working as m:
        core = m.reactions.get_by_id(blocked_rid)
        variables = (core.forward_variable, core.reverse_variable)
        lower, upper = core.bounds
        m.solver.objective.set_linear_coefficients(dict.fromkeys(variables, 0.0))
        try:
            for bounds in ((max(lower, epsilon), upper), (lower, min(upper, -epsilon))):
                if bounds[0] > bounds[1]:
                    continue
                core.bounds = bounds
                solution = optimize_model(m)
                if solution.status == "optimal":
                    fluxes = solution.fluxes.abs()
                    return ([rid for rid in template_ids if fluxes[rid] > _ACTIVE_FLUX],
                            [rid for rid in blocked_ids if fluxes[rid] >= 0.99 * epsilon])
        finally:
            m.solver.objective.set_linear_coefficients(dict.fromkeys(variables, 1.0))
    return [], []


# --------------------------------------------------------------------------- #
# Worker globals for the parallel path (n_proc > 1): populated once per
# worker process by _init_worker and reused for every blocked reaction it
# solves.
# --------------------------------------------------------------------------- #

_WORKER_MODEL: cobra.Model | None = None
_WORKER_TEMPLATE_IDS: list[str] | None = None
_WORKER_BLOCKED_IDS: list[str] | None = None
_WORKER_EPSILON: float | None = None


def _init_worker(
    working: cobra.Model,
    template_ids: list[str],
    blocked_ids: list[str],
    epsilon: float,
) -> None:
    """Pool initialiser: store the model copy of this worker (deserialised by
    ``ProcessPool``) and everything else needed to solve one
    blocked reaction's LP."""
    global _WORKER_MODEL, _WORKER_TEMPLATE_IDS, _WORKER_BLOCKED_IDS, _WORKER_EPSILON
    _WORKER_MODEL = working
    _WORKER_TEMPLATE_IDS = template_ids
    _WORKER_BLOCKED_IDS = blocked_ids
    _WORKER_EPSILON = epsilon


def _solve_worker(rid: str) -> tuple[list[str], list[str]]:
    assert _WORKER_MODEL is not None, "_solve_worker called before _init_worker"
    assert _WORKER_TEMPLATE_IDS is not None
    assert _WORKER_BLOCKED_IDS is not None
    assert _WORKER_EPSILON is not None
    return _solve_core(_WORKER_MODEL, rid, _WORKER_TEMPLATE_IDS, _WORKER_BLOCKED_IDS,
                       epsilon=_WORKER_EPSILON)


def _connect_all(targets: list[str], solve_batch, size: int) -> dict[str, list[str]]:
    """Template reactions per target, with an LP only for targets that are not connected yet.

    ``solve_batch`` solves a list of targets and returns the results of :func:`_solve_core` in the
    same order. The results are used in the order of ``targets``, and the result of a target that an
    earlier one of its batch has connected is discarded, so they do not depend on ``size``.
    """
    candidates: dict[str, list[str]] = {}
    position = 0
    while position < len(targets):
        batch: list[str] = []
        while position < len(targets) and len(batch) < size:
            if targets[position] not in candidates:
                batch.append(targets[position])
            position += 1
        for rid, (active, connected) in zip(batch, solve_batch(batch), strict=True):
            if rid in candidates:
                continue
            candidates[rid] = active
            for other in connected:
                if not candidates.get(other):  # not connected yet, or its own LP had no solution
                    candidates[other] = active
    return candidates


def fill_gaps_fast_lp(
    model: cobra.Model,
    templates: cobra.Model | Iterable[cobra.Model],
    *,
    epsilon: float = 1e-4,
    verbose: bool = True,
    n_proc: int | None = None,
) -> FastLPResult:
    """LP-based gap-filling (fastGapFill).

    Runs an LP that activates a blocked draft reaction with the smallest sum of absolute fluxes,
    for each one that does not carry a flux of ``epsilon`` in an earlier solution. The union of
    all activated template reactions is returned. It depends on the order of the reactions in
    ``model``, because the first reaction of a blocked pathway connects the others.

    Parameters
    ----------
    model:
        Draft model to gap-fill.
    templates:
        Universal reaction database model(s).
    epsilon:
        Flux that a draft reaction must exceed, in either direction, to count as unblocked.
    verbose:
        Print progress messages.
    n_proc:
        Worker processes for solving each blocked reaction's LP in parallel.
        Defaults to ``cobra.Configuration().processes``; 1 solves
        serially in this process. The next ``n_proc`` reactions that are not connected
        yet are solved at the same time, and the result of one that an earlier reaction of
        these connects is discarded, so ``n_proc`` does not change which LPs are used.
        An LP with several optimal solutions can still give another of them.
        The LPs run in ``cobra.util.ProcessPool``, which cobra's
        ``flux_variability_analysis`` also uses.

    Returns
    -------
    FastLPResult

    Raises
    ------
    ValueError
        If ``model`` has no feasible flux distribution.
    """
    templates = unique_templates(model, as_models(templates))

    # ---- Find blocked reactions in draft ----
    draft_ids = [r.id for r in model.reactions]
    blocked = set(draft_ids) - carrying_flux(model, draft_ids, threshold=epsilon)
    if not blocked:
        if verbose:
            print("fill_gaps_fast_lp: no blocked reactions found.")
        return FastLPResult(model=model.copy())

    if verbose:
        print(f"fill_gaps_fast_lp: {len(blocked)} blocked reaction(s) found.")

    # ---- Merge draft + templates ----
    working, template_ids = add_from_templates(model, templates)
    if not template_ids:
        if verbose:
            print("fill_gaps_fast_lp: no new template reactions to add.")
        return FastLPResult(cannot_connect=sorted(blocked), model=model.copy())

    # ---- Determine which blocked reactions are rescuable in merged model ----
    in_order = [r for r in draft_ids if r in blocked]
    can_carry = carrying_flux(working, in_order, threshold=epsilon)
    rescuable = [rid for rid in in_order if rid in can_carry]

    cannot_connect = sorted(blocked - set(rescuable))

    if not rescuable:
        if verbose:
            print("fill_gaps_fast_lp: no blocked reactions can be rescued.")
        return FastLPResult(cannot_connect=cannot_connect, model=model.copy())

    if verbose:
        print(
            f"fill_gaps_fast_lp: {len(rescuable)}/{len(blocked)} rescuable; "
            "running one LP for each that no earlier solution connects..."
        )

    # ---- Run LP for each rescuable blocked reaction ----
    if n_proc is None:
        n_proc = cobra.Configuration().processes
    n_proc = max(1, int(n_proc))
    _minimise_total_flux(working)
    # The presolver of GLPK accepts a flux in an impossible direction
    keep_infeasible(working)

    if n_proc == 1:
        found = _connect_all(
            rescuable,
            lambda batch: [_solve_core(working, rid, template_ids, rescuable, epsilon=epsilon)
                           for rid in batch],
            size=1)
    else:
        # ProcessPool (cobra.util.process_pool) handles serialising the
        # model to each worker -- including a Windows-specific performance
        # workaround -- so `working` is passed as-is, not pre-pickled.
        with ProcessPool(
            n_proc, initializer=_init_worker,
            initargs=(working, template_ids, rescuable, epsilon),
        ) as pool:
            found = _connect_all(
                rescuable, lambda batch: pool.map(_solve_worker, batch, chunksize=1), size=n_proc)

    candidates_per_rxn = {rid: found[rid] for rid in rescuable}
    all_added = {rid for active in found.values() for rid in active}
    n_skipped = sum(not active for active in found.values())

    if verbose and n_skipped:
        print(f"fill_gaps_fast_lp: {n_skipped} LP(s) returned no solution.")

    if verbose:
        print(f"fill_gaps_fast_lp: adding {len(all_added)} template reaction(s).")

    # ---- Build output model ----
    filled, _ = add_from_templates(model, templates, all_added)

    return FastLPResult(
        added_reactions=sorted(all_added),
        newly_connected=sorted(rescuable),
        cannot_connect=cannot_connect,
        candidates_per_reaction=candidates_per_rxn,
        model=filled,
    )
