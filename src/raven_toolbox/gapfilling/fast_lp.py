"""LP-based gap-filling: fastGapFill and swiftGapFill.

For each blocked draft reaction, solves a single LP that identifies the
minimum-L1-flux (fastLP) or maximum-template-flux (swiftLP) solution of
the merged draft and template model that activates the blocked reaction. The
union of all template reactions activated across all LP solves is returned.

* **fastLP** minimises the sum of the absolute fluxes of all other reactions while
  forcing the blocked reaction to carry a flux of at least epsilon (FASTCORE, Vlassis 2014).
* **swiftLP** maximises the sum of the fluxes of the irreversible template
  reactions in a single LP solve per blocked reaction (SWIFTCORE, Tefagh & Boyd 2020).
  The maximisation objective is degenerate, so results can differ between runs
  or solvers.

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
from typing import Literal

import cobra
from cobra.util import ProcessPool
from optlang.symbolics import add

from raven_toolbox.gapfilling.fill import carrying_flux, flux_ranges
from raven_toolbox.gapfilling.templates import add_from_templates, as_models, unique_templates
from raven_toolbox.utils.solver import optimize_model, replace_infinite_bounds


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
        Per blocked-reaction template reaction candidates (as returned by
        each individual LP solve).
    model:
        Draft model with ``added_reactions`` incorporated.
    """

    added_reactions: list[str] = field(default_factory=list)
    newly_connected: list[str] = field(default_factory=list)
    cannot_connect: list[str] = field(default_factory=list)
    candidates_per_reaction: dict[str, list[str]] = field(default_factory=dict)
    model: cobra.Model = field(default_factory=cobra.Model)


def _solve_core(
    working: cobra.Model,
    blocked_rid: str,
    template_ids: list[str],
    *,
    reverse: bool,
    epsilon: float,
    variant: Literal["fast", "swift"],
) -> list[str]:
    """Solve the LP of one blocked reaction and return the template reactions that carry flux.

    ``blocked_rid`` is forced to a flux of at least ``epsilon``, in the direction that ``reverse``
    names. The direction has to be possible: the presolver of GLPK reports an LP that is infeasible
    by less than 1e-3 as feasible. ``"fast"`` minimises the sum of the absolute fluxes of all other
    reactions; ``"swift"`` maximises the flux of the irreversible template reactions, for which the
    bounds have to be finite. A template reaction is returned when its absolute flux is above
    ``epsilon / 2``.
    """
    with working as m:
        core = m.reactions.get_by_id(blocked_rid)
        if variant == "fast":
            terms = [v for r in m.reactions if r is not core
                     for v in (r.forward_variable, r.reverse_variable)]
        else:
            # The reverse variable of an irreversible reaction is 0.
            terms = [r.forward_variable for r in map(m.reactions.get_by_id, template_ids)
                     if r.lower_bound >= 0]
        m.objective = m.problem.Objective(
            add(terms), direction="min" if variant == "fast" else "max")
        lower, upper = core.bounds
        core.bounds = (lower, min(upper, -epsilon)) if reverse else (max(lower, epsilon), upper)
        solution = optimize_model(m)
        if solution.status != "optimal":
            return []
        return [rid for rid in template_ids if abs(solution.fluxes[rid]) > epsilon / 2]


# --------------------------------------------------------------------------- #
# Worker globals for the parallel path (n_proc > 1): populated once per
# worker process by _init_worker and reused for every blocked reaction it
# solves.
# --------------------------------------------------------------------------- #

_WORKER_MODEL: cobra.Model | None = None
_WORKER_TEMPLATE_IDS: list[str] | None = None
_WORKER_EPSILON: float | None = None
_WORKER_VARIANT: Literal["fast", "swift"] | None = None


def _init_worker(
    working: cobra.Model,
    template_ids: list[str],
    epsilon: float,
    variant: Literal["fast", "swift"],
) -> None:
    """Pool initialiser: store the model copy of this worker (deserialised by
    ``ProcessPool``) and everything else needed to solve one
    blocked reaction's LP."""
    global _WORKER_MODEL, _WORKER_TEMPLATE_IDS, _WORKER_EPSILON, _WORKER_VARIANT
    _WORKER_MODEL = working
    _WORKER_TEMPLATE_IDS = template_ids
    _WORKER_EPSILON = epsilon
    _WORKER_VARIANT = variant


def _solve_worker(target: tuple[str, bool]) -> list[str]:
    assert _WORKER_MODEL is not None, "_solve_worker called before _init_worker"
    assert _WORKER_TEMPLATE_IDS is not None
    assert _WORKER_EPSILON is not None
    assert _WORKER_VARIANT is not None
    rid, reverse = target
    return _solve_core(_WORKER_MODEL, rid, _WORKER_TEMPLATE_IDS, reverse=reverse,
                       epsilon=_WORKER_EPSILON, variant=_WORKER_VARIANT)


def fill_gaps_fast_lp(
    model: cobra.Model,
    templates: cobra.Model | Iterable[cobra.Model],
    *,
    epsilon: float = 1e-4,
    variant: Literal["fast", "swift"] = "fast",
    verbose: bool = True,
    n_proc: int | None = None,
) -> FastLPResult:
    """LP-based gap-filling (fastGapFill / swiftGapFill).

    For each blocked draft reaction, runs a single LP that activates that
    reaction using a minimal (``"fast"``) or maximal (``"swift"``) set of template
    reactions. The union of all activated template reactions is returned.

    Parameters
    ----------
    model:
        Draft model to gap-fill.
    templates:
        Universal reaction database model(s).
    epsilon:
        Flux that a reaction must exceed, in either direction, to count as active.
    variant:
        ``"fast"``: FASTCORE L1-norm LP (minimises the sum of the absolute fluxes).
        ``"swift"``: SWIFTCORE single LP (maximises the sum of the fluxes of the
        irreversible template reactions; results can differ between runs).
    verbose:
        Print progress messages.
    n_proc:
        Worker processes for solving each blocked reaction's LP in parallel.
        Defaults to ``cobra.Configuration().processes``; 1 solves
        serially in this process. Each blocked reaction's LP depends only on
        the merged draft and template model (reverted after each solve via
        ``with working as m:``) and never on the result of another blocked reaction.
        The LPs run in ``cobra.util.ProcessPool``, which cobra's
        ``flux_variability_analysis`` also uses.

    Returns
    -------
    FastLPResult

    Raises
    ------
    ValueError
        If ``variant`` is unknown, or ``model`` has no feasible flux distribution.
    """
    if variant not in ("fast", "swift"):
        raise ValueError(f"variant must be 'fast' or 'swift', got {variant!r}")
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
    ranges = flux_ranges(working, in_order)
    # (reaction id, runs in reverse); the forward direction when both are possible
    targets = [(r, ranges[r][1] <= epsilon) for r in in_order
               if ranges[r][1] > epsilon or ranges[r][0] < -epsilon]
    rescuable = [rid for rid, _ in targets]

    cannot_connect = sorted(blocked - set(rescuable))

    if not rescuable:
        if verbose:
            print("fill_gaps_fast_lp: no blocked reactions can be rescued.")
        return FastLPResult(cannot_connect=cannot_connect, model=model.copy())

    if verbose:
        print(
            f"fill_gaps_fast_lp: {len(rescuable)}/{len(blocked)} rescuable; "
            f"running {variant}LP..."
        )

    # ---- Run LP for each rescuable blocked reaction ----
    if variant == "swift":
        replace_infinite_bounds(working)  # otherwise the maximal flux has no limit
    candidates_per_rxn: dict[str, list[str]] = {}
    all_added: set[str] = set()
    n_skipped = 0

    if n_proc is None:
        n_proc = cobra.Configuration().processes
    n_proc = max(1, int(n_proc))

    if n_proc == 1:
        results = [
            _solve_core(working, rid, template_ids, reverse=reverse, epsilon=epsilon, variant=variant)
            for rid, reverse in targets
        ]
    else:
        # ProcessPool (cobra.util.process_pool) handles serialising the
        # model to each worker -- including a Windows-specific performance
        # workaround -- so `working` is passed as-is, not pre-pickled.
        chunk = max(1, len(rescuable) // (n_proc * 4))
        with ProcessPool(
            n_proc, initializer=_init_worker,
            initargs=(working, template_ids, epsilon, variant),
        ) as pool:
            results = pool.map(_solve_worker, targets, chunksize=chunk)

    for blocked_rid, active in zip(rescuable, results, strict=True):
        if active:
            candidates_per_rxn[blocked_rid] = active
            all_added.update(active)
        else:
            n_skipped += 1
            candidates_per_rxn[blocked_rid] = []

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
