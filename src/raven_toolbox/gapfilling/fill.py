"""Connectivity gap-filling: add the fewest template reactions to unblock draft reactions.

The function solves an MILP: pick the minimum-penalty subset of template reactions such
that the blocked (irreversible) draft reactions can carry flux at steady state. Template
metabolites are matched to the draft by ``name[compartment]`` (via
:func:`add_reactions_from_model`), so templates with a different identifier namespace
than the model are supported. Per-reaction ``scores`` (higher = prefer to include) map to
RAVEN's ``rxnScores``; the MILP minimises the penalty ``-score`` (default penalty
``1.0``, so the MILP minimises the number of reactions added). As in RAVEN, a score that is not
negative is replaced by the least negative score among the template reactions (or by 0
when none is negative), so a reaction is never rewarded for being added.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import cobra
from cobra.flux_analysis import flux_variability_analysis
from cobra.util import assert_optimal
from optlang.symbolics import add

from raven_toolbox.gapfilling.templates import add_from_templates, as_models, unique_templates
from raven_toolbox.utils.milp import (
    RAVEN_MILP_SETTINGS,
    add_indicators,
    integer_model,
    solve_milp,
)
from raven_toolbox.utils.solver import replace_infinite_bounds


@dataclass
class GapFillResult:
    """Result of a connectivity gap-fill.

    ``added_reactions`` are the template reaction ids added to ``model``;
    ``newly_connected`` are draft reactions that were blocked but can now carry flux;
    ``cannot_connect`` are the blocked draft reactions that are not in ``newly_connected``,
    including the reversible ones, which are not forced.
    """

    added_reactions: list[str]
    newly_connected: list[str]
    cannot_connect: list[str]
    model: cobra.Model


@contextmanager
def _flux_space(model: cobra.Model, net_production: bool) -> Iterator[cobra.Model]:
    """The model with finite bounds and no objective, restored afterwards.

    Infinite bounds count as +-10000, and with ``net_production`` the steady state is
    relaxed to ``S @ v >= 0``, as in RAVEN's ``haveFlux`` on a model whose ``b`` upper
    bound is infinite. Raises ``ValueError`` when the model has no feasible flux distribution.
    """
    # The rollback of ``with model`` covers reaction bounds but not constraint bounds, so
    # the steady-state bounds are restored explicitly.
    steady_state_ub = {met.id: model.constraints[met.id].ub for met in model.metabolites}
    try:
        with model as m:
            replace_infinite_bounds(m)
            if net_production:
                for met in m.metabolites:
                    m.constraints[met.id].ub = None
            m.objective = m.problem.Objective(0)
            m.slim_optimize()
            if m.solver.status != "optimal":
                raise ValueError(
                    f"The model {model.id!r} (with template reactions, when they were added) has no "
                    "feasible flux distribution, so its blocked reactions cannot be determined.")
            yield m
    finally:
        for mid, ub in steady_state_ub.items():
            model.constraints[mid].ub = ub


def flux_ranges(model: cobra.Model, reaction_ids: list[str]) -> dict[str, tuple[float, float]]:
    """Lowest and highest flux of each reaction in ``reaction_ids``, see :func:`_flux_space`."""
    if not reaction_ids:
        return {}
    with _flux_space(model, net_production=False) as m:
        fva = flux_variability_analysis(
            m, reaction_list=reaction_ids, fraction_of_optimum=0.0, processes=1
        )
    return {rid: (float(low), float(high))
            for rid, low, high in zip(fva.index, fva["minimum"], fva["maximum"], strict=True)}


def carrying_flux(
    model: cobra.Model, reaction_ids: list[str], *, threshold: float, net_production: bool = False
) -> set[str]:
    """Ids among ``reaction_ids`` that can carry a flux larger than ``threshold`` in either direction.

    Every solution shows the flux of all reactions, so a reaction is maximised and minimised only
    when no earlier solution has a flux in it, as in RAVEN's ``haveFlux``. See :func:`_flux_space`
    for the bounds. The flux space is not empty, so a problem that the solver calls infeasible is
    solved once more from a feasible solution. After the same verdict the reaction counts as one
    without a flux, unless another solution has a flux in it, and a warning gives the number.
    """
    if not reaction_ids:
        return set()
    # reactions without a flux so far, with the names of their forward and reverse variables
    open_ids = {r.id: (r.id, r.reverse_id) for r in map(model.reactions.get_by_id, reaction_ids)}
    undecided: list[dict] = []
    with _flux_space(model, net_production) as m:
        def solve(objective: dict, direction: str) -> None:
            m.solver.objective.set_linear_coefficients(objective)
            m.solver.objective.direction = direction
            m.slim_optimize()
            if m.solver.status == "infeasible":
                m.solver.objective.set_linear_coefficients(dict.fromkeys(objective, 0.0))
                m.slim_optimize()
                m.solver.objective.set_linear_coefficients(objective)
                m.slim_optimize()
                if m.solver.status == "infeasible":
                    undecided.append(objective)
                    return
            assert_optimal(m)
            values = m.solver.primal_values
            for rid, (forward, reverse) in list(open_ids.items()):
                if abs(values[forward] - values[reverse]) > threshold:
                    del open_ids[rid]

        def coefficients(rid: str, value: float) -> dict:
            rxn = m.reactions.get_by_id(rid)
            return {rxn.forward_variable: value, rxn.reverse_variable: -value}

        everything = [v for rid in open_ids for v in coefficients(rid, 1.0).items()]
        solve(dict(everything), "max")
        solve({variable: 0.0 for variable, _ in everything}, "max")
        for rid in reaction_ids:
            lower, upper = m.reactions.get_by_id(rid).bounds
            for direction, reachable in (("max", upper), ("min", -lower)):
                if rid in open_ids and reachable > threshold:
                    solve(coefficients(rid, 1.0), direction)
                    m.solver.objective.set_linear_coefficients(coefficients(rid, 0.0))
    if undecided and open_ids:
        warnings.warn(
            f"The solver called {len(undecided)} problem(s) infeasible although the model has a solution, "
            "so some reactions can be reported as blocked that are not. Another solver can avoid this.",
            stacklevel=2)
    return set(reaction_ids) - open_ids.keys()


def _widen_bounds(model: cobra.Model) -> None:
    """Multiply each bound that allows flux by 1000, up to 1000 or the largest finite bound.

    Forced fluxes (a lower bound above 0, an upper bound below 0) do not change.
    """
    widest = max([1000.0, *(abs(b) for r in model.reactions for b in r.bounds if math.isfinite(b))])
    for rxn in model.reactions:
        lower, upper = rxn.bounds
        rxn.bounds = (max(lower * 1000, -widest) if lower < 0 else lower,
                      min(upper * 1000, widest) if upper > 0 else upper)


def _penalties(
    template_ids: list[str], scores: dict[str, float] | None, penalty: float
) -> dict[str, float]:
    """Penalty per template reaction: ``-score`` for negative scores.

    A score that is not negative takes the penalty of the least negative score, or 0 when
    no score is negative (RAVEN's ``getMinNrFluxes``).
    """
    raw = {rid: scores[rid] if scores and rid in scores else -penalty for rid in template_ids}
    negatives = [v for v in raw.values() if v < 0]
    fallback = -max(negatives) if negatives else 0.0
    return {rid: -v if v < 0 else fallback for rid, v in raw.items()}


def _solve_min_templates(
    working: cobra.Model,
    template_ids: list[str],
    *,
    scores: dict[str, float] | None,
    penalty: float,
    allow_net_production: bool,
) -> set[str] | None:
    """MILP: minimum-penalty template reactions making ``working`` feasible.

    The requirement (here, forced flux through the blocked reactions) must already be
    imposed on ``working``, which is changed in place. Returns the template reaction ids to
    keep, or ``None`` when the solver found no solution.
    """
    working = integer_model(working)
    # Replaces an infinite bound: the largest finite bound is at least the flux a reaction can carry.
    finite = [abs(b) for r in working.reactions for b in r.bounds if math.isfinite(b)]
    indicators = add_indicators(working, template_ids, prefix="_gf_keep_",
                                big_m=max(finite, default=1000.0))
    if allow_net_production:  # relax steady state to Sv >= 0 (mets may accumulate)
        for met in working.metabolites:
            working.constraints[met.id].ub = None

    penalties = _penalties(template_ids, scores, penalty)
    working.objective = working.problem.Objective(
        add([penalties[rid] * y for rid, y in indicators.items()]), direction="min"
    )
    result = solve_milp(working.solver, RAVEN_MILP_SETTINGS)
    if result.objective is None:
        return None
    if result.status != "optimal":
        warnings.warn(
            f"The gap-filling MILP stopped before the optimum was proven (status: {result.status}); "
            "the reactions added can have a higher penalty than the minimum.", stacklevel=3)
    return {rid for rid, y in indicators.items() if result.values[y.name] > 0.5}


def connect_blocked_reactions(
    model: cobra.Model,
    templates: cobra.Model | Iterable[cobra.Model],
    *,
    scores: dict[str, float] | None = None,
    penalty: float = 1.0,
    allow_net_production: bool = False,
    threshold: float = 1.0,
    min_flux: float = 0.1,
) -> GapFillResult:
    """Add template reactions so blocked draft reactions can carry flux.

    Finds reactions that cannot carry a flux larger than ``threshold`` in ``model``, then adds the minimum-penalty set of template reactions that lets the (irreversible)
    ones carry flux, and returns the filled model. Like RAVEN, only irreversible blocked
    reactions (``lower_bound >= 0``) are forced. A blocked reversible reaction is not forced
    and is listed in ``cannot_connect``.

    Unlike ``cobra.flux_analysis.gapfill``, which adds reactions until the objective of the
    model is feasible and matches metabolites by id, this function connects blocked
    reactions and matches template metabolites to the draft by ``name[compartment]``.

    Whether a reaction is blocked does not depend on the size of the bounds, for example of a
    growth medium: each bound that allows flux is multiplied by 1000, up to 1000 or the largest
    bound of the model, while the reactions are selected. The returned model has the bounds of
    the draft and of the templates. A bound of 0 stays 0, so a draft without exchange reactions
    for its nutrients has every reaction blocked that depends on those nutrients.

    Parameters
    ----------
    model : cobra.Model
        Draft model. It is not modified; the filled copy is in the result.
    templates : cobra.Model or Iterable[cobra.Model]
        One template model or several. Template metabolites are matched to the draft by
        ``name[compartment]``. A template reaction whose id is already taken by the draft or by
        an earlier template is renamed ``<id>_<template id>`` (see
        :func:`~raven_toolbox.gapfilling.templates.unique_templates`).
    scores : dict[str, float] or None
        Maps a template reaction id to its score; a negative score is the penalty of adding
        that reaction, and ``penalty`` applies to a reaction without a score. A score that is
        not negative takes the penalty of the least negative score, or 0 when no score is
        negative. A score under the renamed id applies to that reaction; otherwise the score
        under the original id applies, so templates that share an id share that score unless
        the renamed id is given too. Default ``None``, which gives every template reaction
        the penalty ``penalty``.
    penalty : float
        Penalty of adding a template reaction that has no score. It must be greater than 0,
        otherwise :class:`ValueError` is raised. Default 1.0.
    allow_net_production : bool
        Relaxes the steady-state balance from ``S @ v == 0`` to ``S @ v >= 0`` (metabolites
        may accumulate) in both flux checks and in the MILP. This can connect reactions that
        are blocked because a consumption pathway is missing. Default ``False``.
    threshold : float
        Flux that a reaction must be able to exceed, in either direction, to count as
        unblocked, in the draft and, for a blocked reaction, with the templates added. It
        applies to the widened bounds. Default 1.0.
    min_flux : float
        Lower bound set on each rescuable blocked reaction while the MILP is solved. Default
        0.1.

    Raises
    ------
    ValueError
        If ``penalty`` is not greater than 0, or if ``model`` is infeasible under its own bounds.
    RuntimeError
        If the MILP over the reactions that pass the per-reaction rescue check has no solution,
        for example when they cannot carry ``min_flux`` together or the solver reaches its time
        limit of 1000 s without one. A blocked reaction that cannot carry flux even with all templates is listed in
        ``cannot_connect`` and does not raise.
    """
    if penalty <= 0:
        raise ValueError(f"penalty must be > 0 (a non-positive cost malforms the MILP); got {penalty}.")
    renames: dict[str, str] = {}
    templates = unique_templates(model, as_models(templates), renames)
    working, template_ids = add_from_templates(model, templates)
    if scores:
        # Scores are keyed by the id the reaction has in the template.
        # A score under the renamed id takes precedence over the one under the original id.
        scores = {rid: scores[rid] if rid in scores else scores[renames.get(rid, rid)]
                  for rid in template_ids if rid in scores or renames.get(rid, rid) in scores}

    draft_ids = [r.id for r in model.reactions]
    with model:
        _widen_bounds(model)
        unblocked = carrying_flux(
            model, draft_ids, threshold=threshold, net_production=allow_net_production
        )
    _widen_bounds(working)
    blocked = {rid for rid in draft_ids if rid not in unblocked}
    candidates = [r for r in draft_ids if r in blocked and model.reactions.get_by_id(r).lower_bound >= 0]
    rescuable = carrying_flux(
        working, candidates, threshold=threshold, net_production=allow_net_production
    )
    target = [r for r in candidates if r in rescuable]

    cannot = sorted(blocked - set(target))
    if not target:
        return GapFillResult([], [], cannot, model.copy())

    for rid in target:
        working.reactions.get_by_id(rid).lower_bound = min_flux
    chosen = _solve_min_templates(
        working, template_ids, scores=scores, penalty=penalty,
        allow_net_production=allow_net_production,
    )
    if chosen is None:
        raise RuntimeError(
            "The gap-filling MILP has no solution: the blocked reactions that can carry flux with "
            "the templates added cannot all carry min_flux together, or the solver stopped for "
            "another reason."
        )
    filled, _ = add_from_templates(model, templates, chosen, note="Added by connect_blocked_reactions")
    return GapFillResult(sorted(chosen), sorted(target), cannot, filled)
