"""Objective-based gap-filling via a global growth-floor MILP.

Finds the smallest set of template reactions that makes the objective
(biomass) >= ``min_growth``, following the database repair of Kumar et al. 2007
(BMC Bioinformatics 8:212, doi:10.1186/1471-2105-8-212). The floor applies to the
objective as a whole (the sum of coefficient times flux), as in RAVEN. Reactions
already in the draft keep their bounds, including those with a wrong direction.

A template reaction that has the id of a draft reaction (or of an earlier template
reaction) is renamed to ``<id>_<template model id>``, with ``_2``, ``_3``, ... added
until the id is unique, as RAVEN's ``mergeModels`` does. The renamed reaction is a
separate candidate and appears under its new id in ``added_reactions``.

Exchange and transport reactions are repair candidates only when the universal
template contains them; they are treated like any other template reaction.

The MILP solve makes this more expensive than LP-based gap-filling
(:mod:`~raven_toolbox.gapfilling.fast_lp`). The result makes the objective
feasible at ``min_growth``, which connectivity-based gap-filling does not require.
It is the counterpart of RAVEN's ``gapFillMILP``; ``cobra.flux_analysis.gapfill``
solves a similar problem.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import cobra
from cobra.util import linear_reaction_coefficients
from optlang.symbolics import add

from raven_toolbox.gapfilling.templates import add_from_templates, as_models, unique_templates
from raven_toolbox.utils.milp import (
    RAVEN_MILP_SETTINGS,
    add_indicators,
    integer_model,
    solve_milp,
)

# The settings of RAVEN's gapFillMILP.
_SETTINGS = replace(RAVEN_MILP_SETTINGS, time_limit=600)


@dataclass
class MILPGapFillResult:
    """Outcome of a growth-floor MILP gap-fill.

    Parameters
    ----------
    added_reactions:
        Template reaction IDs selected by the MILP.
    model:
        Draft model with ``added_reactions`` incorporated.
    exit_status:
        Status of :func:`~raven_toolbox.utils.milp.solve_milp` (for example ``"optimal"``,
        ``"infeasible"``; ``"time_limit"`` with added reactions is a selection that is not proven
        minimal), or
        ``"not_restored"`` when the solver reported a solution but the
        selected repairs do not bring the objective to ``min_growth`` in
        ``model``. The selection is still returned for inspection.
    """

    added_reactions: list[str] = field(default_factory=list)
    model: cobra.Model = field(default_factory=cobra.Model)
    exit_status: str = "not_solved"


def fill_gaps_milp(
    model: cobra.Model,
    templates: cobra.Model | Iterable[cobra.Model],
    *,
    min_growth: float | None = None,
    big_m: float = 1000.0,
    verbose: bool = True,
) -> MILPGapFillResult:
    """Gap-fill to make the model objective (biomass) >= min_growth.

    Solves a global MILP that selects the fewest template reactions that make
    the model's objective (sum of coefficient times flux) reach ``min_growth``. The
    draft reactions keep their bounds. A template reaction with a positive lower
    bound is only forced to carry that flux when it is selected. The solver settings are those
    of RAVEN's ``gapFillMILP``, with a time limit of 600 s.

    Parameters
    ----------
    model:
        Draft model to gap-fill. Must have a non-zero objective
        (biomass reaction).
    templates:
        Universal reaction database model(s).
    min_growth:
        Minimum required objective value. If ``None``, runs FBA on the
        merged model and uses 10% of the maximum as the floor.
    big_m:
        Big-M constant for the coupling constraints of template reactions with
        an infinite bound. A finite bound is used as it is.
    verbose:
        Print progress messages.

    Returns
    -------
    MILPGapFillResult
    """
    templates = unique_templates(model, as_models(templates))

    # ---- Merge draft + templates ----
    working, template_ids = add_from_templates(model, templates)
    working = integer_model(working)

    if verbose:
        print(
            f"fill_gaps_milp: merged model has {len(working.reactions)} reactions "
            f"({len(model.reactions)} draft, {len(template_ids)} template)."
        )

    # ---- Determine min_growth ----
    # Find objective reactions
    obj_coeffs = linear_reaction_coefficients(working)
    if not obj_coeffs:
        raise ValueError(
            "fill_gaps_milp: model has no objective function. "
            "Set a non-zero objective before calling this function."
        )

    if min_growth is None:
        # FBA on merged model (all template reactions available).
        max_val = working.slim_optimize()
        if not math.isfinite(max_val) or max_val <= 0:
            if verbose:
                print(
                    f"fill_gaps_milp: FBA on the merged model gives {max_val}. "
                    "Cannot establish a growth floor."
                )
            return MILPGapFillResult(model=model.copy(), exit_status="infeasible")
        min_growth = 0.1 * max_val
        if verbose:
            print(
                f"fill_gaps_milp: setting min_growth = {min_growth:.4g} "
                f"(10% of FBA max {max_val:.4g})."
            )

    # ---- Build MILP ----
    if not template_ids:
        if verbose:
            print("fill_gaps_milp: no repair candidates found.")
        return MILPGapFillResult(model=model.copy(), exit_status="infeasible")
    indicators = add_indicators(working, template_ids, prefix="_gf_db_", big_m=big_m)
    # Growth floor on the objective as a whole: sum(coeff * flux) >= min_growth
    working.add_cons_vars([working.problem.Constraint(
        _objective_expression(working, obj_coeffs), lb=min_growth, name="_gf_growth_floor")])
    working.objective = working.problem.Objective(add(list(indicators.values())), direction="min")

    # ---- Solve ----
    if verbose:
        print(f"fill_gaps_milp: solving MILP ({len(indicators)} database candidates)...")
    result = solve_milp(working.solver, _SETTINGS)
    status = result.status
    if result.objective is None:
        if verbose:
            print(f"fill_gaps_milp: solver returned '{status}'.")
        return MILPGapFillResult(model=model.copy(), exit_status=status)

    # ---- Extract solution ----
    added_rxn_ids = [rid for rid, y in indicators.items() if result.values[y.name] > 0.5]

    if verbose:
        print(
            f"fill_gaps_milp: added {len(added_rxn_ids)} template reaction(s)."
        )

    # ---- Build output model ----
    filled, _ = add_from_templates(model, templates, added_rxn_ids)

    # The rounded selection must meet the floor on its own; a solution that
    # relied on fractional indicators does not.
    if not _meets_floor(filled, obj_coeffs, min_growth):
        if verbose:
            print(
                "fill_gaps_milp: the selected repairs do not reach "
                f"min_growth {min_growth:.4g} in the filled model."
            )
        status = "not_restored"

    return MILPGapFillResult(
        added_reactions=sorted(added_rxn_ids),
        model=filled,
        exit_status=status,
    )


def _objective_expression(model: cobra.Model, obj_coeffs: dict):
    """The objective of the draft, sum(coeff * flux), written with the reactions of ``model``."""
    pairs = [(model.reactions.get_by_id(rxn.id), coeff) for rxn, coeff in obj_coeffs.items()]
    return add([term for rxn, coeff in pairs
                for term in (coeff * rxn.forward_variable, -coeff * rxn.reverse_variable)])


def _meets_floor(model: cobra.Model, obj_coeffs: dict, min_growth: float) -> bool:
    """Whether ``model`` is feasible with the MILP's growth floor applied.

    The floor is the same constraint the MILP puts on the objective, relaxed by a
    relative 1e-6 for the LP feasibility tolerance.
    """
    floor = min_growth * (1 - 1e-6)
    if any(rxn.id not in model.reactions for rxn in obj_coeffs):
        return False
    with model:
        model.objective = model.problem.Objective(_objective_expression(model, obj_coeffs), direction="max")
        value = model.slim_optimize(error_value=math.nan)
        return model.solver.status == "optimal" and value >= floor
