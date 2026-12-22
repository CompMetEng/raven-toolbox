"""Minimum-cardinality flux distribution: port of RAVEN's ``getMinNrFluxes``.

Finds a flux distribution satisfying the model's steady state and bounds that
activates as few reactions as possible (optionally weighted per reaction),
via a big-M MILP. This is a different problem from pFBA
(:func:`cobra.flux_analysis.pfba`), which minimises the sum of flux
magnitudes and not the count of nonzero fluxes. cobrapy has no
built-in equivalent.

Two differences from ``getMinNrFluxes.m``:

- **No irreversible splitting.** The default ``'irrev'`` formulation of
  ``getMinNrFluxes.m`` converts a reversible reaction into two irreversible reactions,
  each with its own binary indicator. cobrapy and optlang need no irreversible model,
  so a reversible reaction here gets one indicator ``y`` and two constraints
  (``v <= ub*y`` and ``v >= lb*y``), the same as in ``'reversible'``. At a
  cardinality-optimal solution the two formulations are equivalent: the RAVEN MILP
  would never pay for two indicators on one reaction when zeroing the smaller direction
  and keeping the net flux is strictly cheaper.
- **Big-M from the model's own bounds.** The bounds of a reaction are its big-M; only an infinite
  bound is replaced. ``getMinNrFluxes.m`` first solves the model's
  existing objective to optimality, pins it, and minimises the sum of fluxes subject to
  that pin, to estimate the big-M scale and a MILP warm start. That preliminary solve
  can fail (and then report "no feasible solution") even when the cardinality MILP,
  which does not reference the objective, is feasible. This port estimates big-M from
  the reactions' finite bounds (``5 * the largest finite |bound|``, at least 1000, the
  same lower limit as in the ``'irrev'`` formulation of RAVEN), so the estimate does not
  depend on a solve. No MILP warm start is set; a warm start only speeds up a solve that
  reaches the same optimum.

The MILP of ``getMinNrFluxes.m`` does not reference ``model.c``, the objective; only its
preliminary scale-estimating solve does.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cobra
import numpy as np
import pandas as pd
from optlang.symbolics import add

from raven_toolbox.utils.milp import (
    RAVEN_MILP_SETTINGS,
    add_indicators,
    integer_model,
    solve_milp,
)

__all__ = ["MinNrFluxesResult", "get_min_nr_fluxes"]

_ACTIVE_THRESHOLD = 0.5

# The seed that getMinNrFluxes.m sets.
_SETTINGS = replace(RAVEN_MILP_SETTINGS, seed=26)


@dataclass
class MinNrFluxesResult:
    """Outcome of a minimum-cardinality flux search.

    Parameters
    ----------
    fluxes:
        Flux for every reaction in the model (empty without a solution).
    active:
        Ids from ``to_minimize`` whose indicator was on in the solution.
    status:
        Status of :func:`~raven_toolbox.utils.milp.solve_milp`, for example ``"optimal"`` or
        ``"infeasible"``. With ``"time_limit"`` the solution is not proven minimal.
    """

    fluxes: pd.Series
    active: list[str]
    status: str


def get_min_nr_fluxes(
    model: cobra.Model,
    to_minimize: Sequence[str] | None = None,
    *,
    scores: Sequence[float] | None = None,
    big_m: float | None = None,
    time_limit: float | None = 300,
) -> MinNrFluxesResult:
    """Find a flux distribution activating as few reactions as possible.

    Parameters
    ----------
    model:
        Model to solve on, subject to its own steady-state constraints and
        reaction bounds as given (the model's ``objective`` plays no role;
        a minimal solution among optimal ones requires constraining the objective
        beforehand, for example pinning it near its optimum).
    to_minimize:
        Reaction ids to give a binary "is this active" indicator. Defaults
        to every reaction in the model.
    scores:
        Per-reaction weights, same length and order as ``to_minimize``.
        Negative scores discourage that reaction from being active (the more
        negative, the stronger); entries of 0 or above are replaced by
        the largest (least negative) negative score present, or by 0 if
        ``scores`` has no negative entries, as RAVEN's ``getMinNrFluxes`` does.
        Defaults to an implicit -1 for every reaction (unweighted cardinality minimisation).
    big_m:
        Replaces an infinite reaction bound in the MILP. Defaults to an estimate from the
        model's own bounds (see module docstring).
    time_limit:
        Time limit of the MILP in seconds, as in ``getMinNrFluxes.m``. A solution found by then
        is returned with the status ``"time_limit"``.

    Returns
    -------
    MinNrFluxesResult
    """
    ids = list(to_minimize) if to_minimize is not None else [r.id for r in model.reactions]
    n = len(ids)

    if scores is None:
        coeffs = np.ones(n)
    else:
        raw = np.asarray(scores, dtype=float)
        if raw.shape[0] != n:
            raise ValueError(
                f"scores must have the same length as to_minimize ({n}), got {raw.shape[0]}."
            )
        negative = raw[raw < 0]
        clamp_to = float(negative.max()) if negative.size else 0.0
        coeffs = -np.where(raw >= 0, clamp_to, raw)

    if big_m is None:
        finite = [abs(b) for r in model.reactions for b in r.bounds if math.isfinite(b)]
        big_m = max(5.0 * max(finite, default=0.0), 1000.0)

    work = integer_model(model)
    with work:
        indicators = add_indicators(work, ids, prefix="_mnf_", big_m=big_m, optional=False)
        work.objective = work.problem.Objective(
            add([float(c) * y for c, y in zip(coeffs, indicators.values(), strict=True)]),
            direction="min")
        result = solve_milp(work.solver, replace(_SETTINGS, time_limit=time_limit))

    status = result.status
    if result.objective is None:
        return MinNrFluxesResult(fluxes=pd.Series(dtype=float), active=[], status=status)
    fluxes = pd.Series({r.id: result.values[r.id] - result.values[r.reverse_id]
                        for r in work.reactions}, name="fluxes")
    active = [rid for rid, y in indicators.items() if result.values[y.name] > _ACTIVE_THRESHOLD]

    return MinNrFluxesResult(fluxes=fluxes, active=active, status=status)
