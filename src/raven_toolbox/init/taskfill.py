"""Task gap-filling for ftINIT.

After ftINIT extracts a context-specific model, some metabolic tasks may be infeasible,
because the scoring removed reactions that a task needs. :func:`fill_tasks` restores
feasibility by adding back the minimum-cost set of reactions from the reference
(template) model. The cost of a reaction is ``-min(score, -0.1)``, so high-scoring reactions
are preferred. The function handles one task at a time, only tasks that are infeasible (a
cheap LP check precedes the expensive MILP), and accumulates the additions across tasks.

This MILP differs from the main extraction of ftINIT: it adds reactions to satisfy the
task's ranged metabolite bounds (RAVEN's two-column ``b``) and does not select reactions by
expression score. Exchange reactions are no candidates, because the task inputs and outputs
come from the task's ``b``.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import cobra
from cobra.exceptions import OptimizationError
from optlang.interface import Variable
from optlang.symbolics import add

from raven_toolbox.manipulation.boundary import close_model_in_place
from raven_toolbox.tasks import Task
from raven_toolbox.tasks.check import (
    _metabolite_bounds,
    _set_constraint_bounds,
    apply_task_constraints,
    task_name_maps,
)
from raven_toolbox.utils.gpr import set_gene_rule
from raven_toolbox.utils.milp import (
    RAVEN_MILP_SETTINGS,
    MilpResult,
    add_indicators,
    integer_model,
    solve_milp,
)

_FILL_TIME_LIMIT = 300.0  # RAVEN ftINITFillGapsMILP TimeLimit (per task)
_FILL_SEED = 26           # RAVEN ftINITFillGapsMILP Seed

_DEFAULT_SCORE = -1.0   # RAVEN: missing scores default to -1 (cost 1)
_MAX_SCORE = -0.1       # RAVEN min(score, -0.1): every added reaction costs ≥ 0.1

# A resolve_ties tie-break phase is adopted whether it proves or times out (see
# _resolve_ties_fill), so it is given a fraction of the primary fill's own budget rather
# than the full amount again: a phase that does converge does so far inside either budget
# (a pure integer count/id-rank objective with a 0.4 absolute gap). Not tuned.
_TIE_BREAK_TIME_FRACTION = 0.5


@dataclass
class TaskFillResult:
    """Result of :func:`fill_tasks`: the gap-filled model and what was added."""

    model: cobra.Model
    added_reactions: list[str]
    failed_tasks: list[str]


def _feasible(model: cobra.Model, task: Task, name_to_id, comp_to_ids) -> bool:
    """Whether ``task`` is feasible in ``model`` (boundaries closed).

    The test runs in place and is reverted. It avoids copying the (genome-scale) model for
    each feasibility check of the task list, because a model copy per check takes longer than
    the check.
    ``with model:`` reverts the closed boundaries and everything ``apply_task_constraints``
    does through cobra's API; the untracked direct edits of the metabolite mass-balance bounds
    are saved and restored (as in check_tasks).
    """
    bounds, missing = _metabolite_bounds(task, name_to_id, comp_to_ids)
    if missing:
        return False
    saved = {mid: (model.constraints[mid].lb, model.constraints[mid].ub) for mid in bounds}
    try:
        with model:
            for rxn in model.boundary:
                rxn.bounds = (0.0, 0.0)
            _, error = apply_task_constraints(model, task, name_to_id, comp_to_ids)
            if error is not None:
                return False
            model.slim_optimize()
            return model.solver.status == "optimal"
    finally:
        for mid, (lb, ub) in saved.items():
            _set_constraint_bounds(model.constraints[mid], lb, ub)


def _add_reference_reactions(
    target: cobra.Model, reference_model: cobra.Model, rxn_ids: Iterable[str]
) -> None:
    """Add ``rxn_ids`` from ``reference_model`` to ``target`` by reconstruction.

    The reactions are rebuilt from their id, name, bounds, stoichiometry and GPR, because
    ``cobra.Reaction.copy()`` deep-copies through the reaction-metabolite graph and reaches the
    recursion limit on large models (and, on newer Python, on small ones too). This matches
    RAVEN's ``addRxns``, which adds reactions from equations and does not copy objects.
    Metabolites that the reactions need and that are missing from ``target`` are created first.
    """
    have = {m.id for m in target.metabolites}
    new_mets: dict[str, cobra.Metabolite] = {}
    for rid in rxn_ids:
        for met in reference_model.reactions.get_by_id(rid).metabolites:
            if met.id not in have and met.id not in new_mets:
                new_mets[met.id] = cobra.Metabolite(
                    met.id, name=met.name, compartment=met.compartment,
                    formula=met.formula, charge=met.charge,
                )
    if new_mets:
        target.add_metabolites(list(new_mets.values()))
    built = []
    for rid in rxn_ids:
        src = reference_model.reactions.get_by_id(rid)
        new = cobra.Reaction(src.id, name=src.name,
                             lower_bound=src.lower_bound, upper_bound=src.upper_bound)
        built.append((new, src))
    target.add_reactions([new for new, _ in built])
    for new, src in built:
        new.add_metabolites({target.metabolites.get_by_id(m.id): c for m, c in src.metabolites.items()})
        set_gene_rule(new, src.gpr)


def _resolve_ties_fill(work, indicators, cost_expr, primary_cost, settings) -> list[str] | None:
    """Pin the degenerate min-cost gap-fill to a single, reproducible set (on ``work``).

    Like the extraction MILP, the fill has many equal-cost solutions, and the solver returns
    an arbitrary one that depends on the seed and the solver version. The function holds the
    cost at its optimum, then lexicographically minimises the number of added reactions and
    then their summed id rank; both are integer objectives, provable with a cheap absolute gap
    below 1. Returns the chosen reaction ids, or ``None`` if a phase found no solution (the
    caller then keeps the arbitrary min-cost fill).
    """
    prob = work.problem
    tol = max(abs(primary_cost) * 1e-7, 1e-7)
    work.add_cons_vars([prob.Constraint(cost_expr, ub=primary_cost + tol, name="_fill_cost_floor")])
    count = add(list(indicators.values()))
    unproven: list[str] = []
    # An integer objective: an absolute gap below 1 proves the optimum.
    settings = replace(settings, mip_gap=0.0, mip_gap_abs=0.4)
    if settings.time_limit is not None:
        settings = replace(settings, time_limit=max(1.0, settings.time_limit * _TIE_BREAK_TIME_FRACTION))

    def _phase(expression, label: str) -> list[str] | None:
        work.objective = prob.Objective(expression, direction="min")
        result = solve_milp(work.solver, settings)
        if result.objective is None:
            return None
        # A phase that ends at the time limit holds an unproven solution. It is adopted, because
        # it reduces the spread, and named in a warning.
        if result.status == "time_limit":
            unproven.append(label)
        return _chosen(indicators, result)

    # fewest added reactions (parsimony) ...
    sparsest = _phase(count, "phase2a-parsimony")
    if sparsest is None:
        return None
    # ... then, among the sparsest, the unique lowest-id set.
    work.add_cons_vars([prob.Constraint(count, ub=len(sparsest) + 0.5, name="_fill_count_cap")])
    chosen = _phase(add([float(rank) * indicators[cid]
                         for rank, cid in enumerate(sorted(indicators), start=1)]), "phase2b-idrank")
    if chosen is not None and unproven:
        warnings.warn(
            f"fill_tasks tie resolution did not converge ({', '.join(unproven)}): the "
            "selection among equal-cost fills is itself an unproven incumbent, so "
            "resolve_ties=True has reduced but not removed the run-to-run spread. "
            "Raise time_limit for a proven tie-break.",
            stacklevel=3,
        )
    return chosen


def _chosen(indicators: Mapping[str, Variable], result: MilpResult) -> list[str]:
    """The reactions whose binary variable is on in ``result``."""
    return [cid for cid, y in indicators.items() if result.values[y.name] > 0.5]


def _gap_fill_task(
    reference_model: cobra.Model, present_ids: set[str], task: Task,
    costs: dict[str, float], *, time_limit: float | None, seed: int,
    resolve_ties: bool = False,
) -> list[str]:
    """Min-cost reference reactions that make ``task`` feasible (RAVEN ``ftINITFillGaps``).

    The MILP runs directly on ``reference_model``, which is closed and holds every candidate
    reaction already (as RAVEN's ``fullModel = tRefModel``). Copying thousands of candidate
    reactions into a genome-scale model for each task dominates runtime and can overflow the
    recursion limit. A copy of ``reference_model`` per task is also expensive on a
    Gurobi-backed model: ``cobra.Model.copy()`` deep-copies through pickle's ``__getstate__``
    and ``__setstate__``, which rebuild every variable and constraint from its sympy
    expression one at a time, and on a genome-scale reference model that rebuild takes more
    time than the MILP solve itself.

    The closed boundaries, the added binary variables and constraints, and the objective are
    tracked by cobra and optlang contexts and undone by ``with reference_model:`` on the way
    out. The metabolite constraint bounds that ``apply_task_constraints`` edits directly are saved
    and restored by hand (as in :func:`_feasible`). The solver settings are restored by
    :func:`~raven_toolbox.utils.milp.solve_milp`: ``reference_model`` is ``prep.ref_model``,
    which is shared by every sample built from the same :class:`~raven_toolbox.init.PrepData`.

    Every non-boundary reference reaction that is not in ``present_ids`` is gated by a binary
    (off means no flux), and the cost is minimised subject to the ranged metabolite bounds of
    the task. Returns the ids of the reactions that the MILP turns on. Raises
    :class:`~cobra.exceptions.OptimizationError` when there is no candidate, when the task
    cannot be applied to the reference, or when the MILP finds no solution.
    """
    settings = replace(RAVEN_MILP_SETTINGS, time_limit=time_limit, seed=seed)
    with reference_model as work:
        close_model_in_place(work)  # task I/O via the task's b; holds all candidates
        candidates = [r.id for r in work.reactions if r.id not in present_ids and not r.boundary]
        if not candidates:  # nothing to add → task cannot be made feasible
            raise OptimizationError(f"gap-filling found no candidates for task {task.id!r}.")
        name_to_id, comp_to_ids = task_name_maps(work)
        # apply_task_constraints edits these constraint bounds directly, bypassing
        # cobra's context tracking (same as _feasible) — snapshot before, restore after.
        met_bounds, _ = _metabolite_bounds(task, name_to_id, comp_to_ids)
        saved_met_bounds = {
            mid: (work.constraints[mid].lb, work.constraints[mid].ub) for mid in met_bounds
        }
        try:
            _, error = apply_task_constraints(work, task, name_to_id, comp_to_ids)
            if error is not None:
                raise OptimizationError(
                    f"task {task.id!r} could not be applied to the reference: {error}"
                )
            indicators = add_indicators(work, candidates, prefix="_fill_")
            # add() over a flat list, not Python sum() — the latter is O(n²) in sympy and with
            # thousands of candidates dominates gap-fill runtime (see ftINIT/tINIT, same fix).
            cost_expr = add([float(costs[cid]) * y for cid, y in indicators.items()])
            work.objective = work.problem.Objective(cost_expr, direction="min")
            result = solve_milp(work.solver, settings)
            # A solution found at the time limit is accepted, as in RAVEN.
            if result.objective is None:
                raise OptimizationError(f"gap-filling found no way to make task {task.id!r} feasible.")
            chosen = _chosen(indicators, result)
            # best-effort: pin the degenerate min-cost fill to the fewest, lowest-id
            # reactions so the added set does not depend on the solver seed/version.
            if resolve_ties:
                chosen = _resolve_ties_fill(
                    work, indicators, cost_expr, result.objective, settings) or chosen
            return chosen
        finally:
            for mid, (lb, ub) in saved_met_bounds.items():
                _set_constraint_bounds(work.constraints[mid], lb, ub)


def fill_tasks(
    model: cobra.Model,
    reference_model: cobra.Model,
    tasks: Iterable[Task],
    *,
    rxn_scores: Mapping[str, float] | None = None,
    time_limit: float | None = _FILL_TIME_LIMIT,
    seed: int = _FILL_SEED,
    resolve_ties: bool = False,
    mutate_in_place: bool = False,
    verbose: bool = False,
) -> TaskFillResult:
    """Add minimum-cost reference reactions that make the tasks feasible in ``model``.

    Port of RAVEN ``fitTasks`` with ``gapFillMode`` ``'preMerged'`` (the mode of ftINIT).
    Task by task, if a task is infeasible in the growing model, :func:`_gap_fill_task` finds
    the minimum-cost set of reference reactions that restores it, and the function adds them;
    later tasks see the earlier additions. ``reference_model`` supplies the candidates (its
    reactions not yet in the model, excluding exchange and boundary reactions). Tasks with
    ``should_fail`` are ignored. Each gap-fill MILP is single-threaded, uses a fixed ``seed`` and
    is bounded by ``time_limit`` (RAVEN's 300 s).

    Boundary reactions are closed while testing and solving each task, so the task inputs and
    outputs come solely from the ranged metabolite bounds of the task (RAVEN gap-fills the
    exchange-free model). The returned model keeps its boundary reactions. Tasks that could not
    be filled are listed in ``failed_tasks`` and reported with a warning; the model cannot
    perform those tasks.

    Parameters
    ----------
    model : cobra.Model
        Model to gap-fill. It is copied first unless ``mutate_in_place`` is ``True``.
    reference_model : cobra.Model
        Model that supplies the candidate reactions. Its solver settings are restored after each
        gap-fill. A model on the scipy solver is copied, because that solver has no integer
        variables, and solved with HiGHS.
    tasks : Iterable[Task]
        Tasks to make feasible in the result. Tasks with ``should_fail`` are skipped. A task
        that cannot be gap-filled stays infeasible, is listed in ``failed_tasks`` and gives a
        warning.
    rxn_scores : Mapping[str, float] or None
        Keyword-only; default ``None``. Score of each reference reaction, keyed by original
        reaction id. The cost of a candidate is ``-min(score, -0.1)``, and a missing score
        gives cost 1. ``None`` gives every candidate cost 1.
    time_limit : float or None
        Keyword-only; default 300 s (RAVEN's value). Time limit of each gap-fill MILP in
        seconds; ``None`` sets no limit. At genome scale the tie-break phases of
        ``resolve_ties`` can exhaust it; the incumbent is then an unproven tie-break and a
        warning is issued, as in the main extraction.
    seed : int
        Keyword-only; default 26 (RAVEN's value). Random seed of each gap-fill MILP. It is
        applied to Gurobi only and ignored by other solvers.
    resolve_ties : bool
        Keyword-only; default ``False``. When ``True``, the degenerate min-cost fill is
        pinned to the fewest, lowest-id reactions, so that the added set does not depend on
        the solver seed or version (see :func:`_resolve_ties_fill`).
    mutate_in_place : bool
        Keyword-only; default ``False``. When ``True``, ``model`` is gap-filled directly and
        returned as ``TaskFillResult.model``; otherwise ``model`` is copied first and stays
        unchanged. Copying a genome-scale, Gurobi-backed model is expensive (see
        :func:`_gap_fill_task` for the same effect on ``reference_model``).
        :func:`raven_toolbox.init.ftinit` passes ``True`` because its ``out`` is a disposable
        copy.
    verbose : bool
        Keyword-only; default ``False``. Prints one line per task that is not skipped (added
        count and running total).
    """
    scores = dict(rxn_scores or {})
    tasks = list(tasks)
    n_tasks = len(tasks)

    out = model if mutate_in_place else model.copy()
    added: list[str] = []
    failed: list[str] = []

    # Cost is per reference reaction and independent of which tasks have already run, so
    # it is computed once rather than re-derived (a fresh sweep of reference_model, with
    # the score lookup and arithmetic repeated) for every infeasible task. It is safe to
    # hand _gap_fill_task the full dict, unfiltered by `present`: that function only ever
    # looks up a cost for a reaction it has already excluded from `present` itself.
    all_costs = {r.id: -min(scores.get(r.id, _DEFAULT_SCORE), _MAX_SCORE)
                 for r in reference_model.reactions if not r.boundary}

    reference_model = integer_model(reference_model)
    present = {r.id for r in out.reactions}
    name_to_id, comp_to_ids = task_name_maps(out)
    n_mets = len(out.metabolites)

    for i, task in enumerate(tasks):
        if task.should_fail:
            continue
        if len(out.metabolites) != n_mets:
            # Only a successful gap-fill changes out's permanent metabolite set (task
            # application is reverted by _feasible's own `with model:`), so this is a
            # cheap, self-verifying way to skip re-sweeping every metabolite in `out` on
            # the (common) iterations where nothing changed since the last one.
            name_to_id, comp_to_ids = task_name_maps(out)
            n_mets = len(out.metabolites)
        if _feasible(out, task, name_to_id, comp_to_ids):
            if verbose:
                print(f"[{i + 1}/{n_tasks}] {task.id}: already feasible, "
                      f"0 reaction(s) added, {len(added)} total", flush=True)
            continue
        try:
            chosen = _gap_fill_task(reference_model, present, task, all_costs,
                                    time_limit=time_limit, seed=seed,
                                    resolve_ties=resolve_ties)
        except OptimizationError:
            failed.append(task.id)
            if verbose:
                print(f"[{i + 1}/{n_tasks}] {task.id}: FAILED to gap-fill, "
                      f"{len(added)} total", flush=True)
            continue
        if chosen:
            _add_reference_reactions(out, reference_model, chosen)
            added.extend(chosen)
            present.update(chosen)
        if verbose:
            print(f"[{i + 1}/{n_tasks}] {task.id}: added {len(chosen)} reaction(s), "
                  f"{len(added)} total", flush=True)
    if failed:
        warnings.warn(
            f"fill_tasks: {len(failed)} task(s) could not be gap-filled and remain "
            f"infeasible: {sorted(set(failed))}",
            stacklevel=2,
        )
    return TaskFillResult(out, added, failed)
