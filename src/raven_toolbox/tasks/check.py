"""Check whether a model performs a set of metabolic tasks.

For each task the model is constrained by the allowed inputs and outputs of the task (and
any extra reactions and bound changes), then tested for feasibility: a task passes if a
steady-state flux exists, unless it is marked ``should_fail`` (then it passes if and
only if it is infeasible).

Inputs and outputs are encoded as ranges on the per-metabolite mass-balance constraint
(``model.constraints[met.id]``): an input allows net consumption (``Sv ∈ [-UB, -LB]``)
and an output allows net production (``Sv ≤ UB``) and requires it (``≥ LB``) if
``LB > 0``. By default, existing boundary reactions are left as they are: the inputs and
outputs of a task add to what the open exchanges of the model already allow, as in
RAVEN's ``checkTasks`` on a model without boundary metabolites, such as one read from
YAML. With ``close_boundaries=True``, the declared inputs and outputs of a task are the
complete boundary of the system for that check; this corresponds to RAVEN's
``checkTasks(closeModel(model), ...)``, which is how ``prepINITModel`` runs it.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import cobra
from cobra.exceptions import OptimizationError
from cobra.flux_analysis import pfba
from cobra.util import assert_optimal
from optlang.symbolics import Zero, add

from raven_toolbox.manipulation.add import add_reactions_from_equations
from raven_toolbox.manipulation.boundary import close_model_in_place
from raven_toolbox.tasks.tasklist import Task, parse_task_list
from raven_toolbox.utils.solver import keep_infeasible, set_raven_tolerance

_CACHE_VERSION = 1
_ALLMETS = "ALLMETS"
_ALLMETSIN = "ALLMETSIN"


@dataclass
class TaskResult:
    """Result of one task: ``passed`` is the verdict (accounts for ``should_fail``)."""

    id: str
    description: str
    passed: bool
    feasible: bool
    error: str | None = None


def _set_constraint_bounds(constraint, lb: float, ub: float) -> None:
    """Set an optlang constraint's bounds without a transient lb > ub."""
    if lb > constraint.ub:
        constraint.ub = ub
        constraint.lb = lb
    else:
        constraint.lb = lb
        constraint.ub = ub


def _classify(token: str) -> tuple[str, str]:
    """Return ``("all", "")``, ``("comp", COMP)``, or ``("met", token_upper)``.

    The second element is empty for ``"all"``, which never reads it.
    """
    upper = token.upper()
    if upper == _ALLMETS:
        return "all", ""
    if upper.startswith(_ALLMETSIN + "[") and upper.endswith("]"):
        return "comp", upper[len(_ALLMETSIN) + 1: -1]
    return "met", upper  # incl. malformed ALLMETSIN[... → treated as a (missing) metabolite


def _metabolite_bounds(
    task: Task, name_to_ids: dict[str, list[str]], comp_to_ids: dict[str, list[str]]
) -> tuple[dict[str, list[float]], list[str]]:
    """Compute ``{met_id: [lb, ub]}`` from the inputs and outputs of a task (RAVEN ``b``).

    Bulk tokens (ALLMETS and ALLMETSIN) are applied before specific metabolites, as
    RAVEN does. Returns the bounds and a list of unresolved tokens, which cause a task
    error.

    Raises
    ------
    ValueError
        If a metabolite is listed more than once among the inputs or among the
        outputs, or if it is both an input and an output with a nonzero lower bound
        on both sides. The messages are those of RAVEN's ``checkTasks``.
    """
    bounds: dict[str, list[float]] = {}
    missing: list[str] = []
    label = f'"[{task.id}] {task.description}"'

    def touch(mid: str) -> list[float]:
        return bounds.setdefault(mid, [0.0, 0.0])

    for entries, is_input in ((task.inputs, True), (task.outputs, False)):
        bulk = [(t, lb, ub) for (t, lb, ub) in entries if _classify(t)[0] != "met"]
        specific = [(t, lb, ub) for (t, lb, ub) in entries if _classify(t)[0] == "met"]
        # As in RAVEN, only the tokens that match a model metabolite are compared.
        listed = [_classify(t)[1] for t, _, _ in specific]
        listed = [arg for arg in listed if arg in name_to_ids]
        if len(listed) != len(set(listed)):
            side = "input(s)" if is_input else "output(s)"
            raise ValueError(
                f"The constraints on some {side} in {label} are defined more than one time"
            )
        for token, lb, ub in bulk + specific:
            kind, arg = _classify(token)
            if kind == "all":
                ids = [mid for group in comp_to_ids.values() for mid in group]
            elif kind == "comp":
                if arg not in comp_to_ids:
                    missing.append(token)
                    continue
                ids = comp_to_ids[arg]
            else:
                ids = name_to_ids.get(arg, [])
                if not ids:
                    missing.append(token)
                    continue
                if len(ids) > 1:
                    warnings.warn(
                        f"task {task.id!r}: {token!r} matches {len(ids)} model metabolites "
                        f"({', '.join(ids)}); all of them are constrained (RAVEN constrains "
                        "only the first).",
                        stacklevel=2,
                    )
            for mid in ids:
                b = touch(mid)
                if is_input:
                    b[0] = -ub  # allow net consumption up to UB (RAVEN b1 = -UBin)
                    if kind == "met":
                        b[1] = -lb
                else:
                    if kind == "met" and lb > 0 and b[1] < 0:
                        raise ValueError(
                            f"The IN LB and OUT LB in {label} cannot be nonzero for the "
                            "same metabolite"
                        )
                    b[1] = ub  # allow net production up to UB
                    if kind == "met" and lb > 0:
                        b[0] = lb  # require at least LB produced
    return bounds, missing


def task_name_maps(model: cobra.Model) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build lookups from ``name[comp]`` to metabolite ids and from ``comp`` to metabolite ids.

    ``name[comp]`` maps to a list because a model can contain several metabolites with
    the same name and compartment. A task referencing it constrains all of them. RAVEN's
    ``checkTasks`` constrains only the first match; both implementations warn when a task
    matches several metabolites.
    """
    name_to_ids: dict[str, list[str]] = {}
    comp_to_ids: dict[str, list[str]] = {
        comp.upper(): [] for comp in {**model.compartments, **model._compartments}}
    for m in model.metabolites:
        name_to_ids.setdefault(f"{m.name or m.id}[{m.compartment}]".upper(), []).append(m.id)
        comp_to_ids.setdefault((m.compartment or "").upper(), []).append(m.id)
    return name_to_ids, comp_to_ids


def apply_task_constraints(
    model: cobra.Model, task: Task, name_to_id, comp_to_ids
) -> tuple[set[str], str | None]:
    """Apply the inputs, outputs, equations and bound changes of a task to ``model`` in place.

    Sets a feasibility (zero) objective. Returns ``(task_metabolite_ids, error)``;
    ``task_metabolite_ids`` are the model metabolites the task references (RAVEN's
    ``essentialMetsForTasks``). On error the model may be partially modified.
    """
    bounds, missing = _metabolite_bounds(task, name_to_id, comp_to_ids)
    if missing:
        return set(), f"unknown metabolite(s): {sorted(set(missing))}"
    task_mets = {mid for mid in bounds}
    for mid, (lb, ub) in bounds.items():
        if (lb, ub) != (0.0, 0.0):
            _set_constraint_bounds(model.constraints[mid], lb, ub)

    if task.equations:
        existing = {m.id for m in model.metabolites}
        specs = [
            {"id": f"TASK_TMP_{i}", "equation": equ, "bounds": (lb, ub)}
            for i, (equ, lb, ub) in enumerate(task.equations)
        ]
        add_reactions_from_equations(model, specs, mets_by="name", allow_new_mets=True)
        for i in range(len(specs)):
            tmp = model.reactions.get_by_id(f"TASK_TMP_{i}")
            task_mets |= {m.id for m in tmp.metabolites if m.id in existing}

    absent = [rxn_id for rxn_id, _, _ in task.changed if rxn_id not in model.reactions]
    if absent:
        warnings.warn(f"Reactions with changed bounds in task {task.id!r} are not in the model and "
                      f"are ignored: {absent}", stacklevel=2)
    for rxn_id, new_lb, new_ub in task.changed:
        if rxn_id in absent:
            continue
        rxn = model.reactions.get_by_id(rxn_id)
        # An empty bound in the task list means "leave this bound as it is".
        lower = rxn.lower_bound if new_lb is None else new_lb
        upper = rxn.upper_bound if new_ub is None else new_ub
        if lower <= upper:
            rxn.bounds = (lower, upper)
        else:  # a reaction cannot hold these bounds; the task is infeasible, as in RAVEN
            rxn.bounds = (upper, upper)
            model.add_cons_vars(model.problem.Constraint(rxn.flux_expression, lb=lower))

    model.objective = model.problem.Objective(Zero, direction="max")  # feasibility only
    return task_mets, None


@contextmanager
def applied_task(model: cobra.Model, task: Task, name_to_id, comp_to_ids) -> Iterator[str | None]:
    """Apply ``task`` to ``model`` in place, yield the error of the task or ``None``, and undo it.

    The model is not copied, because on a genome-scale model the copy takes longer than the solve.
    The context of cobra undoes the reactions, metabolites, reaction bounds and objective of the
    task. It does not track the bounds of the mass balances, which are saved and restored here.
    """
    bounds, _ = _metabolite_bounds(task, name_to_id, comp_to_ids)
    saved = {mid: (model.constraints[mid].lb, model.constraints[mid].ub) for mid in bounds}
    try:
        with model:
            _, error = apply_task_constraints(model, task, name_to_id, comp_to_ids)
            yield error
    finally:
        for mid, (lb, ub) in saved.items():
            _set_constraint_bounds(model.constraints[mid], lb, ub)


def _build_task_model(
    base: cobra.Model, task: Task, name_to_id, comp_to_ids
) -> tuple[cobra.Model | None, set[str], str | None]:
    """Copy ``base`` and apply a task's constraints; either the model or the error is ``None``."""
    model = base.copy()
    task_mets, error = apply_task_constraints(model, task, name_to_id, comp_to_ids)
    return (None if error else model), task_mets, error


def _run_task(base: cobra.Model, task: Task, name_to_id, comp_to_ids) -> TaskResult:
    """Test one task on ``base``, which is unchanged afterwards."""
    with applied_task(base, task, name_to_id, comp_to_ids) as error:
        if error is not None:
            return TaskResult(task.id, task.description, False, False, error)
        base.slim_optimize()
        feasible = base.solver.status == "optimal"
    return TaskResult(task.id, task.description, feasible != task.should_fail, feasible)


def check_tasks(
    model: cobra.Model,
    tasks: str | Iterable[Task],
    *,
    close_boundaries: bool = False,
) -> list[TaskResult]:
    """Run a task list against ``model`` and return a :class:`TaskResult` per task.

    Parameters
    ----------
    model : cobra.Model
        Model to test. It is copied, so the model is not modified.
    tasks : str or Iterable[Task]
        A parsed list of :class:`Task` or a path to a task-list file.
    close_boundaries : bool
        By default (``False``), existing exchange, sink and demand reactions are left open, so
        the inputs and outputs of a task add to what the boundary of the model already allows,
        as RAVEN's ``checkTasks`` does on a model without boundary metabolites. With ``True``,
        the inputs and outputs are defined only by the tasks, as with RAVEN's
        ``checkTasks(closeModel(model), ...)``.
    """
    tasks = _as_tasks(tasks)
    base, name_to_id, comp_to_ids = _prepare_base(model, close_boundaries)
    return [_run_task(base, task, name_to_id, comp_to_ids) for task in tasks]


def _as_tasks(tasks: str | Iterable[Task]) -> list[Task]:
    if isinstance(tasks, (str, bytes)) or hasattr(tasks, "__fspath__"):
        return parse_task_list(cast("str | Path", tasks))  # guard above ⇒ path-like
    return list(tasks)


def _prepare_base(model: cobra.Model, close_boundaries: bool):
    base = model.copy()
    keep_infeasible(base)
    if close_boundaries:
        # Opt-in only: RAVEN's own checkTasks does not close boundary reactions before
        # applying a task's constraints (confirmed directly — a task's inputs/outputs
        # add to whatever the model's own exchanges already allow, not replace them),
        # so close_model_in_place is skipped by default to match. Kept as an option for
        # callers that want the stricter, task-is-the-complete-boundary reading.
        close_model_in_place(base)
    name_to_id, comp_to_ids = task_name_maps(base)
    return base, name_to_id, comp_to_ids


def _set_deterministic_solver(model: cobra.Model, solve_time_limit: float | None = None) -> None:
    """Configure the solver to match RAVEN's ``solveLP`` and to be deterministic.

    RAVEN's ``getEssentialRxns`` runs ``solveLP`` (Gurobi via ``optimizeProb``) with
    ``FeasibilityTol`` and ``OptimalityTol`` set to 1e-9, single-threaded. The tolerance is set
    on every backend (:func:`raven_toolbox.utils.solver.set_raven_tolerance`). Multi-threaded
    Gurobi selects among the degenerate min-flux optima non-deterministically, so the
    candidate set (and the number of essential reactions found) varies between runs;
    ``Threads=1`` with a fixed ``Seed`` makes it reproducible. These two exist only for Gurobi;
    GLPK is single-threaded and deterministic. A ``solve_time_limit`` (seconds) applies to every
    solve of the task on any backend.
    """
    set_raven_tolerance(model)
    if solve_time_limit is not None:
        model.solver.configuration.timeout = max(1, int(solve_time_limit))
    try:
        model.solver.problem.Params.Threads = 1
        model.solver.problem.Params.Seed = 1234
    except Exception:  # noqa: BLE001
        pass


@dataclass
class EssentialReactionsResult:
    """Reactions a model must use to perform a task list (RAVEN ``essentialRxns``).

    ``reactions`` maps reaction id to forced flux direction (``+1`` forward, ``-1``
    reverse): the reaction must carry flux of that sign in every feasible solution of
    at least one task. ``per_task`` is the same, split by task id. ``task_metabolites``
    are the model metabolites the tasks reference (RAVEN ``essentialMetsForTasks``,
    protected from removal). ``failed_tasks`` are the ids of tasks that were infeasible or
    malformed and thus skipped (RAVEN drops these from the task list); ``failed_indices`` are
    their positions in the task list, which stay distinct when several tasks share an id.
    """

    reactions: dict[str, int]
    per_task: dict[str, dict[str, int]]
    task_metabolites: set[str]
    failed_tasks: list[str]
    failed_indices: list[int] = field(default_factory=list)


def _task_essential_reactions(
    task_model: cobra.Model, original_ids: set[str], progress=None
) -> dict[str, int]:
    """Reactions whose removal makes the task infeasible, ported from ``getEssentialRxns``.

    Mirrors RAVEN ``getEssentialRxns.m`` step by step:

    1. **Min-flux solve** (``solveLP(model,1)`` = pFBA, minimise ``Σ|flux|``); candidates are
       the reactions carrying ``|flux| > 1e-12``.
    2. **Shrink loop** (``getEssentialRxns.m:55-71``): minimise, then maximise, the sum of
       the candidate fluxes, each time keeping only candidates still carrying
       ``|flux| > 1e-8``; repeat within a phase until it stops shrinking, then switch
       min→max, then stop. A phase whose sum has no limit ends there. This yields a candidate set that does not depend on which
       degenerate min-flux vertex the solver happened to pick.
    3. **Exact test** (``:73-79``): constrain each remaining candidate to 0 and re-solve; if
       the task is then infeasible the reaction is essential. A solve that does not report
       a feasible status is repeated from a cold start before the reaction counts as
       essential, as ``solveLP`` does after a failed hot-started solve
       (:func:`_knockout_feasible`). Direction is the sign it carries in the min-flux
       solution (RAVEN's ``essentialFluxes``).

    ``progress`` is called as ``progress(done, total)`` every 25 knock-out solves. A knock-out
    solve that reaches the solver time limit is not proof of essentiality: the reaction is
    not counted and one warning gives how many were cut off.

    Returns ``{reaction id: +1 forward | -1 reverse}``.
    """
    fluxes = pfba(task_model).fluxes
    # Model reaction order, so the candidate order does not depend on the hash seed.
    candidates = [
        r.id for r in task_model.reactions
        if r.id in original_ids and abs(fluxes.get(r.id, 0.0)) > 1e-12
    ]

    for direction in ("min", "max"):
        while candidates:
            expr = add([task_model.reactions.get_by_id(rid).flux_expression for rid in candidates])
            task_model.objective = task_model.problem.Objective(expr, direction=direction)
            task_model.slim_optimize()
            if task_model.solver.status in ("unbounded", "infeasible_or_unbounded"):
                break  # a cycle of reactions with infinite bounds; the task itself is feasible
            assert_optimal(task_model)
            left = [rid for rid in candidates
                    if abs(task_model.reactions.get_by_id(rid).flux) > 1e-8]
            stable = len(left) == len(candidates)
            candidates = left
            if stable:
                break

    # Pure feasibility for the constrain-to-0 test (RAVEN solveLP with c = 0).
    task_model.objective = task_model.problem.Objective(Zero, direction="max")
    essential: dict[str, int] = {}
    timed_out = 0
    for n, rid in enumerate(candidates, 1):
        if progress is not None and n % 25 == 0:
            progress(n, len(candidates))
        rxn = task_model.reactions.get_by_id(rid)
        saved = rxn.bounds
        rxn.bounds = (0.0, 0.0)
        if not _knockout_feasible(task_model):
            if task_model.solver.status == "time_limit":
                timed_out += 1
            else:
                essential[rid] = 1 if fluxes.get(rid, 0.0) >= 0 else -1
        rxn.bounds = saved
    if timed_out:
        warnings.warn(f"{timed_out} knock-out solve(s) reached solve_time_limit and those "
                      "reactions are not counted as essential.", stacklevel=2)
    return essential


# Statuses RAVEN's checkSolution counts as feasible (Gurobi OPTIMAL, SUBOPTIMAL, UNBOUNDED).
_FEASIBLE_STATUSES = frozenset({"optimal", "suboptimal", "unbounded"})


def _discard_basis(model: cobra.Model) -> None:
    """Drop the solver's stored basis so the next solve starts cold (Gurobi and GLPK)."""
    problem = model.solver.problem
    if hasattr(problem, "reset"):          # gurobipy.Model
        problem.reset()
        return
    try:
        import swiglpk
        swiglpk.glp_std_basis(problem)
    except Exception:  # noqa: BLE001
        pass


def _knockout_feasible(model: cobra.Model) -> bool:
    """Whether the current constrain-to-0 problem is feasible, with RAVEN ``solveLP``'s retry.

    The solve starts from the basis the previous knock-out left behind. From such a start
    Gurobi can declare a feasible LP infeasible (seen on Human-GEM tasks), so a status
    outside :data:`_FEASIBLE_STATUSES` is checked again from a cold start, as ``solveLP``
    re-solves without its hot-start basis when the hot-started solve is not feasible. Only a
    problem that is not feasible on both solves counts as infeasible. A solve that stops at the
    time limit is not repeated and the status ``time_limit`` stays on the solver.
    """
    model.slim_optimize()
    if model.solver.status in _FEASIBLE_STATUSES:
        return True
    if model.solver.status == "time_limit":   # a cold re-solve would only spend the limit again
        return False
    _discard_basis(model)
    model.slim_optimize()
    return model.solver.status in _FEASIBLE_STATUSES


def _compute_one_task(
    base: cobra.Model, task: Task, name_to_id, comp_to_ids, original_ids: set[str],
    solve_time_limit: float | None = None, progress=None,
) -> tuple[dict[str, int] | None, set[str], str | None]:
    """Essential reactions for one task, or ``(None, set(), error)`` if it could not run.

    Pulled out of :func:`find_task_essential_reactions` so it can run identically from
    the sequential loop or from a worker process (:func:`_essential_worker`).
    """
    task_model, task_mets, error = _build_task_model(base, task, name_to_id, comp_to_ids)
    if error is not None:
        return None, set(), error
    _set_deterministic_solver(task_model, solve_time_limit)  # match RAVEN solveLP
    try:
        return _task_essential_reactions(task_model, original_ids, progress), task_mets, None
    except OptimizationError:
        return None, set(), "optimization error"


# Set once per worker process by _init_worker; module-level so ProcessPoolExecutor's
# workers (which import this module fresh rather than inheriting parent state on
# 'spawn') can reach it without re-pickling `base` on every task.
_WORKER: dict = {}


def _init_worker(base: cobra.Model, name_to_id, comp_to_ids, original_ids: set[str],
                 solve_time_limit: float | None = None) -> None:
    _WORKER["base"] = base
    _WORKER["name_to_id"] = name_to_id
    _WORKER["comp_to_ids"] = comp_to_ids
    _WORKER["original_ids"] = original_ids
    _WORKER["solve_time_limit"] = solve_time_limit


def _essential_worker(i: int, task: Task) -> tuple[int, dict[str, int] | None, set[str], str | None]:
    essential, task_mets, error = _compute_one_task(
        _WORKER["base"], task, _WORKER["name_to_id"], _WORKER["comp_to_ids"],
        _WORKER["original_ids"], _WORKER["solve_time_limit"]
    )
    return i, essential, task_mets, error


def _read_cache(path: Path) -> dict | None:
    """Read a checkpoint written by :func:`find_task_essential_reactions`.

    Returns the cache dictionary with the keys ``per_index``, ``mets`` and ``failed``, or
    ``None`` with a warning when the file is not a JSON cache of the current version.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            cached = json.load(fh)
    except (UnicodeDecodeError, json.JSONDecodeError):
        cached = None
    if (not isinstance(cached, dict) or cached.get("version") != _CACHE_VERSION
            or not {"per_index", "mets", "failed"} <= cached.keys()):
        warnings.warn(f"{path} is not a task-essentials cache of version {_CACHE_VERSION} "
                      "and is ignored; all tasks are recomputed.", stacklevel=3)
        return None
    return cached


def find_task_essential_reactions(
    model: cobra.Model,
    tasks: str | Iterable[Task],
    *,
    close_boundaries: bool = False,
    cache_path: str | Path | None = None,
    verbose: bool = False,
    processes: int = 1,
    checkpoint_every: int = 10,
    solve_time_limit: float | None = None,
) -> EssentialReactionsResult:
    """Find the reactions a model must use to satisfy a task list.

    Ports RAVEN's ``checkTasks(getEssential=true)`` and ``getEssentialRxns``: each task is
    constrained as in :func:`check_tasks`, then :func:`_task_essential_reactions` finds the
    reactions it must use (min-flux solve, shrink loop, constrain-to-0 test). This is the
    ``prepINITModel`` step that feeds (ft)INIT: essential reactions are kept regardless of
    expression score and made irreversible in their forced direction. When a reaction is
    essential in several tasks with conflicting directions, the direction of the majority
    is used (ties give forward), matching RAVEN's ``pos < neg``.

    The solver is configured per task to match RAVEN's ``solveLP`` (``FeasibilityTol =
    1e-9``, single-threaded with a fixed seed), so the degenerate min-flux vertex, and thus
    the discovered essential set, is reproducible. ``Threads=1`` applies to each solve; the
    tasks are independent of each other. Tasks with ``should_fail`` set are skipped.

    Each task needs a min-flux solve and a feasibility LP per candidate reaction.

    Parameters
    ----------
    model : cobra.Model
        Model to analyse. It is copied, so the model is not modified.
    tasks : str or Iterable[Task]
        A parsed list of :class:`Task` or a path to a task-list file.
    close_boundaries : bool
        Default ``False``: the inputs and outputs of a task add to what the open exchanges of
        the model already allow, as in :func:`check_tasks`. RAVEN's ``prepINITModel`` calls
        ``closeModel`` first, which corresponds to ``close_boundaries=True``.
    cache_path : str or Path or None
        File that makes the run resumable. The accumulated results are written there
        (atomically, as JSON) every ``checkpoint_every`` tasks, in sequential and parallel
        execution, and once more after the last task, and a rerun skips tasks already cached.
        An existing file is read at the start. A file that is not a JSON cache of the current
        version, such as a pickle written by an earlier release, is ignored with a warning and
        overwritten by the first checkpoint. Default ``None``, which writes no cache.
    verbose : bool
        Prints one line per task as it completes or is skipped because it is cached, and in
        sequential runs a progress line every 25 knock-out solves of a task. In parallel, lines
        print in completion order, not task order, and without progress lines. Default
        ``False``.
    processes : int
        Number of worker processes. Default 1, which runs the tasks sequentially. A larger
        value runs the tasks in parallel with a ``ProcessPoolExecutor``. Each worker solves
        single-threaded, so the results equal those of the sequential run. Each worker holds
        its own copy of ``model``, sent once at pool startup and not per task.
    checkpoint_every : int
        Number of finished tasks between two writes to ``cache_path``. Default 10. Writing
        the whole accumulated result after every task would make the total checkpoint I/O grow
        quadratically with the number of tasks; with ``checkpoint_every`` it scales with
        ``n_tasks / checkpoint_every``, and fewer than ``checkpoint_every`` completed tasks are
        redone after an interruption. A value below 1 raises ``ValueError``, with or without
        ``cache_path``; without ``cache_path`` the value has no other effect.
    solve_time_limit : float or None
        Time limit in seconds for each solve, on any solver. A knock-out solve that reaches it
        does not count its reaction as essential, with one warning per task; a min-flux or shrink
        solve that reaches it makes the task fail as an optimization error. Default ``None``,
        which sets no limit. On GLPK a single solve of a large model takes seconds, so a task
        with hundreds of candidate reactions runs for tens of minutes.
    """
    if checkpoint_every < 1:
        raise ValueError(f"checkpoint_every must be at least 1, got {checkpoint_every}.")
    tasks = _as_tasks(tasks)
    base, name_to_id, comp_to_ids = _prepare_base(model, close_boundaries)
    original_ids = {r.id for r in base.reactions}
    n_tasks = len(tasks)

    # Results are tracked by task *position*, not by task id. A task list routinely
    # reuses one id for many distinct tasks (metabolicTasks_Essential.txt has 57 tasks
    # under just 5 ids: ER/BS/SU/IC/…); keying by id lets later same-id tasks overwrite
    # earlier ones and silently drop their essential reactions from the union — which
    # under-counted the essential set by ~35% (259 vs 397 on Human-GEM).
    per_index: dict[int, dict[str, int]] = {}
    failed_index: list[int] = []
    task_metabolites: set[str] = set()
    if cache_path is not None and Path(cache_path).exists():
        cached = _read_cache(Path(cache_path))
        if cached is not None:
            per_index = {int(k): v for k, v in cached["per_index"].items()}
            task_metabolites = set(cached["mets"])
            failed_index = list(cached["failed"])

    def write_checkpoint() -> None:
        assert cache_path is not None  # only called when a cache_path was given
        # The handle is closed before the rename: a buffered write is flushed on close, and
        # on Windows renaming a file with an open handle raises PermissionError.
        tmp = Path(f"{cache_path}.part")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": _CACHE_VERSION,
                       "per_index": {str(i): v for i, v in per_index.items()},
                       "mets": sorted(task_metabolites),
                       "failed": failed_index}, fh)
        tmp.replace(cache_path)

    since_checkpoint = 0

    def record(i: int, task: Task, essential, task_mets, error) -> None:
        nonlocal since_checkpoint
        if error is not None:
            failed_index.append(i)
            if verbose:
                print(f"[{i + 1}/{n_tasks}] {task.id}: FAILED ({error})", flush=True)
        else:
            task_metabolites.update(task_mets)
            per_index[i] = essential
            if verbose:
                print(f"[{i + 1}/{n_tasks}] {task.id}: "
                      f"{len(essential)} essential rxn(s)", flush=True)
        if cache_path is not None:
            since_checkpoint += 1
            if since_checkpoint >= checkpoint_every:
                write_checkpoint()
                since_checkpoint = 0

    done = set(per_index) | set(failed_index)
    pending = [(i, task) for i, task in enumerate(tasks)
               if not task.should_fail and i not in done]
    if verbose:
        for i, task in enumerate(tasks):
            if i in done and not task.should_fail:
                print(f"[{i + 1}/{n_tasks}] {task.id}: cached", flush=True)

    if processes <= 1 or len(pending) <= 1:
        for i, task in pending:
            progress = None
            if verbose:
                def progress(done, total, i=i, task=task):
                    print(f"[{i + 1}/{n_tasks}] {task.id}: knock-out {done}/{total}", flush=True)
            essential, task_mets, error = _compute_one_task(
                base, task, name_to_id, comp_to_ids, original_ids, solve_time_limit, progress
            )
            record(i, task, essential, task_mets, error)
    else:
        with cf.ProcessPoolExecutor(
            max_workers=min(processes, len(pending)),
            initializer=_init_worker, initargs=(base, name_to_id, comp_to_ids, original_ids,
                      solve_time_limit),
        ) as pool:
            futures = [pool.submit(_essential_worker, i, task) for i, task in pending]
            by_index = dict(pending)
            for fut in cf.as_completed(futures):
                i, essential, task_mets, error = fut.result()
                record(i, by_index[i], essential, task_mets, error)

    if cache_path is not None and since_checkpoint:  # flush any tail not yet checkpointed
        write_checkpoint()

    # Majority direction across *all* tasks; tie (sum == 0) → forward, as RAVEN's `pos < neg`.
    direction_votes: dict[str, int] = {}
    for essential in per_index.values():
        for rxn_id, direction in essential.items():
            direction_votes[rxn_id] = direction_votes.get(rxn_id, 0) + direction
    reactions = {rid: (-1 if votes < 0 else 1) for rid, votes in direction_votes.items()}

    # Public per-task view, merged by id (union of the same-id tasks' essentials). This is
    # not used for the overall result — that comes from `reactions` above — so the merge is
    # only for inspection and stays lossless for the union.
    per_task: dict[str, dict[str, int]] = {}
    for i, essential in per_index.items():
        slot = per_task.setdefault(tasks[i].id, {})
        for rxn_id, direction in essential.items():
            slot[rxn_id] = slot.get(rxn_id, 0) + direction
    per_task = {tid: {r: (-1 if v < 0 else 1) for r, v in d.items()} for tid, d in per_task.items()}

    failed = sorted({tasks[i].id for i in failed_index})
    return EssentialReactionsResult(reactions, per_task, task_metabolites, failed,
                                    sorted(failed_index))
