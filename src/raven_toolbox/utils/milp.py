"""Solver-neutral solve of an LP or MILP held by an optlang model.

:func:`solve_milp` is the counterpart of RAVEN's ``optimizeProb``: the caller states the model and
solver-neutral :class:`MilpSettings`, and the function applies them with the backend of the model's
solver and returns a :class:`MilpResult`. A function that builds a MILP needs no check of the solver
that solves it.

The backends are:

* ``"gurobi"`` for models on the gurobi interface. Every setting is applied.
* ``"highs"`` for every other model, and for any model when it is named with ``backend="highs"``.
  HiGHS is the default solver when Gurobi is not set. The backend reads the model into arrays and
  solves them with ``highspy``. Every setting is applied.
* ``"glpk"`` for a model when it is named with ``backend="glpk"``; the model must be on the glpk or
  glpk_exact interface. ``time_limit`` and ``presolve`` are applied.

A setting that the backend does not apply is listed in :attr:`MilpResult.ignored`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import highspy
import numpy as np

#: Result statuses. ``"time_limit"`` can come with or without a solution.
STATUSES = ("optimal", "feasible", "time_limit", "infeasible", "unbounded", "error")


@dataclass(frozen=True)
class MilpSettings:
    """Solver-neutral settings of a MILP solve. ``None`` leaves the solver default.

    Parameters
    ----------
    time_limit : float, optional
        Wall-clock limit in seconds.
    mip_gap : float, optional
        Relative MIP gap at which the solve stops.
    mip_gap_abs : float, optional
        Absolute MIP gap at which the solve stops.
    threads : int, optional
        Number of threads.
    seed : int, optional
        Random seed of the solver.
    feasibility_tol : float, optional
        Primal feasibility tolerance.
    optimality_tol : float, optional
        Dual feasibility (optimality) tolerance.
    int_feasibility_tol : float, optional
        Distance from an integer at which a value counts as integer.
    presolve : int, optional
        Presolve level; 0 switches presolve off and a positive value switches it on (Gurobi
        distinguishes the levels, the other backends do not).
    """

    time_limit: float | None = None
    mip_gap: float | None = None
    mip_gap_abs: float | None = None
    threads: int | None = None
    seed: int | None = None
    feasibility_tol: float | None = None
    optimality_tol: float | None = None
    int_feasibility_tol: float | None = None
    presolve: int | None = None

    def given(self) -> tuple[str, ...]:
        """Names of the settings that are not ``None``."""
        return tuple(k for k, v in self.__dict__.items() if v is not None)


@dataclass(frozen=True)
class MilpResult:
    """Result of :func:`solve_milp`.

    Attributes
    ----------
    status : str
        One of :data:`STATUSES`.
    objective : float or None
        Objective value of the solution, including the constant of the objective; ``None`` without
        a solution.
    values : dict
        Value of every variable by name; empty without a solution.
    mip_gap : float or None
        Relative MIP gap at the end of the solve, when the solver reports one.
    backend : str
        The backend that solved the model.
    ignored : tuple of str
        Names of the settings that were given and that the backend does not apply.
    """

    status: str
    objective: float | None
    values: dict[str, float]
    mip_gap: float | None
    backend: str
    ignored: tuple[str, ...] = ()

    @property
    def has_solution(self) -> bool:
        """Whether the result holds variable values."""
        return bool(self.values)


_OPTLANG_STATUS = {
    "optimal": "optimal",
    "feasible": "feasible",
    "suboptimal": "feasible",
    "time_limit": "time_limit",
    "infeasible": "infeasible",
    "unbounded": "unbounded",
}


def _from_optlang(model, backend: str, ignored: tuple[str, ...], has_solution: bool,
                  mip_gap: float | None) -> MilpResult:
    status = _OPTLANG_STATUS.get(model.status, "error")
    if status in ("optimal", "feasible", "time_limit") and has_solution:
        values = {name: float(v) for name, v in model.primal_values.items()}
        objective = float(model.objective.value)
    else:
        values, objective = {}, None
        if status in ("optimal", "feasible"):
            status = "error"
    return MilpResult(status, objective, values, mip_gap, backend, ignored)


def _solve_gurobi(model, s: MilpSettings) -> MilpResult:
    params = model.problem.Params
    for value, name in (
        (s.threads, "Threads"), (s.presolve, "Presolve"), (s.feasibility_tol, "FeasibilityTol"),
        (s.optimality_tol, "OptimalityTol"), (s.int_feasibility_tol, "IntFeasTol"),
        (s.seed, "Seed"), (s.mip_gap, "MIPGap"), (s.mip_gap_abs, "MIPGapAbs"),
        (s.time_limit, "TimeLimit"),
    ):
        if value is not None:
            setattr(params, name, value)
    model.optimize()
    problem = model.problem
    has_solution = problem.SolCount > 0
    gap = float(problem.MIPGap) if has_solution and problem.IsMIP else None
    return _from_optlang(model, "gurobi", (), has_solution, gap)


def _solve_glpk(model, s: MilpSettings) -> MilpResult:
    if s.time_limit is not None:
        model.configuration.timeout = max(1, int(s.time_limit))
    if s.presolve is not None:
        model.configuration.presolve = bool(s.presolve)
    applied = {"time_limit", "presolve"}
    model.optimize()
    # optlang reads a primal value only when the problem holds a solution
    has_solution = model.status in ("optimal", "feasible", "suboptimal", "time_limit") and (
        model.objective.value is not None)
    ignored = tuple(k for k in s.given() if k not in applied)
    return _from_optlang(model, "glpk", ignored, has_solution, None)


def _linear_terms(expression, index: dict[str, int]) -> tuple[list[int], list[float], float]:
    """Column indices, coefficients and constant of a linear optlang expression."""
    cols: list[int] = []
    vals: list[float] = []
    constant = 0.0
    for key, coefficient in expression.as_coefficients_dict().items():
        name = getattr(key, "name", None)
        if name in index:
            cols.append(index[name])
            vals.append(float(coefficient))
        elif key == 1:
            constant += float(coefficient)
        else:
            raise ValueError(f"the expression has the nonlinear term {key}")
    return cols, vals, constant


def _bound(value: float | None, default: float) -> float:
    return default if value is None else float(value)


def _solve_highs(model, s: MilpSettings) -> MilpResult:
    variables = list(model.variables)
    index = {v.name: i for i, v in enumerate(variables)}
    n = len(variables)
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.col_lower_ = np.array([_bound(v.lb, -inf) for v in variables])
    lp.col_upper_ = np.array([_bound(v.ub, inf) for v in variables])
    integer = np.array([v.type != "continuous" for v in variables])

    cols, vals, offset = _linear_terms(model.objective.expression, index)
    cost = np.zeros(n)
    cost[cols] = vals
    lp.col_cost_ = cost
    lp.offset_ = offset
    lp.sense_ = (highspy.ObjSense.kMaximize if model.objective.direction == "max"
                 else highspy.ObjSense.kMinimize)

    start = [0]
    indices: list[int] = []
    data: list[float] = []
    row_lower: list[float] = []
    row_upper: list[float] = []
    for constraint in model.constraints:
        c_cols, c_vals, shift = _linear_terms(constraint.expression, index)
        indices.extend(c_cols)
        data.extend(c_vals)
        start.append(len(indices))
        row_lower.append(_bound(constraint.lb, -inf) - shift)
        row_upper.append(_bound(constraint.ub, inf) - shift)
    lp.num_row_ = len(row_lower)
    lp.row_lower_ = np.array(row_lower)
    lp.row_upper_ = np.array(row_upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(data)
    if integer.any():
        lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous
                           for i in integer]

    if s.threads is not None:
        # HiGHS shares one thread scheduler per process; a new thread count needs a new scheduler
        highspy.Highs.resetGlobalScheduler(True)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    for value, name, kind in (
        (s.time_limit, "time_limit", float), (s.mip_gap, "mip_rel_gap", float),
        (s.mip_gap_abs, "mip_abs_gap", float), (s.threads, "threads", int),
        (s.seed, "random_seed", int), (s.feasibility_tol, "primal_feasibility_tolerance", float),
        (s.optimality_tol, "dual_feasibility_tolerance", float),
        (s.int_feasibility_tol, "mip_feasibility_tolerance", float),
    ):
        if value is not None and h.setOptionValue(name, kind(value)) != highspy.HighsStatus.kOk:
            raise ValueError(f"HiGHS does not accept {name} = {value}")
    if s.presolve is not None:
        h.setOptionValue("presolve", "on" if s.presolve else "off")
    h.passModel(lp)
    h.run()

    ms = h.getModelStatus()
    if ms == highspy.HighsModelStatus.kModelEmpty:
        # a model without variables or rows: its objective is the constant
        return MilpResult("optimal", offset, {}, None, "highs")
    status = {
        highspy.HighsModelStatus.kOptimal: "optimal",
        highspy.HighsModelStatus.kInfeasible: "infeasible",
        highspy.HighsModelStatus.kUnbounded: "unbounded",
        highspy.HighsModelStatus.kUnboundedOrInfeasible: "infeasible",
        highspy.HighsModelStatus.kTimeLimit: "time_limit",
    }.get(ms, "error")
    info = h.getInfo()
    has_solution = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    if not has_solution:
        return MilpResult(status, None, {}, None, "highs")
    x = h.getSolution().col_value
    values = {v.name: float(x[i]) for i, v in enumerate(variables)}
    gap = float(info.mip_gap) if integer.any() and np.isfinite(info.mip_gap) else None
    return MilpResult(status, float(info.objective_function_value), values, gap, "highs")


_BACKENDS: dict[str, Callable[..., MilpResult]] = {
    "gurobi": _solve_gurobi,
    "glpk": _solve_glpk,
    "highs": _solve_highs,
}
def default_backend(model) -> str:
    """Name of the backend that solves ``model``: ``"gurobi"`` for a model on the gurobi interface,
    ``"highs"`` for every other model.

    HiGHS is the default solver when Gurobi is not set. A model on the glpk interface is solved with
    HiGHS too; pass ``backend="glpk"`` to solve it with GLPK.
    """
    interface = type(model).__module__.rsplit(".", 1)[-1]
    return "gurobi" if interface == "gurobi_interface" else "highs"


def solve_milp(model, settings: MilpSettings | None = None, *,
               backend: str | None = None) -> MilpResult:
    """Solve the LP or MILP of an optlang model.

    The model is solved in place by the gurobi and glpk backends, as ``model.optimize()`` does. The
    highs backend leaves the model unchanged.

    Parameters
    ----------
    model : optlang.interface.Model
        The model, for example ``cobra_model.solver`` or an ``optlang`` model built by hand.
    settings : MilpSettings, optional
        Solver-neutral settings; the solver defaults when omitted.
    backend : {"gurobi", "glpk", "highs"}, optional
        The backend. The default is gurobi for a model on the gurobi interface and highs for every
        other model, see :func:`default_backend`.

    Returns
    -------
    MilpResult
        Status, objective, variable values, gap and the settings that were not applied.

    Raises
    ------
    ValueError
        If the backend is unknown.
    """
    name = default_backend(model) if backend is None else backend
    if name not in _BACKENDS:
        raise ValueError(f"unknown MILP backend {name!r}; use one of {sorted(_BACKENDS)}")
    return _BACKENDS[name](model, settings or MilpSettings())


__all__ = ["STATUSES", "MilpResult", "MilpSettings", "default_backend", "solve_milp"]
