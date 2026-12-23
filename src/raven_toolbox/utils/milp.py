"""Solver-neutral solve of an LP or MILP held by an optlang model.

:func:`solve_milp` is the counterpart of RAVEN's ``optimizeProb``: the caller states the model and
solver-neutral :class:`MilpSettings`, and the function applies them with the backend of the model's
solver and returns a :class:`MilpResult`. A function that builds a MILP needs no check of the solver
that solves it.

The backends are:

* ``"gurobi"``, the default for a model on the gurobi interface. Every setting is applied.
* ``"highs"``, the default for every other model. It solves on the interface of
  :mod:`raven_toolbox.utils.highs_interface`, with ``highspy``. Every setting is applied.
* ``"glpk"``, which is used when it is named with ``backend="glpk"``. ``time_limit`` and
  ``presolve`` are applied.

A backend solves a copy of a model that is on the interface of another solver. A setting that the backend does not apply is listed in :attr:`MilpResult.ignored`. The settings of
the model are restored after the solve.

A function that builds a MILP on a ``cobra.Model`` starts with :func:`integer_model`, because some
interfaces have no integer variables, adds the on and off variables of the reactions with
:func:`add_indicators`, and solves with :data:`RAVEN_MILP_SETTINGS`.
"""
from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

import cobra
from optlang.interface import Variable

from raven_toolbox.utils import highs_interface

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


#: The settings that RAVEN's ``optimizeProb`` gives every MILP.
RAVEN_MILP_SETTINGS = MilpSettings(
    time_limit=1000, mip_gap=1e-12, threads=1, seed=1, feasibility_tol=1e-8, optimality_tol=1e-9,
    int_feasibility_tol=1e-9, presolve=2,
)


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
    "infeasible_or_unbounded": "infeasible",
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


@contextmanager
def _applied(target, values: dict[str, object]) -> Iterator[None]:
    """Set the attributes in ``values`` that are not ``None`` and restore them afterwards."""
    given = {name: value for name, value in values.items() if value is not None}
    before = {name: getattr(target, name) for name in given}
    try:
        for name, value in given.items():
            setattr(target, name, value)
        yield
    finally:
        for name, value in before.items():
            setattr(target, name, value)


_INTERFACES = {
    "gurobi": "optlang.gurobi_interface",
    "glpk": "optlang.glpk_interface",
    "highs": "raven_toolbox.utils.highs_interface",
}


def backend_interface(backend: str) -> ModuleType:
    """The optlang interface on which ``backend`` solves a model.

    Raises
    ------
    ValueError
        If the backend is unknown.
    ImportError
        If the solver is not installed.
    """
    if backend not in _INTERFACES:
        raise ValueError(f"unknown MILP backend {backend!r}; use one of {sorted(_INTERFACES)}")
    return importlib.import_module(_INTERFACES[backend])


def _solve_gurobi(model, s: MilpSettings) -> MilpResult:
    with _applied(model.problem.Params, {
        "Threads": s.threads, "Presolve": s.presolve, "FeasibilityTol": s.feasibility_tol,
        "OptimalityTol": s.optimality_tol, "IntFeasTol": s.int_feasibility_tol, "Seed": s.seed,
        "MIPGap": s.mip_gap, "MIPGapAbs": s.mip_gap_abs, "TimeLimit": s.time_limit,
    }):
        model.optimize()
        problem = model.problem
        has_solution = problem.SolCount > 0
        gap = float(problem.MIPGap) if has_solution and problem.IsMIP else None
        return _from_optlang(model, "gurobi", (), has_solution, gap)


def _solve_glpk(model, s: MilpSettings) -> MilpResult:
    timeout = None if s.time_limit is None else max(1, int(s.time_limit))
    presolve = None if s.presolve is None else bool(s.presolve)
    ignored = tuple(k for k in s.given() if k not in ("time_limit", "presolve"))
    with _applied(model.configuration, {"timeout": timeout, "presolve": presolve}):
        model.optimize()
        return _from_optlang(model, "glpk", ignored, _glpk_has_solution(model.problem), None)


def _glpk_has_solution(problem) -> bool:
    """Whether GLPK holds a solution; optlang gives values of 0 when it holds none."""
    import swiglpk

    if swiglpk.glp_get_num_int(problem):
        return swiglpk.glp_mip_status(problem) in (swiglpk.GLP_OPT, swiglpk.GLP_FEAS)
    return swiglpk.glp_get_prim_stat(problem) == swiglpk.GLP_FEAS


_HIGHS_OPTIONS = (
    ("time_limit", "time_limit", float), ("mip_gap", "mip_rel_gap", float),
    ("mip_gap_abs", "mip_abs_gap", float), ("threads", "threads", int),
    ("seed", "random_seed", int), ("feasibility_tol", "primal_feasibility_tolerance", float),
    ("optimality_tol", "dual_feasibility_tolerance", float),
    ("int_feasibility_tol", "mip_feasibility_tolerance", float),
)


def _solve_highs(model, s: MilpSettings) -> MilpResult:
    problem = model.problem
    given = {option: kind(value) for field, option, kind in _HIGHS_OPTIONS
             if (value := getattr(s, field)) is not None}
    before = {option: problem.highs.getOptionValue(option)[1] for option in given}
    presolve = None if s.presolve is None else bool(s.presolve)
    try:
        for option, value in given.items():
            problem.set_option(option, value)
        with _applied(model.configuration, {"presolve": presolve}):
            model.optimize()
            value = model.objective.value
            has_solution = value is not None and math.isfinite(value)
            gap = problem.mip_gap() if has_solution else None
            return _from_optlang(model, "highs", (), has_solution, gap)
    finally:
        for option, value in before.items():
            problem.set_option(option, value)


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

    The model is solved in place, as ``model.optimize()`` does, when it is on the interface of the
    backend. Otherwise a copy on that interface is solved and the model is left unchanged.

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
    interface = backend_interface(name)
    if not isinstance(model, interface.Model):
        model = interface.Model.clone(model)
    return _BACKENDS[name](model, settings or MilpSettings())


def integer_model(model: cobra.Model) -> cobra.Model:
    """``model`` when it is on the gurobi or highs interface, otherwise a copy on the highs interface.

    A MILP is built on the result, so that :func:`solve_milp` solves it in place and the interface has
    integer variables, which the scipy interface has not.
    """
    if default_backend(model.solver) == "gurobi" or isinstance(model.solver, highs_interface.Model):
        return model
    copy = model.copy()
    copy.solver = highs_interface
    return copy


def add_indicators(model: cobra.Model, reactions: Iterable[str], *, prefix: str,
                   big_m: float = 1000.0, optional: bool = True) -> dict[str, Variable]:
    """Add a binary variable per reaction that is 1 when the reaction can carry flux.

    A flux ``v`` with the bounds ``lb`` and ``ub`` is confined to ``lb * y <= v <= ub * y``, with
    ``big_m`` in place of an infinite bound.

    Parameters
    ----------
    model : cobra.Model
        The model, on an interface with integer variables. It is changed in place.
    reactions : Iterable[str]
        Ids of the reactions that get a variable.
    prefix : str
        Start of the names of the variables and constraints.
    big_m : float
        Replaces an infinite bound.
    optional : bool
        With ``True``, bounds that force a flux apply only when the reaction is on. With ``False``
        they always apply, so the reaction is always on.

    Returns
    -------
    dict[str, optlang.interface.Variable]
        The binary variable of each reaction id.
    """
    prob = model.problem
    indicators: dict[str, Variable] = {}
    constraints = []
    for rxn_id in reactions:
        rxn = model.reactions.get_by_id(rxn_id)
        lower, upper = (b if math.isfinite(b) else math.copysign(big_m, b) for b in rxn.bounds)
        y = prob.Variable(f"{prefix}{rxn_id}", type="binary")
        indicators[rxn_id] = y
        constraints += [
            prob.Constraint(rxn.flux_expression - upper * y, ub=0, name=f"{prefix}ub_{rxn_id}"),
            prob.Constraint(rxn.flux_expression - lower * y, lb=0, name=f"{prefix}lb_{rxn_id}"),
        ]
        if optional:
            rxn.bounds = (min(rxn.lower_bound, 0.0), max(rxn.upper_bound, 0.0))
    model.add_cons_vars([*indicators.values(), *constraints])
    return indicators


__all__ = [
    "RAVEN_MILP_SETTINGS",
    "STATUSES",
    "MilpResult",
    "MilpSettings",
    "add_indicators",
    "backend_interface",
    "default_backend",
    "integer_model",
    "solve_milp",
]
