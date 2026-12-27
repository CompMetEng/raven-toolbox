"""Copy and pickle models on optlang's Gurobi interface with any variable and constraint name.

optlang copies such a model through a file in the LP format, in which some names are keywords. A
cobra model with a reaction called ``St`` or ``Bounds`` raises an error when it is copied, and the
copy of a model with a reaction called ``end`` lacks the bounds after it. The functions here use a
file in the MPS format without names (``.rew``) and a list of the names. The file also keeps
the order of the variables and every digit of the numbers. The constant of the objective is copied
separately.

The copy also skips the expression that optlang builds for every row of the rebuilt problem.
``gurobi_interface.Constraint._get_expression`` reads the row from Gurobi whenever the expression
is used, so the constraints are built empty and the expressions follow from the solver when
something asks for them. On a model with 8210 variables and 2749 constraints this is the
difference between 2.4 s and 0.3 s per copy. A problem with a quadratic objective or quadratic
constraints is rebuilt by optlang itself.

:func:`register_gurobi_copy` registers them for ``copy.deepcopy`` and ``pickle``, so they apply to
``cobra.Model.copy`` and to the worker processes of cobra. optlang itself is not changed.
"""
from __future__ import annotations

import copyreg
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    import gurobipy

__all__ = ["register_gurobi_copy"]


def _variables(model: Any, problem: gurobipy.Model) -> list[Any]:
    """The variables of ``problem`` as optlang variables of ``model``."""
    from optlang.gurobi_interface import _GUROBI_VTYPE_TO_VTYPE, Variable

    columns = problem.getVars()
    names = problem.getAttr("VarName", columns)
    lower = problem.getAttr("LB", columns)
    upper = problem.getAttr("UB", columns)
    types = problem.getAttr("VType", columns)
    return [
        Variable(name, lb=lb, ub=ub, type=_GUROBI_VTYPE_TO_VTYPE[vtype], problem=model)
        for name, lb, ub, vtype in zip(names, lower, upper, types, strict=True)
    ]


def _constraints(model: Any, problem: gurobipy.Model) -> list[Any]:
    """The rows of ``problem`` as optlang constraints of ``model``, without their expression.

    The expression of each constraint is read from Gurobi when it is first used.
    """
    from optlang import symbolics
    from optlang.gurobi_interface import Constraint

    rows = problem.getConstrs()
    names = problem.getAttr("ConstrName", rows)
    senses = problem.getAttr("Sense", rows)
    sides = problem.getAttr("RHS", rows)
    bounds = {"=": lambda rhs: (rhs, rhs), ">": lambda rhs: (rhs, None), "<": lambda rhs: (None, rhs)}
    constraints = []
    for name, sense, rhs in zip(names, senses, sides, strict=True):
        if sense not in bounds:
            raise ValueError(f"{sense} is not a valid sense")
        lb, ub = bounds[sense](rhs)
        constraints.append(
            Constraint(symbolics.Zero, name=name, lb=lb, ub=ub, sloppy=True, problem=model)
        )
    return constraints


def _mapping(problem: gurobipy.Model, variables: list[Any], constraints: list[Any]) -> dict[str, set]:
    """For every variable name, the names of the constraints it appears in."""
    matrix = problem.getA().tocsc()
    names = [constraint.name for constraint in constraints]
    return {
        variable.name: {names[row] for row in matrix.indices[matrix.indptr[column]:matrix.indptr[column + 1]]}
        for column, variable in enumerate(variables)
    }


def _objective(model: Any, problem: gurobipy.Model, variables: list[Any]) -> Any:
    """The linear objective of ``problem`` as an optlang objective of ``model``."""
    from optlang import symbolics
    from optlang.gurobi_interface import Objective

    coefficients = problem.getAttr("Obj", problem.getVars())
    terms = [
        symbolics.mul((symbolics.Real(coefficient), variable))
        for coefficient, variable in zip(coefficients, variables, strict=True)
        if coefficient
    ]
    return Objective(
        symbolics.add(terms), problem=model,
        direction={1: "min", -1: "max"}[problem.getAttr("ModelSense")],
    )


def _model(problem: gurobipy.Model) -> Any:
    """An optlang model around ``problem``, with the expressions left to Gurobi."""
    from optlang import gurobi_interface, interface

    if problem.IsQP or problem.IsQCP:
        return gurobi_interface.Model(problem=problem)
    model = gurobi_interface.Model.__new__(gurobi_interface.Model)
    interface.Model.__init__(model, name=problem.getAttr("ModelName") or None)
    model.problem = problem  # in place of the empty problem that the constructor made
    variables = _variables(model, problem)
    interface.Model._add_variables(model, variables)
    constraints = _constraints(model, problem)
    interface.Model._add_constraints(model, constraints, sloppy=True)
    model._variables_to_constraints_mapping = _mapping(problem, variables, constraints)
    model._objective = _objective(model, problem, variables)
    return model


def _restore(text: str, variables: list[str], constraints: list[str], offset: float,
             configuration: dict):
    """Build the model from the result of :func:`_reduce`."""
    import gurobipy
    from optlang import gurobi_interface

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.rew"
        path.write_text(text, encoding="utf-8")
        problem = gurobipy.read(str(path))
    problem.setAttr("VarName", problem.getVars(), variables)
    problem.setAttr("ConstrName", problem.getConstrs(), constraints)
    problem.update()
    model = _model(problem)
    model._objective_offset = offset  # optlang keeps the constant of the objective outside Gurobi
    model.configuration = gurobi_interface.Configuration()
    model.configuration.problem = model
    model.configuration.__setstate__(configuration)
    return model


def _reduce(model):
    """The function and arguments that rebuild ``model``, for ``pickle`` and ``copy``."""
    model.update()
    problem = model.problem
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.rew"
        problem.write(str(path))
        text = path.read_text(encoding="utf-8")
    return _restore, (
        text,
        problem.getAttr("VarName", problem.getVars()),
        problem.getAttr("ConstrName", problem.getConstrs()),
        float(getattr(model, "_objective_offset", 0)),
        model.configuration.__getstate__(),
    )


def register_gurobi_copy() -> None:
    """Use this module to copy and pickle models on optlang's Gurobi interface.

    Does nothing when gurobipy is not installed. ``raven_toolbox`` calls this function when it is
    imported.
    """
    try:
        from optlang import gurobi_interface
    except ImportError:
        return
    copyreg.pickle(gurobi_interface.Model, _reduce)
