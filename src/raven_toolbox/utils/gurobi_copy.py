"""Copy and pickle models on optlang's Gurobi interface with any variable and constraint name.

optlang copies such a model through a file in the LP format, in which some names are keywords. A
cobra model with a reaction called ``St`` or ``Bounds`` raises an error when it is copied, and the
copy of a model with a reaction called ``end`` lacks the bounds after it. The functions here use a
file in the MPS format without names (``.rew``) and a list of the names. The file also keeps
the order of the variables and every digit of the numbers. The constant of the objective is copied
separately.

:func:`register_gurobi_copy` registers them for ``copy.deepcopy`` and ``pickle``, so they apply to
``cobra.Model.copy`` and to the worker processes of cobra. optlang itself is not changed.
"""
from __future__ import annotations

import copyreg
import tempfile
from pathlib import Path

__all__ = ["register_gurobi_copy"]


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
    model = gurobi_interface.Model(problem=problem)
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
