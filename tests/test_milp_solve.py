"""Tests of the solver-neutral MILP solve (``raven_toolbox.utils.milp``)."""
from __future__ import annotations

import importlib

import pytest
from optlang import glpk_interface, scipy_interface

from raven_toolbox.utils.milp import MilpSettings, default_backend, solve_milp


def _available(name: str) -> bool:
    try:
        importlib.import_module(f"optlang.{name}")
        return True
    except ImportError:
        return False


def _knapsack(interface, offset: float = 0.0):
    """Binary knapsack: the LP relaxation is 9.33, the integer optimum 8 (items 1 and 3)."""
    x = [interface.Variable(f"x{i}", type="binary") for i in range(3)]
    model = interface.Model()
    model.add(interface.Constraint(2 * x[0] + 3 * x[1] + x[2], ub=4, name="capacity"))
    model.objective = interface.Objective(5 * x[0] + 4 * x[1] + 3 * x[2] + offset, direction="max")
    return model


def _lp(interface):
    """max x + y s.t. x + 2y <= 4 and 3x + y <= 6, x and y >= 0 (optimum 2.8)."""
    x = interface.Variable("x", lb=0)
    y = interface.Variable("y", lb=0)
    model = interface.Model()
    model.add(interface.Constraint(x + 2 * y, ub=4, name="a"))
    model.add(interface.Constraint(3 * x + y, ub=6, name="b"))
    model.objective = interface.Objective(x + y, direction="max")
    return model


BACKEND_INTERFACES = [("highs", glpk_interface)]
if _available("gurobi_interface"):
    from optlang import gurobi_interface

    BACKEND_INTERFACES.append(("gurobi", gurobi_interface))


@pytest.mark.parametrize("backend,interface", BACKEND_INTERFACES)
def test_native_backend_solves_the_knapsack(backend, interface):
    result = solve_milp(_knapsack(interface))
    assert result.backend == backend
    assert result.status == "optimal"
    assert result.objective == pytest.approx(8.0)
    assert result.values == pytest.approx({"x0": 1.0, "x1": 0.0, "x2": 1.0})


@pytest.mark.parametrize("backend,interface", BACKEND_INTERFACES)
def test_highs_gives_the_native_solution(backend, interface):
    native = solve_milp(_knapsack(interface))
    highs = solve_milp(_knapsack(interface), backend="highs")
    assert highs.backend == "highs"
    assert highs.status == "optimal"
    assert highs.objective == pytest.approx(native.objective)
    assert highs.values == pytest.approx(native.values)
    assert highs.mip_gap is not None


def test_glpk_backend_is_used_only_when_named():
    assert default_backend(_knapsack(glpk_interface)) == "highs"
    result = solve_milp(_knapsack(glpk_interface), backend="glpk")
    assert result.backend == "glpk"
    assert result.objective == pytest.approx(8.0)


def test_milp_is_solved_without_gurobi_by_default():
    # a model on the default interface of cobra needs no solver choice
    result = solve_milp(_knapsack(glpk_interface))
    assert result.backend == "highs" and result.status == "optimal"


@pytest.mark.parametrize("backend,interface", BACKEND_INTERFACES)
def test_objective_constant_is_included(backend, interface):
    for name in (None, "highs"):
        result = solve_milp(_knapsack(interface, offset=10.0), backend=name)
        assert result.objective == pytest.approx(18.0)


def test_highs_leaves_the_model_unchanged():
    model = _knapsack(glpk_interface)
    status = model.status
    solve_milp(model, backend="highs")
    assert model.status == status
    assert len(model.variables) == 3 and len(model.constraints) == 1


def test_scipy_interface_solves_an_lp_with_highs_by_default():
    model = _lp(scipy_interface)
    assert default_backend(model) == "highs"
    result = solve_milp(model)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(2.8)


def test_integer_variables_are_solved_on_a_model_the_scipy_interface_rejects():
    # scipy_interface.Variable raises for type "integer"; the model of another interface works
    with pytest.raises(ValueError):
        scipy_interface.Variable("x", type="integer")
    assert solve_milp(_knapsack(glpk_interface), backend="highs").objective == pytest.approx(8.0)


@pytest.mark.parametrize("backend", ["glpk", "highs"])
def test_infeasible_model(backend):
    x = glpk_interface.Variable("x", type="binary")
    model = glpk_interface.Model()
    model.add(glpk_interface.Constraint(x, lb=2, name="impossible"))
    model.objective = glpk_interface.Objective(x, direction="max")
    result = solve_milp(model, backend=backend)
    assert result.status == "infeasible"
    assert result.objective is None and not result.has_solution


def test_ignored_settings_are_named():
    settings = MilpSettings(time_limit=60, mip_gap=1e-4, threads=2, seed=1, feasibility_tol=1e-9)
    highs = solve_milp(_knapsack(glpk_interface), settings)
    assert highs.ignored == ()
    glpk = solve_milp(_knapsack(glpk_interface), settings, backend="glpk")
    assert glpk.ignored == ("mip_gap", "threads", "seed", "feasibility_tol")
    assert highs.status == glpk.status == "optimal"


def test_given_lists_the_settings_that_are_set():
    assert MilpSettings().given() == ()
    assert MilpSettings(seed=3, presolve=0).given() == ("seed", "presolve")


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="unknown MILP backend"):
        solve_milp(_knapsack(glpk_interface), backend="cplex")


def test_interface_without_backend_is_solved_with_highs():
    class Model:
        pass

    Model.__module__ = "optlang.coinor_cbc_interface"
    assert default_backend(Model()) == "highs"
