import math

import cobra
import pytest

from raven_toolbox.utils.solver import (
    RAVEN_TOLERANCE,
    replace_infinite_bounds,
    set_raven_tolerance,
)


def test_set_raven_tolerance_changes_the_model_in_place():
    model = cobra.Model("m")
    assert set_raven_tolerance(model) is model
    assert model.tolerance == RAVEN_TOLERANCE == 1e-9


def test_set_raven_tolerance_takes_a_value():
    model = set_raven_tolerance(cobra.Model("m"), 1e-7)
    assert model.tolerance == 1e-7


def test_glpk_reports_a_small_violation_as_infeasible():
    """The presolver of GLPK accepts a violation of up to 1e-3 at a tolerance of 1e-9."""
    model = cobra.Model("m")
    model.solver = "glpk"
    model.solver.configuration.presolve = "auto"  # the default of optlang for GLPK
    x, y = (model.problem.Variable(name, lb=0, ub=1) for name in "xy")
    model.add_cons_vars([x, y, model.problem.Constraint(x + y, lb=2.0001, ub=5),
                         model.problem.Constraint(x - y, lb=0, ub=0)])
    set_raven_tolerance(model)
    model.slim_optimize()
    assert model.solver.status == "infeasible"


@pytest.mark.parametrize("bounds, expected", [
    ((-math.inf, math.inf), (-10000, 10000)),
    ((-50000, math.inf), (-50000, 10000)),
    ((20000, math.inf), (20000, 20000)),
    ((-math.inf, -20000), (-20000, -20000)),
    ((-50000, 50000), (-50000, 50000)),
])
def test_replace_infinite_bounds_keeps_finite_bounds(bounds, expected):
    model = cobra.Model("m")
    model.add_reactions([cobra.Reaction("r", lower_bound=bounds[0], upper_bound=bounds[1])])
    replace_infinite_bounds(model)
    assert model.reactions.r.bounds == expected
