"""Copies of models on optlang's Gurobi interface (raven_toolbox.utils.gurobi_copy)."""
import copy
import pickle

import cobra
import pytest

import raven_toolbox  # noqa: F401  (registers the copy functions)

gurobipy = pytest.importorskip("gurobipy")
try:
    gurobipy.Model()
except gurobipy.GurobiError:
    pytest.skip("no Gurobi licence", allow_module_level=True)

COPIES = {
    "copy": lambda model: model.copy(),
    "deepcopy": copy.deepcopy,
    "pickle": lambda model: pickle.loads(pickle.dumps(model)),
}


def _model(rid="R", mid="A_c"):
    """An uptake of at most 10, and ``rid`` that uses the metabolite ``mid``."""
    model = cobra.Model("toy")
    model.solver = "gurobi"
    metabolite = cobra.Metabolite(mid, compartment="c")
    uptake = cobra.Reaction("uptake", lower_bound=0, upper_bound=10)
    uptake.add_metabolites({metabolite: 1})
    use = cobra.Reaction(rid, lower_bound=0, upper_bound=1000)
    use.add_metabolites({metabolite: -1})
    model.add_reactions([use, uptake])
    model.objective = rid
    return model


@pytest.mark.parametrize("make", COPIES.values(), ids=COPIES)
@pytest.mark.parametrize("name", ["St", "Bounds", "end", "free", "inf", "bin", "2,4-D", "R"])
def test_a_copy_has_the_optimum_of_the_model(make, name):
    for model in (_model(rid=name), _model(mid=name)):
        twin = make(model)
        assert twin.slim_optimize() == pytest.approx(10)
        assert twin.variables.keys() == model.variables.keys()
        assert twin.constraints.keys() == model.constraints.keys()
        twin.reactions.uptake.upper_bound = 3
        assert twin.slim_optimize() == pytest.approx(3)
        assert model.slim_optimize() == pytest.approx(10)


def test_a_copy_keeps_numbers_types_direction_and_settings():
    model = _model()
    third = 1 / 3
    model.reactions.uptake.bounds = (-third, float("inf"))
    problem = model.problem
    switch = problem.Variable("switch", type="binary")
    x = model.reactions.R.forward_variable
    model.add_cons_vars([switch, problem.Constraint(x - 123456.789012345 * switch, ub=0, name="link"),
                         problem.Constraint(x, lb=third, ub=20, name="range")])
    model.objective = problem.Objective(third * x + 7.25, direction="min")
    model.tolerance = 1e-9
    model.solver.configuration.timeout = 17
    twin = model.copy()
    assert twin.reactions.uptake.bounds == (-third, float("inf"))
    assert twin.variables["switch"].type == "binary"
    link = twin.constraints["link"].get_linear_coefficients([twin.variables["switch"]])
    assert list(link.values()) == [-123456.789012345]
    assert twin.objective.direction == "min"
    assert twin.slim_optimize() == pytest.approx(model.slim_optimize()) == pytest.approx(7.25 + third**2)
    assert twin.solver.configuration.tolerances.feasibility == 1e-9
    assert twin.solver.configuration.timeout == 17


def test_a_copy_keeps_the_expression_of_every_constraint():
    model = _model()
    twin = model.copy()
    for name, constraint in model.constraints.items():
        assert str(twin.constraints[name].expression) == str(constraint.expression)


def test_a_copy_records_which_constraints_a_variable_is_in():
    twin = _model().copy()
    expected = {variable.name: set() for variable in twin.variables}
    for constraint in twin.constraints:
        for variable in constraint.variables:
            expected[variable.name].add(constraint.name)
    assert twin.solver._variables_to_constraints_mapping == expected


def test_a_reaction_can_be_removed_from_a_copy():
    model = _model()
    twin = model.copy()
    twin.remove_reactions([twin.reactions.R], remove_orphans=True)
    assert twin.slim_optimize() == pytest.approx(0)
    assert model.slim_optimize() == pytest.approx(10)


def test_a_copy_of_a_model_without_constraints_keeps_its_variables():
    model = cobra.Model("empty")
    model.solver = "gurobi"
    model.solver.add(model.problem.Variable("x", lb=0, ub=4))
    model.objective = model.problem.Objective(model.variables.x, direction="max")
    twin = model.copy()
    assert twin.slim_optimize() == pytest.approx(4)
    assert twin.variables.keys() == ["x"]


def test_a_copy_keeps_a_quadratic_objective():
    model = _model()
    x = model.reactions.R.flux_expression
    model.objective = model.problem.Objective((x - 4) ** 2, direction="min", sloppy=False)
    twin = model.copy()
    twin.slim_optimize()
    assert twin.reactions.R.flux == pytest.approx(4, abs=1e-3)


def test_flux_variability_with_worker_processes():
    from cobra.flux_analysis import flux_variability_analysis

    ranges = flux_variability_analysis(_model(rid="St"), processes=2)
    assert ranges.loc["St", "maximum"] == pytest.approx(10)
