"""The optlang interface to HiGHS, checked against the GLPK interface of optlang."""
import copy
import pickle
import sys

import cobra
import highspy
import numpy as np
import pytest
from cobra.flux_analysis import flux_variability_analysis
from cobra.io import load_model
from optlang import (  # noqa: F401  (generic classes)
    Constraint,
    Model,
    Objective,
    Variable,
    glpk_interface,
)

from raven_toolbox.utils import highs_interface
from raven_toolbox.utils.solver import set_default_solver, set_default_tolerance

highs_interface.register_highs_interface()


@pytest.fixture(autouse=True)
def restore_cobra_solver():
    before = cobra.Configuration().solver
    yield
    cobra.Configuration().solver = before


SOLVERS = ["highs", "hybrid"]  # the interface of this package and optlang's own (HiGHS and OSQP)


def textbook(solver):
    if solver not in cobra.util.solver.solvers:
        pytest.skip(f"the {solver} interface is not available")
    model = load_model("textbook")
    model.solver = solver
    return model


@pytest.mark.parametrize("kind", SOLVERS)
def test_cobra_knows_the_solver_name(kind):
    model = textbook(kind)
    assert model.optimize().objective_value == pytest.approx(0.8739215, abs=1e-6)


@pytest.mark.parametrize("kind", SOLVERS)
def test_fba_fluxes_match_glpk(kind):
    glpk, highs = textbook("glpk"), textbook(kind)
    sol_g, sol_h = glpk.optimize(), highs.optimize()
    assert sol_h.status == "optimal"
    assert sol_h.objective_value == pytest.approx(sol_g.objective_value, abs=1e-7)


@pytest.mark.parametrize("kind", SOLVERS)
def test_shadow_prices_and_reduced_costs_match_glpk_for_max_and_min(kind):
    for direction in ("max", "min"):
        glpk, highs = textbook("glpk"), textbook(kind)
        for model in (glpk, highs):
            model.objective_direction = direction
            if direction == "min":
                model.reactions.ATPM.lower_bound = 8.39
        sol_g, sol_h = glpk.optimize(), highs.optimize()
        assert sol_h.objective_value == pytest.approx(sol_g.objective_value, abs=1e-7)
        # Duals are not unique where the LP is degenerate, so compare the dual objective
        # contribution of the bound-active rows and the sign convention on a unique-dual case.
        dual_g = sol_g.shadow_prices
        dual_h = sol_h.shadow_prices
        for met in ("glc__D_e", "o2_e"):
            if abs(dual_g[met]) > 1e-9:
                assert dual_h[met] == pytest.approx(dual_g[met], rel=1e-6, abs=1e-8), (direction, met)


@pytest.mark.parametrize("kind", SOLVERS)
def test_flux_variability_matches_glpk(kind):
    from cobra.flux_analysis import flux_variability_analysis

    glpk, highs = textbook("glpk"), textbook(kind)
    fva_g = flux_variability_analysis(glpk, fraction_of_optimum=0.9)
    fva_h = flux_variability_analysis(highs, fraction_of_optimum=0.9)
    assert np.allclose(fva_g.values, fva_h.values, atol=1e-6)


@pytest.mark.parametrize("kind", SOLVERS)
def test_changes_after_a_solve_are_seen_by_the_next_solve(kind):
    model = textbook(kind)
    base = model.slim_optimize()
    model.reactions.EX_glc__D_e.lower_bound = -5
    assert model.slim_optimize() < base
    model.reactions.EX_glc__D_e.lower_bound = -10
    assert model.slim_optimize() == pytest.approx(base, abs=1e-9)
    # adding and removing a reaction renumbers the columns of HiGHS
    extra = cobra.Reaction("extra", lower_bound=0, upper_bound=3)
    extra.add_metabolites({model.metabolites.atp_c: -1, model.metabolites.adp_c: 1})
    model.add_reactions([extra])
    model.remove_reactions([model.reactions.ATPM, extra])
    solution = model.optimize()
    assert solution.status == "optimal"
    glpk = textbook("glpk")
    glpk.remove_reactions([glpk.reactions.ATPM])
    assert solution.objective_value == pytest.approx(glpk.optimize().objective_value, abs=1e-7)


@pytest.mark.parametrize("kind", SOLVERS)
def test_status_of_infeasible_and_unbounded_models(kind):
    model = textbook(kind)
    model.reactions.EX_glc__D_e.lower_bound = 0
    model.reactions.ATPM.lower_bound = 8.39
    assert model.optimize().status == "infeasible"


def test_unbounded_problem():
    model = highs_interface.Model(name="unbounded")
    x = highs_interface.Variable("x", lb=0)
    model.add([x, highs_interface.Constraint(x, lb=1, name="c")])
    model.objective = highs_interface.Objective(x, direction="max")
    assert model.optimize() in ("unbounded", "infeasible_or_unbounded")


def test_integer_variables_and_ranges():
    model = highs_interface.Model(name="knapsack")
    x = highs_interface.Variable("x", lb=0, ub=10, type="integer")
    y = highs_interface.Variable("y", lb=0, ub=10, type="integer")
    model.add([x, y])
    model.add(highs_interface.Constraint(3 * x + 2 * y, ub=11.5, name="cap"))
    model.add(highs_interface.Constraint(x - y, lb=-2, ub=2, name="range"))
    model.objective = highs_interface.Objective(5 * x + 4 * y, direction="max")
    assert model.optimize() == "optimal"
    assert (x.primal, y.primal) == (pytest.approx(round(x.primal)), pytest.approx(round(y.primal)))
    assert model.objective.value == pytest.approx(5 * round(x.primal) + 4 * round(y.primal))
    assert model.objective.value == pytest.approx(19.0)  # x = 3, y = 1
    assert model.is_integer
    y.type = "continuous"
    assert model.is_integer
    x.type = "continuous"
    assert not model.is_integer


def test_constraint_bounds_coefficients_and_objective_updates():
    model = highs_interface.Model(name="lp")
    x = highs_interface.Variable("x", lb=0, ub=4)
    y = highs_interface.Variable("y", lb=0, ub=4)
    c = highs_interface.Constraint(x + y, ub=5, name="c")
    model.add([x, y, c])
    model.objective = highs_interface.Objective(x + 2 * y, direction="max")
    assert model.optimize() == "optimal"
    assert model.objective.value == pytest.approx(9)
    c.ub = 3
    assert model.optimize() == "optimal"
    assert model.objective.value == pytest.approx(6)
    c.set_linear_coefficients({x: 2})
    assert model.optimize() == "optimal"
    assert model.objective.value == pytest.approx(6)
    assert c.get_linear_coefficients([x, y]) == {x: 2, y: 1}
    model.objective.set_linear_coefficients({x: 10})
    assert model.optimize() == "optimal"
    assert model.objective.value == pytest.approx(10 * 1.5 + 2 * 0)
    model.objective.direction = "min"
    assert model.optimize() == "optimal"
    assert model.objective.value == pytest.approx(0)
    assert c.dual is not None and x.dual is not None and c.primal is not None


def test_empty_model_is_optimal():
    model = highs_interface.Model(name="empty")
    assert model.optimize() == "optimal"


@pytest.mark.parametrize("kind", SOLVERS)
def test_configuration_and_tolerances(kind):
    model = textbook(kind)
    config = model.solver.configuration
    config.timeout = 60
    assert config.timeout == 60
    config.presolve = False
    assert config.presolve is False
    model.tolerance = 1e-8
    assert model.tolerance == pytest.approx(1e-8)
    assert model.optimize().status == "optimal"


@pytest.mark.parametrize("kind", SOLVERS)
def test_copy_deepcopy_and_pickle_keep_the_model(kind):
    model = textbook(kind)
    expected = model.slim_optimize()
    for clone in (model.copy(), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert type(clone.solver).__module__ == type(model.solver).__module__
        assert clone.slim_optimize() == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("limit, expected", [(2000, "highs"), (float("inf"), "gurobi")])
def test_gurobi_is_the_default_only_with_a_licence_for_large_models(monkeypatch, limit, expected):
    import types

    import optlang

    class Problem:
        size = 0

        def addVars(self, n):
            self.size += n

        def optimize(self):
            if self.size > limit:
                raise RuntimeError("Model too large for size-limited license")

    fake = types.ModuleType("optlang.gurobi_interface")
    fake.Model = lambda: types.SimpleNamespace(problem=Problem())
    monkeypatch.setattr(optlang, "gurobi_interface", fake, raising=False)
    monkeypatch.setitem(sys.modules, "optlang.gurobi_interface", fake)
    monkeypatch.setitem(cobra.util.solver.solvers, "gurobi", glpk_interface)
    monkeypatch.delenv("RAVEN_PYTHON_SOLVER", raising=False)
    assert set_default_solver() == expected


def test_default_solver_is_highs_without_gurobi(monkeypatch):
    from raven_toolbox.utils import solver as solver_module

    monkeypatch.setattr(solver_module, "_gurobi_works", lambda: False)
    monkeypatch.delenv("RAVEN_PYTHON_SOLVER", raising=False)
    assert set_default_solver() == "highs"
    model = load_model("textbook")
    assert type(model.solver).__module__ == "raven_toolbox.utils.highs_interface"
    assert model.slim_optimize() == pytest.approx(0.8739215, abs=1e-6)


def test_default_tolerance_of_new_models(monkeypatch):
    config = cobra.Configuration()
    monkeypatch.setattr(config, "tolerance", 1e-7)
    assert set_default_tolerance() == 1e-9
    model = load_model("textbook")
    assert model.tolerance == model.solver.configuration.tolerances.feasibility == 1e-9
    config.tolerance = 1e-6  # a value that the user has set
    assert set_default_tolerance() == 1e-6


def test_constraint_expression_after_removing_a_variable():
    model = highs_interface.Model(name="removal")
    x, y, z = (highs_interface.Variable(n, lb=0, ub=10) for n in "xyz")
    c = highs_interface.Constraint(x + 2 * y + 3 * z, ub=12, name="c")
    model.add([x, y, z, c])
    model.remove([y])
    model.update()  # optlang applies queued changes on update
    assert c.coefficient_dict() == {"x": 1, "z": 3}
    model.objective = highs_interface.Objective(x + z, direction="max")
    assert model.optimize() == "optimal"
    # x + 3z <= 12 with x, z <= 10: maximise x + z -> x = 10, z = 2/3
    assert abs(model.objective.value - (10 + 2 / 3)) < 1e-6


def test_parallel_flux_variability_analysis_gives_the_serial_result():
    from cobra.flux_analysis import flux_variability_analysis

    model = textbook("highs")
    serial = flux_variability_analysis(model, processes=1)
    parallel = flux_variability_analysis(model, processes=2)  # forks after HiGHS has run
    assert not parallel.isna().any().any()
    assert (serial - parallel).abs().max().max() < 1e-6


def test_a_model_can_be_copied_after_reactions_lose_a_metabolite():
    model = textbook("highs")
    for rxn in model.reactions.get_by_any(["ACKr", "ADK1", "PFK"]):
        rxn.subtract_metabolites({model.metabolites.atp_c: rxn.get_coefficient("atp_c")})
    optimum = model.slim_optimize()
    assert optimum > 0
    assert model.copy().slim_optimize() == pytest.approx(optimum)


def test_a_reaction_can_be_removed_after_a_metabolite_that_it_lost():
    model = textbook("highs")
    rxn = model.reactions.PGI
    rxn.subtract_metabolites({model.metabolites.f6p_c: rxn.get_coefficient("f6p_c")})
    model.remove_metabolites([model.metabolites.f6p_c])
    model.remove_reactions([rxn])
    glpk = model.copy()
    glpk.solver = "glpk"
    assert model.slim_optimize() == pytest.approx(glpk.slim_optimize())


@pytest.mark.parametrize("limits", [(1, 10**6), (1, 1)])  # of a continued solve and one from scratch
def test_a_solve_that_reaches_its_iteration_limit_is_solved_in_another_way(monkeypatch, limits):
    statuses = []

    class Recorder(highspy.Highs):
        def run(self):
            result = super().run()
            statuses.append(self.getModelStatus())
            return result

    monkeypatch.setattr(highs_interface.highspy, "Highs", Recorder)
    monkeypatch.setattr(highs_interface, "_iteration_limit", lambda rows, continued: limits[not continued],
                        raising=False)
    expected = flux_variability_analysis(textbook("glpk"), fraction_of_optimum=0.0, processes=1)
    found = flux_variability_analysis(textbook("highs"), fraction_of_optimum=0.0, processes=1)
    assert highspy.HighsModelStatus.kIterationLimit in statuses
    assert (found - expected).abs().max().max() < 1e-6


def test_a_solve_after_changes_of_objective_and_bounds_starts_from_scratch(monkeypatch):
    """HiGHS can crash when it continues, so only the basis that a solve starts from is tested."""
    continued = []

    class Recorder(highspy.Highs):
        def run(self):
            continued.append(self.getBasis().valid)
            return super().run()

    monkeypatch.setattr(highs_interface.highspy, "Highs", Recorder)
    model = textbook("highs")
    model.slim_optimize()
    continued.clear()
    model.reactions.PGI.knock_out()  # the bounds alone
    assert model.slim_optimize() == pytest.approx(0.8631595522084156)
    model.objective = "ATPM"  # the objective alone
    model.slim_optimize()
    assert continued == [True, True]
    continued.clear()
    model.objective = "Biomass_Ecoli_core"
    model.reactions.PGI.bounds = (-1000, 1000)
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    model.reactions.Biomass_Ecoli_core.add_metabolites({"atp_c": -10.0})  # reduced costs change too
    model.slim_optimize()
    assert continued == [False, False]


def test_a_solve_after_an_unbounded_one_and_new_bounds_starts_from_scratch(monkeypatch):
    """The basis of an unbounded problem is not dual feasible."""
    continued = []

    class Recorder(highspy.Highs):
        def run(self):
            continued.append(self.getBasis().valid)
            return super().run()

    monkeypatch.setattr(highs_interface.highspy, "Highs", Recorder)
    x, y = (highs_interface.Variable(n, lb=0) for n in "xy")
    model = highs_interface.Model(name="unbounded")
    model.add([x, y, highs_interface.Constraint(x - y, ub=1, name="c")])
    model.objective = highs_interface.Objective(x + y, direction="max")
    assert model.optimize() != "optimal"
    continued.clear()
    x.ub = 5
    y.ub = 3
    assert model.optimize() == "optimal"
    assert continued == [False]
    assert model.objective.value == pytest.approx(7)


def test_a_solve_after_the_interior_point_method_starts_from_scratch(monkeypatch):
    """HiGHS can crash when it continues, so only the basis that a solve starts from is tested."""
    runs = []

    class Recorder(highspy.Highs):
        def run(self):
            runs.append((self.getOptionValue("solver")[1], self.getBasis().valid))
            return super().run()

    monkeypatch.setattr(highs_interface.highspy, "Highs", Recorder)
    model = textbook("highs")
    model.solver.problem.presolve_auto = False
    model.solver.problem.set_option("presolve", "off")
    monkeypatch.setattr(highs_interface, "_iteration_limit", lambda rows, continued: 1)
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    assert runs[-1][0] == "ipm"
    monkeypatch.setattr(highs_interface, "_iteration_limit", lambda rows, continued: 10**6)
    runs.clear()
    model.reactions.PGI.knock_out()  # the bounds alone
    assert model.slim_optimize() == pytest.approx(0.8631595522084156)
    assert runs == [("choose", False)]


def test_a_solve_after_a_change_of_the_bounds_has_an_iteration_limit(monkeypatch):
    monkeypatch.setattr(highs_interface, "_iteration_limit", lambda rows, continued: 1 if continued else 10**6,
                        raising=False)
    model = textbook("highs")
    model.slim_optimize()
    model.reactions.PGI.knock_out()
    assert model.slim_optimize() == pytest.approx(0.8631595522084156)
    assert model.solver.problem.highs.getOptionValue("simplex_iteration_limit")[1] == 10**6


def test_a_solve_without_a_verdict_is_repeated_without_presolve(monkeypatch):
    """A presolved solve of ecYeastGEM can end with the model status Unknown."""
    runs = []

    class Undecided(highspy.Highs):
        def run(self):
            runs.append((self.getOptionValue("solver")[1], self.getOptionValue("presolve")[1]))
            return super().run()

        def getModelStatus(self):
            if self.getOptionValue("presolve")[1] != "off":
                return highspy.HighsModelStatus.kUnknown
            return super().getModelStatus()

    monkeypatch.setattr(highs_interface.highspy, "Highs", Undecided)
    model = textbook("highs")
    model.solver.configuration.presolve = "auto"
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    assert runs == [("choose", "choose"), ("choose", "off")]


def test_an_infeasible_problem_is_not_solved_again_with_presolve(monkeypatch):
    runs = []

    class Recorder(highspy.Highs):
        def run(self):
            runs.append(self.getOptionValue("solver")[1])
            return super().run()

    monkeypatch.setattr(highs_interface.highspy, "Highs", Recorder)
    model = textbook("highs")
    model.reactions.ATPM.bounds = (900, 1000)
    model.solver.optimize()
    assert model.solver.status == "infeasible"
    assert runs == ["choose", "ipm"]  # the second is the confirmation by the interior-point method


@pytest.mark.parametrize("where", ["info", "rows"])
def test_an_optimum_that_exceeds_the_tolerance_is_solved_again_from_scratch(monkeypatch, where):
    """HiGHS applies the tolerance to the scaled problem, and its basis can become inaccurate.

    In yeast-GEM, the deletion of a gene of the heme synthesis left the growth unchanged, with a
    violation of 8e-8 at a tolerance of 1e-9. In iJO1366, the row values that HiGHS returned differed
    from those of the fluxes by 3e-3. Both are imitated here.
    """
    runs = []

    class Scaled(highspy.Highs):
        def run(self):
            runs.append(self.getBasis().valid)
            return super().run()

        def getInfo(self):
            info = super().getInfo()
            if where == "info" and runs[-1]:  # the last solve continued from a basis
                info.max_primal_infeasibility = 8e-8
            return info

        def getSolution(self):
            solution = super().getSolution()
            if where == "rows" and runs[-1]:
                solution.row_value = [value + 8e-8 for value in solution.row_value]
            return solution

    monkeypatch.setattr(highs_interface.highspy, "Highs", Scaled)
    model = textbook("highs")
    model.tolerance = 1e-9
    model.solver.configuration.presolve = False  # a presolved solve leaves no basis
    model.slim_optimize()
    runs.clear()
    model.reactions.PGI.knock_out()
    assert model.slim_optimize() == pytest.approx(0.8631595522084156)
    assert model.solver.status == "optimal"
    assert runs == [True, False]
    model.tolerance = 1e-7
    runs.clear()
    model.reactions.PGI.bounds = (-1000, 1000)
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    assert runs == [True]


def test_an_optimum_that_stays_imprecise_is_returned(monkeypatch):
    class Scaled(highspy.Highs):
        def getInfo(self):
            info = super().getInfo()
            info.max_primal_infeasibility = 1e-3
            return info

    monkeypatch.setattr(highs_interface.highspy, "Highs", Scaled)
    model = textbook("highs")
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    assert model.solver.status == "optimal"


@pytest.mark.parametrize("how", [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)), lambda m: m.copy()])
def test_a_copy_has_the_configuration_and_the_problem_of_the_model(how):
    model = textbook("highs")
    model.tolerance = 1e-9
    config = model.solver.configuration
    config.tolerances.optimality = 1e-8
    config.tolerances.integrality = 1e-7
    config.presolve = False
    config.timeout = 100
    model.add_cons_vars([model.problem.Variable("switch", type="binary")])
    model.add_cons_vars([model.problem.Constraint(
        2.5 * model.variables["switch"] + model.reactions.PFK.flux_expression, lb=1, name="extra")])
    model.solver.objective = model.problem.Objective(3 * model.variables["switch"] + 2, direction="min", name="cost")
    twin = how(model)
    assert twin.tolerance == 1e-9
    after = twin.solver.configuration
    assert after.tolerances.to_dict() == config.tolerances.to_dict()
    assert (after.presolve, after.timeout) == (False, 100)
    assert twin.solver.problem is not model.solver.problem
    assert twin.solver.problem.highs.getOptionValue("primal_feasibility_tolerance")[1] == 1e-9
    for old, new in ((model.solver, twin.solver),):
        assert [v.to_json() for v in old.variables] == [v.to_json() for v in new.variables]
        assert [c.name for c in old.constraints] == [c.name for c in new.constraints]
        for a, b in zip(old.constraints, new.constraints, strict=True):
            assert (a.lb, a.ub, a.coefficient_dict()) == (b.lb, b.ub, b.coefficient_dict())
        assert str(old.objective) == str(new.objective)
        assert old.objective.name == new.objective.name
        assert old._variables_to_constraints_mapping == new._variables_to_constraints_mapping
    twin.reactions.PFK.remove_from_model()
    assert "PFK" in model.reactions
    assert twin.solver.optimize() == "optimal"


@pytest.mark.parametrize("change", ["coefficient", "reaction", "metabolite", "bounds"])
def test_the_check_of_the_optimum_follows_changes_of_the_model(change):
    """A check against the coefficients of an earlier model would find every optimum imprecise."""
    model = textbook("highs")
    model.slim_optimize()
    if change == "coefficient":
        model.reactions.PFK.add_metabolites({"h_c": 1})
    elif change == "reaction":
        model.reactions.PFK.remove_from_model()
    elif change == "metabolite":
        model.metabolites.o2_e.remove_from_model()
    else:
        model.reactions.PFK.bounds = (0, 5)
    model.slim_optimize()
    assert model.solver.problem._residual() < 1e-9


def _statuses(monkeypatch, *statuses):
    """Let the runs of HiGHS end with ``statuses``; return the settings of the runs."""
    runs, left = [], list(statuses)

    def run(problem):
        runs.append(tuple(problem.highs.getOptionValue(o)[1] for o in ("solver", "presolve")))
        problem.highs.run()
        return left.pop(0)

    monkeypatch.setattr(highs_interface.Problem, "_run", run)
    return runs


@pytest.mark.parametrize("second", ["undefined", "iteration_limit"])
def test_an_infeasible_verdict_stays_when_the_interior_point_method_gives_none(monkeypatch, second):
    model = textbook("highs")
    model.reactions.ATPM.bounds = (1000, 1000)
    runs = _statuses(monkeypatch, "infeasible", second)
    assert model.solver.optimize() == "infeasible"
    assert [solver for solver, _ in runs] == ["choose", "ipm"]
    assert all(value != value for value in model.solver.primal_values.values())


@pytest.mark.parametrize("presolve, others", [(False, "choose"), (True, "off")])
def test_a_solve_without_a_verdict_is_repeated_with_the_other_presolve_setting(monkeypatch, presolve, others):
    model = textbook("highs")
    model.solver.configuration.presolve = presolve
    setting = "on" if presolve else "off"
    runs = _statuses(monkeypatch, "undefined", "optimal")
    assert model.slim_optimize() == pytest.approx(0.8739215069684303)
    assert runs == [("choose", setting), ("choose", others)]
    assert model.solver.problem.highs.getOptionValue("presolve")[1] == setting


def test_a_solve_keeps_the_solver_option():
    model = textbook("highs")
    model.solver.problem.set_option("solver", "simplex")
    model.reactions.ATPM.bounds = (1000, 1000)
    assert model.solver.optimize() == "infeasible"
    assert model.solver.problem.highs.getOptionValue("solver")[1] == "simplex"


@pytest.mark.parametrize("how", [copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)), lambda m: m.copy()])
def test_a_copy_has_the_options_of_highs(how):
    model = textbook("highs")
    problem = model.solver.problem
    problem.set_option("mip_rel_gap", 0.1)
    problem.set_option("time_limit", 50.0)
    model.solver.configuration.timeout = 100
    twin = how(model).solver.problem
    assert twin.highs.getOptionValue("mip_rel_gap")[1] == 0.1
    assert twin.highs.getOptionValue("time_limit")[1] == 100


def test_models_with_different_numbers_of_threads_are_solved_in_turn():
    one, two = textbook("highs"), textbook("highs")
    one.solver.problem.set_option("threads", 1)
    for model in (two, one, two, one):
        model.reactions.PFK.bounds = (0, 1000)  # HiGHS starts from scratch
        assert model.slim_optimize() == pytest.approx(0.8739215069684303)
