"""Models with a minimised objective, for example of the protein use of an enzyme-constrained model."""
import cobra
import openpyxl
import pandas as pd
import pytest

from raven_toolbox.analysis import fseof
from raven_toolbox.io import (
    export_for_git,
    export_to_excel,
    read_matlab_model,
    read_yaml_model,
    write_matlab_model,
    write_yaml_model,
)
from raven_toolbox.utils.solver import optimize_model


@pytest.fixture
def model():
    """A flux of 2 to 10 through ``use``; the objective is its minimisation."""
    m = cobra.Model("m")
    m.add_reactions([cobra.Reaction("EX_a", lower_bound=-10, upper_bound=0),
                     cobra.Reaction("use", lower_bound=2, upper_bound=1000),
                     cobra.Reaction("growth", lower_bound=0, upper_bound=1000)])
    a = cobra.Metabolite("a_c", name="a", compartment="c")
    for rxn in m.reactions:
        rxn.add_metabolites({a: -1})
    m.objective = "use"
    m.objective_direction = "min"
    return m


@pytest.mark.parametrize(("write", "read", "name"), [
    (write_yaml_model, read_yaml_model, "m.yml"), (write_matlab_model, read_matlab_model, "m.mat")])
def test_a_minimised_objective_has_the_same_solution_after_a_round_trip(model, tmp_path, write, read, name):
    assert model.optimize().fluxes["use"] == pytest.approx(2)
    write(model, tmp_path / name)
    assert read(tmp_path / name).optimize().fluxes["use"] == pytest.approx(2)
    assert model.objective_direction == "min"


def test_a_minimised_objective_in_the_tables(model, tmp_path):
    export_to_excel(model, tmp_path / "m.xlsx")
    rows = list(openpyxl.load_workbook(tmp_path / "m.xlsx")["RXNS"].iter_rows(values_only=True))
    column = rows[0].index("OBJECTIVE")
    assert {row[1]: row[column] for row in rows[1:]} == {"EX_a": None, "use": -1, "growth": None}
    export_for_git(model, tmp_path, formats=["txt"])
    table = pd.read_csv(next(tmp_path.rglob("model.txt")), sep="\t", index_col=0)
    assert table["Objective"].to_dict() == {"EX_a": 0, "use": -1, "growth": 0}


def test_fseof_maximises_the_target_of_a_model_that_minimises(model):
    reference = model.copy()
    reference.objective = "growth"
    reference.objective_direction = "max"
    result = fseof(model, "use", biomass_rxn="growth")
    pd.testing.assert_frame_equal(result.targets, fseof(reference, "use", biomass_rxn="growth").targets)
    assert model.objective_direction == "min"


def test_optimize_model_raises_for_an_unknown_keyword(model):
    with pytest.raises(TypeError, match="nonsense"):
        optimize_model(model, nonsense=1)
