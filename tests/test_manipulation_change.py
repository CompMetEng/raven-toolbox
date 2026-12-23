"""Tests for raven_toolbox.manipulation.change (changeRxns port)."""
import cobra
import pytest

from raven_toolbox.manipulation import add_reactions_from_equations, change_reaction_equations


@pytest.fixture
def model():
    m = cobra.Model("t")
    m.add_metabolites(
        [
            cobra.Metabolite("a_c", name="A", compartment="c"),
            cobra.Metabolite("b_c", name="B", compartment="c"),
            cobra.Metabolite("c_c", name="C", compartment="c"),
        ]
    )
    add_reactions_from_equations(
        m,
        [
            {
                "id": "R1",
                "equation": "a_c <=> b_c",
                "name": "first",
                "bounds": (-30, 70),
                "gene_reaction_rule": "G1 or G2",
                "subsystem": "sub",
            },
            {"id": "R2", "equation": "a_c --> c_c"},
        ],
        allow_new_mets=True, allow_new_genes=True,
    )
    return m


def test_changes_stoichiometry(model):
    (rxn,) = change_reaction_equations(model, {"R1": "a_c --> 2 c_c"}, allow_new_mets=True)
    assert rxn.id == "R1"
    assert {m.id: rxn.get_coefficient(m.id) for m in rxn.metabolites} == {
        "a_c": -1.0,
        "c_c": 2.0,
    }


def test_preserves_other_fields(model):
    before = model.reactions.get_by_id("R1")
    name, bounds, subsystem = before.name, before.bounds, before.subsystem
    genes = {g.id for g in before.genes}

    change_reaction_equations(model, {"R1": "a_c --> c_c"}, allow_new_mets=True)

    after = model.reactions.get_by_id("R1")
    assert after.name == name
    assert after.bounds == bounds  # bounds untouched, per RAVEN
    assert after.subsystem == subsystem
    assert {g.id for g in after.genes} == genes


def test_preserves_reaction_order(model):
    order_before = [r.id for r in model.reactions]
    change_reaction_equations(model, {"R1": "b_c --> c_c"}, allow_new_mets=True)
    assert [r.id for r in model.reactions] == order_before


def test_bounds_not_changed_by_arrow(model):
    # R1 starts reversible (-30, 70); a --> arrow must NOT make it irreversible.
    change_reaction_equations(model, {"R1": "a_c --> b_c"}, allow_new_mets=True)
    assert model.reactions.get_by_id("R1").bounds == (-30, 70)


def test_name_mode(model):
    (rxn,) = change_reaction_equations(
        model, {"R2": "A --> C"}, mets_by="name", compartment="c", allow_new_mets=True)
    assert {m.id for m in rxn.metabolites} == {"a_c", "c_c"}


def test_can_introduce_new_met(model):
    change_reaction_equations(
        model, {"R2": "a_c --> d_c"}, compartment="c", allow_new_mets=True)
    assert "d_c" in model.metabolites
    assert model.reactions.get_by_id("R2").get_coefficient("d_c") == 1.0


def test_unknown_reaction_errors(model):
    with pytest.raises(ValueError, match="not found"):
        change_reaction_equations(model, {"NOPE": "a_c --> b_c"}, allow_new_mets=True)


def test_multiple_reactions(model):
    changed = change_reaction_equations(model, {"R1": "a_c --> c_c", "R2": "b_c --> c_c"},
        allow_new_mets=True)
    assert [r.id for r in changed] == ["R1", "R2"]
    assert model.reactions.get_by_id("R2").get_coefficient("b_c") == -1.0


def test_an_unknown_metabolite_is_refused_by_default(model):
    with pytest.raises(ValueError, match="misspelt_c"):
        change_reaction_equations(model, {"R1": "a_c --> misspelt_c"}, compartment="c")
    assert "misspelt_c" not in model.metabolites


def test_an_invalid_equation_leaves_every_reaction_unchanged(model):
    before = {r.id: r.reaction for r in model.reactions}
    first = model.reactions[0].id
    metabolite = model.metabolites[0].id
    n_mets = len(model.metabolites)
    with pytest.raises(ValueError):
        change_reaction_equations(
            model, {first: f"{metabolite} --> new_c", "no_such_reaction": f"{metabolite} --> "},
            compartment="c", allow_new_mets=True)
    assert {r.id: r.reaction for r in model.reactions} == before
    assert len(model.metabolites) == n_mets
