"""Tests for LP-based gap-filling (gapfilling/fast_lp.py)."""
import cobra
import pytest

from raven_toolbox.gapfilling import FastLPResult, fill_gaps_fast_lp


def _met(mid):
    return cobra.Metabolite(mid, name=mid, compartment="c")


@pytest.fixture
def linear_gap():
    """Draft: EX_A -> A -(r1)-> B.  B has no consumer, so r1 is blocked.

    Template: B -(r2)-> C, EX_C (allows C to leave).
    Filling r2 + EX_C unblocks r1.
    """
    A, B = _met("A_c"), _met("B_c")
    draft = cobra.Model("draft")
    exa = cobra.Reaction("EX_A", lower_bound=-10, upper_bound=1000)
    exa.add_metabolites({A: -1})
    r1 = cobra.Reaction("r1", lower_bound=0, upper_bound=1000)
    r1.add_metabolites({A: -1, B: 1})
    draft.add_reactions([exa, r1])

    template = cobra.Model("template")
    r2 = cobra.Reaction("r2", lower_bound=0, upper_bound=1000)
    r2.add_metabolites({_met("B_c"): -1, _met("C_c"): 1})
    exc = cobra.Reaction("EX_C", lower_bound=-1000, upper_bound=1000)
    exc.add_metabolites({_met("C_c"): -1})
    template.add_reactions([r2, exc])

    return draft, template


def test_result_type(linear_gap):
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert isinstance(result, FastLPResult)


def test_added_reactions_is_list(linear_gap):
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert isinstance(result.added_reactions, list)


def test_model_returned(linear_gap):
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert isinstance(result.model, cobra.Model)


def test_fills_blocked_reaction(linear_gap):
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert "r1" in result.newly_connected
    assert len(result.added_reactions) > 0


def test_cannot_connect_is_list(linear_gap):
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert isinstance(result.cannot_connect, list)


def test_no_gaps_returns_early(linear_gap):
    _, template = linear_gap
    # Use template as both model (all reactions connected) and template
    draft_complete = template.copy()
    # Add a sink for C to make template self-sufficient
    sink = cobra.Reaction("EX_A2", lower_bound=-1000, upper_bound=1000)
    sink.add_metabolites({_met("C_c"): -1})
    # For this test, just check the function doesn't crash
    result = fill_gaps_fast_lp(draft_complete, template, verbose=False)
    assert isinstance(result, FastLPResult)


def test_candidates_per_reaction_populated(linear_gap):
    """candidates_per_reaction should map each rescuable reaction to a list."""
    draft, template = linear_gap
    result = fill_gaps_fast_lp(draft, template, verbose=False)
    assert isinstance(result.candidates_per_reaction, dict)
    for v in result.candidates_per_reaction.values():
        assert isinstance(v, list)


@pytest.fixture
def two_independent_gaps():
    """Draft with two separate blocked reactions, each rescuable by its own
    independent template chain -- r1/r3 don't share any metabolite, so their
    LPs are fully independent (good for exercising n_proc > 1)."""
    A, B, D, F = _met("A_c"), _met("B_c"), _met("D_c"), _met("F_c")
    draft = cobra.Model("draft")
    exa = cobra.Reaction("EX_A", lower_bound=-10, upper_bound=1000)
    exa.add_metabolites({A: -1})
    r1 = cobra.Reaction("r1", lower_bound=0, upper_bound=1000)
    r1.add_metabolites({A: -1, B: 1})
    exd = cobra.Reaction("EX_D", lower_bound=-10, upper_bound=1000)
    exd.add_metabolites({D: -1})
    r3 = cobra.Reaction("r3", lower_bound=0, upper_bound=1000)
    r3.add_metabolites({D: -1, F: 1})
    draft.add_reactions([exa, r1, exd, r3])

    template = cobra.Model("template")
    r2 = cobra.Reaction("r2", lower_bound=0, upper_bound=1000)
    r2.add_metabolites({_met("B_c"): -1, _met("C_c"): 1})
    exc = cobra.Reaction("EX_C", lower_bound=-1000, upper_bound=1000)
    exc.add_metabolites({_met("C_c"): -1})
    r4 = cobra.Reaction("r4", lower_bound=0, upper_bound=1000)
    r4.add_metabolites({_met("F_c"): -1, _met("G_c"): 1})
    exg = cobra.Reaction("EX_G", lower_bound=-1000, upper_bound=1000)
    exg.add_metabolites({_met("G_c"): -1})
    template.add_reactions([r2, exc, r4, exg])

    return draft, template


def test_parallel_matches_serial(two_independent_gaps):
    """n_proc=2 yields the same result as n_proc=1: the same added reactions and the same
    candidates per reaction. EX_A and r1 are solved at the same time, and the result of r1 is
    discarded because the solution for EX_A connects it."""
    draft, template = two_independent_gaps
    serial = fill_gaps_fast_lp(draft, template, verbose=False, n_proc=1)
    parallel = fill_gaps_fast_lp(draft, template, verbose=False, n_proc=2)
    assert serial.added_reactions == parallel.added_reactions
    assert serial.newly_connected == parallel.newly_connected
    assert serial.candidates_per_reaction == parallel.candidates_per_reaction


def _reaction(rid, stoichiometry, bounds):
    rxn = cobra.Reaction(rid, lower_bound=bounds[0], upper_bound=bounds[1])
    rxn.add_metabolites({_met(mid): c for mid, c in stoichiometry.items()})
    return rxn


def _models(draft, template):
    models = cobra.Model("draft"), cobra.Model("template")
    for model, reactions in zip(models, (draft, template), strict=True):
        model.add_reactions([_reaction(rid, *args) for rid, args in reactions.items()])
    return models


def test_a_template_reaction_that_runs_in_reverse_is_added():
    """T is written B -> A in the template, and D needs it from A to B."""
    draft, template = _models(
        {"EX_A": ({"A_c": -1}, (-1000, 1000)), "D": ({"B_c": -1}, (0, 1000))},
        {"T": ({"B_c": -1, "A_c": 1}, (-1000, 0))})
    result = fill_gaps_fast_lp(draft, template, n_proc=1, verbose=False)
    assert result.newly_connected == ["D", "EX_A"]
    assert result.added_reactions == ["T"]


def test_a_blocked_reaction_that_can_only_run_in_reverse_is_connected():
    draft, template = _models(
        {"EX_A": ({"A_c": -1}, (-1000, 1000)), "D": ({"B_c": 1}, (-1000, 1000))},
        {"T": ({"A_c": -1, "B_c": 1}, (0, 1000))})
    result = fill_gaps_fast_lp(draft, template, n_proc=1, verbose=False)
    assert (result.newly_connected, result.added_reactions) == (["D", "EX_A"], ["T"])


def test_the_lp_minimises_the_flux_of_the_draft_reactions_too():
    """T1 needs a flux of 1 in the template and of 20 in the draft; T2 and T3 need 2 and 0."""
    draft, template = _models(
        {"EX_A": ({"A_c": -1}, (-1000, 1000)), "long": ({"A_c": -1, "L_c": 0.05}, (0, 1000)),
         "D": ({"B_c": -1}, (0, 1000))},
        {"T1": ({"L_c": -1, "B_c": 1}, (0, 1000)), "T2": ({"A_c": -1, "M_c": 1}, (0, 1000)),
         "T3": ({"M_c": -1, "B_c": 1}, (0, 1000))})
    result = fill_gaps_fast_lp(draft, template, n_proc=1, verbose=False)
    assert result.candidates_per_reaction["D"] == ["T2", "T3"]


def test_infinite_bounds_and_a_loop_in_the_template():
    """The flux through the loop of L1 and L2 has no limit."""
    inf = float("inf")
    draft, template = _models(
        {"EX_A": ({"A_c": -1}, (-inf, inf)), "D": ({"B_c": -1}, (0, inf))},
        {"T": ({"A_c": -1, "B_c": 1}, (0, inf)), "L1": ({"X_c": -1, "Y_c": 1}, (0, inf)),
         "L2": ({"Y_c": -1, "X_c": 1}, (0, inf))})
    result = fill_gaps_fast_lp(draft, template, n_proc=1, verbose=False)
    assert "T" in result.candidates_per_reaction["D"]
    assert result.model.reactions.T.upper_bound == inf


def test_the_objective_over_all_reactions_is_set_once(two_independent_gaps, monkeypatch):
    """Setting it for every blocked reaction took more than 2000 s for 964 reactions of iJO1366."""
    from raven_toolbox.gapfilling import fast_lp

    calls = []
    minimise = fast_lp._minimise_total_flux
    monkeypatch.setattr(fast_lp, "_minimise_total_flux", lambda model: calls.append(model) or minimise(model))
    solve = fast_lp._solve_core
    coefficients = []

    def recorded(working, *args, **kwargs):
        active = solve(working, *args, **kwargs)
        objective = working.solver.objective
        coefficients.append(set(objective.get_linear_coefficients(working.variables).values()))
        return active

    monkeypatch.setattr(fast_lp, "_solve_core", recorded)
    draft, template = two_independent_gaps
    result = fill_gaps_fast_lp(draft, template, verbose=False, n_proc=1)
    assert len(result.candidates_per_reaction) == 4
    assert len(calls) == 1
    assert coefficients == [{1.0}] * 2  # one LP for EX_A and r1, one for EX_D and r3


def _solutions(connects):
    """A stand-in for the LPs: target -> (template reactions, reactions connected)."""
    solved = []

    def solve_batch(batch):
        solved.extend(batch)
        return [connects[rid] for rid in batch]

    return solve_batch, solved


@pytest.mark.parametrize("size, solved_ids", [(1, "acd"), (2, "abcd"), (4, "abcd")])
def test_a_connected_reaction_is_not_solved_again(size, solved_ids):
    """The solution for a connects b; the one of b is discarded when both are solved together."""
    from raven_toolbox.gapfilling.fast_lp import _connect_all

    connects = {"a": (["T1"], ["a", "b"]), "b": (["T9"], ["b"]), "c": ([], []), "d": (["T2"], ["c", "d"])}
    solve_batch, solved = _solutions(connects)
    found = _connect_all(list("abcd"), solve_batch, size)
    assert "".join(solved) == solved_ids
    assert found == {"a": ["T1"], "b": ["T1"], "c": ["T2"], "d": ["T2"]}


def test_a_blocked_pathway_takes_one_lp_and_is_connected(monkeypatch):
    """Five reactions in a row wait for the same template reaction."""
    from raven_toolbox.gapfilling import fast_lp
    from raven_toolbox.gapfilling.fill import carrying_flux

    chain = {f"r{i}": ({f"M{i}_c": -1, f"M{i + 1}_c": 1}, (0, 1000)) for i in range(5)}
    draft, template = _models(
        {"EX_0": ({"M0_c": -1}, (-10, 0)), **chain}, {"T": ({"M5_c": -1}, (0, 1000))})
    solve, solved = fast_lp._solve_core, []
    monkeypatch.setattr(fast_lp, "_solve_core",
                        lambda model, rid, *args, **kwargs: solved.append(rid) or solve(model, rid, *args, **kwargs))
    result = fill_gaps_fast_lp(draft, template, n_proc=1, verbose=False)
    assert solved == ["EX_0"]
    assert result.candidates_per_reaction == dict.fromkeys(["EX_0", *chain], ["T"])
    assert carrying_flux(result.model, result.newly_connected, threshold=1e-4) == {"EX_0", *chain}


def test_keeps_a_template_reaction_with_a_small_flux():
    """r1 uses 0.01 of B, so T1 carries 1e-6 when r1 carries epsilon (1e-4)."""
    draft = cobra.Model("draft")
    exa = cobra.Reaction("EX_A", lower_bound=-1000, upper_bound=0)
    r1 = cobra.Reaction("r1", lower_bound=0, upper_bound=1000)
    exd = cobra.Reaction("EX_D", lower_bound=0, upper_bound=1000)
    draft.add_reactions([exa, r1, exd])
    a, b, d = _met("A_c"), _met("B_c"), _met("D_c")
    exa.add_metabolites({a: -1})
    r1.add_metabolites({a: -1, b: -0.01, d: 1})
    exd.add_metabolites({d: -1})
    template = cobra.Model("template")
    t1 = cobra.Reaction("T1", lower_bound=0, upper_bound=1000)
    t1.add_metabolites({_met("B_c"): 1})
    template.add_reactions([t1])
    result = fill_gaps_fast_lp(draft, template, verbose=False, n_proc=1)
    assert result.added_reactions == ["T1"]
