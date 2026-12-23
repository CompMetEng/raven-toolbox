"""Tests for random-objective flux sampling (analysis/sampling.py)."""
import multiprocessing
import sys

import cobra
import numpy as np
import pandas as pd
import pytest

from raven_toolbox.analysis import (
    RandomSamplingResult,
    find_good_reactions,
    random_sampling,
)
from raven_toolbox.analysis.crhmc import SamplingError
from raven_toolbox.utils.solver import set_raven_tolerance


@pytest.fixture
def model():
    """S uptake -> A -> {B export, C export}, plus a thermodynamically infeasible loop.

    sup -> A; A->B (v_b) and A->C (v_c); B,C exported. r_f/r_r form a closed cycle
    (X<->Y both directions, no in/out) that can spin arbitrarily — a loop whose
    reactions must be excluded from the random objectives.
    """
    m = cobra.Model("toy")
    A, B, C, X, Y = (cobra.Metabolite(x, compartment="c") for x in "ABCXY")
    m.add_metabolites([A, B, C, X, Y])

    def rxn(rid, mets, lb=0, ub=1000):
        r = cobra.Reaction(rid, lower_bound=lb, upper_bound=ub)
        r.add_metabolites(mets)
        return r

    rxns = [
        rxn("sup", {A: 1}, ub=10),       # substrate supply
        rxn("v_b", {A: -1, B: 1}),       # A -> B
        rxn("v_c", {A: -1, C: 1}),       # A -> C
        rxn("EX_B", {B: -1}),            # export B
        rxn("EX_C", {C: -1}),            # export C
        rxn("r_f", {X: -1, Y: 1}, lb=-1000),  # X <-> Y  ┐ closed loop
        rxn("r_r", {Y: -1, X: 1}, lb=-1000),  # Y <-> X  ┘ (no source/sink for X,Y)
    ]
    m.add_reactions(rxns)
    m.objective = "EX_B"
    return m


def test_good_reactions_excludes_loop(model):
    good = find_good_reactions(model)
    # The closed X<->Y cycle can spin to the 1000 bound -> excluded.
    assert "r_f" not in good and "r_r" not in good
    # Real flux-carrying reactions are kept.
    assert {"sup", "v_b", "EX_B"} <= set(good)


def test_returns_result_shape(model):
    res = random_sampling(model, method="random_objective", n_samples=20, seed=1)
    assert isinstance(res, RandomSamplingResult)
    assert res.samples.shape == (20, len(model.reactions))
    assert list(res.samples.columns) == [r.id for r in model.reactions]
    assert "r_f" not in res.good_reactions


def test_samples_are_steady_state(model):
    """Every sample must satisfy S·v = 0 (mass balance)."""
    res = random_sampling(model, method="random_objective", n_samples=15, seed=2)
    s_matrix = cobra.util.create_stoichiometric_matrix(model)
    ids = [r.id for r in model.reactions]
    for _, row in res.samples.iterrows():
        residual = s_matrix @ row[ids].to_numpy()
        assert np.allclose(residual, 0, atol=1e-6)


def test_samples_respect_bounds(model):
    res = random_sampling(model, method="random_objective", n_samples=15, seed=3)
    for r in model.reactions:
        col = res.samples[r.id].to_numpy()
        assert (col >= r.lower_bound - 1e-6).all()
        assert (col <= r.upper_bound + 1e-6).all()


def test_seed_is_reproducible(model):
    a = random_sampling(model, method="random_objective", n_samples=10, seed=42).samples
    b = random_sampling(model, method="random_objective", n_samples=10, seed=42).samples
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_parallel_matches_serial(model):
    """n_proc=2 must yield the same samples as n_proc=1 for the same seed.

    Each sample draws from its own independent RNG stream spawned from
    `seed`, so results don't depend on whether they were drawn serially in
    this process or distributed across worker processes.
    """
    serial = random_sampling(
        model, method="random_objective", n_samples=12, seed=11, n_proc=1,
    ).samples
    parallel = random_sampling(
        model, method="random_objective", n_samples=12, seed=11, n_proc=2,
    ).samples
    assert np.allclose(serial.to_numpy(), parallel.to_numpy())


@pytest.fixture
def routes_model():
    """Chain of eight steps with four equal routes each, so most objectives have many optima."""
    m = cobra.Model("routes")
    mets = [cobra.Metabolite(f"m{i}", compartment="c") for i in range(9)]
    rxns = []

    def rxn(rid, stoichiometry, ub):
        r = cobra.Reaction(rid, lower_bound=0, upper_bound=ub)
        r.add_metabolites(stoichiometry)
        rxns.append(r)

    rxn("in", {mets[0]: 1}, 10)
    for i in range(8):
        for route in "abcd":
            rxn(f"s{i}{route}", {mets[i]: -1, mets[i + 1]: 1}, 7)
        rxn(f"out{i}", {mets[i + 1]: -1}, 6)
    m.add_reactions(rxns)
    m.objective = "in"
    return m


@pytest.mark.parametrize("solver", ["highs", "glpk"])
def test_sample_does_not_depend_on_earlier_samples(routes_model, solver):
    from raven_toolbox.analysis.sampling import _draw_one_sample

    routes_model.solver = solver
    ids = [r.id for r in routes_model.reactions]
    seeds = np.random.SeedSequence(5).spawn(20)

    def draw(i):
        return _draw_one_sample(
            routes_model, list(routes_model.reactions), 2, False, 100, False, ids, seeds[i], i)

    forward = [draw(i) for i in range(20)]
    backward = [draw(i) for i in reversed(range(20))][::-1]
    assert np.allclose(forward, backward)


@pytest.mark.parametrize("min_flux", [False, True])
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("solver", ["highs", "glpk"])
def test_parallel_matches_serial_with_alternative_optima(routes_model, solver, start_method, min_flux):
    if start_method == "fork" and not sys.platform.startswith("linux"):
        pytest.skip("fork is unsafe on macOS and absent on Windows")
    routes_model.solver = solver
    before = multiprocessing.get_start_method()
    options = {"method": "random_objective", "n_samples": 16, "seed": 11, "min_flux": min_flux}
    try:
        multiprocessing.set_start_method(start_method, force=True)
        serial = random_sampling(routes_model, n_proc=1, **options).samples
        parallel = random_sampling(routes_model, n_proc=2, **options).samples
    finally:
        multiprocessing.set_start_method(before, force=True)
    assert np.allclose(serial.to_numpy(), parallel.to_numpy())


def test_good_reactions_reused(model):
    """Passing good_reactions back in reproduces the FVA-derived set without recomputing."""
    good = find_good_reactions(model)
    res = random_sampling(model, method="random_objective", n_samples=5, good_reactions=good, seed=0)
    assert res.good_reactions == good


def test_min_flux_runs(model):
    res = random_sampling(model, method="random_objective", n_samples=8, min_flux=True, seed=5)
    assert res.samples.shape == (8, len(model.reactions))


def test_diverse_samples(model):
    """Random objectives should explore different states, not a single FBA optimum."""
    res = random_sampling(model, method="random_objective", n_samples=40, seed=7)
    # The branch split A->B vs A->C should vary across samples.
    assert res.samples["v_b"].std() > 1e-6
    assert res.samples["v_c"].std() > 1e-6


def test_rejects_bad_n_samples(model):
    with pytest.raises(ValueError, match="n_samples"):
        random_sampling(model, method="random_objective", n_samples=0)


def test_too_few_good_reactions(model):
    with pytest.raises(ValueError, match="usable reactions"):
        random_sampling(model, method="random_objective", n_samples=5, good_reactions=["sup"], n_objectives=2)


def test_good_reactions_keeps_reactions_at_default_bound():
    """A legitimate reaction reaching the model's 1000 bound is not dropped as a loop.

    Reaching the default bound alone is not evidence of a closed loop -- loopless
    FVA distinguishes a real flux-carrying reaction (kept) from an actual closed
    cycle (dropped).
    """
    m = cobra.Model("b")
    a, b = (cobra.Metabolite(x, compartment="c") for x in "ab")
    m.add_metabolites([a, b])
    sup = cobra.Reaction("sup", lower_bound=0, upper_bound=1000)  # uptake to the 1000 cap
    sup.add_metabolites({a: 1})
    conv = cobra.Reaction("conv", lower_bound=0, upper_bound=1000)
    conv.add_metabolites({a: -1, b: 1})
    ex = cobra.Reaction("EX_b", lower_bound=0, upper_bound=1000)
    ex.add_metabolites({b: -1})
    m.add_reactions([sup, conv, ex])
    m.objective = "EX_b"
    good = find_good_reactions(m)
    assert {"sup", "conv", "EX_b"} <= set(good)  # all reach 1000 but are real, not loops


def _with_infinite_bounds(model):
    for r in model.reactions:
        r.bounds = (-np.inf if r.lower_bound == -1000 else r.lower_bound,
                    np.inf if r.upper_bound == 1000 else r.upper_bound)
    return model


@pytest.mark.parametrize("objective", ["EX_B", "r_f"])  # r_f is unbounded
def test_random_objective_samples_a_model_with_infinite_bounds(model, objective):
    model = _with_infinite_bounds(model)
    model.objective = objective
    result = random_sampling(model, 5, method="random_objective", seed=1, n_proc=1)
    assert set(result.good_reactions) == {"sup", "v_b", "v_c", "EX_B", "EX_C"}
    assert result.samples.abs().to_numpy().max() <= 10 + 1e-6


@pytest.mark.parametrize("n_proc", [1, 2])
def test_an_unbounded_random_objective_is_drawn_again(model, n_proc):
    """With infinite bounds an objective that contains the loop has no optimum."""
    good = ["r_f", "sup", "v_b", "v_c", "EX_B", "EX_C"]
    result = random_sampling(model, 20, method="random_objective", seed=1, n_proc=n_proc,
                             good_reactions=good, replace_max_bound=True)
    assert result.samples.abs().to_numpy().max() <= 10 + 1e-6


@pytest.mark.parametrize("suppress", [False, True])
def test_only_unbounded_objectives_raise_the_documented_error(model, suppress):
    options = {"method": "random_objective", "seed": 1, "n_proc": 1, "n_objectives": 1,
               "good_reactions": ["r_f"], "suppress_errors": suppress, "replace_max_bound": False}
    with pytest.raises(cobra.exceptions.OptimizationError, match="bounded solution"):
        random_sampling(_with_infinite_bounds(model), 1, **options)


@pytest.mark.parametrize("n_proc", [1, 2])
def test_the_bounds_of_the_model_are_used_when_the_objectives_are_unbounded_without_them(n_proc):
    """As in Human-GEM, whose exchange reactions are open to the largest bound."""
    a, b = (cobra.Metabolite(i, compartment="c") for i in "ab")
    m = cobra.Model("m")
    for rid, mets in (("EX_a", {a: -1}), ("conv", {a: -1, b: 1}), ("EX_b", {b: -1})):
        r = cobra.Reaction(rid, lower_bound=-1000, upper_bound=1000)
        r.add_metabolites(mets)
        m.add_reactions([r])
    options = {"method": "random_objective", "seed": 1, "n_proc": n_proc, "good_reactions": ["conv", "EX_a"]}
    with pytest.warns(UserWarning, match="replace_max_bound=False"):
        samples = random_sampling(m, 6, **options).samples
    pd.testing.assert_frame_equal(samples, random_sampling(m, 6, replace_max_bound=False, **options).samples)
    assert m.reactions.EX_a.bounds == (-1000, 1000)


@pytest.mark.parametrize("method", ["achr", "chrr"])
def test_the_uniform_samplers_name_infinite_bounds(model, method):
    with pytest.raises(SamplingError, match="finite"):
        random_sampling(_with_infinite_bounds(model), 5, method=method)


def test_the_largest_bounds_do_not_limit_the_random_objective_samples():
    """As in RAVEN: 1000 stands for no limit, so 900 A can make 1800 B."""
    a, b = (cobra.Metabolite(i, compartment="c") for i in "ab")
    m = cobra.Model("m")
    for rid, mets, ub in (("sup", {a: 1}, 900), ("conv", {a: -1, b: 2}, 1000), ("EX_b", {b: -1}, 1000)):
        r = cobra.Reaction(rid, lower_bound=0, upper_bound=ub)
        r.add_metabolites(mets)
        m.add_reactions([r])
    options = {"method": "random_objective", "seed": 1, "n_proc": 1, "good_reactions": ["conv", "EX_b"]}
    assert random_sampling(m, 10, **options).samples["EX_b"].max() == pytest.approx(1800)
    limited = random_sampling(m, 10, replace_max_bound=False, **options)
    assert limited.samples["EX_b"].max() == pytest.approx(1000)


def test_the_search_for_loops_uses_a_cutoff_above_the_rounding_errors(model, monkeypatch):
    """cobra repeats the search while the summed fluxes exceed ``model.tolerance``."""
    from cobra.flux_analysis import variability

    cutoffs = []

    def search(m):
        cutoffs.append((m.tolerance, m.solver.configuration.tolerances.feasibility))
        return cobra.flux_analysis.find_cyclic_reactions(m)

    monkeypatch.setattr(variability, "find_cyclic_reactions", search)
    set_raven_tolerance(model)
    good = find_good_reactions(model)
    assert cutoffs == [(1e-5, 1e-9)]
    assert model.tolerance == 1e-9
    assert not {"r_f", "r_r"} & set(good)
