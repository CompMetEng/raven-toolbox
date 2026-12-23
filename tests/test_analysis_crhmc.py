"""Tests for ``sample_crhmc`` and the ``crhmc`` method of ``random_sampling``.

The models have known flux distributions. ``parallel_model`` has two parallel reactions from A to B with
R1 + R2 = IN <= 5 and R1, R2 >= 0, a triangle with legs 5 whose moments are known exactly. The draws cannot equal those of MATLAB, so correctness is statistical. The tests
that sample need the solver files (set ``RAVEN_PYTHON_POLYTOPESOLVER``).
"""
import math
import warnings

import numpy as np
import pytest
from cobra import Metabolite, Model, Reaction

from raven_toolbox.analysis import CRHMCInfo, FluxSamplingResult, random_sampling, sample_crhmc
from raven_toolbox.analysis import crhmc as crhmc_module
from raven_toolbox.analysis._polytope import solver as ps
from raven_toolbox.analysis._polytope.polytope import PolytopeNumerical
from raven_toolbox.analysis._polytope.sampler import SamplingWarning
from raven_toolbox.analysis.crhmc import SamplingError, select_crhmc_draws
from raven_toolbox.utils.solver import set_raven_tolerance


def _available() -> bool:
    try:
        ps.load_library(4)
        return True
    except ps.SolverNotAvailable:
        return False


requires_solver = pytest.mark.skipif(not _available(), reason="no solver files (set RAVEN_PYTHON_POLYTOPESOLVER)")


def _model(reactions: dict, bounds: dict, mets: list[str]) -> Model:
    """``reactions`` maps an id to a stoichiometry dict; ``bounds`` maps an id to ``(lb, ub)``."""
    m = Model("test")
    cm = {i: Metabolite(i, compartment="c") for i in mets}
    for rid, stoich in reactions.items():
        r = Reaction(rid)
        m.add_reactions([r])
        r.add_metabolites({cm[k]: v for k, v in stoich.items()})
        r.bounds = bounds[rid]
    return m


def parallel_model() -> Model:
    return _model(
        {"IN": {"A": 1}, "R1": {"A": -1, "B": 1}, "R2": {"A": -1, "B": 1}, "OUT": {"B": -1}},
        {"IN": (0, 5), "R1": (0, 5), "R2": (0, 5), "OUT": (0, 10)},
        ["A", "B"],
    )


# --------------------------------------------------------------------------- #
# selection of the draws
# --------------------------------------------------------------------------- #
def test_select_keeps_all_draws_when_there_are_few():
    assert select_crhmc_draws([3, 4, 5, 2], 20).tolist() == list(range(14))
    assert select_crhmc_draws([3, 4, 5, 2], 14).tolist() == list(range(14))


def test_select_shares_the_quota_between_the_chains():
    n_draws = [100, 100, 100, 100]
    cols = select_crhmc_draws(n_draws, 10)
    assert cols.size == 10 and np.all(np.diff(cols) > 0)
    per_chain = np.bincount(cols // 100, minlength=4)
    assert per_chain.tolist() == [2, 2, 3, 3]  # equal draws: the later chains get the extra ones


def test_select_gives_a_short_chain_all_its_draws():
    cols = select_crhmc_draws([2, 50, 50, 50], 12)
    per_chain = np.bincount(np.searchsorted([2, 52, 102], cols, side="right"), minlength=4)
    assert per_chain[0] == 2 and per_chain.sum() == 12
    assert per_chain.max() - per_chain[1:].min() <= 1


def test_select_with_fewer_samples_than_chains_uses_the_last_chains():
    cols = select_crhmc_draws([10, 10, 10, 10], 2)
    assert cols.size == 2 and np.all(cols >= 20)


def test_select_skips_a_chain_without_draws_and_spreads_evenly():
    cols = select_crhmc_draws([0, 10, 10, 10], 6)
    assert cols.size == 6 and np.all(cols < 30)
    # evenly spaced within a chain: two draws of ten are the 3rd and 8th
    assert select_crhmc_draws([10], 2).tolist() == [2, 7]


def test_select_returns_exactly_the_requested_number():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n_draws = rng.integers(0, 40, size=4)
        n = int(rng.integers(1, 120))
        cols = select_crhmc_draws(n_draws, n)
        assert cols.size == min(n, n_draws.sum())
        assert len(set(cols.tolist())) == cols.size and np.all(np.diff(cols) > 0)


# --------------------------------------------------------------------------- #
# option and model checks (no solver needed)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_samples": 0},
        {"n_samples": 1.5},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": 1.5},
        {"max_time": 0},
        {"max_time": True},
        {"n_workers": 0},
        {"max_step": 0},
        {"threads": 0},
        {"threads": float("inf")},
        {"min_flux_width": -1},
        {"min_flux_width": float("nan")},
        {"solver_threshold": -1},
        {"run_parallel": "yes"},
        {"solver_build": "gpu"},
        {"fallback": 1},
        {"flux_bounds": np.zeros((3, 2))},
        {"flux_bounds": np.array([[1.0, 0.0]] * 4)},
        {"flux_bounds": np.full((4, 2), np.inf)},
    ],
)
def test_invalid_options_raise_value_error(kwargs):
    with pytest.raises(ValueError, match="sample_crhmc"):
        sample_crhmc(parallel_model(), **{"n_samples": 10, **kwargs})


def test_reversed_bounds_raise_value_error():
    m = parallel_model()
    m.reactions.R1.bounds = (1, 2)
    m.reactions.R1._lower_bound = 3  # bypass the checks of cobra
    with pytest.raises(ValueError, match="lower bound above"):
        sample_crhmc(m, 10)


def test_unbounded_reactions_raise_sampling_error():
    m = parallel_model()
    m.reactions.OUT.bounds = (0, float("inf"))
    with pytest.raises(SamplingError, match="finite"):
        sample_crhmc(m, 10)


@requires_solver
def test_an_infeasible_model_raises_sampling_error():
    m = parallel_model()
    m.reactions.IN.bounds = (0, 1)
    m.reactions.OUT.bounds = (2, 10)
    with pytest.raises(SamplingError, match="no feasible"):
        sample_crhmc(m, 10, min_flux_width=0)


def test_missing_solver_raises_sampling_error(monkeypatch):
    def fail(*a, **k):
        raise ps.SolverNotAvailable("none here")

    monkeypatch.setattr(crhmc_module, "load_library", fail)
    with pytest.raises(SamplingError, match="not available"):
        sample_crhmc(parallel_model(), 10, min_flux_width=0)


def test_crhmc_options_are_refused_for_other_methods():
    with pytest.raises(TypeError, match="crhmc"):
        random_sampling(parallel_model(), 10, method="achr", max_time=5)


def test_unknown_method_message_lists_crhmc():
    with pytest.raises(ValueError, match="crhmc"):
        random_sampling(parallel_model(), 10, method="nope")


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
@requires_solver
def test_parallel_reactions_are_sampled_uniformly():
    m = parallel_model()
    x, info = sample_crhmc(m, 2000, seed=3, min_flux_width=0)
    assert isinstance(info, CRHMCInfo)
    assert x.shape == (4, 2000)
    ids = [r.id for r in m.reactions]
    r1, r2 = x[ids.index("R1")], x[ids.index("R2")]
    # R1 + R2 = IN <= 5 with R1, R2 >= 0 and OUT free to match: the triangle with legs 5, uniform
    assert np.all(r1 >= -1e-8) and np.all(r2 >= -1e-8) and np.all(r1 + r2 <= 5 + 1e-8)
    assert np.allclose(m.metabolites.A.constraint.lb, 0)
    s = np.array([[1, -1, -1, 0], [0, 1, 1, -1]], dtype=float)
    assert np.max(np.abs(s @ x)) < 1e-6
    # the triangle with legs 5: mean 5/3, variance 25/18, covariance -25/36
    assert r1.mean() == pytest.approx(5 / 3, abs=0.12)
    assert r1.std() == pytest.approx(np.sqrt(25 / 18), abs=0.1)
    assert np.corrcoef(r1, r2)[0, 1] == pytest.approx(-0.5, abs=0.07)
    assert info.dimension == 2 and info.fixed_rxns == [] and info.thin_free_rxns == []
    assert info.terminate == [1] and info.terminate_reason == ["samples"]
    assert info.rhat_max < 1.05
    assert info.n_returned.sum() == 2000 and info.n_samples_drawn >= 2000
    assert info.fva_time == 0 and info.flux_bounds is None
    assert info.solver_build in ("serial", "openmp") and info.seed == 3


@requires_solver
def test_a_fixed_reaction_stays_constant():
    m = _model(
        {"IN": {"A": 1}, "R1": {"A": -1, "B": 1}, "R2": {"A": -1, "B": 1}, "OUT": {"B": -1}, "FIX": {"C": 1}, "FIXOUT": {"C": -1}},
        {"IN": (0, 10), "R1": (0, 10), "R2": (0, 10), "OUT": (0, 20), "FIX": (700, 700), "FIXOUT": (0, 1000)},
        ["A", "B", "C"],
    )
    x, info = sample_crhmc(m, 300, seed=1, min_flux_width=1e-6)
    ids = [r.id for r in m.reactions]
    # FIX has equal bounds and is fixed by the presolve; FIXOUT is wide but coupled to it, a range of zero by FVA
    assert info.fixed_rxns == ["FIXOUT"]
    assert np.all(x[ids.index("FIX")] == 700) and np.all(x[ids.index("FIXOUT")] == 700)
    assert np.std(x[ids.index("R1")]) > 0.5


@requires_solver
def test_a_thin_reaction_is_fixed_and_the_others_are_sampled():
    m = _model(
        {"IN": {"A": 1}, "R1": {"A": -1, "B": 1}, "R2": {"A": -1, "B": 1}, "OUT": {"B": -1}, "TH": {"C": 1}, "SINK": {"C": -1}},
        {"IN": (0, 10), "R1": (0, 10), "R2": (0, 10), "OUT": (0, 20), "TH": (0, 1e-8), "SINK": (0, 10)},
        ["A", "B", "C"],
    )
    x, info = sample_crhmc(m, 300, seed=2)
    ids = [r.id for r in m.reactions]
    assert "TH" in info.fixed_rxns and "SINK" in info.fixed_rxns
    assert np.ptp(x[ids.index("TH")]) == 0
    assert np.std(x[ids.index("R1")]) > 0.5
    assert info.flux_bounds is not None and list(info.flux_bounds.columns) == ["minimum", "maximum"]
    assert info.fva_time > 0


@requires_solver
def test_given_flux_bounds_skip_the_first_flux_variability_analysis():
    m = parallel_model()
    _, first = sample_crhmc(m, 100, seed=1)
    assert first.flux_bounds is not None and first.fva_time > 0
    _, second = sample_crhmc(m, 100, seed=1, flux_bounds=first.flux_bounds)
    assert second.fva_time == 0 or second.fva_time < first.fva_time


@requires_solver
def test_without_min_flux_width_a_thin_reaction_is_sampled_exactly():
    m = _model(
        {"IN": {"A": 1}, "R1": {"A": -1, "B": 1}, "OUT": {"B": -1}, "TH": {"C": 1}, "SINK": {"C": -1}},
        {"IN": (0, 10), "R1": (0, 10), "OUT": (0, 10), "TH": (0, 1e-3), "SINK": (0, 10)},
        ["A", "B", "C"],
    )
    x, info = sample_crhmc(m, 400, seed=4, min_flux_width=0)
    ids = [r.id for r in m.reactions]
    assert info.fixed_rxns == []
    th = x[ids.index("TH")]
    assert th.min() >= -1e-9 and th.max() <= 1e-3 + 1e-9 and np.std(th) > 1e-4


def _enzyme_model() -> Model:
    # U = 1e-7 * R1 stays free: it is coupled to a wide reaction. IN <= 5 gives U a range of 5e-7, clearly below the
    # default min_flux_width of 1e-6
    m = _model(
        {"IN": {"A": 1}, "R1": {"A": -1, "B": 1, "E": -1e-7}, "OUT": {"B": -1}, "U": {"E": 1}, "R2": {"A": -1, "B": 1}},
        {"IN": (0, 5), "R1": (0, 10), "OUT": (0, 20), "U": (0, 10), "R2": (0, 10)},
        ["A", "B", "E"],
    )
    return m


@requires_solver
def test_a_coupled_thin_reaction_stays_free():
    m = _enzyme_model()
    x, info = sample_crhmc(m, 300, seed=1)
    ids = [r.id for r in m.reactions]
    assert info.thin_free_rxns == ["U"] and "U" not in info.fixed_rxns
    assert np.allclose(x[ids.index("U")], 1e-7 * x[ids.index("R1")], atol=1e-12, rtol=1e-4)
    assert not info.fallback


@requires_solver
def test_fallback_fixes_the_thin_reactions_after_a_numerical_failure(monkeypatch):
    m = _enzyme_model()
    real = crhmc_module._sampler.sample
    calls = []

    def flaky(problem, n, opts):
        calls.append(1)
        if len(calls) == 1:
            raise PolytopeNumerical("the central path failed")
        return real(problem, n, opts)

    monkeypatch.setattr(crhmc_module._sampler, "sample", flaky)
    with pytest.warns(SamplingWarning, match="fixed in total"):
        x, info = sample_crhmc(m, 200, seed=1)
    assert info.fallback and "central path" in info.fallback_reason
    assert "U" in info.fixed_rxns and info.thin_free_rxns == []
    assert x.shape == (5, 200)


@requires_solver
def test_fallback_after_draws_that_miss_the_mass_balances(monkeypatch):
    m = _enzyme_model()
    real = crhmc_module._sampler.sample
    calls = []

    def corrupt(problem, n, opts):
        out = real(problem, n, opts)
        calls.append(1)
        if len(calls) == 1:
            out.samples = out.samples + 1.0
        return out

    monkeypatch.setattr(crhmc_module._sampler, "sample", corrupt)
    with pytest.warns(SamplingWarning):
        _, info = sample_crhmc(m, 100, seed=1)
    assert info.fallback and "mass balances" in info.fallback_reason


@requires_solver
def test_without_fallback_a_failure_raises(monkeypatch):
    def fail(problem, n, opts):
        raise PolytopeNumerical("the central path failed")

    monkeypatch.setattr(crhmc_module._sampler, "sample", fail)
    with pytest.raises(SamplingError, match="switched off"):
        sample_crhmc(_enzyme_model(), 100, seed=1, fallback=False)


@requires_solver
def test_both_reasons_are_reported_when_the_second_run_fails_too(monkeypatch):
    def fail(problem, n, opts):
        raise PolytopeNumerical("the central path failed")

    monkeypatch.setattr(crhmc_module._sampler, "sample", fail)
    with pytest.warns(SamplingWarning), pytest.raises(SamplingError, match="First run.*Second run"):
        sample_crhmc(_enzyme_model(), 100, seed=1)


@requires_solver
def test_the_same_seed_gives_the_same_draws_and_other_seeds_differ():
    m = parallel_model()
    a, _ = sample_crhmc(m, 200, seed=5, min_flux_width=0, max_step=300)
    b, _ = sample_crhmc(m, 200, seed=5, min_flux_width=0, max_step=300)
    c, _ = sample_crhmc(m, 200, seed=6, min_flux_width=0, max_step=300)
    d, info = sample_crhmc(m, 200, min_flux_width=0, max_step=300)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(a, d)
    assert isinstance(info.seed, int)


@requires_solver
def test_stopping_at_max_step_warns_and_reports_the_reason():
    with pytest.warns(SamplingWarning, match="maxStep"):
        x, info = sample_crhmc(parallel_model(), 10**6, seed=1, min_flux_width=0, max_step=200)
    assert info.terminate == [2] and info.terminate_reason == ["maxStep"]
    assert x.shape[1] < 10**6 and x.shape[1] == info.n_returned.sum()


@requires_solver
def test_exactly_the_requested_number_of_columns_is_returned():
    for n in (1, 3, 77):
        x, info = sample_crhmc(parallel_model(), n, seed=1, min_flux_width=0)
        assert x.shape[1] == n and info.n_returned.sum() == n


# --------------------------------------------------------------------------- #
# random_sampling
# --------------------------------------------------------------------------- #
@requires_solver
def test_random_sampling_with_crhmc_returns_a_flux_sampling_result():
    m = parallel_model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = random_sampling(m, 150, method="crhmc", seed=2, min_flux_width=0)
    assert isinstance(res, FluxSamplingResult) and res.method == "crhmc"
    assert res.samples.shape == (150, 4)
    assert list(res.samples.columns) == [r.id for r in m.reactions]
    assert res.n_dimensions == 2 and isinstance(res.info, CRHMCInfo)
    assert np.max(np.abs(res.samples["IN"] - res.samples["R1"] - res.samples["R2"])) < 1e-6


@requires_solver
def test_random_sampling_warns_about_thinning_and_warmup_and_maps_n_proc():
    with pytest.warns(UserWarning, match="thinning"):
        res = random_sampling(parallel_model(), 100, method="crhmc", seed=2, thinning=5, min_flux_width=0, n_proc=2)
    assert len(res.info.terminate) == 2
    assert res.info.n_returned.size == 8


# --------------------------------------------------------------------------- #
# errors, flux variability analysis, single point
# --------------------------------------------------------------------------- #
def test_a_model_without_reactions_raises_value_error():
    with pytest.raises(ValueError, match="no reactions"):
        sample_crhmc(Model("empty"), 10)


@requires_solver
def test_every_error_of_the_sampler_becomes_a_sampling_error(monkeypatch):
    for exc in (AssertionError(), IndexError("out of range"), OverflowError("cannot convert float infinity")):
        def fail(problem, n, opts, exc=exc):
            raise exc

        monkeypatch.setattr(crhmc_module._sampler, "sample", fail)
        with pytest.raises(SamplingError, match="sampler failed") as info:
            sample_crhmc(parallel_model(), 10, min_flux_width=0, fallback=False)
        assert info.value.__cause__ is exc


@requires_solver
def test_keyboard_interrupt_is_not_wrapped(monkeypatch):
    def interrupt(problem, n, opts):
        raise KeyboardInterrupt

    monkeypatch.setattr(crhmc_module._sampler, "sample", interrupt)
    with pytest.raises(KeyboardInterrupt):
        sample_crhmc(parallel_model(), 10, min_flux_width=0)


@requires_solver
def test_bounds_beyond_the_clip_of_the_sampler_give_a_sampling_error():
    m = _model({"IN": {"A": 1}, "OUT": {"A": -1}}, {"IN": (2e7, 3e7), "OUT": (2e7, 3e7)}, ["A"])
    with pytest.raises(SamplingError, match="beyond"):
        sample_crhmc(m, 10, min_flux_width=0)


@requires_solver
def test_draws_that_are_not_finite_start_the_fallback(monkeypatch):
    real = crhmc_module._sampler.sample
    calls = []

    def nan_draws(problem, n, opts):
        out = real(problem, n, opts)
        calls.append(1)
        if len(calls) == 1:
            out.samples = out.samples.copy()
            out.samples[0, 0] = np.nan
        return out

    monkeypatch.setattr(crhmc_module._sampler, "sample", nan_draws)
    with pytest.warns(SamplingWarning):
        _, info = sample_crhmc(_enzyme_model(), 100, seed=1)
    assert info.fallback and "not finite" in info.fallback_reason


def _work_copy(model):
    work = set_raven_tolerance(model.copy())
    for met in work.metabolites:
        met.constraint.lb = met.constraint.ub = 0.0
    return work


@requires_solver
def test_flux_ranges_equal_those_of_cobra_and_a_failed_program_gives_nan():
    from cobra.flux_analysis import flux_variability_analysis

    model = parallel_model()
    fva = crhmc_module._Fva(_work_copy(model), True)
    own = fva.ranges()
    ref_model = _work_copy(model)
    ref_model.objective = {ref_model.reactions[0]: 0.0}
    ref = flux_variability_analysis(ref_model, fraction_of_optimum=0.0, processes=1)
    assert np.allclose(own, ref[["minimum", "maximum"]].to_numpy(), atol=1e-9)
    assert np.allclose(fva.ranges([1, 3]), own[[1, 3]])
    # replaced bounds: R1 + R2 = IN <= 1 with OUT >= 2 has no feasible flux, which gives NaN instead of an exception
    lb = np.array([0.0, 0.0, 0.0, 2.0])
    ub = np.array([1.0, 5.0, 5.0, 10.0])
    assert np.all(np.isnan(fva.ranges(None, lb, ub)))
    assert np.allclose(fva.ranges(), own)  # the model keeps its own bounds and no objective


@requires_solver
def test_a_stored_zero_coefficient_does_not_change_the_result():
    m = parallel_model()
    m.reactions.R1.add_metabolites({m.metabolites.B: 1.0})  # R1 already has it: now 2
    m.reactions.R1.add_metabolites({m.metabolites.B: -1.0})  # back to 1
    s = crhmc_module._stoichiometry(m)
    assert s.nnz == 6


@requires_solver
def test_a_single_point_domain_reports_rhat_one_and_no_effective_sample_size():
    m = _model({"IN": {"A": 1}, "OUT": {"A": -1}}, {"IN": (2, 2), "OUT": (2, 2)}, ["A"])
    with pytest.warns(SamplingWarning, match="single point"):
        x, info = sample_crhmc(m, 20)
    assert np.allclose(x, 2) and x.shape[1] == 1
    assert info.rhat_max == 1.0 and info.ess.size == 0


@requires_solver
def test_the_pool_of_the_flux_variability_analysis_gives_the_same_ranges_and_falls_back(monkeypatch):
    monkeypatch.setattr(crhmc_module, "_POOL_MIN_REACTIONS", 1)
    monkeypatch.setattr(crhmc_module, "_POOL_MIN_REACTIONS_STARTED", 1)
    monkeypatch.setattr(crhmc_module, "available_cpus", lambda: 2)
    model = parallel_model()
    serial = crhmc_module._Fva(_work_copy(model), False).ranges()
    fva = crhmc_module._Fva(_work_copy(model), True)
    sizes = []
    real = crhmc_module.concurrent.futures.ProcessPoolExecutor

    def spy(processes, *a, **k):
        sizes.append(processes)
        return real(processes, *a, **k)

    monkeypatch.setattr(crhmc_module.concurrent.futures, "ProcessPoolExecutor", spy)
    assert np.allclose(fva.ranges(), serial, atol=1e-8)
    assert sizes == [2]  # the cores of the process, not those of the machine

    def fail(*a, **k):
        raise OSError("no pool")

    monkeypatch.setattr(crhmc_module.concurrent.futures, "ProcessPoolExecutor", fail)
    with pytest.warns(SamplingWarning, match="one process"):
        assert np.allclose(fva.ranges(), serial, atol=1e-8)  # one after the other


@requires_solver
@pytest.mark.parametrize("task", ["pool_task_exits", "pool_task_key_error"])
def test_a_pool_process_that_dies_or_a_task_that_fails_does_not_hang_the_analysis(monkeypatch, task):
    import polytope_worker_targets as t

    monkeypatch.setattr(crhmc_module, "_POOL_MIN_REACTIONS", 1)
    monkeypatch.setattr(crhmc_module, "_POOL_MIN_REACTIONS_STARTED", 1)
    monkeypatch.setattr(crhmc_module, "available_cpus", lambda: 2)
    monkeypatch.setattr(crhmc_module, "_pool_task", getattr(t, task))
    model = parallel_model()
    serial = crhmc_module._Fva(_work_copy(model), False).ranges()
    with pytest.warns(SamplingWarning, match="one process"):
        out = crhmc_module._Fva(_work_copy(model), True).ranges()
    assert np.allclose(out, serial, atol=1e-8)


@requires_solver
def test_the_pool_is_not_used_in_a_daemonic_process_and_gives_the_ranges():
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        out, messages = pool.apply(_ranges_in_daemon)
    assert np.allclose(out, crhmc_module._Fva(_work_copy(parallel_model()), False).ranges(), atol=1e-8)
    assert any("daemonic" in m for m in messages)


def _ranges_in_daemon():
    import warnings as w

    crhmc_module._POOL_MIN_REACTIONS = crhmc_module._POOL_MIN_REACTIONS_STARTED = 1
    crhmc_module.available_cpus = lambda: 2
    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        out = crhmc_module._Fva(_work_copy(parallel_model()), True).ranges()
    return out, [str(c.message) for c in caught]


def test_a_script_without_a_main_guard_is_refused_while_a_child_imports_it(monkeypatch):
    import multiprocessing

    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(SamplingError, match="__main__"):
        sample_crhmc(parallel_model(), 10)


def test_the_pool_threshold_is_larger_where_processes_are_started(monkeypatch):
    monkeypatch.setattr(crhmc_module.multiprocessing, "get_start_method", lambda *a, **k: "fork")
    assert crhmc_module._pool_threshold() == 100
    for method in ("spawn", "forkserver"):
        monkeypatch.setattr(crhmc_module.multiprocessing, "get_start_method", lambda *a, _m=method, **k: _m)
        assert crhmc_module._pool_threshold() == 700


@requires_solver
def test_flux_ranges_are_scaled_maxima_first_and_never_cross(monkeypatch):
    model = parallel_model()
    model.solver = "glpk"  # Gurobi solves the maximum and the minimum of one reaction after the other
    model = _work_copy(model)
    fva = crhmc_module._Fva(model, False)
    seen = []
    real = model.slim_optimize

    def spy(*a, **k):
        coefs = model.solver.objective.expression.as_coefficients_dict()
        nz = {v.name: float(c) for v, c in coefs.items() if c != 0}
        seen.append((model.solver.objective.direction, nz))
        return real(*a, **k)

    monkeypatch.setattr(model, "slim_optimize", spy)
    out = fva.ranges([1, 2])
    k = crhmc_module._OBJECTIVE_SCALE
    expected = [("R1", 1.0), ("R2", 1.0), ("R1", -1.0), ("R2", -1.0)]  # GLPK: all maxima, then all minima
    assert len(seen) == 4
    for (direction, nz), (rid, sign) in zip(seen, expected, strict=True):
        assert direction == "max"
        assert nz == {rid: sign * k, model.reactions.get_by_id(rid).reverse_id: -sign * k}
    assert np.all(out[:, 1] >= out[:, 0])


@requires_solver
def test_ranges_that_cross_by_noise_are_made_equal_and_flux_bounds_round_trip(monkeypatch):
    real = crhmc_module._ranges_chunk

    def noisy(*a, **k):
        out, n = real(*a, **k)
        out[:, 1] = out[:, 0] - 1e-12  # every maximum a little below its minimum
        return out, n

    monkeypatch.setattr(crhmc_module, "_ranges_chunk", noisy)
    fva = crhmc_module._Fva(_work_copy(parallel_model()), False)
    out = fva.ranges()
    assert np.all(out[:, 1] >= out[:, 0])
    monkeypatch.undo()
    crossing = np.array([[0.0, 5.0 - 1e-12], [0.0, 5.0], [0.0, 5.0], [1e-12, 0.0]])
    x, info = sample_crhmc(parallel_model(), 20, flux_bounds=crossing, seed=1, max_time=30)
    assert x.shape[1] > 0
    x2, _ = sample_crhmc(parallel_model(), 20, flux_bounds=info.flux_bounds, seed=1, max_time=30)
    assert x2.shape[1] > 0
    with pytest.raises(ValueError, match="above the maximal"):
        sample_crhmc(parallel_model(), 20, flux_bounds=np.array([[0.0, 5.0], [0.0, 5.0], [0.0, 5.0], [1.0, 0.0]]))


@requires_solver
def test_the_flux_variability_time_does_not_contain_the_range_checks():
    work = _work_copy(parallel_model())
    fva = crhmc_module._Fva(work, False)
    fva.ranges()
    t = fva.time
    with fva.session(np.array([0.0, 0, 0, 0]), np.array([5.0, 5, 5, 10]), [0, 1]) as solve_end:
        for _ in range(5):
            solve_end(0, 1)
    assert fva.time == t


@requires_solver
def test_the_range_check_programs_use_the_scaled_objective(monkeypatch):
    work = _work_copy(parallel_model())
    fva = crhmc_module._Fva(work, False)
    seen = []
    original = fva._set_coefficients
    monkeypatch.setattr(fva, "_set_coefficients", lambda c: (seen.append(dict(c)), original(c))[1])
    with fva.session(np.array([0.0, 0, 0, 0]), np.array([5.0, 5, 5, 10]), [0, 1]) as solve_end:
        solve_end(0, 1)
        solve_end(1, -1)
    assert seen[0] == {0: crhmc_module._OBJECTIVE_SCALE}
    assert seen[2] == {1: -crhmc_module._OBJECTIVE_SCALE}
    fb = fva.ranges()
    idx = np.array([0, 1])
    loss = crhmc_module._range_loss(fva, np.zeros(4), np.array([5.0, 5, 5, 10]), idx, fb[idx], np.full(2, 1e-6), False)
    assert np.all(loss <= 1e-6)


@requires_solver
def test_an_error_of_the_flux_variability_stage_is_a_sampling_error_and_a_memory_error_is_not(monkeypatch):
    def broken(*a, **k):
        raise KeyError("r_0001")

    monkeypatch.setattr(crhmc_module._Fva, "ranges", broken)
    with pytest.raises(SamplingError, match="flux variability analysis failed.*r_0001"):
        sample_crhmc(parallel_model(), 20)

    def no_memory(*a, **k):
        raise MemoryError

    monkeypatch.setattr(crhmc_module._Fva, "ranges", no_memory)
    with pytest.raises(MemoryError):
        sample_crhmc(parallel_model(), 20)


@requires_solver
def test_a_memory_error_of_the_sampler_is_not_wrapped(monkeypatch):
    def no_memory(*a, **k):
        raise MemoryError

    monkeypatch.setattr(crhmc_module._sampler, "sample", no_memory)
    with pytest.raises(MemoryError):
        sample_crhmc(parallel_model(), 20)


@requires_solver
def test_verified_ends_skip_programs_and_keep_the_ranges():
    model = parallel_model()
    plain = crhmc_module._Fva(_work_copy(model), False)
    verified = crhmc_module._Fva(_work_copy(model), False)
    exact = plain.ranges()
    closed = verified.ranges(verify=True)
    assert np.allclose(closed, exact, atol=2e-9)
    assert plain.n_solved == 8 and verified.n_solved < plain.n_solved
    # the ends that are closed are the model bounds themselves
    bounds = np.array([[0, 5], [0, 5], [0, 5], [0, 10]], dtype=float)
    reached = np.isclose(closed, bounds, atol=1e-12)
    assert reached.sum() > 0 and np.all(np.isclose(closed[reached], bounds[reached], atol=0))


@requires_solver
def test_verified_ends_leave_the_sets_of_fixed_reactions_unchanged():
    m = _enzyme_model()
    base_x, base = sample_crhmc(m, 50, seed=1)
    assert base.fixed_rxns is not None
    work = _work_copy(m)
    r1 = crhmc_module._Fva(work, False).ranges()
    r2 = crhmc_module._Fva(_work_copy(m), False).ranges(verify=True)
    assert np.array_equal(r1[:, 1] - r1[:, 0] < 1e-6, r2[:, 1] - r2[:, 0] < 1e-6)


@requires_solver
def test_the_memory_limit_is_shared_between_the_workers_and_validated(monkeypatch):
    seen = []
    real = crhmc_module._sampler.sample

    def spy(problem, n, opts):
        seen.append((opts.n_workers, opts.memory_storage.memory_limit))
        return real(problem, n, opts)

    monkeypatch.setattr(crhmc_module._sampler, "sample", spy)
    sample_crhmc(parallel_model(), 10, seed=1, max_time=20, memory_limit=8e6)
    assert seen == [(1, 8e6)]
    for bad in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="memory_limit"):
            sample_crhmc(parallel_model(), 10, memory_limit=bad)
    # the share of one of four workers is a quarter of the limit
    captured = {}

    def capture(problem, n, opts):
        captured["limit"] = opts.memory_storage.memory_limit
        raise RuntimeError("stop")

    monkeypatch.setattr(crhmc_module._sampler, "sample", capture)
    with pytest.raises(SamplingError):
        sample_crhmc(parallel_model(), 10, n_workers=4, memory_limit=8e6)
    assert captured["limit"] == 2e6


@requires_solver
def test_a_blocked_reaction_that_takes_range_is_freed_and_the_other_blocked_reactions_stay_fixed():
    # T carries 1e-7 times the flux of IN, but its range was reported as zero, so it counts as blocked; Z1 and Z2 are
    # blocked for real; IN2 has a range of 1e-7 and nothing coupled to it
    m = _model(
        {
            "IN": {"A": 1e-7},
            "T": {"A": -1.0},
            "P": {"B": 1},
            "Q": {"B": -1},
            "Z1": {"C1": 1},
            "Z2": {"C2": 1},
            "IN2": {"D": 1},
            "OUT2": {"D": -1},
        },
        {"IN": (0, 1), "T": (0, 5), "P": (0, 1), "Q": (0, 1), "Z1": (0, 5), "Z2": (0, 5), "IN2": (0, 1e-7), "OUT2": (0, 1)},
        ["A", "B", "C1", "C2", "D"],
    )
    ids = [r.id for r in m.reactions]
    lb = np.array([r.lower_bound for r in m.reactions])
    ub = np.array([r.upper_bound for r in m.reactions])
    fb = np.array([[0, 1], [0, 0], [0, 1], [0, 1], [0, 0], [0, 0], [0, 1e-7], [0, 1e-7]], dtype=float)
    fva = crhmc_module._Fva(_work_copy(m), False)
    lb_s, ub_s, fixed, thin_free = crhmc_module._fix_thin_reactions(fva, lb, ub, fb, 1e-6)
    assert [ids[i] for i in fixed] == ["Z1", "Z2"] or set(ids[i] for i in fixed) >= {"Z1", "Z2"}
    assert "T" not in [ids[i] for i in fixed]
    assert "T" in [ids[i] for i in thin_free]
    assert ub_s[ids.index("T")] > lb_s[ids.index("T")]
    assert ub_s[ids.index("Z1")] == lb_s[ids.index("Z1")]


@requires_solver
def test_the_blocked_reactions_stay_fixed_when_a_loss_of_range_is_not_found_again(monkeypatch):
    # the first check reports a loss that no later check finds, as a program at the edge of its tolerance does
    m = _model(
        {"P": {"B": 1}, "Q": {"B": -1}, "Z1": {"C1": 1}, "Z2": {"C2": 1}, "IN2": {"D": 1}, "OUT2": {"D": -1}},
        {"P": (0, 1), "Q": (0, 1), "Z1": (0, 5), "Z2": (0, 5), "IN2": (0, 1e-7), "OUT2": (0, 1)},
        ["B", "C1", "C2", "D"],
    )
    ids = [r.id for r in m.reactions]
    lb = np.array([r.lower_bound for r in m.reactions])
    ub = np.array([r.upper_bound for r in m.reactions])
    fb = np.array([[0, 1], [0, 1], [0, 0], [0, 0], [0, 1e-7], [0, 1e-7]], dtype=float)
    calls = []

    def range_loss(fva, lbf, ubf, part, fb0, tol, any_only):
        calls.append(any_only)
        # a loss in the full checks (with and without the thin reactions), none in the search for the cause
        return np.zeros(len(part)) if any_only else np.asarray(tol) * 1.2

    monkeypatch.setattr(crhmc_module, "_range_loss", range_loss)
    fva = crhmc_module._Fva(_work_copy(m), False)
    _, _, fixed, _ = crhmc_module._fix_thin_reactions(fva, lb, ub, fb, 1e-6)
    assert {"Z1", "Z2"} <= {ids[i] for i in fixed}
    assert calls.count(False) < 6


def test_the_culprits_of_a_blocked_set_are_found_one_after_the_other():
    calls = []

    def loses(part):
        calls.append(len(part))
        return bool({3, 11} & set(part.tolist()))  # two reactions that take range

    got = crhmc_module._blocked_culprits(np.arange(20), loses)
    assert sorted(got.tolist()) == [3, 11]
    assert len(calls) < 25
    assert crhmc_module._blocked_culprits(np.arange(5), lambda part: False).size == 0


@requires_solver
def test_a_program_that_fails_is_solved_again_with_another_scale_and_the_timeout_is_restored(monkeypatch):
    model = _work_copy(parallel_model())
    fva = crhmc_module._Fva(model, False)
    exact = fva.ranges([3])
    scales = []
    real = model.slim_optimize
    state = {"n": 0}

    def flaky(*a, **k):
        coefs = model.solver.objective.expression.as_coefficients_dict()
        scales.append(max(abs(float(c)) for c in coefs.values()))
        state["n"] += 1
        return math.nan if state["n"] == 1 else real(*a, **k)  # the first program stalls

    monkeypatch.setattr(model, "slim_optimize", flaky)
    before = model.solver.configuration.timeout
    out = fva.ranges([3])
    assert np.allclose(out, exact, atol=1e-9)
    assert scales[:2] == [crhmc_module._OBJECTIVE_SCALE, crhmc_module._OBJECTIVE_SCALES_RETRY[0]]
    assert model.solver.configuration.timeout == before


# --------------------------------------------------------------------------- #
# the default method of random_sampling
# --------------------------------------------------------------------------- #
@requires_solver
def test_random_sampling_without_a_method_runs_crhmc():
    m = parallel_model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = random_sampling(m, 100, seed=4, min_flux_width=0)
        explicit = random_sampling(m, 100, method="crhmc", seed=4, min_flux_width=0)
    assert default.method == "crhmc" and isinstance(default.info, CRHMCInfo)
    np.testing.assert_array_equal(default.samples.to_numpy(), explicit.samples.to_numpy())


@requires_solver
def test_random_sampling_default_warns_about_thinning_like_crhmc():
    with pytest.warns(UserWarning, match="thinning"):
        res = random_sampling(parallel_model(), 50, seed=4, thinning=5, min_flux_width=0)
    assert res.method == "crhmc"


def _without_solver(monkeypatch, tmp_path):
    monkeypatch.setenv(ps.ENV_SOLVER_DIR, str(tmp_path))
    monkeypatch.setenv("RAVEN_PYTHON_AUTOFETCH", "0")
    monkeypatch.setattr(ps, "_libraries", {})


def test_random_sampling_default_falls_back_to_achr_without_the_library(monkeypatch, tmp_path):
    _without_solver(monkeypatch, tmp_path)
    m = parallel_model()
    with pytest.warns(SamplingWarning, match="'crhmc' is not available.*'achr'") as record:
        res = random_sampling(m, 20, seed=3, thinning=5)
    assert len([w for w in record if "not available" in str(w.message)]) == 1
    assert res.method == "achr" and res.info is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        achr = random_sampling(m, 20, method="achr", seed=3, thinning=5)
    np.testing.assert_array_equal(res.samples.to_numpy(), achr.samples.to_numpy())


def test_random_sampling_explicit_methods_do_not_fall_back(monkeypatch, tmp_path):
    _without_solver(monkeypatch, tmp_path)
    with pytest.raises(SamplingError):
        random_sampling(parallel_model(), 10, method="crhmc", seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = random_sampling(parallel_model(), 10, method="achr", seed=1, thinning=5)
    assert res.method == "achr"
