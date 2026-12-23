"""Tests for the Python port of the PolytopeSampler layer (``raven_toolbox.analysis._polytope``).

The uniformity checks use polytopes with known moments, as RAVEN's ``tSampling`` does: the cube, a triangle,
a simplex (equality constraint) and the cube with a cut. The draws cannot equal those of MATLAB (a different
random number generator), so correctness is shown statistically; a run of 2000 effective samples has a standard
error of about ``sd / sqrt(2000)`` for the mean of a coordinate, and the tolerances are about four standard errors.
The tests that sample need the solver files (see ``test_polytope_solver.py``).
"""
import os
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from raven_toolbox.analysis._polytope import solver as ps
from raven_toolbox.analysis._polytope.barrier import TwoSidedBarrier, WeightedTwoSidedBarrier
from raven_toolbox.analysis._polytope.diagnostics import effective_sample_size, rhat
from raven_toolbox.analysis._polytope.options import default_options
from raven_toolbox.analysis._polytope.ordering import etree_postorder
from raven_toolbox.analysis._polytope.polytope import (
    Polytope,
    PolytopeInfeasible,
    gmscale,
)
from raven_toolbox.analysis._polytope.sampler import SamplingWarning, sample


def _available() -> bool:
    try:
        ps.load_library(0)
        ps.load_library(4)
        return True
    except ps.SolverNotAvailable:
        return False


requires_solver = pytest.mark.skipif(not _available(), reason="no solver files (set RAVEN_PYTHON_POLYTOPESOLVER)")


def _opts(seed=1, **kw):
    o = default_options()
    o.seed = seed
    o.max_time = 300.0
    for k, v in kw.items():
        setattr(o, k, v)
    return o


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
def test_ess_of_independent_draws_is_close_to_their_number():
    x = np.random.default_rng(0).standard_normal((3, 4000))
    ess = effective_sample_size(x)
    assert ess.shape == (3,)
    assert np.all(ess > 0.8 * 4000) and np.all(ess <= 4000 + 1)


def test_ess_of_an_autoregressive_chain():
    rng = np.random.default_rng(1)
    phi, n = 0.9, 20000
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    expected = n * (1 - phi) / (1 + phi)
    assert effective_sample_size(x[None, :])[0] == pytest.approx(expected, rel=0.3)


def test_ess_of_several_chains_has_the_shape_dimension_by_chain():
    x = np.random.default_rng(2).standard_normal((4, 5, 300))
    assert effective_sample_size(x).shape == (5, 4)


def test_ess_of_a_constant_and_of_a_single_draw():
    assert effective_sample_size(np.ones((1, 100)))[0] == pytest.approx(100, rel=0.01)
    assert effective_sample_size(np.ones((2, 1)))[0] == 1
    assert effective_sample_size(np.zeros((2, 0))).tolist() == [0, 0]


def test_rhat_is_one_for_chains_of_one_distribution_and_large_for_shifted_chains():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 4 * 1000))
    assert np.all(np.abs(rhat(x, [1000] * 4) - 1) < 0.02)
    shifted = x.copy()
    shifted[:, :1000] += 5
    assert np.all(rhat(shifted, [1000] * 4) > 1.5)


def test_rhat_of_a_single_chain_splits_it_and_detects_drift():
    drift = np.linspace(0, 10, 2000)[None, :] + np.random.default_rng(4).standard_normal((1, 2000))
    assert rhat(drift)[0] > 1.5
    assert rhat(np.random.default_rng(5).standard_normal((1, 2000)))[0] < 1.02


def test_rhat_leaves_out_short_chains_and_gives_nan_without_two_chains():
    x = np.random.default_rng(6).standard_normal((2, 3 + 2000 + 1000))
    # the chain of three draws is left out; the other two are cut to the shorter one
    assert np.all(np.isfinite(rhat(x, [3, 2000, 1000])))
    # one chain of at least four draws among several chains is not enough; a lone chain is split in halves
    assert np.all(np.isnan(rhat(x[:, :2003], [3, 2000])))
    assert np.all(np.isnan(rhat(x[:, :6], [3, 3])))
    assert np.all(np.isfinite(rhat(x[:, :2000], [2000])))


def test_rhat_of_a_constant_coordinate_is_one():
    x = np.vstack([np.ones(400), np.random.default_rng(7).standard_normal(400)])
    assert rhat(x, [200, 200])[0] == 1.0


# --------------------------------------------------------------------------- #
# pieces of the presolve
# --------------------------------------------------------------------------- #
def test_barrier_derivatives_match_finite_differences():
    b = TwoSidedBarrier(np.array([0.0, -np.inf, 1.0]), np.array([2.0, 3.0, np.inf]))
    x = np.array([0.7, 0.2, 4.0])
    h = 1e-6

    def phi(z, i):
        return (-np.log(b.ub[i] - z[i]) if np.isfinite(b.ub[i]) else 0.0) - (np.log(z[i] - b.lb[i]) if np.isfinite(b.lb[i]) else 0.0)

    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        assert b.gradient(x)[i] == pytest.approx((phi(x + e, i) - phi(x - e, i)) / (2 * h), rel=1e-5)
        assert b.hessian(x)[i] == pytest.approx((b.gradient(x + e)[i] - b.gradient(x - e)[i]) / (2 * h), rel=1e-4)
        assert b.tensor(x)[i] == pytest.approx((b.hessian(x + e)[i] - b.hessian(x - e)[i]) / (2 * h), rel=1e-4)
    assert b.feasible(x)
    assert not b.feasible(np.array([2.0, 0.0, 2.0]))
    # lanes
    assert b.feasible(np.vstack([x, [5.0, 0.0, 2.0]])).tolist() == [True, False]
    assert b.step_size(x, np.array([1.0, 0.0, 0.0])) == pytest.approx(1.3)
    assert b.step_size(x, np.zeros(3)) == 1e16
    w = WeightedTwoSidedBarrier(b.lb, b.ub, [1.0, 2.0, 3.0])
    assert np.allclose(w.hessian(x)[0], b.hessian(x)[0])
    assert w.hessian(x)[1] == pytest.approx(2 * b.hessian(x)[1])


def test_barrier_center_and_boundary():
    b = TwoSidedBarrier(np.array([0.0, -np.inf, 1.0, -np.inf]), np.array([2.0, 3.0, np.inf, np.inf]))
    assert np.allclose(b.center, [1.0, 3.0 - 1e6, 1.0 + 1e6, 0.0])
    a, rhs = b.boundary(np.array([0.1, 2.9, 1e6, 0.0]))
    assert np.diag(a.toarray()).tolist() == [-1.0, 1.0, -1.0, 1.0]
    assert rhs[0] == 0.0 and rhs[1] == 3.0
    with pytest.raises(ValueError, match="lower bound"):
        TwoSidedBarrier(np.array([1.0]), np.array([1.0]))


def test_gmscale_gives_power_of_two_scales_that_balance_the_matrix():
    a = sp.csr_matrix(np.array([[1.0, 1e6, 0.0], [1e-6, 1.0, 1e3], [0.0, 2.0, 1e-3]]))
    cscale, rscale = gmscale(a, 0.9)
    for s in (cscale, rscale):
        assert np.all(np.log2(s) == np.round(np.log2(s)))
    scaled = sp.diags(1 / rscale) @ a @ sp.diags(1 / cscale)
    nz = np.abs(scaled.data)
    assert nz.max() / nz.min() < np.abs(a.data).max() / np.abs(a.data).min() / 1e3
    # each scaled column has largest element between 1/2 and 1 after the last pass
    col_max = np.asarray(abs(scaled).max(axis=0).todense()).ravel()
    assert np.all(col_max <= 1.0 + 1e-12) and np.all(col_max >= 0.5 - 1e-12)


def test_gmscale_allows_empty_rows_and_columns():
    a = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    cscale, rscale = gmscale(a, 0.9)
    assert np.all(np.isfinite(cscale)) and np.all(np.isfinite(rscale))


def test_etree_postorder_is_a_permutation_and_children_precede_parents():
    # the pattern of a path plus a star: elimination tree is a chain
    n = 8
    h = sp.diags([np.ones(n - 1), 2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csc")
    q = etree_postorder(h)
    assert sorted(q.tolist()) == list(range(n))
    assert q.tolist() == list(range(n))
    star = sp.csc_matrix(np.eye(5) + np.diag(np.ones(4), 1) * 0)
    star = sp.csc_matrix(sp.bmat([[sp.identity(4), np.ones((4, 1))], [np.ones((1, 4)), sp.identity(1)]]))
    q = etree_postorder(star)
    assert q.tolist()[-1] == 4  # the root comes last


# --------------------------------------------------------------------------- #
# preparing a polytope
# --------------------------------------------------------------------------- #
@requires_solver
def test_polytope_of_a_cube_has_its_centre_in_the_middle():
    p = Polytope({"lb": np.zeros(3), "ub": np.ones(3)}, _opts())
    assert p.n == 3 and p.A.shape[0] == 0
    z = p.T @ p.center + p.y
    assert np.allclose(z, 0.5, atol=1e-6)


@requires_solver
def test_polytope_with_inequality_adds_a_slack_variable():
    # x + y <= 1, x, y >= 0: the triangle; its centre is the Lewis centre inside it
    p = Polytope({"aineq": sp.csr_matrix([[1.0, 1.0]]), "bineq": np.array([1.0]), "lb": np.zeros(2), "ub": np.full(2, 5.0)}, _opts())
    z = p.T @ p.center + p.y
    assert z.shape == (2,)
    assert 0 < z[0] < 1 and 0 < z[1] < 1 and z.sum() < 1
    assert p.n == 3 and p.A.shape[0] == 1  # x, y and the slack, one equality
    assert p.n - p.A.shape[0] == 2


@requires_solver
def test_polytope_removes_variables_that_are_fixed_by_the_bounds_and_by_the_constraints():
    # x0 = 2 through lb == ub; x1 + x2 = 1 with x1, x2 in [0, 1]; x3 free in [0, 1]
    a = sp.csr_matrix([[0.0, 1.0, 1.0, 0.0]])
    p = Polytope({"aeq": a, "beq": np.array([1.0]), "lb": np.array([2.0, 0.0, 0.0, 0.0]), "ub": np.array([2.0, 1.0, 1.0, 1.0])}, _opts())
    z = p.T @ p.center + p.y
    assert z[0] == pytest.approx(2.0)
    assert z[1] + z[2] == pytest.approx(1.0, abs=1e-8)
    assert p.n - p.A.shape[0] == 2


@requires_solver
def test_polytope_removes_dependent_rows_and_detects_inconsistent_ones():
    a = sp.csr_matrix([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    p = Polytope({"aeq": a, "beq": np.array([1.0, 2.0]), "lb": np.zeros(3), "ub": np.ones(3)}, _opts())
    assert p.A.shape[0] == 1
    with pytest.raises(PolytopeInfeasible, match="inconsistent"):
        Polytope({"aeq": a, "beq": np.array([1.0, 3.0]), "lb": np.zeros(3), "ub": np.ones(3)}, _opts())
    with pytest.raises(PolytopeInfeasible, match="inconsistent"):
        Polytope({"aeq": sp.csr_matrix([[0.0, 0.0, 0.0]]), "beq": np.array([1.0]), "lb": np.zeros(3), "ub": np.ones(3)}, _opts())


@requires_solver
def test_polytope_moves_collapsed_variables_into_the_constraints():
    # x + y = 0 with x, y >= 0 forces both to zero: the interior-point iteration finds them tight
    a = sp.csr_matrix([[1.0, 1.0, 0.0]])
    p = Polytope({"aeq": a, "beq": np.array([0.0]), "lb": np.zeros(3), "ub": np.ones(3)}, _opts())
    z = p.T @ p.center + p.y
    assert abs(z[0]) < 1e-8 and abs(z[1]) < 1e-8
    assert p.n - p.A.shape[0] == 1  # only the third coordinate moves


@requires_solver
def test_a_single_point_domain_is_returned_with_a_warning():
    a = sp.csr_matrix([[1.0, 1.0]])
    with pytest.warns(SamplingWarning, match="single point"):
        res = sample({"aeq": a, "beq": np.array([0.0]), "lb": np.zeros(2), "ub": np.ones(2)}, 10, _opts())
    assert np.allclose(res.samples, 0, atol=1e-8)
    assert res.terminate == [1]


@requires_solver
def test_unbounded_polytope_warns():
    from raven_toolbox.analysis._polytope.polytope import PolytopeWarning

    with pytest.warns(PolytopeWarning, match="unbounded"):
        Polytope({"lb": np.zeros(2), "ub": np.array([1.0, np.inf])}, _opts())


# --------------------------------------------------------------------------- #
# uniformity on polytopes with known moments
# --------------------------------------------------------------------------- #
@requires_solver
def test_cube_is_sampled_uniformly():
    res = sample({"lb": np.zeros(4), "ub": np.ones(4)}, 2000, _opts(seed=1))
    s = res.samples
    assert res.terminate_reason == ["samples"]
    assert s.shape[0] == 4 and s.shape[1] > 1500
    assert np.all(np.abs(s.mean(axis=1) - 0.5) < 0.03)
    assert np.all(np.abs(s.std(axis=1) - np.sqrt(1 / 12)) < 0.02)
    corr = np.corrcoef(s)
    assert np.max(np.abs(corr - np.eye(4))) < 0.08
    assert np.all((s > 0) & (s < 1))
    assert np.nanmax(res.rhat) < 1.05


@requires_solver
def test_triangle_is_sampled_uniformly():
    # x, y >= 0, x + y <= 1: (x, y, 1 - x - y) is Dirichlet(1, 1, 1): mean 1/3, sd sqrt(1/18), correlation -1/2
    prob = {"aineq": sp.csr_matrix([[1.0, 1.0]]), "bineq": np.array([1.0]), "lb": np.zeros(2), "ub": np.full(2, 1.0)}
    res = sample(prob, 2000, _opts(seed=2))
    s = res.samples
    assert np.all(np.abs(s.mean(axis=1) - 1 / 3) < 0.03)
    assert np.all(np.abs(s.std(axis=1) - np.sqrt(1 / 18)) < 0.025)
    assert np.corrcoef(s)[0, 1] == pytest.approx(-0.5, abs=0.07)
    assert np.all(s.sum(axis=0) < 1) and np.all(s > 0)


@requires_solver
def test_simplex_with_an_equality_constraint_is_sampled_uniformly():
    # x1 + x2 + x3 + x4 = 1, x >= 0: Dirichlet(1, 1, 1, 1): mean 1/4, variance 3/80, correlation -1/3
    prob = {"aeq": sp.csr_matrix(np.ones((1, 4))), "beq": np.array([1.0]), "lb": np.zeros(4), "ub": np.ones(4)}
    res = sample(prob, 2000, _opts(seed=3))
    s = res.samples
    assert np.max(np.abs(s.sum(axis=0) - 1)) < 1e-8
    assert np.all(np.abs(s.mean(axis=1) - 0.25) < 0.015)
    assert np.all(np.abs(s.std(axis=1) - np.sqrt(3 / 80)) < 0.015)
    corr = np.corrcoef(s)
    assert np.all(np.abs(corr[np.triu_indices(4, 1)] + 1 / 3) < 0.08)


@requires_solver
def test_cube_with_a_cut_and_an_equality_chain():
    """The parallel-reactions polytope of RAVEN's tests: EX_in -> a -> {R1, R2} -> b -> EX_out.

    (R1, R2) is uniform on [0, 6]^2 cut by R1 + R2 <= 10: mean(R1) 2.862, sd 1.681, corr -0.119."""
    s_mat = sp.csr_matrix(np.array([[1.0, -1, -1, 0], [0, 1, 1, -1]]))
    prob = {"aeq": s_mat, "beq": np.zeros(2), "lb": np.zeros(4), "ub": np.array([10.0, 6, 6, 1000])}
    res = sample(prob, 3000, _opts(seed=4))
    r1, r2 = res.samples[1], res.samples[2]
    assert r1.mean() == pytest.approx(2.862, abs=0.2)
    assert r1.std() == pytest.approx(1.681, abs=0.12)
    assert np.corrcoef(r1, r2)[0, 1] == pytest.approx(-0.119, abs=0.12)
    assert np.max(np.abs(s_mat @ res.samples)) < 1e-6
    assert res.problem.n - res.problem.A.shape[0] == 2


@requires_solver
def test_a_thin_coordinate_next_to_wide_ones_is_sampled():
    # the second coordinate has a range of 1e-7, three orders of magnitude from the others in width ratio 1e7
    prob = {"lb": np.array([0.0, 0.0, 0.0]), "ub": np.array([1.0, 1e-7, 1.0])}
    res = sample(prob, 800, _opts(seed=5))
    s = res.samples
    assert res.terminate_reason == ["samples"]
    assert np.all((s[1] > 0) & (s[1] < 1e-7))
    assert s[1].mean() == pytest.approx(0.5e-7, rel=0.2)
    assert s[0].mean() == pytest.approx(0.5, abs=0.06)


# --------------------------------------------------------------------------- #
# stop reasons, seeds, workers
# --------------------------------------------------------------------------- #
CUBE = {"lb": np.zeros(3), "ub": np.ones(3)}


@requires_solver
def test_max_step_stops_the_sampler_with_a_warning():
    with pytest.warns(SamplingWarning, match="maxStep"):
        res = sample(CUBE, 100000, _opts(max_step=300))
    assert res.terminate_reason == ["maxStep"] and res.terminate == [2]


@requires_solver
def test_max_time_stops_the_sampler_with_a_warning():
    with pytest.warns(SamplingWarning, match="maxTime"):
        res = sample(CUBE, 10**8, _opts(max_time=3.0))
    assert res.terminate_reason == ["maxTime"] and res.terminate == [2]


@requires_solver
def test_memory_limit_stops_the_sampler():
    o = _opts()
    o.memory_storage.memory_limit = 100
    with pytest.warns(SamplingWarning, match="memory"):
        res = sample(CUBE, 1000, o)
    assert res.terminate_reason == ["memory"]


@requires_solver
def test_a_step_size_that_has_to_shrink_below_the_minimum_stops_the_sampler():
    o = _opts()
    o.dynamic_step_size.target_ode_step = 0  # every step counts as too expensive, so the step size shrinks
    with pytest.warns(SamplingWarning, match="stepSize"):
        res = sample(CUBE, 1000, o)
    assert res.terminate == [3] and res.terminate_reason == ["stepSize"]


@requires_solver
def test_the_same_seed_gives_the_same_samples():
    a = sample(CUBE, 100000, _opts(seed=7, max_step=400)).samples
    b = sample(CUBE, 100000, _opts(seed=7, max_step=400)).samples
    c = sample(CUBE, 100000, _opts(seed=8, max_step=400)).samples
    assert a.shape == b.shape and np.array_equal(a, b)
    assert a.shape != c.shape or not np.array_equal(a, c)


@requires_solver
def test_unseeded_runs_differ_and_report_their_seed():
    r1 = sample(CUBE, 100000, _opts(seed=None, max_step=300))
    r2 = sample(CUBE, 100000, _opts(seed=None, max_step=300))
    assert r1.opts.seed != r2.opts.seed
    assert not (r1.samples.shape == r2.samples.shape and np.array_equal(r1.samples, r2.samples))


@requires_solver
def test_invalid_seed_is_rejected():
    for bad in (-1, 2**32, 1.5):
        with pytest.raises(ValueError, match="seed"):
            sample(CUBE, 10, _opts(seed=bad))


@requires_solver
def test_several_workers_use_independent_streams_and_stop_together():
    res = sample(CUBE, 3000, _opts(seed=3, n_workers=2))
    assert len(res.terminate) == 2 and len(res.terminate_reason) == 2
    assert 1 in res.terminate or all(t < 0 or t == 1 for t in res.terminate)
    assert res.n_draws.size >= 5  # four lanes of the first worker and at least one of the second
    n = res.n_draws
    k = int(min(n[0], n[4]))
    assert not np.array_equal(res.samples[:, :k], res.samples[:, n[:4].sum(): n[:4].sum() + k])
    assert res.samples.shape[1] == n.sum()
    assert np.all(np.abs(res.samples.mean(axis=1) - 0.5) < 0.04)


@requires_solver
def test_samples_violating_nothing_give_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sample(CUBE, 200, _opts())


# --------------------------------------------------------------------------- #
# processes, clocks, memory
# --------------------------------------------------------------------------- #
def _run_stand_in(target, n_workers=2, **kw):
    import time as _time

    from raven_toolbox.analysis._polytope import sampler as sm

    opts = _opts(n_workers=n_workers, **kw)
    seeds = np.random.SeedSequence(1).spawn(n_workers)
    return sm._run_workers(None, opts, 10, seeds, _time.time(), target)


def test_a_worker_that_dies_without_a_result_is_reported_and_the_others_are_stopped():
    import glob
    import multiprocessing
    import tempfile
    import time

    import polytope_worker_targets as t

    pattern = os.path.join(tempfile.gettempdir(), "raven-crhmc-*.pkl")
    before = set(glob.glob(pattern))
    t0 = time.time()
    with pytest.raises(RuntimeError, match="exit code 3"):
        _run_stand_in(t.dies)
    assert time.time() - t0 < 120
    assert multiprocessing.active_children() == []
    assert set(glob.glob(pattern)) == before  # the file with the polytope is removed


def test_an_error_message_of_a_worker_stops_the_run_and_the_other_workers():
    import multiprocessing

    import polytope_worker_targets as t

    with pytest.raises(RuntimeError, match="boom"):
        _run_stand_in(t.fails)
    assert multiprocessing.active_children() == []


def test_keyboard_interrupt_and_sigterm_of_the_parent_stop_the_workers():
    import _thread
    import multiprocessing
    import os
    import signal
    import threading

    import polytope_worker_targets as t

    timer = threading.Timer(3.0, _thread.interrupt_main)
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        _run_stand_in(t.sleeps)
    timer.join()
    assert multiprocessing.active_children() == []
    if hasattr(signal, "SIGTERM") and os.name == "posix":
        timer = threading.Timer(3.0, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        with pytest.raises(SystemExit):
            _run_stand_in(t.sleeps)
        timer.join()
        assert multiprocessing.active_children() == []
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_workers_are_refused_while_a_process_imports_the_main_script(monkeypatch):
    import multiprocessing

    from raven_toolbox.analysis._polytope import sampler as sm

    sm._check_main_guard()  # an ordinary process
    # multiprocessing marks a spawned or forkserver child while it runs the main script
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    assert sm.importing_main()
    with pytest.raises(RuntimeError, match="__main__"):
        sm._check_main_guard()


def test_a_worker_that_does_not_finish_within_the_time_limit_is_stopped(monkeypatch):
    import multiprocessing
    import time

    import polytope_worker_targets as t

    from raven_toolbox.analysis._polytope import sampler as sm

    monkeypatch.setattr(sm, "_GRACE_MIN", 3.0)
    monkeypatch.setattr(sm, "_GRACE_FRACTION", 0.0)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="did not finish"):
        _run_stand_in(t.sleeps, max_time=2.0)
    assert time.time() - t0 < 60
    assert multiprocessing.active_children() == []


@pytest.mark.skipif(os.name != "posix", reason="needs SIGSTOP")
def test_a_stopped_worker_does_not_hang_the_parent(monkeypatch):
    import multiprocessing
    import time

    import polytope_worker_targets as t

    from raven_toolbox.analysis._polytope import sampler as sm

    monkeypatch.setattr(sm, "_GRACE_MIN", 3.0)
    monkeypatch.setattr(sm, "_GRACE_FRACTION", 0.0)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="did not finish"):
        _run_stand_in(t.stops, max_time=2.0)
    assert time.time() - t0 < 90
    assert multiprocessing.active_children() == []  # the stopped process was killed


def test_the_polytope_file_is_removed_when_it_cannot_be_written(monkeypatch):
    import glob
    import tempfile

    from raven_toolbox.analysis._polytope import sampler as sm

    pattern = os.path.join(tempfile.gettempdir(), "raven-crhmc-*.pkl")
    before = set(glob.glob(pattern))

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(sm.pickle, "dump", broken)
    with pytest.raises(OSError, match="disk full"):
        _run_stand_in(None)
    assert set(glob.glob(pattern)) == before


def test_polytope_files_of_ended_processes_are_removed_when_old(tmp_path, monkeypatch):
    import subprocess
    import time

    from raven_toolbox.analysis._polytope import sampler as sm

    monkeypatch.setattr(sm.tempfile, "gettempdir", lambda: str(tmp_path))
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    old = tmp_path / f"raven-crhmc-{proc.pid}-abc.pkl"
    young = tmp_path / f"raven-crhmc-{proc.pid}-new.pkl"
    alive = tmp_path / f"raven-crhmc-{os.getpid()}-abc.pkl"
    for f in (old, young, alive):
        f.write_bytes(b"x")
    day_ago = time.time() - 2 * 86400
    os.utime(old, (day_ago, day_ago))
    os.utime(alive, (day_ago, day_ago))
    sm._remove_stale_blobs()
    assert not old.exists() and young.exists() and alive.exists()


@requires_solver
def test_the_memory_limit_caps_the_buffer_of_a_sampler(monkeypatch):
    from raven_toolbox.analysis._polytope import sampler as sm

    seen = {"cap": 0, "max_records": set(), "record": 0}
    real = sm._ChainStore.append

    def spy(self, x):
        real(self, x)
        seen["cap"] = max(seen["cap"], self._buf.shape[0])
        seen["max_records"].add(self._max_records)
        seen["record"] = self.lanes * self.n * 8

    monkeypatch.setattr(sm._ChainStore, "append", spy)
    o = _opts(max_step=3000)
    n_records = 40
    probe = sample(CUBE, 10**8, _opts(max_step=1))
    record = 4 * probe.problem.n * 8
    seen.update(cap=0, max_records=set())  # the probe run had the default limit
    o.memory_storage.memory_limit = n_records * record
    res = sample(CUBE, 10**8, o)
    assert seen["max_records"] == {n_records + 2}  # the limit reaches the buffer of the sampler (it was None)
    assert seen["cap"] <= n_records + 2  # the capacity never doubled past the limit (it would be 64)
    assert res.terminate_reason  # the run ended


def test_workers_of_a_daemonic_process_run_one_sampler():
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        warned = pool.apply(_sample_in_daemon)
    assert any("daemonic" in w for w in warned)


def _sample_in_daemon():
    import warnings as w

    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        res = sample(CUBE, 20, _opts(n_workers=2, max_step=200))
    assert len(res.terminate) == 1
    return [str(c.message) for c in caught]


@requires_solver
def test_the_sampling_time_does_not_contain_the_preparation(monkeypatch):
    import time

    from raven_toolbox.analysis._polytope import sampler as sm

    real = sm.Polytope

    def slow(*a, **k):
        time.sleep(1.0)
        return real(*a, **k)

    monkeypatch.setattr(sm, "Polytope", slow)
    t0 = time.perf_counter()
    res = sample(CUBE, 100, _opts(seed=2, max_step=20))
    wall = time.perf_counter() - t0
    assert res.prepare_time >= 1.0
    assert res.sample_time <= wall - res.prepare_time + 0.05


@requires_solver
def test_a_single_point_domain_has_rhat_one_and_no_effective_sample_size():
    a = sp.csr_matrix([[1.0, 1.0]])
    with pytest.warns(SamplingWarning, match="single point"):
        res = sample({"aeq": a, "beq": np.array([0.0]), "lb": np.zeros(2), "ub": np.ones(2)}, 10, _opts())
    assert np.all(res.rhat == 1.0) and res.rhat.size == 2
    assert res.ess.size == 0


def test_the_chain_store_does_not_grow_beyond_the_memory_limit():
    from raven_toolbox.analysis._polytope.sampler import _ChainStore

    record = 4 * 10 * 8
    store = _ChainStore(4, 10, memory_limit=100 * record)
    capacities = set()
    for _ in range(101):
        store.append(np.zeros((4, 10)))
        capacities.add(store._buf.shape[0])
    assert max(capacities) <= 102  # not 128
    assert store.count == 101
    store.append(np.zeros((4, 10)))  # an append beyond the cap still works
    assert store.count == 102
