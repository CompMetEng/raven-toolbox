"""Tests for the row ordering of the sampler (``raven_toolbox.analysis._polytope.ordering``).

``tests/data/polytope_library/order_reference.npz`` holds the matrices ``A A' + I`` of yeast-GEM and ecYeastGEM
as MATLAB's ``Polytope.reorder`` saw them, with the orders of MATLAB's ``amd`` and ``dissect``, the costs from
``symbfact`` and the order that MATLAB chose. The tests that call the library skip without the solver files.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from raven_toolbox.analysis._polytope import ordering as o
from raven_toolbox.analysis._polytope import solver as ps

REFERENCE = Path(__file__).parent / "data" / "polytope_library" / "order_reference.npz"


def _library():
    try:
        lib = ps.load_library(0)
    except ps.SolverNotAvailable:
        return None
    return lib if lib.has_order else None


LIB = _library()
requires_order = pytest.mark.skipif(LIB is None, reason="no solver files with ordering functions (RAVEN_PYTHON_POLYTOPESOLVER)")


def _h(n, density=0.02, seed=0):
    a = sp.random(n, int(1.5 * n), density, random_state=seed, format="csr")
    return sp.csc_matrix(a @ a.T + sp.identity(n))


def _reference(name):
    d = np.load(REFERENCE)
    n = d[f"{name}_indptr"].size - 1
    h = sp.csc_matrix((np.ones(d[f"{name}_indices"].size), d[f"{name}_indices"], d[f"{name}_indptr"]), shape=(n, n))
    return h, d


@pytest.mark.parametrize("n", [1, 2, 40, 400])
def test_column_counts_equal_those_of_a_numerical_factor(n):
    h = _h(n, density=0.05)
    lu = spla.splu(h, permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    assert np.array_equal(o.cholesky_column_counts(h), np.diff(lu.L.tocsc().indptr))


def test_column_counts_of_special_matrices():
    assert o.cholesky_column_counts(sp.identity(5, format="csc")).tolist() == [1] * 5
    arrow = sp.lil_matrix((5, 5))
    arrow.setdiag(4.0)
    arrow[0, :] = 1
    arrow[:, 0] = 1
    # the dense first column fills the factor: column j has n - j entries
    assert o.cholesky_column_counts(sp.csc_matrix(arrow)).tolist() == [5, 4, 3, 2, 1]
    assert o.cholesky_column_counts(sp.csc_matrix((0, 0))).size == 0


def test_chol_cost_is_the_sum_of_squared_counts():
    h = _h(60)
    p = np.random.default_rng(0).permutation(60)
    hp = sp.csc_matrix(h[p][:, p])
    assert o.chol_cost(h, p) == float(np.sum(o.cholesky_column_counts(hp).astype(float) ** 2))


@pytest.mark.parametrize("name", ["yeast", "ecy"])
def test_cost_equals_symbfact_of_matlab_on_the_reference_matrices(name):
    h, d = _reference(name)
    cost_dissect, cost_amd = d[f"{name}_cost"]
    assert o.chol_cost(h, d[f"{name}_p_dissect"].astype(int)) == cost_dissect
    assert o.chol_cost(h, d[f"{name}_p_amd"].astype(int)) == cost_amd


@requires_order
@pytest.mark.parametrize("name", ["yeast", "ecy"])
def test_amd_order_of_the_library_is_the_order_of_matlab(name):
    h, d = _reference(name)
    assert np.array_equal(LIB.order(h, "amd"), d[f"{name}_p_amd"])


@requires_order
@pytest.mark.parametrize("name", ["yeast", "ecy"])
def test_nested_dissection_is_close_to_the_dissect_of_matlab(name):
    h, d = _reference(name)
    p = LIB.order(h, "metis", o.METIS_OPTIONS)
    assert sorted(p.tolist()) == list(range(h.shape[0]))
    # different algorithms: the cost stays within 15 % of MATLAB's
    assert o.chol_cost(h, p) < 1.15 * d[f"{name}_cost"][0]


@requires_order
def test_orders_have_less_fill_than_the_natural_order_and_are_permutations():
    h = _h(500, density=0.01, seed=3)
    for method in ("amd", "metis"):
        p = LIB.order(h, method)
        assert sorted(p.tolist()) == list(range(500))
        assert o.chol_cost(h, p) < o.chol_cost(h, np.arange(500))


@requires_order
def test_orders_ignore_the_diagonal_and_the_order_of_the_entries_and_make_the_pattern_symmetric():
    h = _h(80, density=0.05, seed=2)
    lower = sp.csc_matrix(sp.tril(h))
    for method in ("amd", "metis"):
        assert np.array_equal(LIB.order(h, method), LIB.order(h.tolil().tocsc(), method))
        p = LIB.order(lower, method)  # only one triangle given: the pattern is symmetrised
        assert sorted(p.tolist()) == list(range(80))
    assert LIB.order(sp.csc_matrix((0, 0)), "amd").size == 0


@requires_order
def test_reorder_takes_the_cheaper_order_and_a_postorder():
    for name in ("yeast", "ecy"):
        h, _ = _reference(name)
        p, how = o.reorder_permutation(h, LIB)
        assert sorted(p.tolist()) == list(range(h.shape[0]))
        cd = o.nested_dissection_order(h, LIB)[1]
        ca = o.chol_cost(h, LIB.order(h, "amd"))
        assert how == ("dissect" if cd < ca else "amd")
        # the post-order does not change the cost of the factor
        assert o.chol_cost(h, p) == min(cd, ca) if cd != ca else True


@requires_order
def test_nested_dissection_takes_the_cheapest_seed_and_is_reproducible():
    h, d = _reference("yeast")
    p, c = o.nested_dissection_order(h, LIB)
    assert c == o.chol_cost(h, p)
    costs = [o.chol_cost(h, LIB.order(h, "metis", {**o.METIS_OPTIONS, o.METIS_OPTION_SEED: s})) for s in o.METIS_SEEDS]
    assert c == min(costs)
    assert c <= costs[0]
    p2, c2 = o.nested_dissection_order(h, LIB)
    assert np.array_equal(p, p2) and c == c2


@requires_order
def test_the_cost_rule_of_yeast_gem_takes_nested_dissection_as_matlab_does():
    h, d = _reference("yeast")
    assert bool(d["yeast_chose_dissect"])
    _, how = o.reorder_permutation(h, LIB)
    cd = o.nested_dissection_order(h, LIB)[1]
    ca = o.chol_cost(h, LIB.order(h, "amd"))
    assert how == ("dissect" if cd < ca else "amd")
    if sys.platform == "win32":
        # METIS takes its random numbers from the C library (rand), whose sequence differs on Windows. The five seeds
        # then give other separators; on Linux only one of the five orders is cheaper than AMD, by 0.6 %. Here the
        # rule is checked against the reported costs only, which is a weaker test than the name of MATLAB's choice.
        return
    assert how == "dissect"


def test_a_library_without_ordering_functions_is_refused(monkeypatch):
    class Old:
        has_order = False
        path = "old.so"

    with pytest.raises(ps.SolverNotAvailable, match="polytope_order"):
        ps.Library.order(Old(), sp.identity(3, format="csc"), "amd")


@requires_order
def test_the_intermediate_order_is_the_amd_order_with_a_postorder_and_the_presolve_uses_it(monkeypatch):
    from raven_toolbox.analysis._polytope import polytope as pm
    from raven_toolbox.analysis._polytope.options import default_options

    h, d = _reference("yeast")
    p, how = o.reorder_permutation(h, LIB, full=False)
    assert how == "amd" and sorted(p.tolist()) == list(range(h.shape[0]))
    assert o.chol_cost(h, p) == o.chol_cost(h, LIB.order(h, "amd"))
    # the presolve asks for the full order once (the last call) and for the AMD order after every change before it
    calls = []
    real = pm.reorder_permutation
    monkeypatch.setattr(pm, "reorder_permutation", lambda h, lib, full=True: (calls.append(full), real(h, lib, full))[1])
    rng = np.random.default_rng(0)
    a = sp.csr_matrix(rng.integers(-1, 2, size=(30, 60)).astype(float))
    opts = default_options()
    pm.Polytope({"aeq": a, "beq": np.zeros(30), "lb": -np.ones(60), "ub": np.ones(60)}, opts)
    assert calls[-1] is True and calls.count(True) == 1 and len(calls) > 1
