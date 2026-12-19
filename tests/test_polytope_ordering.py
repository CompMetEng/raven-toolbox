"""Tests for the row ordering of the sampler (``raven_toolbox.analysis._polytope.ordering``)."""
import importlib.util
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from raven_toolbox.analysis._polytope import ordering as o

HAS_AMD = importlib.util.find_spec("suitesparse_amd") is not None
HAS_METIS = importlib.util.find_spec("pymetis") is not None


def _h(n, density=0.02, seed=0):
    a = sp.random(n, int(1.5 * n), density, random_state=seed, format="csr")
    return sp.csc_matrix(a @ a.T + sp.identity(n))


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


@pytest.mark.skipif(not HAS_AMD, reason="suitesparse-amd is not installed")
def test_amd_order_is_a_permutation_with_less_fill_than_the_natural_order():
    h = _h(500, density=0.01, seed=3)
    p = o.amd_order(h)
    assert sorted(p.tolist()) == list(range(500))
    assert o.chol_cost(h, p) < o.chol_cost(h, np.arange(500))


@pytest.mark.skipif(not HAS_METIS, reason="pymetis is not installed")
def test_nested_dissection_order_is_a_permutation_with_less_fill_than_the_natural_order():
    h = _h(500, density=0.01, seed=4)
    p = o.dissect_order(h)
    assert sorted(p.tolist()) == list(range(500))
    assert o.chol_cost(h, p) < o.chol_cost(h, np.arange(500))


@pytest.mark.skipif(not (HAS_AMD and HAS_METIS), reason="needs suitesparse-amd and pymetis")
def test_reorder_takes_the_cheaper_order_and_a_postorder():
    h = _h(400, density=0.015, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p, how = o.reorder_permutation(h)
    assert sorted(p.tolist()) == list(range(400))
    cd, ca = o.chol_cost(h, o.dissect_order(h)), o.chol_cost(h, o.amd_order(h))
    assert how == ("dissect" if cd < ca else "amd")
    # the post-order does not change the cost of the factor
    assert o.chol_cost(h, p) == pytest.approx(min(cd, ca) if cd != ca else cd)


def test_reorder_without_the_packages_warns_and_still_orders(monkeypatch):
    monkeypatch.setitem(sys.modules, "suitesparse_amd", None)
    monkeypatch.setitem(sys.modules, "pymetis", None)
    h = _h(200, density=0.02, seed=6)
    with pytest.warns(o.OrderingWarning, match="raven-toolbox\\[crhmc\\]"):
        p, how = o.reorder_permutation(h)
    assert how == "fallback" and sorted(p.tolist()) == list(range(200))
    assert o.chol_cost(h, p) <= o.chol_cost(h, np.arange(200))
