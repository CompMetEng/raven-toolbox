"""Fill-reducing row order for the Cholesky factor of ``A A' + I`` (``Polytope.reorder`` of the MATLAB package).

The MATLAB package computes a nested dissection order (``dissect``) and an approximate minimum degree order (``amd``),
takes the one whose factor has the smaller sum of squared column counts (``symbfact``), and follows it with a post-order
of the elimination tree. Here both orders come from the solver library (``polytope_order``): the approximate minimum
degree order is the one of SuiteSparse AMD, the same algorithm and controls as MATLAB's ``amd``, and the nested dissection
order is the one of METIS (MATLAB's ``dissect`` is not published, see ``METIS_OPTIONS``). The result of METIS depends
on its random seed (the cost varies by about 10 % between seeds), so the cheapest of the orders of the fixed seeds
``METIS_SEEDS`` is taken; the order stays reproducible. The column counts of the factor are computed here from the
elimination tree.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = [
    "METIS_OPTIONS",
    "METIS_SEEDS",
    "cholesky_column_counts",
    "chol_cost",
    "elimination_tree",
    "etree_postorder",
    "reorder_permutation",
]

# METIS options (index of METIS_OPTION_* -> value) of the nested dissection order
METIS_OPTIONS: dict[int, int] = {}
# index of METIS_OPTION_SEED and the seeds of the nested dissection orders, of which the cheapest is taken
METIS_OPTION_SEED = 8
METIS_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)


def elimination_tree(h: sp.spmatrix) -> np.ndarray:
    """Parent of every node in the elimination tree of a symmetric matrix (``-1`` for a root)."""
    h = sp.csc_matrix(h)
    n = h.shape[0]
    parent = np.full(n, -1, dtype=np.int64)
    ancestor = np.full(n, -1, dtype=np.int64)
    indptr, indices = h.indptr, h.indices
    for j in range(n):
        for i in indices[indptr[j]:indptr[j + 1]]:
            while i != -1 and i < j:
                nxt = ancestor[i]
                ancestor[i] = j
                if nxt == -1:
                    parent[i] = j
                i = nxt
    return parent


def _postorder(parent: np.ndarray) -> np.ndarray:
    n = parent.size
    children: list[list[int]] = [[] for _ in range(n)]
    roots = []
    for v in range(n):
        if parent[v] == -1:
            roots.append(v)
        else:
            children[parent[v]].append(v)
    order: list[int] = []
    for root in roots:
        stack = [(root, 0)]
        while stack:
            v, k = stack.pop()
            if k < len(children[v]):
                stack.append((v, k + 1))
                stack.append((children[v][k], 0))
            else:
                order.append(v)
    return np.array(order, dtype=np.int64)


def etree_postorder(h: sp.spmatrix) -> np.ndarray:
    """Post-order of the elimination tree (the second output ``Q`` of MATLAB's ``etree``)."""
    return _postorder(elimination_tree(h))


def cholesky_column_counts(h: sp.spmatrix) -> np.ndarray:
    """Number of entries in each column of the Cholesky factor of a symmetric matrix (diagonal included).

    The counts come from the elimination tree and the skeleton of the matrix (Gilbert, Ng and Peyton), as in
    ``symbfact`` of MATLAB and ``cs_counts`` of CSparse; no numerical factorisation is made.
    """
    h = sp.csc_matrix(h)
    n = h.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    parent = elimination_tree(h)
    post = _postorder(parent)
    indptr, indices = h.indptr, h.indices
    ancestor = np.arange(n)
    maxfirst = np.full(n, -1, dtype=np.int64)
    prevleaf = np.full(n, -1, dtype=np.int64)
    first = np.full(n, -1, dtype=np.int64)
    delta = np.zeros(n, dtype=np.int64)
    for k in range(n):
        j = int(post[k])
        delta[j] = 1 if first[j] == -1 else 0
        while j != -1 and first[j] == -1:
            first[j] = k
            j = parent[j]
    for k in range(n):
        j = int(post[k])
        if parent[j] != -1:
            delta[parent[j]] -= 1
        for i in indices[indptr[j]:indptr[j + 1]]:
            if i <= j or first[j] <= maxfirst[i]:
                continue
            maxfirst[i] = first[j]
            jprev = prevleaf[i]
            prevleaf[i] = j
            if jprev == -1:
                delta[j] += 1
            else:
                q = jprev
                while q != ancestor[q]:
                    q = ancestor[q]
                s = jprev
                while s != q:
                    sparent = ancestor[s]
                    ancestor[s] = q
                    s = sparent
                delta[j] += 1
                delta[q] -= 1
        if parent[j] != -1:
            ancestor[j] = parent[j]
    counts = delta.copy()
    for j in range(n):
        if parent[j] != -1:
            counts[parent[j]] += counts[j]
    return counts


def chol_cost(h: sp.spmatrix, perm: np.ndarray) -> float:
    """Sum of the squared column counts of the Cholesky factor of ``h[perm][:, perm]`` (``cholCost`` of MATLAB)."""
    hp = sp.csc_matrix(sp.csr_matrix(h)[perm][:, perm])
    return float(np.sum(cholesky_column_counts(hp).astype(float) ** 2))


def nested_dissection_order(h: sp.spmatrix, library) -> tuple[np.ndarray, float]:
    """The cheapest METIS order of ``h`` over the seeds ``METIS_SEEDS`` and its cost (the first of equal costs)."""
    best, best_cost = None, np.inf
    for seed in METIS_SEEDS:
        p = library.order(h, "metis", {**METIS_OPTIONS, METIS_OPTION_SEED: seed})
        c = chol_cost(h, p)
        if c < best_cost:
            best, best_cost = p, c
    return best, best_cost


def reorder_permutation(h: sp.spmatrix, library, full: bool = True) -> tuple[np.ndarray, str]:
    """Row order for ``h = A A' + I``: the cheaper of the nested dissection and the AMD order, then an etree post-order.

    With ``full`` false only the AMD order is computed (the intermediate orders of the presolve, which only keep the
    factorisations cheap while rows are removed).

    Parameters
    ----------
    h : scipy.sparse matrix
        Symmetric positive definite matrix ``A A' + I``.
    library : Library
        Loaded solver library with the ordering functions.

    Returns
    -------
    perm : ndarray
        The order, after the post-order of the elimination tree.
    method : {"dissect", "amd"}
        Which order was cheaper. MATLAB takes the nested dissection order only if it is strictly cheaper.
    """
    h = sp.csc_matrix(h)
    if not full:
        p = library.order(h, "amd")
        return p[etree_postorder(sp.csc_matrix(sp.csr_matrix(h)[p][:, p]))], "amd"
    p_dissect, cost_dissect = nested_dissection_order(h, library)
    p_amd = library.order(h, "amd")
    method = "dissect" if cost_dissect < chol_cost(h, p_amd) else "amd"
    p = p_dissect if method == "dissect" else p_amd
    q = etree_postorder(sp.csc_matrix(sp.csr_matrix(h)[p][:, p]))
    return p[q], method
