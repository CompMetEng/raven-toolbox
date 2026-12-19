"""Fill-reducing row order for the Cholesky factor of ``A A' + I`` (``Polytope.reorder`` of the MATLAB package).

The MATLAB package computes a nested dissection order (``dissect``) and an approximate minimum degree order (``amd``),
takes the one whose factor has the smaller sum of squared column counts (``symbfact``), and follows it with a post-order
of the elimination tree. Here the approximate minimum degree order is the one of SuiteSparse AMD (the package
``suitesparse-amd``) and the nested dissection order is the one of METIS (the package ``pymetis``). Both are optional
(extra ``crhmc``); without them the orders of SuperLU (minimum degree on ``A + A'`` and COLAMD) and reverse Cuthill-McKee
take their place and a :class:`OrderingWarning` says so.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

__all__ = [
    "OrderingWarning",
    "amd_order",
    "cholesky_column_counts",
    "chol_cost",
    "dissect_order",
    "elimination_tree",
    "etree_postorder",
    "reorder_permutation",
]

# the dense buffer that the AMD wrapper takes needs n^2 bytes
_AMD_MAX_ROWS = 30000


class OrderingWarning(UserWarning):
    """A fill-reducing order of the package MATLAB uses is not available; another one is used."""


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


def amd_order(h: sp.spmatrix) -> np.ndarray | None:
    """Approximate minimum degree order of SuiteSparse AMD (default controls), ``None`` if it is not available."""
    n = h.shape[0]
    if n > _AMD_MAX_ROWS:
        return None
    try:
        from suitesparse_amd import _amd  # type: ignore[import-not-found]
    except ImportError:
        return None
    pattern = np.zeros((n, n), dtype=np.uint8)
    coo = sp.coo_matrix(h)
    pattern[coo.row, coo.col] = 1
    perm, _ = _amd.amd(pattern, 10.0, True, False)
    return np.asarray(perm, dtype=np.int64)


def dissect_order(h: sp.spmatrix) -> np.ndarray | None:
    """Nested dissection order of METIS, ``None`` if it is not available."""
    try:
        import pymetis  # type: ignore[import-not-found]
    except ImportError:
        return None
    h = sp.csr_matrix(h)
    n = h.shape[0]
    h = h - sp.diags(h.diagonal())
    h.eliminate_zeros()
    perm, _ = pymetis.nested_dissection(adjacency=_adjacency(h), )
    return np.asarray(perm, dtype=np.int64) if perm is not None and len(perm) == n else None


def _adjacency(h: sp.csr_matrix):
    from pymetis import CSRAdjacency  # type: ignore[import-not-found]

    return CSRAdjacency(adj_starts=h.indptr.astype(np.int64), adjacent=h.indices.astype(np.int64))


def _superlu_orders(h: sp.csc_matrix) -> list[np.ndarray]:
    orders = []
    for spec in ("MMD_AT_PLUS_A", "COLAMD"):
        try:
            lu = spla.splu(h, permc_spec=spec, diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            orders.append(np.asarray(lu.perm_c, dtype=np.int64))
        except RuntimeError:
            pass
    orders.append(np.asarray(csgraph.reverse_cuthill_mckee(sp.csr_matrix(h), symmetric_mode=True), dtype=np.int64))
    return orders


def reorder_permutation(h: sp.spmatrix) -> tuple[np.ndarray, str]:
    """Row order for ``h = A A' + I``: the cheaper of the nested dissection and the AMD order, then an etree post-order.

    Returns the permutation and the name of the method that gave it (``"dissect"``, ``"amd"`` or, when a package is
    missing, ``"fallback"``).
    """
    h = sp.csc_matrix(h)
    p_dissect = dissect_order(h)
    p_amd = amd_order(h)
    candidates: dict[str, np.ndarray] = {}
    if p_dissect is not None:
        candidates["dissect"] = p_dissect
    if p_amd is not None:
        candidates["amd"] = p_amd
    if p_dissect is None or p_amd is None:
        missing = " and ".join(n for n, p in (("pymetis", p_dissect), ("suitesparse-amd", p_amd)) if p is None)
        warnings.warn(
            f"Row ordering of the sampler: {missing} not available (install raven-toolbox[crhmc]); using the order of "
            "the other package and of SuperLU, which can give a slower factorisation than the order of MATLAB.",
            OrderingWarning,
            stacklevel=3,
        )
        for k, p in enumerate(_superlu_orders(h)):
            candidates[f"fallback{k}"] = p
    costs = {name: chol_cost(h, p) for name, p in candidates.items()}
    best = min(costs, key=lambda k: costs[k])
    # MATLAB takes the nested dissection order only if it is strictly cheaper
    if "dissect" in costs and "amd" in costs:
        best = "dissect" if costs["dissect"] < costs["amd"] else "amd"
    p = candidates[best]
    q = etree_postorder(sp.csc_matrix(sp.csr_matrix(h)[p][:, p]))
    return p[q], best if not best.startswith("fallback") else "fallback"
