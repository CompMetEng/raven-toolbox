"""Preparation of the polytope: standardisation, presolve and centre (``Polytope.m``).

The problem ``{A_eq x = b_eq, A_ineq x <= b_ineq, lb <= x <= ub}`` is brought into the form
``{z = T x + y : A x = b, lb <= x <= ub}`` for the sampler. The presolve scales the system,
splits dense columns, removes dependent rows and variables fixed by the equality constraints,
and moves the coordinates that the interior-point iteration finds to be tight into the equality
constraints, until nothing changes. The Lewis centre of the result is the start of the chains.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from raven_toolbox.analysis._polytope.barrier import TwoSidedBarrier
from raven_toolbox.analysis._polytope.centres import analytic_center, lewis_center
from raven_toolbox.analysis._polytope.linsolver import LinearSolver

__all__ = [
    "Polytope",
    "PolytopeError",
    "PolytopeInfeasible",
    "PolytopeNumerical",
    "PolytopeWarning",
    "gmscale",
]

_EPS = np.finfo(float).eps


class PolytopeError(RuntimeError):
    """The polytope cannot be prepared."""


class PolytopeInfeasible(PolytopeError):
    """The equality constraints are inconsistent or the domain has no interior point."""


class PolytopeNumerical(PolytopeError):
    """The domain is so thin in some directions that the solver cannot keep the equality constraints."""


class PolytopeWarning(UserWarning):
    """The domain seems to be unbounded."""


def _next_pow2_exponent(x: np.ndarray) -> np.ndarray:
    """MATLAB's ``nextpow2``: the smallest integer ``p`` with ``2**p >= |x|`` (0 for 0)."""
    x = np.abs(x)
    out = np.zeros(x.shape)
    nz = x > 0
    out[nz] = np.ceil(np.log2(x[nz]))
    return out


def _col_max(m: sp.csr_matrix) -> np.ndarray:
    return np.asarray(m.max(axis=0).todense()).ravel() if m.nnz else np.zeros(m.shape[1])


def _row_max(m: sp.csr_matrix) -> np.ndarray:
    return np.asarray(m.max(axis=1).todense()).ravel() if m.nnz else np.zeros(m.shape[0])


def gmscale(a, scltol: float = 0.9):
    """Geometric-mean scaling of a sparse matrix (``gmscale.m``, Saunders).

    Returns ``(cscale, rscale)`` such that ``diag(1/rscale) A diag(1/cscale)`` has entries near 1;
    the scales are powers of two.
    """
    a = abs(sp.csr_matrix(a))
    m, n = a.shape
    maxpass = 10
    aratio = 1e50
    damp = 1e-4
    rscale = np.ones(m)
    cscale = np.ones(n)
    for npass in range(maxpass + 1):
        # largest column ratio; new column scales except on pass 0
        rscale[rscale == 0] = 1
        sa = sp.diags(1 / rscale) @ a
        sa = sp.csr_matrix(sa)
        inv = sa.copy()
        inv.data = 1 / inv.data
        cmax = _col_max(sa)
        cmin = _col_max(inv)
        cmin = 1 / (cmin + _EPS)
        sratio = np.max(cmax / cmin) if n else 0.0
        if npass > 0:
            cscale = np.sqrt(np.maximum(cmin, damp * cmax) * cmax)
        if npass >= 2 and sratio >= aratio * scltol:
            break
        if npass == maxpass:
            break
        aratio = sratio

        # new row scales for the next pass
        cscale[cscale == 0] = 1
        cscale = 2.0 ** _next_pow2_exponent(cscale)
        sa = sp.csr_matrix(a @ sp.diags(1 / cscale))
        inv = sa.copy()
        inv.data = 1 / inv.data
        rmax = _row_max(sa)
        rmin = _row_max(inv)
        rmin = 1 / (rmin + _EPS)
        rscale = np.sqrt(np.maximum(rmin, damp * rmax) * rmax)
        rscale = 2.0 ** _next_pow2_exponent(rscale)

    # the biggest element of each scaled column becomes 1
    rscale[rscale == 0] = 1
    sa = sp.csr_matrix(sp.diags(1 / rscale) @ a)
    cscale = _col_max(sa)
    cscale[cscale == 0] = 1
    cscale = 2.0 ** _next_pow2_exponent(cscale)
    return cscale, rscale


def _etree_postorder(h: sp.csc_matrix) -> np.ndarray:
    """Post-order of the elimination tree of a symmetric matrix (the permutation ``Q`` of MATLAB's ``etree``)."""
    n = h.shape[0]
    parent = np.full(n, -1)
    ancestor = np.full(n, -1)
    indptr, indices = h.indptr, h.indices
    for j in range(n):
        for i in indices[indptr[j]:indptr[j + 1]]:
            while i != -1 and i < j:
                nxt = ancestor[i]
                ancestor[i] = j
                if nxt == -1:
                    parent[i] = j
                i = nxt
    children: list[list[int]] = [[] for _ in range(n)]
    roots = []
    for v in range(n):
        if parent[v] == -1:
            roots.append(v)
        else:
            children[parent[v]].append(v)
    order = []
    for root in roots:
        stack = [(root, 0)]
        while stack:
            v, k = stack.pop()
            if k < len(children[v]):
                stack.append((v, k + 1))
                stack.append((children[v][k], 0))
            else:
                order.append(v)
    return np.array(order, dtype=int)


def _chol_cost(h: sp.csc_matrix, perm: np.ndarray) -> float:
    """Sum of the squared column counts of the Cholesky factor of ``H[perm, perm]``."""
    hp = sp.csc_matrix(h[perm][:, perm])
    try:
        lu = spla.splu(hp, permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    except RuntimeError:
        return np.inf
    counts = np.diff(lu.L.tocsc().indptr)
    return float(np.sum(counts.astype(float) ** 2))


class Polytope:
    """The prepared polytope ``{z = T x + y : A x = b, lb <= x <= ub}``.

    Parameters
    ----------
    problem : dict
        Keys ``aeq``, ``beq``, ``aineq``, ``bineq``, ``lb`` and ``ub`` (all optional; a missing ``lb``
        or ``ub`` is unbounded, a missing right-hand side is zero). The density is uniform.
    opts : Options
        Options of the sampler; the presolve uses ``opts.presolve``, ``opts.extra_hessian``,
        ``opts.solver_build`` and ``opts.seed``.

    Attributes
    ----------
    A, b : the constraints ``A x = b`` of the reduced problem.
    T, y : the map back to the original variables, ``z = T x + y``.
    barrier : TwoSidedBarrier of the box ``lb <= x <= ub``.
    center : the Lewis centre, start of the chains.
    w : Lewis weights of the coordinates.
    n : number of variables of the reduced problem.
    width : estimate of the width of every variable.
    original : the standardised problem.
    """

    def __init__(self, problem: dict, opts):
        self.opts = opts.presolve
        self.sampler_opts = opts
        self._solver_calls = 0
        self._seed = 0 if opts.seed is None else int(opts.seed)
        self.check_consistency = True
        p = self._standardize(problem)
        self.original = p

        # {A x = b, lb <= x <= ub}
        n_p = p["aeq"].shape[1]
        n_ineq = p["aineq"].shape[0]
        n_eq = p["aeq"].shape[0]
        self.A = sp.csr_matrix(sp.bmat([[p["aeq"], sp.csr_matrix((n_eq, n_ineq))],
                                        [p["aineq"], sp.identity(n_ineq)]], format="csr"))
        self.b = np.concatenate([p["beq"], p["bineq"]])
        lb = np.concatenate([p["lb"], np.zeros(n_ineq)])
        ub = np.concatenate([p["ub"], np.full(n_ineq, np.inf)])
        self.center: Any = None

        # variables with lb == ub move to A x = b
        with np.errstate(invalid="ignore"):
            fixed = np.abs(ub - lb) < _EPS * (1 + np.abs(ub) + np.abs(lb))
        if fixed.any():
            eye = sp.identity(lb.size, format="csr")
            self.A = sp.vstack([eye[np.flatnonzero(fixed)], self.A], format="csr")
            self.b = np.concatenate([(lb[fixed] + ub[fixed]) / 2, self.b])
            ub = ub.copy()
            lb = lb.copy()
            ub[fixed] = np.inf
            lb[fixed] = -np.inf
        # original variables whose bound is replaced by +-1e7
        self.clipped = np.flatnonzero((lb[:n_p] < -1e7) | (ub[:n_p] > 1e7))
        self.barrier = TwoSidedBarrier(np.maximum(lb, -1e7), np.minimum(ub, 1e7))
        self.barrier.extra_hessian = opts.extra_hessian

        # T x + y
        t = sp.lil_matrix((n_p, lb.size))
        t.setdiag(1.0)
        self.T = sp.csr_matrix(t)
        self._update_t()
        self.y = np.zeros(n_p)

        if self.opts.run_simplify:
            self._simplify()
            if self.center is None:
                self.center, _, _ = analytic_center(self.A, self.b, self, self.opts, self.center)
            self._shift_barrier(self.center)
            self._reorder()
        else:
            self._reorder()
        self.b = np.asarray(self.b).reshape(-1)

        # warning for an unbounded polytope
        self.width = self._estimate_width(self.center)
        if np.max(self.width, initial=0) > 1e9:
            warnings.warn(
                "Domain seems to be unbounded. Add bounds to the variables.", PolytopeWarning, stacklevel=2
            )
        if self.n > 0 and self.clipped.size:
            width_clipped = np.abs(self.Ta[self.clipped]) * self.width[self.Tidx[self.clipped]]
            if np.any(width_clipped > 1e6):
                warnings.warn(
                    f"Domain seems to be unbounded in {int(np.sum(width_clipped > 1e6))} variable(s): their bounds "
                    "beyond 1e7 are clipped to 1e7 and the samples depend on this clipping. "
                    "Add bounds to the variables.",
                    PolytopeWarning,
                    stacklevel=2,
                )

        # recentre and make sure the centre is feasible
        self.center, _, _, self.w = lewis_center(self.A, self.b, self, self.opts, self.center)
        _, hess = self.lewis_center_oracle(self.center, self.w)
        if self.A.shape[0]:
            solver = self.new_solver(self.A, "doubledouble")
            solver.set_scale(1 / hess)
            self.center = self.center + (self.A.T @ solver.solve(self.b - self.A @ self.center)) / hess
        if np.any(self.center > self.barrier.ub) or np.any(self.center < self.barrier.lb):
            raise PolytopeInfeasible("The algorithm cannot find a feasible point.")
        self._refine_center()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def new_solver(self, a, precision="double", k: int = 0, threads: int = 1) -> LinearSolver:
        """A solver for ``a`` on the build of the sampler options; the sketch seed differs for every solver."""
        self._solver_calls += 1
        seed = int(np.random.SeedSequence([self._seed, self._solver_calls]).generate_state(1)[0])
        return LinearSolver(a, precision, k, threads, self.sampler_opts.solver_build, seed)

    @staticmethod
    def _standardize(problem: dict) -> dict:
        """Fill the missing fields of the problem (``standardize_problem.m``)."""
        p = dict(problem)
        known = {"aeq", "beq", "aineq", "bineq", "lb", "ub"}
        extra = set(p) - known
        if extra:
            raise ValueError(f"unknown fields in the problem: {sorted(extra)}")

        def given(key):
            v = p.get(key)
            if sp.issparse(v):
                return v.shape[0] > 0 and v.shape[1] > 0
            return v is not None and np.size(v) > 0

        if given("aeq"):
            n = p["aeq"].shape[1]
        elif given("aineq"):
            n = p["aineq"].shape[1]
        elif given("lb"):
            n = len(p["lb"])
        elif given("ub"):
            n = len(p["ub"])
        else:
            raise ValueError("For unconstrained problems, an initial point is required.")
        p["aeq"] = sp.csr_matrix(p["aeq"]) if given("aeq") else sp.csr_matrix((0, n))
        p["beq"] = np.asarray(p["beq"], dtype=float).reshape(-1) if given("beq") else np.zeros(p["aeq"].shape[0])
        p["aineq"] = sp.csr_matrix(p["aineq"]) if given("aineq") else sp.csr_matrix((0, n))
        p["bineq"] = (
            np.asarray(p["bineq"], dtype=float).reshape(-1) if given("bineq") else np.zeros(p["aineq"].shape[0])
        )
        p["lb"] = np.asarray(p["lb"], dtype=float).reshape(-1) if given("lb") else np.full(n, -np.inf)
        p["ub"] = np.asarray(p["ub"], dtype=float).reshape(-1) if given("ub") else np.full(n, np.inf)
        assert p["aineq"].shape == (len(p["bineq"]), n)
        assert p["aeq"].shape == (len(p["beq"]), n)
        assert p["lb"].size == n and p["ub"].size == n
        assert np.all(p["lb"] <= p["ub"])
        return p

    def _update_t(self) -> None:
        """Rows of ``T`` have at most one non-zero entry; ``T x = x[Tidx] * Ta``."""
        t = sp.csr_matrix(self.T)
        t.eliminate_zeros()
        self.T = t
        counts = np.diff(t.indptr)
        assert counts.size == 0 or counts.max() <= 1
        self.n = t.shape[1]
        self.Tidx = np.zeros(t.shape[0], dtype=int)
        has = counts == 1
        self.Tidx[has] = t.indices[t.indptr[:-1][has]]
        self.Ta = np.asarray(t.sum(axis=1)).ravel()

    # ------------------------------------------------------------------ #
    # oracles (the density is uniform, so only the barrier contributes)
    # ------------------------------------------------------------------ #
    def analytic_center_oracle(self, x):
        return self.barrier.gradient(x), self.barrier.hessian(x)

    def lewis_center_oracle(self, x, w):
        return w * self.barrier.gradient(x), w * self.barrier.hessian(x)

    # ------------------------------------------------------------------ #
    # presolve
    # ------------------------------------------------------------------ #
    def _refine_center(self) -> None:
        """Repair a centre that misses ``A x = b``.

        For a polytope that is extremely thin in some directions the linear solve is not accurate and
        the centre misses the equality constraints by a large amount. A few refinement steps repair a
        small miss; if the miss stays large the solver cannot sample this domain and the preparation
        stops here instead of returning draws off the domain.
        """
        if self.A.shape[0] == 0:
            return
        _, hess = self.lewis_center_oracle(self.center, self.w)
        x = self.center
        rel = np.inf
        for it in range(6):
            r = self.b - self.A @ x
            rel = np.max(np.abs(r) / (1 + np.abs(self.b) + abs(self.A) @ np.abs(x)))
            if rel <= 1e-10 or it == 5:
                break
            solver = self.new_solver(self.A, "doubledouble")
            solver.set_scale(1 / hess)
            x_new = x + (self.A.T @ solver.solve(r)) / hess
            if np.any(x_new >= self.barrier.ub) or np.any(x_new <= self.barrier.lb):
                break
            x = x_new
        if rel > 1e-3:
            raise PolytopeNumerical(
                "The domain is so thin in some directions that the solver cannot keep the equality constraints "
                f"(the centre misses them by {rel:.1e} relative to the size of the terms). The ratio of the "
                f"largest to the smallest width of the variables is {np.max(self.width) / max(np.min(self.width), _EPS):.1e}."
            )
        self.center = x

    def _estimate_width(self, x=None) -> np.ndarray:
        """Width of the Dikin ellipse: ``w_i = sqrt(e_i' H^{-1/2} (I - P) H^{-1/2} e_i)``."""
        if self.A.shape[0] == 0:
            hess = np.ones(self.A.shape[1]) if x is None or x.size == 0 else self.analytic_center_oracle(x)[1]
            return np.sqrt(1 / hess) + _EPS
        solver = self.new_solver(self.A, "doubledouble")
        if x is None or np.size(x) == 0:
            hess = np.ones(self.A.shape[1])
        else:
            _, hess = self.analytic_center_oracle(x)
        solver.set_scale(1 / hess)
        tau = solver.leverage_score_complement()
        return np.sqrt(np.maximum(tau, 0) / hess) + _EPS

    def _simplify(self) -> None:
        self._rescale()
        self._split_dense_cols(self.opts.split_dense_cols)
        self._reorder()
        changed = True
        while changed:
            while changed:
                changed = False
                changed = self._remove_dependent_rows() or changed
                changed = self._remove_fixed_variables() or changed  # only after the dependent rows are removed
                self._reorder()
            self.check_consistency = False  # the rows that follow come from approximate centres
            changed = self._extract_collapsed_variables()

    def _append_map(self, s, z=None) -> None:
        """Change of variables ``x = S w + z``; only ``A``, ``b``, ``T`` and ``y`` are updated, not the bounds."""
        s = sp.csr_matrix(s)
        if z is None:
            z = np.zeros(s.shape[0])
        self.b = self.b - self.A @ z
        self.A = sp.csr_matrix(self.A @ s)
        self.y = self.y + self.T @ z
        self.T = sp.csr_matrix(self.T @ s)
        self._update_t()

    def _rescale(self) -> None:
        """Scale rows and columns of ``A`` towards entries of size 1."""
        if min(self.A.shape) <= 1:
            return
        hess = np.ones(self.A.shape[1])
        cscale, rscale = gmscale(self.A @ sp.diags(1 / np.sqrt(hess)), 0.9)
        self.A = sp.csr_matrix(sp.diags(1 / rscale) @ self.A)
        self.b = self.b / rscale
        self.barrier.set_bound(self.barrier.lb * cscale, self.barrier.ub * cscale)
        self._append_map(sp.diags(1 / cscale))
        if self.center is not None:
            self.center = self.center * cscale

    def _shift_barrier(self, x) -> None:
        self._append_map(sp.identity(x.size), x)
        self.barrier.set_bound(self.barrier.lb - x, self.barrier.ub - x)
        if self.center is not None:
            self.center = self.center - x

    def _remove_fixed_variables(self) -> bool:
        """Remove the variables that ``A x = b`` fixes."""
        tol = self.opts.remove_fixed_variables_tol
        d = self._estimate_width()
        x = self._min_norm_solution(self.A, self.b)
        x[np.abs(x) < tol] = 0
        fixed = d < tol * (1 + np.abs(x))
        if not fixed.any():
            return False
        s = sp.identity(self.n, format="csc")[:, np.flatnonzero(~fixed)]
        self._append_map(s, x * fixed)
        self.barrier.set_bound(self.barrier.lb[~fixed], self.barrier.ub[~fixed])
        if self.center is not None:
            self.center = self.center[~fixed]
        return True

    def _min_norm_solution(self, a, b) -> np.ndarray:
        """``A' (A A')^-1 b``."""
        if a.shape[0] == 0:
            return np.zeros(a.shape[1])
        solver = self.new_solver(a, "doubledouble")
        solver.set_scale(np.ones(a.shape[1]))
        return a.T @ solver.solve(b)

    def _reorder(self) -> None:
        """Order the rows of ``A`` so that the Cholesky factor of ``A A'`` has little fill.

        The candidates are minimum-degree, column-approximate-minimum-degree and reverse
        Cuthill-McKee orders; the cheapest by the sum of the squared column counts of the factor is
        followed by a post-order of its elimination tree.
        """
        m = self.A.shape[0]
        if m <= 1:
            return
        h = sp.csc_matrix(self.A @ self.A.T + sp.identity(m))
        candidates = [np.arange(m)]
        for spec in ("MMD_AT_PLUS_A", "COLAMD"):
            try:
                lu = spla.splu(h, permc_spec=spec, diag_pivot_thresh=0.0, options={"SymmetricMode": True})
                candidates.append(np.asarray(lu.perm_c, dtype=int))
            except RuntimeError:
                pass
        candidates.append(np.asarray(sp.csgraph.reverse_cuthill_mckee(h, symmetric_mode=True), dtype=int))
        costs = [_chol_cost(h, c) for c in candidates]
        p = candidates[int(np.argmin(costs))]
        q = _etree_postorder(sp.csc_matrix(h[p][:, p]))
        p = p[q]
        self.A = sp.csr_matrix(self.A[p])
        self.b = self.b[p]

    def _remove_dependent_rows(self) -> bool:
        """Remove the redundant rows of ``A``."""
        # with a zero row diag(L) does not show the dependent rows, so the zero rows go first
        zero_rows = np.diff(self.A.indptr) == 0
        if self.check_consistency and np.any(np.abs(self.b[zero_rows]) > 1e-8 * (1 + np.abs(self.b[zero_rows]))):
            raise PolytopeInfeasible("The equality constraints are inconsistent (a constraint 0 = b with b != 0).")
        self.A = sp.csr_matrix(self.A[~zero_rows])
        self.b = self.b[~zero_rows]
        if self.A.shape[0] == 0:
            return False

        solver = self.new_solver(self.A, "doubledouble")
        solver.set_scale(np.ones(self.A.shape[1]))
        dl = solver.diag_l()
        keep = np.flatnonzero((dl > 1e-12) & (dl < 1e64))
        if keep.size == self.A.shape[0]:
            return False

        # the removed rows must follow from the kept rows, otherwise A x = b has no solution
        drop = np.setdiff1d(np.arange(self.A.shape[0]), keep)
        x = self._min_norm_solution(sp.csr_matrix(self.A[keep]), self.b[keep])
        if self.check_consistency:
            a_j = sp.csr_matrix(self.A[drop])
            tol_j = 1e-8 * (1 + np.abs(self.b[drop]) + abs(a_j) @ np.abs(x))
            if np.any(np.abs(a_j @ x - self.b[drop]) > tol_j):
                raise PolytopeInfeasible(
                    f"The equality constraints are inconsistent: {drop.size} dependent constraint(s) contradict the others."
                )
        self.A = sp.csr_matrix(self.A[keep])
        self.b = self.b[keep]
        return True

    def _extract_collapsed_variables(self) -> bool:
        """Move the variables that are tight at the analytic centre into the constraints."""
        self.center, ac, bc = analytic_center(self.A, self.b, self, self.opts, self.center)
        changed = ac.shape[0] > 0
        self.A = sp.csr_matrix(sp.vstack([ac, self.A], format="csr"))
        self.b = np.concatenate([bc, self.b])
        return changed

    def _split_dense_cols(self, max_nz: int) -> None:
        """Rewrite the system so that no column has more than ``max_nz`` non-zeros.

        The lower half of a dense column moves into a new column ``j`` with a new row ``x_i - x_j = 0``
        that links it to the old column ``i``; the new variable has the bounds of the old one.
        """
        a = self.A
        if a.shape[0] == 0 or a.shape[0] <= max_nz:
            return
        if a.nnz > max_nz * a.shape[1]:
            return  # too dense
        a_ = sp.csc_matrix(a)
        a_.eliminate_zeros()
        a_.sort_indices()
        nz_counts = np.diff(a_.indptr)
        lb, ub = self.barrier.lb.copy(), self.barrier.ub.copy()
        b = self.b
        while nz_counts.max() > max_nz:
            m_, n_ = a_.shape
            bad = np.flatnonzero(nz_counts > max_nz)
            nb = bad.size
            coo = a_.tocoo()
            rows, cols, data = coo.row.copy(), coo.col.copy(), coo.data.copy()
            for j, i in enumerate(bad):
                nz = a_.indices[a_.indptr[i]:a_.indptr[i + 1]]
                midpoint = nz[nz.size // 2 - 1]
                moved = (cols == i) & (rows > midpoint)
                cols[moved] = n_ + j
            link_rows = np.concatenate([m_ + np.arange(nb), m_ + np.arange(nb)])
            link_cols = np.concatenate([bad, n_ + np.arange(nb)])
            link_data = np.concatenate([np.ones(nb), -np.ones(nb)])
            a_ = sp.csc_matrix(
                (np.concatenate([data, link_data]), (np.concatenate([rows, link_rows]), np.concatenate([cols, link_cols]))),
                shape=(m_ + nb, n_ + nb),
            )
            a_.sort_indices()
            b = np.concatenate([b, np.zeros(nb)])
            lb = np.concatenate([lb, lb[bad]])
            ub = np.concatenate([ub, ub[bad]])
            nz_counts = np.diff(a_.indptr)
        self.b = b
        self.T = sp.csr_matrix(sp.hstack([self.T, sp.csr_matrix((self.T.shape[0], ub.size - self.T.shape[1]))]))
        self._update_t()
        self.A = sp.csr_matrix(a_)
        self.n = lb.size
        self.barrier.set_bound(lb, ub)
