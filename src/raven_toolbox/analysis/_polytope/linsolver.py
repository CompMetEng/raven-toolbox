"""Linear solves with ``A diag(w) A'`` on top of the compiled factorisation.

:class:`LinearSolver` follows the ``MexSolver`` class of the MATLAB package: the factor is
recomputed when the weights change, ``approx_solve`` applies the factor once, and ``solve``
refines the result with preconditioned conjugate gradients (:func:`batch_pcg`) until the
residual is below ``1e-12`` of the right-hand side. Vectors of a solver with four lanes have
the shape ``(4, length)``; a solver with one lane (``lanes=0``) takes and returns
one-dimensional vectors.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from raven_toolbox.analysis._polytope.solver import Solver, load_library

__all__ = ["LinearSolver", "batch_pcg"]

_EPS = np.finfo(float).eps


def batch_pcg(x, b, op, tol: float, max_iter: int):
    """Solve ``A diag(w) A' y = b`` from the start ``x`` with the factor of ``op`` as preconditioner.

    Port of ``batch_pcg.m``. ``op`` provides ``aw_at`` (the product with ``A diag(w) A'``) and
    ``approx_solve``. Returns ``(x, iterations, flag)``: ``flag`` is 0 for success, 1 for
    stagnation and 2 when the tolerance was not reached; in both failure cases ``x`` is the
    approximate solution of ``b``.
    """
    flag = 0
    r = b - op.aw_at(x)
    rz = 1.0
    b_norm = np.sqrt(np.sum(b * b, axis=-1, keepdims=True))
    r_norm = np.sqrt(np.sum(r * r, axis=-1, keepdims=True))
    if np.all(r_norm <= tol * b_norm):
        return x, 0, 0
    p = None
    iteration = 0
    for iteration in range(1, max_iter + 1):
        z = op.approx_solve(r)
        rz_prev = rz
        rz = np.sum(r * z, axis=-1, keepdims=True)
        if np.any(rz < -_EPS) or not np.all(np.isfinite(rz)):
            flag = 1
            break
        if iteration == 1:
            p = z
        else:
            p = z + (rz / rz_prev) * p
        ap = op.aw_at(p)
        p_ap = np.sum(p * ap, axis=-1, keepdims=True)
        if np.any(p_ap <= 0) or not np.all(np.isfinite(p_ap)):
            flag = 1
            break
        alpha = rz / p_ap
        x = x + alpha * p
        r = r - alpha * ap
        r_norm = np.sqrt(np.sum(r * r, axis=-1, keepdims=True))
        if np.all(r_norm <= tol * b_norm):
            return x, iteration, 0
    if flag != 1:
        flag = 2
    return op.approx_solve(b), iteration, flag


class LinearSolver:
    """Factorisation of ``A diag(w) A'`` with the interface of the MATLAB ``MexSolver``.

    Parameters
    ----------
    a : sparse matrix, shape (m, n)
        The constraint matrix.
    precision : float or {"double", "doubledouble"}
        Accuracy estimate above which a lane is recomputed in double-double precision;
        ``"double"`` is 1e-6 and ``"doubledouble"`` is 0 (every lane in double-double precision).
    k : int
        Number of lanes: 0 for a single system, 4 for four systems at once.
    threads : int
        Threads for the double-double lanes (build with OpenMP only).
    build : str
        ``"auto"``, ``"serial"`` or ``"openmp"``.
    seed : int
        Seed of the random sketch of the leverage scores.
    """

    def __init__(self, a, precision="double", k: int = 0, threads: int = 1, build: str = "auto", seed: int = 0):
        if isinstance(precision, str):
            try:
                precision = {"double": 1e-6, "doubledouble": 0.0}[precision]
            except KeyError:
                raise ValueError("Unsupported precision mode") from None
        self.a = sp.csr_matrix(a)
        self.at = self.a.T.tocsr()
        self.k = k
        self.m, self.n = self.a.shape
        self.precision = precision
        self.w = None
        self.w_solve = None
        self.initialized = False
        self.accuracy = None
        self.threads = 1
        self.lib = load_library(k, build)
        self.solver = Solver(self.lib, self.a, seed)
        self.solver.set_accuracy_target(precision)
        self.set_threads(threads)
        if self.n == 0:
            self.w = np.zeros(0) if k == 0 else np.zeros((k, 0))
            self.accuracy = self.solver.decompose(self.w)

    @property
    def has_openmp(self) -> bool:
        return self.lib.has_openmp

    def set_threads(self, threads: int) -> None:
        """Threads for the double-double lanes; the serial build ignores the request."""
        self.threads = int(threads)
        if self.k > 1 and threads > 1:
            self.solver.set_threads(threads)
            self.threads = self.solver.get_threads()

    def set_scale(self, w) -> None:
        """Set the weights ``w`` and factorise when they differ from the last ones."""
        self.initialized = True
        w = np.asarray(w, dtype=np.float64)
        if self.w is None or self.w.shape != w.shape or not np.all(w == self.w):
            self.accuracy = self.solver.decompose(w)
            self.w = w.copy()
        self.w_solve = w

    def diag_l(self) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        return self.solver.diag_l()

    def logdet(self) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        out = self.solver.logdet()
        return out[0] if self.k == 0 else out

    def leverage_score_complement(self, n_sketch: int = 0) -> np.ndarray:
        """``1 - w .* diag(A' (A diag(w) A')^-1 A)``; may be negative (the estimate is unbiased)."""
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        return self.solver.leverage_score_complement(n_sketch)

    def decompose_count(self) -> np.ndarray:
        return self.solver.decompose_count()

    def approx_solve(self, b) -> np.ndarray:
        """One application of the factor."""
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        return self.solver.solve(b)

    def solve(self, b, w=None, x0=None) -> np.ndarray:
        """Solve ``A diag(w) A' y = b`` by conjugate gradients to a relative residual of 1e-12."""
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        b = np.asarray(b, dtype=np.float64)
        if x0 is None:
            x0 = np.zeros_like(b)
        if w is not None:
            self.w_solve = np.asarray(w, dtype=np.float64)
        x, _, _ = batch_pcg(x0, b, self, 1e-12, 20)
        return x

    def aw_at(self, b) -> np.ndarray:
        """``A diag(w) A' b`` with the weights of the last solve."""
        if not self.initialized:
            raise RuntimeError("the linear solver is used before set_scale")
        if self.k == 0:
            return self.a @ (self.w_solve * (self.at @ b))
        return (self.a @ (((self.at @ b.T).T) * self.w_solve).T).T
