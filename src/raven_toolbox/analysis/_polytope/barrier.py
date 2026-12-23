"""Logarithmic barriers of the box ``lb <= x <= ub``.

Ports of ``TwoSidedBarrier.m`` and ``WeightedTwoSidedBarrier.m``. The barrier is
``phi(x) = -sum log(x - lb) - sum log(ub - x)``; the weighted barrier multiplies every term
by a weight ``w``. A point is a vector of length ``n`` (the presolve) or an array
``(lanes, n)`` (the sampler); the bounds broadcast over the lanes and reductions run over
the last axis.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["TwoSidedBarrier", "WeightedTwoSidedBarrier"]


class TwoSidedBarrier:
    """The barrier of ``lb <= x <= ub`` (infinite bounds allowed).

    Parameters
    ----------
    lb, ub : ndarray, shape (n,)
        Bounds, ``lb < ub`` for every coordinate.

    Attributes
    ----------
    extra_hessian : float or ndarray
        Term added to the Hessian, which keeps it positive for free coordinates.
    center : ndarray
        A point inside the box (the middle; 1e6 from the finite bound of a half-open coordinate;
        0 for a free coordinate).
    """

    def __init__(self, lb, ub):
        self.extra_hessian = 0.0
        self.set_bound(lb, ub)

    def set_bound(self, lb, ub) -> None:
        """Replace the bounds."""
        lb = np.asarray(lb, dtype=np.float64).reshape(-1)
        ub = np.asarray(ub, dtype=np.float64).reshape(-1)
        self.n = lb.size
        if ub.size != self.n:
            raise ValueError("the lower and upper bounds must have the same length")
        if not np.all(lb < ub):
            raise ValueError("every lower bound must be below its upper bound")
        self.lb = lb
        self.ub = ub
        self.upper_idx = np.flatnonzero(lb == -np.inf)
        self.lower_idx = np.flatnonzero(ub == np.inf)
        self.free_idx = np.flatnonzero((lb == -np.inf) & (ub == np.inf))
        with np.errstate(invalid="ignore"):
            c = (ub + lb) / 2
        c[self.lower_idx] = lb[self.lower_idx] + 1e6
        c[self.upper_idx] = ub[self.upper_idx] - 1e6
        c[self.free_idx] = 0
        self.center = c

    def feasible(self, x) -> np.ndarray:
        """Whether ``x`` is inside the box (per lane for an array of lanes)."""
        return np.all((x > self.lb) & (x < self.ub), axis=-1)

    def step_size(self, x, v) -> float:
        """Largest step from the point ``x`` (a vector) in the direction ``v`` that stays inside the box."""
        max_step = 1e16
        pos = v > 0
        t1 = np.min((self.ub[pos] - x[pos]) / v[pos]) if pos.any() else max_step
        neg = v < 0
        t2 = np.min((self.lb[neg] - x[neg]) / v[neg]) if neg.any() else max_step
        return min(t1, t2, max_step)

    def boundary(self, x):
        """Normals ``(a, b)`` of the bound each coordinate of ``x`` is nearest to: ``a`` is the diagonal
        matrix of the signs and ``b`` the matching right-hand sides, so the active bound is ``a x = b``."""
        below = x < self.center
        b = self.ub.copy()
        b[below] = -self.lb[below]
        a = np.where(below, -1.0, 1.0)
        return sp.diags(a, format="csr"), b

    def gradient(self, x):
        return 1 / (self.ub - x) - 1 / (x - self.lb)

    def hessian(self, x):
        return 1 / ((x - self.lb) * (x - self.lb)) + 1 / ((self.ub - x) * (self.ub - x)) + self.extra_hessian

    def tensor(self, x):
        """Third derivative."""
        return -2 * (1 / ((x - self.lb) ** 3) - 1 / ((self.ub - x) ** 3))

    def quadratic_form_gradient(self, x, u):
        """Minus the gradient of ``u' hess(phi(x)) u`` with respect to ``x``."""
        return u * u * self.tensor(x)

    def boundary_distance(self, x):
        """Distance of every coordinate to its nearest bound."""
        return np.abs(np.minimum(x - self.lb, self.ub - x))

    def hessian_norm(self, x, d):
        return (d * d) * self.hessian(x)


class WeightedTwoSidedBarrier(TwoSidedBarrier):
    """The barrier with a weight ``w`` (length ``n``) on every term."""

    def __init__(self, lb, ub, w):
        super().__init__(lb, ub)
        self.w = np.array(w, dtype=np.float64).reshape(-1)

    def gradient(self, x):
        return self.w / (self.ub - x) - self.w / (x - self.lb)

    def hessian(self, x):
        return self.w / ((x - self.lb) * (x - self.lb)) + self.w / ((self.ub - x) * (self.ub - x)) + self.extra_hessian

    def tensor(self, x):
        return -2 * (self.w / ((x - self.lb) ** 3) - self.w / ((self.ub - x) ** 3))
