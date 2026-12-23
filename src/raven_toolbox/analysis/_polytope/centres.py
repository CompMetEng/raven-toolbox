"""Analytic centre and Lewis centre of ``{A x = b}`` inside the box of a barrier.

Ports of ``analytic_center.m`` and ``lewis_center.m``: a primal-dual interior-point iteration on
the central path. Besides the centre they report the coordinates that the iteration finds to be
tight (closer than ``ipm_distance_tol`` to a bound), as the constraints ``C x = d`` that the
presolve adds to ``A x = b``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["analytic_center", "lewis_center"]


def _central_path(a, b, f, opts, x, weighted: bool):
    barrier = f.barrier
    n = a.shape[1]
    if x is None or x.size == 0 or not barrier.feasible(x):
        x = barrier.center.copy()
    lam = np.zeros(n)
    full_step = 0
    t_const = 0.0
    primal_err = dual_err = primal_err_min = np.inf
    primal_factor = 1.0
    dual_factor = 1 + np.linalg.norm(b)
    idx = np.zeros(0, dtype=int)
    solver = f.new_solver(a, "doubledouble")
    w = np.ones(x.shape)
    wp = w
    empty = a.shape[0] == 0
    for _ in range(opts.ipm_max_iter):
        grad, hess = f.lewis_center_oracle(x, wp) if weighted else f.analytic_center_oracle(x)

        rx = lam - grad
        rs = b - a @ x

        # stagnation
        primal_err_min = min(primal_err, primal_err_min)
        primal_err = np.linalg.norm(rx) / primal_factor
        dual_err_last = dual_err
        dual_err = np.linalg.norm(rs) / dual_factor
        feasible = barrier.feasible(x)
        if dual_err > (1 - 0.9 * t_const) * dual_err_last or primal_err > 10 * primal_err_min or not feasible:
            dist = barrier.boundary_distance(x)
            idx = np.flatnonzero(dist < opts.ipm_distance_tol)
            if idx.size:
                break

        # step direction
        hinv = 1 / hess
        solver.set_scale(hinv)
        if empty:  # without constraints solve() returns an empty vector
            dr1 = np.zeros(x.shape)
            dr2 = np.zeros(x.shape)
        else:
            dr1 = a.T @ solver.solve(rs)
            dr2 = a.T @ solver.solve(a @ (hinv * rx))
        dx1 = hinv * dr1
        dx2 = hinv * (rx - dr2)

        # step size
        dx = dx1 + dx2
        t_grad = min(barrier.step_size(x, dx), 1.0)
        dx = dx1 + t_grad * dx2
        t_const = min(0.99 * barrier.step_size(x, dx), 1.0)
        t_grad = t_grad * t_const

        x = x + t_const * dx
        lam = lam - dr2

        if weighted:
            w_new = np.maximum(solver.leverage_score_complement(0), 0) + 1e-8
            w = (w + w_new) / 2
            wp = w ** (1 - 1 / 8)

        if not barrier.feasible(x):
            break

        if t_grad == 1:
            full_step += 1
            with np.errstate(divide="ignore"):  # log(0) is -inf, as in MATLAB
                log_ratio = np.log(dual_err / opts.ipm_dual_tol)
            if full_step > log_ratio and full_step > 8:
                break
        else:
            full_step = 0

    if idx.size == 0:
        dist = barrier.boundary_distance(x)
        idx = np.flatnonzero(dist < opts.ipm_distance_tol)

    if idx.size:
        a_, b_ = barrier.boundary(x)
        c = sp.csr_matrix(a_)[idx, :]
        d = b_[idx]
    else:
        c = sp.csr_matrix((0, n))
        d = np.zeros(0)
    return x, c, d, wp


def analytic_center(a, b, f, opts, x=None):
    """Minimiser of the barrier on ``{A x = b}``.

    Returns ``(x, C, d)``: the centre and the detected constraints ``C x = d`` of the coordinates
    that are tight (the domain is not full-dimensional in ``{A x = b}``).
    """
    x, c, d, _ = _central_path(a, b, f, opts, x, weighted=False)
    return x, c, d


def lewis_center(a, b, f, opts, x=None):
    """Minimiser of the weighted barrier with Lewis weights, on ``{A x = b}``.

    Returns ``(x, C, d, wp)`` with the weights ``wp`` of the last iteration (the Lewis weights to the
    power ``1 - 1/8``).
    """
    return _central_path(a, b, f, opts, x, weighted=True)
