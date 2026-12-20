"""The Hamiltonian of the constrained Riemannian dynamics and its integrator (``Hamiltonian.m``, ``implicit_midpoint.m``).

``H(x, v) = U(x) + K(x, v)`` with ``U(x) = 1/2 (log det g + log det A g^-1 A')`` and
``K(x, v) = 1/2 v' (g^-1 - g^-1 A' (A g^-1 A')^-1 A g^-1) v``, where ``g`` is the (diagonal)
Hessian of the barrier. A state is an array ``(lanes, n)``: one chain per lane.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from raven_toolbox.analysis._polytope.linsolver import LinearSolver

__all__ = ["Hamiltonian", "implicit_midpoint"]


class Hamiltonian:
    """The Hamiltonian of a prepared polytope.

    Parameters
    ----------
    polytope : Polytope
        The prepared polytope; its barrier is used (and replaced by the sampler modules).
    opts : Options
        Sampler options: ``simd_len`` (lanes), ``solver_threshold``, ``threads``, ``n_sketch``.
    rng : numpy.random.Generator
        Source of the momentum resampling.
    """

    def __init__(self, polytope, opts, rng: np.random.Generator):
        self.P = polytope
        self.A = polytope.A
        self.b = polytope.b
        self.opts = opts
        self.rng = rng
        self.m, self.n = self.A.shape
        self.k = opts.simd_len
        self.x = np.full((self.k, self.n), np.nan)  # differs from every point, so the first move updates
        self.barrier = polytope.barrier
        self.solver = LinearSolver(
            self.A, opts.solver_threshold, self.k, opts.threads, opts.solver_build,
            seed=int(rng.integers(0, 2**32 - 8)),
        )
        self.at = self.A.T.tocsr()
        self.prepared = False
        self.last_dudx: Any = None
        self.hess: Any = None
        self.lsc: Any = None

    def prepare(self, x) -> None:
        self.move(x)
        if not self.prepared:
            self.solver.set_scale(1 / self.hess)
            self.last_dudx = None
        self.prepared = True

    def resample(self, x, v, momentum: float = 0.0):
        """Draw ``v = sqrt(momentum) v + sqrt(1 - momentum) g^(1/2) N(0, I)``."""
        self.move(x)
        sqrt_hess = np.sqrt(self.hess)
        return np.sqrt(momentum) * v + np.sqrt(1 - momentum) * (sqrt_hess * self.rng.standard_normal((self.k, self.n)))

    def h(self, x, v):
        """The energy ``H(x, v)`` of each lane."""
        self.prepare(x)
        kinetic = 0.5 * np.sum(v * self.dk(x, v)[0], axis=1)
        u = 0.5 * (self.solver.logdet() + np.sum(np.log(self.hess), axis=1))
        return u + kinetic

    def du(self, x):
        """Gradient of ``U``."""
        self.move(x)
        if not self.prepared or self.last_dudx is None:
            self.prepare(x)
            self.lsc = self.solver.leverage_score_complement(self.opts.n_sketch)
            self.last_dudx = self.barrier.tensor(x) * self.lsc / (2 * self.hess)
        return self.last_dudx

    def project(self, x):
        """Project onto ``A x = b``."""
        self.move(x)
        return x + (self._a_t_rows(self.solver.approx_solve(self.b[None, :] - self._x_at(x)))) / self.hess

    def _x_at(self, x):
        """``x A'`` (lanes by m)."""
        return (self.P.A @ x.T).T

    def _a_t_rows(self, y):
        """``y A`` (lanes by n)."""
        return (self.at @ y.T).T

    def dk(self, x, v, want_gradient: bool = False):
        """``dK/dv = (g^-1 - g^-1 A' (A g^-1 A')^-1 A g^-1) v`` and, on request, ``dK/dx = -Dg[dK/dv, dK/dv] / 2``."""
        self.move(x)
        inv_hess_v = v / self.hess
        dkdv = inv_hess_v - self._a_t_rows(self.solver.solve(self._x_at(inv_hess_v))) / self.hess
        if want_gradient:
            return dkdv, -self.barrier.quadratic_form_gradient(x, dkdv) / 2
        return dkdv, None

    def approx_dk(self, x, v, nu):
        """Approximation of ``dk`` that continues the multiplier ``nu`` with one application of the factor."""
        self.move(x)
        dudv_b = self._x_at((v - self._a_t_rows(nu)) / self.hess)
        nu = nu + self.solver.approx_solve(dudv_b)
        dkdv = (v - self._a_t_rows(nu)) / self.hess
        dkdx = -self.barrier.quadratic_form_gradient(x, dkdv) / 2
        return dkdv, dkdx, nu

    def feasible(self, x, v=None):
        r = ~np.any(np.isnan(x), axis=1) & self.barrier.feasible(x)
        if v is not None:
            r = r & ~np.any(np.isnan(v), axis=1)
        return r

    def v_norm(self, x, dv):
        self.move(x)
        return np.sum((dv * dv) / self.hess, axis=1)

    def x_norm(self, x, dx):
        self.move(x)
        return np.sum((dx * dx) * self.hess, axis=1)

    def move(self, x, force_update: bool = False) -> None:
        """Update the cached Hessian for the point ``x``."""
        if self.x.shape != x.shape:
            return
        if not force_update and np.all(self.x == x):
            return
        self.x = x
        self.hess = self.barrier.hessian(x)
        self.prepared = False


def implicit_midpoint(x0, v0, h: float, ham: Hamiltonian, opts):
    """One step of the implicit midpoint integrator of the constrained dynamics.

    Returns ``(x, v, steps)``; ``x`` and ``v`` are ``None`` when the fixed-point iteration of the
    midpoint rule did not converge in ``opts.max_ode_step`` iterations (or diverged).
    """
    # step 1: half step of the momentum
    x1 = x0
    v1 = v0 - (h / 2) * ham.du(x0)
    done = False

    # step 2: implicit midpoint for (x, v)
    x2, v2 = x1, v1
    nu = np.zeros((x1.shape[0], ham.A.shape[0]))
    step = 0
    for _ in range(opts.max_ode_step):
        step += 1
        x2_old = x2
        xmid = (x1 + x2) / 2
        vmid = (v1 + v2) / 2
        dkdv, dkdx, nu = ham.approx_dk(xmid, vmid, nu)
        x2 = x1 + h * dkdv
        v2 = v1 - h * dkdx
        dist = ham.x_norm(xmid, x2 - x2_old) / h
        # like MATLAB's max, fmax ignores NaN lanes
        if np.fmax.reduce(dist) < opts.implicit_tol:
            done = True
            break
        if np.any(dist > 1e16):
            break
    if not done:
        return None, None, step

    # step 3: second half step of the momentum
    x3 = x2
    v3 = v2 - (h / 2) * ham.du(x3)

    # step 4: project onto A x = b
    ham.prepare(x3)
    v4 = v3
    x4 = ham.project(x3)
    return x4, v4, step
