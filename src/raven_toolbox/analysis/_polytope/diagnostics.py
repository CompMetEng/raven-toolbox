"""Convergence diagnostics of the sampler: effective sample size and split R-hat."""
from __future__ import annotations

import numpy as np

__all__ = ["effective_sample_size", "nanmax", "nanmin", "rhat"]

_BLOCK = 256


def nanmin(a, axis=None):
    """Minimum that skips NaN like MATLAB's ``min`` (NaN only where all values are NaN)."""
    return np.fmin.reduce(np.asarray(a, dtype=float), axis=axis)


def nanmax(a, axis=None):
    """Maximum that skips NaN like MATLAB's ``max`` (NaN only where all values are NaN)."""
    return np.fmax.reduce(np.asarray(a, dtype=float), axis=axis)


def _ess_rows(x: np.ndarray) -> np.ndarray:
    """Effective sample size of each row of ``x`` (Geyer's monotone estimator)."""
    d, n = x.shape
    n_even = n - n % 2
    out = np.empty(d)
    for first in range(0, d, _BLOCK):
        y = x[first:first + _BLOCK]
        m = y.mean(axis=1, keepdims=True)
        y = y - m
        # the second term keeps a constant row from dividing by zero
        v = (y * y).mean(axis=1, keepdims=True) + 1e-16 * np.abs(m) ** 2
        y = y / np.sqrt(v)
        # autocorrelation by the Wiener-Khinchin theorem
        power = np.abs(np.fft.rfft(y, 2 * n, axis=1)) ** 2
        r = np.fft.irfft(power, 2 * n, axis=1)
        ac = r[:, :n_even] / n  # the estimator needs an even number of lags
        pairs = ac[:, 0::2] + ac[:, 1::2]
        min_ac = np.minimum.accumulate(pairs, axis=1)
        total = np.sum(min_ac * (min_ac > 0), axis=1)
        out[first:first + _BLOCK] = n / np.maximum(1.0, 2.0 * total - 1.0)
    return out


def effective_sample_size(x) -> np.ndarray:
    """Effective sample size of every coordinate of a chain.

    Port of ``effective_sample_size.m``.

    Parameters
    ----------
    x : ndarray
        ``(d, N)``: ``d`` coordinates of one chain of ``N`` draws; the result has the shape ``(d,)``.
        Or ``(k, d, N)``: ``k`` chains; the result has the shape ``(d, k)``.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        out = np.zeros((x.shape[1], x.shape[0]))
        for i in range(x.shape[0]):
            out[:, i] = _ess_rows(x[i])
        return out
    if x.shape[1] == 0:
        return np.zeros(x.shape[0])
    return _ess_rows(x)


def rhat(x, n=None) -> np.ndarray:
    """Split R-hat of every row of ``x``.

    Port of ``rhat.m`` (Gelman et al., Bayesian Data Analysis, 3rd edition, section 11.4).

    Parameters
    ----------
    x : ndarray, shape (d, N)
        The columns are the draws of the chains, one chain after the other.
    n : sequence of int, optional
        Number of draws of each chain, ``sum(n) == N``. Default: one chain.

    Returns
    -------
    ndarray, shape (d,)
        Every chain is split in two halves, which count as separate chains of equal length.
        All chains are cut to the length ``2L`` of the shortest chain with at least four draws;
        shorter chains are left out. NaN if fewer than two chains remain (one chain is split into
        its two halves).
    """
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[0]
    n = np.array([x.shape[1]] if n is None else n, dtype=int)
    start = np.concatenate([[0], np.cumsum(n[:-1])])
    keep = n >= 4  # a chain needs two halves of at least two draws
    if keep.sum() < 2 and not (keep.sum() == 1 and n.size == 1):
        return np.full(d, np.nan)
    start, n = start[keep], n[keep]
    half = int(n.min() // 2)
    mu = np.zeros((d, 2 * n.size))
    v = np.zeros((d, 2 * n.size))
    for c in range(n.size):
        for h in range(2):
            y = x[:, start[c] + h * half: start[c] + (h + 1) * half]
            mu[:, 2 * c + h] = y.mean(axis=1)
            v[:, 2 * c + h] = y.var(axis=1, ddof=1)
    w = v.mean(axis=1)
    b = half * mu.var(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.sqrt(((half - 1) / half * w + b / half) / w)
    # a coordinate that is constant up to rounding has R-hat 1
    scale = 1e-12 * (1 + np.abs(mu.mean(axis=1)))
    out[(np.sqrt(w) <= scale) & (np.sqrt(b / half) <= scale)] = 1.0
    return out
