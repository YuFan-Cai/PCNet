"""Cumulative GIG mixture mass at common physical intensity thresholds."""

import numpy as np
from scipy.special import kve


class CSEFTable:
    """Bilinearly interpolate the pretabulated Bessel primitives for C(u)."""

    def __init__(self):
        self.order = np.arange(-40., 40.00001, .025, dtype=np.float64)
        self.logz = np.arange(-10., 12.00001, .004, dtype=np.float64)
        z = np.exp(self.logz)
        self.base = np.empty((len(self.order), len(z)), dtype=np.float32)
        self.matched = np.empty_like(self.base)
        for index, order in enumerate(self.order):
            k = np.log(kve(order, z))
            km = np.log(kve(order - 1., z))
            self.base[index] = order * self.logz + k
            log_mu = self.logz + k - km
            # Remove exponential decay before interpolating on the log-mean grid.
            matched = order * self.logz + k + (np.exp(log_mu) - z)
            increasing = np.r_[True, np.diff(np.maximum.accumulate(log_mu)) > 0]
            row = np.interp(self.logz, log_mu[increasing], matched[increasing])
            left = self.logz < log_mu[0]
            row[left] = order * self.logz[0] + k[0] - z[0] + z[left]
            self.matched[index] = row
        if not (np.isfinite(self.base).all() and np.isfinite(self.matched).all()):
            raise FloatingPointError("Nonfinite Bessel lookup table")

    @staticmethod
    def bracket(x, grid):
        q = (x - grid[0]) / (grid[1] - grid[0])
        index = np.minimum(q.astype(np.int32), len(grid) - 2)
        return index, (q - index).astype(np.float32)

    def interpolate(self, table, order_bracket, log_argument):
        i, da = order_bracket
        j, dz = self.bracket(log_argument, self.logz)
        bot = table[i, j] * (1 - dz) + table[i, j + 1] * dz
        top = table[i + 1, j] * (1 - dz) + table[i + 1, j + 1] * dz
        return bot + da * (top - bot)

    def csef(self, params, grid):
        # One polarization on one date, shape (3, n), threshold grid in increasing order.
        a, b, c = params
        p = np.sqrt(b * c)
        log_p = np.log(p)
        zmin, zmax = self.logz[[0, -1]]
        inside = ((a >= self.order[0]) & (a <= self.order[-1])
                  & (log_p >= zmin) & (log_p <= zmax)
                  & (np.log(c * grid[0]) >= zmin) & (np.log(c * grid[-1]) <= zmax))
        result = np.empty((len(grid), len(a)), dtype=np.float32)
        if inside.any():
            ab = self.bracket(a[inside], self.order)
            base = self.interpolate(self.base, ab, log_p[inside])
            for index, u in enumerate(grid):
                x = c[inside] * u
                matched = self.interpolate(self.matched, ab, np.log(x))
                log_tail = (matched - base) + (p[inside] - x)
                result[index, inside] = -np.expm1(np.minimum(log_tail, 0.))
        if not inside.all():
            result[:, ~inside] = direct_csef(params[:, ~inside], grid)
        if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
            raise FloatingPointError("Invalid cumulative GIG mixture probability")
        return result


def direct_csef(params, grid):
    """Solve the monotone component-mean equation in float64 outside the table."""
    a, b, c = params.astype(np.float64)
    p = np.sqrt(b * c)
    target = np.log(np.asarray(grid, np.float64)[:, None] * c)

    def log_mu(z):
        return np.log(z) + np.log(kve(a, z)) - np.log(kve(a - 1, z))

    support = target > log_mu(p)
    lo = np.broadcast_to(np.log(p), target.shape).copy()
    hi = np.log(np.maximum(2 * p, 2 * np.exp(target) + 4 * (np.abs(a) + 1)))
    if (support & (log_mu(np.exp(hi)) < target)).any():
        raise ValueError("Cannot bracket CSEF component mean")
    for _ in range(36):
        mid = (lo + hi) / 2
        lower = log_mu(np.exp(mid)) < target
        lo, hi = np.where(lower, mid, lo), np.where(lower, hi, mid)
    z = np.exp((lo + hi) / 2)
    log_tail = a * np.log(z / p) + (np.log(kve(a, z)) - np.log(kve(a, p))) + (p - z)
    if not np.isfinite(log_tail[support]).all() or not np.isfinite(log_mu(p)).all():
        raise FloatingPointError("Bessel evaluation outside tabulated domain was nonfinite")
    return np.where(support, -np.expm1(np.minimum(log_tail, 0.)), 0.)
