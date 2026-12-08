"""Pointwise map from a signed linear response to a firing rate."""
import warnings

import numpy as np

from ..core.decoder import conjugate_gradient
from ..core.stage import PointwiseStage, PooledStage
from .sparse import FactoredStage, SparseStage, balance, overlap

INVERSE_TOL = 1e-10  # relative residual at which the inverse of a normalization stops


class LinearRectified(PointwiseStage):
    """rate = max(rest_hz * (1 + gain * x), 0), the output stage of an LNP neuron.

    `rest_hz` is the firing rate with no signal. It stands for an ON/OFF pair
    of cells: responses above rest are the ON cell, below rest the OFF cell
    (`OnOffPair` models the two cells themselves).
    `gain` scales the response so natural images span the firing range.
    The inverse is exact wherever the rate is above zero.
    `rest_hz` may also be an array, one rate per signal.
    """

    def __init__(self, rest_hz: float, gain: float, name: str = "rate"):
        if np.any(np.asarray(rest_hz) <= 0) or gain <= 0:
            raise ValueError("rest_hz and gain must be positive")
        self.name = name
        self.rest_hz = rest_hz
        self.gain = gain

    def forward(self, x, rng=None):
        return np.maximum(self.rest_hz * (1.0 + self.gain * x), 0.0)

    def inverse(self, y):
        return (np.asarray(y, dtype=float) / self.rest_hz - 1.0) / self.gain


class OnOffPair(PointwiseStage):
    """Two rectified cells for each signal: an ON cell and an OFF cell.

    on = spontaneous_hz + swing_hz * gain * max(x, 0), and the OFF cell the same
    for -x. An increment fires the ON cell, a decrement the OFF cell, and
    neither is ever driven below its spontaneous rate. The rates have a last
    axis of two: ON, then OFF.

    `swing_hz` is the rate a cell adds when gain * x reaches 1. The spontaneous
    firing is the same in both cells, so it cancels in on - off, which is the
    signed signal again: the inverse is exact for every x, and it is linear in
    the two rates, so the decoder still solves one linear system. What the
    spontaneous firing costs is noise, since its spikes are counted too.

    `swing_hz` and `spontaneous_hz` may also be arrays, one value per signal
    (cells that stand for different numbers of real cells).
    """

    def __init__(self, swing_hz: float, gain: float, spontaneous_hz: float = 0.0,
                 name: str = "rate"):
        if np.any(np.asarray(swing_hz) <= 0) or gain <= 0:
            raise ValueError("swing_hz and gain must be positive")
        if np.any(np.asarray(spontaneous_hz) < 0):
            raise ValueError(f"spontaneous_hz must not be negative, got {spontaneous_hz}")
        self.name = name
        self.swing_hz = swing_hz
        self.gain = gain
        self.spontaneous_hz = spontaneous_hz

    def forward(self, x, rng=None):
        drive = self.swing_hz * self.gain * np.asarray(x, dtype=float)
        spontaneous = np.asarray(self.spontaneous_hz)[..., None]  # the same for ON and OFF
        return spontaneous + np.maximum(np.stack([drive, -drive], axis=-1), 0.0)

    def inverse(self, y):
        y = np.asarray(y, dtype=float)
        return (y[..., 0] - y[..., 1]) / (self.swing_hz * self.gain)


class DivisiveNormalization(PooledStage):
    """Contrast gain control: each cell's signal divided by its neighbours' activity.

    r_i = x_i * (s + T) / (s + p_i), where p is the pool: the mean of |x| over
    the cells, each weighted by how much its receptive field overlaps cell
    i's (`overlap` of the stage `cells` that makes the signals). `T`,
    `typical_pool`, is the pool of a natural picture: there the gain is 1.
    `s` is `semi_saturation` times `T`. Where the picture has less contrast
    the gain rises, towards (s + T) / s (Carandini & Heeger 2012).

    The pool is of contrast. A cell that reports the mean level of its inputs
    (its weights barely cancel: `balance` over `MEAN_LEVEL`) is left out of
    every pool and is not normalized: it passes its signal on as it is.

    The inverse is exact. A cell's sign is its signal's, and with a = |r| /
    (s + T) the magnitudes u = |x| solve u = a (s + pool(u)): with D the
    overlap's row sums and K the overlap, (D / a - K) u = s D, a linear
    system (Malo et al. 2006). It is symmetric, and positive definite for any
    code the stage made (its true u is a positive solution), so it is solved
    by conjugate gradients, preconditioned by a / D.
    """

    MEAN_LEVEL = 0.5  # a balance above this: the cell reports the mean level

    def __init__(self, cells: SparseStage | FactoredStage, typical_pool: float,
                 semi_saturation: float, name: str = "normalization"):
        if typical_pool <= 0 or semi_saturation <= 0:
            raise ValueError("typical_pool and semi_saturation must be positive")
        self.name = name
        self.n_signals = int(np.prod(cells.out_shape))
        self._overlap = overlap(cells)
        self._contrast = balance(cells) <= self.MEAN_LEVEL
        self._totals = self._overlap(self._contrast[:, None].astype(float))[:, 0]
        self._sees = self._contrast & (self._totals > 0)
        self.semi = semi_saturation * typical_pool
        self.top = self.semi + typical_pool

    def _columns(self, x):
        return np.asarray(x, dtype=float).reshape(-1, self.n_signals).T

    def _gain(self, magnitudes):
        """Each cell's gain, given every cell's |x|: 1 for a mean-level cell."""
        weights = self._overlap(magnitudes * self._contrast[:, None])
        pool = np.divide(weights, self._totals[:, None], out=np.zeros_like(weights),
                         where=self._sees[:, None])
        return np.where(self._contrast[:, None], self.top / (self.semi + pool), 1.0)

    def forward(self, x, rng=None):
        v = self._columns(x)
        return (v * self._gain(np.abs(v))).T.reshape(np.shape(x))

    def inverse(self, y):
        r = self._columns(y)
        # A mean-level cell passes its signal on; a contrast cell that sees nothing has no pool.
        magnitudes = np.abs(r) * np.where(self._contrast, self.semi / self.top, 1.0)[:, None]
        for column in range(r.shape[1]):
            a = np.abs(r[:, column]) / self.top
            solved = self._sees & (a > 0)
            if not solved.any():
                continue
            diagonal = self._totals[solved] / a[solved]
            full = np.zeros(self.n_signals)

            def apply(u):
                full[solved] = u
                return diagonal * u - self._overlap(full[:, None])[solved, 0]

            u, _, converged = conjugate_gradient(
                apply, self.semi * self._totals[solved], INVERSE_TOL, 1000,
                precondition=lambda residual: residual / diagonal)
            if not converged:
                warnings.warn("the inverse of the normalization did not converge",
                              RuntimeWarning, stacklevel=2)
            magnitudes[solved, column] = u
        return (np.sign(r) * magnitudes).T.reshape(np.shape(y))

    def inverse_slope(self, y):
        x = self._columns(self.inverse(y))
        return (1.0 / self._gain(np.abs(x))).T.reshape(np.shape(y))
