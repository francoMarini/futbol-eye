"""One Euro filter for smoothing noisy signals with low lag."""

from __future__ import annotations

import math

import numpy as np

from futbol_eye.domain.types import FloatArray


class OneEuroFilter:
    """Adaptive low-pass filter for vector signals.

    Implements the One Euro filter of Casiez, Roussel and Vogel, "1 EURO Filter: A Simple
    Speed-based Low-pass Filter for Noisy Input in Interactive Systems" (CHI 2012). The cutoff
    rises with the signal speed, so slow signals are smoothed hard and fast ones barely lag.
    Pure numpy and deterministic: the same inputs always give the same outputs.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("min_cutoff and d_cutoff must be positive (cutoff in Hz)")
        if beta < 0:
            raise ValueError("beta must be non-negative")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._t: float | None = None
        self._x: FloatArray | None = None
        self._dx: FloatArray | None = None

    def reset(self) -> None:
        """Forget all state; the next sample passes through unchanged."""
        self._t = None
        self._x = None
        self._dx = None

    def __call__(self, t: float, x: FloatArray) -> FloatArray:
        sample = np.asarray(x, dtype=np.float64)
        if self._t is None or self._x is None or self._dx is None:
            self._t = t
            self._x = sample.copy()
            self._dx = np.zeros_like(sample)
            return sample.copy()
        dt = t - self._t
        if dt <= 0:
            return self._x.copy()
        raw_dx = (sample - self._x) / dt
        a_d = _alpha(dt, np.float64(self._d_cutoff))
        dx = a_d * raw_dx + (1.0 - a_d) * self._dx
        cutoff = self._min_cutoff + self._beta * np.abs(dx)
        a = _alpha(dt, cutoff)
        filtered = a * sample + (1.0 - a) * self._x
        self._t, self._x, self._dx = t, filtered, dx
        return filtered.copy()


def _alpha(dt: float, cutoff: FloatArray | np.float64) -> FloatArray:
    """Smoothing factor for a low-pass filter with the given cutoff (Hz), scalar or array."""
    tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff, dtype=np.float64))
    return np.asarray(1.0 / (1.0 + tau / dt), dtype=np.float64)
