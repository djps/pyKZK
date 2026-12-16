"""Spatial averaging over a hydrophone element (``SynthAxScan.m`` and ``SynthRadScan.m``).

A disc of radius b centred at radius r0 averages the field over its area. In polar
coordinates about the axis the average is

    p_h(r0) = (2 / b^2) * integral of p(x) W(x; r0, b) x dx,

where W is the fraction of the circle of radius x that lies inside the disc:
W = 1 for x < b - r0 and W = arccos((x^2 + r0^2 - b^2) / (2 r0 x)) / pi across the crescent.
The field is interpolated linearly at about ten points per radial step and integrated by
the trapezoidal rule. Since that is linear in p, each average is a fixed vector of weights
over the radial nodes, computed once.
"""

from __future__ import annotations

import math

import numpy as np

from pykzk._types import ComplexArray, RealArray


def _interpolation_weights(r: RealArray, x: RealArray) -> RealArray:
    """Matrix M (len(x), len(r)) with M @ f = linear interpolation of f(r) at x (clamped)."""
    m = np.zeros((x.size, r.size))
    xc = np.clip(x, r[0], r[-1])
    i = np.clip(np.searchsorted(r, xc, side="right") - 1, 0, r.size - 2)
    t = (xc - r[i]) / (r[i + 1] - r[i])
    rows = np.arange(x.size)
    m[rows, i] = 1.0 - t
    m[rows, i + 1] += t
    return m


def _integral_weights(r: RealArray, lower: float, upper: float, weight_r0: float | None, b: float) -> RealArray:
    """Weights w with w @ f = trapz(f(x) W(x) x, x) over [lower, upper]."""
    dr_min = float(r[1])
    count = max(4, math.ceil(10.0 * (upper - lower) / dr_min))
    x = np.linspace(lower, upper, count)
    integrand = x.copy()
    if weight_r0 is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            arg = (x * x + weight_r0 * weight_r0 - b * b) / (2.0 * weight_r0 * x)
        integrand *= np.nan_to_num(np.arccos(np.clip(arg, -1.0, 1.0)) / math.pi)
    trap = np.full(count, x[1] - x[0])
    trap[[0, -1]] *= 0.5
    return (trap * integrand) @ _interpolation_weights(r, x)


def axial_weights(r: RealArray, b: float) -> RealArray:
    """Weights over the radial nodes of the average on the axis, for an element of radius ``b`` [cm]."""
    return 2.0 * _integral_weights(r, 0.0, b, None, b) / b**2


def radial_weights(r: RealArray, b: float, count: int) -> RealArray:
    """Matrix (count, len(r)) of the averages centred on the first ``count`` radial nodes."""
    out = np.empty((count, r.size))
    out[0] = axial_weights(r, b)
    w: RealArray
    for j in range(1, count):
        r0 = float(r[j])
        if r0 < b:  # the element covers the axis: a full disc, then a crescent
            w = _integral_weights(r, 0.0, b - r0, None, b) + _integral_weights(r, b - r0, r0 + b, r0, b)
        else:
            w = _integral_weights(r, r0 - b, r0 + b, r0, b)
        out[j] = 2.0 * w / b**2
    return out


def averaged_count(r: RealArray, b: float) -> int:
    """Number of radial nodes whose averaging disc stays inside the domain (JJ_ in the reference)."""
    dr_max = float(r[-1] - r[-2])
    return int(r.size - math.ceil(b / dr_max - 1e-9))


def average(weights: RealArray, p: ComplexArray) -> ComplexArray:
    """Averaged harmonics: ``weights`` (..., nr) applied to ``p`` (nr, K)."""
    return np.asarray(weights @ p)
