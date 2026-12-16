"""The equivalent source on the plane ``z_start`` and its low-pass filter."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import j0, j1, jn_zeros

from pykzk._types import ComplexArray, RealArray
from pykzk.config import Simulation

#: steepness and cut-off (in units of k / 2 pi) of the tanh filter of ``SourceFilterH.m``
FILTER_STEEPNESS = 40.0
FILTER_CUTOFF = 1.15


def _interp(x: RealArray, xp: RealArray, fp: ComplexArray) -> ComplexArray:
    return np.interp(x, xp, fp.real) + 1j * np.interp(x, xp, fp.imag)


def hankel_lowpass(r: RealArray, field: ComplexArray, k: float) -> ComplexArray:
    """Remove the evanescent spatial frequencies of an axisymmetric field (``SourceFilterH.m``).

    The field is transformed by the discrete Hankel transform of order 0 on the nodes
    r_n = c_n R / c_{N+1}, with c_n the zeros of J0 (Guizar-Sicairos and Gutierrez-Vega 2004),
    multiplied by F(v) = (1 - tanh(q (v/k - s/2pi)))/2, with q = 40 and s = 1.15, so that
    spatial frequencies above about 1.15 k/2pi are removed, and transformed back.

    The reference uses the samples on the uniform grid as if they were the samples at the
    Bessel nodes, which shifts the field by up to 3/4 of a step (a first-order error); here
    the field is interpolated onto the Bessel nodes and back, which is second-order accurate.

    Args:
        r: uniform radial nodes [cm], ``r[-1]`` the outer radius R.
        field: the field on ``r``.
        k: wavenumber [1/cm].
    """
    n = r.size
    radius = float(r[-1])
    c = jn_zeros(0, n + 1)
    cn, c_last = c[:n], c[n]
    nodes = cn * radius / c_last
    v = cn / (2.0 * math.pi * radius)  # spatial frequencies
    j1n = np.abs(j1(cn))
    m1 = j1n / radius
    transform = (2.0 / c_last) * j0(np.outer(cn, cn) / c_last) / np.outer(j1n, j1n)
    filt = (1.0 - np.tanh(FILTER_STEEPNESS * (v / k - FILTER_CUTOFF / (2.0 * math.pi)))) / 2.0
    spectrum = transform @ (_interp(nodes, r, np.asarray(field, dtype=complex)) / m1)
    filtered = (transform @ (filt * spectrum)) * m1
    # back to the uniform grid: flat at the axis (by symmetry), zero at R
    xb = np.concatenate(([0.0], nodes, [radius]))
    yb = np.concatenate((filtered[:1], filtered, [0.0]))
    return _interp(r, xb, yb)


def source_profile(sim: Simulation, r: RealArray) -> ComplexArray:
    """The dimensionless source on ``r`` before filtering.

    A piston is a converging spherical wave on the plane ``z_start``, bounded by the equivalent
    radii a1' and a2' (a uniform disc for a plane piston). A Gaussian has 1/e radius
    ``outer_radius`` and the quadratic phase of a lens of focal length ``focus``.
    """
    tx = sim.transducer
    k = sim.layers[0].wavenumber(tx.frequency)
    if sim.source == "gaussian":
        curvature = 0.0 if tx.planar else k / (2.0 * tx.focus)
        return np.exp(-(1.0 / tx.outer_radius**2 + 1j * curvature) * r**2)
    a2p = tx.equivalent_radius(tx.outer_radius)
    a1p = tx.equivalent_radius(tx.inner_radius)
    inside = (r < a2p) & (r > a1p) if tx.inner_radius > 0 else r < a2p
    if tx.planar:
        return inside.astype(complex)
    distance = np.sqrt(r**2 + (tx.focus - tx.z_start) ** 2)
    return np.asarray(tx.focus * np.exp(-1j * k * distance) / distance * inside, dtype=complex)


def equivalent_source(sim: Simulation, r: RealArray) -> ComplexArray:
    """The first harmonic on the source plane [Pa]: filtered and scaled to the total power."""
    layer = sim.layers[0]
    k = layer.wavenumber(sim.transducer.frequency)
    a = hankel_lowpass(r, source_profile(sim, r), k)
    dr = float(r[1] - r[0])
    area_integral = 1e-4 * 2.0 * math.pi * dr * float(np.trapezoid(np.abs(a) ** 2 * r))  # m^2
    p0 = math.sqrt(2.0 * layer.impedance * sim.transducer.power / area_integral)
    return p0 * a
