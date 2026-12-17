"""The nonlinear step: the inviscid Burgers equation on one period of the waveform (``TDNL.m``).

The pressure at each radial node is held as K complex harmonic amplitudes u_n. One period of
the waveform is sampled at 2K points by :func:`to_time_domain` and the conservative form

    dp/dz = (beta / (2 rho c^3)) d(p^2)/dtau

is integrated over dz with periodic boundaries, by one of two conservative, shock-capturing
schemes:

* order 1 (``TDNL.m``): first-order upwind differences, sub-stepped so that the Courant number
  stays below ``CFL`` (0.9);
* order 2: MUSCL, a piecewise-linear reconstruction of the waveform whose slopes are limited by
  the monotonised-central limiter, the exact (Godunov) flux of Burgers' equation between samples,
  and Heun's method (SSP-RK2) in z, sub-stepped below ``CFL2`` (0.45, the limit of a total
  variation diminishing scheme being 1/2). It is second order in z and in tau where the waveform
  is smooth (first order at shocks and at its extrema, where the limiter acts), and costs about
  four times as much as order 1.

Shocks are captured; the energy they dissipate (and that the scheme's own numerical dissipation
takes) is returned as ``I_td`` so that it can be added to the heating.
"""

from __future__ import annotations

import numpy as np

from pykzk._types import ComplexArray, RealArray

#: target Courant number of the upwind scheme
CFL = 0.9

#: target Courant number of the second-order (MUSCL, SSP-RK2) scheme
CFL2 = 0.45


def to_time_domain(u: ComplexArray) -> RealArray:
    """One period of the waveforms, sampled at 2K points, from harmonics of shape (..., K).

    The convention is p(t) = Re sum_n u_n exp(-i n omega t), with t_m = m T / (2K).
    """
    k = u.shape[-1]
    spectrum = np.zeros((*u.shape[:-1], 2 * k), dtype=complex)
    spectrum[..., 1 : k + 1] = np.conj(u)
    spectrum[..., k + 1 :] = u[..., : k - 1][..., ::-1]
    return np.asarray(k * np.real(np.fft.ifft(spectrum, axis=-1)))


def to_frequency_domain(w: RealArray) -> ComplexArray:
    """Harmonics of shape (..., K) from waveforms of shape (..., 2K) (inverse of :func:`to_time_domain`)."""
    k = w.shape[-1] // 2
    return np.asarray(np.conj(np.fft.fft(w, axis=-1)[..., 1 : k + 1] / k))


def peak_pressures(u: ComplexArray) -> tuple[RealArray, RealArray]:
    """Peak compressional and rarefactional pressures of the waveforms with harmonics ``u``.

    For a single harmonic the peaks are +-|u_1|; otherwise the extremes of the 2K samples.
    """
    if u.shape[-1] == 1:
        amplitude = np.asarray(np.abs(u[..., 0]), dtype=float)
        return amplitude, np.asarray(-amplitude)
    w = to_time_domain(u)
    return np.asarray(w.max(axis=-1)), np.asarray(w.min(axis=-1))


def godunov_flux(left: RealArray, right: RealArray) -> RealArray:
    """The exact flux between states ``left`` and ``right`` of dw/dz + d(-w^2)/dtau = 0.

    The flux -w^2 is concave: the Godunov flux is its minimum over [left, right] when
    left <= right (a shock: the flux of the state upwind of it), and its maximum over
    [right, left] otherwise (a rarefaction: 0 if it passes through w = 0).
    """
    lo, hi = left**2, right**2
    rising = -np.maximum(lo, hi)
    falling = np.where((right <= 0.0) & (left >= 0.0), 0.0, -np.minimum(lo, hi))
    return np.where(left <= right, rising, falling)


def _mc_slopes(w: RealArray) -> RealArray:
    """Monotonised-central slopes of periodic samples (rows)."""
    back = w - np.roll(w, 1, axis=1)
    fwd = np.roll(w, -1, axis=1) - w
    central = 0.5 * (back + fwd)
    bound = 2.0 * np.minimum(np.abs(back), np.abs(fwd))
    return np.where(back * fwd > 0.0, np.sign(central) * np.minimum(np.abs(central), bound), 0.0)


def _muscl_rate(w: RealArray) -> RealArray:
    """-d(flux)/dtau of the samples (rows), per unit Courant coefficient."""
    slope = _mc_slopes(w)
    left = w + 0.5 * slope  # at i + 1/2, from sample i
    right = np.roll(w - 0.5 * slope, -1, axis=1)  # at i + 1/2, from sample i + 1
    flux = godunov_flux(left, right)
    return -(flux - np.roll(flux, 1, axis=1))


def burgers_step(u: ComplexArray, mu: float, cutoff: float, order: int = 1) -> tuple[ComplexArray, RealArray]:
    """Advance the harmonics ``u`` (shape (nr, K)) through one nonlinear step.

    Args:
        u: harmonics at each radial node.
        mu: (beta / (2 rho c^3)) dz/dt, the nonlinear coefficient of one step, in 1/Pa.
        cutoff: nodes whose fundamental is below ``cutoff / 20`` are left linear.
        order: 1 for the upwind scheme of the reference, 2 for MUSCL with SSP-RK2.

    Returns:
        The new harmonics, and the decrease of sum(p^2) over the period at each node (the
        energy taken by shocks; 0 at the linear nodes).
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    nr, k = u.shape
    i_td = np.zeros(nr)
    if k == 1:
        return u.copy(), i_td
    out = u.copy()
    active = np.flatnonzero(np.abs(u[:, 0]) >= cutoff / 20.0)
    if active.size == 0:
        return out, i_td
    w = to_time_domain(u[active])
    energy = np.sum(w**2, axis=1)
    # sub-steps per node so that the Courant number 2 mu max|p| / P stays below the scheme's limit
    steps = np.ceil(2.0 * mu * np.max(np.abs(w), axis=1) / (CFL if order == 1 else CFL2)).astype(int)
    for s in range(int(steps.max(initial=0))):
        rows = np.flatnonzero(steps > s)
        ws = w[rows]
        c = (mu / steps[rows])[:, None]
        if order == 1:
            sq = ws**2
            backward = ws + c * (sq - np.roll(sq, 1, axis=1))
            forward = ws + c * (np.roll(sq, -1, axis=1) - sq)
            w[rows] = np.where(ws < 0.0, backward, forward)
        else:
            stage = ws + c * _muscl_rate(ws)
            w[rows] = 0.5 * (ws + stage + c * _muscl_rate(stage))
    i_td[active] = energy - np.sum(w**2, axis=1)
    out[active] = to_frequency_domain(w)
    return out, i_td
