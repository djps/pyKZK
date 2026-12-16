"""The nonlinear step: the inviscid Burgers equation on one period of the waveform (``TDNL.m``).

The pressure at each radial node is held as K complex harmonic amplitudes u_n. One period of
the waveform is sampled at 2K points by :func:`to_time_domain` and the conservative form

    dp/dz = (beta / (2 rho c^3)) d(p^2)/dtau

is integrated over dz by a first-order upwind scheme with periodic boundaries, sub-stepped so
that the Courant number stays below 0.9. Shocks are captured; the energy they dissipate is
returned as ``I_td`` so that it can be added to the heating.
"""

from __future__ import annotations

import numpy as np

from pykzk._types import ComplexArray, RealArray

#: target Courant number of the upwind scheme
CFL = 0.9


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


def burgers_step(u: ComplexArray, mu: float, cutoff: float) -> tuple[ComplexArray, RealArray]:
    """Advance the harmonics ``u`` (shape (nr, K)) through one nonlinear step.

    Args:
        u: harmonics at each radial node.
        mu: (beta / (2 rho c^3)) dz/dt, the nonlinear coefficient of one step, in 1/Pa.
        cutoff: nodes whose fundamental is below ``cutoff / 20`` are left linear.

    Returns:
        The new harmonics, and the decrease of sum(p^2) over the period at each node (the
        energy taken by shocks; 0 at the linear nodes).
    """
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
    # sub-steps per node so that the Courant number 2 mu max|p| / P stays below CFL
    steps = np.ceil(2.0 * mu * np.max(np.abs(w), axis=1) / CFL).astype(int)
    for s in range(int(steps.max(initial=0))):
        rows = np.flatnonzero(steps > s)
        ws = w[rows]
        c = (mu / steps[rows])[:, None]
        sq = ws**2
        backward = ws + c * (sq - np.roll(sq, 1, axis=1))
        forward = ws + c * (np.roll(sq, -1, axis=1) - sq)
        w[rows] = np.where(ws < 0.0, backward, forward)
    i_td[active] = energy - np.sum(w**2, axis=1)
    out[active] = to_frequency_domain(w)
    return out, i_td
