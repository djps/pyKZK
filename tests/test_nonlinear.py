import math

import numpy as np
import pytest
from scipy.special import jv

from pykzk.nonlinear import burgers_step, godunov_flux, peak_pressures, to_frequency_domain, to_time_domain


def reference_tdnl(u, kk, c, cutoff):
    """A line-by-line port of TDNL.m (MATLAB value semantics: X and U are distinct arrays)."""
    u = u.copy()
    jj_count = u.shape[0]
    i_td = np.zeros(jj_count)
    for jj in range(jj_count - 1, -1, -1):
        if abs(u[jj, 0]) < cutoff / 20:
            continue
        big_u = np.zeros(2 * kk, dtype=complex)
        big_u[1 : kk + 1] = np.conj(u[jj, :])
        big_u[2 * kk - 1 : kk : -1] = u[jj, 0 : kk - 1]
        big_u = kk * np.real(np.fft.ifft(big_u))
        i_td[jj] = np.sum(big_u**2)
        pp = math.ceil(2 * c * np.max(np.abs(big_u)) / 0.9)
        x = big_u.copy()
        for _ in range(pp):
            for k in range(2 * kk):
                if big_u[k] < 0:
                    prev = big_u[2 * kk - 1] if k == 0 else big_u[k - 1]
                    x[k] = big_u[k] + c * (big_u[k] * big_u[k] - prev * prev) / pp
                else:
                    nxt = big_u[0] if k == 2 * kk - 1 else big_u[k + 1]
                    x[k] = big_u[k] + c * (nxt * nxt - big_u[k] * big_u[k]) / pp
            big_u = x.copy()
        i_td[jj] -= np.sum(x**2)
        spectrum = np.fft.fft(x) / kk
        u[jj, :] = np.conj(spectrum[1 : kk + 1])
    return u, i_td


def test_round_trip_except_the_imaginary_part_of_the_last_harmonic():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(5, 8)) + 1j * rng.normal(size=(5, 8))
    back = to_frequency_domain(to_time_domain(u))
    np.testing.assert_allclose(back[:, :-1], u[:, :-1], atol=1e-12)
    np.testing.assert_allclose(back[:, -1], u[:, -1].real, atol=1e-12)


def test_time_domain_of_a_single_harmonic():
    """p(t) = Re u exp(-i omega t), sampled at t = m T / 2K."""
    u = np.array([2.0 * np.exp(0.3j), 0.0, 0.0, 0.0])
    w = to_time_domain(u)
    t = np.arange(8) / 8
    np.testing.assert_allclose(w, 2.0 * np.cos(2 * np.pi * t - 0.3), atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_shock_front_is_a_rising_edge_in_time(order):
    """A compression shock: the pressure jumps up as time increases."""
    u = np.zeros((1, 64), dtype=complex)
    u[0, 0] = 1.0
    for _ in range(100):  # sigma = 2 mu (omega dt) steps = 2 * 0.2 * (2 pi / 128) * 100 ~ 2
        u, _ = burgers_step(u, 0.2, 0.0, order)
    slope = np.diff(to_time_domain(u)[0], append=to_time_domain(u)[0, :1])
    assert slope.max() > 5 * -slope.min()


def test_matches_the_reference_algorithm():
    rng = np.random.default_rng(2)
    kk = 8
    u = (rng.normal(size=(6, kk)) + 1j * rng.normal(size=(6, kk))) / np.arange(1, kk + 1) ** 2
    u[2, 0] = 1e-6  # below the cut-off: left alone
    mu, cutoff = 1.3, 1e-3
    out, i_td = burgers_step(u, mu, cutoff)
    ref, ref_i = reference_tdnl(u, kk, mu, cutoff)
    np.testing.assert_allclose(out, ref, atol=1e-12)
    np.testing.assert_allclose(i_td, ref_i, atol=1e-12)
    np.testing.assert_array_equal(out[2], u[2])


@pytest.mark.parametrize("order", [1, 2])
def test_linear_cases_are_unchanged(order):
    u = np.ones((3, 1), dtype=complex)
    out, i_td = burgers_step(u, 1.0, 0.0, order)
    np.testing.assert_array_equal(out, u)
    assert np.all(i_td == 0)
    u = np.ones((3, 4), dtype=complex) * 1e-9
    out, _ = burgers_step(u, 1.0, 1.0, order)
    np.testing.assert_array_equal(out, u)


@pytest.mark.parametrize("order", [1, 2])
def test_shocks_dissipate_energy_and_conserve_the_mean(order):
    u = np.zeros((1, 32), dtype=complex)
    u[0, 0] = 1.0
    for _ in range(200):  # well beyond the shock distance
        u, i_td = burgers_step(u, 0.05, 0.0, order)
        assert i_td[0] >= -1e-12
    w = to_time_domain(u)
    assert abs(w.mean()) < 1e-12
    assert np.abs(u[0, 0]) < 0.9  # the fundamental has lost energy to the shock


@pytest.mark.parametrize("kk", [64, 256])
def test_fubini_solution_before_the_shock(kk):
    """Plane wave to sigma = 0.5: harmonics 2 J_n(n sigma) / (n sigma) (Blackstock 1966)."""
    rho, c, beta, f, p0 = 1000.0, 1500.0, 3.5, 1e6, 1e6
    shock = rho * c**3 / (beta * 2 * math.pi * f * p0)
    sigma, steps = 0.5, 400
    dz, dt = sigma * shock / steps, 1 / f / (2 * kk)
    mu = beta / (2 * rho * c**3) * dz / dt
    u = np.zeros((1, kk), dtype=complex)
    u[0, 0] = p0
    for _ in range(steps):
        u, _ = burgers_step(u, mu, 0.0)
    n = np.arange(1, 4)
    fubini = 2 * jv(n, n * sigma) / (n * sigma)
    # the upwind scheme is first order in tau: the error falls as 1/K
    np.testing.assert_allclose(np.abs(u[0, :3]) / p0, fubini, rtol=2.5 / kk)


def test_fubini_solution_at_second_order():
    """The second-order scheme before the shock: the error falls as 1/K^2, and at K = 64 it is a
    hundred times smaller than the upwind scheme's."""
    rho, c, beta, f, p0 = 1000.0, 1500.0, 3.5, 1e6, 1e6
    shock = rho * c**3 / (beta * 2 * math.pi * f * p0)
    sigma, steps = 0.5, 400
    n = np.arange(1, 4)
    fubini = 2 * jv(n, n * sigma) / (n * sigma)
    errors = {}
    for kk in (32, 64):
        for order in (1, 2):
            mu = beta / (2 * rho * c**3) * (sigma * shock / steps) * f * 2 * kk
            u = np.zeros((1, kk), dtype=complex)
            u[0, 0] = p0
            for _ in range(steps):
                u, _ = burgers_step(u, mu, 0.0, order)
            errors[kk, order] = np.abs(np.abs(u[0, :3]) / p0 - fubini).max()
    assert errors[64, 2] < 0.3 / 64**2
    assert errors[32, 2] / errors[64, 2] > 3.5  # second order in tau
    assert errors[64, 2] < errors[64, 1] / 100


def test_godunov_flux():
    """The exact flux of the concave -w^2 (characteristic speed -2w): upwind where w keeps its
    sign; 0 across a rarefaction through w = 0 (left > 0 > right); across a shock (left < right)
    the flux of the state upwind of it, -max(left^2, right^2)."""
    left = np.array([1.0, 2.0, -1.0, -2.0, -1.0, 2.0, 1.0, -3.0])
    right = np.array([2.0, 1.0, -2.0, -1.0, 1.0, -1.0, -3.0, 1.0])
    # w > 0 moves to smaller tau: the flux is that of the right state; w < 0, of the left state
    expected = [-4.0, -1.0, -1.0, -4.0, -1.0, 0.0, 0.0, -9.0]
    np.testing.assert_array_equal(godunov_flux(left, right), expected)


def test_unknown_order():
    with pytest.raises(ValueError, match="order"):
        burgers_step(np.ones((1, 4), dtype=complex), 0.1, 0.0, order=3)


def test_peak_pressures():
    u = np.array([[1.0 + 0j, 0.0]])
    pc, pr = peak_pressures(u)
    assert pc[0] == pytest.approx(1.0) and pr[0] == pytest.approx(-1.0)
    pc, pr = peak_pressures(np.array([[2.0j]]))
    assert pc[0] == 2.0 and pr[0] == -2.0
