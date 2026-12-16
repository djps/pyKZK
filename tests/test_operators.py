import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from pykzk.operators import DiffractionStep, pade_coefficients, pml_stretch, transverse_laplacian


def _smooth_error(n):
    r = np.linspace(0.0, 2.0, n)
    f = np.exp(-(r**2))
    exact = (4 * r**2 - 4) * np.exp(-(r**2))  # f'' + f'/r, = -4 on the axis
    lap = transverse_laplacian(r, pml=1e-9)  # a vanishing PML: the plain operator
    interior = r < 1.5
    return np.max(np.abs((lap @ f - exact)[interior]))


def test_laplacian_is_second_order_including_the_axis():
    e1, e2 = _smooth_error(201), _smooth_error(401)
    assert e1 < 2e-3
    assert e1 / e2 == pytest.approx(4.0, rel=0.1)


def test_axis_row_uses_lhopital():
    r = np.linspace(0.0, 1.0, 101)
    lap = transverse_laplacian(r, pml=1e-9)
    # p = r^2: laplacian 4 everywhere, exactly reproduced by central differences
    np.testing.assert_allclose((lap @ r**2)[:-1], 4.0, rtol=1e-9)


def test_pml_stretch():
    r = np.linspace(0.0, 1.0, 1001)
    u, du = pml_stretch(r, pml=0.2)
    np.testing.assert_allclose(u[r <= 0.8], 1.0)
    np.testing.assert_allclose(u[r >= 0.9], np.exp(-1j * np.pi / 4))
    # du is the derivative of u
    mid = (r > 0.81) & (r < 0.89)
    np.testing.assert_allclose(np.gradient(u, r)[mid], du[mid], rtol=1e-3)
    assert np.all(du[(r < 0.8) | (r > 0.9)] == 0)


@pytest.mark.parametrize("order", [1, 2])
def test_pade_step_approximates_the_one_way_propagator(order):
    k, dz = 42.4, 0.0074
    x = -np.array([0.01, 0.1, 0.3])
    c = pade_coefficients(order, k, dz)
    g = (1 + c[1] * x) / (1 + c[0] * x) if order == 1 else (1 + c[2] * x) / ((1 + c[0] * x) * (1 + c[1] * x))
    exact = np.exp(1j * k * dz * (np.sqrt(1 + x) - 1))
    tol = {1: 5e-4, 2: 5e-5}[order]
    np.testing.assert_allclose(g, exact, atol=tol)


@pytest.mark.parametrize("order", [1, 2])
def test_block_step_equals_the_per_harmonic_solves(order):
    rng = np.random.default_rng(0)
    r = np.linspace(0.0, 1.0, 60)
    lap = transverse_laplacian(r, pml=0.2)
    k, dz, kk = 30.0, 0.01, 4
    p = rng.normal(size=(60, kk)) + 1j * rng.normal(size=(60, kk))
    out = DiffractionStep(lap, k, dz, kk, order=order)(p)
    eye = sp.identity(60, dtype=complex, format="csc")
    for n in range(kk):
        kn = k * (n + 1)
        ops = [eye + c * lap / kn**2 for c in pade_coefficients(order, kn, dz)]
        if order == 1:
            ref = spsolve(ops[0].tocsc(), ops[1] @ p[:, n])
        else:
            ref = spsolve(ops[0].tocsc(), spsolve(ops[1].tocsc(), ops[2] @ p[:, n]))
        np.testing.assert_allclose(out[:, n], ref, rtol=1e-10, atol=1e-12)


def test_invalid_order():
    with pytest.raises(ValueError):
        DiffractionStep(transverse_laplacian(np.linspace(0, 1, 10), 0.2), 1.0, 0.1, 1, order=3)
