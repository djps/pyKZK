import numpy as np
import pytest

from pykzk.hydrophone import average, averaged_count, axial_weights, radial_weights


@pytest.fixture
def r():
    return np.linspace(0.0, 1.0, 401)


def test_average_of_a_constant(r):
    b = 0.05
    np.testing.assert_allclose(axial_weights(r, b).sum(), 1.0, rtol=1e-3)
    np.testing.assert_allclose(radial_weights(r, b, 300).sum(axis=1), 1.0, rtol=1e-2)


def test_average_of_r_squared(r):
    """The mean of x^2 + y^2 over a disc of radius b centred at r0 is r0^2 + b^2/2."""
    b = 0.05
    f = (r**2).astype(complex)[:, None]
    assert average(axial_weights(r, b), f)[0].real == pytest.approx(b**2 / 2, rel=1e-2)
    w = radial_weights(r, b, 300)
    expected = r[:300] ** 2 + b**2 / 2
    np.testing.assert_allclose(average(w, f)[:, 0].real, expected, rtol=2e-2)


def test_averaged_count(r):
    assert averaged_count(r, 0.01) == r.size - 4
