import numpy as np
import pytest

import pykzk
from pykzk.heat import axial_operator, cem43, radial_operator


def test_radial_operator_is_second_order_including_the_axis():
    def err(n):
        r = np.linspace(0.0, 2.0, n)
        f = np.exp(-(r**2))
        exact = (4 * r**2 - 4) * f
        return np.max(np.abs((radial_operator(r) @ f - exact)[r < 1.5]))

    assert err(201) / err(401) == pytest.approx(4.0, rel=0.1)
    r = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose((radial_operator(r) @ r**2)[:-1], 4.0)


def test_axial_operator():
    z = np.linspace(0.0, 1.0, 101)
    np.testing.assert_allclose((axial_operator(101, 0.01) @ z**2)[1:-1], 2.0)


def test_cem43():
    assert cem43(np.array(43.0), 60.0) == pytest.approx(1.0)
    assert cem43(np.array(44.0), 60.0) == pytest.approx(2.0)
    assert cem43(np.array(42.0), 60.0) == pytest.approx(0.25)
    assert np.isfinite(cem43(np.array(5000.0), 1.0))


def _uniform_heating(result, **layer):
    """Replace the absorbed power by a constant and the layers by one with the given properties."""
    sim = result.simulation.with_(layers=(pykzk.Layer(**layer),))
    result.simulation = sim
    result.layer[:] = 0
    result.power_density[:] = 1.0  # W/(m^2 cm): heating rate 100 / (rho Cp)
    return result


@pytest.fixture
def run(small_focused):
    return pykzk.solve(small_focused.with_(harmonics=1, transducer=pykzk.Transducer(power=1.0)))


def test_heating_without_conduction_or_perfusion(run):
    res = _uniform_heating(run, thermal_conductivity=0.0, perfusion=0.0)
    out = pykzk.bioheat(res, heating_time=1.0, cooling_time=0.5)
    rate = 100.0 / (1000.0 * 4180.0)
    np.testing.assert_allclose(out.max_temperature - 37.0, rate * 1.0, rtol=1e-2)
    np.testing.assert_allclose(out.temperature, out.max_temperature)  # nothing carries heat away


def test_perfusion_relaxes_the_temperature(run):
    res = _uniform_heating(run, thermal_conductivity=0.0, perfusion=1000.0)  # time constant 1 s
    out = pykzk.bioheat(res, heating_time=2.0, cooling_time=0.0)
    rate = 100.0 / (1000.0 * 4180.0)
    np.testing.assert_allclose(out.temperature - 37.0, rate * (1 - np.exp(-2.0)), rtol=2e-2)


def test_conduction_cools_after_heating(run):
    out = pykzk.bioheat(run, heating_time=0.5, cooling_time=1.0)
    hottest = int(np.argmax(out.peak_temperature))
    assert out.peak_temperature[-1] < out.peak_temperature[hottest]
    assert np.all(out.max_temperature >= out.temperature - 1e-12)
    assert out.lesion_volume() == 0.0  # 1 W does not ablate


def test_focused_sonication_makes_a_lesion(small_focused):
    res = pykzk.solve(small_focused.with_(harmonics=4, transducer=pykzk.Transducer(power=20.0)))
    out = pykzk.bioheat(res, heating_time=2.0, cooling_time=1.0)
    assert out.max_temperature.max() > 60.0
    assert out.lesion_volume() > 0.0
    r, z = np.unravel_index(np.argmax(out.dose), out.dose.shape)
    assert r == 0 and 4.0 < out.z[z] < 5.5


def test_duty_cycle_scales_the_temperature_rise(run):
    full = pykzk.bioheat(run, heating_time=0.5, cooling_time=0.5)
    pulsed = pykzk.bioheat(run, heating_time=0.5, cooling_time=0.5, duty_cycle=0.02)
    # the equation is linear in the source
    np.testing.assert_allclose(pulsed.max_temperature - 37.0, 0.02 * (full.max_temperature - 37.0), atol=1e-12)
    np.testing.assert_allclose(pulsed.peak_temperature - 37.0, 0.02 * (full.peak_temperature - 37.0), atol=1e-12)


@pytest.mark.parametrize("duty_cycle", [0.0, -0.5, 1.5])
def test_invalid_duty_cycle(run, duty_cycle):
    with pytest.raises(ValueError, match="duty cycle"):
        pykzk.bioheat(run, duty_cycle=duty_cycle)


def test_invalid_times(run):
    with pytest.raises(ValueError):
        pykzk.bioheat(run, heating_time=0.0, cooling_time=0.0)
