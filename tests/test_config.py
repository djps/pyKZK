import math

import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

import pykzk
from pykzk.config import DB_PER_NEPER


def test_presets_match_the_reference_scripts():
    focused = pykzk.Simulation.focused()
    assert focused.transducer == pykzk.Transducer(2e6, 1.0, 3.0, 5.0, 200.0)
    assert [layer.z for layer in focused.layers] == [0.0, 4.0, 6.0]
    assert focused.layers[1].sound_speed == 1629.0 and focused.layers[1].exponent == 1.0
    assert focused.grid.harmonics == 128 and focused.hydrophone_diameter == 0.2

    planar = pykzk.Simulation.planar()
    assert planar.transducer.planar and planar.z_start == 0.0 and planar.grid.harmonics == 1

    gaussian = pykzk.Simulation.gaussian()
    assert gaussian.source == "gaussian" and gaussian.z_start == 0.0 and gaussian.grid.width == 3.0


def test_equivalent_source_geometry():
    tx = pykzk.Transducer(focus=5.0, outer_radius=3.0)
    assert tx.z_start == pytest.approx(1.0)  # 5 - sqrt(25 - 9)
    # the ray from the rim of the cap to the focus crosses z_start at the rim itself
    assert tx.equivalent_radius(3.0) == pytest.approx(3.0 * 4.0 / 4.0)
    planar = pykzk.Transducer(focus=math.inf)
    assert planar.z_start == 0.0 and planar.equivalent_radius(2.0) == 2.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequency": 0.0},
        {"inner_radius": 3.0, "outer_radius": 3.0},
        {"focus": 2.0, "outer_radius": 3.0},
        {"power": -1.0},
    ],
)
def test_transducer_validation(kwargs):
    with pytest.raises(ValueError):
        pykzk.Transducer(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"sound_speed": 0.0}, {"absorption_fraction": 1.5}, {"exponent": 0.0}, {"attenuation": -1.0}],
)
def test_layer_validation(kwargs):
    with pytest.raises(ValueError):
        pykzk.Layer(**kwargs)


def test_simulation_validation():
    with pytest.raises(ValueError, match="sorted"):
        pykzk.Simulation(layers=(pykzk.Layer.water(1.0), pykzk.Layer.water(0.5)))
    with pytest.raises(ValueError):
        pykzk.Simulation(layers=())
    with pytest.raises((ValueError, BeartypeCallHintViolation)):  # beartype checks the Literal first
        pykzk.Simulation(source="bowl")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="z_max"):
        pykzk.Simulation.focused().with_(z_max=0.5)


def test_with_replaces_simulation_and_grid_fields():
    sim = pykzk.Simulation.focused().with_(harmonics=4, z_max=6.5, hydrophone_diameter=0.0)
    assert sim.grid.harmonics == 4 and sim.grid.z_max == 6.5 and sim.hydrophone_diameter == 0.0
    assert pykzk.Simulation.focused().grid.harmonics == 128  # unchanged


def test_attenuation_power_law_and_dispersion():
    water = pykzk.Layer.water()
    alpha = water.attenuation_spectrum(1e6, 4)
    base = 0.217 / DB_PER_NEPER / 100.0
    # eta = 2: alpha grows as f^2; tan(pi) = 0 so no dispersion
    np.testing.assert_allclose(alpha.real, base * np.arange(1, 5) ** 2)
    np.testing.assert_allclose(alpha.imag, 0.0, atol=1e-15)

    tissue = pykzk.Layer.tissue()
    alpha = tissue.attenuation_spectrum(2e6, 3)
    v = np.array([2.0, 4.0, 6.0])
    base = 58.0 / DB_PER_NEPER / 100.0
    np.testing.assert_allclose(alpha.real, base * v)
    np.testing.assert_allclose(alpha.imag, base * v * 2 * np.log(v) / np.pi)


def test_wavenumber_and_impedance():
    water = pykzk.Layer.water()
    assert water.wavenumber(1e6) == pytest.approx(2 * math.pi * 1e6 / 148200.0)
    assert water.impedance == pytest.approx(1.482e6)
