import math

import pytest

import pykzk


def test_grid_follows_the_reference_formulae():
    sim = pykzk.Simulation.focused()
    grid = pykzk.Grid.build(sim)
    wavelength = 2 * math.pi / sim.layers[0].wavenumber(2e6)
    radius = 1.05 * 3.0 + 2 * wavelength  # a2' = a2 for this source (rim on the z_start plane)
    assert grid.radius == pytest.approx(radius)
    assert grid.nr == math.ceil(15 * 128**0.35 * radius / wavelength)
    assert grid.nz == math.ceil(10 * (7.0 - 1.0) / wavelength)
    assert grid.z[0] == pytest.approx(1.0) and grid.z[-1] == pytest.approx(7.0)
    assert grid.r[0] == 0.0
    assert grid.dr == pytest.approx(radius / (grid.nr - 1))
    assert grid.pml == pytest.approx(2 * wavelength)


def test_explicit_width_overrides_pad():
    grid = pykzk.Grid.build(pykzk.Simulation.gaussian())
    assert grid.radius == pytest.approx(3.0 + grid.pml)
