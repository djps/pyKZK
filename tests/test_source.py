import math

import numpy as np
import pytest
from scipy.special import j0

import pykzk
from pykzk.grid import Grid
from pykzk.source import equivalent_source, hankel_lowpass, source_profile


@pytest.mark.parametrize("n", [400, 800])
def test_lowpass_keeps_a_smooth_beam(n):
    r = np.linspace(0.0, 3.5, n)
    g = np.exp(-(r**2) / 0.04).astype(complex)
    assert np.max(np.abs(hankel_lowpass(r, g, 42.4) - g)) < 2e-3 * (400 / n) ** 2


def test_lowpass_is_second_order():
    errors = []
    for n in (400, 800, 1600):
        r = np.linspace(0.0, 3.5, n)
        g = np.exp(-(r**2) / 0.04).astype(complex)
        errors.append(np.max(np.abs(hankel_lowpass(r, g, 42.4) - g)))
    assert errors[0] / errors[1] > 3.0 and errors[1] / errors[2] > 3.0


def test_lowpass_removes_evanescent_components():
    k = 20.0
    r = np.linspace(0.0, 3.0, 1200)
    window = np.exp(-(r**2) / 1.0)
    low = j0(0.5 * k * r) * window  # well inside the pass band
    high = j0(2.0 * k * r) * window  # beyond the cut-off (1.15 k)
    out_low = hankel_lowpass(r, (low + high).astype(complex), k)
    assert np.max(np.abs(out_low - low)) < 0.02
    assert np.max(np.abs(hankel_lowpass(r, high.astype(complex), k))) < 0.02


def test_source_carries_the_transducer_power():
    for sim in (pykzk.Simulation.focused().with_(harmonics=1), pykzk.Simulation.planar(), pykzk.Simulation.gaussian()):
        grid = Grid.build(sim.with_(harmonics=1))
        p = equivalent_source(sim, grid.r)
        layer = sim.layers[0]
        power = 2 * math.pi * np.trapezoid(np.abs(p) ** 2 * grid.r, grid.r) * 1e-4 / (2 * layer.impedance)
        assert power == pytest.approx(sim.transducer.power, rel=1e-12)


def test_piston_profile():
    sim = pykzk.Simulation.focused()
    r = np.linspace(0.0, 3.5, 701)
    a = source_profile(sim, r)
    tx = sim.transducer
    a1p, a2p = tx.equivalent_radius(1.0), tx.equivalent_radius(3.0)
    assert np.all(a[r <= a1p] == 0) and np.all(a[r >= a2p] == 0)
    inside = (r > a1p) & (r < a2p)
    # a spherical wave converging on the focus: |a| = d / distance
    distance = np.sqrt(r[inside] ** 2 + (tx.focus - tx.z_start) ** 2)
    np.testing.assert_allclose(np.abs(a[inside]), tx.focus / distance)


def test_planar_annulus_has_its_hole():
    sim = pykzk.Simulation.planar().with_(transducer=pykzk.Transducer(1e6, 0.3, 1.0, math.inf, 1.0))
    r = np.linspace(0.0, 1.5, 151)
    a = source_profile(sim, r)
    assert np.all(a[r <= 0.3] == 0) and np.all(a[(r > 0.3) & (r < 1.0)] == 1)
