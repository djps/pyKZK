import math

import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

import pykzk
from conftest import gaussian_beam, lossless, pade_gaussian_axis
from pykzk.solver import layer_starts, output_indices


def _gaussian_source(sim):
    r = pykzk.Grid.build(sim).r
    return np.exp(-(r**2) / sim.transducer.outer_radius**2).astype(complex)


def exact_march(sim, res, order=1):
    """The exact Pade march of the solver's linear steps: dz, or two of dz / 2 (Strang)."""
    k = sim.layers[0].wavenumber(1e6)
    dz, nz = res.grid.dz, res.grid.nz
    if sim.splitting == "strang":
        return pade_gaussian_axis(0.2, k, dz / 2, 2 * nz - 1, order)[::2]
    return pade_gaussian_axis(0.2, k, dz, nz, order)


@pytest.mark.parametrize("splitting", ["lie", "strang"])
@pytest.mark.parametrize("order", [1, 2])
def test_gaussian_beam_matches_the_exact_pade_march(order, splitting):
    """Unfiltered source: only the radial discretisation separates the march from the exact one."""
    sim = gaussian_beam(ppw_r=15).with_(pade_order=order, splitting=splitting)
    res = pykzk.solve(sim, source=_gaussian_source(sim))
    numeric = np.abs(res.axial_harmonics[:, 0]) / abs(res.axial_harmonics[0, 0])
    assert np.max(np.abs(numeric - exact_march(sim, res, order))) < 1e-3


def test_filtered_gaussian_beam():
    sim = gaussian_beam(ppw_r=15)
    res = pykzk.solve(sim)
    exact = exact_march(sim, res)
    numeric = np.abs(res.axial_harmonics[:, 0]) / abs(res.axial_harmonics[0, 0])
    assert np.max(np.abs(numeric - exact)) < 3e-3


def test_gaussian_beam_converges_at_second_order():
    errors = []
    for ppw in (8, 16):
        sim = gaussian_beam(ppw_r=ppw, z_max=2.0)
        res = pykzk.solve(sim, source=_gaussian_source(sim))
        exact = exact_march(sim, res)
        errors.append(np.max(np.abs(np.abs(res.axial_harmonics[:, 0]) / abs(res.axial_harmonics[0, 0]) - exact)))
    assert errors[0] / errors[1] > 3.0


def test_paraxial_gaussian_beam_and_the_pml():
    """A diverging Gaussian beam (w0 = 2 mm) runs into a PML at 1 cm: no reflections come back."""
    sim = gaussian_beam(width=1.0)
    res = pykzk.solve(sim)
    k = sim.layers[0].wavenumber(1e6)
    zr = k * 0.2**2 / 2
    z = res.z
    w = 0.2 * np.sqrt(1 + (z / zr) ** 2)
    p0 = abs(res.axial_harmonics[0, 0])
    exact = p0 * (0.2 / w[-1]) * np.exp(-(res.r**2) / w[-1] ** 2)
    inside = res.r < 1.0
    # 1.5%: the paraxial formula itself differs from the wide-angle field by O(1/(k w0)^2)
    assert np.max(np.abs(res.p_positive[inside, -1] - exact[inside])) / exact[0] < 0.015


def test_power_is_conserved_without_losses():
    sim = gaussian_beam(z_max=3.0)
    res = pykzk.solve(sim)
    power = 2 * np.pi * np.trapezoid(res.intensity * res.r[:, None], res.r, axis=0) * 1e-4  # W
    np.testing.assert_allclose(power, 1.0, rtol=2e-3)


def test_plane_wave_attenuation():
    """A wide beam over a short distance decays as exp(-alpha z) on the axis."""
    layer = pykzk.Layer(attenuation=500.0, nonlinearity=0.0, exponent=2.0)
    sim = gaussian_beam(w0=1.0, z_max=1.0, width=2.0, ppw_r=6).with_(layers=(layer,))
    res = pykzk.solve(sim)
    alpha = layer.attenuation_spectrum(1e6, 1)[0].real
    ratio = np.abs(res.axial_harmonics[:, 0]) / abs(res.axial_harmonics[0, 0])
    np.testing.assert_allclose(ratio, np.exp(-alpha * (res.z - res.z[0])), rtol=2e-3)


def test_layers_and_transmission():
    hard = lossless(sound_speed=1482.0, density=3000.0, z=1.0)
    sim = gaussian_beam(w0=1.0, z_max=2.0, width=2.0, ppw_r=6).with_(layers=(lossless(), hard))
    res = pykzk.solve(sim)
    starts = layer_starts(sim, res.grid)
    n = starts[1]
    assert res.z[n] >= 1.0 > res.z[n - 1]
    assert np.all(res.layer[: n + 1] == 0) and np.all(res.layer[n + 1 :] == 1)
    jump = abs(res.axial_harmonics[n + 1, 0]) / abs(res.axial_harmonics[n, 0])
    assert jump == pytest.approx(2 * 3.0 / (1.0 + 3.0), rel=2e-3)


def test_layer_starts_clip_to_the_domain():
    sim = gaussian_beam(z_max=2.0).with_(layers=(lossless(), lossless(z=5.0)))
    grid = pykzk.Grid.build(sim)
    assert layer_starts(sim, grid) == [0, grid.nz - 1, grid.nz - 1]


def test_output_planes():
    sim = gaussian_beam(z_max=2.0).with_(z_output=(1.5, 0.5, 9.0))
    with pytest.warns(UserWarning, match="outside"):
        indices = output_indices(sim, pykzk.Grid.build(sim))
    assert len(indices) == 2
    with pytest.warns(UserWarning):
        res = pykzk.solve(sim)
    assert [p.z_requested for p in res.planes] == [0.5, 1.5]
    for plane in res.planes:
        assert res.z[plane.index - 1] <= plane.z_requested < plane.z
        np.testing.assert_allclose(plane.intensity, res.intensity[:, plane.index])


def test_nonlinear_focused_beam(small_focused):
    res = pykzk.solve(small_focused.with_(hydrophone_diameter=0.0))
    focus = int(np.argmax(res.p_c))
    # nonlinear focusing: the compressional peak exceeds the rarefactional one
    assert res.p_c[focus] > 1.5 * -res.p_r.min()
    harmonics = np.abs(res.axial_harmonics[focus])
    assert harmonics[1] > 0.1 * harmonics[0]
    assert np.all(res.power_density >= -1e-9 * res.power_density.max())
    assert 4.5 < res.z[focus] < 5.2
    assert res.heating_rate().max() > 0
    assert res.p_positive.shape == (res.grid.nr, res.grid.nz)


def test_linear_and_nonlinear_agree_at_low_power(small_focused):
    weak = small_focused.with_(transducer=pykzk.Transducer(power=0.01), hydrophone_diameter=0.0)
    nl = pykzk.solve(weak)
    linear_layers = tuple(pykzk.Layer(**{**_fields(layer), "nonlinearity": 0.0}) for layer in weak.layers)
    lin = pykzk.solve(weak.with_(layers=linear_layers))
    p1_nl, p1_lin = np.abs(nl.axial_harmonics[:, 0]), np.abs(lin.axial_harmonics[:, 0])
    np.testing.assert_allclose(p1_nl, p1_lin, rtol=0, atol=2e-3 * p1_lin.max())
    assert np.abs(nl.axial_harmonics[:, 1]).max() < 0.02 * p1_lin.max()


def _fields(layer):
    return {name: getattr(layer, name) for name in layer.__dataclass_fields__}


def test_hydrophone_averaging_lowers_the_peak(small_focused):
    point = pykzk.solve(small_focused.with_(hydrophone_diameter=0.0))
    averaged = pykzk.solve(small_focused.with_(hydrophone_diameter=1.0))
    assert averaged.p_c.max() < point.p_c.max()
    assert len(averaged.planes) == 3
    plane = averaged.planes[1]
    assert plane.harmonics.shape[0] < averaged.grid.nr  # averaged nodes stop short of the edge
    assert plane.harmonics.shape[1] == 5


def test_custom_source(small_focused):
    sim = small_focused.with_(harmonics=1, hydrophone_diameter=0.0)
    grid = pykzk.Grid.build(sim)
    src = 1e5 * np.exp(-(grid.r**2)).astype(complex)
    res = pykzk.solve(sim, source=src)
    assert res.axial_harmonics[0, 0] == pytest.approx(1e5)
    with pytest.raises(ValueError, match="shape"):
        pykzk.solve(sim, source=src[:-1])


def test_save(tmp_path, small_focused):
    res = pykzk.solve(small_focused.with_(harmonics=2))
    path = res.save(tmp_path / "run.npz")
    data = np.load(path)
    np.testing.assert_array_equal(data["z"], res.z)
    assert "plane0_harmonics" in data
    assert set(res.summary()) >= {"max_p_c_MPa", "z_max_intensity_cm"}


@pytest.mark.parametrize("preset", ["focused", "planar", "gaussian"])
def test_presets_run_on_coarse_grids(preset):
    sim = getattr(pykzk.Simulation, preset)().with_(
        harmonics=min(4, getattr(pykzk.Simulation, preset)().grid.harmonics)
    )
    sim = sim.with_(ppw_r=4, ppw_z=4)
    res = pykzk.solve(sim)
    assert np.all(np.isfinite(res.intensity))
    assert len(res.planes) == len(sim.z_output)


def test_non_finite_fields_stop_the_run(small_focused):
    sim = small_focused.with_(harmonics=1)
    src = np.full(pykzk.Grid.build(sim).nr, np.nan, dtype=complex)
    with pytest.raises(FloatingPointError):
        pykzk.solve(sim, source=src)


def test_gaussian_preset_focuses():
    res = pykzk.solve(pykzk.Simulation.gaussian().with_(harmonics=4, ppw_r=6, ppw_z=6, z_max=6.0))
    # into tissue at 3 cm the focus moves in from the geometric 5 cm
    assert 3.0 < res.z[np.argmax(res.intensity[0])] < 5.5
    assert math.isfinite(res.summary()["max_heating_rate_K_s"])


def oneil_axis(tx: pykzk.Transducer, layer: pykzk.Layer, z: np.ndarray) -> np.ndarray:
    """|p| on the axis of a uniformly vibrating spherical cap (O'Neil 1949), z from its apex [cm]."""
    k, h, a, d = layer.wavenumber(tx.frequency), tx.z_start, tx.outer_radius, tx.focus
    p0 = math.sqrt(2 * layer.impedance * tx.power / (2 * math.pi * d * h * 1e-4))
    edge = np.sqrt((z - h) ** 2 + a**2)
    return np.abs(2 * p0 / (1 - z / d) * np.sin(k / 2 * (edge - z)))


@pytest.mark.parametrize(("radius", "order", "tol"), [(1.0, 1, 0.035), (2.0, 1, 0.08), (2.0, 2, 0.04)])
def test_focused_piston_matches_oneil(radius, order, tol):
    """The axis of a focused piston, absolute amplitude included, beyond half the focal length."""
    tx = pykzk.Transducer(frequency=1e6, inner_radius=0.0, outer_radius=radius, focus=5.0, power=1.0)
    layer = lossless()
    sim = pykzk.Simulation(
        transducer=tx,
        layers=(layer,),
        grid=pykzk.GridSettings(z_max=8.0, harmonics=1),
        hydrophone_diameter=0.0,
        z_output=(),
        pade_order=order,
    )
    res = pykzk.solve(sim)
    z = res.z
    far = (z > 2.5) & (np.abs(z - 5.0) > 1e-3)
    exact = oneil_axis(tx, layer, z[far])
    numeric = np.abs(res.axial_harmonics[far, 0])
    assert np.max(np.abs(numeric - exact)) < tol * exact.max()
    assert numeric.max() == pytest.approx(exact.max(), rel=0.025)


def test_strang_splitting_is_more_accurate(small_focused):
    """A nonlinear, absorbing, diffracting beam: on the last plane, against a run with steps 16
    times smaller, Strang splitting is second order where the step is coarse, and several times
    more accurate than Lie splitting at the same step (mostly because each half of its linear step
    is more accurate than one whole Pade step)."""
    sim = small_focused.with_(ppw_r=4, hydrophone_diameter=0.0)

    def last(splitting, ppw):
        res = pykzk.solve(sim.with_(splitting=splitting, ppw_z=ppw))
        return res.lines[res.grid.nz - 1]

    ref = last("strang", 80)

    def error(splitting, ppw):
        return np.linalg.norm(last(splitting, ppw) - ref) / np.linalg.norm(ref)

    strang = [error("strang", ppw) for ppw in (5, 10)]
    assert strang[0] / strang[1] > 3.0
    assert strang[1] < 0.4 * error("lie", 10)


def test_second_order_nonlinear_step_converges(small_focused):
    """With the second-order nonlinear step, the march converges at second order where the step is
    coarse; the upwind step converges to a field that its numerical diffusion in tau has smoothed,
    far from the second-order one with so few harmonics."""
    sim = small_focused.with_(ppw_r=4, hydrophone_diameter=0.0)

    def last(order, ppw):
        res = pykzk.solve(sim.with_(nonlinear_order=order, ppw_z=ppw))
        return res.lines[res.grid.nz - 1]

    ref = last(2, 80)

    def error(order, ppw):
        return np.linalg.norm(last(order, ppw) - ref) / np.linalg.norm(ref)

    second = [error(2, ppw) for ppw in (5, 10)]
    assert second[0] / second[1] > 3.0
    assert 5 * second[1] < error(1, 40)


def test_unknown_splitting():
    with pytest.raises((ValueError, BeartypeCallHintViolation), match="splitting"):  # beartype checks the Literal first
        pykzk.Simulation(splitting="godunov")
