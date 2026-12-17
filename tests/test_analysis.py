"""Field parameters by acoustic-outputs, from the axis, the (r, z) maps and the radial lines of a run."""

import dataclasses
import json

import numpy as np
import pytest

import pykzk
from pykzk.cli import main
from pykzk.hydrophone import average, axial_weights
from pykzk.solver import AXIS_OVERSAMPLING, FACE_DISTANCE, LineKeeper, fine_waveform, layer_starts

ao = pytest.importorskip("acoustic_outputs")
if not hasattr(ao, "from_axisymmetric_lines"):
    pytest.skip("acoustic-outputs without from_axisymmetric_lines", allow_module_level=True)

from pykzk.analysis import field_results, plane_spacing, save_field_metrics  # noqa: E402


@pytest.fixture(scope="module")
def run():
    """The reference focused case (water then tissue) on a coarse grid with 8 harmonics."""
    return pykzk.solve(pykzk.Simulation.focused().with_(harmonics=8, z_max=6.0, ppw_r=6, ppw_z=6))


SMALL = 4e6  # bytes per revolved plane: coarse planes, quick metrics


@pytest.fixture(scope="module")
def results(run):
    return field_results(run, plane_bytes=SMALL)


@pytest.fixture(scope="module")
def metrics(results):
    return {name: res.metrics() for name, res in results.items()}


def axis_focus(run):
    """The plane of the maximum of p+ on the axis, from finely sampled waveforms."""
    return int(np.argmax([fine_waveform(u).max() for u in run.axial_spectrum]))


def test_fine_waveform():
    """The waveform of p = Re sum u_n exp(-i n omega t), sampled finely."""
    u = np.array([1.0 + 0.5j, -0.3j, 0.2])
    wave = fine_waveform(u)
    t = np.arange(wave.size) / wave.size
    direct = sum((un * np.exp(-2j * np.pi * (n + 1) * t)).real for n, un in enumerate(u))
    assert wave.size == 2 * u.size * AXIS_OVERSAMPLING
    np.testing.assert_allclose(wave, direct, atol=1e-12)


def width_at(r, values, level):
    """Full width where ``values`` (from the axis outwards) first falls to ``level``."""
    j = int(np.argmax(values < level))
    return 2 * (r[j - 1] + (r[j] - r[j - 1]) * (values[j - 1] - level) / (values[j - 1] - values[j]))


def test_line_keeper():
    """Fixed planes, and the planes at and either side of the maximum of each layer."""
    keeper = LineKeeper({0, 9})
    values = [1, 2, 5, 3, 1, 0, 4, 6, 2, 1]
    layers = [0] * 5 + [1] * 5
    for n, (v, layer) in enumerate(zip(values, layers, strict=True)):
        keeper.add(n, layer, np.full((3, 2), n, dtype=complex), float(v))
    lines = keeper.finish()
    assert list(lines) == [0, 1, 2, 3, 6, 7, 8, 9]
    assert np.all(lines[7] == 7)


def test_lines_of_the_run(run):
    """The lines hold the field: the axis and the |p_1| map agree with them; and the planes
    kept are those of each layer's ends, the face and each layer's maximum."""
    for n, line in run.lines.items():
        assert line.shape == (run.grid.nr, run.grid.harmonics)
        np.testing.assert_array_equal(run.axial_spectrum[n], line[0])
        np.testing.assert_array_equal(run.amplitude[:, n], np.abs(line[:, 0]))
    starts = layer_starts(run.simulation, run.grid)
    face = int(np.argmin(np.abs(run.z - run.z[0] - FACE_DISTANCE)))
    focus = axis_focus(run)
    assert {0, face, starts[1], starts[1] + 1, run.grid.nz - 1, focus - 1, focus, focus + 1} <= set(run.lines)
    assert len(run.lines) <= 10


def test_total_matches_the_run(run, results, metrics):
    """The focus, power, intensity and -6 dB width of the total are those of the run."""
    total = results["total"]
    m = metrics["total"]
    i = axis_focus(run)
    assert total.focal_index == i and total.focal_plane is not None
    assert m["focus"]["p_positive"] == pytest.approx(fine_waveform(run.axial_spectrum[i]).max(), rel=3e-4)
    assert m["focus"]["p_positive"] == pytest.approx(run.p_positive[0].max(), rel=0.02)
    assert m["focus"]["intensity"] == pytest.approx(run.intensity[0, i], rel=1e-9)
    assert m["power_source"] == pytest.approx(run.simulation.transducer.power, rel=1e-4)
    j = total.focal_index
    pp = np.array([fine_waveform(u).max() for u in run.lines[j]])  # p+ between the run's 2K samples
    assert m["focal_width_x_6dB"] == pytest.approx(1e-2 * width_at(run.r, pp, pp[0] / 2), rel=0.01)
    assert m["focal_area_6dB"] > 0
    assert m["focal_shift"] == pytest.approx(1e-2 * (run.z[j] - run.simulation.transducer.focus))
    # the simulated hydrophone at the focus, as the run's own averaging (with the crest refined)
    radius = 0.1 * run.simulation.hydrophone_diameter / 2
    averaged = average(axial_weights(run.r, radius), run.lines[j])
    assert m["iec"]["hydrophone"]["p_c"] == pytest.approx(fine_waveform(averaged).max(), rel=0.02)
    assert m["iec"]["hydrophone"]["diameter"] == pytest.approx(2e-4)


def test_layers(run, results, metrics):
    """A result per layer, each with its own medium and its own focus."""
    assert set(results) == {"total", "layer0", "layer1"}
    total, water, tissue = results["total"], results["layer0"], results["layer1"]
    assert total.layered and not water.layered and not tissue.layered
    layers = run.simulation.layers
    np.testing.assert_allclose(total.axial_impedance, [layers[i].impedance for i in run.layer])
    assert water.z.size + tissue.z.size == run.grid.nz
    assert tissue.impedance == layers[1].impedance
    # the maximum in the water is where it meets the tissue; the focus is in the tissue
    assert metrics["layer0"]["focus"]["on_edge"]
    assert metrics["layer1"]["focus"]["z"] == metrics["total"]["focus"]["z"]
    assert metrics["layer0"]["power_source"] == pytest.approx(metrics["total"]["power_source"])


def test_heating_rate(run, results):
    """The heating rate is the run's own absorbed power density, with the losses at shocks; without
    it, acoustic-outputs counts the absorption of each harmonic, which is the same in a linear run."""
    total = results["total"]
    np.testing.assert_allclose(total.axial_heating, 100 * run.power_density[0], rtol=1e-12)
    harmonics_only = dataclasses.replace(total, heating=None).axial_heating
    i = total.focal_index
    assert total.axial_heating[i] > 1.05 * harmonics_only[i]  # the focus has shocked
    np.testing.assert_allclose(total.axial_heating[:10], harmonics_only[:10], rtol=1e-6)  # not yet

    sim = pykzk.Simulation.focused().with_(harmonics=1, z_max=6.0, ppw_r=4, ppw_z=4)
    linear = field_results(pykzk.solve(sim))["total"]
    np.testing.assert_allclose(linear.axial_heating, dataclasses.replace(linear, heating=None).axial_heating, rtol=1e-9)


def test_options(run, metrics, tmp_path):
    out = field_results(run, r_max=0.3, dx=0.02)
    assert out["total"].grid.dx == pytest.approx(2e-4)
    assert out["total"].grid.x[-1] == pytest.approx(3e-3)
    assert plane_spacing(run, 1.0, plane_bytes=1e12) == run.grid.dr
    assert plane_spacing(run, 1.0, plane_bytes=8 * 8 * 101**2) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="r_max"):
        field_results(run, r_max=run.grid.radius)
    folders = save_field_metrics(run, tmp_path, plane_bytes=SMALL)
    assert set(folders) == {"total", "layer0", "layer1"}
    saved = json.loads((folders["total"] / "metrics.json").read_text())
    assert saved["focus"]["z"] == pytest.approx(metrics["total"]["focus"]["z"])


def test_single_layer_has_only_the_total():
    run = pykzk.solve(pykzk.Simulation.planar().with_(harmonics=2, z_max=7.0, ppw_r=4, ppw_z=4))
    assert set(field_results(run)) == {"total"}


def test_cli_metrics(tmp_path, capsys):
    args = ["planar", "--harmonics", "2", "--ppw-r", "4", "--ppw-z", "4", "--z-max", "7"]
    assert main([*args, "--metrics", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["metrics"] == {"total": str(tmp_path / "total")}
    assert (tmp_path / "total" / "metrics.json").exists()
