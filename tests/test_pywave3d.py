"""Cross-check against pyWave3D (3D angular spectrum), when it is installed.

pyWave3D models the focused cap as a flat source with the phase of the cap, so near the
transducer the two codes differ; on the axis beyond half the focal length they agree.
"""

import numpy as np
import pytest

import pykzk
from test_solver import oneil_axis

pw = pytest.importorskip("pywave3d")


def test_linear_focused_piston_agrees_with_pywave3d():
    f, a, d, power = 1e6, 1.0, 5.0, 1.0
    tx = pykzk.Transducer(frequency=f, inner_radius=0.0, outer_radius=a, focus=d, power=power)
    layer = pykzk.Layer(attenuation=0.0, nonlinearity=0.0, density=998.0)
    sim = pykzk.Simulation(
        transducer=tx,
        layers=(layer,),
        grid=pykzk.GridSettings(z_max=8.0, harmonics=1),
        hydrophone_diameter=0.0,
        z_output=(),
    )
    kzk = pykzk.solve(sim)

    model = pw.WaveModel(
        medium=pw.Medium(sound_speed=1482.0, density=998.0, nonlinearity=0.0, diffusivity=0.0),
        transducer=pw.Transducer(outer_radius=a / 100, focusing_depth=d / 100, power=power),
        lengths=(0.03, 0.03, 0.08),
    )
    grid = pw.Grid.from_lengths(0.03, 0.03, 0.08, wavelength=model.wavelength, nt=2)
    settings = pw.SolverSettings(nonlinearity=False, absorption=False, absorbing_layer=True, progress_bar=False)
    res = pw.WaveSolver(model, grid, settings).run()

    z = res.z * 100
    wave3d = np.abs(res.axis[:, 0])
    ours = np.interp(z, kzk.z, np.abs(kzk.axial_harmonics[:, 0]))
    far = z > 2.5
    assert ours.max() == pytest.approx(wave3d.max(), rel=0.02)
    assert np.max(np.abs(ours - wave3d)[far]) < 0.1 * wave3d.max()
    # and pyKZK is the closer of the two to the exact solution for a spherical cap
    exact = oneil_axis(tx, layer, z[far & (np.abs(z - d) > 1e-3)])
    sel = far & (np.abs(z - d) > 1e-3)
    assert np.max(np.abs(ours[sel] - exact)) <= np.max(np.abs(wave3d[sel] - exact))
