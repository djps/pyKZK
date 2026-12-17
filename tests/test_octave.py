"""The reference case against the MATLAB reference itself, run in GNU Octave.

``tests/data/octave_focused_k4.npz`` holds the output of the HITU_Simulator scripts (``WAKZK.m``
and ``BHT.m``, 4 harmonics) written by ``tests/reference/make_octave_reference.py``. The grids are
the same, node for node. pyKZK departs from the reference on purpose (README, "Differences from
the MATLAB reference": the axis of the Laplacian, the PML, the source filter, the time step of
the nonlinear step), which moves the results by a few percent; the tolerances allow for that and
no more. pyKZK runs with the reference's splitting (``"lie"``); its default, ``"strang"``, is
more accurate and so departs further from the reference. ``PYKZK_OCTAVE_REFERENCE`` names another
reference file (CI regenerates one).
"""

import os
from pathlib import Path

import numpy as np
import pytest

import pykzk

REFERENCE = Path(os.environ.get("PYKZK_OCTAVE_REFERENCE", Path(__file__).parent / "data" / "octave_focused_k4.npz"))


def relative(value, reference):
    """Largest difference relative to the largest reference value."""
    return float(np.abs(value - reference).max() / np.abs(reference).max())


@pytest.fixture(scope="module")
def ref():
    with np.load(REFERENCE) as data:
        return dict(data)


@pytest.fixture(scope="module")
def run(ref):
    return pykzk.solve(pykzk.Simulation.focused().with_(harmonics=int(ref["harmonics"]), splitting="lie"))


def test_same_grid(run, ref):
    np.testing.assert_allclose(run.z, ref["z"], atol=1e-12)
    np.testing.assert_allclose(run.r, ref["r"], atol=1e-12)


def test_axial_pressures(run, ref):
    assert relative(run.p_c, ref["p_c"]) < 0.025
    assert relative(run.p_r, ref["p_r"]) < 0.045


def test_intensity_and_absorbed_power(run, ref):
    assert relative(run.intensity[0], ref["I"]) < 0.07
    assert relative(run.power_density[0], ref["Q"]) < 0.07
    focal = int(np.argmax(ref["Q"]))
    assert abs(int(np.argmax(run.power_density[0])) - focal) <= 2
    assert relative(run.power_density[:, focal], ref["Q_focal"]) < 0.04


@pytest.mark.parametrize(("name", "duty_cycle"), [("T_cw", 1.0), ("T_duty", 0.02)])
def test_temperature(run, ref, name, duty_cycle):
    heat = pykzk.bioheat(run, duty_cycle=duty_cycle)
    np.testing.assert_allclose(heat.z, ref["z_heat"], atol=1e-12)
    assert relative(heat.max_temperature[0] - 37.0, ref[name] - 37.0) < 0.08
