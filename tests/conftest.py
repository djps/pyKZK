"""Shared fixtures: small simulations that run in about a second."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import pykzk
from pykzk.operators import pade_coefficients


def lossless(**changes: float) -> pykzk.Layer:
    """A linear, lossless layer (water otherwise)."""
    return pykzk.Layer(**{"attenuation": 0.0, "nonlinearity": 0.0, **changes})


def gaussian_beam(
    w0: float = 0.2, z_max: float = 4.0, width: float = 3.0, ppw_r: float = 15.0, **grid
) -> pykzk.Simulation:
    """A linear, unfocused 1 MHz Gaussian beam of 1/e radius ``w0`` [cm] in lossless water."""
    return pykzk.Simulation(
        transducer=pykzk.Transducer(frequency=1e6, inner_radius=0.0, outer_radius=w0, focus=math.inf, power=1.0),
        layers=(lossless(),),
        grid=pykzk.GridSettings(z_max=z_max, harmonics=1, width=width, ppw_r=ppw_r, **grid),
        source="gaussian",
        hydrophone_diameter=0.0,
        z_output=(),
    )


def pade_gaussian_axis(w0: float, k: float, dz: float, steps: int, order: int = 1) -> np.ndarray:
    """|p(0, z_n)| / |p(0, 0)| of a Gaussian beam marched by the Pade step, exactly in r.

    The Hankel spectrum of exp(-r^2/w0^2) is (w0^2/2) exp(-kappa^2 w0^2/4); each step multiplies
    the component kappa by the Pade approximant G(X) of exp(i k dz (sqrt(1 + X) - 1)), X = -kappa^2/k^2.
    """
    kappa = np.linspace(0.0, 12.0 / w0, 20001)
    spectrum = (w0**2 / 2.0) * np.exp(-(kappa**2) * w0**2 / 4.0)
    x = -(kappa**2) / k**2
    c = pade_coefficients(order, k, dz)
    g = (1 + c[1] * x) / (1 + c[0] * x) if order == 1 else (1 + c[2] * x) / ((1 + c[0] * x) * (1 + c[1] * x))
    out = np.empty(steps)
    gn = np.ones_like(kappa, dtype=complex)
    for n in range(steps):
        out[n] = abs(np.trapezoid(spectrum * gn * kappa, kappa))
        gn *= g
    return out / out[0]


@pytest.fixture
def small_focused() -> pykzk.Simulation:
    """The reference focused case (water, tissue, water) on a coarse grid with 8 harmonics."""
    return pykzk.Simulation.focused().with_(harmonics=8, z_max=6.0, ppw_r=6, ppw_z=6)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """With ``PYKZK_NO_SKIPS`` set (CI, with every optional package installed), a skipped test
    fails the run: a missing or incompatible acoustic-outputs or pyWave3D must not pass unseen."""
    if not os.environ.get("PYKZK_NO_SKIPS") or exitstatus != 0:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter is not None else []
    if skipped:
        reporter.ensure_newline()
        reporter.write_line(f"PYKZK_NO_SKIPS: {len(skipped)} tests were skipped", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
