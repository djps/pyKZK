"""Field parameters of a run by `acoustic-outputs <https://github.com/djps/acoustic-outputs>`_.

acoustic-outputs computes the beam metrics and the parameters of IEC 62127-1, 61828, 62359 and
TS 62556 (focus, widths, lengths and areas at several levels, power, pulse integrals, working
frequency, shock parameters, ...) from a field's harmonics. A run keeps what that needs without
every harmonic on every plane: every harmonic on the axis (``Result.axial_spectrum``), maps of
p+, p-, |p_1| and intensity over (r, z), and every harmonic on a few radial lines
(``Result.lines``), which are revolved into whole planes.

:func:`field_results` gives one acoustic-outputs ``Results`` for the whole run (``"total"``) and,
when the run has several layers, one for each layer (``"layer0"``, ``"layer1"``, ...). In the
total, intensities, power and heating use the medium of each plane, and the focus is the maximum
of p+ on the axis over all planes. In a layer, the focus is the maximum within that layer: in a
transcranial run the maximum may be on the skull, while the layer of interest is the brain.

Lengths are converted to metres, as acoustic-outputs takes them; z is measured from the
transducer, as in the run (z = 0 at the apex of a focused bowl). The field is passed without
hydrophone averaging, and acoustic-outputs averages over ``Simulation.hydrophone_diameter`` at the
focus. The heating rate is the run's own absorbed power density on the axis, which includes the
energy lost at shocks (acoustic-outputs alone would count only the absorption of each harmonic).
Install with ``pip install pykzk[analysis]``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pykzk.results import Result
from pykzk.solver import fine_waveform

if TYPE_CHECKING:  # pragma: no cover
    from acoustic_outputs import Results
    from acoustic_outputs.recorder import RecordSettings
else:
    Results = Any
    RecordSettings = Any

PLANE_BYTES = 64e6
"""Default largest size of one revolved plane [bytes], which sets the (x, y) spacing."""

FOCAL_LEVEL = 1e-3
"""Default ``r_max`` covers, with half as much again to spare, the focal line where its intensity
is above this fraction of its maximum (-30 dB); lines with more than this fraction of their power
beyond ``r_max`` are not revolved."""


def _require() -> Any:
    try:
        import acoustic_outputs
    except ImportError as err:  # pragma: no cover - exercised without the extra
        raise ImportError("field parameters need acoustic-outputs: pip install pykzk[analysis]") from err
    return acoustic_outputs


def plane_spacing(result: Result, r_max: float, plane_bytes: float = PLANE_BYTES) -> float:
    """The (x, y) spacing of the revolved planes [cm]: the radial spacing, or coarser so that a
    plane of K harmonics on (2 r_max / dx + 1)^2 points, in single precision, fits ``plane_bytes``."""
    grid = result.grid
    nx = math.isqrt(int(plane_bytes / (8 * grid.harmonics)))
    n = max((nx - 1) // 2, 2)
    return max(grid.dr, r_max / n)


def field_results(
    result: Result,
    *,
    r_max: float | None = None,
    dx: float | None = None,
    settings: RecordSettings | None = None,
    plane_bytes: float = PLANE_BYTES,
) -> dict[str, Results]:
    """acoustic-outputs ``Results`` of the whole run, and of each layer of a layered run.

    Args:
        result: the run.
        r_max: radius of the revolved planes and of the lines through the axis [cm]; default, for
            each result, 1.5 times the radius within which the focal line's intensity is above
            ``FOCAL_LEVEL`` of its maximum. Power and plane extremes are over the whole grid
            (less the absorbing layer) whatever ``r_max``; radial lines whose beam extends beyond
            it (such as the source plane of a focused bowl) are not revolved, except those at and
            beside the focus, whose exact power (``iec.power.exact``) then counts only r <= r_max.
        dx: spacing of the revolved planes [cm]; default :func:`plane_spacing`.
        settings: what acoustic-outputs reports (``focal_quantity``, ``levels_db``, ...); default
            its own, with the simulation's hydrophone and planes in single precision.
        plane_bytes: largest size of one revolved plane, when ``dx`` is not given.

    Returns:
        ``{"total": ...}``, and ``"layer<i>"`` for each layer holding planes when there are several.
    """
    ao = _require()
    from acoustic_outputs.recorder import RecordSettings

    sim, grid = result.simulation, result.grid
    if not result.lines:
        raise ValueError("the run kept no radial lines: run it with this version of pykzk")
    edge = grid.radius - grid.pml
    if r_max is not None and not 0 < r_max <= edge * (1 + 1e-12):
        raise ValueError(f"r_max must be in (0, {edge:g}] cm, inside the absorbing layer")
    if settings is None:
        settings = RecordSettings(hydrophone_diameter=1e-3 * sim.hydrophone_diameter, plane_precision="single")
    nr = int(np.searchsorted(grid.r, edge * (1 + 1e-12), side="right"))  # the grid less the absorbing layer
    r = grid.r[:nr]
    edge = float(r[-1])
    f = sim.transducer.frequency
    kk = grid.harmonics
    layers = sim.layers
    which = result.layer
    c = np.array([layer.sound_speed for layer in layers])[which]
    rho = np.array([layer.density for layer in layers])[which]
    absorbed = np.array([100 * layer.absorption_fraction * layer.attenuation_spectrum(f, kk).real for layer in layers])
    focus = sim.transducer.focus
    common = {
        "r": 1e-2 * r,
        "frequency": f,
        "layout": "rz",
        "line_layout": "rk",
        "time_sign": -1,  # p = Re sum u_n exp(-i n omega t), in retarded time
        "z0": 0.0,
        "settings": settings,
        "focusing_depth": 1e-2 * focus if math.isfinite(focus) else 0.0,
    }

    def focal_value(u: np.ndarray) -> float:
        """The focal quantity on the axis, as acoustic-outputs finds it."""
        if settings.focal_quantity == "first_harmonic":
            return float(abs(u[0]))
        wave = fine_waveform(u)
        return float(wave.max() if settings.focal_quantity == "p_positive" else -wave.min())

    def beyond(line: np.ndarray, radius: float) -> float:
        """Fraction of the power of a line beyond ``radius``."""
        ring = (np.abs(line[:nr]) ** 2).sum(axis=1) * r
        total = float(ring.sum())
        return float(ring[r > radius].sum()) / total if total > 0 else 0.0

    def build(planes: np.ndarray) -> Results:
        a, b = int(planes[0]), int(planes[-1]) + 1
        radius = r_max
        focal_n = a + int(np.argmax([focal_value(u) for u in result.axial_spectrum[a:b]]))
        if radius is None:
            focal = result.lines.get(focal_n)
            radius = edge
            if focal is not None:
                i_line = (np.abs(focal[:nr]) ** 2).sum(axis=1)
                above = r[i_line >= FOCAL_LEVEL * i_line.max()]
                radius = min(edge, max(1.5 * float(above[-1]), 10 * grid.dr))
        spacing = plane_spacing(result, radius, plane_bytes) if dx is None else dx
        lines = {
            n - a: line[:nr]
            for n, line in result.lines.items()
            if a <= n < b and (abs(n - focal_n) <= 1 or beyond(line, radius) <= FOCAL_LEVEL)
        }
        return ao.from_axisymmetric_lines(
            result.axial_spectrum[a:b],
            z=1e-2 * grid.z[a:b],
            p_positive=result.p_positive[:nr, a:b],
            p_negative=result.p_negative[:nr, a:b],
            amplitude=result.amplitude[:nr, a:b],
            intensity=result.intensity[:nr, a:b],
            lines=lines,
            sound_speed=c[a:b],
            density=rho[a:b],
            alpha=absorbed[which[a:b]],
            heating=100 * result.power_density[0, a:b],  # W/m^3, with the losses at shocks
            dx=1e-2 * spacing,
            r_max=1e-2 * radius,
            **common,
        )

    out = {"total": build(np.arange(grid.nz))}
    present = [i for i in range(len(layers)) if np.any(which == i)]
    if len(present) > 1:
        for i in present:
            out[f"layer{i}"] = build(np.flatnonzero(which == i))
    return out


def save_field_metrics(result: Result, directory: str | Path, **kwargs: Any) -> dict[str, Path]:
    """Write the acoustic-outputs files (``metrics.json``, ``axial.txt``, ``planes.txt``,
    ``focal_plane.txt``, ``results.npz``) of :func:`field_results`, each in its own folder of
    ``directory`` (``total``, ``layer0``, ...), and return the folders."""
    out = {}
    for name, res in field_results(result, **kwargs).items():
        folder = Path(directory) / name
        res.save(folder)
        out[name] = folder
    return out
