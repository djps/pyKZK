"""Figures of a run, as drawn by the reference (requires matplotlib: ``pip install pykzk[plot]``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from pykzk.heat import BioheatResult
from pykzk.results import Result

#: a ``matplotlib.figure.Figure`` (matplotlib is an optional dependency, imported when plotting)
Figure = Any


def _pyplot():  # noqa: ANN202 - matplotlib is optional
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError("plotting needs matplotlib: pip install 'pykzk[plot]'") from err
    return plt


def _mirror(r: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reflect an (r, z) field about the axis."""
    return np.concatenate((-r[:0:-1], r)), np.concatenate((field[:0:-1], field))


def axial(result: Result) -> Figure:
    """Harmonic amplitudes and intensity on the axis."""
    plt = _pyplot()
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
    for n in range(result.axial_harmonics.shape[1]):
        top.plot(result.z, np.abs(result.axial_harmonics[:, n]) / 1e6, lw=2, label=f"{n + 1}")
    top.set_ylabel("|p| (MPa)")
    top.legend(title="harmonic", fontsize="small")
    top.grid(True)
    bottom.plot(result.z, result.intensity[0] / 1e4, lw=2)
    bottom.set_xlabel("z (cm)")
    bottom.set_ylabel("I (W/cm$^2$)")
    bottom.grid(True)
    return fig


def peaks(result: Result) -> Figure:
    """Peak compressional and rarefactional pressure on the axis."""
    plt = _pyplot()
    fig, ax = plt.subplots()
    ax.plot(result.z, result.p_c / 1e6, lw=2, label="$p_c$")
    ax.plot(result.z, result.p_r / 1e6, lw=2, label="$p_r$")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("p (MPa)")
    ax.legend()
    ax.grid(True)
    return fig


def waveforms(result: Result) -> Figure:
    """One period on the axis at each output plane."""
    plt = _pyplot()
    fig, ax = plt.subplots()
    for plane in result.planes:
        ax.plot(result.t, plane.waveform / 1e6, lw=2, label=f"z = {plane.z_requested:g} cm")
    ax.set_xlabel("t (us)")
    ax.set_ylabel("p (MPa)")
    ax.legend()
    ax.grid(True)
    return fig


def radial(result: Result) -> list[Figure]:
    """Harmonic amplitudes and intensity across each output plane."""
    plt = _pyplot()
    figures = []
    for plane in result.planes:
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
        r = result.r[: plane.harmonics.shape[0]]
        top.plot(r, plane.harmonics / 1e6, lw=2)
        top.set_ylabel("|p| (MPa)")
        top.set_title(f"z = {plane.z_requested:g} cm")
        top.grid(True)
        bottom.plot(result.r, plane.intensity / 1e4, lw=2)
        bottom.set_xlabel("r (cm)")
        bottom.set_ylabel("I (W/cm$^2$)")
        bottom.grid(True)
        figures.append(fig)
    return figures


def field(result: Result) -> Figure:
    """Intensity in the (z, r) plane, raised to the power 0.2 to show the weak parts of the beam."""
    plt = _pyplot()
    fig, ax = plt.subplots()
    r, intensity = _mirror(result.r, result.intensity)
    ax.pcolormesh(result.z, r, intensity**0.2, shading="auto")
    for plane in result.planes:
        ax.axvline(plane.z, color="red")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("r (cm)")
    return fig


def heating(bio: BioheatResult, safety: float = 80.0, efficacy: float = 240.0) -> list[Figure]:
    """Peak temperature over time, maximum temperature and thermal-dose contours."""
    plt = _pyplot()
    fig1, ax = plt.subplots()
    ax.plot(bio.t, bio.peak_temperature, lw=2)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("peak temperature (C)")
    ax.grid(True)

    r, tmax = _mirror(bio.r, bio.max_temperature)
    fig2, ax = plt.subplots()
    mesh = ax.pcolormesh(bio.z, r, tmax, shading="auto")
    fig2.colorbar(mesh, ax=ax, label="C")
    ax.set_title("maximum temperature")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("r (cm)")

    _, dose = _mirror(bio.r, bio.dose)
    fig3, ax = plt.subplots()
    if np.nanmax(dose) >= safety:
        contours = ax.contour(bio.z, r, dose, levels=[safety, efficacy], linewidths=2)
        ax.clabel(contours)
    ax.set_title("thermal dose (CEM43 min)")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("r (cm)")
    ax.grid(True)
    return [fig1, fig2, fig3]


def all_figures(result: Result, bio: BioheatResult | None = None) -> dict[str, Figure]:
    """Every figure of the reference, by name."""
    figures = {"axial": axial(result), "field": field(result)}
    if result.grid.harmonics > 1:
        figures["peaks"] = peaks(result)
        if result.planes:
            figures["waveforms"] = waveforms(result)
    for i, fig in enumerate(radial(result)):
        figures[f"radial_{i}"] = fig
    if bio is not None:
        for name, fig in zip(("peak_temperature", "max_temperature", "dose"), heating(bio), strict=True):
            figures[name] = fig
    return figures
