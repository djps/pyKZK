"""Results of a propagation run."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pykzk._types import ComplexArray, RealArray
from pykzk.config import Simulation
from pykzk.grid import Grid


@dataclass(eq=False)
class PlaneOutput:
    """Radial profiles at one of the requested axial positions (``SpecOut`` in the reference).

    Attributes:
        z_requested: the position asked for in ``Simulation.z_output`` [cm].
        index: index of the plane, the first with ``z > z_requested``.
        z: position of that plane [cm].
        harmonics: |p_n| [Pa] of the recorded harmonics, shape (nr', R), hydrophone-averaged
            (nr' radial nodes) when a hydrophone is set.
        p_c, p_r: peak compressional and rarefactional pressure [Pa], shape (nr',).
        waveform: one period on the axis [Pa], shape (2K,).
        intensity: intensity [W/m^2] on every radial node.
    """

    z_requested: float
    index: int
    z: float
    harmonics: RealArray
    p_c: RealArray
    p_r: RealArray
    waveform: RealArray
    intensity: RealArray


@dataclass(eq=False)
class Result:
    """Fields of a run on the grid (nr radial nodes, nz planes, K harmonics, R recorded).

    Attributes:
        simulation: the inputs.
        grid: the grid.
        t: sampling times of one period [us], shape (2K,).
        axial_harmonics: complex harmonics on the axis [Pa], shape (nz, R) (hydrophone-averaged
            when a hydrophone is set).
        p_c, p_r: peak compressional and rarefactional pressure on the axis [Pa], shape (nz,)
            (hydrophone-averaged when a hydrophone is set).
        p_positive, p_negative: peak pressures at every node [Pa], shape (nr, nz).
        intensity: time-averaged intensity [W/m^2], shape (nr, nz).
        power_density: absorbed power density Q [W/(m^2 cm)], shape (nr, nz) (times 100 is W/m^3):
            the absorbed fraction of the attenuation of every harmonic, plus the losses at shocks.
        waveforms: one period on the axis at each plane [Pa], shape (nz, 2K).
        layer: index of the layer of each plane, shape (nz,).
        axial_spectrum: every harmonic on the axis [Pa], shape (nz, K), not hydrophone-averaged.
        amplitude: |p_1| at every node [Pa], shape (nr, nz).
        lines: every harmonic on whole radial lines [Pa], each (nr, K), by plane index: the first
            and last plane of each layer, the plane 0.3 cm beyond the source plane, and the
            planes at and either side of the maximum of p+ on the axis in each layer. With the
            axis and the maps above, they are what :mod:`pykzk.analysis` needs.
        planes: radial profiles at the requested positions.
        elapsed: wall-clock time of the run [s].
    """

    simulation: Simulation
    grid: Grid
    t: RealArray
    axial_harmonics: ComplexArray
    p_c: RealArray
    p_r: RealArray
    p_positive: RealArray
    p_negative: RealArray
    intensity: RealArray
    power_density: RealArray
    waveforms: RealArray
    layer: np.ndarray
    axial_spectrum: ComplexArray
    amplitude: RealArray
    lines: dict[int, ComplexArray] = field(default_factory=dict)
    planes: list[PlaneOutput] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def r(self) -> RealArray:
        """Radial nodes [cm]."""
        return self.grid.r

    @property
    def z(self) -> RealArray:
        """Axial nodes [cm]."""
        return self.grid.z

    def heating_rate(self) -> RealArray:
        """Initial rate of temperature rise Q / (rho Cp) [K/s], shape (nr, nz)."""
        rho_cp = np.array([lay.density * lay.heat_capacity for lay in self.simulation.layers])[self.layer]
        return 100.0 * self.power_density / rho_cp[None, :]

    def summary(self) -> dict[str, float]:
        """Peak values on the axis and where they occur."""
        i_pc = int(np.argmax(self.p_c))
        i_pr = int(np.argmin(self.p_r))
        i_int = int(np.argmax(self.intensity[0]))
        return {
            "z_max_p_c_cm": float(self.z[i_pc]),
            "max_p_c_MPa": float(self.p_c[i_pc] / 1e6),
            "z_min_p_r_cm": float(self.z[i_pr]),
            "min_p_r_MPa": float(self.p_r[i_pr] / 1e6),
            "z_max_intensity_cm": float(self.z[i_int]),
            "max_intensity_W_cm2": float(self.intensity[0, i_int] / 1e4),
            "max_heating_rate_K_s": float(self.heating_rate().max()),
            "elapsed_s": float(self.elapsed),
        }

    def save(self, path: str | Path) -> Path:
        """Write the arrays to a compressed ``.npz`` file and return its path."""
        path = Path(path)
        arrays: dict[str, np.ndarray] = {
            "r": self.r,
            "z": self.z,
            "t": self.t,
            "axial_harmonics": self.axial_harmonics,
            "p_c": self.p_c,
            "p_r": self.p_r,
            "p_positive": self.p_positive,
            "p_negative": self.p_negative,
            "intensity": self.intensity,
            "power_density": self.power_density,
            "waveforms": self.waveforms,
            "layer": self.layer,
            "axial_spectrum": self.axial_spectrum,
            "amplitude": self.amplitude,
        }
        for n, line in self.lines.items():
            arrays[f"line{n}"] = line
        for i, plane in enumerate(self.planes):
            for name in ("harmonics", "p_c", "p_r", "waveform", "intensity"):
                arrays[f"plane{i}_{name}"] = getattr(plane, name)
            arrays[f"plane{i}_z"] = np.array(plane.z)
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
        return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")
