"""The axisymmetric computational grid (r, z), sized from the source and the wavelength."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pykzk._types import RealArray
from pykzk.config import Simulation


@dataclass(frozen=True, slots=True, eq=False)
class Grid:
    """Uniform nodes in r (from the axis into the PML) and in z (from the source plane).

    Attributes:
        r: radial nodes [cm], ``r[0] = 0``, the last ``pml`` cm are the absorbing layer.
        z: axial nodes [cm], ``z[0]`` the source plane.
        harmonics: number of harmonics K.
        pml: thickness of the perfectly matched layer [cm].
        source_radius: outer radius of the equivalent source a2' [cm].
    """

    r: RealArray
    z: RealArray
    harmonics: int
    pml: float
    source_radius: float

    @property
    def nr(self) -> int:
        """Number of radial nodes (JJ in the reference)."""
        return int(self.r.size)

    @property
    def nz(self) -> int:
        """Number of axial nodes (NN in the reference)."""
        return int(self.z.size)

    @property
    def dr(self) -> float:
        """Radial step [cm]."""
        return float(self.r[1] - self.r[0])

    @property
    def dz(self) -> float:
        """Axial step [cm]."""
        return float(self.z[1] - self.z[0])

    @property
    def radius(self) -> float:
        """Outer radius of the computational domain, PML included [cm]."""
        return float(self.r[-1])

    @classmethod
    def build(cls, sim: Simulation) -> Grid:
        """The grid of ``WAKZK.m``, from the wavelength of the fundamental in the first layer."""
        tx, gs = sim.transducer, sim.grid
        z_start = sim.z_start
        a2p = tx.equivalent_radius(tx.outer_radius) if sim.source == "piston" else tx.outer_radius
        width = gs.width if gs.width is not None else (1.0 + gs.pad) * a2p
        wavelength = 2.0 * math.pi / sim.layers[0].wavenumber(tx.frequency)
        pml = gs.pml_wavelengths * wavelength
        radius = width + pml
        nr = math.ceil(gs.ppw_r * gs.harmonics**gs.harmonic_scaling * radius / wavelength)
        nz = math.ceil(gs.ppw_z * (gs.z_max - z_start) / wavelength)
        return cls(
            r=np.linspace(0.0, radius, nr),
            z=np.linspace(z_start, gs.z_max, nz),
            harmonics=gs.harmonics,
            pml=pml,
            source_radius=a2p,
        )
