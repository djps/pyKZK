"""Inputs of a simulation: the transducer, the layered medium, the grid and the outputs.

Units follow the FDA HITU Simulator (Soneson 2009, 2017) so that its manual applies
unchanged: lengths in **cm**, frequency in Hz, power in W, sound speed in m/s, density in
kg/m^3, attenuation in dB/m at 1 MHz, the hydrophone diameter in **mm**, heat capacity in
J/(kg K), thermal conductivity in W/(m K) and perfusion in kg/(m^3 s).

Three presets reproduce the scripts of the MATLAB reference:

* :meth:`Simulation.focused` -- ``WAKZK.m``: a 2 MHz, 200 W annular focused source
  through water, a 2 cm tissue layer and water again;
* :meth:`Simulation.planar` -- ``WAKZK_planar.m``: a 1 MHz, 10 W plane piston in water;
* :meth:`Simulation.gaussian` -- ``WAKZK_Gaussian.m``: a 1 MHz, 100 W focused Gaussian
  beam through water into tissue.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from pykzk._types import ComplexArray

SourceKind = Literal["piston", "gaussian"]
Splitting = Literal["lie", "strang"]

#: dB per neper
DB_PER_NEPER = 20.0 / math.log(10.0)


@dataclass(frozen=True, slots=True)
class Transducer:
    """An axisymmetric, single-element source.

    Attributes:
        frequency: drive frequency [Hz].
        inner_radius: radius of the central opening [cm] (0 for none).
        outer_radius: aperture radius [cm].
        focus: geometric focal length [cm]; ``math.inf`` for a plane piston.
        power: total acoustic power [W].
    """

    frequency: float = 2.0e6
    inner_radius: float = 1.0
    outer_radius: float = 3.0
    focus: float = 5.0
    power: float = 200.0

    def __post_init__(self) -> None:
        if self.frequency <= 0:
            raise ValueError("frequency must be positive")
        if not 0 <= self.inner_radius < self.outer_radius:
            raise ValueError("need 0 <= inner_radius < outer_radius")
        if self.focus <= self.outer_radius:
            raise ValueError("focus must exceed outer_radius (use math.inf for a plane piston)")
        if self.power < 0:
            raise ValueError("power must be >= 0")

    @property
    def planar(self) -> bool:
        """True for an unfocused (plane) piston."""
        return math.isinf(self.focus)

    @property
    def z_start(self) -> float:
        """Axial position of the equivalent source: the plane of the rim of the cap [cm]."""
        if self.planar:
            return 0.0
        return self.focus - math.sqrt(self.focus**2 - self.outer_radius**2)

    def equivalent_radius(self, radius: float) -> float:
        """Radius on the plane ``z_start`` of the ray from the cap at ``radius`` to the focus [cm]."""
        if self.planar or radius == 0:
            return radius
        return radius * (self.focus - self.z_start) / math.sqrt(self.focus**2 - radius**2)


@dataclass(frozen=True, slots=True)
class Layer:
    """A homogeneous layer of tissue or fluid, from ``z`` up to the start of the next layer.

    Attributes:
        z: axial position where the layer starts [cm].
        sound_speed: small-signal sound speed [m/s].
        density: mass density [kg/m^3].
        attenuation: attenuation at 1 MHz [dB/m].
        absorption_fraction: fraction of the attenuation due to absorption (heats the tissue).
        exponent: exponent eta of the power law alpha(f) = alpha_1MHz f^eta (f in MHz).
        nonlinearity: coefficient of nonlinearity beta = 1 + B/(2A).
        heat_capacity: specific heat [J/(kg K)].
        thermal_conductivity: [W/(m K)].
        perfusion: blood perfusion rate [kg/(m^3 s)].
    """

    z: float = 0.0
    sound_speed: float = 1482.0
    density: float = 1000.0
    attenuation: float = 0.217
    absorption_fraction: float = 0.0
    exponent: float = 2.0
    nonlinearity: float = 3.5
    heat_capacity: float = 4180.0
    thermal_conductivity: float = 0.6
    perfusion: float = 0.0

    def __post_init__(self) -> None:
        if self.sound_speed <= 0 or self.density <= 0:
            raise ValueError("sound speed and density must be positive")
        if self.attenuation < 0 or self.nonlinearity < 0:
            raise ValueError("attenuation and nonlinearity must be >= 0")
        if not 0 <= self.absorption_fraction <= 1:
            raise ValueError("absorption_fraction must be in [0, 1]")
        if not 0 < self.exponent <= 2:
            raise ValueError("the attenuation exponent must be in (0, 2]")
        if self.heat_capacity <= 0 or self.thermal_conductivity < 0 or self.perfusion < 0:
            raise ValueError("heat capacity must be positive; conductivity and perfusion >= 0")

    @classmethod
    def water(cls, z: float = 0.0) -> Layer:
        """Water, as in the reference scripts."""
        return cls(z=z)

    @classmethod
    def tissue(cls, z: float = 0.0) -> Layer:
        """Soft tissue (liver-like), as in the reference scripts."""
        return cls(
            z=z,
            sound_speed=1629.0,
            attenuation=58.0,
            absorption_fraction=0.9,
            exponent=1.0,
            nonlinearity=4.5,
            perfusion=20.0,
        )

    @property
    def impedance(self) -> float:
        """Characteristic acoustic impedance rho c [Pa s/m]."""
        return self.density * self.sound_speed

    def wavenumber(self, frequency: float) -> float:
        """Wavenumber of the fundamental [1/cm]."""
        return 2.0 * math.pi * frequency / (100.0 * self.sound_speed)

    def attenuation_spectrum(self, frequency: float, harmonics: int) -> ComplexArray:
        """Complex attenuation of each harmonic [Np/cm], with its Kramers-Kronig dispersion.

        The real part is the power law alpha_1MHz f^eta; the imaginary part is the dispersion
        relative to the fundamental (Szabo's time-causal model), with the logarithmic form
        for eta = 1.
        """
        v = frequency * np.arange(1, harmonics + 1) / 1e6
        alpha = self.attenuation / DB_PER_NEPER / 100.0
        if self.exponent == 1:
            return alpha * v * (1.0 + 2.0j * np.log(v) / np.pi)
        eta = self.exponent
        return alpha * (v**eta - 1j * math.tan(math.pi * eta / 2.0) * (v**eta - v))


@dataclass(frozen=True, slots=True)
class GridSettings:
    """Discretisation of the axisymmetric domain.

    Attributes:
        z_max: end of the domain on the axis [cm].
        harmonics: number of harmonics K kept (a power of 2 makes the FFTs fastest; 1 is linear).
        ppw_r: radial points per wavelength (scaled by ``harmonics**harmonic_scaling``).
        ppw_z: axial points per wavelength.
        pad: the physical domain is (1 + pad) times the radius of the equivalent source.
        width: radius of the physical domain [cm]; overrides ``pad`` when given.
        pml_wavelengths: thickness of the perfectly matched layer, in wavelengths.
        harmonic_scaling: exponent of the harmonic count in the radial resolution.
    """

    z_max: float = 7.0
    harmonics: int = 128
    ppw_r: float = 15.0
    ppw_z: float = 10.0
    pad: float = 0.05
    width: float | None = None
    pml_wavelengths: float = 2.0
    harmonic_scaling: float = 0.35

    def __post_init__(self) -> None:
        if self.harmonics < 1:
            raise ValueError("need at least one harmonic")
        if self.ppw_r <= 0 or self.ppw_z <= 0 or self.pml_wavelengths <= 0:
            raise ValueError("resolutions and PML thickness must be positive")
        if self.pad < 0 or (self.width is not None and self.width <= 0):
            raise ValueError("pad must be >= 0 and width positive")


@dataclass(frozen=True, slots=True)
class Simulation:
    """Everything that defines a run.

    Attributes:
        transducer: the source.
        layers: the layered medium, sorted by ``z``; the first layer holds the source.
        grid: the discretisation.
        source: ``"piston"`` (uniform focused cap or plane piston, with its low-pass filter) or
            ``"gaussian"`` (a Gaussian of 1/e radius ``outer_radius``, phased to focus at ``focus``).
        hydrophone_diameter: element diameter for spatial averaging [mm]; 0 for none.
        z_output: axial positions [cm] where radial profiles and waveforms are kept.
        pade_order: 1 for the (1,1) Pade approximant of the wide-angle operator, 2 for (1,2).
        recorded_harmonics: number of harmonics kept on the axis and in the radial profiles.
        nonlinear_order: 1 for the first-order upwind scheme of the nonlinear step (as the
            reference), 2 for the second-order MUSCL scheme (:mod:`pykzk.nonlinear`).
        splitting: how a step combines the nonlinear step N with the linear step L (attenuation
            and diffraction): ``"lie"``, L(dz) N(dz), as the reference, or ``"strang"``,
            L(dz/2) N(dz) L(dz/2).
    """

    transducer: Transducer = field(default_factory=Transducer)
    layers: tuple[Layer, ...] = (Layer.water(0.0), Layer.tissue(4.0), Layer.water(6.0))
    grid: GridSettings = field(default_factory=GridSettings)
    source: SourceKind = "piston"
    hydrophone_diameter: float = 0.2
    z_output: tuple[float, ...] = (4.65, 4.95, 5.25)
    pade_order: Literal[1, 2] = 1
    recorded_harmonics: int = 5
    splitting: Splitting = "strang"
    nonlinear_order: Literal[1, 2] = 1

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("need at least one layer")
        z = [layer.z for layer in self.layers]
        if any(b <= a for a, b in itertools.pairwise(z)):
            raise ValueError("layers must be sorted by strictly increasing z")
        if self.source not in ("piston", "gaussian"):
            raise ValueError(f"source must be 'piston' or 'gaussian', not {self.source!r}")
        if self.hydrophone_diameter < 0:
            raise ValueError("hydrophone_diameter must be >= 0")
        if self.pade_order not in (1, 2):
            raise ValueError("pade_order must be 1 or 2")
        if self.nonlinear_order not in (1, 2):
            raise ValueError("nonlinear_order must be 1 or 2")
        if self.splitting not in ("lie", "strang"):
            raise ValueError(f"splitting must be 'lie' or 'strang', not {self.splitting!r}")
        if self.recorded_harmonics < 1:
            raise ValueError("recorded_harmonics must be >= 1")
        if self.grid.z_max <= self.z_start:
            raise ValueError("z_max must lie beyond the equivalent source")

    @property
    def z_start(self) -> float:
        """Axial position of the source plane [cm]."""
        return 0.0 if self.source == "gaussian" else self.transducer.z_start

    def with_(self, **changes: object) -> Simulation:
        """A copy with some fields replaced (``grid`` fields may be given by name too)."""
        grid_fields = set(GridSettings.__dataclass_fields__)
        grid_changes = {k: changes.pop(k) for k in list(changes) if k in grid_fields}
        sim = replace(self, **changes)  # type: ignore[arg-type]
        if grid_changes:
            sim = replace(sim, grid=replace(sim.grid, **grid_changes))  # type: ignore[arg-type]
        return sim

    @classmethod
    def focused(cls) -> Simulation:
        """``WAKZK.m``: annular focused source through water, tissue (4-6 cm) and water."""
        return cls()

    @classmethod
    def planar(cls) -> Simulation:
        """``WAKZK_planar.m``: a linear, 1 MHz plane piston of 1 cm radius in water."""
        return cls(
            transducer=Transducer(frequency=1.0e6, inner_radius=0.0, outer_radius=1.0, focus=math.inf, power=10.0),
            layers=(Layer.water(0.0),),
            grid=GridSettings(z_max=10.0, harmonics=1, pad=0.5, pml_wavelengths=20.0),
            hydrophone_diameter=0.0,
            z_output=(0.0, 6.5),
        )

    @classmethod
    def gaussian(cls) -> Simulation:
        """``WAKZK_Gaussian.m``: a focused Gaussian beam through water into tissue at 3 cm."""
        return cls(
            transducer=Transducer(frequency=1.0e6, inner_radius=0.0, outer_radius=1.0, focus=5.0, power=100.0),
            layers=(Layer.water(0.0), Layer.tissue(3.0)),
            grid=GridSettings(harmonics=64, width=3.0),
            source="gaussian",
            hydrophone_diameter=0.0,
            z_output=(0.0, 5.0),
        )
