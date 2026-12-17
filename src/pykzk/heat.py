"""Heating and thermal dose: the Pennes bioheat equation (``BHT.m``, ``BuildBHTperipherals.m``).

The temperature rise T above the equilibrium temperature obeys

    dT/dt = d (d^2T/dr^2 + (1/r) dT/dr + d^2T/dz^2) - (w / rho) T + Q / (rho Cp),

with the diffusivity d = kappa / (rho Cp), the perfusion w and the absorbed power density Q
of the propagation run, switched on for the heating time and off for the cooling time. The
equation is discretised by second-order finite differences on a grid coarser than that of
the propagation, with T = 0 on the far boundaries, and integrated by Crank-Nicolson.

The thermal dose is accrued as cumulative equivalent minutes at 43 C (Sapareto and Dewey
1984), CEM43 = sum dt R^(43 - T) / 60, with R = 0.5 at or above 43 C and 0.25 below it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from pykzk._types import RealArray
from pykzk.results import Result


@dataclass(eq=False)
class BioheatResult:
    """Temperatures and thermal dose of a heating run.

    Attributes:
        r, z: nodes of the heating grid [cm].
        t: times [s].
        peak_temperature: spatial maximum of the temperature at each time [C].
        max_temperature: maximum over time of the temperature at each node [C], shape (nr, nz).
        temperature: the temperature at the end [C], shape (nr, nz).
        dose: thermal dose [CEM43 minutes], shape (nr, nz).
        equilibrium: equilibrium (body) temperature [C].
    """

    r: RealArray
    z: RealArray
    t: RealArray
    peak_temperature: RealArray
    max_temperature: RealArray
    temperature: RealArray
    dose: RealArray
    equilibrium: float

    def lesion_volume(self, threshold: float = 240.0) -> float:
        """Volume where the dose reaches ``threshold`` CEM43 minutes [cm^3]."""
        dr, dz = self.r[1] - self.r[0], self.z[1] - self.z[0]
        ring = 2.0 * math.pi * self.r * dr
        ring[0] = math.pi * (dr / 2.0) ** 2  # the axis node holds a disc of radius dr/2
        return float(np.sum(ring[:, None] * dz * (self.dose >= threshold)))


def radial_operator(r: RealArray) -> sp.csr_matrix:
    """d^2/dr^2 + (1/r) d/dr by central differences; on the axis 4 (T_1 - T_0)/dr^2; T = 0 beyond."""
    n = r.size
    dr = float(r[1] - r[0])
    upper = np.empty(n - 1)
    lower = np.empty(n - 1)
    upper[0] = 4.0 / dr**2
    upper[1:] = (1.0 / dr + 0.5 / r[1:-1]) / dr
    lower[:] = (1.0 / dr - 0.5 / r[1:]) / dr
    diag = np.full(n, -2.0 / dr**2)
    diag[0] = -4.0 / dr**2
    return sp.diags([lower, diag, upper], [-1, 0, 1], format="csr")


def axial_operator(n: int, dz: float) -> sp.csr_matrix:
    """d^2/dz^2 by central differences, T = 0 beyond both ends."""
    ones = np.ones(n)
    return sp.diags([ones[1:], -2.0 * ones, ones[1:]], [-1, 0, 1], format="csr") / dz**2


def cem43(temperature: RealArray, dt: float) -> RealArray:
    """Dose [CEM43 minutes] accrued over ``dt`` seconds at ``temperature`` [C]."""
    temperature = np.minimum(temperature, 1000.0)  # beyond this the dose is meaningless and overflows
    rate = np.where(temperature >= 43.0, 0.5, 0.25)
    return np.asarray(dt * rate ** (43.0 - temperature) / 60.0)


def bioheat(
    result: Result,
    *,
    heating_time: float = 2.0,
    cooling_time: float = 3.0,
    duty_cycle: float = 1.0,
    equilibrium: float = 37.0,
    max_dt: float = 0.01,
    r_skip: int = 2,
    z_skip: int = 3,
) -> BioheatResult:
    """Heat the medium with the absorbed power of a propagation run.

    Args:
        result: the propagation run.
        heating_time: duration of the sonication [s].
        cooling_time: duration of the cooling that follows [s].
        duty_cycle: fraction of the sonication for which the source is on, in (0, 1]. The pulses are
            taken to be short compared with the thermal time scales, so the heating is the absorbed
            power of the run times the duty cycle. The pulse itself keeps the run's power, so its
            nonlinear propagation is unchanged: this is not the same as lowering the power.
        equilibrium: body temperature [C].
        max_dt: largest time step [s] (also at most ``heating_time / 100``).
        r_skip, z_skip: the heating grid takes every ``r_skip``-th radial and ``z_skip``-th axial node.
    """
    if heating_time < 0 or cooling_time < 0 or heating_time + cooling_time <= 0:
        raise ValueError("heating and cooling times must be >= 0, with a positive total")
    if not 0.0 < duty_cycle <= 1.0:
        raise ValueError(f"duty cycle must be in (0, 1], not {duty_cycle}")
    layers = result.simulation.layers
    r = result.r[::r_skip]
    z = result.z[::z_skip]
    q = result.power_density[::r_skip, ::z_skip]
    layer = result.layer[::z_skip]
    nr, nz = r.size, z.size
    dz = float(z[1] - z[0])

    diffusivity = np.array([1e4 * lay.thermal_conductivity / lay.heat_capacity / lay.density for lay in layers])
    perfusion = np.array([lay.perfusion / lay.density for lay in layers])
    coefficient = np.array([1e2 / lay.heat_capacity / lay.density for lay in layers])

    # unknowns ordered (r, z) in C order: index j * nz + n
    laplacian = sp.kron(radial_operator(r), sp.identity(nz)) + sp.kron(sp.identity(nr), axial_operator(nz, dz))
    d = np.tile(diffusivity[layer], nr)
    v = np.tile(perfusion[layer], nr)
    heating = (duty_cycle * coefficient[layer][None, :] * q).ravel()
    operator = sp.diags(d) @ laplacian - sp.diags(v)

    duration = heating_time + cooling_time
    dt0 = min(max_dt, heating_time / 100.0) if heating_time > 0 else max_dt
    steps = math.ceil(duration / dt0)
    t = np.linspace(0.0, duration, steps)
    dt = float(t[1] - t[0])
    eye = sp.identity(nr * nz, format="csc")
    implicit = splu((eye - 0.5 * dt * operator).tocsc())
    explicit = (eye + 0.5 * dt * operator).tocsr()

    temp = np.zeros(nr * nz)
    temp_max = np.zeros(nr * nz)
    dose = np.zeros(nr * nz)
    peak = np.zeros(steps)
    for m in range(steps - 1):
        rhs = explicit @ temp
        if t[m] < heating_time:
            rhs += dt * heating
        temp = implicit.solve(rhs)
        peak[m + 1] = temp.max()
        np.maximum(temp_max, temp, out=temp_max)
        dose += cem43(temp + equilibrium, dt)

    shape = (nr, nz)
    return BioheatResult(
        r=r,
        z=z,
        t=t,
        peak_temperature=peak + equilibrium,
        max_temperature=temp_max.reshape(shape) + equilibrium,
        temperature=temp.reshape(shape) + equilibrium,
        dose=dose.reshape(shape),
        equilibrium=equilibrium,
    )
