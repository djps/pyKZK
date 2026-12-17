"""March the harmonics from the source plane along z (``WAKZK.m``).

Each step of length dz applies, in order, the nonlinear step (:mod:`pykzk.nonlinear`), the
attenuation and dispersion of each harmonic, exp(-alpha_n dz), and diffraction by the
wide-angle (Pade) parabolic equation (:mod:`pykzk.operators`). With ``Simulation.splitting``
``"strang"``, the linear part (attenuation and diffraction, which commute) is split in two
halves of dz / 2 on either side of the nonlinear step. At the interface between two
layers the pressure is multiplied by the normal-incidence transmission coefficient
2 Z2 / (Z1 + Z2).
"""

from __future__ import annotations

import logging
import math
import time
import warnings

import numpy as np

from pykzk._types import ComplexArray, RealArray
from pykzk.config import Layer, Simulation
from pykzk.grid import Grid
from pykzk.hydrophone import average, averaged_count, axial_weights, radial_weights
from pykzk.nonlinear import burgers_step, peak_pressures, to_time_domain
from pykzk.operators import DiffractionStep, transverse_laplacian
from pykzk.results import PlaneOutput, Result
from pykzk.source import equivalent_source

log = logging.getLogger(__name__)

FACE_DISTANCE = 0.3
"""Distance of the face plane beyond the source plane [cm] (IEC 61689, as acoustic-outputs)."""

AXIS_OVERSAMPLING = 64
"""Samples per period of :func:`axis_peak`, as a multiple of the run's 2K."""


def fine_waveform(u: ComplexArray) -> RealArray:
    """One period of the waveform of the harmonics ``u`` (K,) at one point [Pa], with
    ``AXIS_OVERSAMPLING`` times as many samples as the run's waveforms.

    A shocked waveform's band-limited series rings beside the shock, and its crests fall between
    the run's 2K samples. These samples miss a crest by at most about (pi / (2 x 64))^2 / 2, 3e-4
    of the peak, so the maximum on the axis falls on the plane acoustic-outputs finds (by Newton
    steps on the series), or next to it.
    """
    k = u.size
    n = 2 * k * AXIS_OVERSAMPLING
    spectrum = np.zeros(n // 2 + 1, dtype=complex)
    spectrum[1 : k + 1] = np.conj(u) * (n / 2)  # p = Re sum u_n exp(-i n omega t)
    return np.fft.irfft(spectrum, n)


class LineKeeper:
    """Keep every harmonic on the radial lines that the field parameters need.

    These are the lines on the planes ``fixed`` and, in each layer, on the plane of the maximum of
    p+ on the axis and the planes either side of it (so that a focus found by a finer peak
    search, as in acoustic-outputs, still has its line).
    """

    def __init__(self, fixed: set[int]) -> None:
        self.lines: dict[int, ComplexArray] = {}
        self._fixed = fixed
        self._layer = -1
        self._best = -math.inf
        self._prev: tuple[int, ComplexArray] | None = None
        self._focus: dict[int, ComplexArray] = {}
        self._after = False

    def add(self, n: int, layer: int, p: ComplexArray, value: float) -> None:
        """Offer the plane ``n`` of ``layer``, with harmonics ``p`` and p+ on the axis ``value``."""
        if layer != self._layer:
            self._flush()
            self._layer, self._best, self._after = layer, -math.inf, False
        if n in self._fixed:
            self.lines[n] = p.copy()
        if self._after:
            self._focus[n] = p.copy()
            self._after = False
        if value > self._best:
            self._best = value
            self._focus = {} if self._prev is None else {self._prev[0]: self._prev[1].copy()}
            self._focus[n] = p.copy()
            self._after = True
        self._prev = (n, p)  # the solver makes a new array on every step

    def _flush(self) -> None:
        self.lines.update(self._focus)
        self._focus = {}

    def finish(self) -> dict[int, ComplexArray]:
        """The lines kept, by plane index."""
        self._flush()
        return dict(sorted(self.lines.items()))


def layer_starts(sim: Simulation, grid: Grid) -> list[int]:
    """Index of the first plane of each layer, then ``nz - 1``: layer i is marched over
    planes ``starts[i] .. starts[i + 1]``."""
    dz = grid.dz
    starts = [0]
    for layer in sim.layers[1:]:
        n = math.ceil((layer.z - grid.z[0]) / dz - 1e-9)
        starts.append(min(max(n, 0), grid.nz - 1))
    starts.append(grid.nz - 1)
    return starts


def output_indices(sim: Simulation, grid: Grid) -> list[tuple[float, int]]:
    """For each requested z, the index of the first plane beyond it."""
    out = []
    for z_out in sim.z_output:
        n = int(np.searchsorted(grid.z, z_out, side="right"))
        if 1 <= n < grid.nz:
            out.append((float(z_out), n))
        else:
            warnings.warn(f"z_output {z_out} cm lies outside the domain and is ignored", stacklevel=3)
    return out


def solve(sim: Simulation | None = None, *, source: ComplexArray | None = None) -> Result:
    """Run the propagation.

    Args:
        sim: the inputs (default :meth:`Simulation.focused`).
        source: optional first harmonic on the source plane [Pa], on ``Grid.build(sim).r``, in
            place of the transducer's equivalent source.
    """
    sim = sim if sim is not None else Simulation.focused()
    tic = time.perf_counter()
    grid = Grid.build(sim)
    nr, nz, kk = grid.nr, grid.nz, grid.harmonics
    nrec = min(sim.recorded_harmonics, kk)
    f = sim.transducer.frequency
    dz = grid.dz
    dt = 1.0 / f / (2 * kk)  # 2K samples over one period
    log.info(
        "wavelength %.3f mm, %d x %d nodes, dz %.3f mm, dr %.3f mm",
        10 * 2 * math.pi / sim.layers[0].wavenumber(f),
        nr,
        nz,
        10 * dz,
        10 * grid.dr,
    )

    q = np.zeros((nr, kk), dtype=complex)
    if source is None:
        q[:, 0] = equivalent_source(sim, grid.r)
    else:
        if source.shape != (nr,):
            raise ValueError(f"source must have shape ({nr},), the radial grid of this simulation")
        q[:, 0] = source

    hydrophone_radius = 0.1 * sim.hydrophone_diameter / 2.0
    if hydrophone_radius > 0:
        w_axis = axial_weights(grid.r, hydrophone_radius)
        n_avg = averaged_count(grid.r, hydrophone_radius)
    w_radial: np.ndarray | None = None

    res = Result(
        simulation=sim,
        grid=grid,
        t=1e6 * np.arange(2 * kk) * dt,
        axial_harmonics=np.zeros((nz, nrec), dtype=complex),
        p_c=np.zeros(nz),
        p_r=np.zeros(nz),
        p_positive=np.zeros((nr, nz)),
        p_negative=np.zeros((nr, nz)),
        intensity=np.zeros((nr, nz)),
        power_density=np.zeros((nr, nz)),
        waveforms=np.zeros((nz, 2 * kk)),
        layer=np.zeros(nz, dtype=int),
        axial_spectrum=np.zeros((nz, kk), dtype=complex),
        amplitude=np.zeros((nr, nz)),
    )
    outputs = dict((n, z) for z, n in output_indices(sim, grid))
    alphas = [layer.attenuation_spectrum(f, kk) for layer in sim.layers]
    starts = layer_starts(sim, grid)
    fixed = {0, int(np.argmin(np.abs(grid.z - (grid.z[0] + FACE_DISTANCE))))}
    for ii in range(len(sim.layers)):
        first, last = starts[ii] + int(ii > 0), starts[ii + 1]
        if first <= last:
            fixed |= {first, last}
    keeper = LineKeeper(fixed)

    def record(n: int, p: ComplexArray, ii: int, i_td: np.ndarray) -> None:
        nonlocal w_radial
        layer: Layer = sim.layers[ii]
        power = np.abs(p) ** 2
        res.layer[n] = ii
        res.intensity[:, n] = power.sum(axis=1) / 2.0 / layer.impedance
        absorbed = power @ (layer.absorption_fraction * alphas[ii].real)
        res.power_density[:, n] = (absorbed + i_td / dz / (2 * kk)) / layer.impedance
        res.p_positive[:, n], res.p_negative[:, n] = peak_pressures(p)
        res.waveforms[n] = to_time_domain(p[0])
        res.axial_spectrum[n] = p[0]
        res.amplitude[:, n] = np.abs(p[:, 0])
        keeper.add(n, ii, p, float(fine_waveform(p[0]).max()))
        if hydrophone_radius > 0:
            ph = average(w_axis, p)
            res.axial_harmonics[n] = ph[:nrec]
            pc, pr = peak_pressures(ph)
            res.p_c[n], res.p_r[n] = float(pc), float(pr)
        else:
            res.axial_harmonics[n] = p[0, :nrec]
            res.p_c[n], res.p_r[n] = res.p_positive[0, n], res.p_negative[0, n]
        if n in outputs:
            if hydrophone_radius > 0:
                if w_radial is None:
                    w_radial = radial_weights(grid.r, hydrophone_radius, n_avg)
                ph = average(w_radial, p)
                pc, pr = peak_pressures(ph)
                harmonics, waveform = np.abs(ph[:, :nrec]), to_time_domain(ph[0])
            else:
                pc, pr = res.p_positive[:, n], res.p_negative[:, n]
                harmonics, waveform = np.abs(p[:, :nrec]), res.waveforms[n]
            res.planes.append(
                PlaneOutput(outputs[n], n, float(grid.z[n]), harmonics, pc, pr, waveform, res.intensity[:, n].copy())
            )

    record(0, q, 0, np.zeros(nr))
    laplacian = transverse_laplacian(grid.r, grid.pml)
    for ii, layer in enumerate(sim.layers):
        k = layer.wavenumber(f)
        strang = sim.splitting == "strang"
        h = dz / 2 if strang else dz  # each linear step
        diffraction = DiffractionStep(laplacian, k, h, kk, order=sim.pade_order)
        decay = np.exp(-alphas[ii] * h)
        mu = layer.nonlinearity / (2.0 * layer.density * layer.sound_speed**3) * (0.01 * dz / dt)
        cutoff = alphas[ii][0].real * layer.density * layer.sound_speed**2 / max(layer.nonlinearity, 1e-30) / k
        for n in range(starts[ii], starts[ii + 1]):
            if strang:
                q = diffraction(q * decay)
            if layer.nonlinearity > 0:
                p, i_td = burgers_step(q, mu, cutoff, sim.nonlinear_order)
            else:
                p, i_td = q.copy(), np.zeros(nr)
            p = diffraction(p * decay)
            if not np.all(np.isfinite(p[:, 0])):
                raise FloatingPointError(f"non-finite pressure at z = {grid.z[n + 1]:.3f} cm")
            record(n + 1, p, ii, i_td)
            q = p
        if ii < len(sim.layers) - 1:
            z1, z2 = layer.impedance, sim.layers[ii + 1].impedance
            q = 2.0 * z2 * q / (z1 + z2)
    res.planes.sort(key=lambda plane: plane.z_requested)
    res.lines = keeper.finish()
    res.elapsed = time.perf_counter() - tic
    log.info("took %.1f s", res.elapsed)
    return res
