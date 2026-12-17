# pyKZK

[![CI](https://github.com/djps/pyKZK/actions/workflows/ci.yml/badge.svg)](https://github.com/djps/pyKZK/actions/workflows/ci.yml)
[![Coverage Status](https://coveralls.io/repos/github/djps/pyKZK/badge.svg?branch=main)](https://coveralls.io/github/djps/pyKZK?branch=main)
[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)

Nonlinear, axisymmetric ultrasound beams and the heating they cause in tissue: a Python implementation of version 2 of the FDA [HITU Simulator](https://github.com/jsoneson/HITU_Simulator)[^1].

[^1]: J. E. Soneson, "[A User-Friendly Software Package for HIFU Simulation](https://doi.org/10.1063/1.3131405)," _AIP Conf. Proc._ **1113**(1), pp. 165 (2009).


> **Note**
> Please see the disclaimer in the [HITU Simulator manual](HITU_Simulator/HITU_Simulator_v2_manual.pdf) regarding the terms and conditions of use, as well as the official FDA disclaimer.

## The method

The pressure is held as $K$ harmonics of the drive frequency on a uniform $(r, z)$ grid,

```math
p(r, z, t) = \mathfrak{Re} \sum_{n=1}^{K} u_n(r, z) \, e^{-i n \omega t},
```

in the retarded time, and is marched from the source plane along $z$ by operator splitting of a wide-angle KZK equation. Each step of length $\Delta z$ applies the linear part (2 and 3, which commute) for $\Delta z / 2$, the nonlinear part (1) for $\Delta z$, and the linear part for $\Delta z / 2$ again (Strang splitting):

1. **nonlinearity** (`pykzk.nonlinear`): one period is sampled at $2K$ points and the inviscid Burgers equation $\partial p / \partial z = (\beta / 2 \rho c^3) \, \partial (p^2) / \partial \tau$ is integrated by a conservative upwind scheme, sub-stepped to keep the Courant number below 0.9, which captures shocks (or, with `nonlinear_order=2`, a second-order scheme: below);
2. **attenuation and dispersion**: $u_n \leftarrow u_n e^{-\alpha_n \Delta z}$ with a power law $\alpha \propto f^\eta$ and its Kramers–Kronig dispersion;
3. **diffraction** (`pykzk.operators`): the (1,1) or (1,2) Padé approximant of the one-way propagator $\exp(i k \Delta z (\sqrt{1 + \nabla_\perp^2 / k^2} - 1))$, the wide-angle parabolic method, with a perfectly matched layer at the edge.

Strang splitting is second order in $\Delta z$ where the reference's (1, then 2 and 3, each for $\Delta z$; `splitting="lie"` or `--splitting lie`) is first order. For the reference case at 200 W with 16 harmonics and the default 10 steps per wavelength, the field on the last plane is four times more accurate (1.3 % against 5.5 %) for about a third more time; the Lie march needs twice as many steps for the same accuracy. With 128 harmonics the peak pressure on the axis goes from 91.4 MPa (Lie) to 88.6 MPa (Strang), against 87.7 MPa with Strang and steps half as long, and the peak temperature at a 2 % duty cycle from 97.0 °C to 100.1 °C, against 101.7 °C. Most of the gain comes from the two half Padé steps, each more accurate than a whole one; the order of the splitting adds 10–20 % at finer steps. With shocks and fine steps, the first-order upwind scheme of the nonlinear step sets the error.

`nonlinear_order=2` (`--nonlinear-order 2`) integrates the Burgers equation by MUSCL: a piecewise-linear reconstruction of the waveform with monotonised-central slopes, the exact (Godunov) flux between samples and Heun's method in $z$, sub-stepped below a Courant number of 0.45. It is second order in $z$ and $\tau$ where the waveform is smooth and still captures shocks. The upwind scheme's numerical diffusion, of order $\Delta\tau$, smooths the waveform as though the medium absorbed more, and it does not go away as $\Delta z$ falls:

* before the shock (Fubini), at 64 harmonics, the error in the harmonics is $5 \times 10^{-5}$ against $7 \times 10^{-3}$, and it falls as $1/K^2$ rather than $1/K$;
* for the reference case at 200 W with 16 harmonics, against a run with 32 times smaller steps, the field on the last plane converges at second order (6 %, 1.5 %, 0.3 % at 5, 10 and 20 steps per wavelength), where the upwind scheme stops at 13 % with the peak pressure 22 % low;
* with the default grid, the second-order scheme at $K$ is about as accurate as the upwind scheme at $2K$:

| harmonics | upwind: $p_c$, $T$ (2 %), time | second order: $p_c$, $T$ (2 %), time |
| --- | --- | --- |
| 16 | 60.0 MPa, 113.4 °C, 7 s | 71.0 MPa, 103.8 °C, 8 s |
| 32 | 74.2 MPa, 106.0 °C, 15 s | 80.8 MPa, 102.5 °C, 17 s |
| 64 | 82.8 MPa, 103.3 °C, 40 s | 88.4 MPa, 100.7 °C, 51 s |
| 128 | 88.6 MPa, 100.1 °C, 89 s | 92.1 MPa, 99.8 °C, 119 s |

The peak pressure keeps rising with $K$ as the shocks sharpen; the temperature, which depends on the energy the shocks take, converges sooner. The upwind scheme stays the default, as in the reference.

The source is a spherical wave converging on the focus, on the plane of the rim of the transducer (the "equivalent source"), low-pass filtered by a Hankel transform and scaled to the acoustic power. Layers of tissue are joined by the normal-incidence transmission coefficient. The absorbed power then drives the Pennes bioheat equation (`pykzk.heat`), solved by Crank–Nicolson, from which the thermal dose (CEM43) follows.

Units follow the reference so that its manual applies: lengths in **cm**, attenuation in dB/m at 1 MHz, hydrophone diameter in **mm**, everything else SI.

## Installing

Python ≥ 3.10, with numpy, scipy and beartype; matplotlib for the figures.

```console
pip install -e ".[plot]"      # or ".[dev]" for pytest, ruff and mypy as well
pip install -e ".[analysis]"  # field parameters by acoustic-outputs
```

## Running

```console
pykzk                                    # the reference case of WAKZK.m (K = 128; about two minutes)
pykzk gaussian --harmonics 32 --bioheat --plot figures -o run.npz
pykzk --bioheat --duty-cycle 0.02      # pulsed: 200 W pulses, 4 W on average
pykzk planar --pade-order 2
pykzk --splitting lie                    # the reference's splitting
pykzk --harmonics 64 --nonlinear-order 2 # second-order nonlinear step: as accurate as K = 128
pykzk --harmonics 32 --metrics metrics   # field parameters of the run and of each layer (acoustic-outputs)
python -m pykzk --help
```

It prints a summary (peak pressures and intensity, where they occur, and with `--bioheat` the peak temperature and lesion volume) as JSON.

`--duty-cycle` (and `duty_cycle` in `pykzk.bioheat`) heats with the absorbed power times the fraction of time the source is on, which assumes the pulses are short compared with the thermal time scales. The pulses keep the full power, and so the full nonlinearity: a duty cycle of 2 % is not the same as a fiftieth of the power. Continuous 200 W in the reference case heats the focus to about 3000 °C; the manual's example takes the heating of the 200 W pulses divided by 50, which gives about 100 °C (97 °C with the reference's splitting, `--splitting lie`).

From Python:

```python
import pykzk

sim = pykzk.Simulation.focused().with_(harmonics=64, hydrophone_diameter=0.0)
res = pykzk.solve(sim)
print(res.summary())
heat = pykzk.bioheat(res, heating_time=2.0, cooling_time=3.0)
print(heat.max_temperature.max(), heat.lesion_volume())

from pykzk import plotting

plotting.all_figures(res, heat)
```

or build the inputs yourself:

```python
sim = pykzk.Simulation(
    transducer=pykzk.Transducer(frequency=1e6, inner_radius=0.0, outer_radius=2.0, focus=6.0, power=50.0),
    layers=(pykzk.Layer.water(0.0), pykzk.Layer.tissue(4.0)),
    grid=pykzk.GridSettings(z_max=8.0, harmonics=64),
    z_output=(5.5, 6.0),
    pade_order=2,
)
```

`pykzk.solve(sim, source=...)` takes any complex source on the radial grid in place of the transducer.

### Outputs

`Result` holds, on the axis, the first harmonics, the peak compressional and rarefactional pressures and the waveform at every plane (averaged over the hydrophone when one is set), and every harmonic, not averaged (`axial_spectrum`); over the whole $(r, z)$ grid, the intensity, the peak pressures, $|p_1|$ and the absorbed power density; every harmonic on a few whole radial lines (`lines`: the first and last plane of each layer, the plane 0.3 cm beyond the source, and the planes at and either side of the maximum of $p_+$ on the axis in each layer); and radial profiles at each of `z_output`. `Result.save` writes them all to an `.npz` file.

### Field parameters

[acoustic-outputs](https://github.com/djps/acoustic-outputs) computes the beam metrics and the parameters of IEC 62127-1, 61828, 62359 and TS 62556 (focus, widths, lengths and areas at several levels, power, pulse integrals, working frequency, shock parameters, ...). `pykzk.analysis` passes it the axis, the maps and the lines above, which is all it needs: every harmonic on every plane would take gigabytes.

```python
from pykzk.analysis import field_results, save_field_metrics

out = field_results(res)  # {"total": Results, "layer0": Results, "layer1": Results}
out["layer1"].metrics()["focus"]  # the focus in the tissue
save_field_metrics(res, "metrics")  # metrics/total, metrics/layer0, ...: metrics.json, axial.txt, ...
```

* **Total and per layer.** `"total"` is the whole run: intensities, power and heating use the medium of each plane, and the focus is the maximum of $p_+$ on the axis anywhere. When the run has several layers, `"layer<i>"` holds each layer alone, with its own medium and its own focus: in a transcranial run, the maximum may be on the skull while the focus of interest is in the brain. A layer's maximum on its first or last plane is flagged as `focus.on_edge`.
* **Resolution.** The focal plane and the lines through the axis are revolved onto an $(x, y)$ grid over the focal region only (1.5 times the radius at which the focal intensity falls to −30 dB; `r_max`), at the radial spacing, or coarser when a plane of $K$ harmonics would exceed `plane_bytes`. Power, plane extremes and the source amplitude are taken from the maps at the radial spacing, over the whole grid. The lines that extend beyond `r_max`, such as the source plane of a focused bowl, are not revolved, so the parameters that need the whole source plane (the aperture area of the thermal indices, the exact source power) are not given. The exact power on the focal plane counts only $r \le$ `r_max`.
* **Heating rate.** The heating rate (`focus.heating_rate`, `axial.txt`) is the run's absorbed power density on the axis, which includes the energy lost at shocks; from the harmonics alone, acoustic-outputs would count only their absorption.
* **Hydrophone.** The field is passed without averaging; acoustic-outputs averages the focal plane over `hydrophone_diameter`, under `iec.hydrophone`.
* **Water quantities.** The derated quantities and exposure indices of IEC 62359 are defined for a field in water, and mean what the standard intends only in a water layer.

## Tests

```console
pytest
```

The tests check every part against an independent result:

| what | against |
| --- | --- |
| march of a Gaussian beam | the exact Padé march, by Hankel transform, with either splitting: second-order convergence in $r$ |
| splitting | a nonlinear, absorbing focused beam against one with 16 times smaller steps: Strang second order, and several times more accurate than Lie |
| focused piston, absolute amplitude | O'Neil's closed-form solution for a spherical cap (within 2.7 % at F/2.5) |
| PML | a paraxial Gaussian beam diverging into the layer; power conservation without losses |
| nonlinear step | a line-by-line port of `TDNL.m`; the Fubini solution (second order in $\tau$ for `nonlinear_order=2`); the exact Godunov flux; shock dissipation and a rising shock front |
| second-order nonlinear step | the reference case against one with 16 times smaller steps: second-order convergence, where the upwind step stalls |
| attenuation, layers | $e^{-\alpha z}$; the transmission coefficient $2 Z_2 / (Z_1 + Z_2)$ |
| hydrophone averaging | exact averages of $1$ and $r^2$ over a disc |
| source filter | second-order convergence; removal of evanescent components; the power of the source |
| bioheat | the axis row of the Laplacian; heating without conduction; perfusion; CEM43 |
| field parameters | the run's own focus, intensity, power, −6 dB width, hydrophone average and heating rate with shock losses (run when acoustic-outputs is installed) |
| MATLAB reference | `WAKZK.m` and `BHT.m` run in GNU Octave (4 harmonics, the same grid, the reference's splitting): axial pressures, intensity and absorbed power within 2.5–7 %, temperatures within 8 %, the rest being the differences below |
| [pyWave3D](https://github.com/djps/pyWave3D) | the axis of a linear focused piston in 3D (run when pyWave3D is installed) |

The output of the MATLAB reference is kept in `tests/data/octave_focused_k4.npz`; `python tests/reference/make_octave_reference.py` writes it again (it needs Octave and the submodule). CI regenerates it weekly, checks that it is unchanged and tests against it; another CI job installs acoustic-outputs and pyWave3D and fails if any test is skipped (`PYKZK_NO_SKIPS=1`).

## Differences from the MATLAB reference

The MATLAB reference is the [HITU_Simulator](HITU_Simulator) submodule (`git submodule update --init`). pyKZK follows it, except where the tests showed it to be inaccurate:

* **Axis of the Laplacian.** On $r = 0$, $\nabla_\perp^2 p = 2 \partial_r^2 p = 4 (p_1 - p_0)/\Delta r^2$; the reference has half of this, which makes it first-order accurate. The same applies to the bioheat operator.
* **PML.** The reference masks the derivative of the coordinate stretch with `r > R`, which is empty, so the term is lost: a beam that reaches the layer is reflected (5.5 % error against 1.3 %). pyKZK applies it on the ramp of the layer.
* **Source filter.** The reference uses the uniform samples as if they were the samples at the Bessel nodes of the Hankel transform (a shift of up to ¾ of a step; first order). pyKZK interpolates onto the nodes and back (second order).
* **Splitting.** The reference applies the nonlinear step and then the whole linear step (first order); pyKZK splits the linear step in halves either side of the nonlinear step (second order). `splitting="lie"` restores the reference's order, which `tests/test_octave.py` uses.
* **Time step.** The $2K$ samples of one period are $T / 2K$ apart; the reference uses $T / (2K - 1)$, which underestimates the nonlinearity by a factor $(2K-1)/2K$.
* **Recorded quantities** are computed from the field at each plane after the full step (the reference records the peak pressures and waveform after the nonlinear sub-step only, and keeps stale values at nodes below the nonlinear cut-off). The intensity is recorded on the source plane too.
* **Thermal dose** uses $R = 0.25$ below 43 °C (Sapareto and Dewey 1984); the reference uses $R = 0.5$ throughout.
* An annular **plane** piston has its central hole (the reference drops it).

## Layout

| path | contents |
| --- | --- |
| `src/pykzk` | the package |
| `tests` | the tests |
| `HITU_Simulator` | the MATLAB reference (git submodule) |
| `v1` | an earlier Python port of version 1 of the HIFU Simulator, kept for reference; not maintained or tested |

## License

Distributed under the MIT License. See [`LICENSE`](./LICENSE) for more information.

## Acknowledgements

* [HITU Simulator [FDA]](https://www.fda.gov/medical-devices/science-and-research-medical-devices/catalog-regulatory-science-tools-help-assess-new-medical-devices)
* [HITU Simulator [github]](https://github.com/jsoneson/HITU_Simulator)
