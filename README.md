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

in the retarded time, and is marched from the source plane along $z$ by operator splitting of a wide-angle KZK equation. Each step of length $\Delta z$ applies

1. **nonlinearity** (`pykzk.nonlinear`): one period is sampled at $2K$ points and the inviscid Burgers equation $\partial p / \partial z = (\beta / 2 \rho c^3) \, \partial (p^2) / \partial \tau$ is integrated by a conservative upwind scheme, sub-stepped to keep the Courant number below 0.9, which captures shocks;
2. **attenuation and dispersion**: $u_n \leftarrow u_n e^{-\alpha_n \Delta z}$ with a power law $\alpha \propto f^\eta$ and its Kramers–Kronig dispersion;
3. **diffraction** (`pykzk.operators`): the (1,1) or (1,2) Padé approximant of the one-way propagator $\exp(i k \Delta z (\sqrt{1 + \nabla_\perp^2 / k^2} - 1))$, the wide-angle parabolic method, with a perfectly matched layer at the edge.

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
pykzk planar --pade-order 2
pykzk --harmonics 32 --metrics metrics   # field parameters of the run and of each layer (acoustic-outputs)
python -m pykzk --help
```

It prints a summary (peak pressures and intensity, where they occur, and with `--bioheat` the peak temperature and lesion volume) as JSON.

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
* **Hydrophone.** The field is passed without averaging; acoustic-outputs averages the focal plane over `hydrophone_diameter`, under `iec.hydrophone`.
* **Water quantities.** The derated quantities and exposure indices of IEC 62359 are defined for a field in water, and mean what the standard intends only in a water layer.

## Tests

```console
pytest
```

The tests check every part against an independent result:

| what | against |
| --- | --- |
| march of a Gaussian beam | the exact Padé march, by Hankel transform: second-order convergence in $r$ |
| focused piston, absolute amplitude | O'Neil's closed-form solution for a spherical cap (within 2.7 % at F/2.5) |
| PML | a paraxial Gaussian beam diverging into the layer; power conservation without losses |
| nonlinear step | a line-by-line port of `TDNL.m`; the Fubini solution; shock dissipation and a rising shock front |
| attenuation, layers | $e^{-\alpha z}$; the transmission coefficient $2 Z_2 / (Z_1 + Z_2)$ |
| hydrophone averaging | exact averages of $1$ and $r^2$ over a disc |
| source filter | second-order convergence; removal of evanescent components; the power of the source |
| bioheat | the axis row of the Laplacian; heating without conduction; perfusion; CEM43 |
| field parameters | the run's own focus, intensity, power, −6 dB width, hydrophone average and heating rate (run when acoustic-outputs is installed) |
| [pyWave3D](https://github.com/djps/pyWave3D) | the axis of a linear focused piston in 3D (run when pyWave3D is installed) |

## Differences from the MATLAB reference

The MATLAB reference is the [HITU_Simulator](HITU_Simulator) submodule (`git submodule update --init`). pyKZK follows it, except where the tests showed it to be inaccurate:

* **Axis of the Laplacian.** On $r = 0$, $\nabla_\perp^2 p = 2 \partial_r^2 p = 4 (p_1 - p_0)/\Delta r^2$; the reference has half of this, which makes it first-order accurate. The same applies to the bioheat operator.
* **PML.** The reference masks the derivative of the coordinate stretch with `r > R`, which is empty, so the term is lost: a beam that reaches the layer is reflected (5.5 % error against 1.3 %). pyKZK applies it on the ramp of the layer.
* **Source filter.** The reference uses the uniform samples as if they were the samples at the Bessel nodes of the Hankel transform (a shift of up to ¾ of a step; first order). pyKZK interpolates onto the nodes and back (second order).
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
