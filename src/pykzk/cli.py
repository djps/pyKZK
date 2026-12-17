"""Command line: ``pykzk [preset] [options]``."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

from pykzk import __version__
from pykzk.config import Simulation
from pykzk.heat import bioheat

PRESETS = {"focused": Simulation.focused, "planar": Simulation.planar, "gaussian": Simulation.gaussian}


def fraction(text: str) -> float:
    """A number in (0, 1], for argparse."""
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], not {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pykzk", description="Nonlinear axisymmetric HITU beams and heating.")
    parser.add_argument("preset", nargs="?", default="focused", choices=sorted(PRESETS), help="reference case to run")
    parser.add_argument("--harmonics", type=int, help="number of harmonics K (1 for a linear run)")
    parser.add_argument("--power", type=float, help="acoustic power [W]")
    parser.add_argument("--z-max", type=float, help="end of the domain [cm]")
    parser.add_argument("--ppw-r", type=float, help="radial points per wavelength")
    parser.add_argument("--ppw-z", type=float, help="axial points per wavelength")
    parser.add_argument("--pade-order", type=int, choices=(1, 2), help="order of the wide-angle Pade step")
    parser.add_argument(
        "--nonlinear-order",
        type=int,
        choices=(1, 2),
        help="1 (default): upwind nonlinear step, as the reference; 2: second-order MUSCL",
    )
    parser.add_argument(
        "--splitting",
        choices=("strang", "lie"),
        help="strang (default): half linear steps either side of the nonlinear step; lie: as the reference",
    )
    parser.add_argument("--bioheat", action="store_true", help="also compute heating and thermal dose")
    parser.add_argument("--heating-time", type=float, default=2.0, help="sonication time [s] (default 2)")
    parser.add_argument("--cooling-time", type=float, default=3.0, help="cooling time [s] (default 3)")
    parser.add_argument(
        "--duty-cycle",
        type=fraction,
        default=1.0,
        help="fraction of the sonication for which the source is on, in (0, 1] (default 1)",
    )
    parser.add_argument("-o", "--output", type=Path, help="write the fields to this .npz file")
    parser.add_argument("--plot", type=Path, metavar="DIR", help="save the figures as PNG files in DIR")
    parser.add_argument(
        "--metrics",
        type=Path,
        metavar="DIR",
        help="write the field parameters (acoustic-outputs) of the run, and of each layer, to DIR",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    sim = PRESETS[args.preset]()
    changes: dict[str, object] = {}
    for name in ("harmonics", "z_max", "ppw_r", "ppw_z", "pade_order", "splitting", "nonlinear_order"):
        value = getattr(args, name)
        if value is not None:
            changes[name] = value
    if args.power is not None:
        changes["transducer"] = replace(sim.transducer, power=args.power)
    sim = sim.with_(**changes)

    from pykzk.solver import solve

    result = solve(sim)
    summary: dict[str, object] = {"preset": args.preset, "nr": result.grid.nr, "nz": result.grid.nz, **result.summary()}
    bio = None
    if args.bioheat:
        bio = bioheat(
            result, heating_time=args.heating_time, cooling_time=args.cooling_time, duty_cycle=args.duty_cycle
        )
        summary["max_temperature_C"] = float(bio.max_temperature.max())
        summary["lesion_volume_cm3"] = bio.lesion_volume()
    if args.output is not None:
        summary["output"] = str(result.save(args.output))
    if args.metrics is not None:
        from pykzk.analysis import save_field_metrics

        summary["metrics"] = {name: str(path) for name, path in save_field_metrics(result, args.metrics).items()}
    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        from pykzk.plotting import all_figures

        args.plot.mkdir(parents=True, exist_ok=True)
        for name, fig in all_figures(result, bio).items():
            fig.savefig(args.plot / f"{name}.png", dpi=120)
        summary["figures"] = str(args.plot)
    print(json.dumps(summary, indent=2))
    return 0
