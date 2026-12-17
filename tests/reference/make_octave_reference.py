"""Run the MATLAB reference (the HITU_Simulator submodule) in GNU Octave and keep a small reference.

The reference scripts are copied to a temporary folder and patched, by exact replacement, to:
take the number of harmonics as an argument and return the axial pressures and the intensity
(``WAKZK.m``), and return the maximum temperatures (``BHT.m``), both stopping before they plot; the absolute path
of the Factorize toolbox is dropped, and ``factorize`` is replaced by an LU factorisation. The
physics and numerics are untouched. Then this writes, for ``tests/test_octave.py``:

* the axial peak pressures ``p_c``, ``p_r`` (hydrophone-averaged) and intensity ``I`` on ``z``;
* the absorbed power density ``Q`` on the axis and on the plane of its maximum (on ``r``);
* the maximum temperature on the axis of the heating grid (``z_heat``), continuous (``T_cw``)
  and at a duty cycle of 2 % (``T_duty``, the manual's example: ``Q / 50``).

Usage (Octave on the path, or the command to run it in ``--octave``)::

    python tests/reference/make_octave_reference.py [--harmonics 4] [-o tests/data/octave_focused_k4.npz]
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "HITU_Simulator"

PATCHES = {
    "WAKZK.m": [
        ("function[Grid,Layer,Q] = WAKZK()", "function[Grid,Layer,Q,p_c,p_r,I] = WAKZK(KK)"),
        ("Grid.KK = 128;", "Grid.KK = KK;"),
        ("Layer = Layer(1:II);\n", "Layer = Layer(1:II);\nreturn\n"),
    ],
    "BHT.m": [
        ("function[] = BHT(Grid,Layer,Q)", "function[Tmat_max,Grid2] = BHT(Grid,Layer,Q)"),
        ("path(path,'/home/josh/Downloads/Factorize/')", ""),
        ("Tvec = CN1 \\ (CN2*Tvec + dt*Hvec);", "Tvec = QQ_*(UU_\\(LL_\\(PP_*(CN2*Tvec + dt*Hvec))));"),
        ("Tvec = CN1 \\ (CN2*Tvec);", "Tvec = QQ_*(UU_\\(LL_\\(PP_*(CN2*Tvec))));"),
        (dmat := "Dmat = matrixize(Dvec,Dmat,Grid2.JJ,Grid2.NN);\n", dmat + "return\n"),
    ],
    "BuildBHTperipherals.m": [
        ("CN1 = factorize(I - dt*(D*A - V)/2);", "CN1 = I - dt*(D*A - V)/2;"),
    ],
}
"""Exact replacements in each reference script: (old, new); each old must occur once."""

FACTORISE = "[LL_,UU_,PP_,QQ_] = lu(CN1);\n"
"""Inserted in BHT.m after the peripherals are built, for the LU solves above."""

DRIVER = """
[Grid,Layer,Q,p_c,p_r,I] = WAKZK({kk});
[Tmax_cw,Grid2] = BHT(Grid,Layer,Q);
[Tmax_d,Grid2] = BHT(Grid,Layer,Q/50);
r = Grid.r; z = Grid.z; z2 = Grid2.z;
save('-v7', 'reference.mat', 'r', 'z', 'z2', 'Q', 'p_c', 'p_r', 'I', 'Tmax_cw', 'Tmax_d');
"""


def patch(folder: Path) -> None:
    for name, edits in PATCHES.items():
        path = folder / name
        text = path.read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise RuntimeError(f"{name}: expected {old!r} once; the reference has changed")
            text = text.replace(old, new)
        path.write_text(text)
    bht = folder / "BHT.m"
    text = bht.read_text()
    anchor = "BuildBHTperipherals"
    line_end = text.index("\n", text.index(anchor)) + 1
    bht.write_text(text[:line_end] + FACTORISE + text[line_end:])


def run(harmonics: int, octave: str) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for m in SOURCE.glob("*.m"):
            shutil.copy(m, folder)
        patch(folder)
        subprocess.run([*shlex.split(octave), "-q", "--eval", DRIVER.format(kk=harmonics)], cwd=folder, check=True)
        mat = sio.loadmat(folder / "reference.mat")
    q = mat["Q"]
    focal = int(np.argmax(q[0]))
    return {
        "harmonics": np.array(harmonics),
        "z": mat["z"].ravel(),
        "r": mat["r"].ravel(),
        "p_c": mat["p_c"].ravel(),
        "p_r": mat["p_r"].ravel(),
        "I": mat["I"][0],
        "Q": q[0],
        "Q_focal": q[:, focal],
        "z_heat": mat["z2"].ravel(),
        "T_cw": mat["Tmax_cw"][0] + 37.0,
        "T_duty": mat["Tmax_d"][0] + 37.0,
    }


CHECK_RTOL = 1e-6
"""``--check``: largest difference from the committed reference, relative to each array's maximum
(Octave versions and BLAS libraries round differently)."""


def check(data: dict[str, np.ndarray], committed: Path) -> list[str]:
    """The arrays of ``data`` that differ from those in ``committed``."""
    with np.load(committed) as old:
        bad = sorted(set(old.files) ^ set(data))
        for name in sorted(set(old.files) & set(data)):
            a, b = np.asarray(data[name], dtype=float), np.asarray(old[name], dtype=float)
            scale = max(float(np.abs(b).max(initial=0.0)), 1e-300)
            if a.shape != b.shape or np.abs(a - b).max(initial=0.0) > CHECK_RTOL * scale:
                bad.append(name)
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harmonics", type=int, default=4)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--octave",
        default=shutil.which("octave-cli") or "octave",
        help='the Octave command, e.g. "micromamba run -n octave octave-cli"',
    )
    parser.add_argument("--check", type=Path, help="fail if the output differs from this reference file")
    args = parser.parse_args()
    out = args.output or ROOT / "tests" / "data" / f"octave_focused_k{args.harmonics}.npz"
    data = run(args.harmonics, args.octave)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB")
    if args.check is not None:
        bad = check(data, args.check)
        if bad:
            raise SystemExit(f"differs from {args.check}: {', '.join(bad)}")
        print(f"the same as {args.check}")


if __name__ == "__main__":
    main()
