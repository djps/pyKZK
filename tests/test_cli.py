import json

import numpy as np
import pytest

from pykzk.cli import main

FAST = ["--harmonics", "2", "--ppw-r", "4", "--ppw-z", "4", "--z-max", "6"]


def test_cli_runs_a_preset_and_writes_outputs(tmp_path, capsys):
    out = tmp_path / "run.npz"
    assert (
        main(
            [
                "focused",
                *FAST,
                "--power",
                "20",
                "--bioheat",
                "--heating-time",
                "0.2",
                "--cooling-time",
                "0.1",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["preset"] == "focused" and summary["max_temperature_C"] > 37.0
    assert np.load(out)["p_c"].size == summary["nz"]


def test_cli_plots(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    assert (
        main(
            ["gaussian", *FAST, "--bioheat", "--heating-time", "0.2", "--cooling-time", "0.1", "--plot", str(tmp_path)]
        )
        == 0
    )
    names = {p.stem for p in tmp_path.glob("*.png")}
    assert {"axial", "field", "peaks", "waveforms", "radial_0", "dose"} <= names


def test_cli_rejects_unknown_presets():
    with pytest.raises(SystemExit):
        main(["bowl"])
