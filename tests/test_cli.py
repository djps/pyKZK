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


def test_cli_duty_cycle(capsys):
    args = ["focused", *FAST, "--power", "20", "--bioheat", "--heating-time", "0.2", "--cooling-time", "0.1"]
    main(args)
    full = json.loads(capsys.readouterr().out)["max_temperature_C"]
    main([*args, "--duty-cycle", "0.5"])
    half = json.loads(capsys.readouterr().out)["max_temperature_C"]
    assert half - 37.0 == pytest.approx(0.5 * (full - 37.0), rel=1e-9)


@pytest.mark.parametrize("value", ["0", "1.5", "half"])
def test_cli_rejects_bad_duty_cycles(value):
    with pytest.raises(SystemExit):
        main(["focused", "--bioheat", "--duty-cycle", value])


def test_cli_splitting(capsys):
    main(["focused", *FAST, "--splitting", "lie"])
    lie = json.loads(capsys.readouterr().out)
    main(["focused", *FAST])
    strang = json.loads(capsys.readouterr().out)
    assert lie["max_p_c_MPa"] != strang["max_p_c_MPa"]
    with pytest.raises(SystemExit):
        main(["focused", "--splitting", "godunov"])


def test_cli_nonlinear_order(capsys):
    main(["focused", *FAST, "--power", "200", "--nonlinear-order", "2"])
    second = json.loads(capsys.readouterr().out)
    main(["focused", *FAST, "--power", "200"])
    first = json.loads(capsys.readouterr().out)
    assert second["max_p_c_MPa"] != first["max_p_c_MPa"]
    with pytest.raises(SystemExit):
        main(["focused", "--nonlinear-order", "3"])


def test_cli_rejects_unknown_presets():
    with pytest.raises(SystemExit):
        main(["bowl"])
