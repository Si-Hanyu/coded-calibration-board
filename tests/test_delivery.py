import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from calibboard import __version__
from calibboard.cli import main


ROOT = Path(__file__).resolve().parents[1]


def test_delivery_versions_agree(capsys):
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', project, re.MULTILINE)[1] == __version__
    assert (ROOT / "VERSION").read_text(encoding="utf-8").strip() == __version__
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    assert capsys.readouterr().out.strip() == f"calibboard {__version__}"


@pytest.fixture(scope="module")
def demo_output(tmp_path_factory):
    output = tmp_path_factory.mktemp("delivery_example")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "delivery_demo.py"),
         "--output-dir", str(output)],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=180,
    )
    return output, json.loads(completed.stdout)


def test_delivery_example_runs_all_cli_commands(demo_output):
    output, report = demo_output
    assert report == json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["passed"]
    assert report["shared_decoded_ids"] == 0
    assert report["transfer_max_error_px"] < 0.5
    for name in (
        "board.png", "board.json", "camera_a.png", "camera_b.png",
        "decoded_a.json", "decoded_b.json", "points.json",
        "calibration.json", "mapping.json", "transfer_check.json",
    ):
        assert (output / name).is_file()


@pytest.mark.skipif(sys.platform != "win32" and not os.environ.get("DISPLAY"),
                    reason="GUI display required")
def test_delivery_gui_example_runs_all_workflows(demo_output):
    output, _ = demo_output
    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "gui_smoke.py"),
         "--input-dir", str(output)],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    report = json.loads(completed.stdout)
    assert report["passed"]
    assert report["tabs"] == 5
    assert report["steps"] == ["generate", "decode", "calibrate", "map-cameras"]
    assert not completed.stderr
