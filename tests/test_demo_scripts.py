from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_script(script_name: str, output: Path, *args: str) -> list[dict[str, str]]:
    script = REPO_ROOT / "scripts" / script_name
    command = [sys.executable, str(script), "--output", str(output), *args]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "wrote" in completed.stdout
    with output.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_fixed_z_demo_script_smoke(tmp_path: Path) -> None:
    rows = _run_script(
        "run_demo_fixed_z.py",
        tmp_path / "fixed.csv",
        "--dimensions",
        "2",
        "--z",
        "0.25",
        "--eta",
        "0.0",
        "--num-mean-vectors",
        "1",
    )

    assert len(rows) == 1
    assert rows[0]["regime"] == "fixed_z"
    assert float(rows[0]["weighted_haar_fidelity"]) > 0.0


def test_scaling_z_demo_script_smoke(tmp_path: Path) -> None:
    rows = _run_script(
        "run_demo_scaling_z.py",
        tmp_path / "scaling.csv",
        "--dimensions",
        "2",
        "--lambda-x",
        "0.1",
        "--eta",
        "0.0",
        "--num-mean-vectors",
        "1",
    )

    assert len(rows) == 1
    assert rows[0]["regime"] == "scaling_z"
    assert float(rows[0]["success_probability"]) >= 0.0


def test_stochastic_demo_script_smoke(tmp_path: Path) -> None:
    rows = _run_script(
        "run_demo_stochastic.py",
        tmp_path / "stochastic.csv",
        "--n",
        "2",
        "--total-z",
        "0.4",
        "--eta",
        "0.0",
        "--fluctuation-mu",
        "0.0",
        "--num-mean-vectors",
        "1",
        "--num-stochastic-samples",
        "1",
    )

    assert len(rows) == 1
    assert rows[0]["regime"] == "stochastic_depolarization"
    assert rows[0]["fluctuation_mu"] == "0.0"
