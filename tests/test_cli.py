import subprocess
import sys
from pathlib import Path

import pytest


def run_cli(*args):
    """Run the ising CLI as a subprocess and return CompletedProcess."""
    return subprocess.run(
        [sys.executable, "-m", "ising_sim.cli", *args],
        capture_output=True,
        text=True,
    )


def test_cli_help_exits_zero():
    """GIVEN the CLI
    WHEN I ask for --help
    THEN it exits with code 0 and prints usage information
    """
    result = run_cli("--help")
    assert result.returncode == 0
    assert "usage" in result.stdout.lower() or "commands" in result.stdout.lower()


def test_cli_simulate_writes_output(tmp_path):
    """GIVEN a valid config file
    WHEN I run 'simulate'
    THEN a CSV is written and the command exits with code 0
    """
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "n: 4\nm: 4\ntemperatures: [2.0]\neq_steps: 10\nmc_steps: 20\nseed: 42\n"
    )
    out = tmp_path / "results.csv"
    result = run_cli("simulate", "--config", str(cfg), "--output", str(out))
    assert result.returncode == 0, result.stderr
    assert out.exists()


def test_cli_simulate_missing_config_fails(tmp_path):
    """GIVEN a config path that does not exist
    WHEN I run 'simulate'
    THEN the command fails with a nonzero exit code
    """
    missing = tmp_path / "does_not_exist.yaml"
    result = run_cli("simulate", "--config", str(missing))
    assert result.returncode != 0


def test_cli_unknown_subcommand_fails():
    """GIVEN an unknown subcommand
    WHEN I run the CLI
    THEN it exits with a nonzero code
    """
    result = run_cli("nonexistent")
    assert result.returncode != 0