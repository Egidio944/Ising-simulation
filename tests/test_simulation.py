import numpy as np
import pytest
import yaml

from ising_sim.simulation import load_config, run_temperature_scan, save_results


def test_load_config_reads_yaml(tmp_path):
    """GIVEN a valid YAML config file
    WHEN I load it
    THEN I get a dict with the expected keys and values
    """
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "n: 4\nm: 4\ntemperatures: [1.0, 2.0]\neq_steps: 10\nmc_steps: 20\nseed: 42\n"
    )
    cfg = load_config(config_file)
    assert cfg["n"] == 4
    assert cfg["m"] == 4
    assert cfg["temperatures"] == [1.0, 2.0]
    assert cfg["eq_steps"] == 10
    assert cfg["mc_steps"] == 20
    assert cfg["seed"] == 42


def test_run_temperature_scan_reproducible():
    """GIVEN the same config with the same seed
    WHEN I run the scan twice
    THEN the results are identical
    """
    cfg = {
        "n": 4, "m": 4, "temperatures": [2.0],
        "eq_steps": 20, "mc_steps": 30, "seed": 42,
    }
    r1 = run_temperature_scan(cfg)
    r2 = run_temperature_scan(cfg)
    assert np.array_equal(r1["energy_mean"], r2["energy_mean"])
    assert np.array_equal(r1["magnetization_abs_mean"], r2["magnetization_abs_mean"])


def test_run_temperature_scan_low_T_ordered():
    """GIVEN a 4x4 lattice at very low temperature T = 0.01
    WHEN I run a scan with enough sweeps
    THEN the energy is close to the ground state (-32) and |m| is close to 1
    """
    cfg = {
        "n": 4, "m": 4, "temperatures": [0.01],
        "eq_steps": 500, "mc_steps": 500, "seed": 42,
    }
    r = run_temperature_scan(cfg)
    assert r["energy_mean"][0] < -25.0
    assert r["magnetization_abs_mean"][0] > 0.9


def test_run_temperature_scan_high_T_disordered():
    """GIVEN a 4x4 lattice at very high temperature T = 100
    WHEN I run a scan
    THEN the energy is close to 0 and |m| is small
    """
    cfg = {
        "n": 4, "m": 4, "temperatures": [100.0],
        "eq_steps": 200, "mc_steps": 200, "seed": 42,
    }
    r = run_temperature_scan(cfg)
    assert abs(r["energy_mean"][0]) < 5.0
    assert r["magnetization_abs_mean"][0] < 0.5


def test_run_temperature_scan_negative_eq_steps_raises():
    """GIVEN eq_steps < 0
    WHEN I run the scan
    THEN it raises ValueError
    """
    cfg = {
        "n": 4, "m": 4, "temperatures": [2.0],
        "eq_steps": -1, "mc_steps": 10, "seed": 42,
    }
    with pytest.raises(ValueError):
        run_temperature_scan(cfg)


def test_save_results_writes_csv(tmp_path):
    """GIVEN a results dict
    WHEN I save it
    THEN a CSV file exists with the expected header and row count
    """
    results = {
        "temperatures": np.array([1.0, 2.0]),
        "energy_mean": np.array([-2.0, -1.0]),
        "magnetization_abs_mean": np.array([0.9, 0.2]),
    }
    out = tmp_path / "results.csv"
    save_results(results, out)
    content = out.read_text().strip().splitlines()
    assert content[0] == "temperature,energy_mean,magnetization_abs_mean"
    assert len(content) == 3