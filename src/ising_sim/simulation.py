"""Temperature scan for the 2D Ising model."""

import csv
from pathlib import Path

import numpy as np
import yaml

from ising_sim.model import energy, magnetization, metropolis_step


def load_config(path) -> dict:
    """Load a YAML configuration file and return it as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_temperature_scan(config: dict) -> dict:
    """Run a Metropolis simulation for each temperature in config.

    For each T: start from a random +-1 lattice, perform eq_steps sweeps
    to equilibrate, then mc_steps sweeps collecting energy and |m|.
    Returns a dict with arrays temperatures, energy_mean, magnetization_abs_mean.
    """
    n = int(config["n"])
    m = int(config["m"])
    temperatures = list(config["temperatures"])
    eq_steps = int(config["eq_steps"])
    mc_steps = int(config["mc_steps"])
    seed = int(config["seed"])

    if eq_steps < 0 or mc_steps <= 0:
        raise ValueError("eq_steps must be >= 0 and mc_steps must be > 0")

    rng = np.random.default_rng(seed)
    energy_mean = []
    mag_abs_mean = []

    for T in temperatures:
        spins = rng.choice([-1, 1], size=(n, m))
        for _ in range(eq_steps):
            spins = metropolis_step(spins, T, rng)
        energies = []
        mags = []
        for _ in range(mc_steps):
            spins = metropolis_step(spins, T, rng)
            energies.append(energy(spins))
            mags.append(abs(magnetization(spins)))
        energy_mean.append(float(np.mean(energies)))
        mag_abs_mean.append(float(np.mean(mags)))

    return {
        "temperatures": np.array(temperatures),
        "energy_mean": np.array(energy_mean),
        "magnetization_abs_mean": np.array(mag_abs_mean),
    }


def save_results(results: dict, path) -> None:
    """Save scan results to a CSV file with header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["temperature", "energy_mean", "magnetization_abs_mean"])
        for T, e, m in zip(
            results["temperatures"],
            results["energy_mean"],
            results["magnetization_abs_mean"],
        ):
            writer.writerow([float(T), float(e), float(m)])