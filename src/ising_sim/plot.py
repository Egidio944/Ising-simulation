"""Plot energy and magnetization vs temperature from a scan CSV."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_scan_csv(path) -> dict:
    """Read a scan CSV and return dict with lists temperature, energy, magnetization."""
    path = Path(path)
    temps, energies, mags = [], [], []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            temps.append(float(row["temperature"]))
            energies.append(float(row["energy_mean"]))
            mags.append(float(row["magnetization_abs_mean"]))
    return {"temperature": temps, "energy": energies, "magnetization": mags}


def plot_scan(data: dict, output_path) -> None:
    """Plot energy and |magnetization| vs temperature and save to output_path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(data["temperature"], data["energy"], "o-")
    ax1.set_xlabel("Temperature T")
    ax1.set_ylabel("Mean energy")
    ax1.axvline(2.269, color="gray", linestyle="--", label="Tc ~ 2.269")
    ax1.legend()
    ax2.plot(data["temperature"], data["magnetization"], "o-", color="tab:orange")
    ax2.set_xlabel("Temperature T")
    ax2.set_ylabel("Mean |magnetization|")
    ax2.axvline(2.269, color="gray", linestyle="--")
    fig.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)