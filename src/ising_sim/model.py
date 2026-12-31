"""Model of the 2D Ising model: energy, magnetization, Metropolis step."""

import numpy as np


def energy(spins: np.ndarray) -> float:
    """Total energy H = -J sum_{<ij>} s_i s_j, with J=1 and periodic BC.

    Each undirected nearest-neighbour pair is counted once:
    horizontal pairs (i,j)-(i,j+1) and vertical pairs (i,j)-(i+1,j),
    where indices are taken modulo the lattice size.
    """
    right = np.roll(spins, -1, axis=1)
    up = np.roll(spins, -1, axis=0)
    return -float(np.sum(spins * (right + up)))

def magnetization(spins: np.ndarray) -> float:
    """Average magnetization m = (1/N) sum s_i, with N = total spins."""
    return float(np.mean(spins))


def delta_energy(spins: np.ndarray, i: int, j: int) -> int:
    """Change in energy if spin (i, j) is flipped.

    For H = -J sum_{<ij>} s_i s_j with J=1 and periodic BC, flipping s_ij
    changes the energy by  2 * s_ij * (sum of the 4 nearest neighbours).
    """
    n, m = spins.shape
    s = int(spins[i, j])
    neighbours = (
        int(spins[(i - 1) % n, j])
        + int(spins[(i + 1) % n, j])
        + int(spins[i, (j - 1) % m])
        + int(spins[i, (j + 1) % m])
    )
    return 2 * s * neighbours