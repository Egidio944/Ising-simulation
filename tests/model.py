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