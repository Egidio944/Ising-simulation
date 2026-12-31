import numpy as np
from ising_sim.model import energy


def test_energy_all_up_3x3():
    """GIVEN a 3x3 lattice of all +1 spins
    WHEN I compute the total energy
    THEN the result is -18 (18 undirected nearest-neighbour pairs, J=1)
    """
    spins = np.ones((3, 3), dtype=int)
    assert energy(spins) == -18