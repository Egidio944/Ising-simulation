import numpy as np
from hypothesis import given
import hypothesis.strategies as st
from ising_sim.model import energy, magnetization, delta_energy


def test_energy_all_up_3x3():
    """GIVEN a 3x3 lattice of all +1 spins
    WHEN I compute the total energy
    THEN the result is -18 (18 undirected nearest-neighbour pairs, J=1)
    """
    spins = np.ones((3, 3), dtype=int)
    assert energy(spins) == -18
def test_magnetization_all_up():
    """GIVEN a 3x3 lattice of all +1 spins
    WHEN I compute the average magnetization
    THEN the result is exactly +1
    """
    spins = np.ones((3, 3), dtype=int)
    assert magnetization(spins) == 1.0


def test_magnetization_all_down():
    """GIVEN a 3x3 lattice of all -1 spins
    WHEN I compute the average magnetization
    THEN the result is exactly -1
    """
    spins = -np.ones((3, 3), dtype=int)
    assert magnetization(spins) == -1.0


def test_magnetization_checkerboard():
    """GIVEN a 3x3 checkerboard (5 up, 4 down)
    WHEN I compute the average magnetization
    THEN the result is 5/9 - 4/9 = 1/9
    """
    spins = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]])
    assert np.isclose(magnetization(spins), 1.0 / 9.0)


def test_delta_energy_all_neighbors_up():
    """GIVEN a 3x3 lattice of all +1 spins
    WHEN I flip the central spin
    THEN the energy changes by +8 (all 4 neighbors are aligned, so the flip breaks 4 bonds)
    """
    spins = np.ones((3, 3), dtype=int)
    assert delta_energy(spins, 1, 1) == 8


def test_delta_energy_all_neighbors_down_center_up():
    """GIVEN a lattice of all -1 except the center +1
    WHEN I flip the center
    THEN the energy changes by -8 (the center becomes aligned with all 4 neighbors)
    """
    spins = -np.ones((3, 3), dtype=int)
    spins[1, 1] = 1
    assert delta_energy(spins, 1, 1) == -8


def test_delta_energy_two_up_two_down():
    """GIVEN a center +1 with two +1 neighbors and two -1 neighbors
    WHEN I flip the center
    THEN the energy changes by 0 (two bonds broken and two formed)
    """
    spins = -np.ones((3, 3), dtype=int)
    spins[1, 1] = 1
    spins[0, 1] = 1
    spins[1, 2] = 1
    assert delta_energy(spins, 1, 1) == 0


def test_delta_energy_periodic_boundary():
    """GIVEN all -1 except the corner (0,0) = +1
    WHEN I flip the corner on a periodic lattice (its neighbors wrap around)
    THEN the energy changes by -8
    """
    spins = -np.ones((3, 3), dtype=int)
    spins[0, 0] = 1
    assert delta_energy(spins, 0, 0) == -8


@given(n=st.integers(min_value=2, max_value=8))
def test_delta_energy_is_multiple_of_4(n):
    """GIVEN any configuration of spins +-1, with J=1, and any single spin
    WHEN I compute delta_energy
    THEN the result is in {-8, -4, 0, +4, +8}, because each bond contributes 2
    """
    rng = np.random.default_rng(n)
    spins = rng.choice([-1, 1], size=(n, n))
    dE = delta_energy(spins, 0, 0)
    assert dE in (-8, -4, 0, 4, 8)