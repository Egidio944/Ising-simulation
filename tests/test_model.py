import numpy as np
from hypothesis import given
import hypothesis.strategies as st
from ising_sim.model import energy, magnetization, delta_energy, accept_move, metropolis_step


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



def test_accept_move_negative_delta_always_accepted():
    """GIVEN dE <= 0
    WHEN I apply the Metropolis acceptance rule
    THEN the move is always accepted, whatever u
    """
    for u in [0.0, 0.5, 0.999]:
        assert accept_move(-4, temperature=1.0, u=u) is True
        assert accept_move(0, temperature=1.0, u=u) is True


def test_accept_move_positive_delta_below_threshold():
    """GIVEN dE = 1, T = 1, u = 0.3 (< exp(-1) ~ 0.368)
    WHEN I apply the rule
    THEN the move is accepted
    """
    assert accept_move(1, temperature=1.0, u=0.3) is True


def test_accept_move_positive_delta_above_threshold():
    """GIVEN dE = 1, T = 1, u = 0.5 (> exp(-1) ~ 0.368)
    WHEN I apply the rule
    THEN the move is rejected
    """
    assert accept_move(1, temperature=1.0, u=0.5) is False


def test_accept_move_high_temperature_accepts_more():
    """GIVEN dE = 1 and u = 0.5
    WHEN T is low (1) vs high (10)
    THEN rejected at low T, accepted at high T
    """
    assert accept_move(1, temperature=1.0, u=0.5) is False
    assert accept_move(1, temperature=10.0, u=0.5) is True


def test_accept_move_zero_u_accepts_positive():
    """GIVEN u = 0 and any positive dE
    WHEN I apply the rule
    THEN u < exp(-dE/T) is always true, so the move is accepted
    """
    assert accept_move(8, temperature=1.0, u=0.0) is True


def test_metropolis_step_preserves_shape():
    """GIVEN a 4x4 lattice
    WHEN I perform one Metropolis sweep
    THEN the result is a 4x4 array of +-1 spins
    """
    spins = np.ones((4, 4), dtype=int)
    rng = np.random.default_rng(42)
    result = metropolis_step(spins, temperature=2.0, rng=rng)
    assert result.shape == (4, 4)
    assert set(np.unique(result)).issubset({-1, 1})


def test_metropolis_step_does_not_mutate_input():
    """GIVEN a lattice
    WHEN I perform one Metropolis sweep
    THEN the input array is unchanged (the function returns a copy)
    """
    spins = np.ones((4, 4), dtype=int)
    original = spins.copy()
    rng = np.random.default_rng(42)
    _ = metropolis_step(spins, temperature=2.0, rng=rng)
    assert np.array_equal(spins, original)


def test_metropolis_step_seed_reproducibility():
    """GIVEN two identical lattices and the same seed
    WHEN I perform one sweep on each
    THEN the results are identical
    """
    spins = np.ones((4, 4), dtype=int)
    r1 = metropolis_step(spins, temperature=2.0, rng=np.random.default_rng(42))
    r2 = metropolis_step(spins, temperature=2.0, rng=np.random.default_rng(42))
    assert np.array_equal(r1, r2)


def test_metropolis_step_low_temperature_ground_state_stable():
    """GIVEN an all-up lattice at very low T = 0.01
    WHEN I perform 50 Metropolis sweeps
    THEN the lattice is still all +1 (ground state is stable)
    """
    spins = np.ones((4, 4), dtype=int)
    rng = np.random.default_rng(42)
    for _ in range(50):
        spins = metropolis_step(spins, temperature=0.01, rng=rng)
    assert np.array_equal(spins, np.ones((4, 4), dtype=int))