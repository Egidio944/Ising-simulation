# Explanation

The 2D Ising model has Hamiltonian H = -J sum_{<ij>} s_i s_j with J=1, spins ±1 and periodic boundaries.
Metropolis: pick a random spin, compute ΔE = 2 s_ij (sum of 4 neighbours), accept if ΔE <= 0 or with probability exp(-ΔE/T).
The random number u is passed to `accept_move` explicitly, so the acceptance decision is deterministic and testable.
Simulation, analysis and plotting are separated: `simulate` writes a CSV, `plot` reads it and produces a PNG.
A seed is always explicit, so results are reproducible.
Plotting functions contain no preprocessing; they only visualize.