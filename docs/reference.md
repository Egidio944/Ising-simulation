# Reference

## Functions
- `energy(spins)` — total Ising energy with J=1 and periodic boundaries.
- `magnetization(spins)` — average magnetization.
- `delta_energy(spins, i, j)` — energy change if spin (i,j) is flipped.
- `accept_move(delta_E, temperature, u)` — Metropolis acceptance rule; `u` is a uniform random number in [0,1).
- `metropolis_step(spins, temperature, rng)` — one sweep of n*m attempted flips; returns a new array.
- `run_temperature_scan(config)` — runs the scan and returns arrays.
- `save_results(results, path)` — writes CSV.
- `load_scan_csv(path)`, `plot_scan(data, output_path)` — plotting utilities.

## CLI
`python -m ising_sim.cli simulate --config <yaml> --output <csv> [-v]`
`python -m ising_sim.cli plot --input <csv> --output <png> [-v]`