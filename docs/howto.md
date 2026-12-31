# How-to

## Change lattice size, temperatures, sweeps or seed
Edit `configs/default.yaml`. The fields are `n`, `m`, `temperatures`, `eq_steps`, `mc_steps`, `seed`.

## Run a scan with a different config
`python -m ising_sim.cli simulate --config configs/my_config.yaml --output results/my_scan.csv`

## Plot an existing scan
`python -m ising_sim.cli plot --input results/my_scan.csv --output plots/my_scan.png`

## Run only the tests
`python -m pytest`