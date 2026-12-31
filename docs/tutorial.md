# Tutorial: from zero to the first plot

1. Install the package:
   `python -m pip install -e .`
2. Run a temperature scan:
   `python -m ising_sim.cli simulate --config configs/default.yaml --output results/scan.csv`
3. Plot the results:
   `python -m ising_sim.cli plot --input results/scan.csv --output plots/scan.png`
4. Run the tests:
   `python -m pytest`

You should see energy decreasing and |magnetization| dropping near Tc ~ 2.269.