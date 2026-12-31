"""Command line interface for the 2D Ising simulation."""

import argparse
import sys
from pathlib import Path

from ising_sim.simulation import load_config, run_temperature_scan, save_results
from ising_sim.plot import load_scan_csv, plot_scan


def cmd_simulate(args) -> int:
    """Run the temperature scan and write results to CSV. Returns exit code."""
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        return 1
    config = load_config(config_path)
    results = run_temperature_scan(config)
    output = Path(args.output)
    save_results(results, output)
    if args.verbose:
        print(f"Wrote {output} with {len(results['temperatures'])} temperatures")
    return 0


def cmd_plot(args) -> int:
    """Load a scan CSV and save a PNG plot. Returns exit code."""
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1
    data = load_scan_csv(input_path)
    plot_scan(data, args.output)
    if args.verbose:
        print(f"Wrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ising",
        description="Monte Carlo (Metropolis) simulation of the 2D Ising model.",
    )
    subparsers = parser.add_subparsers(dest="command", help="available commands")

    sim = subparsers.add_parser("simulate", help="run a temperature scan")
    sim.add_argument("--config", required=True, help="path to YAML config file")
    sim.add_argument("--output", default="results/scan.csv", help="output CSV path")
    sim.add_argument("-v", "--verbose", action="store_true", help="print progress")
    sim.set_defaults(func=cmd_simulate)

    plt_cmd = subparsers.add_parser("plot", help="plot a scan CSV")
    plt_cmd.add_argument("--input", required=True, help="input scan CSV")
    plt_cmd.add_argument("--output", default="plots/scan.png", help="output PNG")
    plt_cmd.add_argument("-v", "--verbose", action="store_true", help="print progress")
    plt_cmd.set_defaults(func=cmd_plot)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":         # pragma: no cover
    sys.exit(main())