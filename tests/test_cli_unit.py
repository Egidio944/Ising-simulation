import argparse

from ising_sim.cli import build_parser, cmd_plot, cmd_simulate, main


def test_build_parser_has_simulate_and_plot():
    parser = build_parser()
    args = parser.parse_args(["simulate", "--config", "cfg.yaml"])
    assert args.command == "simulate"
    assert args.config == "cfg.yaml"
    args2 = parser.parse_args(["plot", "--input", "scan.csv"])
    assert args2.command == "plot"
    assert args2.input == "scan.csv"


def test_main_without_command_returns_2():
    assert main([]) == 2


def test_cmd_simulate_missing_config_returns_1(tmp_path):
    args = argparse.Namespace(
        config=str(tmp_path / "missing.yaml"),
        output=str(tmp_path / "out.csv"),
        verbose=False,
    )
    assert cmd_simulate(args) == 1


def test_cmd_simulate_valid_returns_0(tmp_path, capsys):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("n: 2\nm: 2\ntemperatures: [2.0]\neq_steps: 1\nmc_steps: 2\nseed: 1\n")
    out = tmp_path / "out.csv"
    args = argparse.Namespace(config=str(cfg), output=str(out), verbose=True)
    assert cmd_simulate(args) == 0
    assert out.exists()
    assert "Wrote" in capsys.readouterr().out


def test_cmd_plot_missing_input_returns_1(tmp_path):
    args = argparse.Namespace(
        input=str(tmp_path / "missing.csv"),
        output=str(tmp_path / "p.png"),
        verbose=False,
    )
    assert cmd_plot(args) == 1


def test_cmd_plot_valid_returns_0(tmp_path, capsys):
    csv_file = tmp_path / "scan.csv"
    csv_file.write_text(
        "temperature,energy_mean,magnetization_abs_mean\n"
        "1.0,-2.0,0.9\n"
        "2.0,-1.0,0.2\n"
    )
    out = tmp_path / "p.png"
    args = argparse.Namespace(input=str(csv_file), output=str(out), verbose=True)
    assert cmd_plot(args) == 0
    assert out.exists()
    assert "Wrote" in capsys.readouterr().out


def test_main_simulate_dispatch(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("n: 2\nm: 2\ntemperatures: [2.0]\neq_steps: 1\nmc_steps: 2\nseed: 1\n")
    out = tmp_path / "out.csv"
    assert main(["simulate", "--config", str(cfg), "--output", str(out)]) == 0
    assert out.exists()


def test_main_plot_dispatch(tmp_path):
    csv_file = tmp_path / "scan.csv"
    csv_file.write_text(
        "temperature,energy_mean,magnetization_abs_mean\n"
        "1.0,-2.0,0.9\n"
        "2.0,-1.0,0.2\n"
    )
    out = tmp_path / "p.png"
    assert main(["plot", "--input", str(csv_file), "--output", str(out)]) == 0
    assert out.exists()