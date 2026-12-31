# tests/test_plot.py
from ising_sim.plot import load_scan_csv, plot_scan


def test_load_scan_csv_reads_rows(tmp_path):
    """GIVEN a small scan CSV
    WHEN I load it
    THEN I get the three arrays with the right length
    """
    csv_file = tmp_path / "scan.csv"
    csv_file.write_text(
        "temperature,energy_mean,magnetization_abs_mean\n"
        "1.0,-2.0,0.9\n"
        "2.0,-1.0,0.2\n"
    )
    data = load_scan_csv(csv_file)
    assert data["temperature"] == [1.0, 2.0]
    assert data["energy"] == [-2.0, -1.0]
    assert data["magnetization"] == [0.9, 0.2]


def test_plot_scan_creates_file(tmp_path):
    """GIVEN a small scan data dict
    WHEN I call plot_scan with a nested output path
    THEN the parent directory is created and the PNG file exists
    """
    data = {"temperature": [1.0, 2.0], "energy": [-2.0, -1.0], "magnetization": [0.9, 0.2]}
    out = tmp_path / "nested" / "scan.png"
    plot_scan(data, out)
    assert out.exists()