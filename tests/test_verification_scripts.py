"""Regression tests for Category 1 verification and study script fixes."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sls_convergence_resolves_solver_and_validates_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    convergence = _load_module("sls_convergence_test", PROJECT_ROOT / "results/sls/convergence.py")
    custom_bin_dir = tmp_path / "custom_bin"
    custom_bin_dir.mkdir()
    fake_solver = custom_bin_dir / "sem_solver_viscoelastic_cuda"
    fake_solver.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_solver.chmod(0o755)

    monkeypatch.setenv("SEM_BIN_DIR", str(custom_bin_dir))
    assert convergence._resolve_solver("sem_solver_viscoelastic_cuda") == fake_solver

    empty_archive_dir = tmp_path / "empty_archives"
    empty_archive_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="surface_wide"):
        convergence.main(["surface_wide", "--archive-dir", str(empty_archive_dir)])


def test_summarize_reference_convergence_2d_without_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_path = (
        PROJECT_ROOT / "examples/studies/halfspace-50x50x25/summarize_reference_convergence.py"
    )
    summarizer = _load_module("summarize_reference_convergence_test", script_path)
    monkeypatch.setattr(summarizer, "plt", None)

    depth_sweep_dir = tmp_path / "depth_sweep"
    cache_dir = depth_sweep_dir / "reference_convergence"
    depth_dir = depth_sweep_dir / "depth_0010m"
    output_dir = tmp_path / "summary"
    cache_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    time_s = np.linspace(0.0, 7.5, 16, dtype=np.float64)
    analytical_base = np.column_stack([np.sin(time_s), np.zeros_like(time_s), np.cos(time_s)])
    analytical_fine = analytical_base * 1.001
    sem_displacement = analytical_base * 1.01

    valid = time_s < summarizer.END_TIMES[14000]
    baseline_scores = summarizer.metrics(sem_displacement[valid], analytical_base[valid])
    with (depth_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["offset_m", "correlation", "scale", "fitted_relative_l2"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "offset_m": 14000,
                "correlation": baseline_scores["correlation"],
                "scale": baseline_scores["scale"],
                "fitted_relative_l2": baseline_scores["fitted_l2"],
            }
        )

    np.savez(
        cache_dir / "depth10_offset14000_q24_s800_t1.npz",
        time=time_s,
        sem=sem_displacement,
        analytical=analytical_base,
    )
    np.savez(
        cache_dir / "depth10_offset14000_q48_s1600_t2.npz",
        time=time_s,
        sem=sem_displacement,
        analytical=analytical_fine,
    )

    exit_code = summarizer.main(["--cache-dir", str(cache_dir), "--output-dir", str(output_dir)])
    assert exit_code == 0
    assert (output_dir / "halfspace-reference-convergence.csv").is_file()
    assert (output_dir / "halfspace-reference-components.csv").is_file()
    assert (output_dir / "halfspace-reference-windows.csv").is_file()
    assert not (PROJECT_ROOT / "docs/test-reports").exists()
    svg_path = output_dir / "halfspace-reference-waveforms.svg"
    png_path = cache_dir / "waveforms.png"
    assert svg_path.is_file() and "<svg" in svg_path.read_text(encoding="utf-8")
    assert png_path.is_file() and png_path.read_bytes().startswith(b"\x89PNG")

    no_plot_output = tmp_path / "summary_no_plot"
    monkeypatch.setattr(summarizer, "_find_gnuplot", lambda: None)
    exit_code = summarizer.main(
        ["--cache-dir", str(cache_dir), "--output-dir", str(no_plot_output)]
    )
    assert exit_code == 0
    assert (no_plot_output / "halfspace-reference-convergence.csv").is_file()
    assert (no_plot_output / "halfspace-reference-components.csv").is_file()
    assert (no_plot_output / "halfspace-reference-windows.csv").is_file()


def test_plot_compare_generates_png_with_gnuplot(tmp_path: Path) -> None:
    wrapper_path = PROJECT_ROOT / "examples/canonical/halfspace/plot_compare.py"
    plot_compare = _load_module("halfspace_plot_compare_test", wrapper_path)

    time_s = np.linspace(0.0, 2.0, 21, dtype=np.float64)
    reference_vector = np.column_stack([np.sin(time_s), np.zeros_like(time_s), np.cos(time_s)])
    sem_vector = reference_vector * 1.02
    vector_npz = tmp_path / "vector.npz"
    np.savez(
        vector_npz,
        time=time_s,
        reference_displacement=reference_vector,
        sem_displacement=sem_vector,
    )
    vector_out = tmp_path / "out_vector"
    assert plot_compare.main(["--input", str(vector_npz), "--output-dir", str(vector_out)]) == 0
    for suffix in ("raw", "normalized"):
        png_path = vector_out / f"compare_displacement_{suffix}.png"
        assert png_path.is_file() and png_path.read_bytes().startswith(b"\x89PNG")

    reference_tensor = np.zeros((time_s.size, 3, 3), dtype=np.float64)
    for index in range(3):
        reference_tensor[:, index, index] = np.sin(time_s + 0.2 * index)
    tensor_npz = tmp_path / "tensor.npz"
    np.savez(
        tensor_npz,
        time=time_s,
        reference_displacement=reference_tensor,
        sem_displacement=reference_tensor * 0.99,
    )
    tensor_out = tmp_path / "out_tensor"
    assert plot_compare.main(["--input", str(tensor_npz), "--output-dir", str(tensor_out)]) == 0
    for suffix in ("raw", "normalized"):
        png_path = tensor_out / f"compare_displacement_{suffix}.png"
        assert png_path.is_file() and png_path.read_bytes().startswith(b"\x89PNG")


def test_periodic_report_generates_csv_and_png_with_gnuplot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report_path = PROJECT_ROOT / "results/periodic/report.py"
    report = _load_module("periodic_report_test", report_path)
    monkeypatch.setattr(report, "ROOT", tmp_path)

    specs = [
        (wave, elements, interval)
        for wave in "PS"
        for elements, interval in [
            (12, 0.00125),
            (24, 0.00125),
            (48, 0.00125),
            (48, 0.0025),
            (48, 0.005),
        ]
    ]
    cases = [
        {
            "case": f"{wave}{elements}_{interval}",
            "wave": wave,
            "elements": str(elements),
            "dt_s": str(interval),
        }
        for wave, elements, interval in specs
    ]
    times = [index / 2 for index in range(31)]
    errors = []
    dispersion = []
    energy = []
    for row in cases:
        elements = int(row["elements"])
        interval = float(row["dt_s"])
        base_error = 1.0e-3 * (12.0 / elements) ** 2 + 1.0e-4 * (interval / 0.00125) ** 2
        for time_s in times:
            dispersion.append(
                {
                    "case": row["case"],
                    "time_s": str(time_s),
                    "amplitude_change": str(1.0e-6 * time_s),
                    "phase_rad": str(base_error * (time_s + 0.1)),
                    "speed_change": str(1.0e-7 * time_s),
                    "leakage": "0.0",
                }
            )
            energy.append(
                {
                    "case": row["case"],
                    "time_s": str(time_s),
                    "kinetic_J": "1.0",
                    "potential_J": "1.0",
                    "relative_change": str(1.0e-12 * time_s),
                }
            )
            for field in report.FIELDS:
                for component in ("x", "y", "z", "all"):
                    errors.append(
                        {
                            "case": row["case"],
                            "time_s": str(time_s),
                            "field": field,
                            "component": component,
                            "L1": str(base_error * 0.9),
                            "L2": str(base_error),
                            "Linf": str(base_error * 1.1),
                        }
                    )

    report.verify(cases, errors, dispersion, energy)
    report.orders(cases, errors)
    report.histories(cases, dispersion, energy)

    assert (tmp_path / "convergence.csv").is_file()
    for name in ("space", "time", "phase_rad", "amplitude_change", "relative_change", "leakage"):
        png_path = tmp_path / f"{name}.png"
        assert png_path.is_file() and png_path.read_bytes().startswith(b"\x89PNG")


def test_solver_path_resolution_honors_sem_bin_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_bin = tmp_path / "custom_bin"
    custom_bin.mkdir()
    fake_solver = custom_bin / "sem_solver_elastic_cuda"
    fake_solver.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_solver.chmod(0o755)
    monkeypatch.setenv("SEM_BIN_DIR", str(custom_bin))

    layered_sweep = _load_module(
        "layered_sweep_resolve_test",
        PROJECT_ROOT / "examples/studies/layered-50x50x25/run_depth_sweep.py",
    )
    elastic_interface = _load_module(
        "elastic_interface_resolve_test", PROJECT_ROOT / "results/elastic/interface.py"
    )
    from results.elastic import zoeppritz

    assert layered_sweep._resolve_solver("sem_solver_elastic_cuda") == fake_solver
    assert elastic_interface._resolve_solver("sem_solver_elastic_cuda") == fake_solver
    assert zoeppritz.resolve_solver("sem_solver_elastic_cuda") == fake_solver


def test_run_depth_sweep_imports_cleanly_with_build_dir() -> None:
    module_path = PROJECT_ROOT / "examples/studies/halfspace-50x50x25/run_depth_sweep.py"
    sweep = _load_module("run_depth_sweep_test", module_path)
    assert sweep.PREPROCESS_BUILD.parent == PROJECT_ROOT / "build"
    assert sweep.PREPROCESS == sweep.PREPROCESS_BUILD / "bin/sem_preprocess"


def test_reference_solver_shared_imports() -> None:
    from examples._shared import fk_model

    saved_sys_path = sys.path.copy()
    had_config_module = "config" in sys.modules
    saved_config_module = sys.modules.get("config")
    try:
        sys.modules.pop("config", None)
        sys.modules.pop("examples.canonical.layer.reference", None)
        from examples.canonical.layer import reference
    finally:
        sys.path[:] = saved_sys_path
        if had_config_module and saved_config_module is not None:
            sys.modules["config"] = saved_config_module
        else:
            sys.modules.pop("config", None)

    assert callable(fk_model.predict)
    assert callable(reference.compute_green_tensor)


def test_build_and_solver_scripts_expose_fp64_directories() -> None:
    build_help = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts/build.sh"), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    for expected in ("--fp64", "build-fp64/", "bin-fp64/", "build-debug-fp64/", "bin-debug-fp64/"):
        assert expected in build_help.stdout

    solver_fp64_help = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts/solver.sh"), "--fp64", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "bin-fp64" in solver_fp64_help.stdout

    solver_debug_fp64_help = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts/solver.sh"), "--debug", "--fp64", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "bin-debug-fp64" in solver_debug_fp64_help.stdout
