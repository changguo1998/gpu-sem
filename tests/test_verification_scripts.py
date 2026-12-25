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
