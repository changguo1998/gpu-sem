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


def test_unified_run_tests_cli_and_check_modes() -> None:
    runner = PROJECT_ROOT / "scripts/run_tests.sh"
    list_res = subprocess.run(
        ["bash", str(runner), "--list"], check=True, capture_output=True, text=True
    )
    for expected in (
        "seven-group-1",
        "seven-group-2",
        "reciprocity",
        "seven-group-4a",
        "seven-group-4b",
        "seven-group-4c",
        "surface-lamb",
        "seven-group-6",
        "layered-surface-waves",
        "layer-surface-source-cpp",
        "periodic-smoke",
        "oblique-deformed",
        "cpml-nonuniform",
        "grazing",
    ):
        assert expected in list_res.stdout

    for suite in ("quick", "standard", "all", "seven-group", "results"):
        dry_res = subprocess.run(
            ["bash", str(runner), "--suite", suite, "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "=== Selected Tests (" in dry_res.stdout

    case_res = subprocess.run(
        ["bash", str(runner), "--case", "seven-group-1,reciprocity,halfspace", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Selected Tests (3, mode=strict)" in case_res.stdout

    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "examples/verification/seven_group_suite.py"),
            "--check",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for rel_script in (
        "examples/verification/cpml-nonuniform/run.sh",
        "examples/verification/finite-q-coupled/run.sh",
        "examples/verification/finite-q-p/run.sh",
        "examples/verification/finite-q-s/run.sh",
        "examples/verification/grazing/run.sh",
    ):
        subprocess.run(
            ["bash", str(PROJECT_ROOT / rel_script), "--check"],
            check=True,
            capture_output=True,
            text=True,
        )

    # Strict mode vs --allow-skip behavior on a case whose prerequisite artifact is absent.
    output_file = PROJECT_ROOT / "examples/studies/fullspace-40cube/output/wavefield_map_0.h5"
    if not output_file.is_file():
        import re

        ansi_re = re.compile(r"\x1b\[[0-9;]*m")
        strict_res = subprocess.run(
            ["bash", str(runner), "--case", "fullspace-40cube-ref", "--strict"],
            capture_output=True,
            text=True,
        )
        assert strict_res.returncode != 0
        assert "[FAIL] studies:fullspace-40cube-ref" in ansi_re.sub("", strict_res.stdout)

        allow_skip_res = subprocess.run(
            ["bash", str(runner), "--case", "fullspace-40cube-ref", "--allow-skip"],
            capture_output=True,
            text=True,
        )
        assert allow_skip_res.returncode == 0
        assert "[SKIP] studies:fullspace-40cube-ref" in ansi_re.sub("", allow_skip_res.stdout)


def test_run_tests_detects_nested_tmp_subdir_leak(tmp_path: Path) -> None:
    import os
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"

    fake_root = tmp_path / "proj_tmp_check"
    (fake_root / "tmp" / "preexisting_sub").mkdir(parents=True)
    (fake_root / "examples" / "verification").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    fake_suite = fake_root / "examples" / "verification" / "seven_group_suite.py"
    # Case 1: create and delete a transient file inside preexisting_sub (clean).
    fake_suite.write_text(
        "from pathlib import Path\n"
        "p = Path(__file__).resolve().parents[2] / 'tmp' / 'preexisting_sub' / 'transient.dat'\n"
        "p.write_text('ok', encoding='utf-8')\n"
        "p.unlink()\n",
        encoding="utf-8",
    )
    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))
    clean_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    clean_stdout = ansi_re.sub("", clean_res.stdout)
    assert clean_res.returncode == 0, clean_stdout + clean_res.stderr
    assert "tmp/: clean" in clean_stdout

    # Case 2: leak a new file inside preexisting_sub (top-level ls would miss it).
    fake_suite.write_text(
        "from pathlib import Path\n"
        "p = Path(__file__).resolve().parents[2] / 'tmp' / 'preexisting_sub' / 'leaked.dat'\n"
        "p.write_text('leaked', encoding='utf-8')\n",
        encoding="utf-8",
    )
    dirty_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    dirty_stdout = ansi_re.sub("", dirty_res.stdout)
    assert dirty_res.returncode != 0
    assert "tmp/: DIRTY" in dirty_stdout
    assert "preexisting_sub/leaked.dat" in dirty_stdout


def test_run_tests_rejects_stale_binary(tmp_path: Path) -> None:
    import os
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"

    fake_root = tmp_path / "proj_stale_check"
    (fake_root / "bin-fp64").mkdir(parents=True)
    (fake_root / "forward" / "elastic" / "src").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    base_mtime = 1_700_000_000
    for solver_name in ("sem_solver_elastic_mpi", "sem_solver_viscoelastic_mpi"):
        binary_path = fake_root / "bin-fp64" / solver_name
        binary_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary_path.chmod(0o755)
        os.utime(binary_path, (base_mtime, base_mtime))

    newer_source = fake_root / "forward" / "elastic" / "src" / "element_cpu.cpp"
    newer_source.write_text("// modified source\n", encoding="utf-8")
    os.utime(newer_source, (base_mtime + 120, base_mtime + 120))

    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))
    stale_res = subprocess.run(
        ["bash", str(runner), "--case", "reciprocity", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    stale_stdout = ansi_re.sub("", stale_res.stdout)
    assert stale_res.returncode != 0
    assert (
        "stale binary bin-fp64/sem_solver_elastic_mpi (older than forward/elastic/src/element_cpu.cpp)"
        in stale_stdout
    )


def test_run_tests_rejects_stale_fp64_preprocess_vtk_and_test_deps(tmp_path: Path) -> None:
    import os
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"

    fake_root = tmp_path / "proj_fp64_tools_check"
    fake_root.mkdir()
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    runtime_bins = (
        "sem_solver_elastic_mpi",
        "sem_solver_viscoelastic_mpi",
        "sem_preprocess",
        "sem_model2vtk",
        "sem_partition2vtk",
        "sem_wavefield2vtk",
        "sem_wavefield2vtk_detail",
    )
    debug_tests = (
        "test_gll",
        "test_element",
        "test_pml",
        "test_sls",
        "test_io",
        "test_restart",
        "test_record",
        "test_station",
        "test_assembly",
        "test_exchange",
        "test_global_stiffness",
        "test_elastic_work",
        "test_mms_variable_elastic",
        "test_sls_finite_q",
        "test_visco_energy",
        "test_source_force_torque",
    )

    base_mtime = 1_700_000_000
    for rel_dir in ("bin-fp64", "bin-debug-fp64", "build-debug-fp64/tests"):
        (fake_root / rel_dir).mkdir(parents=True)
    (fake_root / "build-debug-fp64/CTestTestfile.cmake").write_text("# stub\n", encoding="utf-8")

    def touch_exec(path: Path, mtime: int) -> None:
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
        os.utime(path, (mtime, mtime))

    for bin_dir_name in ("bin-fp64", "bin-debug-fp64"):
        for binary_name in runtime_bins:
            touch_exec(fake_root / bin_dir_name / binary_name, base_mtime)
    for test_name in debug_tests:
        touch_exec(fake_root / "build-debug-fp64/tests" / test_name, base_mtime)

    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))

    # 1. Stale bin-fp64/sem_preprocess relative to preprocess/cpp/sem_preprocess.cpp
    preprocess_src = fake_root / "preprocess/cpp/sem_preprocess.cpp"
    preprocess_src.parent.mkdir(parents=True)
    preprocess_src.write_text("// updated preprocess\n", encoding="utf-8")
    os.utime(preprocess_src, (base_mtime + 60, base_mtime + 60))

    res_pre = subprocess.run(
        ["bash", str(runner), "--case", "reciprocity", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    out_pre = ansi_re.sub("", res_pre.stdout)
    assert res_pre.returncode != 0
    assert (
        "stale binary bin-fp64/sem_preprocess (older than preprocess/cpp/sem_preprocess.cpp)"
        in out_pre
    )

    # Refresh sem_preprocess in both FP64 runtime dirs, then make tools/cpp/vtk_writer.hpp newer.
    for bin_dir_name in ("bin-fp64", "bin-debug-fp64"):
        os.utime(fake_root / bin_dir_name / "sem_preprocess", (base_mtime + 120, base_mtime + 120))

    # 2. Stale bin-fp64/sem_model2vtk relative to shared VTK header tools/cpp/vtk_writer.hpp
    vtk_hdr = fake_root / "tools/cpp/vtk_writer.hpp"
    vtk_hdr.parent.mkdir(parents=True)
    vtk_hdr.write_text("// updated vtk header\n", encoding="utf-8")
    os.utime(vtk_hdr, (base_mtime + 180, base_mtime + 180))

    res_vtk_fp64 = subprocess.run(
        ["bash", str(runner), "--case", "reciprocity", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    out_vtk_fp64 = ansi_re.sub("", res_vtk_fp64.stdout)
    assert res_vtk_fp64.returncode != 0
    assert (
        "stale binary bin-fp64/sem_model2vtk (older than tools/cpp/vtk_writer.hpp)" in out_vtk_fp64
    )

    # 3. Stale bin-debug-fp64/sem_wavefield2vtk_detail relative to tools/cpp/wavefield2vtk_detail.cpp
    for bin_dir_name in ("bin-fp64", "bin-debug-fp64"):
        for vtk_name in (
            "sem_model2vtk",
            "sem_partition2vtk",
            "sem_wavefield2vtk",
            "sem_wavefield2vtk_detail",
        ):
            os.utime(fake_root / bin_dir_name / vtk_name, (base_mtime + 240, base_mtime + 240))
    vtk_detail_src = fake_root / "tools/cpp/wavefield2vtk_detail.cpp"
    vtk_detail_src.write_text("// updated detail vtk\n", encoding="utf-8")
    os.utime(vtk_detail_src, (base_mtime + 300, base_mtime + 300))

    res_vtk_dbg = subprocess.run(
        ["bash", str(runner), "--case", "periodic-smoke", "--backend", "cpu", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    out_vtk_dbg = ansi_re.sub("", res_vtk_dbg.stdout)
    assert res_vtk_dbg.returncode != 0
    assert (
        "stale binary bin-debug-fp64/sem_wavefield2vtk_detail (older than tools/cpp/wavefield2vtk_detail.cpp)"
        in out_vtk_dbg
    )

    # 4. Transitive sem_visco dependency: forward/share/src/solver.cpp newer than test_visco_energy
    os.utime(
        fake_root / "bin-debug-fp64/sem_wavefield2vtk_detail", (base_mtime + 360, base_mtime + 360)
    )
    solver_src = fake_root / "forward/share/src/solver.cpp"
    solver_src.parent.mkdir(parents=True)
    solver_src.write_text("// updated solver\n", encoding="utf-8")
    os.utime(solver_src, (base_mtime + 400, base_mtime + 400))
    # Refresh runtime MPI solvers and sem_elastic tests so test_sls_finite_q / test_visco_energy is reached.
    for solver_name in ("sem_solver_elastic_mpi", "sem_solver_viscoelastic_mpi"):
        os.utime(fake_root / "bin-debug-fp64" / solver_name, (base_mtime + 420, base_mtime + 420))
    for test_name in debug_tests:
        if test_name != "test_visco_energy":
            os.utime(
                fake_root / "build-debug-fp64/tests" / test_name,
                (base_mtime + 420, base_mtime + 420),
            )

    res_visco = subprocess.run(
        ["bash", str(runner), "--case", "seven-group-4b", "--backend", "cpu", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    out_visco = ansi_re.sub("", res_visco.stdout)
    assert res_visco.returncode != 0
    assert (
        "stale binary build-debug-fp64/tests/test_visco_energy (older than forward/share/src/solver.cpp)"
        in out_visco
    )


def test_run_tests_fails_on_tmp_inspection_error(tmp_path: Path) -> None:
    import os
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"

    # 1. Post-run tmp/ inspection failure (tmp/ removed during test execution;
    # previously swallowed by `2>/dev/null || true`, yielding "" == "" and exit 0).
    fake_root = tmp_path / "proj_tmp_deleted"
    (fake_root / "examples/verification").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")
    fake_suite = fake_root / "examples/verification/seven_group_suite.py"
    fake_suite.write_text(
        "import shutil\n"
        "from pathlib import Path\n"
        "shutil.rmtree(Path(__file__).resolve().parents[2] / 'tmp')\n",
        encoding="utf-8",
    )
    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))
    deleted_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    deleted_stdout = ansi_re.sub("", deleted_res.stdout)
    assert deleted_res.returncode != 0
    assert "tmp/: ERROR (post-run tmp/ inspection failed:" in deleted_stdout

    # 2. Pre-run tmp/ traversal failure on an unreadable nested directory
    # (previously swallowed on both pre- and post-run snapshots, yielding equal partial output).
    if os.geteuid() != 0:
        locked_root = tmp_path / "proj_tmp_locked"
        locked_dir = locked_root / "tmp/locked_subdir"
        locked_dir.mkdir(parents=True)
        (locked_dir / "hidden.dat").write_text("x", encoding="utf-8")
        (locked_root / "examples/verification").mkdir(parents=True)
        os.symlink(PROJECT_ROOT / ".venv", locked_root / ".venv")
        (locked_root / "examples/verification/seven_group_suite.py").write_text(
            "pass\n", encoding="utf-8"
        )
        locked_dir.chmod(0o000)
        try:
            locked_env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(locked_root))
            locked_res = subprocess.run(
                ["bash", str(runner), "--case", "check-seven-group", "--strict"],
                env=locked_env,
                capture_output=True,
                text=True,
            )
            locked_stdout = ansi_re.sub("", locked_res.stdout)
            assert locked_res.returncode != 0
            assert "tmp/: ERROR (pre-run tmp/ inspection failed:" in locked_stdout
        finally:
            locked_dir.chmod(0o755)


def test_meshsize_and_run_tests_protect_tracked_files(tmp_path: Path) -> None:
    import os
    import re
    import shutil

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")

    # Part A: meshsize run_study.sh and run_one.sh never overwrite historical results/peak.*.txt
    fake_mesh_root = tmp_path / "proj_meshsize_protect"
    mesh_dir = fake_mesh_root / "examples/studies/meshsize"
    res_dir = mesh_dir / "results"
    shared_dir = fake_mesh_root / "examples/_shared"
    res_dir.mkdir(parents=True)
    shared_dir.mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_mesh_root / ".venv")

    shutil.copy2(
        PROJECT_ROOT / "examples/studies/meshsize/run_study.sh", mesh_dir / "run_study.sh"
    )
    shutil.copy2(PROJECT_ROOT / "examples/studies/meshsize/run_one.sh", mesh_dir / "run_one.sh")
    np.save(mesh_dir / "receivers_fixed.npy", np.zeros((2, 3), dtype=np.float64))
    (shared_dir / "analytical_compare.py").write_text("print('PASSED')\n", encoding="utf-8")

    historical_peaks = {
        "18": "PEAK_RSS_MB=49525.3",
        "20": "PEAK_RSS_MB=53254.5",
        "22": "PEAK_RSS_MB=33114.4",
        "24": "PEAK_RSS_MB=35151.3",
        "28": "PEAK_RSS_MB=41145.8",
    }
    for grid, content in historical_peaks.items():
        (res_dir / f"peak.{grid}.txt").write_text(content, encoding="utf-8")
        case_dir = mesh_dir / f"fullspace{grid}"
        case_dir.mkdir(parents=True)
        (case_dir / "compare.sh").write_text(
            "#!/bin/bash\nmkdir -p output\n: > output/record_0_0.h5\necho 'complete'\n",
            encoding="utf-8",
        )

    # 1. Default run_study.sh writes to log/meshsize and leaves results/peak.*.txt untouched.
    study_res = subprocess.run(
        ["bash", str(mesh_dir / "run_study.sh")], capture_output=True, text=True
    )
    assert study_res.returncode == 0, study_res.stdout + study_res.stderr
    for grid, content in historical_peaks.items():
        assert (res_dir / f"peak.{grid}.txt").read_text(encoding="utf-8") == content
        assert (fake_mesh_root / "log/meshsize" / f"peak.{grid}.txt").is_file()
        assert (fake_mesh_root / "log/meshsize" / f"stage6_fixed.{grid}.log").is_file()
    assert sorted(p.name for p in res_dir.iterdir()) == [
        f"peak.{g}.txt" for g in ("18", "20", "22", "24", "28")
    ]

    # 2. Even when SEM_MESHSIZE_RESULTS_DIR explicitly points at results/, existing peak.*.txt are preserved.
    explicit_env = dict(os.environ, SEM_MESHSIZE_RESULTS_DIR=str(res_dir))
    explicit_res = subprocess.run(
        ["bash", str(mesh_dir / "run_study.sh")], env=explicit_env, capture_output=True, text=True
    )
    assert explicit_res.returncode == 0, explicit_res.stdout + explicit_res.stderr
    for grid, content in historical_peaks.items():
        assert (res_dir / f"peak.{grid}.txt").read_text(encoding="utf-8") == content
        assert (res_dir / f"peak.runtime.{grid}.txt").is_file()

    # 3. Standalone run_one.sh writes to log/meshsize and preserves results/peak.18.txt.
    one_res = subprocess.run(
        ["bash", str(mesh_dir / "run_one.sh"), "18", "64"], capture_output=True, text=True
    )
    assert one_res.returncode == 0, one_res.stdout + one_res.stderr
    assert (res_dir / "peak.18.txt").read_text(encoding="utf-8") == historical_peaks["18"]

    # Part B: scripts/run_tests.sh --strict detects tracked-file modifications during a run.
    git_root = tmp_path / "proj_git_tracked_guard"
    (git_root / "examples/verification").mkdir(parents=True)
    (git_root / "examples/studies/meshsize/results").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", git_root / ".venv")

    tracked_peak = git_root / "examples/studies/meshsize/results/peak.18.txt"
    tracked_peak.write_text("PEAK_RSS_MB=49525.3", encoding="utf-8")
    already_dirty = git_root / "notes.txt"
    already_dirty.write_text("v1\n", encoding="utf-8")
    fake_suite = git_root / "examples/verification/seven_group_suite.py"
    fake_suite.write_text("print('ok')\n", encoding="utf-8")

    subprocess.run(["git", "-C", str(git_root), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(git_root), "config", "user.email", "test@local"], check=True)
    subprocess.run(["git", "-C", str(git_root), "config", "user.name", "Tester"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(git_root),
            "add",
            "examples/studies/meshsize/results/peak.18.txt",
            "notes.txt",
            "examples/verification/seven_group_suite.py",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(git_root), "commit", "-q", "-m", "init"], check=True)

    # Pre-existing unstaged edit before run_tests.sh starts should still pass if untouched by the test.
    already_dirty.write_text("v2-preexisting\n", encoding="utf-8")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"
    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(git_root))

    clean_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    clean_out = ansi_re.sub("", clean_res.stdout)
    assert clean_res.returncode == 0, clean_out + clean_res.stderr
    assert "tracked files: clean" in clean_out

    # Test modifying a clean tracked file fails strict mode and names the file.
    fake_suite.write_text(
        "from pathlib import Path\n"
        "p = Path(__file__).resolve().parents[2] / 'examples/studies/meshsize/results/peak.18.txt'\n"
        "p.write_text('PEAK_RSS_MB=607.1', encoding='utf-8')\n",
        encoding="utf-8",
    )
    dirty_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    dirty_out = ansi_re.sub("", dirty_res.stdout)
    assert dirty_res.returncode != 0
    assert "tracked files: DIRTY" in dirty_out
    assert "examples/studies/meshsize/results/peak.18.txt" in dirty_out

    # Test further modifying an already-dirty tracked file is also caught.
    tracked_peak.write_text("PEAK_RSS_MB=49525.3", encoding="utf-8")
    fake_suite.write_text(
        "from pathlib import Path\n"
        "p = Path(__file__).resolve().parents[2] / 'notes.txt'\n"
        "p.write_text('v3-mutated-in-test\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    dirty2_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    dirty2_out = ansi_re.sub("", dirty2_res.stdout)
    assert dirty2_res.returncode != 0
    assert "tracked files: DIRTY" in dirty2_out
    assert "notes.txt" in dirty2_out


def test_periodic_scripts_safe_tmp_cleanup(tmp_path: Path) -> None:
    import os
    import shutil
    import signal
    import time

    def snapshot_tree(root: Path) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for path in sorted(root.rglob("*")):
            rel = str(path.relative_to(root))
            if path.is_symlink():
                items.append((rel, f"L:{os.readlink(path)}"))
            elif path.is_dir():
                items.append((rel, "D"))
            else:
                items.append((rel, f"F:{path.read_text(encoding='utf-8', errors='replace')}"))
        return items

    scripts_to_test = (
        ("refinement", "results/refinement/periodic.sh", "results/refinement/space.py"),
        ("periodic", "results/periodic/suite.sh", "results/periodic/analyze.py"),
    )

    for label, rel_script, rel_analyzer in scripts_to_test:
        fake_root = tmp_path / f"fake_{label}"
        (fake_root / "examples/verification/periodic").mkdir(parents=True)
        (fake_root / Path(rel_script).parent).mkdir(parents=True, exist_ok=True)
        (fake_root / "tmp/protected_dir").mkdir(parents=True)
        (fake_root / "tmp/periodic.PreEx123").mkdir(parents=True)
        (fake_root / "tmp/refine.PreEx456").mkdir(parents=True)
        os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

        shutil.copy2(PROJECT_ROOT / rel_script, fake_root / rel_script)
        forward_stub = fake_root / "examples/verification/periodic/forward.sh"
        analyzer_stub = fake_root / rel_analyzer
        if label == "periodic":
            (fake_root / "results/periodic/report.py").write_text(
                "import sys\nfrom pathlib import Path\nassert Path(sys.argv[1]).is_dir()\n",
                encoding="utf-8",
            )

        # Protected sentinels inside workspace and tmp/ (including pre-existing periodic.* / refine.*)
        protected_ws = fake_root / "protected_workspace.txt"
        protected_ws.write_text("workspace-keep\n", encoding="utf-8")
        (fake_root / "tmp/keep.txt").write_text("tmp-keep\n", encoding="utf-8")
        (fake_root / "tmp/protected_dir/file.txt").write_text("subdir-keep\n", encoding="utf-8")
        (fake_root / "tmp/periodic.PreEx123/keep.txt").write_text(
            "other-task-periodic\n", encoding="utf-8"
        )
        (fake_root / "tmp/refine.PreEx456/keep.txt").write_text(
            "other-task-refine\n", encoding="utf-8"
        )

        baseline_tmp = snapshot_tree(fake_root / "tmp")

        valid_forward = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'parent="${SEM_PERIODIC_WORK_PARENT:-$(cd "$(dirname "$0")/../../.." && pwd)/tmp}"\n'
            'work=$(mktemp -d "$parent/periodic.XXXXXXXX")\n'
            'echo "Output: $work"\n'
        )

        # 1. Normal completion: creates fresh work dirs under parent-owned run dir and cleans everything.
        forward_stub.write_text(valid_forward, encoding="utf-8")
        analyzer_stub.write_text("print('analyzed')\n", encoding="utf-8")
        normal_res = subprocess.run(
            ["bash", str(fake_root / rel_script)], capture_output=True, text=True
        )
        assert normal_res.returncode == 0, normal_res.stdout + normal_res.stderr
        assert snapshot_tree(fake_root / "tmp") == baseline_tmp
        assert protected_ws.read_text(encoding="utf-8") == "workspace-keep\n"

        # 2. Solver/forward failure: preserves exact exit code (42) and original error message, cleans transient dirs.
        forward_stub.write_text(
            "#!/usr/bin/env bash\n"
            'parent="${SEM_PERIODIC_WORK_PARENT:-$(cd "$(dirname "$0")/../../.." && pwd)/tmp}"\n'
            'work=$(mktemp -d "$parent/periodic.XXXXXXXX")\n'
            'echo "Output: $work"\n'
            'echo "SOLVER_FATAL_ERROR_MSG" >&2\n'
            "exit 42\n",
            encoding="utf-8",
        )
        fail_res = subprocess.run(
            ["bash", str(fake_root / rel_script)], capture_output=True, text=True
        )
        assert fail_res.returncode == 42
        assert "SOLVER_FATAL_ERROR_MSG" in fail_res.stderr
        assert snapshot_tree(fake_root / "tmp") == baseline_tmp
        assert protected_ws.read_text(encoding="utf-8") == "workspace-keep\n"

        # 3. Abnormal Output paths (including a sibling dir created mid-step AFTER startup!):
        #    must fail non-zero without deleting any other task's dir, pre-existing dir, or symlink target.
        symlink_path = fake_root / "tmp/periodic.SymLk789"
        midstep_other = fake_root / "tmp/periodic.MidStep9"
        abnormal_payloads = [
            f"echo 'Output: {fake_root}'",
            f"echo 'Output: {fake_root}/tmp/protected_dir'",
            f"echo 'Output: {fake_root}/tmp/periodic.PreEx123'",
            f"echo 'Output: {fake_root}/tmp/protected_dir/../periodic.PreEx123'",
            "echo 'no output line here'",
            f"echo 'Output: {fake_root}/tmp/periodic.PreEx123'\necho 'Output: {fake_root}/tmp/periodic.PreEx123'",
            f"ln -s '{fake_root}/tmp/protected_dir' '{symlink_path}'\necho 'Output: {symlink_path}'",
            (
                f'work=$(mktemp -d "${{SEM_PERIODIC_WORK_PARENT}}/periodic.XXXXXXXX")\n'
                f"mkdir -p '{midstep_other}'\n"
                f"echo 'midstep-other-task' > '{midstep_other}/keep.txt'\n"
                f"echo 'Output: {midstep_other}'"
            ),
        ]
        for payload in abnormal_payloads:
            forward_stub.write_text(f"#!/usr/bin/env bash\n{payload}\n", encoding="utf-8")
            bad_res = subprocess.run(
                ["bash", str(fake_root / rel_script)], capture_output=True, text=True
            )
            assert bad_res.returncode != 0, f"{label}: payload unexpectedly succeeded: {payload}"
            assert bad_res.stderr.strip() != ""
            assert protected_ws.read_text(encoding="utf-8") == "workspace-keep\n"
            assert (fake_root / "tmp/protected_dir/file.txt").read_text(
                encoding="utf-8"
            ) == "subdir-keep\n"
            assert (fake_root / "tmp/periodic.PreEx123/keep.txt").read_text(
                encoding="utf-8"
            ) == "other-task-periodic\n"
            if midstep_other.exists():
                assert (midstep_other / "keep.txt").read_text(
                    encoding="utf-8"
                ) == "midstep-other-task\n"
                shutil.rmtree(midstep_other)
            if symlink_path.is_symlink():
                symlink_path.unlink()
            assert snapshot_tree(fake_root / "tmp") == baseline_tmp

        # 4. Analysis script failure: preserves exact exit code (17) and stderr, cleans owned run dir.
        forward_stub.write_text(valid_forward, encoding="utf-8")
        analyzer_stub.write_text(
            "import sys\nsys.stderr.write('ANALYZE_FAILURE_DETAIL\\n')\nraise SystemExit(17)\n",
            encoding="utf-8",
        )
        ana_res = subprocess.run(
            ["bash", str(fake_root / rel_script)], capture_output=True, text=True
        )
        assert ana_res.returncode == 17
        assert "ANALYZE_FAILURE_DETAIL" in ana_res.stderr
        assert snapshot_tree(fake_root / "tmp") == baseline_tmp

        # 5. Mid-run signal interruptions (INT=130, TERM=143, HUP=129):
        #    cleans own run dir, leaves sibling dirs created post-startup untouched.
        for sig, expected_rc in (
            (signal.SIGINT, 130),
            (signal.SIGTERM, 143),
            (signal.SIGHUP, 129),
        ):
            ready_marker = fake_root / "ready.flag"
            sibling_dir = fake_root / "tmp/periodic.PostSig1"
            analyzer_stub.write_text(
                f"import time\nfrom pathlib import Path\n"
                f"Path({str(ready_marker)!r}).write_text('ready', encoding='utf-8')\n"
                f"time.sleep(30)\n",
                encoding="utf-8",
            )

            def _child_session() -> None:
                os.setsid()
                for reset_sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(reset_sig, signal.SIG_DFL)

            proc = subprocess.Popen(
                ["bash", str(fake_root / rel_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_child_session,
            )
            try:
                deadline = time.monotonic() + 10.0
                while not ready_marker.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert ready_marker.is_file(), f"{label}: analyzer did not reach ready state"
                sibling_dir.mkdir()
                (sibling_dir / "other.txt").write_text("sibling-keep\n", encoding="utf-8")
                os.killpg(proc.pid, sig)
                proc.wait(timeout=10.0)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                if ready_marker.exists():
                    ready_marker.unlink()
            assert proc.returncode == expected_rc
            assert (sibling_dir / "other.txt").read_text(encoding="utf-8") == "sibling-keep\n"
            shutil.rmtree(sibling_dir)
            assert snapshot_tree(fake_root / "tmp") == baseline_tmp
            assert protected_ws.read_text(encoding="utf-8") == "workspace-keep\n"

    # 6. Concurrent two-task execution sharing fake_root/tmp plus stale manifest/npz clearing.
    conc_root = tmp_path / "fake_concurrent"
    (conc_root / "examples/verification/periodic").mkdir(parents=True)
    (conc_root / "results/periodic").mkdir(parents=True)
    (conc_root / "results/refinement").mkdir(parents=True)
    (conc_root / "tmp/periodic.PreConc1").mkdir(parents=True)
    (conc_root / "tmp/periodic.PreConc1/keep.txt").write_text("keep\n", encoding="utf-8")
    os.symlink(PROJECT_ROOT / ".venv", conc_root / ".venv")

    shutil.copy2(
        PROJECT_ROOT / "results/periodic/suite.sh", conc_root / "results/periodic/suite.sh"
    )
    shutil.copy2(
        PROJECT_ROOT / "results/refinement/periodic.sh",
        conc_root / "results/refinement/periodic.sh",
    )
    (conc_root / "examples/verification/periodic/forward.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'parent="${SEM_PERIODIC_WORK_PARENT:-$(cd "$(dirname "$0")/../../.." && pwd)/tmp}"\n'
        'work=$(mktemp -d "$parent/periodic.XXXXXXXX")\n'
        'echo "Output: $work"\n',
        encoding="utf-8",
    )
    executed_periodic = conc_root / "executed_periodic.log"
    executed_refine = conc_root / "executed_refine.log"
    (conc_root / "results/periodic/analyze.py").write_text(
        f"import os, sys\nfrom pathlib import Path\n"
        f"out_dir = Path(os.environ['SEM_PERIODIC_OUT_DIR'])\n"
        f"(out_dir / 'manifest.csv').open('a', encoding='utf-8').write(Path(sys.argv[2]).stem + '\\n')\n"
        f"with open({str(executed_periodic)!r}, 'a', encoding='utf-8') as fh:\n"
        f"    fh.write(Path(sys.argv[2]).stem + '\\n')\n",
        encoding="utf-8",
    )
    (conc_root / "results/periodic/report.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "lines = (Path(sys.argv[1]) / 'manifest.csv').read_text(encoding='utf-8').splitlines()\n"
        "assert len(lines) == 10, f'expected 10 lines, got {len(lines)}'\n",
        encoding="utf-8",
    )
    (conc_root / "results/refinement/space.py").write_text(
        f"import os, sys\nfrom pathlib import Path\n"
        f"out_dir = Path(os.environ['SEM_REFINEMENT_OUT_DIR'])\n"
        f"if len(sys.argv) > 2:\n"
        f"    (out_dir / f'{{sys.argv[2]}}.npz').write_text('fresh', encoding='utf-8')\n"
        f"    with open({str(executed_refine)!r}, 'a', encoding='utf-8') as fh:\n"
        f"        fh.write(sys.argv[2] + '\\n')\n"
        f"else:\n"
        f"    assert len(list(out_dir.glob('*.npz'))) == 24\n",
        encoding="utf-8",
    )

    # Pre-populate historical manifest.csv (all 10 keys) and historical refinement .npz
    stale_manifest = conc_root / "results/periodic/manifest.csv"
    stale_manifest_text = (
        "case,wave,elements,dt_s,steps,frames,solver_s,bytes,status\n"
        + "\n".join(
            f"{w}{p.replace(':', '_')},{w},12,0.00125,1,1,0.1,1,complete"
            for w in ("P", "S")
            for p in ("12:0.00125", "24:0.00125", "48:0.00125", "48:0.0025", "48:0.005")
        )
        + "\n"
    )
    stale_manifest.write_text(stale_manifest_text, encoding="utf-8")
    stale_npz = conc_root / "results/refinement/P8_0.005.npz"
    stale_npz.write_text("historical-keep", encoding="utf-8")

    # Launch both scripts concurrently against the same tmp/
    p1 = subprocess.Popen(
        ["bash", str(conc_root / "results/periodic/suite.sh")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        ["bash", str(conc_root / "results/refinement/periodic.sh")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=30.0)
    out2, err2 = p2.communicate(timeout=30.0)
    assert p1.returncode == 0, out1 + err1
    assert p2.returncode == 0, out2 + err2
    assert len(executed_periodic.read_text(encoding="utf-8").splitlines()) == 10
    assert len(executed_refine.read_text(encoding="utf-8").splitlines()) == 24
    # Historical shared files must NOT be deleted or overwritten.
    assert stale_manifest.read_text(encoding="utf-8") == stale_manifest_text
    assert stale_npz.read_text(encoding="utf-8") == "historical-keep"
    assert sorted(p.name for p in (conc_root / "tmp").iterdir()) == ["periodic.PreConc1"]
    assert (conc_root / "tmp/periodic.PreConc1/keep.txt").read_text(encoding="utf-8") == "keep\n"


def test_periodic_forward_sh_parent_isolation_and_signals(tmp_path: Path) -> None:
    import os
    import shutil
    import signal
    import time

    fake_root = tmp_path / "fake_forward"
    case_dir = fake_root / "examples/verification/periodic"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "preprocess/include").mkdir(parents=True)
    case_dir.mkdir(parents=True)
    (fake_root / "tmp").mkdir(parents=True)

    shutil.copy2(
        PROJECT_ROOT / "examples/verification/periodic/forward.sh", case_dir / "forward.sh"
    )
    (fake_root / "scripts/env.sh").write_text("# stub env\n", encoding="utf-8")
    (case_dir / "config_user.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")

    # 1. Valid SEM_PERIODIC_WORK_PARENT isolates work dir inside parent (not root/tmp).
    custom_parent = tmp_path / "parent_box"
    custom_parent.mkdir()
    (case_dir / "run.py").write_text("print('run_ok')\n", encoding="utf-8")
    env = dict(os.environ, SEM_PERIODIC_WORK_PARENT=str(custom_parent))
    res = subprocess.run(
        ["bash", str(case_dir / "forward.sh")], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert list((fake_root / "tmp").iterdir()) == []
    created = list(custom_parent.iterdir())
    assert len(created) == 1 and created[0].name.startswith("periodic.")
    assert f"Output: {created[0].resolve()}" in res.stdout

    # 2. Symlink SEM_PERIODIC_WORK_PARENT is rejected without modifying target.
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(custom_parent)
    bad_env = dict(os.environ, SEM_PERIODIC_WORK_PARENT=str(sym_parent))
    bad_res = subprocess.run(
        ["bash", str(case_dir / "forward.sh")], env=bad_env, capture_output=True, text=True
    )
    assert bad_res.returncode != 0
    assert "SEM_PERIODIC_WORK_PARENT" in bad_res.stderr

    # 3. Signal interruption (SIGTERM) cleans owned_work inside custom_parent, leaving sibling intact.
    ready_flag = tmp_path / "fwd_ready.flag"
    (case_dir / "run.py").write_text(
        f"import time\nfrom pathlib import Path\n"
        f"Path({str(ready_flag)!r}).write_text('ready', encoding='utf-8')\n"
        f"time.sleep(30)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        ["bash", str(case_dir / "forward.sh")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_flag.is_file()
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)
    assert proc.returncode == 143
    assert list(custom_parent.iterdir()) == created


def test_sls_convergence_ignores_stale_tmp_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    convergence = _load_module(
        "sls_convergence_cache_test", PROJECT_ROOT / "results/sls/convergence.py"
    )
    monkeypatch.setattr(convergence, "PROJECT_ROOT", tmp_path)
    stale_cache = tmp_path / "tmp/sls-conv-cache"
    stale_cache.mkdir(parents=True)
    np.savez(stale_cache / "bulk_pml5.npz", sentinel=np.array([1.0]))

    seen_cache_dirs: list[Path] = []
    seen_work_parents: list[Path | None] = []

    def fake_run_fullspace_case(
        spec: dict[str, object], cache_dir: Path, work_parent: Path | None = None
    ) -> dict[str, np.ndarray]:
        seen_cache_dirs.append(cache_dir)
        seen_work_parents.append(work_parent)
        raise RuntimeError("STOP_AFTER_FIRST_CASE")

    monkeypatch.setattr(convergence, "_require_reference_python", lambda: Path(sys.executable))
    monkeypatch.setattr(convergence, "_run_fullspace_case", fake_run_fullspace_case)

    with pytest.raises(RuntimeError, match="STOP_AFTER_FIRST_CASE"):
        convergence.main(["pml_scan", "--output", str(tmp_path / "out.csv")])

    assert len(seen_cache_dirs) == 1
    assert seen_cache_dirs[0] != stale_cache
    assert seen_work_parents[0] is not None
    # Per-run temporary directory is cleaned up even on exception; stale dir untouched.
    assert not seen_cache_dirs[0].exists()
    assert (stale_cache / "bulk_pml5.npz").is_file()


def test_run_tests_inner_skip_and_zero_tests_detection(tmp_path: Path) -> None:
    import os
    import re

    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    runner = PROJECT_ROOT / "scripts/run_tests.sh"

    fake_root = tmp_path / "proj_skip_detect"
    (fake_root / "examples/verification").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    fake_suite = fake_root / "examples/verification/seven_group_suite.py"
    fake_suite.write_text("print('  [SKIP] simulated_inner_skip')\n", encoding="utf-8")

    env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))
    strict_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--strict"],
        env=env,
        capture_output=True,
        text=True,
    )
    strict_out = ansi_re.sub("", strict_res.stdout)
    assert strict_res.returncode != 0
    assert "SKIP marker reported in log in strict mode" in strict_out

    allow_res = subprocess.run(
        ["bash", str(runner), "--case", "check-seven-group", "--allow-skip"],
        env=env,
        capture_output=True,
        text=True,
    )
    allow_out = ansi_re.sub("", allow_res.stdout)
    assert allow_res.returncode == 0
    assert "[SKIP] check:check-seven-group" in allow_out


def test_periodic_and_refinement_isolated_results_and_concurrency(tmp_path: Path) -> None:
    import os
    import shutil

    fake_root = tmp_path / "proj_isolated_results"
    (fake_root / "examples/verification/periodic").mkdir(parents=True)
    (fake_root / "results/periodic").mkdir(parents=True)
    (fake_root / "results/refinement").mkdir(parents=True)
    (fake_root / "tmp").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    shutil.copy2(
        PROJECT_ROOT / "results/periodic/suite.sh", fake_root / "results/periodic/suite.sh"
    )
    shutil.copy2(
        PROJECT_ROOT / "results/refinement/periodic.sh",
        fake_root / "results/refinement/periodic.sh",
    )
    (fake_root / "examples/verification/periodic/forward.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'parent="${SEM_PERIODIC_WORK_PARENT:-$(cd "$(dirname "$0")/../../.." && pwd)/tmp}"\n'
        'work=$(mktemp -d "$parent/periodic.XXXXXXXX")\n'
        'echo "Output: $work"\n',
        encoding="utf-8",
    )
    (fake_root / "results/periodic/analyze.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "out_dir = Path(os.environ['SEM_PERIODIC_OUT_DIR'])\n"
        "tag = os.environ.get('TEST_RUN_TAG', 'default')\n"
        "key = Path(sys.argv[2]).stem\n"
        "with (out_dir / 'manifest.csv').open('a', encoding='utf-8') as fh:\n"
        "    fh.write(f'{key},{tag}\\n')\n",
        encoding="utf-8",
    )
    (fake_root / "results/periodic/report.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "out_dir = Path(sys.argv[1])\n"
        "expected_tag = os.environ.get('TEST_RUN_TAG', 'default')\n"
        "rows = (out_dir / 'manifest.csv').read_text(encoding='utf-8').splitlines()\n"
        "assert len(rows) == 10, f'expected 10 rows, got {len(rows)}'\n"
        "if expected_tag != 'resume_mixed':\n"
        "    assert all(r.endswith(',' + expected_tag) for r in rows), rows\n"
        "(out_dir / 'convergence.csv').write_text(expected_tag + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (fake_root / "results/refinement/space.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "out_dir = Path(os.environ['SEM_REFINEMENT_OUT_DIR'])\n"
        "tag = os.environ.get('TEST_RUN_TAG', 'default')\n"
        "if len(sys.argv) > 2:\n"
        "    (out_dir / f'{sys.argv[2]}.npz').write_text(tag, encoding='utf-8')\n"
        "else:\n"
        "    files = sorted(out_dir.glob('*.npz'))\n"
        "    assert len(files) == 24, f'expected 24 npz, got {len(files)}'\n"
        "    assert all(p.read_text(encoding='utf-8') == tag for p in files)\n",
        encoding="utf-8",
    )

    # Pre-populate shared historical results in results/periodic/ and results/refinement/
    historical_csvs = {
        "manifest.csv": "P12_0.00125,HISTORICAL\nP24_0.00125,HISTORICAL\n",
        "errors.csv": "HISTORICAL_ERRORS\n",
        "dispersion.csv": "HISTORICAL_DISP\n",
        "energy.csv": "HISTORICAL_ENERGY\n",
        "convergence.csv": "HISTORICAL_CONV\n",
    }
    for name, content in historical_csvs.items():
        (fake_root / "results/periodic" / name).write_text(content, encoding="utf-8")
    historical_npzs = {
        "P8_0.005.npz": "HISTORICAL_NPZ_P8",
        "S24_0.00125.npz": "HISTORICAL_NPZ_S24",
    }
    for name, content in historical_npzs.items():
        (fake_root / "results/refinement" / name).write_text(content, encoding="utf-8")

    # 1. Two concurrent periodic/suite.sh runs get distinct isolated result dirs & never mix data.
    env_a = dict(os.environ, TEST_RUN_TAG="RUN_A")
    env_b = dict(os.environ, TEST_RUN_TAG="RUN_B")
    env_a.pop("SEM_PERIODIC_OUT_DIR", None)
    env_b.pop("SEM_PERIODIC_OUT_DIR", None)
    pa = subprocess.Popen(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pb = subprocess.Popen(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=env_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = pa.communicate(timeout=30.0)
    out_b, err_b = pb.communicate(timeout=30.0)
    assert pa.returncode == 0, out_a + err_a
    assert pb.returncode == 0, out_b + err_b
    periodic_runs = sorted((fake_root / "log/periodic").iterdir())
    assert len(periodic_runs) == 2
    assert {
        (run_dir / "convergence.csv").read_text(encoding="utf-8").strip()
        for run_dir in periodic_runs
    } == {"RUN_A", "RUN_B"}

    # 2. Two concurrent refinement/periodic.sh runs isolate their 24 .npz files and clean up tmp/.
    ra = subprocess.Popen(
        ["bash", str(fake_root / "results/refinement/periodic.sh")],
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rb = subprocess.Popen(
        ["bash", str(fake_root / "results/refinement/periodic.sh")],
        env=env_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rout_a, rerr_a = ra.communicate(timeout=30.0)
    rout_b, rerr_b = rb.communicate(timeout=30.0)
    assert ra.returncode == 0, rout_a + rerr_a
    assert rb.returncode == 0, rout_b + rerr_b
    assert list((fake_root / "tmp").iterdir()) == []

    # 3. Pre-existing historical CSV/NPZ files are completely untouched.
    for name, content in historical_csvs.items():
        assert (fake_root / "results/periodic" / name).read_text(encoding="utf-8") == content
    for name, content in historical_npzs.items():
        assert (fake_root / "results/refinement" / name).read_text(encoding="utf-8") == content

    # 4. Non-resume run into a directory that already has periodic CSVs must fail without deleting them.
    refuse_env = dict(
        os.environ,
        SEM_PERIODIC_RESUME="0",
        SEM_PERIODIC_OUT_DIR=str(fake_root / "results/periodic"),
    )
    refuse_res = subprocess.run(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=refuse_env,
        capture_output=True,
        text=True,
    )
    assert refuse_res.returncode != 0
    assert "refusing to overwrite or mix existing periodic CSV" in refuse_res.stderr
    for name, content in historical_csvs.items():
        assert (fake_root / "results/periodic" / name).read_text(encoding="utf-8") == content

    # 5. Explicit SEM_PERIODIC_RESUME=1 skips completed keys in manifest.csv and finishes the rest.
    resume_dir = tmp_path / "periodic_resume_box"
    resume_dir.mkdir()
    (resume_dir / "manifest.csv").write_text(
        "P12_0.00125,PRIOR\nP24_0.00125,PRIOR\n", encoding="utf-8"
    )
    resume_env = dict(
        os.environ,
        SEM_PERIODIC_RESUME="1",
        SEM_PERIODIC_OUT_DIR=str(resume_dir),
        TEST_RUN_TAG="resume_mixed",
    )
    resume_res = subprocess.run(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=resume_env,
        capture_output=True,
        text=True,
    )
    assert resume_res.returncode == 0, resume_res.stdout + resume_res.stderr
    resumed_rows = (resume_dir / "manifest.csv").read_text(encoding="utf-8").splitlines()
    assert len(resumed_rows) == 10
    assert resumed_rows[:2] == ["P12_0.00125,PRIOR", "P24_0.00125,PRIOR"]
    assert all(row.endswith(",resume_mixed") for row in resumed_rows[2:])


def test_meshsize_run_study_directory_and_cleanup_safety(tmp_path: Path) -> None:
    import os
    import shutil

    def setup_meshsize_tree(root: Path) -> Path:
        mesh_dir = root / "examples/studies/meshsize"
        shared_dir = root / "examples/_shared"
        (mesh_dir / "results").mkdir(parents=True)
        shared_dir.mkdir(parents=True)
        os.symlink(PROJECT_ROOT / ".venv", root / ".venv")
        shutil.copy2(
            PROJECT_ROOT / "examples/studies/meshsize/run_study.sh", mesh_dir / "run_study.sh"
        )
        shutil.copy2(
            PROJECT_ROOT / "examples/studies/meshsize/run_one.sh", mesh_dir / "run_one.sh"
        )
        np.save(mesh_dir / "receivers_fixed.npy", np.zeros((2, 3), dtype=np.float64))
        (shared_dir / "analytical_compare.py").write_text("print('PASSED')\n", encoding="utf-8")
        for grid in ("18", "20", "22", "24", "28"):
            case_dir = mesh_dir / f"fullspace{grid}"
            case_dir.mkdir(parents=True)
            (case_dir / "compare.sh").write_text(
                "#!/bin/bash\nmkdir -p output\n: > output/record_0_0.h5\necho 'complete'\n",
                encoding="utf-8",
            )
        return mesh_dir

    # Caller CWD sentinel output/ directory (would be wiped by an unchecked `cd` + `rm -rf output`).
    cwd_box = tmp_path / "caller_cwd"
    (cwd_box / "output").mkdir(parents=True)
    cwd_sentinel = cwd_box / "output/protected.txt"
    cwd_sentinel.write_text("cwd-keep\n", encoding="utf-8")

    # 1. Missing case directory (fullspace20 absent): immediate abort, no subsequent grid run, CWD safe.
    root_missing = tmp_path / "mesh_missing"
    mesh_missing = setup_meshsize_tree(root_missing)
    (mesh_missing / "output").mkdir()
    (mesh_missing / "output/protected.txt").write_text("mesh-keep\n", encoding="utf-8")
    shutil.rmtree(mesh_missing / "fullspace20")
    res_missing = subprocess.run(
        ["bash", str(mesh_missing / "run_study.sh")], cwd=cwd_box, capture_output=True, text=True
    )
    assert res_missing.returncode != 0
    assert "fullspace20" in res_missing.stderr
    assert "fullspace22" not in res_missing.stdout
    assert cwd_sentinel.read_text(encoding="utf-8") == "cwd-keep\n"
    assert (mesh_missing / "output/protected.txt").read_text(encoding="utf-8") == "mesh-keep\n"

    # 2. Symlink case directory (fullspace18 -> external target): immediate abort, target output untouched.
    root_sym_case = tmp_path / "mesh_sym_case"
    mesh_sym_case = setup_meshsize_tree(root_sym_case)
    ext_target = tmp_path / "ext_case_target"
    (ext_target / "output").mkdir(parents=True)
    (ext_target / "output/do_not_delete.txt").write_text("target-keep\n", encoding="utf-8")
    (ext_target / "compare.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    shutil.rmtree(mesh_sym_case / "fullspace18")
    (mesh_sym_case / "fullspace18").symlink_to(ext_target)
    res_sym_case = subprocess.run(
        ["bash", str(mesh_sym_case / "run_study.sh")], cwd=cwd_box, capture_output=True, text=True
    )
    assert res_sym_case.returncode != 0
    assert (ext_target / "output/do_not_delete.txt").read_text(encoding="utf-8") == "target-keep\n"
    assert cwd_sentinel.read_text(encoding="utf-8") == "cwd-keep\n"

    # Also verify run_one.sh rejects symlink case directory and invalid grid id.
    res_one_sym = subprocess.run(
        ["bash", str(mesh_sym_case / "run_one.sh"), "18", "64"],
        cwd=cwd_box,
        capture_output=True,
        text=True,
    )
    assert res_one_sym.returncode != 0
    assert (ext_target / "output/do_not_delete.txt").read_text(encoding="utf-8") == "target-keep\n"

    # 3. Symlink output directory inside fullspace18: immediate abort, symlink target untouched.
    root_sym_out = tmp_path / "mesh_sym_out"
    mesh_sym_out = setup_meshsize_tree(root_sym_out)
    ext_out = tmp_path / "ext_out_target"
    ext_out.mkdir()
    (ext_out / "keep.txt").write_text("out-keep\n", encoding="utf-8")
    (mesh_sym_out / "fullspace18/output").symlink_to(ext_out)
    res_sym_out = subprocess.run(
        ["bash", str(mesh_sym_out / "run_study.sh")], cwd=cwd_box, capture_output=True, text=True
    )
    assert res_sym_out.returncode != 0
    assert "symlink output" in res_sym_out.stderr
    assert (ext_out / "keep.txt").read_text(encoding="utf-8") == "out-keep\n"

    if os.geteuid() != 0:
        # 4. Unenterable case directory (cd fails): immediate abort, caller CWD output untouched.
        root_nocd = tmp_path / "mesh_nocd"
        mesh_nocd = setup_meshsize_tree(root_nocd)
        locked_case = mesh_nocd / "fullspace18"
        locked_case.chmod(0o000)
        try:
            res_nocd = subprocess.run(
                ["bash", str(mesh_nocd / "run_study.sh")],
                cwd=cwd_box,
                capture_output=True,
                text=True,
            )
            assert res_nocd.returncode != 0
            assert cwd_sentinel.read_text(encoding="utf-8") == "cwd-keep\n"
        finally:
            locked_case.chmod(0o755)

        # 5. Cleanup (rm -rf) failure on read-only output directory: immediate abort, compare.sh not run.
        root_norm = tmp_path / "mesh_norm"
        mesh_norm = setup_meshsize_tree(root_norm)
        ran_flag = root_norm / "compare_ran.flag"
        (mesh_norm / "fullspace18/compare.sh").write_text(
            f"#!/bin/bash\n: > '{ran_flag}'\nexit 0\n", encoding="utf-8"
        )
        locked_out = mesh_norm / "fullspace18/output"
        (locked_out / "sub").mkdir(parents=True)
        (locked_out / "sub/stale.h5").write_text("stale", encoding="utf-8")
        locked_out.chmod(0o555)
        try:
            res_norm = subprocess.run(
                ["bash", str(mesh_norm / "run_study.sh")],
                cwd=cwd_box,
                capture_output=True,
                text=True,
            )
            assert res_norm.returncode != 0
            assert "failed to clean output directory" in res_norm.stderr
            assert not ran_flag.exists()
        finally:
            locked_out.chmod(0o755)


def test_run_tests_same_second_concurrency_isolation(tmp_path: Path) -> None:
    import os
    import re

    runner = PROJECT_ROOT / "scripts/run_tests.sh"
    fake_root = tmp_path / "proj_same_second"
    (fake_root / "examples/verification").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")

    fake_suite = fake_root / "examples/verification/seven_group_suite.py"
    fake_suite.write_text(
        "import os, sys, time\n"
        "time.sleep(0.25)\n"
        "marker = os.environ.get('CONC_MARKER', 'NONE')\n"
        "print(f'MARKER={marker}')\n"
        "if os.environ.get('CONC_FAIL') == '1':\n"
        "    sys.stderr.write(f'FAIL_MARKER={marker}\\n')\n"
        "    raise SystemExit(7)\n",
        encoding="utf-8",
    )

    # 1. --list and --dry-run must not create any run_* directory under log/test_runs/.
    base_env = dict(os.environ, SEM_TEST_PROJECT_ROOT=str(fake_root))
    for flag in ("--list", "--dry-run"):
        res = subprocess.run(
            ["bash", str(runner), "--case", "check-seven-group", flag],
            env=base_env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr
    assert not (fake_root / "log/test_runs").exists()

    # 2. Launch 3 passing runs + 1 failing run simultaneously (same wall-clock second).
    specs = [("RUN_1", "0", 0), ("RUN_2", "0", 0), ("RUN_3", "0", 0), ("RUN_FAIL", "1", 1)]
    procs = []
    for marker, fail_flag, expected_rc in specs:
        env = dict(base_env, CONC_MARKER=marker, CONC_FAIL=fail_flag)
        proc = subprocess.Popen(
            ["bash", str(runner), "--case", "check-seven-group", "--strict"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        procs.append((marker, expected_rc, proc))

    for marker, expected_rc, proc in procs:
        out, err = proc.communicate(timeout=30.0)
        assert proc.returncode == expected_rc, f"{marker}: rc={proc.returncode}\n{out}\n{err}"

    run_dirs = sorted((fake_root / "log/test_runs").iterdir())
    assert len(run_dirs) == 4
    dir_pattern = re.compile(r"^run_\d{8}_\d{6}_[A-Za-z0-9]{6}$")
    seen_markers: set[str] = set()
    for run_dir in run_dirs:
        assert run_dir.is_dir() and dir_pattern.match(run_dir.name), run_dir.name
        summaries = list(run_dir.glob("summary_*.txt"))
        logs = list(run_dir.glob("check_check-seven-group_*.log"))
        assert len(summaries) == 1 and len(logs) == 1
        log_text = logs[0].read_text(encoding="utf-8")
        found = re.findall(r"^MARKER=(RUN_[A-Z0-9]+)$", log_text, flags=re.MULTILINE)
        assert len(found) == 1, log_text
        seen_markers.add(found[0])
        summary_text = summaries[0].read_text(encoding="utf-8")
        if found[0] == "RUN_FAIL":
            assert "[FAIL] check:check-seven-group" in re.sub(r"\x1b\[[0-9;]*m", "", summary_text)
        else:
            assert "[PASS] check:check-seven-group" in re.sub(r"\x1b\[[0-9;]*m", "", summary_text)
    assert seen_markers == {"RUN_1", "RUN_2", "RUN_3", "RUN_FAIL"}


def test_refinement_space_and_periodic_sh_protect_existing_npz_and_concurrency(
    tmp_path: Path,
) -> None:
    import hashlib
    import os
    import shutil

    import h5py

    def make_mini_periodic_work(work_dir: Path, *, nan_disp: bool = False) -> None:
        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        (work_dir / "partitions").mkdir(parents=True, exist_ok=True)
        with h5py.File(work_dir / "config.h5", "w") as cfg:
            sim = cfg.create_group("simulation")
            sim.attrs["periodic_component"] = 0
            sim.attrs["nsteps"] = 3001
            sim.attrs["solver_dt"] = 0.005
            sim.attrs["periodic_amplitude_m"] = 1.0
            sim.attrs["periodic_mode"] = 3
            sim.attrs["periodic_length_m"] = 15000.0
        with h5py.File(work_dir / "output/wavefield_map_0.h5", "w") as wmap:
            wmap.create_dataset(
                "output_cell2output_node", data=np.array([0, 1], dtype=np.int64), compression=None
            )
        with h5py.File(work_dir / "partitions/partition_0.h5", "w") as part:
            grp = part.create_group("field/cell")
            grp.create_dataset(
                "mass", data=np.array([1.0, 1.0], dtype=np.float64), compression=None
            )
            grp.create_dataset(
                "coords",
                data=np.array([[0.0, 0.0, 0.0], [15000.0, 0.0, 0.0]], dtype=np.float64),
                compression=None,
            )
        disp = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float64)
        if nan_disp:
            disp[0, 0, 0] = np.nan
        with h5py.File(work_dir / "output/record_0_3000.h5", "w") as rec:
            rec.create_dataset("displacement", data=disp, compression=None)

    work_ok = tmp_path / "mini_work_ok"
    make_mini_periodic_work(work_ok, nan_disp=False)
    work_nan = tmp_path / "mini_work_nan"
    make_mini_periodic_work(work_nan, nan_disp=True)

    space_script = PROJECT_ROOT / "results/refinement/space.py"

    # 1. Direct space.py writes cleanly into an empty SEM_REFINEMENT_OUT_DIR.
    clean_out = tmp_path / "space_clean_out"
    res_ok = subprocess.run(
        [sys.executable, str(space_script), str(work_ok), "P8_0.005"],
        env=dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(clean_out)),
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert (clean_out / "P8_0.005.npz").is_file()

    # 2. Pre-existing historical NPZ is never overwritten (both env var and --out-dir).
    hist_out = tmp_path / "space_hist_out"
    hist_out.mkdir()
    sentinel_path = hist_out / "P8_0.005.npz"
    sentinel_bytes = b"HISTORICAL_NPZ_BYTES_DO_NOT_TOUCH"
    sentinel_path.write_bytes(sentinel_bytes)
    sentinel_sha = hashlib.sha256(sentinel_bytes).hexdigest()

    res_refuse_env = subprocess.run(
        [sys.executable, str(space_script), str(work_ok), "P8_0.005"],
        env=dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(hist_out)),
        capture_output=True,
        text=True,
    )
    assert res_refuse_env.returncode != 0
    assert "Refusing to overwrite existing refinement NPZ" in res_refuse_env.stderr
    assert hashlib.sha256(sentinel_path.read_bytes()).hexdigest() == sentinel_sha
    assert list(hist_out.glob("*.tmp.npz")) == []

    res_refuse_cli = subprocess.run(
        [sys.executable, str(space_script), "--out-dir", str(hist_out), str(work_ok), "P8_0.005"],
        capture_output=True,
        text=True,
    )
    assert res_refuse_cli.returncode != 0
    assert hashlib.sha256(sentinel_path.read_bytes()).hexdigest() == sentinel_sha

    # 3. Symlink SEM_REFINEMENT_OUT_DIR is rejected without touching target.
    sym_out = tmp_path / "space_sym_out"
    sym_out.symlink_to(hist_out)
    res_sym = subprocess.run(
        [sys.executable, str(space_script), str(work_ok), "S8_0.005"],
        env=dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(sym_out)),
        capture_output=True,
        text=True,
    )
    assert res_sym.returncode != 0
    assert "Refusing symlink" in res_sym.stderr
    assert not (hist_out / "S8_0.005.npz").exists()

    # 4. Abnormal exit (non-finite displacement) leaves no partial NPZ and preserves historical files.
    res_nan = subprocess.run(
        [sys.executable, str(space_script), str(work_nan), "S8_0.005"],
        env=dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(hist_out)),
        capture_output=True,
        text=True,
    )
    assert res_nan.returncode != 0
    assert not (hist_out / "S8_0.005.npz").exists()
    assert list(hist_out.glob("*.tmp.npz")) == []
    assert hashlib.sha256(sentinel_path.read_bytes()).hexdigest() == sentinel_sha

    # 5. Two concurrent space.py processes targeting the exact same key & out_dir:
    #    atomic os.link ensures exactly one succeeds and one fails with zero leftover temp files.
    race_out = tmp_path / "space_race_out"
    race_out.mkdir()
    race_env = dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(race_out))
    sp1 = subprocess.Popen(
        [sys.executable, str(space_script), str(work_ok), "P8_0.005"],
        env=race_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sp2 = subprocess.Popen(
        [sys.executable, str(space_script), str(work_ok), "P8_0.005"],
        env=race_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sp1.communicate(timeout=15.0)
    sp2.communicate(timeout=15.0)
    assert sorted([sp1.returncode == 0, sp2.returncode == 0]) == [False, True]
    assert (race_out / "P8_0.005.npz").is_file()
    assert list(race_out.glob("*.tmp.npz")) == []

    # 6. periodic.sh and suite.sh with explicit shared output dir:
    #    pre-existing NPZ fails immediately before forward.sh; concurrent same-dir runs serialize via lock.
    fake_root = tmp_path / "fake_shared_out_dir"
    (fake_root / "examples/verification/periodic").mkdir(parents=True)
    (fake_root / "results/refinement").mkdir(parents=True)
    (fake_root / "results/periodic").mkdir(parents=True)
    (fake_root / "tmp").mkdir(parents=True)
    os.symlink(PROJECT_ROOT / ".venv", fake_root / ".venv")
    shutil.copy2(
        PROJECT_ROOT / "results/refinement/periodic.sh",
        fake_root / "results/refinement/periodic.sh",
    )
    shutil.copy2(
        PROJECT_ROOT / "results/periodic/suite.sh", fake_root / "results/periodic/suite.sh"
    )
    fwd_ran_flag = fake_root / "forward_ran.flag"
    (fake_root / "examples/verification/periodic/forward.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f": > '{fwd_ran_flag}'\n"
        "sleep 0.02\n"
        'parent="${SEM_PERIODIC_WORK_PARENT:-$(cd "$(dirname "$0")/../../.." && pwd)/tmp}"\n'
        'work=$(mktemp -d "$parent/periodic.XXXXXXXX")\n'
        'echo "Output: $work"\n',
        encoding="utf-8",
    )
    (fake_root / "results/refinement/space.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "out_dir = Path(os.environ['SEM_REFINEMENT_OUT_DIR'])\n"
        "if len(sys.argv) > 2:\n"
        "    (out_dir / f'{sys.argv[2]}.npz').write_text('fresh', encoding='utf-8')\n"
        "else:\n"
        "    assert len(list(out_dir.glob('*.npz'))) == 24\n",
        encoding="utf-8",
    )
    (fake_root / "results/periodic/analyze.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "out_dir = Path(os.environ['SEM_PERIODIC_OUT_DIR'])\n"
        "with (out_dir / 'manifest.csv').open('a', encoding='utf-8') as fh:\n"
        "    fh.write(Path(sys.argv[2]).stem + '\\n')\n",
        encoding="utf-8",
    )
    (fake_root / "results/periodic/report.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert len((Path(sys.argv[1]) / 'manifest.csv').read_text(encoding='utf-8').splitlines()) == 10\n",
        encoding="utf-8",
    )

    # 6a. Pre-existing S24_0.00125.npz in explicit SEM_REFINEMENT_OUT_DIR fails before forward.sh runs.
    pre_npz_dir = tmp_path / "pre_npz_dir"
    pre_npz_dir.mkdir()
    pre_npz_file = pre_npz_dir / "S24_0.00125.npz"
    pre_npz_file.write_bytes(sentinel_bytes)
    res_pre = subprocess.run(
        ["bash", str(fake_root / "results/refinement/periodic.sh")],
        env=dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(pre_npz_dir)),
        capture_output=True,
        text=True,
    )
    assert res_pre.returncode != 0
    assert "refusing to overwrite or mix existing refinement NPZ" in res_pre.stderr
    assert not fwd_ran_flag.exists()
    assert hashlib.sha256(pre_npz_file.read_bytes()).hexdigest() == sentinel_sha
    assert not (pre_npz_dir / ".refine_active.lock").exists()

    # 6b. Two concurrent periodic.sh runs pointing at the SAME empty SEM_REFINEMENT_OUT_DIR:
    #     one succeeds cleanly, the other fails immediately without corrupting the first.
    shared_ref_dir = tmp_path / "shared_ref_dir"
    shared_ref_dir.mkdir()
    ref_env = dict(os.environ, SEM_REFINEMENT_OUT_DIR=str(shared_ref_dir))
    rp1 = subprocess.Popen(
        ["bash", str(fake_root / "results/refinement/periodic.sh")],
        env=ref_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rp2 = subprocess.Popen(
        ["bash", str(fake_root / "results/refinement/periodic.sh")],
        env=ref_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rp1.communicate(timeout=30.0)
    rp2.communicate(timeout=30.0)
    assert sorted([rp1.returncode == 0, rp2.returncode == 0]) == [False, True]
    assert len(list(shared_ref_dir.glob("*.npz"))) == 24
    assert not (shared_ref_dir / ".refine_active.lock").exists()
    assert list((fake_root / "tmp").iterdir()) == []

    # 6c. Two concurrent suite.sh runs pointing at the SAME empty SEM_PERIODIC_OUT_DIR:
    #     one succeeds cleanly, the other fails immediately without mixing manifest.csv.
    shared_per_dir = tmp_path / "shared_per_dir"
    shared_per_dir.mkdir()
    per_env = dict(os.environ, SEM_PERIODIC_RESUME="0", SEM_PERIODIC_OUT_DIR=str(shared_per_dir))
    pp1 = subprocess.Popen(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=per_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pp2 = subprocess.Popen(
        ["bash", str(fake_root / "results/periodic/suite.sh")],
        env=per_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pp1.communicate(timeout=30.0)
    pp2.communicate(timeout=30.0)
    assert sorted([pp1.returncode == 0, pp2.returncode == 0]) == [False, True]
    assert len((shared_per_dir / "manifest.csv").read_text(encoding="utf-8").splitlines()) == 10
    assert not (shared_per_dir / ".periodic_active.lock").exists()
    assert list((fake_root / "tmp").iterdir()) == []
