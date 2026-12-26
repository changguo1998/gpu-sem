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
