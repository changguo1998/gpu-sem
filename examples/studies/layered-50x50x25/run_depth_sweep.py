"""Run the large aligned-interface model at selected source depths."""

import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CASE = Path(__file__).resolve().parent
RESULTS = CASE / "depth_sweep"
DEPTHS_M = (0, 1, 10, 100, 500, 900, 1100)
PYTHON = ROOT / ".venv/bin/python"
PREPROCESS_BUILD = ROOT / "build/preprocess-layered-50x50x25"
PREPROCESS_BIN = PREPROCESS_BUILD / "bin/sem_preprocess"


def _resolve_solver(binary_name: str) -> Path:
    candidates: list[Path] = []
    bin_dir_env = os.environ.get("SEM_BIN_DIR")
    if bin_dir_env:
        candidates.append(Path(bin_dir_env) / binary_name)
    candidates.append(ROOT / "bin" / binary_name)
    candidates.append(ROOT / "bin-debug" / binary_name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return ROOT / "bin" / binary_name


def run(command, log_path, environment, cwd=CASE):
    started = time.monotonic()
    with log_path.open("w") as log:
        subprocess.run(
            command, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    elapsed = time.monotonic() - started
    print(f"{log_path.name}: {elapsed:.1f}s", flush=True)
    return elapsed


def main():
    available_bytes = shutil.disk_usage(ROOT).free
    required_bytes = 360 * 1024**3
    if available_bytes < required_bytes:
        raise RuntimeError(
            f"Need {required_bytes / 1024**3:.0f} GiB free for one run; "
            f"found {available_bytes / 1024**3:.0f} GiB"
        )

    RESULTS.mkdir(exist_ok=True)
    for depth_m in DEPTHS_M:
        destination = RESULTS / f"depth_{depth_m:04d}m"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing case: {destination}")

    environment = dict(os.environ, OMP_NUM_THREADS="8", PYTHONPATH=str(ROOT))
    run(
        [
            "cmake",
            "-S",
            str(ROOT / "preprocess/cpp"),
            "-B",
            str(PREPROCESS_BUILD),
            f"-DSEM_USER_CONFIG={CASE / 'config_user.cpp'}",
            f"-DSEM_RUNTIME_OUTPUT_DIRECTORY={PREPROCESS_BIN.parent}",
        ],
        CASE / "build_configure.log",
        environment,
    )
    run(
        ["cmake", "--build", str(PREPROCESS_BUILD), "--target", "sem_preprocess", "-j8"],
        CASE / "build.log",
        environment,
    )

    for depth_m in DEPTHS_M:
        destination = RESULTS / f"depth_{depth_m:04d}m"
        destination.mkdir()
        run_environment = dict(
            environment, SEM_SOURCE_DEPTH_M="-1" if depth_m == 0 else str(depth_m)
        )
        print(f"START source depth={depth_m} m", flush=True)
        case_started = time.monotonic()

        # Rebuild the topology-only mesh so each preprocessor run starts clean.
        run(
            [str(PYTHON), str(ROOT / "examples/studies/halfspace-50x50x25/mesh_gen.py")],
            destination / "mesh.log",
            run_environment,
        )
        run(
            [
                str(PREPROCESS_BIN),
                "run",
                "model.h5",
                "--N",
                "4",
                "--cfl-safety",
                "0.5",
                "--nx",
                "50",
                "--ny",
                "50",
                "--pml-xmin",
                "5",
                "--pml-xmax",
                "5",
                "--pml-ymin",
                "5",
                "--pml-ymax",
                "5",
                "--pml-zmax",
                "5",
                "--n-ranks",
                "16",
            ],
            destination / "preprocess.log",
            run_environment,
        )

        # Verify that preprocessing stored the requested source coordinate.
        verify_source = (
            "import h5py, numpy as np; "
            "f=h5py.File('config.h5','r'); s=f['source'].attrs; "
            f"expected={depth_m}; actual=float(s['z']); "
            "assert np.isclose(actual, expected), (actual, expected)"
        )
        run([str(PYTHON), "-c", verify_source], destination / "source_check.log", run_environment)
        shutil.copy2(CASE / "config.h5", destination / "config.h5")

        # Run single 3D force vector forward solve with station output.
        (CASE / "output").mkdir(parents=True, exist_ok=True)
        run(
            [str(_resolve_solver("sem_solver_elastic_cuda")), "--output-dir", "output"],
            destination / "forward.log",
            run_environment,
        )
        station_file = CASE / "output" / "stations.h5"
        if not station_file.is_file():
            raise RuntimeError(f"Expected output/stations.h5 at {depth_m} m")
        shutil.copy2(station_file, destination / "stations.h5")
        (destination / "complete.txt").write_text("stations.h5 generated.\n")

        shutil.rmtree(CASE / "output")
        print(
            f"DONE source depth={depth_m} m elapsed={time.monotonic() - case_started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
