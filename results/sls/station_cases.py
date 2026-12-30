"""Station-only numerical runs for SLS verification. Run after sourcing scripts/env.sh."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from examples._shared.sem_output import load_station_output
from examples._shared.sls_reference import check_material, modulus

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "examples/verification/finite-q-coupled/config.py"


def execute(directory, *command):
    environment = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
    )
    subprocess.run([str(item) for item in command], cwd=directory, env=environment, check=True)


def prepare(directory, settings):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.py").write_text(TEMPLATE.read_text() + "\n" + settings)
    execute(directory, sys.executable, ROOT / "examples/_shared/mesh_gen.py")
    execute(directory, sys.executable, "-m", "preprocess")
    with h5py.File(directory / "config.h5") as config:
        assert config["output/wavefield"].attrs["enabled"] == 0
        assert config["simulation"].attrs["restart_dt_s"] == 0
        stations = config["output/stations"]
        assert stations.attrs["enabled"] and stations.attrs["precision"] == "float64"
        return config["simulation"].attrs["solver_dt"], stations.attrs["stride"]


def solve(directory, backend, precision, physics="viscoelastic"):
    output = directory / f"{backend}-{precision}"
    output.mkdir()
    cuda = backend == "cuda"
    binary = (
        ROOT
        / ("bin-fp64" if precision == 64 else "bin")
        / f"sem_solver_{physics}_{'cuda' if cuda else 'mpi'}"
    )
    launcher = [] if cuda else ["mpirun", "-n", str(backend)]
    execute(directory, *launcher, binary, "--output-dir", output.absolute())
    assert (
        not any(output.glob("record_*"))
        and not any(output.glob("wavefield_map_*"))
        and not any(output.glob("restart_*"))
    )
    records = load_station_output(output)
    with h5py.File(directory / "config.h5") as config:
        stations = config["output/stations"]
        simulation = config["simulation"].attrs
        indices = np.arange(0, simulation["nsteps"], stations.attrs["stride"])
        np.testing.assert_allclose(records["time_s"], indices * simulation["solver_dt"], atol=1e-9)
        np.testing.assert_allclose(records["coords"], stations["coords"][:])
        assert records["displacement"].dtype == np.float64
    return records


def check_partition(directory, variable):
    with h5py.File(directory / "model.h5") as model:
        fields = model["field/cell"]
        check_material(fields)
        depth = np.clip((fields["coords"][..., 2] - 5000) / 12000, 0, 1)
        stress = fields["tau_sigma"][:]
        for key, target in (
            ("mu", 20 + 20 * depth if variable else 30),
            ("kappa", 60 - 30 * depth if variable else 45),
        ):
            np.testing.assert_allclose(fields["q_" + key][:], target, rtol=1e-12)
            strain = fields["tau_epsilon_" + key][:]
            for frequency in (0.05, 1, 3):
                values = modulus(frequency, stress, strain, 1)
                error = np.max(abs(values.real / values.imag / target - 1))
                print(key, frequency, error)
                assert error <= 0.03
        owners = np.full(len(depth), -1)
        for rank in range(2):
            with h5py.File(directory / f"partitions/partition_{rank}.h5") as partition:
                indices = partition["partition/local_cell_ids"][:]
                owners[indices] = rank
                for key in (
                    "coords",
                    "mu",
                    "lambda",
                    "q_mu",
                    "q_kappa",
                    "tau_sigma",
                    "tau_epsilon_mu",
                    "tau_epsilon_kappa",
                ):
                    np.testing.assert_array_equal(
                        fields[key][:][indices], partition["field/cell/" + key][: len(indices)]
                    )
        assert np.all(owners >= 0)
    with h5py.File(directory / "config.h5") as config:
        source = owners[config["source/cells/cell_ids"][0]]
        receivers = owners[config["output/stations/canonical_cell_ids"][:]]
        print("source, receiver ranks", source, receivers)
        assert len(set(receivers)) == 2
        return receivers != source


def differences(observed, reference):
    np.testing.assert_array_equal(observed["time_s"], reference["time_s"])
    np.testing.assert_array_equal(observed["coords"], reference["coords"])
    np.testing.assert_array_equal(
        observed["strain_station_index"], reference["strain_station_index"]
    )
    results = []
    for key in ("displacement", "stress"):
        target = reference[key]
        ratios = np.linalg.norm(observed[key] - target, axis=(0, 2)) / np.linalg.norm(
            target, axis=(0, 2)
        )
        print(key, ratios, flush=True)
        results.append(ratios)
    return np.array(results)


def production(root):
    settings = """
station_output['fields']=['displacement','stress']
station_output['stations']=[dict(name=f'Q{index}',x_m=position_x,y_m=11500.,z_m=depth)
    for index,(position_x,depth) in enumerate([(6500.,8500.),(12500.,14500.),(16500.,8500.),(19500.,14500.)])]
"""
    cases = {}
    backends = (1, "cuda", 2)
    for variable in (False, True):
        directory = root / ("variable" if variable else "uniform")
        material = (
            """def q_mu(depth): return 20+20*np.clip((depth-5000)/12000,0,1)
def q_kappa(depth): return 60-30*np.clip((depth-5000)/12000,0,1)
"""
            if variable
            else "q_mu=30.0\nq_kappa=45.0\n"
        )
        prepare(directory, settings + material)
        crossing = check_partition(directory, variable)
        cases[variable] = {backend: solve(directory, backend, 64) for backend in backends}
        for backend in backends[1:]:
            print("FP64 backend", variable, backend)
            assert np.all(differences(cases[variable][backend], cases[variable][1]) <= 1e-8)
    for backend in backends:
        print("Q signal", backend, crossing)
        assert np.any(differences(cases[True][backend], cases[False][backend])[:, crossing] > 1e-8)
    for backend in backends:
        print("FP32 vs FP64", backend)
        differences(solve(root / "variable", backend, 32), cases[True][backend])


if __name__ == "__main__":
    destination = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as work:
        production(Path(work))
        for pattern in ("*/config.*", "*/*/stations.h5"):
            for path in Path(work).glob(pattern):
                saved = destination / path.relative_to(work)
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, saved)
