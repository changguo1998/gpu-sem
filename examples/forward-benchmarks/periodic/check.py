"""Check the 12-cubed, 0.1 s periodic smoke test against analytical waves and CPU."""

import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np


def check(root):
    with h5py.File(root / "config.h5") as config:
        settings = dict(config["simulation"].attrs)
    component = settings["periodic_component"]
    mode = (3, -5)[component]
    width = 48
    total_mass = 0.0
    indices, positions = [], []
    records = {step: [] for step in (0, 20)}
    for rank in range(settings["periodic_ranks"]):
        with h5py.File(root / f"partitions/partition_{rank}.h5") as partition:
            fields = partition["field/cell"]
            total_mass += fields["mass"][:].sum()
            cell_coords = fields["coords"][:].reshape(-1, 3)
        with h5py.File(root / f"output/wavefield_map_{rank}.h5") as wavefield_map:
            node_global_ids = np.asarray(wavefield_map["output_node_global_ids"], dtype=np.int64)
            cell2output_node = np.asarray(
                wavefield_map["output_cell2output_node"], dtype=np.int64
            ).ravel()
            n_output_node = int(wavefield_map.attrs["n_output_node"])
        node_positions = np.empty((n_output_node, 3), dtype=np.float64)
        node_positions[cell2output_node] = cell_coords
        np.testing.assert_allclose(
            cell_coords % 15000, node_positions[cell2output_node] % 15000, atol=1e-10, rtol=0
        )
        indices.append(node_global_ids)
        positions.append(node_positions)
        for step, arrays in records.items():
            with h5py.File(root / f"output/record_{rank}_{step}.h5") as snapshot:
                arrays.append(
                    np.stack(
                        [
                            snapshot[name][0]
                            for name in ("displacement", "velocity", "acceleration")
                        ],
                        axis=1,
                    )
                )

    np.testing.assert_allclose(total_mass, 2700 * 15000**3, rtol=1e-13)
    nodes = np.concatenate(indices)
    unique, first = np.unique(nodes, return_index=True)
    np.testing.assert_array_equal(unique, np.arange(width**3))
    positions = np.concatenate(positions) % 15000
    np.testing.assert_allclose(positions, positions[first][nodes], atol=1e-10, rtol=0)
    result = []
    for step, arrays in records.items():
        values = np.concatenate(arrays)
        field = values[first]
        np.testing.assert_allclose(values, field[nodes], rtol=0, atol=1e-16)
        phase = 2 * np.pi * (mode * positions[first, 0] / 15000 - step * 0.005)
        expected = np.zeros_like(field)
        expected[:, :, component] = 1e-6 * np.stack(
            [np.cos(phase), 2 * np.pi * np.sin(phase), -((2 * np.pi) ** 2) * np.cos(phase)], axis=1
        )
        error = np.linalg.norm(field - expected, axis=(0, 2)) / np.linalg.norm(
            expected, axis=(0, 2)
        )
        print(root, step, error)
        limits = [1e-12, 1e-12, 0.05] if step == 0 else [0.002, 0.005, 0.05]
        np.testing.assert_array_less(error, limits)
        result.append(field)
    return np.stack(result)


def smoke():
    runner = [sys.executable, str(Path(__file__).with_name("run.py")), "--duration", "0.1"]
    for option, value, message in [
        ("--dt", "0.1", "CFL limit"),
        ("--output-dt", "0.007", "positive multiples"),
        ("--output-dt", "0.03", "must divide duration"),
    ]:
        result = subprocess.run([*runner, option, value], capture_output=True, text=True)
        if not result.returncode or message not in result.stderr:
            raise RuntimeError(f"Expected {message}: {result.stderr}")
        print("Rejected", option, value, message)
    for wave in ("P", "S"):
        for extra in ([], ["--ranks", "2"], ["--ranks", "3"], ["--backend", "cuda"]):
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                root = Path(directory)
                (root / "parameters").symlink_to(Path.cwd() / "parameters")
                subprocess.run([*runner, "--wave", wave, *extra], cwd=root, check=True)
                field = check(root)
                if not extra:
                    reference = field
                else:
                    compare(reference, field)


def compare(reference, field):
    difference = np.max(np.abs(field - reference))
    print("Maximum absolute difference", difference)
    np.testing.assert_array_less(difference, 1e-16)


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
        sys.exit(0)
    reference = check(Path(sys.argv[1]))
    for path in sys.argv[2:]:
        compare(reference, check(Path(path)))
