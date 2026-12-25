"""Reduce periodic displacement to x planes and extrapolate in time."""

import sys
from pathlib import Path

import h5py
import numpy as np
from modal import solve

folder = Path(__file__).resolve().parent


def extract(work, key):
    with h5py.File(work / "config.h5") as config:
        settings = dict(config["simulation"].attrs)
    component = settings["periodic_component"]
    step = settings["nsteps"] - 1
    assert step * settings["solver_dt"] == 15
    with h5py.File(work / "output/wavefield_map_0.h5") as wavefield_map:
        cell2output_node = np.asarray(
            wavefield_map["output_cell2output_node"], dtype=np.int64
        ).ravel()
        n_output_node = int(wavefield_map.attrs["n_output_node"])
    with h5py.File(work / "partitions/partition_0.h5") as partition:
        cells = partition["field/cell"]
        cell_mass = cells["mass"][:].ravel()
        mass = np.bincount(cell2output_node, weights=cell_mass, minlength=n_output_node)
        node_x = np.empty(n_output_node, dtype=np.float64)
        node_x[cell2output_node] = cells["coords"][:].reshape(-1, 3)[:, 0]
        x, indices = np.unique(node_x, return_inverse=True)
    with h5py.File(work / "output" / f"record_0_{step}.h5") as snapshot:
        values = snapshot["displacement"][0] / settings["periodic_amplitude_m"]
    weights = np.bincount(indices, weights=mass)
    means = np.column_stack(
        [np.bincount(indices, weights=mass * column) / weights for column in values.T]
    )
    spread = np.max(np.abs(values - means[indices]))
    assert np.isfinite(spread)
    expected = np.zeros_like(means)
    expected[:, component] = np.cos(
        2 * np.pi * settings["periodic_mode"] * x / settings["periodic_length_m"]
    )
    np.savez(
        folder / f"{key}.npz",
        x=x,
        weights=weights / weights.sum(),
        values=means,
        expected=expected,
        spread=spread,
    )
    print(key, spread)


def report():
    print(
        "wave,elements,raw,coarse_extrapolated,fine_extrapolated,change,order,space_only,extrapolation_error,space_order,discrete_difference"
    )
    for wave in "PS":
        previous = previous_space = None
        last = None
        for elements in [8, 12, 16, 24]:
            fields = []
            x = weights = expected = None
            for interval in ["0.005", "0.0025", "0.00125"]:
                with np.load(folder / f"{wave}{elements}_{interval}.npz") as data:
                    if fields:
                        for name, array in [
                            ("x", x),
                            ("weights", weights),
                            ("expected", expected),
                        ]:
                            np.testing.assert_array_equal(data[name], array)
                    x, weights, expected = data["x"], data["weights"], data["expected"]
                    fields.append(data["values"])

            def norm(values):
                return np.sqrt(
                    weights @ np.sum(values**2, axis=1) / (weights @ np.sum(expected**2, axis=1))
                )

            coarse, medium, fine = fields
            first = (4 * medium - coarse) / 3
            second = (4 * fine - medium) / 3
            error = norm(second - expected)
            exact = solve(wave, elements, x)
            difference = max(
                norm(field - solve(wave, elements, x, interval))
                for field, interval in zip(fields, [0.005, 0.0025, 0.00125], strict=True)
            )
            space = norm(exact - expected)
            space_order = (
                np.log(previous_space / space) / np.log(elements / last) if previous_space else ""
            )
            previous_space = space
            order = np.log(previous / error) / np.log(elements / last) if previous else ""
            print(
                wave,
                elements,
                norm(fine - expected),
                norm(first - expected),
                error,
                norm(second - first),
                order,
                space,
                norm(second - exact),
                space_order,
                difference,
                sep=",",
            )
            previous, last = error, elements


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]), sys.argv[2])
    else:
        report()
