"""Reduce periodic displacement to x planes and extrapolate in time."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from modal import solve

folder = Path(__file__).resolve().parent


def _resolve_output_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        raw_path = explicit
    else:
        env_dir = os.environ.get("SEM_REFINEMENT_OUT_DIR", "").strip()
        raw_path = Path(env_dir) if env_dir else folder
    if raw_path.is_symlink():
        raise RuntimeError(f"Refusing symlink refinement output directory: {raw_path}")
    if raw_path.exists() and not raw_path.is_dir():
        raise RuntimeError(f"Refinement output path is not a directory: {raw_path}")
    return raw_path.resolve()


def extract(work, key, out_dir: Path | None = None):
    target_dir = _resolve_output_dir(out_dir)
    out_path = target_dir / f"{key}.npz"
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing refinement NPZ: {out_path}")
    with h5py.File(work / "config.h5") as config:
        settings = dict(config["simulation"].attrs)
    component = settings["periodic_component"]
    step = settings["nsteps"] - 1
    if step * settings["solver_dt"] != 15:
        raise RuntimeError(f"Expected final time 15 s, got {step * settings['solver_dt']}")
    with h5py.File(work / "output/wavefield_map_0.h5") as wavefield_map:
        cell2output_node = np.asarray(
            wavefield_map["output_cell2output_node"], dtype=np.int64
        ).ravel()
    with h5py.File(work / "partitions/partition_0.h5") as partition:
        cells = partition["field/cell"]
        cell_mass = cells["mass"][:].ravel()
        cell_x = cells["coords"][:].reshape(-1, 3)[:, 0]
        x, indices = np.unique(cell_x, return_inverse=True)
    with h5py.File(work / "output" / f"record_0_{step}.h5") as snapshot:
        node_values = snapshot["displacement"][0] / settings["periodic_amplitude_m"]
    values = node_values[cell2output_node]
    weights = np.bincount(indices, weights=cell_mass)
    means = np.column_stack(
        [np.bincount(indices, weights=cell_mass * column) / weights for column in values.T]
    )
    spread = np.max(np.abs(values - means[indices]))
    if not np.isfinite(spread):
        raise RuntimeError(f"Non-finite plane spread for {key}")
    expected = np.zeros_like(means)
    expected[:, component] = np.cos(
        2 * np.pi * settings["periodic_mode"] * x / settings["periodic_length_m"]
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=f".{key}.", suffix=".tmp.npz")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(
                stream,
                x=x,
                weights=weights / weights.sum(),
                values=means,
                expected=expected,
                spread=spread,
            )
        os.link(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    print(key, spread)


def report(out_dir: Path | None = None):
    target_dir = _resolve_output_dir(out_dir)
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
                with np.load(target_dir / f"{wave}{elements}_{interval}.npz") as data:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("args", nargs="*")
    parsed = parser.parse_args(argv)
    if len(parsed.args) == 2:
        extract(Path(parsed.args[0]), parsed.args[1], out_dir=parsed.out_dir)
    elif len(parsed.args) == 0:
        report(out_dir=parsed.out_dir)
    else:
        parser.error("Expected either no positional args (report) or <work_dir> <key> (extract)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
