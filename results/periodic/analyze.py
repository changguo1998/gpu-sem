"""Reduce single-GPU periodic snapshots one frame at a time."""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent


def _resolve_out_dir(out_dir: Path | None = None) -> Path:
    if out_dir is not None:
        return out_dir.resolve()
    env_dir = os.environ.get("SEM_PERIODIC_OUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return OUT


def norms(values, weights):
    absolute = np.abs(values)
    return np.array([weights @ absolute, np.sqrt(weights @ (values**2)), absolute.max()])


def frame(snapshot, weights, angle, component, amplitude, frequency, time):
    phase = angle - frequency * time
    expected = amplitude * np.cos(phase)
    metrics = []
    fields = []
    for name, reference, scale in [
        ("displacement", expected, amplitude),
        ("velocity", amplitude * frequency * np.sin(phase), amplitude * frequency),
        ("acceleration", -(frequency**2) * expected, amplitude * frequency**2),
    ]:
        values = snapshot[name][0]
        fields.append(values)
        difference = values.copy()
        difference[:, component] -= reference
        denominator = norms(reference, weights)
        for index, axis in enumerate("xyz"):
            divisor = denominator if index == component else scale
            metrics.append([name, axis, *(norms(difference[:, index], weights) / divisor)])
        magnitude = np.sqrt(np.einsum("ij,ij->i", difference, difference))
        metrics.append([name, "all", *(norms(magnitude, weights) / denominator)])

    displacement, velocity, acceleration = fields
    transverse = np.delete(displacement, component, axis=1)
    leakage = (
        np.sqrt(weights @ np.einsum("ij,ij->i", transverse, transverse))
        / norms(expected, weights)[1]
    )
    projection = weights * displacement[:, component]
    coefficient = 2 * complex(projection @ np.cos(phase), -projection @ np.sin(phase))
    kinetic = weights @ np.einsum("ij,ij->i", velocity, velocity)
    # In this source-free undamped problem, K u = -M a.
    potential = -weights @ np.einsum("ij,ij->i", displacement, acceleration)
    return metrics, coefficient, leakage, kinetic, potential


def save(name, header, rows, out_dir: Path | None = None):
    target_dir = _resolve_out_dir(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / (name + ".csv")
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if stream.tell() == 0:
            writer.writerow(header.split())
        writer.writerows(rows)
    with path.open() as stream:
        records = list(csv.reader(stream))
    if records[0] != header.split():
        raise RuntimeError(f"Header mismatch in {path}: {records[0]}")
    if records[-len(rows) :] != [list(map(str, row)) for row in rows]:
        raise RuntimeError(f"Written rows mismatch in {path}")


def analyze(root, log, out_dir: Path | None = None):
    with h5py.File(root / "config.h5") as config:
        settings = dict(config["simulation"].attrs)
    with h5py.File(root / "output/wavefield_map_0.h5") as wavefield_map:
        cell2output_node = np.asarray(
            wavefield_map["output_cell2output_node"], dtype=np.int64
        ).ravel()
        n_output_node = int(wavefield_map.attrs["n_output_node"])
    with h5py.File(root / "partitions/partition_0.h5") as partition:
        cells = partition["field/cell"]
        # Summing element mass contributions assembles shared GLL weights.
        cell_mass = cells["mass"][:].ravel()
        total_mass = cell_mass.sum()
        weights = np.bincount(cell2output_node, weights=cell_mass, minlength=n_output_node)
        weights /= total_mass
        node_x = np.empty(n_output_node, dtype=np.float64)
        node_x[cell2output_node] = cells["coords"][:].reshape(-1, 3)[:, 0]
        angle = node_x * (2 * np.pi * settings["periodic_mode"] / settings["periodic_length_m"])
        component = settings["periodic_component"]
        speed = cells[("vp", "vs")[component]][0, 0, 0, 0]
    frequency = 2 * np.pi * abs(settings["periodic_mode"]) * speed / settings["periodic_length_m"]
    interval = settings["solver_dt"]
    count = settings["nx_elements"]
    wave = "PS"[component]
    key = f"{wave}{count}_{interval}"
    errors, modes, energies = [], [], []
    for step in range(0, settings["nsteps"], settings["snapshot_stride"]):
        time = step * interval
        path = root / "output" / f"record_0_{step}.h5"
        with h5py.File(path) as snapshot:
            metrics, coefficient, leakage, kinetic, potential = frame(
                snapshot,
                weights,
                angle,
                component,
                settings["periodic_amplitude_m"],
                frequency,
                time,
            )
        errors.extend([key, time, *row] for row in metrics)
        if not step:
            initial = coefficient
            energy = kinetic + potential
        phase = np.angle(coefficient / initial)
        modes.append(
            [
                key,
                time,
                abs(coefficient / initial) - 1,
                phase,
                -phase / (frequency * time) if time else "",
                leakage,
            ]
        )
        energies.append(
            [
                key,
                time,
                kinetic * total_mass / 2,
                potential * total_mass / 2,
                (kinetic + potential) / energy - 1,
            ]
        )
    if not (len(modes) == 31 and time == 15):
        raise RuntimeError(f"Unexpected frame count/time: len(modes)={len(modes)}, time={time}")
    seconds = re.search(r"steps in ([\d.]+)s", log.read_text())[1]
    size = sum(item.stat().st_size for item in root.rglob("*.h5"))
    target_dir = _resolve_out_dir(out_dir)
    save("errors", "case time_s field component L1 L2 Linf", errors, out_dir=target_dir)
    save(
        "dispersion",
        "case time_s amplitude_change phase_rad speed_change leakage",
        modes,
        out_dir=target_dir,
    )
    save(
        "energy", "case time_s kinetic_J potential_J relative_change", energies, out_dir=target_dir
    )
    save(
        "manifest",
        "case wave elements dt_s steps frames solver_s bytes status",
        [[key, wave, count, interval, step, len(modes), seconds, size, "complete"]],
        out_dir=target_dir,
    )
    print(key, seconds, errors[-9], modes[-1], energies[-1], flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("log_file", type=Path)
    parser.add_argument("out_dir_pos", nargs="?", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parsed = parser.parse_args(argv)
    out_dir = parsed.out_dir if parsed.out_dir is not None else parsed.out_dir_pos
    analyze(parsed.work_dir, parsed.log_file, out_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
