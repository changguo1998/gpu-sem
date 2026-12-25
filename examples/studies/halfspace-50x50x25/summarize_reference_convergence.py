"""Summarize cached reference convergence, components, and mixed wave windows."""

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

CASE = Path(__file__).resolve().parent
if str(CASE) not in sys.path:
    sys.path.insert(0, str(CASE))

from check_reference_convergence import metrics  # noqa: E402

DEFAULT_CACHE_DIR = CASE / "depth_sweep/reference_convergence"
DEFAULT_OUTPUT_DIR = CASE / "depth_sweep/summary"
END_TIMES = {2000: 3.5, 5000: 4.5, 8000: 5.5, 11000: 6.5, 14000: 7.3}


def save_csv(output_dir: Path, name: str, rows: list[dict[str, object]]) -> None:
    with (output_dir / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _iter_components(sem_window: np.ndarray, analytical_window: np.ndarray):
    """Yield (label, sem_component, ref_component) for 2D vector or 3D Green tensor arrays."""
    if sem_window.ndim == 2:
        for response in range(3):
            yield "xyz"[response], sem_window[:, response], analytical_window[:, response]
    else:
        for response in range(3):
            for force in range(3):
                label = "xyz"[response] + "xyz"[force]
                yield (
                    label,
                    sem_window[:, response, force],
                    analytical_window[:, response, force],
                )


def _find_gnuplot() -> str | None:
    """Return path to ``gnuplot`` executable if available on ``PATH``."""
    return shutil.which("gnuplot")


def _gnuplot_quote(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _plot_waveforms_gnuplot(
    gnuplot_bin: str,
    svg_path: Path,
    png_path: Path,
    title: str,
    channels: list[tuple[int | tuple[int, int], str]],
    time_s: np.ndarray,
    valid: np.ndarray,
    sem: np.ndarray,
    baseline_reference: np.ndarray,
    finest_reference: np.ndarray,
    finest_refinement: int,
    split_s: float,
) -> None:
    x_values = np.asarray(time_s[valid], dtype=np.float64)
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    if x_max <= x_min:
        x_min -= 1.0
        x_max += 1.0
    n_channels = len(channels)
    finest_label = f"Reference, {50 / finest_refinement:g} ms"

    with tempfile.TemporaryDirectory(prefix="halfspace_waveforms_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        panel_commands: list[str] = [
            "set grid lc rgb '#cccccc' lw 0.5",
            "set border lc rgb '#444444'",
            "set key top right noenhanced font 'DejaVu Sans,8' box lc rgb '#cccccc' opaque",
            f"set multiplot layout {n_channels},1 title {_gnuplot_quote(title)} "
            "noenhanced font 'DejaVu Sans Bold,12'",
        ]
        for channel_index, (selector, label) in enumerate(channels):
            if isinstance(selector, tuple):
                response, force = selector
                sem_trace = sem[valid, response, force]
                baseline_trace = baseline_reference[valid, response, force]
                finest_trace = finest_reference[valid, response, force]
            else:
                sem_trace = sem[valid, selector]
                baseline_trace = baseline_reference[valid, selector]
                finest_trace = finest_reference[valid, selector]
            data_path = temp_dir / f"channel_{channel_index}.dat"
            np.savetxt(
                data_path,
                np.column_stack([x_values, sem_trace, baseline_trace, finest_trace]),
                fmt="%.12g",
            )
            combined = np.concatenate([sem_trace, baseline_trace, finest_trace])
            finite = combined[np.isfinite(combined)]
            if finite.size == 0:
                y_low, y_high = -1.0, 1.0
            else:
                y_low = float(np.min(finite))
                y_high = float(np.max(finite))
                span = y_high - y_low
                if span <= 0.0:
                    padding = 1.0 if y_low == 0.0 else max(abs(y_low) * 0.1, 1.0e-12)
                    y_low -= padding
                    y_high += padding
                else:
                    margin = 0.08 * span
                    y_low -= margin
                    y_high += margin

            panel_commands.append("unset arrow")
            panel_commands.append(
                f"set arrow 1 from {split_s:.12g}, graph 0 to {split_s:.12g}, graph 1 "
                "nohead lc rgb '#888888' lw 0.8 front"
            )
            panel_commands.append(f"set xrange [{x_min:.12g}:{x_max:.12g}]")
            panel_commands.append(f"set yrange [{y_low:.12g}:{y_high:.12g}]")
            panel_commands.append(
                f"set ylabel {_gnuplot_quote(f'displacement_{label} (m)')} noenhanced"
            )
            if channel_index == n_channels - 1:
                panel_commands.append("set xlabel 'Time (s)' noenhanced")
            else:
                panel_commands.append("unset xlabel")
            if channel_index == 0:
                panel_commands.append("set key")
            else:
                panel_commands.append("unset key")
            data_file = _gnuplot_quote(str(data_path))
            panel_commands.append(
                f"plot {data_file} using 1:2 with lines lc rgb '#1f77b4' lw 1.6 "
                "title 'SEM (unchanged)', "
                f"{data_file} using 1:3 with lines lc rgb '#ff7f0e' lw 1.2 dt 2 "
                "title 'Reference, 50 ms', "
                f"{data_file} using 1:4 with lines lc rgb '#2ca02c' lw 1.2 dt 3 "
                f"title {_gnuplot_quote(finest_label)}"
            )
        panel_commands.append("unset multiplot")

        script_lines = [
            "set terminal svg enhanced font 'DejaVu Sans,10' size 800,1000",
            f"set output {_gnuplot_quote(str(svg_path))}",
            *panel_commands,
            "set terminal pngcairo enhanced font 'DejaVu Sans,10' size 960,1200 rounded",
            f"set output {_gnuplot_quote(str(png_path))}",
            *panel_commands,
        ]
        script_path = temp_dir / "waveforms.gp"
        script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
        subprocess.run([gnuplot_bin, str(script_path)], check=True, capture_output=True, text=True)


def _plot_waveforms(
    output_dir: Path,
    cache_dir: Path,
    depth_m: int,
    time_s: np.ndarray,
    valid: np.ndarray,
    sem: np.ndarray,
    baseline_reference: np.ndarray,
    finest_reference: np.ndarray,
    finest_refinement: int,
    split_s: float,
) -> None:
    gnuplot_bin = _find_gnuplot()
    if gnuplot_bin is None and plt is None:
        print(
            f"Skipping waveform plots for depth={depth_m}m "
            "(neither gnuplot nor matplotlib available)"
        )
        return
    if sem.ndim == 2:
        channels = [(idx, "xyz"[idx]) for idx in range(3)]
        title = f"{depth_m} m source depth, 14 km epicentral distance; displacement components"
    else:
        channels = [
            ((response, force), "xyz"[response] + "xyz"[force])
            for response, force in ((0, 0), (0, 2), (2, 0), (2, 2), (1, 1))
        ]
        title = f"{depth_m} m source depth, 14 km epicentral distance; response-force indices"

    suffix = "-1m" if depth_m == 1 else ""
    svg_path = output_dir / f"halfspace-reference-waveforms{suffix}.svg"
    png_path = cache_dir / f"waveforms{suffix}.png"
    if gnuplot_bin is not None:
        _plot_waveforms_gnuplot(
            gnuplot_bin,
            svg_path,
            png_path,
            title,
            channels,
            time_s,
            valid,
            sem,
            baseline_reference,
            finest_reference,
            finest_refinement,
            split_s,
        )
        return

    figure, axes = plt.subplots(
        len(channels), 1, figsize=(8, 10), sharex=True, layout="constrained"
    )
    for axis, (selector, label) in zip(axes, channels):
        if isinstance(selector, tuple):
            response, force = selector
            sem_trace = sem[valid, response, force]
            baseline_trace = baseline_reference[valid, response, force]
            finest_trace = finest_reference[valid, response, force]
        else:
            sem_trace = sem[valid, selector]
            baseline_trace = baseline_reference[valid, selector]
            finest_trace = finest_reference[valid, selector]
        axis.plot(time_s[valid], sem_trace, label="SEM (unchanged)", linewidth=1.5)
        axis.plot(time_s[valid], baseline_trace, label="Reference, 50 ms", linestyle="--")
        axis.plot(
            time_s[valid],
            finest_trace,
            label=f"Reference, {50 / finest_refinement:g} ms",
            linestyle=":",
        )
        axis.axvline(split_s, color="gray", linewidth=0.8)
        axis.set_ylabel(f"displacement_{label} (m)")
        axis.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time (s)")
    figure.savefig(svg_path)
    figure.savefig(png_path, dpi=120)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    cache_dir = args.cache_dir
    output_dir = args.output_dir
    depth_sweep_dir = cache_dir.parent

    npz_files = sorted(cache_dir.glob("depth*_offset*_q*_s*_t*.npz")) if cache_dir.is_dir() else []
    if not npz_files:
        raise FileNotFoundError(
            f"No cached reference convergence files matching depth*_offset*_q*_s*_t*.npz in {cache_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[int, int], list[tuple[int, int, int, Path]]] = {}
    for path in npz_files:
        depth, offset, points, segments, refinement = map(int, re.findall(r"\d+", path.stem))
        groups.setdefault((depth, offset), []).append((refinement, points, segments, path))

    convergence_rows, component_rows, window_rows = [], [], []
    for (depth, offset), entries in sorted(groups.items(), reverse=True):
        entries.sort()
        with np.load(entries[-1][-1]) as finest:
            finest_reference = finest["analytical"]
        baseline_path = cache_dir / f"depth{depth}_offset{offset}_q24_s800_t1.npz"
        with np.load(baseline_path) as baseline:
            baseline_reference = baseline["analytical"]
            baseline_mask = baseline["time"] < END_TIMES[offset]
            baseline_scores = metrics(
                baseline["sem"][baseline_mask], baseline_reference[baseline_mask]
            )
        with (depth_sweep_dir / f"depth_{depth:04d}m" / "metrics.csv").open() as stream:
            published = next(
                row for row in csv.DictReader(stream) if float(row["offset_m"]) == offset
            )
        if published.get("reference_dt_s"):
            with np.load(baseline_path) as baseline:
                saved_refinement = round(
                    float(baseline["time"][1] - baseline["time"][0])
                    / float(published["reference_dt_s"])
                )
            with np.load(
                cache_dir / f"depth{depth}_offset{offset}_q48_s1600_t{saved_refinement}.npz"
            ) as saved:
                baseline_scores = metrics(
                    saved["sem"][baseline_mask], saved["analytical"][baseline_mask]
                )
        for key, archived_key in (
            ("correlation", "correlation"),
            ("scale", "scale"),
            ("fitted_l2", "fitted_relative_l2"),
        ):
            if not np.isclose(
                baseline_scores[key], float(published[archived_key]), rtol=1e-6, atol=1e-9
            ):
                raise ValueError(f"Baseline mismatch at depth={depth}, offset={offset}: {key}")
        for refinement, points, segments, path in entries:
            with np.load(path) as data:
                time_s = data["time"]
                sem = data["sem"].astype(np.float64)
                analytical = data["analytical"]
            if not np.isfinite(sem).all() or not np.isfinite(analytical).all():
                raise ValueError(f"Nonfinite waveform in {path}")
            valid = time_s < END_TIMES[offset]
            identity = dict(
                source_depth_m=depth,
                offset_m=offset,
                quadrature_points=points,
                segments=segments,
                time_refinement=refinement,
            )
            scores = metrics(sem[valid], analytical[valid])
            convergence_rows.append(
                dict(
                    **identity,
                    **scores,
                    change_from_baseline=np.linalg.norm((analytical - baseline_reference)[valid])
                    / np.linalg.norm(baseline_reference[valid]),
                    change_from_finest=np.linalg.norm((analytical - finest_reference)[valid])
                    / np.linalg.norm(finest_reference[valid]),
                )
            )
            if path not in (entries[-1][-1], baseline_path):
                continue

            # Time gating is heuristic: the S and Rayleigh wave packets overlap.
            split_s = 1.0 + np.hypot(offset, depth) / 3000.0 - 0.6
            windows = {
                "full": valid,
                "early_body_dominated": valid & (time_s < split_s),
                "late_S_R_mixed": valid & (time_s >= split_s),
            }
            residual = sem - analytical
            residual_energy = np.sum(residual[valid] ** 2)
            for label, mask in windows.items():
                window_rows.append(
                    dict(
                        **identity,
                        window=label,
                        split_time_s=split_s,
                        **metrics(sem[mask], analytical[mask]),
                        residual_energy_fraction=np.sum(residual[mask] ** 2) / residual_energy,
                    )
                )
            for component_label, component_sem, component_reference in _iter_components(
                sem[valid], analytical[valid]
            ):
                # Do not report unstable relative metrics for theoretical zeros.
                relative_norm = np.linalg.norm(component_reference) / np.linalg.norm(
                    analytical[valid]
                )
                if relative_norm < 1e-8:
                    component_scores = {
                        key: ""
                        for key in (
                            "correlation",
                            "scale",
                            "fitted_l2",
                            "raw_l2",
                            "sem_norm",
                            "reference_norm",
                        )
                    }
                else:
                    component_scores = metrics(component_sem, component_reference)
                component_residual = component_sem - component_reference
                component_rows.append(
                    dict(
                        **identity,
                        component_response_force=component_label,
                        **component_scores,
                        reference_energy_fraction=relative_norm**2,
                        residual_energy_fraction=np.sum(component_residual**2) / residual_energy,
                    )
                )

        print(
            f"depth={depth} offset={offset} finest={entries[-1][:3]} "
            f"fitted_L2={scores['fitted_l2']:.6f} scale={scores['scale']:.6f}"
        )
        if depth in (1, 10) and offset == 14000:
            _plot_waveforms(
                output_dir,
                cache_dir,
                depth,
                time_s,
                valid,
                sem,
                baseline_reference,
                finest_reference,
                entries[-1][0],
                split_s,
            )

    save_csv(output_dir, "halfspace-reference-convergence.csv", convergence_rows)
    save_csv(output_dir, "halfspace-reference-components.csv", component_rows)
    save_csv(output_dir, "halfspace-reference-windows.csv", window_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
