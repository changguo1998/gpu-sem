#!/usr/bin/env python3
"""Plot SEM vs reference waveform comparisons, preferring gnuplot.

Output
------
For each available quantity (``displacement``, ``velocity``, ``acceleration``):
* ``compare_<quantity>_raw.png``        -- raw amplitudes
* ``compare_<quantity>_normalized.png`` -- normalized to ``[-1, 1]``

Layouts
-------
* 2D vector arrays ``(nt, 3)``: 1x3 subplot row (``u_x``, ``u_y``, ``u_z``).
* 3D Green tensor arrays ``(nt, 3, 3)``: 3x3 grid (rows: force direction,
  columns: response component).

Backends
--------
``auto`` (default) uses ``gnuplot`` (``pngcairo``) when available and falls back
to optional ``matplotlib`` only if ``gnuplot`` is missing.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

_DIRECTIONS = ("x", "y", "z")
_COMPONENT_LABELS = ("u_x", "u_y", "u_z")
_QUANTITIES = ("displacement", "velocity", "acceleration")
_UNITS = {"displacement": "m", "velocity": "m/s", "acceleration": "m/s²"}

_COLORS = {"reference": "#00008B", "sem": "#d62728"}
_LABELS = {"reference": "Reference", "sem": "SEM"}


def _find_gnuplot() -> str | None:
    """Return path to ``gnuplot`` executable if available on ``PATH``."""
    return shutil.which("gnuplot")


def _format_amplitude(label: str, amplitude: float, unit: str) -> str:
    if amplitude == 0.0:
        return f"{label}: 0.0"
    if abs(amplitude) < 1e-9:
        return f"{label}: {amplitude:.3e} {unit}"
    if abs(amplitude) < 1.0:
        return f"{label}: {amplitude:.6f} {unit}"
    return f"{label}: {amplitude:.3f} {unit}"


def _normalize(series: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float]:
    peak = float(np.max(np.abs(series))) if series.size > 0 else 0.0
    if peak <= 0.0:
        return np.zeros_like(series), 0.0
    return series / peak, peak


def _gnuplot_quote(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _compute_y_range(
    first_series: npt.NDArray[np.float64], second_series: npt.NDArray[np.float64]
) -> tuple[float, float]:
    combined = np.concatenate([np.ravel(first_series), np.ravel(second_series)])
    finite = combined[np.isfinite(combined)]
    if finite.size == 0:
        return -1.0, 1.0
    low = float(np.min(finite))
    high = float(np.max(finite))
    span = high - low
    if span <= 0.0:
        padding = 1.0 if low == 0.0 else max(abs(low) * 0.1, 1.0e-12)
        return low - padding, high + padding
    margin = 0.08 * span
    return low - margin, high + margin


def _render_with_gnuplot(
    time_s: npt.NDArray[np.float64],
    reference_data: npt.NDArray[np.float64],
    sem_data: npt.NDArray[np.float64],
    normalize: bool,
    output_path: Path,
    quantity: str,
    gnuplot_bin: str,
) -> None:
    quantity_label = quantity.capitalize()
    unit = _UNITS.get(quantity, "m")
    is_vector = reference_data.ndim == 2 and sem_data.ndim == 2
    n_rows = 1 if is_vector else 3
    width = 1600
    height = 520 if is_vector else 1150
    mode_title = "Normalized" if normalize else "Raw"
    overall_title = f"{quantity_label} Waveforms -- {mode_title}"

    y_axis_label = f"Normalized {quantity_label.lower()}" if normalize else quantity_label

    with tempfile.TemporaryDirectory(prefix="plot_compare_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        commands: list[str] = [
            f"set terminal pngcairo enhanced font 'DejaVu Sans,10' size {width},{height} rounded",
            f"set output {_gnuplot_quote(str(output_path))}",
            "set datafile separator whitespace",
            "set grid lc rgb '#cccccc' lw 0.5",
            "set border lc rgb '#444444'",
            "set key top left noenhanced font 'DejaVu Sans,8' box lc rgb '#cccccc' opaque",
            f"set multiplot layout {n_rows},3 title {_gnuplot_quote(overall_title)} "
            "noenhanced font 'DejaVu Sans Bold,14'",
        ]

        x_min = float(np.min(time_s))
        x_max = float(np.max(time_s))
        if x_max <= x_min:
            x_min -= 1.0
            x_max += 1.0

        for force_index in range(n_rows):
            force_direction = _DIRECTIONS[force_index]
            for component_index, component_label in enumerate(_COMPONENT_LABELS):
                reference_series = (
                    reference_data[:, component_index]
                    if is_vector
                    else reference_data[:, component_index, force_index]
                )
                sem_series = (
                    sem_data[:, component_index]
                    if is_vector
                    else sem_data[:, component_index, force_index]
                )

                if normalize:
                    reference_plot, reference_peak = _normalize(reference_series)
                    sem_plot, sem_peak = _normalize(sem_series)
                else:
                    reference_plot = reference_series
                    sem_plot = sem_series
                    reference_peak = (
                        float(np.max(np.abs(reference_series)))
                        if reference_series.size > 0
                        else 0.0
                    )
                    sem_peak = float(np.max(np.abs(sem_series))) if sem_series.size > 0 else 0.0

                data_path = temp_dir / f"panel_{force_index}_{component_index}.dat"
                np.savetxt(
                    data_path, np.column_stack([time_s, reference_plot, sem_plot]), fmt="%.12g"
                )

                panel_title = (
                    component_label
                    if is_vector
                    else f"F={force_direction.upper()}, {component_label}"
                )
                y_low, y_high = _compute_y_range(reference_plot, sem_plot)

                commands.append("unset label")
                commands.append(f"set title {_gnuplot_quote(panel_title)} noenhanced")
                commands.append(f"set xrange [{x_min:.12g}:{x_max:.12g}]")
                commands.append(f"set yrange [{y_low:.12g}:{y_high:.12g}]")
                if force_index == n_rows - 1:
                    commands.append("set xlabel 'Time (s)' noenhanced")
                else:
                    commands.append("unset xlabel")
                if component_index == 0:
                    commands.append(f"set ylabel {_gnuplot_quote(y_axis_label)} noenhanced")
                else:
                    commands.append("unset ylabel")

                label_index = 1
                y_position = 0.94
                if reference_peak > 0.0:
                    ref_text = _format_amplitude("Ref", reference_peak, unit)
                    commands.append(
                        f"set label {label_index} {_gnuplot_quote(ref_text)} "
                        f"at graph 0.98,{y_position:.2f} right front noenhanced "
                        "font 'DejaVu Sans Mono,8' boxed"
                    )
                    label_index += 1
                    y_position -= 0.10
                if sem_peak > 0.0:
                    sem_text = _format_amplitude("SEM", sem_peak, unit)
                    commands.append(
                        f"set label {label_index} {_gnuplot_quote(sem_text)} "
                        f"at graph 0.98,{y_position:.2f} right front noenhanced "
                        "font 'DejaVu Sans Mono,8' boxed"
                    )

                data_file = _gnuplot_quote(str(data_path))
                commands.append(
                    f"plot {data_file} using 1:2 with lines lc rgb '{_COLORS['reference']}' "
                    f"lw 1.6 title '{_LABELS['reference']}', "
                    f"{data_file} using 1:3 with lines lc rgb '{_COLORS['sem']}' "
                    f"lw 1.2 title '{_LABELS['sem']}'"
                )

        commands.append("unset multiplot")
        script_path = temp_dir / "plot.gp"
        script_path.write_text("\n".join(commands) + "\n", encoding="utf-8")
        subprocess.run([gnuplot_bin, str(script_path)], check=True, capture_output=True, text=True)


def _render_with_matplotlib(
    time_s: npt.NDArray[np.float64],
    reference_data: npt.NDArray[np.float64],
    sem_data: npt.NDArray[np.float64],
    normalize: bool,
    output_path: Path,
    quantity: str,
) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is not installed")
    quantity_label = quantity.capitalize()
    unit = _UNITS.get(quantity, "m")
    is_vector = reference_data.ndim == 2 and sem_data.ndim == 2
    if is_vector:
        figure, axes_row = plt.subplots(1, 3, figsize=(14, 4), sharex=True, sharey=False)
        axes = np.asarray(axes_row).reshape(1, 3)
        n_rows = 1
    else:
        figure, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=False)
        n_rows = 3
    mode_title = "Normalized" if normalize else "Raw"
    figure.suptitle(f"{quantity_label} Waveforms -- {mode_title}", fontsize=14, fontweight="bold")

    for force_index in range(n_rows):
        force_direction = _DIRECTIONS[force_index]
        for component_index, component_label in enumerate(_COMPONENT_LABELS):
            axis = axes[force_index, component_index]
            reference_series = (
                reference_data[:, component_index]
                if is_vector
                else reference_data[:, component_index, force_index]
            )
            sem_series = (
                sem_data[:, component_index]
                if is_vector
                else sem_data[:, component_index, force_index]
            )
            if normalize:
                reference_plot, reference_peak = _normalize(reference_series)
                sem_plot, sem_peak = _normalize(sem_series)
            else:
                reference_plot = reference_series
                sem_plot = sem_series
                reference_peak = (
                    float(np.max(np.abs(reference_series))) if reference_series.size > 0 else 0.0
                )
                sem_peak = float(np.max(np.abs(sem_series))) if sem_series.size > 0 else 0.0

            axis.plot(
                time_s,
                reference_plot,
                color=_COLORS["reference"],
                lw=1.0,
                label=_LABELS["reference"],
            )
            axis.plot(time_s, sem_plot, color=_COLORS["sem"], lw=0.8, label=_LABELS["sem"])

            y_position = 0.96
            for label, peak in (("Ref", reference_peak), ("SEM", sem_peak)):
                if peak > 0.0:
                    axis.text(
                        0.98,
                        y_position,
                        _format_amplitude(label, peak, unit),
                        transform=axis.transAxes,
                        fontsize=7,
                        verticalalignment="center",
                        horizontalalignment="right",
                        fontfamily="monospace",
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            facecolor="white",
                            edgecolor="gray",
                            alpha=0.8,
                        ),
                    )
                    y_position -= 0.11

            panel_title = (
                component_label if is_vector else f"F={force_direction.upper()}, {component_label}"
            )
            axis.set_title(panel_title, fontsize=9)
            axis.grid(True, alpha=0.25)
            if force_index == n_rows - 1:
                axis.set_xlabel("Time (s)", fontsize=8)
            if component_index == 0:
                axis.set_ylabel(
                    f"Normalized {quantity_label.lower()}" if normalize else quantity_label,
                    fontsize=8,
                )

    handles = [
        plt.Line2D([0], [0], color=_COLORS[key], lw=1.5, label=_LABELS[key])
        for key in ("reference", "sem")
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, fontsize=10)
    figure.tight_layout(rect=[0, 0.03, 1, 0.97])
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _select_backend(requested: str) -> tuple[str, str | None]:
    gnuplot_bin = _find_gnuplot()
    if requested == "gnuplot":
        if gnuplot_bin is None:
            raise RuntimeError("gnuplot backend requested, but gnuplot is not on PATH")
        return "gnuplot", gnuplot_bin
    if requested == "matplotlib":
        if plt is None:
            raise RuntimeError("matplotlib backend requested, but matplotlib is not installed")
        return "matplotlib", None
    if gnuplot_bin is not None:
        return "gnuplot", gnuplot_bin
    if plt is not None:
        return "matplotlib", None
    raise RuntimeError("Neither gnuplot nor matplotlib is available for plotting")


def _load_quantity(
    data: np.lib.npyio.NpzFile, quantity: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    reference_key = f"reference_{quantity}"
    sem_key = f"sem_{quantity}"
    if reference_key in data and sem_key in data:
        return (
            np.asarray(data[reference_key], dtype=np.float64),
            np.asarray(data[sem_key], dtype=np.float64),
        )
    return None


def build_parser(default_input: Path = Path("lamb_comparison.npz")) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot SEM vs reference waveform comparison (prefers gnuplot)."
    )
    parser.add_argument(
        "--input", type=Path, default=default_input, help=f"Input .npz (default: {default_input})"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory for PNGs (default: current dir)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "gnuplot", "matplotlib"),
        default="auto",
        help="Plotting backend (default: auto -> gnuplot, then matplotlib)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Accepted for compatibility (outputs are always written headlessly)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None, *, default_input: Path = Path("lamb_comparison.npz")
) -> int:
    parser = build_parser(default_input=default_input)
    args = parser.parse_args(argv)

    backend_name, gnuplot_bin = _select_backend(args.backend)
    print(f"Loading {args.input} (backend: {backend_name}) ...")
    data = np.load(args.input, allow_pickle=False)

    time_s = np.asarray(data["time"], dtype=np.float64)
    print(f"  time: {len(time_s)} steps [{time_s[0]:.3f}, {time_s[-1]:.3f}] s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Generating plots ...")

    for quantity in _QUANTITIES:
        pair = _load_quantity(data, quantity)
        if pair is None:
            print(f"  {quantity}: data not available in .npz, skipping")
            continue
        reference_data, sem_data = pair
        print(f"  {quantity}: reference={reference_data.shape}, sem={sem_data.shape}")

        for normalize, suffix in ((False, "raw"), (True, "normalized")):
            output_path = args.output_dir / f"compare_{quantity}_{suffix}.png"
            if backend_name == "gnuplot":
                assert gnuplot_bin is not None
                _render_with_gnuplot(
                    time_s,
                    reference_data,
                    sem_data,
                    normalize=normalize,
                    output_path=output_path,
                    quantity=quantity,
                    gnuplot_bin=gnuplot_bin,
                )
            else:
                _render_with_matplotlib(
                    time_s,
                    reference_data,
                    sem_data,
                    normalize=normalize,
                    output_path=output_path,
                    quantity=quantity,
                )
            print(f"  Saved {output_path}")

    print("\nAll plots saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
