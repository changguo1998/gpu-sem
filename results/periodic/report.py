"""Check record coverage, tabulate observed orders and plot periodic tests."""

import argparse
import csv
import itertools
import os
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
except ImportError:
    plt = None

ROOT = Path(__file__).resolve().parent
if plt is not None:
    plt.rcParams.update({"font.family": "LXGW WenKai", "axes.unicode_minus": False})
FIELDS = ["displacement", "velocity", "acceleration"]
NORMS = ["L1", "L2", "Linf"]


def _find_gnuplot() -> str | None:
    """Return path to ``gnuplot`` executable if available on ``PATH``."""
    return shutil.which("gnuplot")


def _gnuplot_quote(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _guard_range(values: list[float], *, log_scale: bool = False) -> tuple[float, float]:
    finite = [value for value in values if np.isfinite(value) and (not log_scale or value > 0.0)]
    if not finite:
        return (1.0e-12, 1.0) if log_scale else (-1.0, 1.0)
    low = min(finite)
    high = max(finite)
    if high <= low:
        if log_scale:
            return low * 0.5, high * 2.0
        padding = 1.0 if low == 0.0 else max(abs(low) * 0.1, 1.0e-12)
        return low - padding, high + padding
    if log_scale:
        return low * 0.7, high * 1.4
    margin = 0.08 * (high - low)
    return low - margin, high + margin


def _resolve_root_dir(out_dir: Path | None = None) -> Path:
    if out_dir is not None:
        return out_dir.resolve()
    env_dir = os.environ.get("SEM_PERIODIC_OUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return ROOT


def read(name, out_dir: Path | None = None):
    target_dir = _resolve_root_dir(out_dir)
    with (target_dir / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def verify(cases, errors, dispersion, energy):
    expected = {
        (wave, count, interval)
        for wave in "PS"
        for count, interval in [
            (12, 0.00125),
            (24, 0.00125),
            (48, 0.00125),
            (48, 0.0025),
            (48, 0.005),
        ]
    }
    if len(cases) != len(expected):
        raise RuntimeError(f"Expected {len(expected)} cases, got {len(cases)}")
    if {(row["wave"], int(row["elements"]), float(row["dt_s"])) for row in cases} != expected:
        raise RuntimeError("Periodic case manifest does not match expected matrix")
    frames = set(itertools.product([row["case"] for row in cases], np.arange(31) / 2))
    for data in [dispersion, energy]:
        if len(data) != len(frames):
            raise RuntimeError(f"Expected {len(frames)} records, got {len(data)}")
        if {(row["case"], float(row["time_s"])) for row in data} != frames:
            raise RuntimeError("Periodic frame coverage mismatch")
    if len(errors) != 12 * len(frames):
        raise RuntimeError(f"Expected {12 * len(frames)} error records, got {len(errors)}")
    if {
        ((row["case"], float(row["time_s"])), row["field"], row["component"]) for row in errors
    } != set(itertools.product(frames, FIELDS, ["x", "y", "z", "all"])):
        raise RuntimeError("Periodic error record coverage mismatch")
    for data, columns in [
        (errors, NORMS),
        (dispersion, ["amplitude_change", "phase_rad", "speed_change", "leakage"]),
        (energy, ["kinetic_J", "potential_J", "relative_change"]),
    ]:
        nonfinite_count = sum(
            not np.isfinite(float(row[col])) for row in data for col in columns if row[col]
        )
        print(len(data), "records, nonfinite:", nonfinite_count)
        if nonfinite_count > 0:
            raise RuntimeError(f"Found {nonfinite_count} non-finite values in periodic records")


def panels(title):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    figure.suptitle(title)
    for axis, wave in zip(axes, "PS"):
        axis.set_title(wave + " 波")
        axis.grid(True, alpha=0.25, which="both")
    return figure, axes


def _plot_orders_gnuplot(
    gnuplot_bin: str,
    output_path: Path,
    title: str,
    xlabel: str,
    panel_series: dict[str, tuple[list[float], dict[str, list[float]]]],
) -> None:
    with tempfile.TemporaryDirectory(prefix="periodic_orders_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        commands = [
            "set terminal pngcairo enhanced font 'LXGW WenKai Mono,10' size 1100,440 rounded",
            f"set output {_gnuplot_quote(str(output_path))}",
            "set grid lc rgb '#cccccc' lw 0.5",
            "set border lc rgb '#444444'",
            "set logscale xy",
            "set key noenhanced font 'LXGW WenKai Mono,9'",
            f"set multiplot layout 1,2 title {_gnuplot_quote(title)} noenhanced "
            "font 'LXGW WenKai Mono,12'",
        ]
        point_types = {"L1": 7, "L2": 5, "Linf": 9}
        colors = {"L1": "#1f77b4", "L2": "#ff7f0e", "Linf": "#2ca02c"}
        for wave in "PS":
            sizes, norm_values = panel_series[wave]
            all_y: list[float] = []
            plot_parts: list[str] = []
            for norm in NORMS:
                pairs = [
                    (size, value)
                    for size, value in zip(sizes, norm_values[norm])
                    if np.isfinite(size) and size > 0.0 and np.isfinite(value) and value > 0.0
                ]
                if not pairs:
                    continue
                data_path = temp_dir / f"{wave}_{norm}.dat"
                np.savetxt(data_path, np.asarray(pairs, dtype=np.float64), fmt="%.12g")
                all_y.extend(value for _, value in pairs)
                plot_parts.append(
                    f"{_gnuplot_quote(str(data_path))} using 1:2 with linespoints "
                    f"pt {point_types[norm]} ps 0.9 lw 1.6 lc rgb '{colors[norm]}' "
                    f"title {_gnuplot_quote(norm)}"
                )
            x_low, x_high = _guard_range(sizes, log_scale=True)
            y_low, y_high = _guard_range(all_y, log_scale=True)
            xtics = ", ".join(
                f"{_gnuplot_quote(f'{size:g}')} {size:.12g}" for size in sorted(sizes)
            )
            commands.extend(
                [
                    f"set title {_gnuplot_quote(wave + ' 波')} noenhanced",
                    f"set xlabel {_gnuplot_quote(xlabel)} noenhanced",
                    "set ylabel '相对误差' noenhanced",
                    f"set xrange [{x_low:.12g}:{x_high:.12g}]",
                    f"set yrange [{y_low:.12g}:{y_high:.12g}]",
                    f"set xtics ({xtics})",
                ]
            )
            if plot_parts:
                commands.append("plot " + ", ".join(plot_parts))
            else:
                commands.append("plot 1/0 notitle")
        commands.append("unset multiplot")
        script_path = temp_dir / "orders.gp"
        script_path.write_text("\n".join(commands) + "\n", encoding="utf-8")
        subprocess.run([gnuplot_bin, str(script_path)], check=True, capture_output=True, text=True)


def _plot_histories_gnuplot(
    gnuplot_bin: str,
    output_path: Path,
    title: str,
    panel_curves: dict[str, list[tuple[str, list[tuple[float, float]]]]],
) -> None:
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    with tempfile.TemporaryDirectory(prefix="periodic_history_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        commands = [
            "set terminal pngcairo enhanced font 'LXGW WenKai Mono,10' size 1100,440 rounded",
            f"set output {_gnuplot_quote(str(output_path))}",
            "set grid lc rgb '#cccccc' lw 0.5",
            "set border lc rgb '#444444'",
            "unset logscale",
            "set key noenhanced font 'LXGW WenKai Mono,8'",
            f"set multiplot layout 1,2 title {_gnuplot_quote(title)} noenhanced "
            "font 'LXGW WenKai Mono,12'",
        ]
        for wave in "PS":
            curves = panel_curves[wave]
            all_x: list[float] = []
            all_y: list[float] = []
            plot_parts: list[str] = []
            for curve_index, (label, pairs) in enumerate(curves):
                if not pairs:
                    continue
                data_path = temp_dir / f"{wave}_{curve_index}.dat"
                np.savetxt(data_path, np.asarray(pairs, dtype=np.float64), fmt="%.12g")
                all_x.extend(pair[0] for pair in pairs)
                all_y.extend(pair[1] for pair in pairs)
                color = palette[curve_index % len(palette)]
                plot_parts.append(
                    f"{_gnuplot_quote(str(data_path))} using 1:2 with lines "
                    f"lw 1.4 lc rgb '{color}' title {_gnuplot_quote(label)}"
                )
            x_low, x_high = _guard_range(all_x)
            y_low, y_high = _guard_range(all_y)
            commands.extend(
                [
                    f"set title {_gnuplot_quote(wave + ' 波')} noenhanced",
                    "set xlabel '时间（s）' noenhanced",
                    "unset ylabel",
                    f"set xrange [{x_low:.12g}:{x_high:.12g}]",
                    f"set yrange [{y_low:.12g}:{y_high:.12g}]",
                ]
            )
            if plot_parts:
                commands.append("plot " + ", ".join(plot_parts))
            else:
                commands.append("plot 1/0 notitle")
        commands.append("unset multiplot")
        script_path = temp_dir / "history.gp"
        script_path.write_text("\n".join(commands) + "\n", encoding="utf-8")
        subprocess.run([gnuplot_bin, str(script_path)], check=True, capture_output=True, text=True)


def orders(cases, errors, out_dir: Path | None = None):
    target_dir = _resolve_root_dir(out_dir)
    final = {
        (row["case"], row["field"]): row
        for row in errors
        if row["component"] == "all" and float(row["time_s"]) == 15
    }
    gnuplot_bin = _find_gnuplot()
    use_matplotlib = gnuplot_bin is None and plt is not None

    with (target_dir / "convergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["study", "coarse", "fine", "field", "norm", "order"])
        for study, title in [("space", "空间"), ("time", "时间")]:
            spatial = study == "space"
            xlabel = "单元尺寸（m）" if spatial else "时间步长（ms）"
            panel_series: dict[str, tuple[list[float], dict[str, list[float]]]] = {}
            figure, axes = (
                panels(title + "细化与末帧位移相对误差")
                if use_matplotlib
                else (None, (None, None))
            )
            for axis, wave in zip(axes, "PS"):
                group = [
                    row
                    for row in cases
                    if row["wave"] == wave
                    and (float(row["dt_s"]) == 0.00125 if spatial else int(row["elements"]) == 48)
                ]
                group.sort(
                    key=lambda row: int(row["elements"]) if spatial else -float(row["dt_s"])
                )
                sizes = [
                    15000 / int(row["elements"]) if spatial else float(row["dt_s"]) * 1000
                    for row in group
                ]
                displacement_series: dict[str, list[float]] = {}
                for field, norm in itertools.product(FIELDS, NORMS):
                    values = [float(final[row["case"], field][norm]) for row in group]
                    if field == "displacement":
                        displacement_series[norm] = values
                        if axis is not None:
                            axis.loglog(sizes, values, "o-", label=norm)
                    for index, order in enumerate(-np.diff(np.log2(values))):
                        writer.writerow(
                            [
                                study,
                                group[index]["case"],
                                group[index + 1]["case"],
                                field,
                                norm,
                                order,
                            ]
                        )
                panel_series[wave] = (sizes, displacement_series)
                if axis is not None:
                    axis.set_xticks(sizes, list(map(str, sizes)))
                    axis.minorticks_off()
                    axis.set_xlabel(xlabel)
                    axis.legend()
            if gnuplot_bin is not None:
                _plot_orders_gnuplot(
                    gnuplot_bin,
                    target_dir / (study + ".png"),
                    title + "细化与末帧位移相对误差",
                    xlabel,
                    panel_series,
                )
            elif figure is not None:
                figure.savefig(target_dir / (study + ".png"), dpi=150)


def histories(cases, dispersion, energy, out_dir: Path | None = None):
    target_dir = _resolve_root_dir(out_dir)
    gnuplot_bin = _find_gnuplot()
    if gnuplot_bin is None and plt is None:
        print("Skipping plots (neither gnuplot nor matplotlib available)")
        return
    for metric, title in [
        ("phase_rad", "相位差（rad）"),
        ("amplitude_change", "振幅相对变化"),
        ("relative_change", "总能量相对变化"),
        ("leakage", "非物理分量相对 L2"),
    ]:
        data = energy if metric == "relative_change" else dispersion
        if gnuplot_bin is not None:
            panel_curves: dict[str, list[tuple[str, list[tuple[float, float]]]]] = {}
            for wave in "PS":
                curves: list[tuple[str, list[tuple[float, float]]]] = []
                for row in cases:
                    if row["wave"] != wave:
                        continue
                    pairs = sorted(
                        (float(entry["time_s"]), float(entry[metric]))
                        for entry in data
                        if entry["case"] == row["case"]
                    )
                    label = "{}³ / {:g} ms".format(row["elements"], float(row["dt_s"]) * 1000)
                    curves.append((label, pairs))
                panel_curves[wave] = curves
            _plot_histories_gnuplot(
                gnuplot_bin, target_dir / (metric + ".png"), title, panel_curves
            )
            continue

        figure, axes = panels(title)
        for axis, wave in zip(axes, "PS"):
            for row in cases:
                if row["wave"] != wave:
                    continue
                pairs = sorted(
                    (float(entry["time_s"]), float(entry[metric]))
                    for entry in data
                    if entry["case"] == row["case"]
                )
                axis.plot(
                    *zip(*pairs),
                    label="{}³ / {:g} ms".format(row["elements"], float(row["dt_s"]) * 1000),
                )
            axis.set_xlabel("时间（s）")
            axis.legend(fontsize=8)
        figure.savefig(target_dir / (metric + ".png"), dpi=150)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir_pos", nargs="?", type=Path, default=None)
    parser.add_argument("--dir", "--out-dir", dest="out_dir", type=Path, default=None)
    parsed = parser.parse_args(argv)
    target_dir = parsed.out_dir if parsed.out_dir is not None else parsed.out_dir_pos
    cases, errors, dispersion, energy = (
        read(name, out_dir=target_dir) for name in ("manifest", "errors", "dispersion", "energy")
    )
    verify(cases, errors, dispersion, energy)
    orders(cases, errors, out_dir=target_dir)
    histories(cases, dispersion, energy, out_dir=target_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
