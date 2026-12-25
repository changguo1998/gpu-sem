"""Check record coverage, tabulate observed orders and plot periodic tests."""

import csv
import itertools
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


def read(name):
    with (ROOT / (name + ".csv")).open() as stream:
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
    assert len(cases) == len(expected)
    assert {(row["wave"], int(row["elements"]), float(row["dt_s"])) for row in cases} == expected
    frames = set(itertools.product([row["case"] for row in cases], np.arange(31) / 2))
    for data in [dispersion, energy]:
        assert len(data) == len(frames)
        assert {(row["case"], float(row["time_s"])) for row in data} == frames
    assert len(errors) == 12 * len(frames)
    assert {
        ((row["case"], float(row["time_s"])), row["field"], row["component"]) for row in errors
    } == set(itertools.product(frames, FIELDS, ["x", "y", "z", "all"]))
    for data, columns in [
        (errors, NORMS),
        (dispersion, ["amplitude_change", "phase_rad", "speed_change", "leakage"]),
        (energy, ["kinetic_J", "potential_J", "relative_change"]),
    ]:
        print(
            len(data),
            "records, nonfinite:",
            sum(not np.isfinite(float(row[col])) for row in data for col in columns if row[col]),
        )


def panels(title):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    figure.suptitle(title)
    for axis, wave in zip(axes, "PS"):
        axis.set_title(wave + " 波")
        axis.grid(True, alpha=0.25, which="both")
    return figure, axes


def orders(cases, errors):
    final = {
        (r["case"], r["field"]): r
        for r in errors
        if r["component"] == "all" and float(r["time_s"]) == 15
    }
    with (ROOT / "convergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["study", "coarse", "fine", "field", "norm", "order"])
        for study, title in [("space", "空间"), ("time", "时间")]:
            figure, axes = (
                panels(title + "细化与末帧位移相对误差")
                if plt is not None
                else (None, (None, None))
            )
            spatial = study == "space"
            for axis, wave in zip(axes, "PS"):
                group = [
                    r
                    for r in cases
                    if r["wave"] == wave
                    and (float(r["dt_s"]) == 0.00125 if spatial else int(r["elements"]) == 48)
                ]
                group.sort(key=lambda r: int(r["elements"]) if spatial else -float(r["dt_s"]))
                sizes = [
                    15000 / int(r["elements"]) if spatial else float(r["dt_s"]) * 1000
                    for r in group
                ]
                for field, norm in itertools.product(FIELDS, NORMS):
                    values = [float(final[r["case"], field][norm]) for r in group]
                    if axis is not None and field == "displacement":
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
                if axis is not None:
                    axis.set_xticks(sizes, list(map(str, sizes)))
                    axis.minorticks_off()
                    axis.set_xlabel("单元尺寸（m）" if spatial else "时间步长（ms）")
                    axis.legend()
            if figure is not None:
                figure.savefig(ROOT / (study + ".png"), dpi=150)


def histories(cases, dispersion, energy):
    if plt is None:
        print("Skipping plots (matplotlib not installed)")
        return
    for metric, title in [
        ("phase_rad", "相位差（rad）"),
        ("amplitude_change", "振幅相对变化"),
        ("relative_change", "总能量相对变化"),
        ("leakage", "非物理分量相对 L2"),
    ]:
        figure, axes = panels(title)
        for axis, wave in zip(axes, "PS"):
            for row in cases:
                if row["wave"] != wave:
                    continue
                data = energy if metric == "relative_change" else dispersion
                pairs = sorted(
                    (float(r["time_s"]), float(r[metric]))
                    for r in data
                    if r["case"] == row["case"]
                )
                axis.plot(
                    *zip(*pairs),
                    label="{}³ / {:g} ms".format(row["elements"], float(row["dt_s"]) * 1000),
                )
            axis.set_xlabel("时间（s）")
            axis.legend(fontsize=8)
        figure.savefig(ROOT / (metric + ".png"), dpi=150)


if __name__ == "__main__":
    cases, errors, dispersion, energy = map(read, ["manifest", "errors", "dispersion", "energy"])
    verify(cases, errors, dispersion, energy)
    orders(cases, errors)
    histories(cases, dispersion, energy)
