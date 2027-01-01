"""P4 station-only verification entry points."""

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from results.elastic.preflight import sample

from . import broadband, packet_reference, point_source
from .packet_grid import geometry, simulate
from .packet_scan import jobs


def workload(critical):
    for case, _, options in jobs(critical):
        cells = np.prod(
            geometry(
                case,
                options.get("spacing", 500.0),
                options.get("expanded", False),
                options.get("thickness", 2500.0),
            )[0]
        )
        yield int(cells), round(case.duration / options.get("solver_dt", 0.002)), case, options


def pilot(kind, archive, steps):
    peaks = [0, 0]
    stop = threading.Event()
    monitor = threading.Thread(target=sample, args=(stop, peaks))
    monitor.start()
    try:
        if kind == "distance":
            point_source.point(archive, 9, steps=steps)
        elif kind == "layered":
            point_source.layer(archive, "five_layer", steps=steps)
        else:
            _, _, case, options = max(workload(kind == "critical"), key=lambda item: item[0])
            simulate(case, archive, steps=steps, **options)
    finally:
        stop.set()
        monitor.join()
    assert min(peaks) > 0
    print("peak MiB", *peaks)


def preflight(archive):
    estimates = {}
    for kind in ("packets", "critical", "distance", "layered"):
        elapsed = []
        peaks = []
        sizes = []
        started = time.monotonic()
        for steps in (50, 300):
            destination = archive / f"{kind}-{steps}"
            log = destination.with_suffix(".log")
            with log.open("w") as stream:
                status = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "results.sls.p4",
                        kind,
                        str(destination),
                        str(steps),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            text = log.read_text()
            if status.returncode:
                raise RuntimeError(text[-2500:])
            elapsed.append(float(re.search(r"steps in ([0-9.]+)s", text)[1]))
            peaks.append([float(value) for value in re.search(r"peak MiB (.*)", text)[1].split()])
            sizes.append(int(re.search(r"input bytes (\d+)", text)[1]))
        step_time = (elapsed[1] - elapsed[0]) / 250
        assert step_time > 0
        overhead = (time.monotonic() - started - sum(elapsed)) / 2
        if kind in ("critical", "packets"):
            matrix = list(workload(kind == "critical"))
            count = len(matrix)
            total_steps = sum(item[1] for item in matrix)
        else:
            count, total_steps = (7, 7700) if kind == "distance" else (10, 36000)
        estimates[kind] = dict(
            count=count,
            steps=total_steps,
            step_ms=step_time * 1000,
            overhead_s=overhead,
            peak_mib=np.max(peaks, axis=0).tolist(),
            input_gib=max(sizes) / 2**30,
            seconds_at_largest_mesh=count * overhead + total_steps * step_time,
        )
        print(kind, estimates[kind], flush=True)
        (archive / "pilot.json").write_text(json.dumps(estimates, indent=2))


def main(action, archive):
    archive.mkdir(parents=True, exist_ok=True)
    if action == "reference":
        packet_reference.verify_reference()
        for name in broadband.NAMES:
            broadband.references(archive, name)
    elif action == "distance":
        point_source.distance_scan(archive)
    elif action == "layered":
        point_source.layered_scan(archive)
    else:
        from . import packet_scan

        {
            "packets": packet_scan.reflections,
            "critical": packet_scan.critical,
            "preflight": preflight,
        }[action](archive)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        pilot(sys.argv[1], Path(sys.argv[2]).resolve(), int(sys.argv[3]))
    else:
        main(sys.argv[1], Path(sys.argv[2]).resolve())
