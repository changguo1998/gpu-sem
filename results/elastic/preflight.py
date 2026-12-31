"""Measure station-only CUDA throughput, excluding startup."""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from .packet import solve


def sample(stop, peaks):
    while not stop.is_set():
        memory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        peaks[0] = max(peaks[0], int(memory.splitlines()[0]))
        children = Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
        resident = 0
        for process in ["self", *children]:
            try:
                status = Path(f"/proc/{process}/status").read_text()
            except FileNotFoundError:
                continue
            for value in re.findall(r"VmRSS:\s+(\d+)", status):
                resident += int(value)
        peaks[1] = max(peaks[1], resident / 1024)
        stop.wait(0.2)


def main(root, runner=solve, cases=None):
    for kind, count, mode in cases or [
        ("canyon", 24, 30),
        ("sphere", 16, "P"),
        ("tilted", 30, "normal"),
    ]:
        peaks = [0, 0]
        stop = threading.Event()
        monitor = threading.Thread(target=sample, args=(stop, peaks))
        monitor.start()
        elapsed = []
        try:
            for steps in (50, 300):
                output = root / f"{kind}-{steps}"
                runner(output, kind, count, mode, steps=steps)
                elapsed.append(
                    float(
                        re.search(r"steps in ([0-9.]+)s", (output / "solver.log").read_text())[1]
                    )
                )
        finally:
            stop.set()
            monitor.join()
        print(kind, "step_ms", (elapsed[1] - elapsed[0]) * 4, "gpu_rss_MiB", peaks, flush=True)
        assert min(peaks) > 0 and elapsed[1] > elapsed[0]


if __name__ == "__main__":
    main(Path(sys.argv[1]))
