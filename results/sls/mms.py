"""Run the 3-D SLS manufactured solution against FP64 production libraries."""

import os
import subprocess
from pathlib import Path

import numpy as np


def measure(binary, count, order, loss, steps, polynomial):
    output = subprocess.check_output(
        [str(binary), str(count), str(order), str(loss), str(steps), str(int(polynomial))],
        text=True,
    )
    lines = output.splitlines()
    if polynomial:
        print(loss, steps, lines.pop(0), flush=True)
    values = np.asarray([line.split()[1:] for line in lines], float)
    print(
        "loss,count,order,steps",
        loss,
        count,
        order,
        steps,
        "errors",
        values[:, 0],
        "change",
        values[:, 1],
        flush=True,
    )
    return values[: 3 if loss == 0 else 6].T


def verify(binary, loss):
    errors = np.stack([measure(binary, 2, 5, loss, steps, True)[0] for steps in (500, 1000, 2000)])
    rates = np.log2(errors[:-1] / errors[1:])
    print("time orders", rates, flush=True)
    passed = np.all((rates >= 1.8) & (rates <= 2.2))
    estimates = {}
    for count, order in ((2, 4), (4, 2), (4, 3), (4, 4), (4, 5), (8, 4)):
        steps = 500 * count
        while True:
            error, change = measure(binary, count, order, loss, steps, False)
            if np.all(change <= 0.1 * error):
                break
            steps *= 2
        estimates[count, order] = error
    spatial = np.stack([estimates[count, 4] for count in (2, 4, 8)])
    spectral = np.stack([estimates[4, order] for order in (2, 3, 4, 5)])
    rates = np.log2(spatial[:-1] / spatial[1:])
    print("space orders", rates, flush=True)
    return (
        passed
        and np.all(rates >= 3)
        and np.all(spatial[-1] <= 0.01)
        and np.all(np.diff(spectral, axis=0) < 0)
        and np.all(spectral[-1] <= 0.01)
    )


if __name__ == "__main__":
    binary = (
        Path(os.environ.get("SEM_TEST_BUILD", "build-debug-fp64")) / "tests/test_mms_viscoelastic"
    )
    results = [verify(binary, loss) for loss in range(3)]
    print("elastic, uniform, depth-dependent", results)
    raise SystemExit(0 if all(results) else 1)
