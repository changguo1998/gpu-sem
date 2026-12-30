"""Surface displacement for a vertical point force, using the patched PyFK environment."""

import sys
from pathlib import Path

import numpy as np
from obspy import UTCDateTime
from pyfk import Config, SeisModel, SourceModel, calculate_gf
from pyfk.sync.sync import sync_calculate_gf


def predict(data, layers, spacing):
    times = data["time_s"]
    sample_interval = float(times[1] - times[0])
    source = SourceModel(sdep=float(data["source"][2]) / 1000, srcType="sf")
    model = layers.copy()
    # Disable conventional Q. PyFK receives the three SLS branches separately.
    model[:, 4:] = 1e9
    config = Config(
        model=SeisModel(model, flattening=False),
        source=source,
        receiver_distance=(data["offsets"][:, 0] / 1000).tolist(),
        npt=max(512, 1 << (2 * len(times) - 1).bit_length()),
        dt=sample_interval,
        dk=spacing,
        suppression_sigma=8.0,
        kmax=20.0,
        pmax=1.0,
        samples_before_first_arrival=100,
        sls_times=data["tau_times"].reshape(len(layers), 3, 3),
        sls_reference_hz=1.0,
    )
    greens = calculate_gf(config)
    # One newton in dynes. The sampled source already contains the force amplitude.
    source.update_source_mechanism([1e5, 0.0, 90.0])
    source.calculate_radiation_pattern(90.0)
    force = np.interp(times, data["stf_t"], data["stf_values"])
    response = np.zeros((len(times), len(greens), 3))
    for index, stream in enumerate(sync_calculate_gf(greens, source)):
        for component, trace, scale in [(0, stream[1], 0.01), (2, stream[0], -0.01)]:
            start = float(trace.stats.starttime - UTCDateTime(0))
            samples = start + np.arange(trace.stats.npts) * trace.stats.delta
            kernel = np.interp(times, samples, trace.data, left=0.0, right=0.0)
            response[:, index, component] = (
                np.convolve(kernel, force)[: len(times)] * sample_interval * scale
            )
    return response


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    name = sys.argv[2]
    with (
        np.load(directory / f"{name}.npz") as data,
        np.load(directory / f"{name}-layers.npz") as params,
    ):
        np.savez(
            directory / f"{name}-reference.npz",
            base=predict(data, params["layers"], 0.025),
            fine=predict(data, params["layers"], 0.0125),
        )
