# gpu-sem

3D elastic and viscoelastic CG-SEM forward solver with post-hoc strain Green's function extraction.

Repository name is `gpu-sem`; existing package, target, and executable names keep the `gf-calculation` / `gf_*` prefix. Python handles preprocessing orchestration, GMSH conversion, and Green's function queries; C++17 (with optional OpenMP, MPI, and CUDA) powers accelerated preprocessing, forward solvers, postprocessing, and VTK export.

## Pipeline

```text
config.py + model.h5 -> python -m preprocess (optional gf_preprocess stage1/stage2)
                     -> partitions/partition_{r}.h5 + config.h5
                     -> forward solver (3 runs: --direction x/y/z)
                     -> wavefields/{x,y,z}/record_{r}_{step}.h5
                     -> gf_postprocess / gf_postprocess_mpi
                     -> wavefields/tile_indexes/tile_index_x{i}_y{j}.h5
                     -> greenfun/tile_x{i}_y{j}.h5
                     -> gf_greenquery
```

## Quick Start

```bash
# Install Python dependencies
uv sync --locked --group dev

# Load Spack toolchain, Python venv, and bin/ (when present)
source scripts/env.sh

# Build all targets (default: Release, FP32)
bash scripts/build.sh

# Diagnostic build with full-domain fields and C++/CUDA tests
bash scripts/build.sh --debug

# Double-precision forward solver (FP64)
bash scripts/build.sh --debug --double

# Single target (use --target, not -t)
bash scripts/build.sh --target gf_postprocess
```

Note on `UV_DEFAULT_INDEX`: if your shell or user uv config overrides the PyPI mirror configured in `pyproject.toml`, `uv sync --locked` may reject the lockfile. In that case pass `--no-config --default-index https://mirrors.cernet.edu.cn/pypi/web/simple` without editing `uv.lock`.

## Build Modes & Current Script Caveats

Forward solvers default to **FP32** across CPU, MPI, and CUDA. Pass `--double` (or CMake `-DGF_DOUBLE_PRECISION=ON`) to compile **FP64**, and omit it to return to FP32. Snapshot output precision is controlled separately by `snapshot_precision` in `config.py`.

| Mode | Command | Output directories | Recording & tile contents | Tests & profiling |
| --- | --- | --- | --- | --- |
| Release (`DEBUG=OFF`) | `bash scripts/build.sh` | `build/`, `bin/` | Compact non-PML recording-cell strain only (`cell_scope="recording_cells"`); tiles contain `greens_tensor` only | Excluded |
| Debug (`DEBUG=ON`) | `bash scripts/build.sh --debug` | `build-debug/`, `bin-debug/` | Full-domain `strain`, `displacement`, `velocity`, `acceleration` (`cell_scope="all_local_cells"`); tiles also include `displacement_tensor`, `velocity_tensor`, `acceleration_tensor` | Catch2 & CTest enabled |

Both modes write latest-only restart files (`wavefields/{direction}/restart_{r}.h5`) and disable HDF5 compression.

**Known build/install caveat (`--backend cpu`)**: `scripts/build.sh --backend cpu` and `bash scripts/install.sh --backend cpu` pass `-DGF_DEVICE_BACKEND=CPU`, which the root `CMakeLists.txt` currently ignores. Whenever `CUDAToolkit` is installed on the host, CMake still auto-detects and enables CUDA targets. To force a CPU-only build on a machine with CUDA installed, call CMake directly with `-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE`.

## Install

`scripts/install.sh` does not have executable permission by default and only accepts named options (`--prefix PATH [--backend cpu|cuda]`), not positional paths:

```bash
bash scripts/install.sh --help
bash scripts/install.sh --prefix /opt/gf-calculation
export PATH="/opt/gf-calculation/bin:$PATH"
```

Note that running `scripts/install.sh` builds in `build-install/` (`CMAKE_BUILD_TYPE=Release`) and writes binaries into both the repository's `bin/` directory and `$PREFIX/bin/`.

To uninstall files written to `$PREFIX/bin/`:

```bash
rm -f /opt/gf-calculation/bin/gf_* /opt/gf-calculation/bin/solver.sh
rm -f /opt/gf-calculation/bin/build.sh /opt/gf-calculation/bin/env.sh
```

## Forward Solvers & Running

| Binary | Physics | Backend | MPI |
| --- | --- | --- | --- |
| `gf_solver_elastic_mpi` | elastic | CPU | yes |
| `gf_solver_elastic_cuda` | elastic | CUDA | no |
| `gf_solver_elastic_mpi_cuda` | elastic | CUDA | yes |
| `gf_solver_viscoelastic_mpi` | viscoelastic (SLS) | CPU | yes |
| `gf_solver_viscoelastic_cuda` | viscoelastic (SLS) | CUDA | no |
| `gf_solver_viscoelastic_mpi_cuda` | viscoelastic (SLS) | CUDA | yes |

- CUDA builds bind devices via `cudaSetDevice(rank % n_devices)`.
- When MPI ranks exceed available GPUs on a node, the solver warns, reduces to 1 rank per GPU, and redistributes partitions.

### Direct Commands (Recommended)

```bash
# Preprocess (reads config.py and model.h5 from current working directory)
python -m preprocess

# Forward runs (three orthogonal force directions share one config.h5)
mpirun -n "$N_RANKS" bin/gf_solver_elastic_mpi --direction x
mpirun -n "$N_RANKS" bin/gf_solver_elastic_mpi --direction y
mpirun -n "$N_RANKS" bin/gf_solver_elastic_mpi --direction z

# Single-GPU (no MPI) and multi-GPU CUDA runs
bin/gf_solver_elastic_cuda --direction x
mpirun -n "$N_RANKS" bin/gf_solver_elastic_mpi_cuda --direction x

# Viscoelastic SLS counterparts
mpirun -n "$N_RANKS" bin/gf_solver_viscoelastic_mpi --direction x
bin/gf_solver_viscoelastic_cuda --direction x

# Postprocess (serial or MPI, optional repeatable --tile-x/--tile-y pairs)
gf_postprocess model.h5 config.h5 --fx wavefields/x/ --fy wavefields/y/ --fz wavefields/z/ -o greenfun/
mpirun -n 4 gf_postprocess_mpi model.h5 config.h5 --fx wavefields/x/ --fy wavefields/y/ --fz wavefields/z/ -o greenfun/

# Query extracted Green's function tiles
gf_greenquery --help

# Optional OpenMP / postprocess memory controls
export OMP_NUM_THREADS=8
export GF_POST_MEMORY_GB=32
```

### `scripts/solver.sh` Limitations

Interactive mode works across all installed solver binaries in `bin/`:

```bash
scripts/solver.sh
```

In CLI mode, positional arguments are rejected; use named flags (`--physics`, `--backend`, optional `--mpi` and `--n-ranks`). CUDA CLI mode works as shown below:

```bash
scripts/solver.sh --physics elastic --backend cuda -- --direction x
```

Current limitation: `--backend cpu` in CLI mode resolves `gf_solver_<physics>` instead of `gf_solver_<physics>_mpi`, so CPU+MPI runs should use interactive mode or invoke `mpirun -n "$N_RANKS" bin/gf_solver_*_mpi` directly.

## Output & Modeling Constraints

- **No receivers in solver pipeline**: preprocess, forward, and postprocess operate on shallow non-PML element-local GLL recording maps (`record_depth_max_m`, snapped to `record_depth_actual_m`) rather than `receivers.csv`. Point lookup and trilinear interpolation live in the separate `greenfun` reader.
- **Timestep split**: `solver_dt` is derived automatically from CFL and C-PML stability limits; `output_dt_s` sets the snapshot interval (`snapshot_stride = output_dt_s / solver_dt`).
- **Force direction**: omitted from `config.py` and `config.h5`; passed via `--direction {x,y,z}` at forward runtime.
- **Uncompressed HDF5**: all HDF5 writers explicitly disable compression for read throughput.
- **VTK tools**: `gf_model2vtk`, `gf_partition2vtk`, `gf_wavefield2vtk`, and `gf_wavefield2vtk_detail` emit binary unstructured-grid `.vtk` files with GLL sub-cells when coordinates are present.

## Modules & Directory Layout

| Path | Language | Purpose |
| --- | --- | --- |
| `preprocess/` | Python + C++17 | GLL geometry, material evaluation, C-PML, SLS parameters, METIS partitioning, recording map, and `gf_preprocess` (`stage1`, `stage2`, `run`) |
| `forward/` | C++17 / CUDA | Shared CG-SEM runtime (`forward/share/`) and elastic solver (`forward/elastic/`) |
| `forward/viscoelastic/` | C++17 / CUDA | Three-mechanism SLS viscoelastic element kernel and solver executables |
| `postprocess/cpp/` | C++17 | Serial (`gf_postprocess`) and MPI (`gf_postprocess_mpi`) tile-based strain Green's function extraction |
| `greenfun/` | Python | `GreenFunctionLibrary`, `SourceRun`, `GreenQuery`, `TrilinearInterpolator`, and `gf_greenquery` CLI |
| `tools/` | Python + C++17 | `gmsh_to_hdf5.py` (`gmsh-to-hdf5`) and OpenMP C++ VTK export tools |
| `tests/` | Python + C++ | pytest and Catch2 test suites |
| `examples/` | Python + C++ + Bash | Canonical pipelines, large-domain studies, mesh-size cases, and forward benchmarks |
| `reference_solvers/` | Bash + Python patches | Fetch/build/check scripts and SLS patches for SeisCL and PyFK 0.3.0 |
| `results/` | Python + CSV + Bash | Retained scripts, configurations, and historical verification data |
| `scripts/` | Bash | `env.sh`, `build.sh`, `install.sh`, `solver.sh`, `run_all_examples.sh`, memory limiter |

## Configuration

Python workflows load `config.py` from the current working directory; see [examples/halfspace/config.py](examples/halfspace/config.py). Key fields include `polynomial_order`, `output_dt_s`, `total_duration_s`, `cfl_safety`, `n_ranks`, `pml_thickness`, `source_x_m`, `source_y_m`, `source_z_m`, `record_depth_max_m`, `tilex_elements`, `tiley_elements`, `stf_func(t_s)`, and `vp_m_s`, `vs_m_s`, `density_kg_m3` callables.

Pure C++ preprocessing and benchmark entries use `config_user*.cpp`; the configuration interface is declared in [preprocess/include/gf_config.h](preprocess/include/gf_config.h).

## Examples & Reference Solvers

- **Canonical pipelines**: `examples/halfspace`, `examples/layer`, and `examples/fullspace-cubic`. List or run via `scripts/run_all_examples.sh`:

  ```bash
  bash scripts/run_all_examples.sh --dry-run
  bash scripts/run_all_examples.sh --case halfspace
  bash scripts/run_all_examples.sh
  ```

- **Standalone forward entries**: cases under `examples/forward-benchmarks/` (`periodic`, `finite-q-p`, `loh1`, `loh3`, `grazing`, `expanded`) and standard cases provide `forward.sh` (`--check`, `cpu`, `cuda`, reading `GF_BIN_DIR`, default `bin-debug/`).

- **Additional studies**: `examples/layer-shallow-source`, `examples/layer-surface-source-cpp`, `examples/finite-q-propagation`, `examples/halfspace-50x50x25`, `examples/layered-50x50x25`, `examples/fullspace-expanded`, `examples/fullspace-40cube`, and `examples/meshsize/` (`fullspace18` to `fullspace28`).

- **Reference solvers** (SeisCL and PyFK 0.3.0 with three-mechanism SLS patches):

  ```bash
  bash reference_solvers/fetch.sh
  bash reference_solvers/build.sh
  OPENBLAS_NUM_THREADS=1 reference_solvers/.venv/bin/python -B reference_solvers/tests/check.py
  ```

## Validation Entry Points

```bash
# Python tests (note: preprocess partitioning requires pymetis, which is not declared in uv.lock)
.venv/bin/python -m pytest tests -q

# Optional C++ preprocess smoke test
GF_RUN_CPP_PREPROCESS_SMOKE=1 .venv/bin/python -m pytest tests/preprocess/test_cpp_preprocess_smoke.py -q

# C++/CUDA unit and integration tests (Debug build)
ctest --test-dir build-debug --output-on-failure --no-tests=error

# Periodic plane-wave check (requires Debug + FP64 + MPI + CUDA)
bash examples/forward-benchmarks/periodic/forward.sh --smoke
```

See [AGENTS.md](AGENTS.md) for engineering conventions, acceptance thresholds, and known validation boundaries.
