# gpu-sem — Root AGENTS.md

Engineering conventions, module contracts, and documentation index for the repository.

## Documentation Index

| Document | Contents |
| --- | --- |
| [README.md](README.md) | Build, environment setup, configuration overview, CLI usage, and example entry points |
| [docs/verification-report.md](docs/verification-report.md) | Acceptance thresholds, analytical verification test results, and validation boundaries / known limitations |

## Active Modules

| Path | Language | Responsibility |
| --- | --- | --- |
| `docs/` | Markdown | Standalone verification reports and engineering documentation |
| `preprocess/` | Python + C++17 | GLL geometry, material evaluation, boundary detection, C-PML, SLS parameters, station location (`station_locator`), METIS partitioning, `sem_preprocess` (`stage1`, `stage2`, `partition`, `run`) |
| `forward/` | C++17 / CUDA | Shared CG-SEM runtime (`forward/share/`) and elastic solver (`forward/elastic/`) |
| `forward/viscoelastic/` | C++17 / CUDA | Three-mechanism SLS viscoelastic element kernel and executables |
| `tools/` | Python + C++17 | `gmsh_to_hdf5.py` and OpenMP C++ VTK writers (`sem_model2vtk`, `sem_partition2vtk`, `sem_wavefield2vtk`, `sem_wavefield2vtk_detail`) |
| `tests/` | Python + C++ | pytest and Catch2 test suites |
| `examples/` | Python + C++ + Bash | Canonical pipelines (`canonical/`), analytical verification benchmarks (`verification/`), and parameter studies (`studies/`) |
| `reference_solvers/` | Bash + Python patches | SeisCL and PyFK 0.3.0 fetch/build/check scripts and three-mechanism SLS patches |
| `results/` | Python + Bash | Retained verification scripts for elastic interfaces, periodic convergence, refinement, and SLS |
| `scripts/` | Bash | Environment, build, install, solver launcher, unified test runner (`run_tests.sh`), example runner (`run_all_examples.sh`), memory limiter |

`external_reference_codes/` (SPECFEM3D Cartesian/Globe) is read-only and untracked; study SEM patterns only.

## Cross-Cutting Conventions

- **Topology & indexing**: `X2Y` naming for topology relations (`edge_to_vertex`, `surface_to_edge`, `cell_to_surface`, `dxi_dx`), 1-based indexing with `0 = null`, and signed integers for traversal direction. Use hierarchical scope prefixes (`global_`, `rank_`, `local_`, `ghost_`, `element_`, `node_`). Arrays are element-first (`[n_cell, NGLL, NGLL, NGLL, ...]`), with `NGLL = N + 1` implicit in array shapes.
- **Full variable names**: Use descriptive full words for scientific and physical variables (`displacement`, `velocity`, `acceleration`, `strain`, `stress`, `residual`, `derivative_matrix`, `solver_dt`, `snapshot_stride`, `vertex_ids`, `source_force_vector`). Do not use `u`, `v`, `a`, `r`, `dt`, `ss`, or `vid`, even in local scope. Single letters are allowed only for pure math indices (`i`, `j`, `k`) in tight loops.
- **Headers**: `.hpp` for C++ headers (no `.hh` or `.h`); `.cuh` for CUDA headers.
- **Configuration**: Python importable scripts (`config.py`, no YAML/TOML) with SI-unit suffixes (`_m`, `_s`, `_m_s`, `_kg_m3`). Pure C++ workflows use `config_user*.cpp`; when both exist for a case, keep shared parameters synchronized. Specify 3D point forces via `source_force_vector = [fx, fy, fz]` and outputs via `wavefield_output` / `station_output`; the legacy `--direction` CLI flag is rejected.
- **Data model & fixed filenames**: `model.h5` stores mesh/topology and precomputed geometry/material/mass; `config.h5` stores rank-invariant simulation parameters (including `/output/wavefield` and `/output/stations`). Fixed pipeline paths: `model.h5`, `config.h5`, `partitions/partition_{r}.h5`, `output/wavefield_map_{r}.h5`, `output/record_{r}_{step}.h5`, `output/stations.h5`, `output/restart_{r}.h5`. No CLI overrides except input/output directory flags where already supported.
- **Timestep split**: `solver_dt` is auto-derived from `min(elastic_cfl_dt, cpml_dt_limit)` with `elastic_cfl_dt = cfl_safety * h_min / vp_max` and `cpml_dt_limit = 1 / sum(d_axis,max)`. `snapshot_stride = output_dt_s / solver_dt`, `nsteps % snapshot_stride == 0`, and `restart_stride = round(restart_dt_s / solver_dt) >= 1`.
- **Configurable solver outputs**: Both wavefield snapshots (`wavefield_output`) and single-point station time series (`station_output`) support any subset of `displacement`, `velocity`, `acceleration`, `strain`, `stress`, `rotation`, `divergence`, and `pressure`, configured in `config.py` / `config_user*.cpp` and stored in `config.h5`. Wavefield snapshots match runtime CG-SEM storage: continuous fields (`displacement`, `velocity`, `acceleration`) use deduplicated per-rank global GLL nodes `(1, n_output_node, 3)` indexed by `wavefield_map_{r}.h5` (`output_node_rank`, `output_node_global_ids`, `output_cell2output_node`), while derivative/constitutive fields (`strain`, `stress`, `rotation`, `divergence`, `pressure`) stay element-local `(1, n_output_cell, ngll^3, ncomp)`. Station lookup happens during preprocessing (`station_locator`, including `strain_weights`); `StationRecorder` samples CPU or GPU-native buffers, persists per-rank shards atomically (supporting `--resume` truncation), and merges into `output/stations.h5` on rank 0. Element-local fields at interface stations record one entry per incident element so material-jump discontinuities are preserved; `stress` and `pressure` subtract SLS memory stresses in viscoelastic non-PML elements.
- **Uncompressed HDF5 (mandatory)**: Every `.h5` write must explicitly disable compression. Python calls to `create_dataset` / `require_dataset` must pass `compression=None` (no gzip/shuffle/deflate, and do not omit the argument). C++ dataset creation uses `H5P_DEFAULT` or chunking only (`H5Pset_chunk`); `H5Pset_deflate` / `H5Pset_gzip` are forbidden. Re-enabling compression requires a design review and a coordinated update to this rule.
- **Console scripts & pipeline config**: Entry points (`gmsh-to-hdf5`) live in root `pyproject.toml` `[project.scripts]` and install via `gpu-sem`, not `gpu-sem-preprocess`. Pipeline `compare.sh` scripts read `N_RANKS` and runtime parameters from `config.py`.
- **Large-domain baseline**: New large-domain studies follow `examples/studies/halfspace-50x50x25`: 50×50×25 one-kilometre elements, free surface, 5-element side/bottom C-PML, and a 1 Hz source buried 1 km below the free surface offset to roughly one-third of the physical x extent. Material functions may vary. For cross-model comparisons with `examples/studies/layered-50x50x25`, set both `SEM_SOURCE_DEPTH_M` to `100` m to avoid placing the source on the 1 km interface.
- **Formatting**: Run `bash format.sh` before staging or committing (requires `.venv` with ruff/mdformat and Spack `llvm` for clang-format). Do not format upstream source trees fetched under `reference_solvers/`. Keep `tmp/` clean before committing or running full-repo checks.
- **Plotting**: Plotting scripts prefer `gnuplot` (`pngcairo` / `svg`), falling back to optional `matplotlib` only if `gnuplot` is unavailable. Do not add `matplotlib` as a required dependency in `.venv`.

## Module Contracts

### `preprocess/`

- `config.py` is authoritative for the Python entry point (`python -m preprocess`). `cli.py` dispatches compatible work to `sem_preprocess stage1`, `sem_preprocess stage2`, and `sem_preprocess partition` with independent per-step Python fallback, and must never invoke `sem_preprocess run` (which uses compile-time `SEM_USER_CONFIG`).
- Pure C++ `sem_preprocess run` writes geometry, C-PML coefficients, STF, source location, station location, METIS partition, MPI exchange patterns, `partition_{r}.h5`, and `config.h5`, but does not auto-write SLS Q data.
- Python writes SLS datasets (`/field/cell/{tau_sigma,tau_epsilon_mu,tau_epsilon_kappa}`) when both `q_mu` and `q_kappa` are defined, using `attenuation_reference_frequency_hz` (fallback `f0_for_pml_hz`). `tau_sigma` carries `n_sls` and `f0_Hz` attrs.
- Coordinate convention: z positive downward; `pml_zmin = 0` selects free surface (tag=1), `pml_zmin > 0` selects absorbing face (tag=2). Strict free-surface source is Python `source_z_m = None` / C++ `SEM_SOURCE_DEPTH_M = -1` (writes z = 0 m).
- C-PML profiles use SPECFEM3D parameter separation without coefficient clipping; non-finite coefficients abort preprocessing. `SEM_PRE_PROFILE=1` enables stage timing output.
- Multi-rank partitioning prefers C++ `sem_preprocess partition` (linked against Spack `libmetis`); Python fallback in `preprocess/partition.py` imports optional `pymetis` (not declared in `pyproject.toml` or `uv.lock`).

### `forward/` and `forward/viscoelastic/`

- Link-time physics selection: `sem_elastic` and `sem_visco` (both linking `sem_shared`) provide `compute_element_residual`. Static archives are named `libsem_shared.a`, `libsem_elastic*.a`, `libsem_visco*.a`. `element_cpu.cpp` is guarded by `#ifndef SEM_WITH_CUDA`; single-GPU binaries guard MPI with `#ifndef SEM_NO_MPI`.
- Precomputed `lambda` and `mu` at GLL nodes are read from partition files. CG-SEM global DOF (`local_cell2rank_node` / `ibool`) requires mass exchange and predicted displacement sync across ranks.
- Single-GPU binaries run GPU-native timesteps (including GPU-native station sampling); `*_mpi_cuda` runs element residual on GPU and keeps Newmark, PML, source, exchange, and I/O on CPU. Auto-binding uses `cudaSetDevice(rank % n_devices)` and reduces to 1 rank per GPU when ranks exceed devices.
- Three-mechanism SLS uses `rmemory_sls`, `strain_old`, `sls_decay`, and `sls_forcing_mu`/`sls_forcing_kappa` with `sigma = sigma_elastic - sum(R_l)`. Shared helpers live in [forward/share/include/sem/attenuation.hpp](forward/share/include/sem/attenuation.hpp) and `forward/share/include/sem/kernel_helpers.{hpp,cuh}`.
- Precision & schema: FP32 default (`build/`+`bin/`, `build-debug/`+`bin-debug/`), `--double` / `--fp64` (`-DSEM_DOUBLE_PRECISION=ON`) for separate FP64 builds (`build-fp64/`+`bin-fp64/`, `build-debug-fp64/`+`bin-debug-fp64/`). Release (`DEBUG=OFF`) and Debug (`DEBUG=ON`) share an identical output schema determined solely by `wavefield_output` and `station_output` in `config.h5`. Both write latest-only restart files (`--resume`).
- Build options: `SEM_DEVICE_BACKEND` (`AUTO`, `CPU`, `CUDA`), `SEM_ENABLE_DIAGNOSTICS` (defaults to `DEBUG`, enables `SEM_FORWARD_PROFILE=1` and debug logging), `BUILD_TESTING` (defaults to `DEBUG`).

### `tools/`

- `tools/gmsh_to_hdf5.py` converts `.msh` to `model.h5` topology.
- C++ OpenMP VTK tools (`sem_model2vtk`, `sem_partition2vtk`, `sem_wavefield2vtk`, `sem_wavefield2vtk_detail`) must keep HDF5 reads serial because the HDF5 C library is not thread-safe. `sem_wavefield2vtk` writes cell-averaged hexahedra; `sem_wavefield2vtk_detail` writes unmerged GLL sub-hexahedra preserving exact element-local discontinuities.

### `reference_solvers/`

- SeisCL (`viscoelastic.sls_3d`) and PyFK 0.3.0 (`Config.sls_times`, `Config.sls_reference_hz`) patches accept shape `(3, n_sls)` relaxation times `(tau_sigma, tau_epsilon_mu, tau_epsilon_kappa)` in seconds and reference frequency in Hz (velocity defined from real part of complex modulus at reference frequency). Elastic limit sets all three rows equal.

## Build & Testing Conventions

- **Toolchain**: `source scripts/env.sh` loads pinned Spack packages (`openmpi@5.0.10`, `cuda@13.2.1` optional, `hdf5@1.14.6`, `eigen@3.4.0`, `metis@5.1.0`, `llvm@22.1.5`).
- **Tiers & entry point**: L0 unit tests (`pytest`, Catch2); L1 small component integration (HDF5 round-trip, element kernels, MPI halo, CUDA residuals, station recorder, VTK tools); L2 canonical examples (`examples/canonical/{halfspace,layer,fullspace-cubic}`); L3 analytical verification (`examples/verification/`, including `seven_group_suite.py`) and parameter studies (`examples/studies/`). Use `scripts/run_tests.sh` (`--list`, `--suite quick|standard|all|seven-group|...`, `--case`) as the unified automated runner; `scripts/run_all_examples.sh` remains available for canonical pipelines.
- **默认计算方式**：除非专门验证 CPU、FP64、MPI 等计算配置，否则默认优先使用 GPU＋FP32 进行计算。
- **Precision comparisons**: Fix mesh, timestep, physics, and output schema when comparing FP32 vs FP64 (prefer FP64 snapshots to avoid write-time rounding).
- **Verification records**: Record acceptance thresholds, benchmark test results, and validation boundaries in [docs/verification-report.md](docs/verification-report.md) — do not store raw simulation data or benchmark reports in `AGENTS.md`.
