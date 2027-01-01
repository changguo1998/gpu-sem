# gpu-sem

Standalone 3D elastic and viscoelastic (three-mechanism SLS) CG-SEM forward solver.

Python package names are `gpu-sem` (root) and `gpu-sem-preprocess` (`preprocess/`); CMake targets and executables use the `sem_*` prefix. Python handles preprocessing orchestration and GMSH mesh conversion; C++17 (with optional OpenMP, MPI, and CUDA) powers accelerated preprocessing, METIS partitioning, forward solvers, and VTK export.

## Pipeline

```text
config.py + model.h5 -> python -m preprocess (sem_preprocess stage1/stage2/partition)
                     -> partitions/partition_{r}.h5 + config.h5
                     -> sem_solver_* [--output-dir output] [--resume]
                     -> output/{wavefield_map_{r}.h5, record_{r}_{step}.h5, stations.h5, restart_{r}.h5}
                     -> sem_model2vtk / sem_partition2vtk / sem_wavefield2vtk / sem_wavefield2vtk_detail
```

## Quick Start

```bash
# Install Python dependencies
uv sync --locked --group dev

# Load Spack toolchain, Python venv, and bin/ (when present)
source scripts/env.sh

# Build all targets (default: Release, FP32)
bash scripts/build.sh

# Diagnostic build with verbose logging, profiling hooks, and C++/CUDA unit tests
bash scripts/build.sh --debug

# Double-precision forward solver (FP64 Release -> build-fp64/, bin-fp64/)
bash scripts/build.sh --fp64

# Double-precision debug build + tests (build-debug-fp64/, bin-debug-fp64/)
bash scripts/build.sh --debug --fp64

# CPU-only build (disables CUDA even when CUDAToolkit is installed)
bash scripts/build.sh --backend cpu

# Single target
bash scripts/build.sh --target sem_solver_elastic_mpi
```

Note on `UV_DEFAULT_INDEX`: if your shell or user uv config overrides the PyPI mirror configured in `pyproject.toml`, `uv sync --locked` may reject the lockfile. In that case pass `--no-config --default-index https://mirrors.cernet.edu.cn/pypi/web/simple` without editing `uv.lock`.

## Build Modes & Options

Forward solvers default to **FP32** across CPU, MPI, and CUDA. Pass `--double` / `--fp64` (or CMake `-DSEM_DOUBLE_PRECISION=ON`) to compile **FP64** into separate `build-fp64/` + `bin-fp64/` (or `build-debug-fp64/` + `bin-debug-fp64/` with `--debug`) directories so FP32 and FP64 builds coexist without overwriting each other. Snapshot output precision is controlled separately by `wavefield_output["precision"]` / `station_output["precision"]` (or fallback `snapshot_precision`) in `config.py`.

| Mode | Command | Output directories | Output schema | Diagnostics & tests |
| --- | --- | --- | --- | --- |
| Release FP32 (default) | `bash scripts/build.sh` | `build/`, `bin/` | Strictly follows `wavefield_output` and `station_output` in `config.h5` | Excluded (`SEM_ENABLE_DIAGNOSTICS=OFF`) |
| Debug FP32 (`DEBUG=ON`) | `bash scripts/build.sh --debug` | `build-debug/`, `bin-debug/` | Identical to Release | Diagnostics, profiling (`SEM_FORWARD_PROFILE=1`), Catch2 & CTest enabled |
| Release FP64 (`--fp64`) | `bash scripts/build.sh --fp64` | `build-fp64/`, `bin-fp64/` | Identical to Release | Excluded (`SEM_ENABLE_DIAGNOSTICS=OFF`) |
| Debug FP64 (`--debug --fp64`) | `bash scripts/build.sh --debug --fp64` | `build-debug-fp64/`, `bin-debug-fp64/` | Identical to Release | Diagnostics, profiling (`SEM_FORWARD_PROFILE=1`), Catch2 & CTest enabled |

Select FP64 binaries at runtime via `scripts/solver.sh --fp64` (or `--debug --fp64`) or `SEM_BIN_DIR="$PWD/bin-fp64"`. Both Release and Debug modes write latest-only restart files (`output/restart_{r}.h5` when `restart_dt_s > 0`) and disable HDF5 compression. Pass `--tests` independently to build C++/CUDA tests without `--debug`, or `--backend cpu|cuda` to control `SEM_DEVICE_BACKEND`.

## Install

`scripts/install.sh` accepts named options (`--prefix PATH [--backend cpu|cuda]`):

```bash
bash scripts/install.sh --help
bash scripts/install.sh --prefix /opt/gpu-sem
export PATH="/opt/gpu-sem/bin:$PATH"
```

The install build runs in `tmp/build-install/` (`CMAKE_BUILD_TYPE=Release`, removed automatically on exit) and installs `sem_*` binaries and helper scripts into `$PREFIX/bin/`.

To uninstall files written to `$PREFIX/bin/`:

```bash
rm -f /opt/gpu-sem/bin/sem_* /opt/gpu-sem/bin/solver.sh
rm -f /opt/gpu-sem/bin/build.sh /opt/gpu-sem/bin/env.sh /opt/gpu-sem/bin/with_mem_limit.sh
```

## Forward Solvers & Running

| Binary | Physics | Backend | MPI |
| --- | --- | --- | --- |
| `sem_solver_elastic_mpi` | elastic | CPU | yes |
| `sem_solver_elastic_cuda` | elastic | CUDA | no |
| `sem_solver_elastic_mpi_cuda` | elastic | CUDA | yes |
| `sem_solver_viscoelastic_mpi` | viscoelastic (SLS) | CPU | yes |
| `sem_solver_viscoelastic_cuda` | viscoelastic (SLS) | CUDA | no |
| `sem_solver_viscoelastic_mpi_cuda` | viscoelastic (SLS) | CUDA | yes |

- CUDA builds bind devices via `cudaSetDevice(rank % n_devices)`.
- When MPI ranks exceed available GPUs on a node, the solver warns, reduces to 1 rank per GPU, and redistributes partitions.

### Direct Commands

```bash
# Preprocess (reads config.py and model.h5 from current working directory)
python -m preprocess

# Elastic forward runs (source_force_vector and outputs come from config.h5)
mpirun -n "$N_RANKS" bin/sem_solver_elastic_mpi --output-dir output
bin/sem_solver_elastic_cuda --output-dir output
mpirun -n "$N_RANKS" bin/sem_solver_elastic_mpi_cuda --output-dir output

# Viscoelastic SLS counterparts
mpirun -n "$N_RANKS" bin/sem_solver_viscoelastic_mpi --output-dir output
bin/sem_solver_viscoelastic_cuda --output-dir output

# Resume from latest restart_{r}.h5
mpirun -n "$N_RANKS" bin/sem_solver_elastic_mpi --output-dir output --resume

# VTK export
bin/sem_model2vtk --model model.h5 --config config.h5 --vtk-dir vtk
bin/sem_partition2vtk --model model.h5 --partitions-dir partitions --vtk-dir vtk
bin/sem_wavefield2vtk --model model.h5 --input-dir output --vtk-dir vtk --step 100
bin/sem_wavefield2vtk_detail --model model.h5 --input-dir output --vtk-dir vtk --step 100

# Optional OpenMP / RAM limit controls
export OMP_NUM_THREADS=8
export SEM_MEM_LIMIT_GB=60
```

### `scripts/solver.sh`

Both interactive mode and CLI mode (`--physics`, `--backend`, optional `--mpi`, `--n-ranks`, `--bin-dir`) are supported:

```bash
scripts/solver.sh
scripts/solver.sh --physics elastic --backend cpu --mpi -- --output-dir output
scripts/solver.sh --physics elastic --backend cuda -- --output-dir output
scripts/solver.sh --physics viscoelastic --backend cpu --mpi --n-ranks 16 -- --resume
```

## Output & Modeling Features

- **3D point-force vector**: configured via `source_force_vector = [fx, fy, fz]` in `config.py` (or `config.source_force_vector` in C++). The legacy `--direction` CLI flag is rejected.
- **Configurable wavefield output (`wavefield_output`)**: select any subset of `["displacement", "velocity", "acceleration", "strain", "stress", "rotation", "divergence", "pressure"]`, output interval `dt_s`, `precision` (`"float32"` or `"float64"`), and `include_pml`. Writes `output/wavefield_map_{r}.h5` (cell map plus deduplicated rank-level node map `output_node_rank`, `output_node_global_ids`, `output_cell2output_node`) and `output/record_{r}_{step}.h5`. Continuous fields (`displacement`, `velocity`, `acceleration`) are stored on deduplicated per-rank global GLL nodes `(1, n_output_node, 3)`; derivative/constitutive fields (`strain`, `stress`, `rotation`, `divergence`, `pressure`) are stored element-locally `(1, n_output_cell, ngll^3, ncomp)`.
- **Configurable station output (`station_output`)**: arbitrary 3D station coordinates with per-station `allow_pml` flag. Writes `output/stations.h5` (merged atomically on rank 0 across ranks, with `--resume` shard truncation). Element-local fields (`strain`, `stress`, `rotation`, `divergence`, `pressure`) at interface stations record one entry per incident element to preserve exact discontinuities across material jumps; `stress` and `pressure` subtract SLS memory stresses in viscoelastic non-PML elements.
- **Timestep split**: `solver_dt` is derived automatically from CFL and C-PML stability limits; `output_dt_s` / `wavefield_output["dt_s"]` / `station_output["dt_s"]` control output strides.
- **Uncompressed HDF5**: all HDF5 writers explicitly disable compression for read throughput.
- **VTK tools**: `sem_model2vtk`, `sem_partition2vtk`, `sem_wavefield2vtk` (cell-averaged), and `sem_wavefield2vtk_detail` (unmerged GLL sub-hexahedra) emit binary legacy VTK 3.0 unstructured-grid files.

## Modules & Directory Layout

| Path | Language | Purpose |
| --- | --- | --- |
| `preprocess/` | Python + C++17 | GLL geometry, material evaluation, boundary detection, C-PML, SLS parameters, station location, METIS partitioning, and `sem_preprocess` (`stage1`, `stage2`, `partition`, `run`) |
| `forward/` | C++17 / CUDA | Shared CG-SEM runtime (`forward/share/`) and elastic solver (`forward/elastic/`) |
| `forward/viscoelastic/` | C++17 / CUDA | Three-mechanism SLS viscoelastic element kernel and solver executables |
| `tools/` | Python + C++17 | `gmsh_to_hdf5.py` (`gmsh-to-hdf5`) and OpenMP C++ VTK export tools (`sem_*2vtk`) |
| `tests/` | Python + C++ | pytest and Catch2 test suites |
| `docs/` | Markdown | Verification reports, acceptance thresholds, and validation boundaries |
| `examples/` | Python + C++ + Bash | Canonical pipelines (`canonical/`), analytical verification benchmarks (`verification/`), and parameter studies (`studies/`) |
| `reference_solvers/` | Bash + Python patches | Fetch/build/check scripts and SLS patches for SeisCL and PyFK 0.3.0 |
| `results/` | Python + Bash | Retained verification scripts for elastic interfaces, periodic convergence, refinement, and SLS |
| `scripts/` | Bash | `env.sh`, `build.sh`, `install.sh`, `solver.sh`, `run_tests.sh`, `run_all_examples.sh`, memory limiter |

## Configuration

Python workflows load `config.py` from the current working directory; see [examples/canonical/halfspace/config.py](examples/canonical/halfspace/config.py). Key fields include `polynomial_order`, `output_dt_s`, `total_duration_s`, `cfl_safety`, `n_ranks`, `pml_thickness`, `source_x_m`, `source_y_m`, `source_z_m`, `source_force_vector`, `wavefield_output`, `station_output`, `stf_func(t_s)`, and `vp_m_s`, `vs_m_s`, `density_kg_m3` callables.

Pure C++ preprocessing and benchmark entries use `config_user*.cpp`; the configuration interface is declared in [preprocess/include/sem_config.hpp](preprocess/include/sem_config.hpp).

## Examples & Reference Solvers

- **Canonical pipelines**: `examples/canonical/halfspace`, `examples/canonical/layer`, and `examples/canonical/fullspace-cubic`. List or run via `scripts/run_all_examples.sh`:

  ```bash
  bash scripts/run_all_examples.sh --dry-run
  bash scripts/run_all_examples.sh --case halfspace
  bash scripts/run_all_examples.sh
  ```

- **Analytical verification benchmarks** (`examples/verification/`):

  - `periodic`, `oblique-deformed` (3D oblique P/S on deformed mesh, all 8 fields, spectral order convergence), `free-surface-rayleigh` (zero-traction free surface & phase speed)
  - `visco-interface` 验证 15°、20°、25° 的 P、SV、SH 入射，`sls-surface-modes` 核对 Rayleigh、Love 波相速度与空间衰减。执行 `bash scripts/run_tests.sh --case visco-interface,sls-surface-modes --strict`。两项使用 FP64 构建的 `sem_interface_cuda` 或 `sem_interface_cpu`，仅写检波器记录。
  - `finite-q-s`, `finite-q-p`, `finite-q-coupled` (coupled finite $Q\_\\mu + Q\_\\kappa$ dispersion/attenuation & anelastic pressure)
  - `cpml-nonuniform` (non-uniform stretched mesh, asymmetric C-PML widths, 20 s stability), `grazing` (with `run.sh` reflection comparison against `expanded`), `expanded`, `loh1`, `loh3`
  - Seven-group FP64 suite (`seven_group_suite.py`): `reciprocity` (Group 3), `surface-lamb` (Group 5), `layered-surface-waves` (Group 7), plus C++ HDF5-backed drivers for Groups 1, 2, 4A, 4B, 4C, and 6

  Each case provides `forward.sh` (`--check`, `cpu`, `cuda`, reading `SEM_BIN_DIR`, default `bin-debug/`). Cases whose verification lives in `run.sh` (`cpml-nonuniform`, `finite-q-coupled`, `finite-q-p`, `finite-q-s`, `grazing`) also accept `--check` and run cleanly inside temporary directories under `tmp/`.

- **Parameter & large-domain studies** (`examples/studies/`): `layer-shallow-source`, `layer-surface-source-cpp` (with `compare.sh` enforcing `[0, 2.0) s` waveform verification), `halfspace-50x50x25`, `layered-50x50x25`, `fullspace-expanded`, `fullspace-40cube`, and `meshsize/` (`fullspace18` to `fullspace28`).

- **Reference solvers** (SeisCL and PyFK 0.3.0 with three-mechanism SLS patches):

  ```bash
  bash reference_solvers/fetch.sh
  bash reference_solvers/build.sh
  OPENBLAS_NUM_THREADS=1 reference_solvers/.venv/bin/python -B reference_solvers/tests/check.py
  ```

## Validation Entry Points

P4 验证黏弹性吸收边界、临界入射与多层宽频传播。在项目根目录执行 `bash scripts/run_tests.sh --case sls-p4-reference --strict` 检查复波数参考解和带 SLS 补丁的 PyFK，执行 `bash scripts/run_tests.sh --case sls-p4-preflight --strict` 测量四类最大网格的单卡 FP32 资源。两项均不启动完整扫描。

正式目标为 `sls-cpml-packets`（人工反射诊断）、`sls-cpml-distance`（三维点力边界距离）、`sls-critical-interface`（临界过渡）和 `sls-layered-broadband`（三层与五层传播）。通过 `--case` 分别选择。正演仅输出无压缩 FP64 检波器，波包通过内存初始化。反射诊断完成不表示边界误差满足使用要求，距离分级由点力对照给出。

共享求解器将已启用的 C-PML 最外壁约束为零位移。手工构造输入时应在 `config.h5` 的 `simulation` 属性中填写各面实际吸收层数，并提供全局域边界。临界验证以 1 ms 为基准，超临界另做 0.5 ms、2 ms 及法向加密对照。

续算时可将 `SEM_SLS_PACKET_DIR` 指向同配置的 `p4-packets/`。仅接受含 `fixed-wall-v1` 标记的新外壁记录。有损记录要求目录含修正初态的 `causal-memory` 标记。非有限记录会保留并判失败。复用记录仍参与验收。

约束最外壁位移后，78 份波包全部通过长窗稳定性检查，入口附近仍有反射。五类超临界工况从 1 ms 减至 0.5 ms 均达标，2 ms 对照仍有三类超限。三维点力和 0.5～5 Hz 多层宽频回归通过。边界距离建议和步长适用范围见[验证报告](docs/verification-report.md)的 P4 节。

P3 黏弹性复杂几何与高阶面波使用单卡 FP32，仅写 FP64 检波器。执行 `bash scripts/run_tests.sh --case sls-geometry-preflight,sls-geometry-reference --strict` 检查资源和参考解，需要带 SLS 补丁的 PyFK。正式目标为 `sls-tilted-lamb`、`sls-canyon-sh`、`sls-multilayer-modes`、`sls-sphere`。将 `SEM_SLS_SPHERE_ELASTIC_DIR` 指向同配置的 `elastic-sphere` 输出中的 `sphere/` 可复用弹性记录。未设置时将额外计算弹性对照。

稳定性与规模专项使用 `sls` 套件中的 `sls-stability`（长时与时间步）、`sls-reciprocity`（互易性）、`sls-parallel`（跨后端）、`sls-restart`（续算）和 `sls-layered-scale`（分层基准）。需准备 FP64、FP32 两套 Release 二进制、CUDA 和 MPI。分层基准还需要带 SLS 补丁的 PyFK。周期驻波能量及检查点对照另用 `seven-group-4c`，需 FP64 Debug 测试程序。上述入口均不写波场快照，仅续算和检查点对照保留运行所需的临时检查点。

弹性复杂几何验证使用单卡 CUDA。通过 `scripts/run_tests.sh` 的 `--case` 选择短测 `elastic-geometry-preflight`，或选择正式长算例 `elastic-tilted-lamb`、`elastic-canyon-sh`、`elastic-sphere`。球形异常体验证需要 FP32 和 FP64 两套 Release 构建，完成 16 次 FP32 正演后自动执行 4 次 FP64 复核，详见验证报告。其他三项使用 FP32。波包通过内存初始化，仅保存 FP64 检波器记录。使用旧版生成的旋转、变形或多块拼接网格时，请从原始拓扑重新预处理。

三机制 SLS 验证使用固定检波器输出。选用 `sls` 套件执行边界、低频、高频及收敛扫描。该套件不包含全部 P0 检查。材料频带与无回波域波形检查分别为 `verification` 下的 `sls-material-band`、`sls-coupled-waveform`。制造解与非均匀 Q 对照分别为 `results` 下的 `sls-mms`、`sls-depth`。制造解默认调用 FP64 Debug 构建的 `build-debug-fp64/tests/test_mms_viscoelastic`。其他套件中的部分算例需要波场输出。

`results` 下的 `sls-surface` 使用单卡 FP64 和带 SLS 补丁的 PyFK，比较均匀半空间、三种双层模型、一种三层模型和一种五层模型的地表位移。该目标直接生成参考解。`sls-convergence` 继续执行全空间 C-PML 扫描和误差分解。两项均只保存固定检波器波形。使用 `bash scripts/run_tests.sh --case sls-surface,sls-convergence --strict` 单独执行这两个目标。运行目录下的 `surface.csv` 记录逐台验收结果，`convergence.csv` 记录全空间误差诊断。后者的退出码不检查历史 2% 参考线。

`sls-refine` 默认使用 FP64 执行收敛扫描和震源位置对照。`SEM_SLS_REFINE_DIR` 指定可复用的 FP64 记录目录，缺少记录时会启动计算。另设 `SEM_SLS_SOURCE_FP32_DIR` 可从独立目录只读加载角点、单元中心和偏离中心三组 FP32 震源记录。收敛扫描仍使用 FP64。复核方法见[验证报告的震源位置对照](docs/verification-report.md#%E9%9C%87%E6%BA%90%E4%BD%8D%E7%BD%AE%E5%AF%B9%E7%85%A7)。

Use `scripts/run_tests.sh` as the unified automated entry point for unit tests, syntax/config checks, canonical pipelines, verification benchmarks, the seven-group FP64 suite, studies, and opt-in heavy `results/` / `meshsize/` suites:

```bash
# List all suites, cases, and build requirements
bash scripts/run_tests.sh --list

# Default quick suite (strict mode): pytest (0 skipped), C++ preprocess smoke, FP32/FP64 ctest, reference solvers, and --check across all cases
bash scripts/run_tests.sh

# Full automated verification (unit + check + canonical + verification + seven-group)
bash scripts/run_tests.sh --suite standard

# Allow missing prerequisites or inner skips to report SKIP without failing exit code
bash scripts/run_tests.sh --suite studies --allow-skip

# Run only the seven-group FP64 scientific suite (or selected cases)
bash scripts/run_tests.sh --suite seven-group
bash scripts/run_tests.sh --case seven-group-1,seven-group-2,reciprocity

# Direct seven-group driver
.venv/bin/python examples/verification/seven_group_suite.py --group all
```

Individual commands remain available directly (`pytest`, `ctest`, `scripts/run_all_examples.sh`, and `examples/verification/*/forward.sh` / `run.sh`). Logs and summaries are written to `log/test_runs/`.

See [AGENTS.md](AGENTS.md) for engineering conventions and module contracts, and [docs/verification-report.md](docs/verification-report.md) for acceptance thresholds, verification results, and known validation boundaries.
