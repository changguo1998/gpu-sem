# gpu-sem Verification Report

Standalone record of acceptance thresholds, verified analytical benchmark results, automated test runs, and known validation boundaries. Engineering conventions and module contracts live in [AGENTS.md](../AGENTS.md); build and run instructions live in [README.md](../README.md).

No raw HDF5 simulation outputs or mesh artifacts are stored in the repository; every benchmark can be reproduced with the commands listed below.

## Environment & Scope

- **Date**: 2026-12-25
- **GPU**: NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM)
- **Toolchain** (`source scripts/env.sh`): `openmpi@5.0.10`, `cuda@13.2.1`, `hdf5@1.14.6`, `eigen@3.4.0`, `metis@5.1.0`, `llvm@22.1.5`
- **Build tested**: FP32 Release CUDA+MPI (`SEM_BIN_DIR=$PWD/bin`) + Python pytest suite (`.venv/bin/pytest`)

## Acceptance Thresholds

| Suite / Case | Acceptance Criteria |
| --- | --- |
| `examples/canonical/halfspace` (0–2 s) | `corr >= 0.98`, fitted `L2 <= 0.10`, `scale in [0.8, 1.2]` (`SEM = scale * reference`, enforced by [verify_waveform.py](../examples/_shared/verify_waveform.py)) |
| `examples/canonical/layer` (0–2 s) | `corr >= 0.98`, fitted `L2 <= 0.20`, `scale in [0.8, 1.2]` |
| `examples/canonical/fullspace-cubic` | `corr >= 0.80`, `scale in [0.8, 1.2]` (`0.80–0.95` logged as correlation warning) |
| Finite-Q SLS (`finite-q-s` / `finite-q-p`) | Shear spectral ratio `<= 12%` amplitude / `<= 0.11 rad` phase; P-wave spectral ratio `<= 10%` amplitude / `<= 0.10 rad` phase; full-waveform `L2 <= 2%`, `scale in [0.98, 1.02]`, `corr >= 0.999` |
| Reference time convergence (`fullspace-40cube`, `halfspace-50x50x25`) | Successive refinement change `<= 0.2%` (`<= 0.05%` vs direct integral in `fullspace-40cube`) |
| `examples/verification/periodic/forward.sh --smoke` | Debug + FP64 + MPI + CUDA; `1e-12` / `1e-16` tolerances |
| `examples/verification/oblique-deformed` | `N=4`: all 8 fields `<= 5e-3`, mode-purity invariants `<= 1e-3`, monotonic `N=2,3,4` convergence |
| `examples/verification/free-surface-rayleigh` | All 8 fields `<= 5e-3`, free-surface zero traction `<= 5e-3`, phase speed `<= 1e-3`, retrograde polarization and depth reversal match analytical |
| `examples/verification/visco-interface` (P-SV / SH) | Full-domain fields, interface normal traction, and Zoeppritz ratios `<= 2%`; active SLS memory difference `> 2%`; interface strain jump `> 5%` |
| `examples/verification/finite-q-coupled` | Coupled S `<= 12% / 0.11 rad`, coupled P `<= 10% / 0.10 rad`, `pressure == -tr(stress)/3 <= 1e-6`, `kappa*(f0)/kappa_U <= 5% / 0.05 rad` |
| `examples/verification/cpml-nonuniform` | Exact physical PML face widths, 0–8 s Stokes `corr >= 0.98`, `scale in [0.90, 1.10]`, `L2 <= 0.10`, 12–20 s `late/peak < 2%`, non-growing tail RMS |
| `examples/verification/grazing` vs `expanded` | Pure C-PML grazing reflection ratio `max_station <= 5%` |

## Analytical Verification Suite Results (`examples/verification/`)

### 1. `oblique-deformed` (3D oblique P/S on smoothly deformed periodic mesh)

- **Setup**: `8^3` periodic deformed hex mesh (`off_diag = 0.199`), all 8 output fields, FP32 solver via `--resume`.
- **Commands**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cuda
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cuda --convergence
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/oblique-deformed/forward.sh cpu --ranks 2
  ```

| Wave | Backend | `displacement` | `velocity` | `acceleration` | `strain` | `stress` | `rotation` | `divergence` | `pressure` | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P (`N=4`) | CUDA | `7.58e-6` | `2.21e-5` | `9.54e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (2 ranks) | `7.52e-6` | `2.23e-5` | `9.73e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| S (`N=4`) | CUDA | `5.58e-6` | `2.03e-5` | `1.60e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (2 ranks) | `5.57e-6` | `2.04e-5` | `1.63e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |

Spectral order convergence (`CUDA`, monotonic `N=2, 3, 4`):

| Wave | `N=2` (`dt=0.0040 s`) | `N=3` (`dt=0.0030 s`) | `N=4` (`dt=0.0020 s`) | Verdict |
| --- | --- | --- | --- | --- |
| P `disp_rel_l2` | `7.44e-3` | `2.34e-4` | `7.58e-6` | PASS |
| P `stress_rel_l2` | `3.79e-2` | `2.84e-3` | `1.75e-4` | PASS |
| S `disp_rel_l2` | `3.40e-3` | `1.17e-4` | `5.59e-6` | PASS |
| S `stress_rel_l2` | `6.96e-2` | `5.80e-3` | `3.34e-4` | PASS |

### 2. `free-surface-rayleigh` (analytical Rayleigh surface wave)

- **Setup**: `c_R = 2742.5789 m/s`, `t = 1.500 s`, free surface at `z = 0`, stretched depth to `24 km`.
- **Commands**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/free-surface-rayleigh/forward.sh cuda
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/free-surface-rayleigh/forward.sh cpu
  ```

| Backend | All 8 fields `rel_l2` | Zero traction (`z=0`) | Phase speed error | Retrograde phase error | `ux(1.5 km)/ux(0)` | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| CUDA | `2.22e-5`–`1.41e-3` | `2.17e-4` | `3.47e-6` (`2742.5884 m/s`) | `1.12e-2 rad` | `-0.2024` (exact `-0.2024`) | PASS |
| CPU | `2.22e-5`–`1.42e-3` | `2.27e-4` | `3.48e-6` (`2742.5884 m/s`) | `1.12e-2 rad` | `-0.2024` (exact `-0.2024`) | PASS |

### 3. `visco-interface` (viscoelastic planar interface complex Zoeppritz)

- **Setup**: Contrasting elastic moduli and `(Q_mu, Q_kappa) = (25, 40)` vs `(60, 100)` at `f_0 = 2.0 Hz`, 3-mechanism SLS with exact initial memory state via `--resume`, element-local interface station.
- **Command**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/visco-interface/forward.sh cuda
  ```

| Mode | `t` (s) | Full-domain `rel_l2` | `sls_vs_elastic` | `iface_traction` | `iface_strain_jump` | Zoeppritz coefficient ratios | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P-SV | `8.600` | `disp=2.99e-3`, `vel=3.05e-3`, `strain=3.53e-3`, `stress=3.17e-3`, `pressure=3.11e-3` | `2.43e-2` | `2.90e-3` | `9.67e-1` | `r_p=0.999972` (`2.80e-5`), `r_s=0.999930` (`7.00e-5`), `t_p=1.000050` (`5.03e-5`), `t_s=0.999938` (`6.21e-5`) | PASS |
| SH | `14.500` | `disp=4.47e-3`, `vel=4.54e-3`, `strain=5.53e-3`, `stress=5.46e-3` | `3.45e-2` | `1.61e-2` | `8.53e-1` | `r_sh=0.999488` (`5.12e-4`), `t_sh=1.000022` (`2.25e-5`) | PASS |

### 4. `finite-q-coupled` (coupled finite `Q_mu = 25, Q_kappa = 35`)

- **Setup**: Oblique force `[0.8, 0.6, 0.0]` at element center `(9500, 11500, 11500)` m, `float64` stations with all 8 fields.
- **Command**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-coupled/run.sh cuda
  ```

| Mode | `0.750 Hz` (`amp / phase`) | `0.875 Hz` (`amp / phase`) | `1.000 Hz` (`amp / phase`) | Verdict |
| --- | --- | --- | --- | --- |
| Coupled shear | `0.0132 / 0.0024 rad` | `0.0080 / 0.0021 rad` | `0.0019 / 0.0067 rad` | PASS |
| Coupled longitudinal | `0.0428 / 0.0641 rad` | `0.0017 / 0.0586 rad` | `0.0433 / 0.0440 rad` | PASS |

Constitutive checks: `pressure == -tr(stress)/3` relative L2 `3.43e-8` (`<= 1e-6`); `kappa*(f0)/kappa_U` amplitude error `0.0006` (`<= 0.05`), phase error `0.0005 rad` (`<= 0.05`).

### 5. `cpml-nonuniform` (non-uniform stretched mesh, asymmetric C-PML, 20 s)

- **Setup**: `20^3` stretched mesh with exact physical PML widths `[5000, 5900, 6100, 5000, 5000, 5900]` m, 6 interior stations, `20.0 s` simulation.
- **Command**:
  ```bash
  SEM_BIN_DIR="$PWD/bin" bash examples/verification/cpml-nonuniform/run.sh cuda
  ```

| Station | `corr` (0–8 s) | `scale` | Fitted `L2` | `late/peak` (12–20 s) | `tail/mid` RMS | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `NEAR_XMIN` | `0.99997` | `0.9972` | `0.0077` | `5.83e-5` | `0.251` | PASS |
| `NEAR_XMAX` | `0.99997` | `0.9982` | `0.0079` | `5.40e-5` | `0.274` | PASS |
| `NEAR_YMIN` | `0.99997` | `0.9967` | `0.0081` | `3.98e-5` | `0.213` | PASS |
| `NEAR_YMAX` | `0.99996` | `0.9977` | `0.0084` | `2.96e-5` | `0.474` | PASS |
| `NEAR_ZMIN` | `0.99997` | `0.9976` | `0.0075` | `7.72e-5` | `0.259` | PASS |
| `CORNER` | `0.99998` | `1.0000` | `0.0055` | `1.49e-4` | `0.230` | PASS |

Constitutive checks: `stress_err = 4.38e-8`, `pressure_err = 3.51e-8` (PASS).

### 6. Upgraded Existing Verification Benchmarks (`CUDA`)

| Benchmark | Command | Result | Verdict |
| --- | --- | --- | --- |
| `finite-q-s` (`Q_mu = 20`) | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-s/run.sh cuda` | `0.750 / 0.875 / 1.000 Hz`: `amp_err = 0.0158 / 0.0016 / 0.0140`, `phase_err = 0.0285 / 0.0243 / 0.0178 rad` | PASS |
| `finite-q-p` (`Q_kappa = 20`) | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/finite-q-p/run.sh cuda` | `0.750 / 0.875 / 1.000 Hz`: `amp_err = 0.0758 / 0.0363 / 0.0094`, `phase_err = 0.0390 / 0.0606 / 0.0888 rad` | PASS |
| `grazing` vs `expanded` | `SEM_BIN_DIR="$PWD/bin" bash examples/verification/grazing/run.sh cuda` | `4/8/12/16/20 km` `refl_ratio = 0.001002 / 0.001524 / 0.003168 / 0.010679 / 0.016825`; `GLOBAL = 0.001720` | PASS |

## Automated Test Suite & Pipeline Checks

- `source scripts/env.sh && .venv/bin/pytest tests -q`: **260 passed, 2 skipped** (15.53 s)
- `bash scripts/run_all_examples.sh --dry-run`: lists `examples/canonical/{halfspace,layer,fullspace-cubic}` (PASS)
- `forward.sh --check` across all 19 verification/study/canonical entries (PASS)
- `.venv/bin/ruff check examples tests preprocess tools`: All checks passed

## Validation Boundaries & Known Limitations

1. **Full-space error decomposition**: Reference-time handling errors are isolated, but residual discrepancies are not yet decomposed into source representation, spatial discretization, and boundary effects.
1. **Grid convergence studies**: Three-grid centered-vertical-force tests show monotonic error reduction with fixed 26 stations, timestep, and PML width; the five-grid eccentric-force slight uptick at the finest level is not yet separated.
1. **Strict surface vs shallow source**: Surface vs 1 m continuity checks only establish proximity; spectral-order verification for strict surface sources and refined reference checks for the 1 km baseline remain pending.
1. **Layered interface sources**: PyFK rejects exact free-surface sources and uses a 1 m depth approximation for 0 m SEM cases. Exact 500 m interface point source was checked on 22×22×11 (0.15% vs PyFK 499.9/500.1 m); exact 1 km interface source on 50×50×25 is untested.
1. **Finite Q & LOH variants**: Current `loh1`/`loh3` benchmarks use point forces and cannot be compared directly against original moment-tensor reference waveforms. Higher-frequency broadband multi-layer SLS remains uncovered.
1. **Multi-GPU halo exchange**: Single-GPU CUDA vs CPU-MPI consistency and single-GPU `*_mpi_cuda` rank reduction are verified; cross-GPU MPI halo exchange requires verification on hosts with `>= 2` GPUs.
1. **Restart/resume scope**: C-PML, SLS, and station shard resume consistency (`tests/test_restart_trajectory.py`) are verified on small grids only (not large production runs).
1. **Periodic plane-wave spatial convergence**: FP32 P-wave time-extrapolated error turns upward from 16³ to 24³ (observed order −0.28); use FP64 (`--double`) for fine-grid spatial convergence studies. Oblique 3D P/S waves on smoothly deformed meshes with full non-diagonal `dxi_dx` and monotonic `N=2,3,4` spectral order convergence are verified in `examples/verification/oblique-deformed` (CUDA + 2-rank CPU MPI).
1. **Large layered horizontal refinement**: Archived refined records end at 7.3 s; 7.3–10 s remains uncompared.
1. **Non-uniform grid PML width**: Structured rectangular grids compute one PML width per face from actual outer element spans; asymmetric stretched meshes and 20 s stability are verified in `examples/verification/cpml-nonuniform` (`late/peak <= 1.5e-4`), and grazing-incidence reflections vs `expanded` are verified in `examples/verification/grazing` (`global=0.17%`, `max_station=1.68%`). Spatially varying PML width along a face remains unverified.
1. **Elastic & viscoelastic interface scope**: Planar elastic Zoeppritz mode conversion and supercritical evanescent transmission are verified (`0.080%–0.176%` fine-grid relative L2); planar viscoelastic P-SV and SH interfaces across contrasting moduli and `(Q_mu, Q_kappa)` are verified in `examples/verification/visco-interface` (Zoeppritz ratio errors `<= 5.1e-4`, interface normal traction `0.29%` P-SV / `1.61%` SH). Curved, non-planar, and anisotropic interfaces remain unverified.
1. **Material discontinuities & fluid limit**: Material evaluation relies on interior-probe one-sided sampling without per-cell material tags (inspect `unresolved` entries on steep gradients or thin layers). Trilinear 8-node hexahedra cannot represent intra-element discontinuities. The elastic kernel skips `mu <= 0`, so `vs = 0` alone does not model fluid acoustics or fluid-solid coupling.
1. **Interface strain representation**: `station_output` and `sem_wavefield2vtk_detail` preserve per-element strain discontinuities across welded solid interfaces with different moduli, while `sem_wavefield2vtk` cell-averages per element.
