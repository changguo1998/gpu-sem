# gpu-sem Verification Report

Standalone record of acceptance thresholds, verified analytical benchmark results, automated test runs, and known validation boundaries. Engineering conventions and module contracts live in [AGENTS.md](../AGENTS.md); build and run instructions live in [README.md](../README.md).

No raw HDF5 simulation outputs or mesh artifacts are stored in the repository; every benchmark can be reproduced with the commands listed below.

## Environment & Scope

- **Date**: 2026-12-25
- **GPU**: NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM)
- **Toolchain** (`source scripts/env.sh`): `openmpi@5.0.10`, `cuda@13.2.1`, `hdf5@1.14.6`, `eigen@3.4.0`, `metis@5.1.0`, `llvm@22.1.5`
- **Build tested**: FP32 Release/Debug CUDA+MPI (default, restored after verification), FP64 Release/Debug CUDA+MPI, C++/CUDA Catch2 (`ctest`), and Python pytest suite (`.venv/bin/pytest`)

## Scientific Correctness Criteria Summary

| # | Scientific / Numerical Criterion | Verified Benchmarks | Key Quantitative Evidence |
| --- | --- | --- | --- |
| 1 | 3D elastodynamics & constitutive laws | `oblique-deformed`, `fullspace-cubic`, `fullspace-expanded`, `finite-q-coupled`, `cpml-nonuniform` | Mode-purity invariants `1.11e-4–1.96e-4`; Stokes `corr >= 0.9998`, `scale=1.001`; `pressure == -tr(stress)/3` error `3.43e-8–3.51e-8` (FP32) / `0–4.52e-16` (FP64) |
| 2 | High-order SEM spatial discretization & curvilinear geometry | `oblique-deformed`, `results/refinement/periodic.sh`, `meshsize` | Non-diagonal `dxi_dx` all 8 fields `5.57e-6–3.34e-4`, monotonic `N=2→3→4` `p`-convergence (`7.44e-3→7.58e-6`); FP64 `h`-convergence to `5.04e-7` (P) / `7.10e-6` (S), order `4.1–8.6`, exact 1D modal match `<= 3.65e-12`; `meshsize` `18³–28³` `fitted L2` `0.0041→0.0023` |
| 3 | Explicit Newmark time integration & conservation | `results/periodic/suite.sh` | `48³` exact 2nd-order temporal convergence `1.98–2.00`, 4× phase-lag drop per `dt` halving; 15 s `\|energy drift\| <= 9.32e-13` (`24³–48³`), parasitic `leakage <= 2.61e-15` |
| 4 | Free-surface BC & surface waves | `free-surface-rayleigh`, `halfspace`, `halfspace-50x50x25` | Zero traction (`z=0`) `2.17e-4` (FP32) / `1.28e-4` (FP64), phase speed err `3.47e-6`, retrograde `1.12e-2 rad`, depth reversal `-0.2024`; 3D Lamb `500 m–14 km` `corr=0.99938–1.0000` |
| 5 | Welded interfaces & layered propagation | `results/elastic/`, `visco-interface`, `layer`, `layer-shallow-source`, `layer-surface-source-cpp` | Normal `R=-0.2 / T=+0.8` err `<= 6.7e-6`; oblique P/SV/SH & supercritical evanescent `L2=0.080%–0.176%`; viscoelastic complex Zoeppritz err `<= 5.12e-4`, normal traction `0.29%–1.61%`, element-local strain jump preserved; layered vs PyFK 0–2 s `corr=0.99989–0.99999`, `fitted L2=0.52%–1.54%` |
| 6 | Three-mechanism SLS attenuation & causal dispersion | `finite-q-s`, `finite-q-p`, `finite-q-coupled`, `results/sls/convergence.py` | Independent/coupled `Q_mu`/`Q_kappa` spectral checks pass (`kappa*(f0)/kappa_U` `0.06% / 0.0005 rad`); vs patched SeisCL 3D `0.44%–0.85%` at `dt=8.33 ms`, `corr >= 0.99996` |
| 7 | C-PML absorbing boundaries & long-time stability | `cpml-nonuniform`, `grazing` vs `expanded`, `results/sls/convergence.py` (`pml_scan`) | Asymmetric stretched 6-face widths, 20 s `late/peak <= 1.49e-4`, decaying tail RMS; grazing `refl_ratio=0.10%–1.68%` (`GLOBAL=0.17%`); monotonic `pml5/7` vs `pml10` reflection drop `0.015%–0.238%` |
| 8 | Backend, parallel, precision & restart invariance | `periodic --smoke`, CPU-MPI cross-checks, FP32 vs FP64, `tests/test_restart_trajectory.py` | CUDA vs 1/2/3/4/8/16-rank CPU MPI: FP64 `<= 2.51e-18`, FP32 4–6 digits; FP32 vs FP64 roundoff floor quantified; small-grid `--resume` trajectory invariance with C-PML, SLS, and stations |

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
| P (`N=4`) | CUDA (FP32) | `7.58e-6` | `2.21e-5` | `9.54e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (2 ranks) | `7.52e-6` | `2.23e-5` | `9.73e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (4 ranks) | `7.47e-6` | `2.25e-5` | `9.89e-5` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| P (`N=4`) | CPU MPI (8 ranks) | `7.38e-6` | `2.29e-5` | `1.02e-4` | `2.10e-4` | `1.75e-4` | `1.11e-4` (inv) | `1.53e-4` | `1.53e-4` | PASS |
| S (`N=4`) | CUDA (FP32) | `5.58e-6` | `2.03e-5` | `1.60e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (2 ranks) | `5.57e-6` | `2.04e-5` | `1.63e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (4 ranks) | `5.58e-6` | `2.07e-5` | `1.67e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |
| S (`N=4`) | CPU MPI (8 ranks) | `5.57e-6` | `2.10e-5` | `1.73e-4` | `2.53e-4` | `3.34e-4` | `1.95e-4` | `1.96e-4` (inv) | `1.42e-4` (inv) | PASS |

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

### 7. `periodic --smoke` (FP64 Debug, 1/2/3-rank CPU MPI & CUDA)

- **Command**: `SEM_BIN_DIR="$PWD/bin-debug-fp64" bash examples/verification/periodic/forward.sh --smoke` (auto-selects `bin-debug-fp64/` when present and `SEM_BIN_DIR` is unset)
- **CLI option validation**: rejected `--dt 0.1` (`CFL limit`), `--output-dt 0.007` (`positive multiples`), and `--output-dt 0.03` (`must divide duration`).

| Wave | Step `0` rel L2 `[disp, vel, acc]` | Step `20` rel L2 `[disp, vel, acc]` | Max abs diff vs 1-rank CPU (`2r / 3r / CUDA`) | Verdict |
| --- | --- | --- | --- | --- |
| P | `[1.23e-15, 6.90e-16, 6.54e-4]` | `[9.96e-5, 8.87e-5, 5.77e-4]` | `8.06e-19 / 8.06e-19 / 1.43e-18` (`< 1e-16`) | PASS |
| S | `[2.32e-15, 2.17e-15, 4.09e-3]` | `[4.61e-4, 8.87e-4, 3.88e-3]` | `2.51e-19 / 5.49e-19 / 2.51e-18` (`< 1e-16`) | PASS |

### 8. CPU / CPU-MPI Cross-Validation (FP32)

| Benchmark | Backend | Key Metrics | Verdict |
| --- | --- | --- | --- |
| `visco-interface` | CPU (1 rank) | P-SV `disp=2.99e-3, vel=3.05e-3, strain=3.53e-3, stress=3.17e-3, p=3.11e-3, sls_vs_elastic=2.43e-2, iface_traction=2.90e-3, iface_strain_jump=9.67e-1`, `r_p=0.999972 (2.80e-5), r_s=0.999930 (7.00e-5), t_p=1.000050 (5.03e-5), t_s=0.999938 (6.21e-5)`; SH `disp=4.47e-3, vel=4.54e-3, strain=5.53e-3, stress=5.46e-3, sls_vs_elastic=3.45e-2, iface_traction=1.61e-2, iface_strain_jump=8.53e-1`, `r_sh=0.999488 (5.12e-4), t_sh=1.000022 (2.25e-5)` | PASS |
| `finite-q-coupled` | CPU MPI (2 ranks) | Shear `0.750/0.875/1.000 Hz`: `amp=0.0132/0.0080/0.0019`, `phase=0.0024/0.0021/0.0067 rad`; longitudinal: `amp=0.0428/0.0017/0.0433`, `phase=0.0641/0.0586/0.0440 rad`; `pressure == -tr(stress)/3`: `0.0000e+00`; `kappa*(f0)/kappa_U`: `amp=0.0006, phase=0.0005 rad` | PASS |
| `cpml-nonuniform` | CPU MPI (2 ranks) | All 6 face widths exact; 6 stations `corr=0.99996–0.99998`, `scale=0.9967–1.0000`, `l2=0.0055–0.0084`, `late/peak=2.96e-5–1.49e-4`, `tail/mid=0.213–0.474`; `stress_err=2.48e-8`, `pressure_err=0.000e+00` | PASS |
| `finite-q-s` | CPU MPI (2 ranks) | `0.750/0.875/1.000 Hz`: `amp_err=0.015766/0.001564/0.014022`, `phase_err=0.028491/0.024306/0.017811 rad` (matches CUDA to 6 digits) | PASS |
| `finite-q-p` | CPU MPI (8 ranks) | `0.750/0.875/1.000 Hz`: `amp_err=0.075807/0.036281/0.009375`, `phase_err=0.039044/0.060648/0.088803 rad` (matches CUDA to 6 digits; passes directly via `run.sh cpu`, reading `n_ranks` from `config.py`) | PASS |

### 9. FP32 vs FP64 Precision Comparison (CUDA Release)

| Benchmark | Metric | FP32 (`bin/`) | FP64 (`bin-fp64/`, `--fp64`) | Observation |
| --- | --- | --- | --- | --- |
| `oblique-deformed` (P, `N=4`) | `disp / vel / acc / strain / stress / rot(inv) / div / p` | `7.58e-6 / 2.21e-5 / 9.54e-5 / 2.10e-4 / 1.75e-4 / 1.11e-4 / 1.53e-4 / 1.53e-4` | `7.55e-6 / 2.18e-5 / 9.04e-5 / 2.10e-4 / 1.75e-4 / 1.11e-4 / 1.53e-4 / 1.53e-4` | Spatial/temporal error dominates |
| `oblique-deformed` (S, `N=4`) | `disp / vel / acc / strain / stress / rot / div(inv) / p(inv)` | `5.58e-6 / 2.03e-5 / 1.60e-4 / 2.53e-4 / 3.34e-4 / 1.95e-4 / 1.96e-4 / 1.42e-4` | `5.54e-6 / 1.98e-5 / 1.44e-4 / 2.53e-4 / 3.34e-4 / 1.95e-4 / 1.96e-4 / 1.41e-4` | Slight `acc` improvement |
| `free-surface-rayleigh` | `rel_l2` range / `zero_traction (z=0)` / `phase_speed_err` / `retrograde` | `2.22e-5–1.41e-3` / `2.17e-4` / `3.47e-6` / `1.12e-2 rad` | `2.17e-5–9.02e-4` / `1.28e-4` / `3.35e-6` / `1.12e-2 rad` | `zero_traction` and `acc` (`9.02e-4`) tighten in FP64 |
| `visco-interface` (P-SV) | `disp / vel / strain / stress / p / r_p err / r_s err / t_p err / t_s err` | `2.99e-3 / 3.05e-3 / 3.53e-3 / 3.17e-3 / 3.11e-3 / 2.80e-5 / 7.00e-5 / 5.03e-5 / 6.21e-5` | `2.98e-3 / 3.05e-3 / 3.52e-3 / 3.16e-3 / 3.10e-3 / 2.74e-5 / 6.93e-5 / 5.06e-5 / 6.15e-5` | Discretization error dominates |
| `visco-interface` (SH) | `disp / vel / strain / stress / iface_traction / r_sh err / t_sh err` | `4.47e-3 / 4.54e-3 / 5.53e-3 / 5.46e-3 / 1.61e-2 / 5.12e-4 / 2.25e-5` | `4.46e-3 / 4.52e-3 / 5.52e-3 / 5.45e-3 / 1.61e-2 / 5.10e-4 / 2.33e-5` | Discretization error dominates |
| `cpml-nonuniform` | 6 stations (`corr / scale / l2 / late/peak`) | `0.99996–0.99998 / 0.9967–1.0000 / 0.0055–0.0084 / 2.96e-5–1.49e-4` | `0.99996–0.99998 / 0.9967–1.0000 / 0.0055–0.0084 / 2.96e-5–1.49e-4` | Identical macro wavefield |
| `cpml-nonuniform` | `stress_err / pressure_err` | `4.38e-8 / 3.51e-8` | `4.52e-16 / 0.000e+00` | Drops to FP64 machine epsilon |

## Canonical, Study & Interface Verification Results

### 1. Pure Elastic Planar Interfaces (`results/elastic/`)

- **Normal-incidence density-jump interface** (`results/elastic/interface.py`, impedance jump `1.5×`, exact `R = -0.2` at `side=-1`, `T = +0.8` at `side=+1`):

| Axis | Side | `8` cubes (`amp / err / rel_res`) | `12` cubes (`amp / err / rel_res`) | `16` cubes (`amp / err / rel_res`) |
| --- | --- | --- | --- | --- |
| `x` | `-1` (R) | `-0.200038 / 3.84e-5 / 4.63e-3` | `-0.200015 / 1.50e-5 / 1.84e-3` | `-0.200007 / 6.69e-6 / 1.13e-3` |
| `x` | `+1` (T) | `+0.799970 / 3.01e-5 / 1.16e-3` | `+0.799993 / 7.20e-6 / 4.59e-4` | `+0.800001 / 6.06e-7 / 2.83e-4` |
| `y` | `-1` (R) | `-0.200114 / 1.14e-4 / 1.05e-2` | `-0.199939 / 6.12e-5 / 3.95e-3` | `-0.199987 / 1.28e-5 / 2.18e-3` |
| `y` | `+1` (T) | `+0.799871 / 1.29e-4 / 2.62e-3` | `+0.800051 / 5.12e-5 / 9.93e-4` | `+0.800003 / 2.91e-6 / 5.48e-4` |

- **Oblique Zoeppritz & supercritical evanescent transmission** (`results/elastic/zoeppritz.py`, `bin-debug/sem_solver_elastic_cuda`):

| Case | Mesh | `full_field l2` | Amplitude / Coefficient Errors | Verdict |
| --- | --- | --- | --- | --- |
| `uniform_p_30deg` | `160×8×2` | `0.1155%` | `t_p=1.50e-5` | PASS |
| `oblique_p_30deg` | `240×10×2` | `0.1758% / 0.1720%` | `r_p=1.46e-7, r_s=7.04e-7, t_p=1.27e-5, t_s=9.32e-7` | PASS |
| `oblique_sv_20deg` | `240×13×2` | `0.0891% / 0.0937%` | `r_p=9.50e-7, r_s=2.01e-7, t_p=1.93e-7, t_s=8.25e-6` | PASS |
| `oblique_sh_30deg` | `192×9×2` | `0.0856% / 0.0804%` | `r_sh=8.03e-7, t_sh=8.69e-6` | PASS |
| `postcritical_p_65deg` | `280×3×2` | `0.1632% / 0.1025%` | `r_p=3.73e-4, r_s=1.07e-3, t_p=3.07e-4, t_s=2.97e-4` | PASS |
| `postcritical_p_65deg` | `400×5×2` | `0.1494% / 0.1514%` | `r_p=1.41e-3, r_s=5.00e-4, t_p=1.36e-3, t_s=4.00e-4` | PASS |

### 2. Canonical Pipelines (`examples/canonical/`, `bash scripts/run_all_examples.sh`)

Full suite result: **3/3 PASSED** (`halfspace`, `layer`, `fullspace-cubic`, `0 failed, 0 skipped`, total wall time `2m04s`).

| Case | Setup | Key Metrics | Verdict |
| --- | --- | --- | --- |
| `fullspace-cubic` | `5,832` elements (`18³`), CUDA (`480` steps in `5.44 s`), 50 interior receivers vs Stokes | `mean_corr=1.0000`, `mean_l2=0.0083`, `scale=1.001`, `scale-fitted L2=0.0064` (`[0,2) lambda_s`: `1.0000`, `[2,4)`: `0.9999`) | PASS |
| `fullspace-cubic` (GPU vs 16r CPU MPI) | `compare_solvers.py` strain (`n_common=35,937`, no partition symlink) | Step `240`: `rel_l2=8.84e-6, corr=1.00000000`; Step `420`: `rel_l2=3.04e-3, corr=0.99999539` | CONSISTENT |
| `halfspace` | 16-rank CPU MPI (`5,324` elements, `1,000` steps in `19.4 s`) vs Johnson (1974) Lamb | P01 (0–2 s): `corr=0.999772, fitted_rel_l2=0.021340, scale=1.004514`; 0–5 s `compare.py`: `rel_l2=2.19e-2, scale=0.9951, fitted_l2=2.14e-2`; 10 stations 0–2 s `corr=0.9997–1.0000, rel_l2=0.0072–0.0226, scale=0.9914–1.0032`; 0–5 s `corr=0.9973–1.0000, rel_l2=0.0091–0.0730` | PASS |
| `layer` | 16-rank CPU MPI (`5,324` elements, `1,000` steps in `19.92 s`) vs PyFK (`sdep=278 m, rdep=0 m`) | P01 (0–2 s): `corr=0.999981, fitted_rel_l2=0.006079, scale=1.000158`; 0–5 s `compare.py`: `rel_l2=5.78e-3, max_abs=2.35e+4, scale=0.999631, fitted_l2=5.77e-3` | PASS |

### 3. Studies (`examples/studies/`)

- **`layer-shallow-source/compare.sh`** (16-rank CPU MPI, `5,324` elements, `1,000` steps in `20.53 s`, `source_z=100 m` vs PyFK `sdep=100 m, rdep=0 m`):
  - 0–2 s `verify_waveform.py`: `corr=0.999987`, `fitted_rel_l2=0.005158`, `scale=0.998705` -> **PASS**.
  - 0–5 s `compare.py`: `rel_l2=5.09e-3`, `max_abs=2.91e+4`, `best-fit scale=1.000965`, `scaled rel_l2=5.00e-3`.
- **`layer-surface-source-cpp`** (`run.sh` + `compare_theory.sh`, pure C++ preprocess, strict free-surface `source_z=0 m`, `5,324` elements, `484` free / `1,452` absorbing surfaces, `solver_dt=5.0e-3 s`, `1,000` steps in `8.61 s` CUDA vs PyFK `sdep=1 m, rdep=0 m` approximation):
  - `verify_output`: `500` wavefield records + `stations.h5` verified finite and nonzero -> **PASS**.
  - 0–2 s `verify_waveform.py`: `corr=0.999887`, `fitted_rel_l2=0.015383`, `scale=0.999302` -> **PASS**.
  - Window breakdown: `[0,2.5)s` `corr=0.999752, fitted_rel_l2=0.023221, scale=0.999818`; `[0,3.0)s` `corr=0.998989, fitted_rel_l2=0.046900, scale=0.998930`.
  - Full 0–5 s `compare.py`: `rel_l2=8.90e-1, max_abs=2.29e+7` caused solely by PyFK late-time `suppression_sigma=8.0` un-damping blow-up for `sdep=1 m, rdep=0 m` (`[3,4)s` `max|ref|=1.72e+6`, `[4,5)s` `max|ref|=2.29e+7` from `step_response` tail amplification before clamping to 0 at `4.90–4.99 s`; SEM decays cleanly from `5.62e+6` in `[1,2)s` to `2.90e+6`, `4.07e+5`, and `5.60e+4` in `[4,5)s`).
- **`fullspace-expanded/compare.sh`**: `21,952` elements (`28³`), `17.69 s` CUDA, 50 interior receivers vs Stokes: `mean_corr=0.9998`, `mean_l2=0.0178`, `scale=1.001`, `scale-fitted L2=0.0143` (`[0,2): 1.0000`, `[2,4): 0.9998`, `[4,6): 0.9996`) -> **PASS**.
- **`fullspace-40cube/check_reference_convergence.py`** (15 interior receivers, refinements `1..128`): final relative change `1.1356e-4` (`<= 2e-3`), final exact relative error `1.7382e-5` (`<= 5e-4`), `legacy_relative_error = 0.3080` -> **PASS**.
- **`halfspace-50x50x25/run.sh`** (`62,500` elements / `4,080,501` nodes, `14.8 s` preprocess, `28.0 s` CUDA solve, Johnson Lamb `refinement=64..128`):
  - `2 km`: `corr=0.999977, scale=1.000328, fitted_l2=0.006751`
  - `5 km`: `corr=0.999920, scale=1.000669, fitted_l2=0.012647`
  - `8 km`: `corr=0.999791, scale=1.000402, fitted_l2=0.020423`
  - `11 km`: `corr=0.999612, scale=1.000236, fitted_l2=0.027870`
  - `14 km`: `corr=0.999376, scale=0.999914, fitted_l2=0.035308`
  - All 5 offsets with converged reference -> **PASS**.
- **`meshsize/run_study.sh`** (five-grid convergence, 64 fixed receivers, `800` steps, `dt=0.01 s`, `f0=1.0 Hz`):

| Grid | `n_nodes` | `mean_corr` | `mean_l2` | `scale` | `scale-fitted L2` | Solve time (s) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fullspace18` | `35,937` | `1.0000` | `0.0039` | `1.000` | `0.0041` | `8.6` | PASS |
| `fullspace20` | `35,937` | `1.0000` | `0.0030` | `1.000` | `0.0028` | `10.9` | PASS |
| `fullspace22` | `68,921` | `1.0000` | `0.0027` | `1.000` | `0.0024` | `14.3` | PASS |
| `fullspace24` | `68,921` | `1.0000` | `0.0026` | `1.000` | `0.0024` | `23.1` | PASS |
| `fullspace28` | `117,649` | `1.0000` | `0.0026` | `1.000` | `0.0023` | `82.4` | PASS |

### 4. SLS Viscoelastic Convergence & Error Decomposition (`results/sls/convergence.py`)

- **Command**: `source scripts/env.sh && OPENBLAS_NUM_THREADS=1 .venv/bin/python -u results/sls/convergence.py pml_scan wide_decomp --output tmp/sls_convergence.csv` (13 CUDA runs via `bin/sem_solver_viscoelastic_cuda` vs patched SeisCL 3D in `reference_solvers/.venv`; total wall time `8m15s`).
- `surface_wide` requires external archived PyFK `.npz` files via `--archive-dir` and is not run here.

| Group | Case | `dt` (ms) | `rel_l2` vs SeisCL | `early / late L2` | `scale` | `corr` | `lag` (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pml_scan` | `bulk_pml5` (`pt0/1`) | `16.67` | `0.926% / 2.262%` | `0.797/0.472%`, `1.193/1.922%` | `0.9999 / 1.0047` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `bulk_pml7` (`pt0/1`) | `16.67` | `0.920% / 2.238%` | `0.796/0.460%`, `1.195/1.892%` | `0.9999 / 1.0045` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `bulk_pml10` (`pt0/1`) | `16.67` | `0.917% / 2.227%` | `0.796/0.456%`, `1.195/1.879%` | `0.9999 / 1.0044` | `0.99996 / 0.99976` | `-0.88 / -1.30` |
| `pml_scan` | `joint_pml5` (`pt0/1/2`) | `16.67` | `2.272% / 2.545% / 2.374%` | `2.094/0.881%`, `1.047/2.320%`, `2.151/1.004%` | `1.0024 / 1.0003 / 1.0157` | `0.99975 / 0.99968 / 0.99985` | `-1.34 / -0.77 / -1.34` |
| `pml_scan` | `joint_pml7` (`pt0/1/2`) | `16.67` | `2.281% / 2.572% / 2.377%` | `2.100/0.890%`, `1.053/2.347%`, `2.148/1.018%` | `1.0025 / 1.0003 / 1.0157` | `0.99974 / 0.99967 / 0.99985` | `-1.34 / -0.77 / -1.34` |
| `pml_scan` | `joint_pml10` (`pt0/1/2`) | `16.67` | `2.283% / 2.585% / 2.382%` | `2.102/0.891%`, `1.055/2.360%`, `2.147/1.030%` | `1.0025 / 1.0003 / 1.0157` | `0.99974 / 0.99967 / 0.99984` | `-1.34 / -0.77 / -1.33` |
| `wide_decomp` | `bulk_wide_pml5_dt1` (`pt0/1`) | `16.67` | `0.781% / 1.392%` | `0.690/0.366%`, `1.107/0.844%` | `0.9999 / 1.0004` | `0.99997 / 0.99990` | `-0.86 / -1.55` |
| `wide_decomp` | `bulk_wide_pml5_dt2` (`pt0/1`) | `8.33` | `0.444% / 0.790%` | `0.254/0.365%`, `0.275/0.741%` | `0.9998 / 1.0002` | `0.99999 / 0.99997` | `-0.25 / -0.41` |
| `wide_decomp` | `bulk_wide_pml7_dt2` (`pt0/1`) | `8.33` | `0.443% / 0.787%` | `0.254/0.363%`, `0.275/0.738%` | `0.9998 / 1.0002` | `0.99999 / 0.99997` | `-0.25 / -0.41` |
| `wide_decomp` | `joint_wide_pml5_dt1` (`pt0/1/2`) | `16.67` | `1.220% / 0.863% / 1.136%` | `1.015/0.677%`, `0.596/0.625%`, `0.780/0.826%` | `1.0005 / 1.0001 / 1.0004` | `0.99993 / 0.99996 / 0.99994` | `-1.45 / -0.77 / -1.04` |
| `wide_decomp` | `joint_wide_pml5_dt2` (`pt0/1/2`) | `8.33` | `0.762% / 0.652% / 0.846%` | `0.347/0.678%`, `0.188/0.624%`, `0.184/0.826%` | `1.0002 / 0.9999 / 1.0001` | `0.99997 / 0.99998 / 0.99996` | `-0.46 / -0.21 / -0.11` |
| `wide_decomp` | `joint_wide_pml7_dt2` (`pt0/1/2`) | `8.33` | `0.762% / 0.653% / 0.845%` | `0.347/0.679%`, `0.188/0.625%`, `0.184/0.825%` | `1.0002 / 0.9999 / 1.0001` | `0.99997 / 0.99998 / 0.99996` | `-0.46 / -0.21 / -0.11` |
| `wide_decomp` | `joint_fine_h667` (`pt0/1/2`) | `8.33` | `0.872% / 1.358% / 1.288%` | `0.344/0.801%`, `0.155/1.349%`, `0.362/1.236%` | `1.0001 / 1.0000 / 0.9999` | `0.99996 / 0.99991 / 0.99992` | `-0.36 / -0.19 / -0.24` |

- `pml_scan` vs `pml10` control: `bulk_pml5 = 0.060% / 0.238%`, `bulk_pml7 = 0.017% / 0.076%`; `joint_pml5 = 0.040% / 0.053% / 0.048%`, `joint_pml7 = 0.015% / 0.016% / 0.021%` (late-window C-PML reflection shrinks monotonically with thickness).
- Halving `dt` (`16.67 -> 8.33 ms`) cuts early-window error ~2.7–4.2× and phase lag ~3.5–4× (`-0.86..-1.55 ms -> -0.11..-0.46 ms`), confirming Newmark timestep dispersion dominates the early arrival mismatch.

## FP64 Spatial & Temporal Convergence Studies (`results/`)

### 1. Time-Extrapolated Spatial Refinement (`results/refinement/periodic.sh`, 24 FP64 CUDA runs)

Three-step Richardson extrapolation (`dt = 5.0 / 2.5 / 1.25 ms`, `duration = 15 s`) isolates spatial error from Newmark temporal dispersion. Compared against the exact 1D fourth-order SEM modal solution (`results/refinement/modal.py`):

| Wave | Elements | `raw` (`dt=1.25 ms`) | `fine_extrapolated` | `order` | `space_only` | `space_order` | `discrete_difference` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P | `8` | `4.1171e-4` | `5.6319e-4` | — | `5.6313e-4` | — | `3.8632e-14` |
| P | `12` | `2.2535e-4` | `1.7096e-5` | `8.6192` | `1.7089e-5` | `8.6200` | `7.2899e-13` |
| P | `16` | `2.4058e-4` | `5.3130e-6` | `4.0625` | `5.2499e-6` | `4.1024` | `8.4459e-13` |
| P | `24` | `2.4217e-4` | `5.0376e-7` | `5.8101` | `4.3098e-7` | `6.1655` | `3.6512e-12` |
| S | `8` | `2.4126e-2` | `2.4367e-2` | — | `2.4367e-2` | — | `8.0808e-14` |
| S | `12` | `7.5799e-4` | `9.9669e-4` | `7.8837` | `9.9668e-4` | `7.8837` | `2.1992e-13` |
| S | `16` | `1.5641e-4` | `1.1866e-4` | `7.3975` | `1.1866e-4` | `7.3978` | `9.0285e-14` |
| S | `24` | `2.3837e-4` | `7.0957e-6` | `6.9471` | `7.0726e-6` | `6.9550` | `1.0484e-12` |

(Re-executed all 24 FP64 runs end-to-end via `bash results/refinement/periodic.sh` directly through the fixed `results/refinement/space.py`, which groups element-local GLL coordinates so `[0, L]` is preserved without collapsing `x = 0` into `x = 15000`, matching `modal.py` directly; `discrete_difference <= 3.6525e-12`.)

### 2. Space-Time Convergence, Energy & Dispersion (`results/periodic/suite.sh`, 10 FP64 CUDA runs)

- **Command**: `SEM_BIN_DIR="$PWD/bin-fp64" bash results/periodic/suite.sh` (defaults to `bin-fp64/`; 31 frames per case, `0–15 s`, `output_dt = 0.5 s`; `3,720` error records, `310` dispersion records, `310` energy records, **0 non-finite**).

| Case | Solve (s) | Max `\|energy drift\|` | Max `\|phase_rad\|` | Max `\|amp_change\|` | Max `leakage` | `disp L2` (`15 s`) | `vel L2` (`15 s`) | `acc L2` (`15 s`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P12_0.00125` | `6.9` | `2.370e-12` | `2.2534e-4` | `4.333e-10` | `2.375e-15` | `2.2535e-4` | `2.2931e-4` | `5.3201e-4` |
| `P24_0.00125` | `60.8` | `8.216e-14` | `2.4217e-4` | `4.161e-13` | `2.483e-15` | `2.4217e-4` | `2.4217e-4` | `2.4476e-4` |
| `P48_0.00125` | `496.3` | `5.265e-13` | `2.4224e-4` | `5.336e-13` | `2.600e-15` | `2.4224e-4` | `2.4224e-4` | `2.4224e-4` |
| `P48_0.0025` | `250.6` | `4.579e-13` | `9.6900e-4` | `2.920e-11` | `2.072e-15` | `9.6900e-4` | `9.6894e-4` | `9.6900e-4` |
| `P48_0.005` | `128.8` | `7.909e-13` | `3.8767e-3` | `1.854e-9` | `2.120e-15` | `3.8767e-3` | `3.8757e-3` | `3.8767e-3` |
| `S12_0.00125` | `7.4` | `8.344e-11` | `7.4213e-4` | `5.954e-7` | `2.374e-15` | `7.5799e-4` | `1.1385e-3` | `3.0405e-3` |
| `S24_0.00125` | `69.2` | `6.106e-13` | `2.3829e-4` | `7.768e-11` | `2.494e-15` | `2.3837e-4` | `2.4072e-4` | `2.4991e-4` |
| `S48_0.00125` | `515.0` | `6.861e-13` | `2.4222e-4` | `5.730e-13` | `2.605e-15` | `2.4222e-4` | `2.4222e-4` | `2.4263e-4` |
| `S48_0.0025` | `264.6` | `6.948e-13` | `9.6899e-4` | `2.888e-11` | `2.077e-15` | `9.6899e-4` | `9.6893e-4` | `9.6907e-4` |
| `S48_0.005` | `132.2` | `9.324e-13` | `3.8767e-3` | `1.854e-9` | `2.123e-15` | `3.8767e-3` | `3.8757e-3` | `3.8767e-3` |

- **Observed temporal orders at `48³` (`5.0 → 2.5 → 1.25 ms`, `t = 15 s`, `component = all`)**:
  - **P wave**: `displacement` `2.0003 / 2.0001` (`L1/L2/Linf`), `velocity` `2.0000 / 2.0000–2.0011`, `acceleration` `2.0001–2.0003 / 1.9999–2.0012` (exact 2nd-order Newmark).
  - **S wave**: `displacement` `2.0003 / 2.0001` (`L1/L2/Linf`), `velocity` `1.9973–2.0000 / 1.9906–2.0001`, `acceleration` `1.9980–2.0002 / 1.9806–1.9978` (exact 2nd-order Newmark).
- **Fixed-`dt = 1.25 ms` spatial plateau**: `12³ → 24³ → 48³` displacement/velocity errors converge to the Newmark temporal phase floor `2.422e-4 rad`, consistent with the Richardson-extrapolated spatial error (`5.04e-7` P / `7.10e-6` S at `24³`).

## Automated Test Suite & Pipeline Checks

- `source scripts/env.sh && ctest --test-dir build-debug --output-on-failure`: **49/49 passed, 0 failed** (1.40 s, 12 Catch2 targets including `test_element_cuda` and 2-rank MPI `test_exchange`)
- `source scripts/env.sh && .venv/bin/pytest tests -q`: **268 passed, 2 skipped** (default, 16.94 s; the 2 skipped tests are `test_cpp_preprocess_smoke.py`, verified separately below)
- `source scripts/env.sh && SEM_RUN_CPP_PREPROCESS_SMOKE=1 .venv/bin/pytest tests/preprocess/test_cpp_preprocess_smoke.py -v`: **2/2 passed** (7.65 s, `bottom_width = 1000.0 / 1250.0`)
- `bash scripts/run_all_examples.sh`: **3/3 PASSED** (`halfspace`, `layer`, `fullspace-cubic`, `0 failed, 0 skipped`, `2m04s`)
- `.venv/bin/python examples/canonical/layer/plot_compare.py --input examples/canonical/layer/layer_comparison.npz --backend gnuplot --no-show`: generated all 6 `pngcairo` comparison PNGs (`96–111 KiB` each) on real PyFK output (PASS)
- `forward.sh --check` across all 19 verification/study/canonical entries (PASS)
- `.venv/bin/ruff check examples tests preprocess tools`: All checks passed
- `OPENBLAS_NUM_THREADS=1 reference_solvers/.venv/bin/python -B reference_solvers/tests/check.py`: **PASS**
  - Complex SLS `moduli` (`Q_s/Q_k = 20/1e9, 1e9/10, 20/10, 1e9/1e9`): max rel err `4.49e-16` (`2.76e-17` elastic limit)
  - SeisCL 3D `displacement` (`x/y/z`): `1.76e-15 / 1.73e-15 / 1.80e-15`; `Stokes` velocity: ratio `1.0000000000000000–1.0000000000000002`, rel L2 `2.31e-14–2.32e-14`
  - Layered PyFK elastic limit (`Q = 1e9` vs exact `tau_epsilon == tau_sigma`): `layer = 2.01e-9`, `halfspace = 7.26e-10` (`rtol=1e-8, atol=1e-8 * peak`)

## Deferred Long-Running Benchmarks (Not Executed)

Environment-ready cases intentionally left unexecuted due to runtime, scratch-disk cost, or missing external archives:

- `examples/studies/fullspace-40cube/forward.sh` (`40³` forward solve; reference time-convergence script `check_reference_convergence.py` already verified)
- `examples/verification/loh1/forward.sh` and `examples/verification/loh3/forward.sh` (`50×50×30` point-force runs; `--check` only, standard moment-tensor source not yet supported)
- `examples/studies/halfspace-50x50x25/run_depth_sweep.py` and post-processing (`check_reference_convergence.py`, `compare_sem_depths.py`, `summarize_reference_convergence.py`; default single-depth `run.sh` already verified)
- `examples/studies/layered-50x50x25/run_depth_sweep.py` and `compare_depths.py` (7-depth `50×50×25` sweep requiring `>= 360 GiB` free scratch space)
- `results/sls/convergence.py surface_wide` (requires external archived PyFK `.npz` files supplied via `--archive-dir`)

## Validation Boundaries & Known Limitations

1. **Full-space error decomposition**: Reference-time handling errors are isolated, but residual discrepancies are not yet decomposed into source representation, spatial discretization, and boundary effects.
1. **Grid convergence studies**: Five-grid `meshsize` (`18³–28³`, 64 fixed receivers) shows monotonic decrease/plateau (`scale-fitted L2 = 0.0041 -> 0.0028 -> 0.0024 -> 0.0024 -> 0.0023`, `mean_l2 = 0.0039 -> 0.0030 -> 0.0027 -> 0.0026 -> 0.0026`); residual error at the finest grid is dominated by fixed timestep / PML width / source representation rather than mesh spacing.
1. **Strict surface vs shallow source**: Surface vs 1 m continuity checks only establish proximity; spectral-order verification for strict surface sources and refined reference checks for the 1 km baseline remain pending.
1. **Layered interface sources**: PyFK rejects exact free-surface sources and uses a 1 m depth approximation for 0 m SEM cases. Exact 500 m interface point source was checked on 22×22×11 (0.15% vs PyFK 499.9/500.1 m); exact 1 km interface source on 50×50×25 is untested.
1. **Finite Q & LOH variants**: Current `loh1`/`loh3` benchmarks use point forces and cannot be compared directly against original moment-tensor reference waveforms. Higher-frequency broadband multi-layer SLS remains uncovered.
1. **Multi-GPU halo exchange**: Single-GPU CUDA vs CPU-MPI consistency and single-GPU `*_mpi_cuda` rank reduction are verified; cross-GPU MPI halo exchange requires verification on hosts with `>= 2` GPUs.
1. **Restart/resume scope**: C-PML, SLS, and station shard resume consistency (`tests/test_restart_trajectory.py`) are verified on small grids only (not large production runs).
1. **Periodic plane-wave spatial convergence**: FP32 P-wave time-extrapolated error turns upward from 16³ to 24³ (observed order −0.28); FP64 (`--double`) eliminates this roundoff floor (`results/refinement/periodic.sh`: P `8³→24³` reaches `5.04e-7` with order `5.81`, S reaches `7.10e-6` with order `6.95`, exact modal agreement `<= 3.65e-12`; `results/periodic/suite.sh`: exact 2nd-order Newmark temporal convergence `1.98–2.00` at `48³`). Oblique 3D P/S waves on smoothly deformed meshes with full non-diagonal `dxi_dx` and monotonic `N=2,3,4` spectral order convergence are verified in `examples/verification/oblique-deformed` (CUDA + 2/4/8-rank CPU MPI).
1. **Large layered horizontal refinement**: Archived refined records end at 7.3 s; 7.3–10 s remains uncompared.
1. **Non-uniform grid PML width**: Structured rectangular grids compute one PML width per face from actual outer element spans; asymmetric stretched meshes and 20 s stability are verified in `examples/verification/cpml-nonuniform` (`late/peak <= 1.5e-4`), and grazing-incidence reflections vs `expanded` are verified in `examples/verification/grazing` (`global=0.17%`, `max_station=1.68%`). Spatially varying PML width along a face remains unverified.
1. **Elastic & viscoelastic interface scope**: Planar elastic Zoeppritz mode conversion and supercritical evanescent transmission are verified (`0.080%–0.176%` fine-grid relative L2); planar viscoelastic P-SV and SH interfaces across contrasting moduli and `(Q_mu, Q_kappa)` are verified in `examples/verification/visco-interface` (Zoeppritz ratio errors `<= 5.1e-4`, interface normal traction `0.29%` P-SV / `1.61%` SH). Curved, non-planar, and anisotropic interfaces remain unverified.
1. **Material discontinuities & fluid limit**: Material evaluation relies on interior-probe one-sided sampling without per-cell material tags (inspect `unresolved` entries on steep gradients or thin layers). Trilinear 8-node hexahedra cannot represent intra-element discontinuities. The elastic kernel skips `mu <= 0`, so `vs = 0` alone does not model fluid acoustics or fluid-solid coupling.
1. **Interface strain representation**: `station_output` and `sem_wavefield2vtk_detail` preserve per-element strain discontinuities across welded solid interfaces with different moduli, while `sem_wavefield2vtk` cell-averages per element.
1. **External reference & plotting dependencies**:
   - `reference_solvers/build.sh` defaults to `../examples/canonical/layer/.venv/bin/python` (override via `REFERENCE_SOLVER_PYTHON`). Python 3.9.25 PyFK/SeisCL environments (`examples/canonical/layer/.venv`, `examples/studies/layer-shallow-source/.venv`, `reference_solvers/.venv` with `pyfk==0.3.0`, `numpy==1.26.4`, `scipy==1.13.1`, `obspy==1.5.2`, `cython==0.29.37`, `setuptools==69.5.1`) are installed, pass `reference_solvers/tests/check.py`, and end-to-end SEM-vs-PyFK/SeisCL runs (`examples/canonical/layer/compare.sh`, `examples/studies/layer-shallow-source/compare.sh`, `examples/studies/layer-surface-source-cpp/compare_theory.sh`, and `results/sls/convergence.py pml_scan wide_decomp`) are verified. Note that PyFK's `sdep=1 m, rdep=0 m` approximation exhibits late-time (`t > 3 s`) `suppression_sigma=8.0` un-damping blow-up, so `layer-surface-source-cpp` is validated over `[0, 2) s` (and remains accurate through `[0, 3) s`). `results/sls/convergence.py surface_wide` requires external archived PyFK `.npz` files (`--archive-dir`).
   - Plotting scripts (`examples/_shared/plot_compare.py`, `results/periodic/report.py`, `examples/studies/halfspace-50x50x25/summarize_reference_convergence.py`) prefer `gnuplot` (`pngcairo` / `svg`), falling back to optional `matplotlib` only if `gnuplot` is unavailable. `.venv` intentionally omits `matplotlib`.
