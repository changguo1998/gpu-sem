from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = PROJECT_ROOT / "examples" / "_shared" / "verify_waveform.py"


def test_waveform_validator_accepts_matching_tensor(tmp_path: Path) -> None:
    result_path = tmp_path / "comparison.npz"
    reference = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    np.savez(
        result_path,
        time=np.array([0.0, 0.5, 1.0]),
        reference_displacement=reference,
        sem_displacement=reference,
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(result_path),
            "--end-time-s",
            "1.0",
            "--min-correlation",
            "0.99",
            "--max-fitted-rel-l2",
            "0.01",
            "--min-scale",
            "0.8",
            "--max-scale",
            "1.2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "PASS" in completed.stdout


def test_waveform_validator_rejects_threefold_amplitude_error(tmp_path: Path) -> None:
    result_path = tmp_path / "comparison.npz"
    reference = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    np.savez(
        result_path,
        time=np.array([0.0, 0.5, 1.0]),
        reference_displacement=reference,
        sem_displacement=3.0 * reference,
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(result_path),
            "--end-time-s",
            "1.0",
            "--min-correlation",
            "0.99",
            "--max-fitted-rel-l2",
            "0.01",
            "--min-scale",
            "0.8",
            "--max-scale",
            "1.2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert "FAIL" in completed.stdout
    assert "scale=3.000000" in completed.stdout


@pytest.mark.parametrize(
    "relative_script_path",
    [
        "examples/canonical/layer/reference.py",
        "examples/studies/layer-shallow-source/reference.py",
    ],
)
def test_layer_reference_source_depth_override(relative_script_path: str) -> None:
    """Explicit --source-depth-m overrides both shallower and deeper SEM source depths."""
    script_path = PROJECT_ROOT / relative_script_path
    module_name = f"layer_reference_{script_path.parent.name.replace('-', '_')}"
    specification = importlib.util.spec_from_file_location(module_name, script_path)
    assert specification is not None and specification.loader is not None
    reference_module = importlib.util.module_from_spec(specification)

    saved_sys_path = sys.path.copy()
    had_config_module = "config" in sys.modules
    saved_config_module = sys.modules.get("config")
    try:
        sys.modules.pop("config", None)
        specification.loader.exec_module(reference_module)
    finally:
        sys.path[:] = saved_sys_path
        if had_config_module and saved_config_module is not None:
            sys.modules["config"] = saved_config_module
        else:
            sys.modules.pop("config", None)

    interface_source_xyz = np.array([5278.0, 5278.0, 500.0], dtype=np.float64)
    surface_source_xyz = np.array([5278.0, 5278.0, 0.0], dtype=np.float64)

    kept_source_xyz = reference_module._resolve_pyfk_source_xyz(interface_source_xyz, None)
    assert kept_source_xyz[2] == pytest.approx(500.0)

    deeper_override_xyz = reference_module._resolve_pyfk_source_xyz(surface_source_xyz, 1.0)
    assert deeper_override_xyz[2] == pytest.approx(1.0)

    shallower_override_xyz = reference_module._resolve_pyfk_source_xyz(interface_source_xyz, 499.9)
    assert shallower_override_xyz[2] == pytest.approx(499.9)
    assert interface_source_xyz[2] == pytest.approx(500.0)
