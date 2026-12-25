#!/usr/bin/env python3
"""Plot shallow-source layered SEM vs PyFK reference waveform comparison."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from examples._shared.plot_compare import main as shared_main  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    return shared_main(argv, default_input=Path("layer_comparison.npz"))


if __name__ == "__main__":
    raise SystemExit(main())
