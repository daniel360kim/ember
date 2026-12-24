"""Make the logs in configs/logs again, with the simulator as it is now.

::

    python tools/example_logs.py

They are what the example calibrations in configs/studies are about: simulated flights of rockets that differ from their files
in a known way. Once the simulator has changed, another rocket would fly like that, and a calibration finds this other one.
tests/test_example_studies.py fails when a log is off by more than its noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ember_sim.studio.configs import load_job  # noqa: E402
from ember_sim.studio.example_log import example_for  # noqa: E402


def main() -> None:
    for study in sorted((ROOT / "configs" / "studies").glob("*-calibration.yaml")):
        spec = load_job("calibrate", study)
        Path(spec.log).write_bytes(example_for(spec).data)
        print(f"{Path(spec.log).relative_to(ROOT)}: {spec.vehicle.name} as {study.name} wants it")


if __name__ == "__main__":
    main()
