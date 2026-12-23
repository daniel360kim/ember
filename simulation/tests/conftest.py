import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

torch.set_num_threads(1)


@pytest.fixture
def root() -> Path:
    """The ``simulation/`` directory."""
    return ROOT
