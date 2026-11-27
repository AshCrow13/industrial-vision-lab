from pathlib import Path

import pytest


@pytest.fixture()
def sample_dir() -> Path:
    """Return the path to the real CIM laboratory sample dataset."""
    return Path(__file__).resolve().parent.parent / "data" / "samples"
