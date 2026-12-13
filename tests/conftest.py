import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpsfusion.config import load_config  # noqa: E402
from gpsfusion.simulator import build_scenario  # noqa: E402


@pytest.fixture
def scenario_factory():
    def make(overrides=None, seed=7):
        ov = {"seed": seed}
        ov.update(overrides or {})
        return build_scenario(load_config(overrides=ov))
    return make


@pytest.fixture(scope="session")
def root():
    return ROOT
