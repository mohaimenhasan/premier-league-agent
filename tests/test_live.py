"""Live checks against the real APIs. Run with: pytest -m live"""

import pytest

from pl_agent.checker import Checker
from pl_agent.http import HttpCache
from pl_agent.sources import Data

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_data(tmp_path_factory):
    return Data(HttpCache(tmp_path_factory.mktemp("cache")))


def test_live_data_checks_pass(live_data):
    results = Checker(live_data, quick=True).run()
    errors = [f"{r.name}: {r.detail}" for r in results if not r.ok and r.severity == "error"]
    assert not errors, errors
