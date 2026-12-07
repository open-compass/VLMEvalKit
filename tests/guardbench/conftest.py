import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: loads real model weights; opt-in via `pytest -m slow`")


def pytest_collection_modifyitems(config, items):
    if "slow" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="slow tier (real weights): opt in with `pytest -m slow`")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)
