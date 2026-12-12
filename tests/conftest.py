import pytest


def pytest_addoption(parser):
    parser.addoption("--integrations", action="store_true", help="Run tests against the local kind cluster")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--integrations"):
        return
    skip = pytest.mark.skip(reason="Use --integrations to test the running local cluster")
    for item in items:
        if "integrations" in item.keywords:
            item.add_marker(skip)
