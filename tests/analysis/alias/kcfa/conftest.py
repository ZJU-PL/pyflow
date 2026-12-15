import pytest
import os
from pathlib import Path
from typing import Dict, Set, List, Optional, Tuple


# Helper function to get the absolute path to benchmark files
def get_benchmark_path(filename):
    project_root = Path(__file__).parent.parent.parent.absolute()
    return project_root / "benchmark" / filename


# Helper to mark tests that should only run in integration mode
def pytest_addoption(parser):
    parser.addoption(
        "--run-integration", action="store_true", default=False, help="run integration tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: mark test as integration test")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-integration"):
        # --run-integration given in cli: do not skip integration tests
        return
    skip_integration = pytest.mark.skip(reason="need --run-integration option to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


# Fixture for creating basic module infrastructure
@pytest.fixture
def mock_module():
    import ast
    from pyflow.analysis.alias.kcfa.ir import IRModule

    return IRModule("test_module", ast.Module(body=[], type_ignores=[]), name="test_module")
