from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--build-dir", type=Path, help="CMake build containing option_pricer")


@pytest.fixture
def program(request):
    build = request.config.getoption("--build-dir")
    if build is None:
        pytest.skip("pass --build-dir=PATH to compare with the C++ program")
    executable = build.resolve() / "option_pricer"
    if not executable.is_file():
        pytest.fail(f"Missing {executable}. Build option_pricer first.")
    return executable
