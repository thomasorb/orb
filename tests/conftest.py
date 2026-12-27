"""Configuration of the ORB test suite.

Run with::

    pytest tests                      # check against the reference values
    pytest tests --update-reference   # rewrite the reference values
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refcheck import (  # noqa: E402,F401
    add_option, ref, _reference_store, check_fit)

DOCS_EXAMPLES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'examples')


def pytest_addoption(parser):
    add_option(parser)


@pytest.fixture(autouse=True)
def _quiet_and_seeded():
    """Seed the legacy numpy generator (its stream is stable across numpy
    versions) and silence the numerous runtime warnings."""
    np.random.seed(12345)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


@pytest.fixture
def rng():
    """Legacy RandomState: same stream for all numpy versions."""
    return np.random.RandomState(42)


@pytest.fixture
def in_tmpdir(tmp_path, monkeypatch):
    """Run the test from a temporary directory (many ORB classes write
    their outputs relatively to the working directory)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope='session')
def docs_examples():
    return os.path.abspath(DOCS_EXAMPLES)
