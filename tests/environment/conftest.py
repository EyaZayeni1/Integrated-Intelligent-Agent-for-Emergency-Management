"""Shared fixtures for Member 1's environment tests."""

from datetime import datetime

import pytest

from environment.io import DEFAULT_SCENARIO, load_environment, load_state

# A fixed clock so revision timestamps are predictable in tests.
FIXED_NOW = datetime(2026, 1, 1, 10, 0)


@pytest.fixture
def state():
    return load_state(DEFAULT_SCENARIO)


@pytest.fixture
def env(state):
    from environment.state import Environment

    return Environment(state, clock=lambda: FIXED_NOW)
