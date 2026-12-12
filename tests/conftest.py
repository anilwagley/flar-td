from __future__ import annotations

import pytest

from flar_td import simulation, synth


@pytest.fixture
def federation():
    """The five-organization federation, in memory."""
    return simulation.build(synth.CORE_PROFILES)
