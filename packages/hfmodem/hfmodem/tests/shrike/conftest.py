# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import p4oracle
from hfmodem.tests import fakeclaim


@pytest.fixture(autouse=True)
def machine_thermal_probe(request, monkeypatch):
    """Keep station diagnostics out of hermetic replays; return the real probe
    so its unit tests can exercise it with a mocked subprocess."""
    from hfmodem.shrike import onair
    probe = onair._machine_thermal
    if request.node.get_closest_marker('hardware') is None:
        monkeypatch.setattr(onair, '_machine_thermal', lambda: 'unavailable')
    return probe


@pytest.fixture(autouse=True)
def admitted(monkeypatch):
    """Shrike's sessions take the launch claim on fd 9 before opening a device;
    in-process tests have none. Admission order is pinned in
    test_radio_startup_flow, the claim itself in tests/core and tests/coexist."""
    return fakeclaim.install(monkeypatch)


@pytest.fixture(autouse=True)
def fresh_despreads():
    # A test that patches the baseband converter must not be served, or leave
    # behind, a despread computed under another test's converter.
    p4oracle._despread_samples.cache_clear()


@pytest.fixture(scope="module")
def long_encoder():
    """The private independent scalar normal-LONG encoder; skips where it is absent."""
    from hfmodem.tests.shrike import test_p4_long_rates_1003 as rates
    return rates.independent_encoder()


@pytest.fixture(autouse=True)
def numerical_probe_waveforms(monkeypatch):
    # WHY: shared 1e-9 policy tolerates libm/SIMD rounding, not signal changes.
    # Keep production SHA fields as provenance; replay equality uses references.
    from hfmodem.shrike.p4probe import EntryProbe
    from hfmodem.tests.float_reference import fingerprint
    monkeypatch.setattr(EntryProbe, 'waveform_identity', staticmethod(fingerprint))
