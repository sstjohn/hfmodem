# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Application reminders and silent keying across station profiles."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from hfmodem.core import config
from hfmodem.winlink import B2FSession, MailClient, client
from hfmodem.tests.kestrel.fake_line_keyer import FakeLineKeyer

_REPO = Path(__file__).resolve().parents[5]
_TOOLS = _REPO / "tools"
_EXAMPLES = _REPO / "examples"
sys.path.insert(0, str(_TOOLS))

# `rig_client` and the example station files ship from the repo rather than
# the wheel, so an installed-wheel run reaches neither.
if not (_TOOLS / "rig_client.py").exists():
    pytest.skip(f"{_TOOLS}/rig_client.py is not in this tree",
                allow_module_level=True)

import rig_client as bridge     # noqa: E402


@pytest.fixture
def clock(monkeypatch):
    class _Clock:
        now = 1_700_000_000.0

        def time(self) -> float:
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    held = _Clock()
    monkeypatch.setattr(client, "time", held)
    held.monotonic = held.time
    monkeypatch.setattr(bridge, "time", held)
    return held


@pytest.fixture
def rig(monkeypatch):
    """An armed `Rig` with a fake line, under a named station file or
    none, keeping its log."""
    monkeypatch.setattr("hfmodem.core.ptt.LineKeyer", FakeLineKeyer)
    made = []

    def make(station: Path | None = None):
        if station is None:
            monkeypatch.delenv(config.STATION_ENV, raising=False)
        else:
            monkeypatch.setenv(config.STATION_ENV, str(station))
        logged: list[str] = []
        r = bridge.Rig(None, armed=True, log=logged.append,
                       line_ptt=True, ptt_device="/dev/fake")
        r.logged = logged
        made.append(r)
        return r

    yield make
    for r in made:
        r.shutdown()


def _reminders(r) -> list[str]:
    return [m for m in r.logged if "station identification reminder is due" in m]


def key(r):
    assert r.key(True)
    assert r.key(False)


def test_the_reminder_waits_for_the_full_interval(rig, clock):
    r = rig()
    mail = MailClient(B2FSession("W9SSJ", role="calling", target="K7ABC"), lambda data: None,
                      reminder_s=600, say=r.logged.append)
    mail.link_up()
    for elapsed in (5, 594, 1):
        clock.now += elapsed
        key(r)
        mail.poll()
        assert sum("Identification is due" in m for m in r.logged) == int(elapsed == 1)
    assert not _reminders(r)


def test_the_mail_reminder_does_not_repeat_on_the_next_interval(rig, clock):
    r = rig()
    mail = MailClient(B2FSession("W9SSJ", role="calling", target="K7ABC"), lambda data: None,
                      reminder_s=600, say=r.logged.append)
    mail.link_up()
    for elapsed in (600, 30, 600):
        clock.now += elapsed
        key(r)
        mail.poll()
        assert sum("Identification is due" in m for m in r.logged) == 1
    assert not _reminders(r)


def test_an_unregulated_station_keys_without_a_reminder(rig, clock):
    r = rig(_EXAMPLES / "replay.toml")
    for _ in range(5):
        key(r)
        clock.now += 600
    assert not _reminders(r)


def test_a_part_97_station_needs_to_opt_in_to_reminders(rig, clock):
    r = rig(_EXAMPLES / "station.toml")
    key(r)
    clock.now += 600
    key(r)
    assert not _reminders(r) and config.mail_reminder_s() == 0


def test_an_unreadable_station_file_is_reported_by_the_application(rig, clock, tmp_path):
    r = rig(tmp_path / "nothing.toml")
    with pytest.raises(FileNotFoundError, match="nothing.toml"):
        config.mail_reminder_s()
    key(r)
    clock.now += 600
    key(r)
    assert not _reminders(r)
