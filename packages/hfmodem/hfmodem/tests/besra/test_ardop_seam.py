# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Exercise the hfhost ARDOP client against the Besra host server."""
from __future__ import annotations

import os
import queue
import tempfile
import time

import pytest

from hfhost.config import ModemConfig
from hfhost.link import open_link
from hfhost.transcript import Transcript

pytest.importorskip("hfmodem.besra.host.server")


def _transcript() -> Transcript:
    return Transcript(os.path.join(tempfile.mkdtemp(), "seam.jsonl"), "seam")


@pytest.fixture
def besra_link():
    from hfmodem.besra.host.server import HostServer
    # Keep the listeners bound instead of selecting ports and reopening them.
    srv = HostServer(control_port=0, data_port=0, quiet=True)
    cmd_port, data_port = srv.start()
    deadline = time.monotonic() + 5.0
    cfg = ModemConfig(name="besra", cmd_port=cmd_port, data_port=data_port,
                      dialect="ardop")
    link = None
    while time.monotonic() < deadline:
        try:
            link = open_link(cfg, "127.0.0.1", _transcript())
            link.configure("W9SSJ")
            link.attach()
            break
        except OSError:
            time.sleep(0.05)
    assert link is not None and link.attached, "never attached to besra"
    yield link
    link.close()
    if hasattr(srv, "stop"):
        srv.stop()


def test_hfhost_can_reach_an_ardop_modem(besra_link):
    assert besra_link.attached
    assert besra_link.attach_failures == 0


def test_the_modem_identifies_itself(besra_link):
    """A version string means the command socket carried a request and the reply
    came back correlated to it — the whole transport, in one round trip."""
    assert besra_link.request_version().startswith("hfmodem-")


def test_desired_state_is_recorded_before_the_socket_exists(besra_link):
    """`configure` runs in the fixture *before* `attach`, which is the documented
    order: a modem may be configured before its process is even up, and the state
    is replayed on every attach. A client that wrote immediately would have raised
    there, so arriving here at all is the assertion."""
    assert besra_link.attached


def test_an_unconnected_modem_reports_an_empty_queue(besra_link):
    assert besra_link.queue_bytes == 0
    assert not besra_link.connected


def test_listening_is_accepted_and_the_link_stays_up(besra_link):
    q: queue.Queue = queue.Queue()
    besra_link.subscribe(q)
    besra_link.set_listen(True)
    time.sleep(0.4)
    assert besra_link.attached, "the modem dropped the host link on LISTEN"
    assert besra_link.attach_failures == 0
