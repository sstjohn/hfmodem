# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 12-02: the CLI's unread disconnect silenced the second call.

The first link's terminal disconnect sat unread through the 120-second recall
wait, the PTC's 30-second host-output watchdog expired, and every packet of
the second link was refused before it reached the transmitter. The driver no
longer calls again on its own, so the scene is held at the host: the
disconnect the driver leaves unread, two minutes of the PTC's clock, and
whether the next contact may transmit.
"""
import ast
import io
import sys
import threading

from hfmodem.shrike import onair, pactor1, ptc
from hfmodem.tests.shrike.onair_support import _Seam


def test_cli_consumes_terminal_end_so_the_next_contact_transmits(monkeypatch, capsys):
    now = [0.]
    monkeypatch.setattr(ptc.time, 'monotonic', lambda: now[0])
    host = ptc.PtcHost(peer=_Seam(), mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host._answer_link_setup(pactor1.CS_ACK_A)
    host.arq.on_host_abort()
    onair._drain_host_log(host)
    now[0] = 120.
    host.service_host_output()
    assert host.host_output_failure is None
    assert host.contact_ready()
    assert 'DISCONNECTED' in capsys.readouterr().out
    # ...and the next contact's packets reach the transmitter.
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host._answer_link_setup(pactor1.CS_ACK_A)
    host.arq.on_host_data(b'second link')
    host.peer.sent.clear()
    host.tick()
    assert [kind for kind, *_ in host.peer.sent] == ['p1pkt']


def test_external_owner_keeps_its_unread_output():
    host = ptc.PtcHost(mycall='W9SSJ')
    host.enable_owner()
    host.channel(31).link.append('external client owns this')
    onair._drain_host_log(host)
    assert host.channel(31).link == ['external client owns this']


def _linked(blob=b''):
    """A host mid-link with `blob` received and nothing yet drained."""
    host = ptc.PtcHost(peer=_Seam(), mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host._answer_link_setup(pactor1.CS_ACK_A)
    onair._drain_host_log(host)
    onair._show_terminal(host)
    host.channel(host.ptchn).rx.extend(blob)
    return host


def _terminal(text):
    """The bytes the `[terminal]` records of a log carry, in order."""
    return b''.join(ast.literal_eval(line.split('[terminal] ', 1)[1])
                    for line in text.splitlines()
                    if '[terminal] b' in line)


def test_received_bytes_are_logged_exactly_once_the_link_is_down(capsys):
    # Whitespace at both ends of a chunk, bare line ends inside one, and the
    # 4096-byte drain falling inside a run of them.
    blob = b' \tA\r\n \t' + b'line\nline\r\n' * 440 + b' \r\n\t' + b' \tB\r\n \t'
    assert len(blob) > 4096
    host = _linked(blob)
    capsys.readouterr()
    onair._drain_host_log(host)
    assert '[terminal]' not in capsys.readouterr().out
    assert not host.channel(host.ptchn).rx
    host.arq.on_host_abort()
    onair._drain_host_log(host)
    out = capsys.readouterr().out
    assert _terminal(out).startswith(blob)
    assert all(line.endswith("'") for line in out.splitlines() if '[terminal] b' in line)


def test_nothing_is_written_for_the_drain_while_the_link_is_up(monkeypatch):
    """A log whose reader has stopped: every write would wait for it. The
    drain reads the host's queue and returns, and writes when the link is
    down."""
    resume, writes = threading.Event(), []

    class Stalled(io.StringIO):
        def write(self, text):
            writes.append(text)
            resume.wait()
            return super().write(text)

    host = _linked(b'x' * 700)
    del host.log_lines[:]
    stalled = Stalled()
    monkeypatch.setattr(sys, 'stdout', stalled)
    session = threading.Thread(target=onair._drain_host_log, args=(host,), daemon=True)
    session.start()
    session.join(.25)
    returned = not session.is_alive()
    wrote = list(writes)
    resume.set()
    session.join()
    assert returned and not wrote
    assert not host.channel(host.ptchn).rx and not host.channel(host.ptchn).pending()
    host.arq.on_host_abort()
    onair._drain_host_log(host)
    assert _terminal(stalled.getvalue()).startswith(b'x' * 700)


def test_a_session_that_ends_linked_still_shows_what_it_read(capsys):
    host = _linked(b'read while linked')
    onair._drain_host_log(host)
    capsys.readouterr()
    onair._show_terminal(host)
    assert _terminal(capsys.readouterr().out) == b'read while linked'
    onair._show_terminal(host)
    assert not capsys.readouterr().out


def test_past_the_cap_bytes_are_counted_and_the_count_is_shown(monkeypatch, capsys):
    monkeypatch.setattr(onair, 'TERMINAL_HELD_MAX', 6000)
    host = _linked(b'k' * 4096 + b'o' * 4096 + b'v' * 100)
    onair._drain_host_log(host)
    capsys.readouterr()
    onair._show_terminal(host)
    out = capsys.readouterr().out
    assert _terminal(out) == b'k' * 4096 + b'v' * 100
    assert '!! 4096 more bytes were read off the host and not kept' in out


def test_delivered_follows_each_record_to_the_log(monkeypatch, capsys):
    from hfmodem.tests.shrike.onair_support import delivered

    received = delivered(monkeypatch)
    a, b = _linked(b'for A'), _linked(b'for B')
    onair._drain_host_log(a)
    onair._drain_host_log(b)
    # Held, not yet logged: delivered all the same, each to its own host.
    assert (received(a), received(b)) == (b'for A', b'for B')
    a.channel(a.ptchn).link.append('CONTROL')
    with monkeypatch.context() as capped:
        capped.setattr(onair, 'TERMINAL_HELD_MAX', 0)
        b.channel(b.ptchn).rx.extend(b'over the cap')
        onair._drain_host_log(b)
    for host in (b, a):
        host.arq.on_host_abort()
        onair._drain_host_log(host)
    # B's uncounted record takes nothing of A's, and A's status line is no
    # host's received bytes.
    assert (received(a), received(b)) == (b'for A', b'for B')
    assert _terminal(capsys.readouterr().out).count(b'for ') == 2


def test_delivered_reads_the_literal_the_log_carries(monkeypatch):
    from hfmodem.tests.shrike.onair_support import delivered

    show = onair._terminal_record
    monkeypatch.setattr(onair, '_terminal_record', lambda record: show(record.strip()))
    received = delivered(monkeypatch)
    host = _linked(b' padded \r\n')
    onair._drain_host_log(host)
    host.arq.on_host_abort()
    onair._drain_host_log(host)
    assert received(host) == b'padded'


def test_delayed_connected_line_is_labelled_as_buffered_during_link(capsys):
    host = _linked(b'during the link\r\n')
    capsys.readouterr()
    # _linked flushes the initial status for other tests; queue the same status
    # here to reproduce a CONNECTED line printed only after DISCONNECTED.
    host.channel(host.ptchn).link.append('(4) CONNECTED to KB5LZK')
    onair._drain_host_log(host)
    assert not capsys.readouterr().out
    host.arq.on_host_abort()
    onair._drain_host_log(host)
    lines = [line for line in capsys.readouterr().out.splitlines() if '[terminal]' in line]
    assert any('CONNECTED to KB5LZK' in line for line in lines)
    assert all('[buffered during link]' in line for line in lines)
