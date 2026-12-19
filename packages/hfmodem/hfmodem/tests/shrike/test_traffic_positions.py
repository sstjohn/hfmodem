# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.shrike import compress, onair, traffic
from hfmodem.tests.shrike.test_tx_gear_hold import control, sender


def test_real_arq_logs_a_login_answer_as_sent_through_retries_and_recuts():
    host, seam = sender(False)
    a = host.arq
    a._outbuf.clear()
    a._inflight = None
    a._buffer_raw = 0
    a._sl = a._peer_sl = a._established_sl = 2
    blob = b'W9SSJ\r;PR: 0123456789\rK4MSU 2026-10-03 0533z\r' + bytes(range(256))
    sent = []
    original_send = seam.send_packet
    log = traffic.for_host(host)

    def send(sl, payload, status, breakin=False):
        n = original_send(sl, payload, status, breakin)
        if n > 0:
            chunk = payload[:n]
            sent.append((a._buffer_raw, chunk,
                         "\n".join(log.packet("TX", sl, status, chunk, field=chunk))))
        return n

    seam.send_packet = send
    onair._mail_send_callback(host)(blob)
    a._start_next_packet()
    control(host, 5)
    wire = compress.transparent(blob)
    # Class B P3-DESC-1217: the CS5 descent restarts at CS1, then alternates
    # independently of the retained counter. Bound this synthetic ACK train
    # so an incorrect phase fails instead of spinning forever.
    ack = 1
    for _ in range(len(wire) + 1):
        if not a._buffer_raw:
            break
        control(host, ack)
        ack = 3 - ack
    assert a._buffer_raw == 0
    for remaining, chunk, shown in sent:
        offset = len(wire) - remaining
        assert chunk == wire[offset:offset + len(chunk)]
        assert f"hex={chunk.hex()} bytes={chunk!r}" in shown
        assert "field " in shown and "<PR>" not in shown
    assert b";PR: 0123456789" in wire
