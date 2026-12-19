# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A level-1 over whose answer was lost is resent after our NAK, and delivered once.

WX5OKE to W9SSJ, 7105 kHz BW500 CHAT, 2026-12-19 04:41Z: we read its third
level-1 over ("026, 9:31") and keyed the 8-symbol continue, which it did not
read. It idled twice; the band rose under QSB between them, and the envelope
alone named that an unread over. The NAK that drew carried no replay check, so
the byte-identical resend was handed to the host a second time and the 109-unit
VMail record failed its length. Energy cannot tell an unread over from a peer
that missed our positive answer, so the NAK is the query rule's, arming replay
of the answered over  [see vara_arq._reack_on_idle].

Every burst here is generated. Nothing opens a device or keys a radio.
"""
import numpy as np

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from .test_idle_poll import clock, _Clock, _IO  # noqa: F401
from .test_responder_control_stream import feed
from .test_vara_levels_arq import _band_noise

PEER, US = 'WX5OKE', 'W9SSJ'


def on_air(x):
    return np.r_[np.zeros(4800), x, np.zeros(M.FS)]


def link(payload):
    io = _IO()
    peer = A.VaraStationHandshake([PEER], io, bw='500')
    peer.role, peer.called, peer.caller = 'responder', PEER, US
    peer.state, peer.turn = A.VaraState.CONNECTED, A._TURN_OURS
    peer._rec500 = phy.level_key('500', 1)
    peer._start_compression('OFF')
    peer.send(payload)
    peer._link_high_speed = True
    ci = _IO()
    us = A.VaraStationHandshake([US], ci, bw='500')
    us.role, us.called, us.caller = 'initiator', PEER, US
    us.state, us.step, us.turn = A.VaraState.CONNECTED, A._I_CONNECTED, A._TURN_PEER
    us._link_high_speed = True
    us._start_compression('OFF')
    us._key(False)
    return peer, io, us, ci


def test_a_resend_behind_a_lost_level1_answer_is_answered_not_delivered_again():
    payload = b'109 On Sat, Dec 12, 2026, 9:31 AM'
    peer, io, us, ci = link(payload)
    first = io.sent[-1]
    feed(us, on_air(first))
    assert ci.host == [payload[:9]], ci.msgs
    assert us._rx_window.A.kind == 'continue' and len(ci.sent) == 1

    # The answer is lost. The band rises for an over's length, then the peer idles.
    rms = np.sqrt(np.mean(first ** 2)) / 4
    n = 6 * M.FS
    feed(us, np.r_[_band_noise(4 * M.FS, rms, 1),
                   _band_noise(n, rms, 2, 1150, 1850) + _band_noise(n, rms, 3)])
    assert us._over_heard()
    feed(us, on_air(M.synth_burst(PEER, F.for_bw(F.SESSION_RESPONDER_IDLE, '500'))))
    assert len(ci.sent) == 2 and us._rx_window.A.kind == 'nak', ci.msgs
    assert np.array_equal(ci.sent[-1], M.synth_burst(PEER, F.for_bw(F.SESSION_OVER_NAK_SHORT, '500')))
    assert (us._rx_window.T.start, us._rx_window.T.frontier) == (0, 9)

    feed(peer, on_air(ci.sent[-1]))
    assert len(io.sent) == 2 and np.array_equal(io.sent[-1], first), io.msgs
    feed(us, on_air(io.sent[-1]))
    assert ci.host == [payload[:9]], ci.msgs
    assert len(ci.sent) == 3 and us._rx_window.A.kind == 'continue', ci.msgs
    assert us._rx_window.T is None

    feed(peer, on_air(ci.sent[-1]))
    assert peer.payload_ledger.confirmed == 9, io.msgs
    feed(us, on_air(io.sent[-1]))
    delivered = b''.join(ci.host)
    assert len(delivered) > 9 and payload.startswith(delivered), ci.msgs
