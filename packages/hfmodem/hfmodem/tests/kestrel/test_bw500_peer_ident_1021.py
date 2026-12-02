# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A VARA HF station's closing CW ident is not a level-6 over.

2026-10-21: WI9YZA closed with a 0.69 s frame and then its ident, 169.17-172.41 s in:
WI9YZA in Morse, 2048-sample units (28 WPM), a keyed 1500 Hz mark over a 750 Hz
tone at half its amplitude that comes on with the first mark and holds through
every gap and three units past the last mark. Over digital silence it fills a
level-6 span, and our reader, armed behind our release, NAKed it as a lost over.
"""
import numpy as np
import pytest

from hfmodem.core import cwid
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as VA, vara_frames as VF, vara_mfsk as MK
from hfmodem.tests.kestrel import held
from .test_bw500_grant_reader_1021 import _peer_over

CALLER, CALLED = "W9SSJ", "WI9YZA"


class _Clock:
    t = 1000.0

    @classmethod
    def monotonic(cls):
        return cls.t


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    _Clock.t = 1000.0
    monkeypatch.setattr(VA, "time", _Clock)


class _IO(VA.VaraIO):
    def __init__(self):
        self.msgs, self.sent = [], []

    def key(self, on): ...
    def tx(self, samples): self.sent.append(samples)
    def tx_went_out(self): return True
    def pending(self): ...
    def connected(self, *a): ...
    def data(self, payload): ...
    def log(self, msg): self.msgs.append(msg)


#: Units of 2048 samples at 48 kHz; both tones whole cycles in each.
IDENT_UNIT = 2048
#: WI9YZA's ident on the close-5a cable, first and one-past-last sample.
IDENT_SPAN = (8120112, 8275760)


def peer_ident(call=CALLED, mark=0.298):
    """A stock ident: the mark keyed on a steady half-amplitude 750 Hz tone,
    hard edges, three trailing units of 750 Hz alone."""
    units = [(on, round(s / cwid.dit_seconds(20))) for on, s in cwid.keying(call, 20)] + [(False, 3)]
    key = np.repeat([on for on, n in units for _ in range(n)], IDENT_UNIT)
    n = np.arange(1, len(key) + 1)
    return mark * (key * np.sin(2 * np.pi * 1500 * n / MK.FS) + .5 * np.sin(2 * np.pi * 750 * n / MK.FS))


@pytest.mark.skipif(not held.recording("close-5a").exists(), reason="recording unavailable")
def test_the_model_is_the_stock_ident_on_the_cable():
    from scipy.io import wavfile
    fs, x = wavfile.read(held.recording("close-5a"))
    assert fs == MK.FS
    a, b = IDENT_SPAN
    heard, model = np.asarray(x[a:b], float), peer_ident()
    assert len(model) == b - a == 76 * IDENT_UNIT
    gain = heard @ model / (model @ model)
    assert np.sqrt(np.mean((heard - gain * model) ** 2) / np.mean(heard ** 2)) < .02
    assert not np.any(x[a - 1536:a]) and np.any(x[a - 1537])


#: The 16-symbol frame WI9YZA keyed ahead of its ident, demodulated off b2a.
CLOSE_TONES = [62, 62, 76, 50, 58, 70, 50, 52, 62, 50, 64, 66, 70, 60, 68, 64]


def peers_close():
    close = np.round(MK.synth_tones(CLOSE_TONES) * 32767) / 32767
    return np.concatenate([close, np.zeros(int(.03 * MK.FS)), peer_ident()])


@pytest.mark.parametrize("call", [CALLED, "K4MCK", "VE3/W9SSJ"])
def test_the_ident_reads_as_its_callsign(call):
    assert phy.ident(np.r_[np.zeros(MK.FS), peer_ident(call), np.zeros(MK.FS)]) == call


@pytest.mark.parametrize("level", [5, 6])
def test_no_over_is_an_ident(level):
    assert phy.ident(np.r_[np.zeros(MK.FS), _peer_over(level), np.zeros(MK.FS)]) is None


@pytest.mark.parametrize("level", [5, 6])
def test_the_ident_is_no_burst_at_a_tone_row(level):
    x = np.r_[np.zeros(MK.FS), peers_close(), np.zeros(2 * MK.FS)]
    assert phy.decode_level(x, 500, level) is None


@pytest.mark.parametrize("level", [5, 6])
def test_peers_close_behind_our_release_draws_no_nak(level):
    io = _IO()
    hs = VA.VaraStationHandshake([CALLER], io, bw="500", high_speed=True,
                                 compression="TEXT", chat=True)
    hs.role, hs.called, hs.caller = "initiator", CALLED, CALLER
    hs.state, hs.step = VA.VaraState.CONNECTED, VA._I_CONNECTED
    hs._link_high_speed = True
    hs._lead = VA.VB6Rnd(VF.lead_state(CALLER, True, "500"))
    hs._start_compression("TEXT")
    hs.turn, hs._lv_owed, hs._expect_level = VA._TURN_OURS, True, level
    assert hs._release_turn() and hs._lv_armed
    sent = len(io.sent)
    x = np.r_[np.zeros(int(.6 * MK.FS)), peers_close(), np.zeros(3 * MK.FS)]
    for at in range(0, len(x), 1024):
        _Clock.t += 1024 / MK.FS
        hs.on_rx_stream(x[at:at + 1024])
    assert not any("NAK" in m for m in io.msgs), io.msgs
    assert len(io.sent) == sent, io.msgs


@pytest.mark.parametrize("chat", [False, True], ids=["chat-off", "chat-on"])
@pytest.mark.parametrize("route", ["stream", "bracket"])
def test_peers_close_under_noise_closes_the_callers_link_on_either_route(route, chat):
    """A VARA HF caller reports DISCONNECTED behind the closer's ident, CHAT ON
    and OFF (P0 item7 called-disc). Under noise the close frame goes unread and
    the base locator locks a level-4 record inside the ident: that route reads
    it as the ident too, and closes the link as the bracket does."""
    io = _IO()
    hs = VA.VaraStationHandshake([CALLER], io, bw="500", chat=chat)
    hs.role, hs.called, hs.caller = "initiator", CALLED, CALLER
    hs.state, hs.step = VA.VaraState.CONNECTED, VA._I_CONNECTED
    hs.turn = VA._TURN_PEER
    x = np.r_[np.zeros(int(.6 * MK.FS)), peers_close(), np.zeros(3 * MK.FS)]
    x = x + 0.1 * np.random.default_rng(1).normal(size=len(x))
    if route == "bracket":
        hs.on_rx_audio(x)
    else:
        for at in range(0, len(x), 1024):
            _Clock.t += 1024 / MK.FS
            hs.on_rx_stream(x[at:at + 1024])
    assert hs.state is VA.VaraState.DISCONNECTED, io.msgs
    assert f"rx {CALLED}'s CW ident — it has closed the link" in io.msgs
    assert not io.sent
