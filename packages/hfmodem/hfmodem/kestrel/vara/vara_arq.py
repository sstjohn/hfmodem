# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""VARA-station connection handshake over the MFSK bursts.

Implements the observable connect handshake of [spec 05 §5.3, §5.3.1, §5.3.2]
against a VARA HF station, using the spec-derived MFSK burst family
([spec 04 §4.2], via :mod:`vara_frames` + :mod:`vara_mfsk`):

  INITIATOR (host ``CONNECT mycall gateway``)  [spec 05 §5.3 steps 1,2,4,5,6]:
    1. originate CR keyed to the CALLED (gateway) callsign        (step 1)
    2. recognize the connect-response keyed to the gateway        (step 2)
    3. TX the OFDM link-setup carrying MYCALL (the caller)         (step 4) *
    4. recognize the connected-ack by its fixed preamble           (step 5)
       -> CONNECTED                                               (step 6)

  RESPONDER (host ``LISTEN ON``)  [spec 05 §5.3 steps 1,2,4,5]:
    1. recognize an inbound CR keyed to one of MYCALL             (step 1)
    2. TX the connect-response keyed to MYCALL                    (step 2)
    3. RX + FEC-decode the OFDM link-setup to learn the CALLER    (step 4) *
    4. TX the connected-ack -> CONNECTED                          (step 5)

  * The link-setup (step 4) is an ordinary BW2300 rec3 wideband DATA burst
    keyed to the CALLER  [spec 04 §4.2A; spec 05 §5.3.2], synthesised and
    decoded by :mod:`vara_ofdm` over the interop-validated rec3 chain. An
    initiator emits it byte-exact; a responder decodes it to learn the caller
    before keying the connected-ack. Set ``mfsk_only=True`` for the MFSK-only
    kestrel<->kestrel path, which skips the link-setup in both directions (the
    responder then reports the caller as ``CALLER_UNKNOWN``).

Once CONNECTED, an initiator identifies each gateway DATA over (reference-column
alignment + CRC-clean rec3 decode), delivers its payload bytes through
:meth:`VaraIO.data` (VARA over framing per ``arq.phy.vara_payload``, validated
byte-exact against a gateway's own host-port output), and answers it with the
per-over response  [spec 05 §5.3.3].

  DATA PHASE — who may transmit  [spec 05 §5.3.3, §5.4]:
    The link is strictly one over each way, and the session frames say whose over
    it is. Answering a peer's over with the per-over response leaves the peer
    sending. Answering it with the TURN-REQUEST — the one frame in the family
    keyed to the caller rather than to the called station — claims the turn, and
    once the peer has answered that, this station sends the DATA overs and the
    peer answers each. With nothing left to send it keys the turn-idle frame on
    the idle cadence and keeps the turn  [see vara_frames, where each frame's
    generator parameters and the recordings behind them are set out]. It keeps it
    only while the peer keeps answering: a run of DATA overs keyed into our turn
    gives it back  [see ``_TURN_YIELD_AFTER``], because a turn nothing can take
    back is a queue that never drains and a transmitter that keys over a gateway.

    One of those frames per over, and one only: an over opens a turnaround wide
    enough for a single burst  [see :meth:`_answer_data_over`].

    ``send()`` is the whole host-side entry: it queues, asks an idle link for the
    turn, and :meth:`on_rx_audio` drains the queue an over at a time. Called from
    inside a delivery — which is where the Winlink client answers a greeting — it
    keys nothing, and what it queues chooses the frame that answers that over.

Every step traces to the cited spec fact or is marked ``[ours]``. No VARA
identifiers. The FSM is pure logic driven through an injected :class:`VaraIO`.
"""
from __future__ import annotations

from hfmodem.core.recording import contact_established, contact_ended, inherit_boundaries

from ..arq import rxwindow as RW
from ..rx.observation import CaptureContext, LocatedFrame
from ..rx.receive_context import HOLD_SAMPLES
from ..rx.ui_spans import CLEAR, CONTESTED, STALE

import bisect
import inspect
import time

from collections import deque
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache, partial

import numpy as np
from scipy.signal import firwin, oaconvolve

from .. import banks
from ..arq import phy as _phy
from ..rx import varahf500 as _RX500
from ..rx import beacon as _BEACON
from ..rx import bw500_locator as _locator500
from ..rx import bw500_shift as _shift500
from ..rx.bw500_features import payload_fit as _array_payload_fit
from ..rx.bw500_features import exact_control_candidates
from ..rx.control_schedule import ControlSchedule, ControlView
from ..rx.control_track import ControlTrack
from ..rx import varahf2300 as _RX2300
from ..rx import varaofdm as _OFDM
from ..rx import varatone as _TONE
from ..tx.varahf2300_tx import VB6Rnd
from . import vara_control as VC
from . import vara_frames as VF
from . import vara_mfsk as MK
from . import vara_ofdm as OF
from . import cipher as CIPHER
from . import compression as COMP


class VaraState:
    DISCONNECTED = "DISCONNECTED"
    LISTENING = "LISTENING"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    DISCONNECTING = "DISCONNECTING"


# Handshake sub-steps (internal)  [spec 05 §5.3].
_I_CR_SENT = "I_CR_SENT"
_I_LINKSETUP_SENT = "I_LINKSETUP_SENT"
_I_CONNECTED = "I_CONNECTED"
# A DATA over is a ~4.4 s wideband burst; the longest MFSK burst is the 1.77 s CR.
# Length is a precondition for answering one, never the reason: see _peer_data_over.
_DATA_OVER_MIN = int(2.5 * MK.FS)
_R_RESP_SENT = "R_RESP_SENT"

#: Bandwidths this station can key a DATA over at: the wideband family's base
#: records, and BW500's level 4  [see arq.phy.render, vara_ofdm.data_over_tx].
_OVER_BW = frozenset(_RX2300.BASE_LEVELS) | {"500"}

# Who may key a DATA over. VARA is strictly one-over-each-way: through a whole
# logged session the two stations never keyed together and never twice in a row,
# so "our turn" is a single flag and not a window  [spec 05 §5.4].
#: Payload tones of the peer's turn-request the receiver has to have delivered
#: before it is answered — three quarters of 31  [see _peer_wants_turn].
_ASK_MIN_HEARD = 24
#: The same frame as the link answer, looked for only in the turnaround behind our
#: link-setup. At -10 dB a callsign-matched request fits 17-22 and never 24
#: (Xara interop, 2026-10-25); on the off-air negative corpus nothing addressed
#: elsewhere fits more than 7 of 31  [test_request_by_stream].
_LINK_ASK_MIN_HEARD = 19
#: Payload tones of a connect-request the stream search has to have heard clear
#: before the callsign rule decides. The turn-request's 24 was borrowed here and
#: cost the first keying of every weak call: KD2WNY's 41-symbol request on 40 m
#: (2026-10-23 11:13Z) read 18 of 21 clear tones and its retry 22 of 23, both
#: under 24 and both refused, and the station answered the next keying 3.3 and
#: 6.6 s late. Half the payload: 13 of 16 is the fewest matches the 80 % rule then
#: takes, above the 10 of 31 the wrong-callsign ceiling reaches over 14.5 h of
#: 40 m, and in flat noise it answers to −10.6 dB where 24 stopped at −8
#: (2026-10-23).
_CR_MIN_HEARD = 16

_TURN_PEER = "peer"       # the peer sends DATA overs; we answer each one
_TURN_ASKED = "asked"     # our turn-request is on the air, awaiting its answer
_TURN_OURS = "ours"       # we send DATA overs; the peer answers each one
# Times the turn is asked for before the queue is abandoned to keep the link up.
# Same shape and the same reason as _LINKSETUP_MAX_TX: one lost burst must not end
# an attempt, and an unanswerable one must not hold the frequency.
#
# TWO IS THE NORMAL COST OF A GRANT AND THE FIRST ASK IS USUALLY SPENT. 35 asks
# over ten fetches at a VARA HF responder, and the outcome is decided
# by one thing with no exceptions either way: 21 of 21 grants came when the peer's
# next key-down fell 0.08-0.14 s AFTER our last sample, and all 14 ignored asks
# were still on the air when it keyed, by 0.01 to 0.34 s. This frame is 32
# symbols, 1.366 s, and with the scan grid and the device start cut the ask stands
# complete at the peer's unkey +1.42 to +1.50 — while the gap after one of the
# peer's own DATA overs is 0.47-1.69 s (median 1.43) and the gap after one of its
# idle bursts is 1.71-1.86. So an ask into an over's gap is a coin toss the frame
# is too long to win, an ask into an idle gap was granted every time, and the
# budget is what carries the first ask's loss. Nothing on our side of the ask is
# left to cut: 0.06 of read, 0.018 of device start, 1.366 of frame.
_TURN_MAX_ASK = 3
# CONSECUTIVE DATA overs keyed into our turn before we stop believing it is ours.
# Holding the turn means the peer answers our overs with short control bursts and
# keys none of its own [spec 05 §5.4], so an over arriving then contradicts the
# law — and nothing in the frame says whether the transmitter is our peer taking
# the turn back or a station we are not in session with [see _peer_data_over]. This
# does not tell them apart; it prices the two mistakes. Yielding on the first costs
# a stranger's single transmission our turn and the queue behind it; never yielding
# leaves the turn a state with no way out. So one over is answered and concedes
# nothing, and a run of them yields — the count is CONSECUTIVE, and any lawful
# answer from the peer puts it back to zero.
_TURN_YIELD_AFTER = 3
# Idle-cadence bursts keyed with the session standing still before the link is
# closed [ours — spec 05 §5.5 leaves the idle-disconnect timeout unfixed, "sessions
# were closed by the host"].
#
# WHAT RESETS IT IS PROGRESS AND NOT TRAFFIC, which is the whole of why the count
# is trustworthy: a payload delivered to the host, an answer from the peer to a
# burst of ours, or the link coming up. A burst we key resets nothing, and neither
# does an over that repeats the last one delivered — a station stuck resending is
# not a session advancing, and an activity clock would hold that link up forever.
#
# Six, because on record a live VARA answers the idle cadence every time: the two
# off-air BW2300 gateway sessions hold ten answered idle frames, 0.112-0.150 s
# behind the initiator's burst, and the 2026-07 recordings' responder answers every
# keepalive, turn-request and over across 479 s. No recording holds a healthy link
# leaving one unanswered, so a run of six — about 70 s at the ~10-12 s cadence — is
# already well past anything measured. It is also where `station.narrate` tells the
# operator the channel is empty, and a modem that raises that alarm and goes on
# keying is the complaint itself: on 2026-08-16 the KC9GHZ session answered its last
# over and then keyed three turn-requests and twenty-three keepalives — twenty-six
# of the session's thirty-four keyings — into a channel the operator could hear was
# silent. It was stopped from outside: that session's log ends mid-cadence with no
# teardown line, and no timeout fired, because there was nothing in this file to end it.
_MAX_WITHOUT_PROGRESS = 6
# AA5AF waited 85.7 s before its greeting (test_vara_levels_arq._aa5af_waits).
# Free pre-greeting NAKs must not keep an unfinished session open forever.
_PRE_GREETING_MAX_S = 120.0
# This station's own 30 s post-ack bound while the caller remains unheard.
# A VARA HF station's 30 s PENDING timeout was the control run without a link-setup;
# at BW500 each re-ack restarts our bound.
_ACK_UNHEARD_S = 30.0
# A VARA HF station gives up about 60 s after the peer's last frame; an on-air
# gateway holding the turn gave up after 54 s.
_ANSWERER_SILENCE_S = 60.0
# VARA HF wide responder, 2026-09-16 BW2300/BW2750 setups: one ack,
# then an unbounded caller-keyed 1078/1 train at +5.7 s and every 3.64 s.
# K0SI/AJ4GU on air corroborate caller-keyed requests during failed setup.
_ACK_UNHEARD_ASK_FIRST_S = 5.7
_ACK_UNHEARD_ASK_REPEAT_S = 3.64
# A VARA HF BW500 CHAT answerer whose connected-ack draws nothing keys it again
# every 2.99 s start-to-start: 11.30, 14.29, 17.30, 20.30 s and 11.31, 14.30,
# 17.28, 20.27, 23.26 s in the on-air silence controls with VE6DNL, 2026-10-24.
_CHAT_ACK_REPEAT_S = 2.99

# Bounded receive recovery for chat when a NAK or the peer's retry/poll is lost.
# Leave a whole idle interval for the retry, then solicit at most twice more.
_RX_SILENCE_RETRIES = 2
_RX_SILENCE_WAIT_S = 12.0

# What the peer still owes us for the answer we keyed at its last over, while it
# owes it  [see _reack]. An acknowledgement is one burst into one turnaround and
# nothing repeats it, so a peer that missed it waits on its own idle cadence with
# the rest of the delivery in hand: on 2026-09-08 KE8LVA answered seven overs of
# a four-message mailbox, missed our answer to the seventh, idled at 3.55 s for
# 57 s and closed with three messages unsent.
_OWED_OVER = "over"          # an intermediate over was answered, another is due
_OWED_RELEASE = "release"    # the delivery's last over was answered, the turn is due
# Rungs of the re-acknowledgement ladder before the owed answer is abandoned.
# Four because that is what the ladder holds: the frame again, the two other
# continue-class answers, and the NAK  [see OVER_CONTINUE_ANSWERS, _tx_nak]. It
# has to fit inside the give-up budget or the link closes mid-ladder with rungs
# unspent, which is asserted rather than trusted [see tests/kestrel/test_reack_budget].
_REACK_MAX = 4

# --- DATA-over recognition (step 6 onward) ---------------------------------- #
# Reference columns of a base (rec3) BW2300 over, whose lit bins are fixed by class
# and so are known before anything is decoded [hfmodem.kestrel.rx.varahf2300._guard_scores].
_OVER_REF_COLS = len(_RX2300._REF_COL)                       # 24
# Reference columns that identify an over even if its CRC fails. Measured
# over the 246 s of off-air HF in kestrel/tests/corpora: the five real gateway overs
# in it score 20, 23, 24, 24, 24 of 24, everything else in the same recordings tops
# out at 8, and 9 s of synthetic gaussian noise reaches 9. 16 sits between the two
# populations with eight columns of room on each side.
_OVER_GUARD_MIN = 16
# Weaker complete lower-speed frames may still decode: KC9GHZ's BW2750 record
# 101 greeting on 2026-09-20 has 12/24 reference hits and a clean CRC. This lower
# threshold licenses a bounded decode attempt only, never an unread-over/NAK.
_OVER_CRC_MIN = 12
# Sample grid for the alignment search. The RX's offline decoder steps 4, which
# costs 4x for nothing here: at 16 every one of those five overs scores exactly what
# it scores at 4.
_OVER_ONSET_STEP = _RX2300.hop(_RX2300.BASE_LEVEL)
# Audio a whole base over occupies, and so the shortest buffer that holds an
# alignment to score at all: 395 columns of 512 samples, 4.21 s.
_OVER_NEED = _RX2300._BASE_NCOLS * _RX2300.RECORDS[_RX2300.BASE_LEVEL].dw50
# Audio carried between scans, so that no over is split across two of them. The
# base level is the SHORTEST of the index family, not the longest: record 2 runs
# 228 columns of 1024 samples, 4.86 s, and a buffer that carries only the base
# level's 4.21 s forward leaves every record-2 over straddling a scan boundary and
# whole in none of them. Sized off the family for that reason, and separately from
# the threshold above: a buffer that had to reach the LONGEST record before its
# first scan would put 0.65 s on the front of every turnaround, including the base
# ones  [see _stream_over].
_PROBE_COLS = 32
_OVER_FRAME_MAX = max(_RX2300.RECORDS[lv].ncols * _RX2300.RECORDS[lv].dw50
                      for family in _RX2300.INDEX_LEVELS_BW.values() for lv in family)
# Keep the longest frame AND the tail used by _window_state. Keeping only
# the body evicts the floor record's head while waiting for its six quiet
# columns, so a CRC-clean L1 frame never reaches the live DATA path.
_OVER_CARRY = max((_RX2300.RECORDS[lv].ncols + _PROBE_COLS + 1)
                  * _RX2300.RECORDS[lv].dw50
                  for family in _RX2300.INDEX_LEVELS_BW.values() for lv in family)
# Longest an acknowledgement waits for the peer to stop transmitting
# [see _answer_over]. Two overs and a second: a VARA HF sender keys two of them
# back to back once a delivery has had a run of successes, so the hold has to
# cover a whole window of that shape, and a carrier that never falls away is not
# a turnaround this end can wait out. Past it the answer goes out and the block
# it may have been keyed across is owed  [see _release_held_answer].
_ANSWER_HOLD_MAX = 2 * _OVER_FRAME_MAX + MK.FS
# Shortest gap between two of the peer's idles that says its WINDOW HAS ENDED
# rather than that one emission was named twice. A responder's idle cadence runs
# 3.3-3.75 s and a window's own second block is a 4.4 s DATA over, so a genuine
# pair is always at least this far apart — while the 32-symbol recogniser is named
# off a third of itself and can take an over-idle out of a block it is sitting in
# [see _a_gap]. Counting namings alone would release on that pair; counting the
# audio between them cannot  [see _release_held_answer].
_IDLE_PAIR_MIN_S = 3.0
# How long after our own final over a responder's turn-request can still be the
# ANSWER to it  [see _final_over_was_read]. NOT the query-reply bound: that one
# measures a query's unkey to its reply, and a responder does not answer an over
# that fast. On the K0SI 40 m tape of 2026-09-16 our final over's last sample is
# at 95.648 s and its two turn-requests at 101.262 and 104.922 s — +5.6 s and
# +9.3 s — and between VARA HF stations the train starts +5.7 s behind the frame it
# follows and cycles every 3.64 s. Three of those slots covers the train's first
# three requests and stops well short of the peer's own next cadence
# [docs/protocols/vara/20-peer-turn-measurements.md].
_TURN_REQUEST_ANSWER_S = 12.0
# Columns behind a decoded frame that say whether the peer is still keying, and
# the share of the frame's own lit-ness they have to reach  [see _window_state].
# Six columns is 64 ms, and they are read on the frame's own column grid and its
# own equalisation, which is what makes the two sides comparable: behind the
# second block of a 2026-09-09 window they read 0.98 of the frame, and
# behind the greeting over the 2026-08-20 KC9GHZ gateway unkeyed after, 0.10.
# A factor of ten, and the share sits in the middle.
#
# THE ANSWER WAITS FOR THEM. Sixty-four milliseconds is added to every
# acknowledgement this station keys, and it buys the only reading that separates
# a peer mid-window from one that has finished: judged on the audio's own level
# instead, an emission reads anywhere from 0.20 to 3.6 of a six-column reference
# inside one block, and a busy band reads higher between two of them than the
# over does.
_KEYING_COLS = 6
_KEYING_FRAC = 0.4
# In 1874 in-band AWGN draws, six-column lit medians reach 10 about once
# in 1900 at BW2750 (max 10.38), with none at BW2300 (max 9.23).
_NOISE_LIT = 10.0
# Below this the band holds nothing at all and the answer goes out on the six
# columns alone: digital silence between two transmissions reads 0.000, and no emission
# measured anywhere reads under a tenth of the frame in front of it.
_QUIET_FRAC = 0.05
# Columns the structural probe needs, and the reference columns of the frame that
# would start where they do that it scores  [see _next_frame_here]. A record's
# reference columns sit at 15, 31, 48 and 64, so two of them is 32 columns —
# 341 ms, which is what an answer waits when the level cannot decide.
_PROBE_REFS = 2
# Columns of the audio behind our own answer that say it was keyed across a block
# [see _watch_after_answer]. Twelve, where the level reading steadies: over the
# 2026-09-09 captures a peer still keying reads 0.93 and up of the frame in front
# of it and a band it has stopped keying into reads 0.04.
_AFTER_COLS = 12
_OVER500_COL = 1024
# Two level-1 frames last 10.67 s, longer than the 8.50 s base pair. Keeping
# only the base geometry clipped the first frame before the falling edge,
# turning a clean low-level burst into an unread window on the live stream.
_OVER500_LONGEST = max(
    (2 * _RX500.NSYM + _RX500._PREAMBLE) * _RX500.H,
    *((record.lead + 2 * record.ncols) * record.dw
      for record in _RX500.INDEX_RECORDS.values()))
_OVER500_CARRY = _OVER500_LONGEST + MK.FS
_OVER500_LEAD = 4 * _RX500._PAD
_OVER500_TAIL = 3 * _OVER500_COL
# Tone-to-band ratio, dB, at which a greeting is asked at each host level
# [see VaraStationHandshake._greeting_ask].
_ASK_FLOORS = ((4, 12.0), (3, 10.0), (2, 9.0))
# The same measure on a connect-request, at which the called station offers
# each setup level  [see VaraStationHandshake._offer_for]. A VARA HF responder
# grades the request it heard: on 2026-09-09, flat noise to 2900 Hz
# over our request, it offered level 4 to −1.1 dB, 3 at −3.9, 2 at −6 and −8.1
# and 1 at −10.6 (positions 17/16/15/14).
# Our request in that channel reads 16.0, 14.2, 13.1-11.2 and 9.0 on this
# measure (medians over 20 seeds), and the floors sit between them.
_OFFER_FLOORS = ((4, 15.0), (3, 13.5), (2, 10.0))
_FLOOR_SPAN = int(0.5 * MK.FS) // _OVER500_COL
# Columns averaged to call the band lit, and the ratio over its lower quartile that does:
# VARA's 0.48 s control burst stands 1.4-1.7x over the band at 0.6 RMS of added
# noise, 2.0-2.4x at 0.45, and ten columns of noise sit 1.0 +- 0.11; the
# band's lower quartile sits near 0.8, so 1.7x it is 1.35x the mean.
# Ten keep the peer's 1.4 s query lit end to end at 0.6, where five dropped out
# inside it.
_LIT_COLS = 10
_LIT_RATIO = 1.3
_LIT_HIST = int(10 * MK.FS) // _OVER500_COL
_LIT_KERNEL, _FINE_KERNEL = np.ones(_LIT_COLS) / _LIT_COLS, np.ones(3) / 3
_OVER500_FLOOR = 1.6
# The band's floor is read off the last 20 s the receiver heard, not the
# buffer, which can hold nothing but the over.
_OVER500_HIST = int(20 * MK.FS) // _OVER500_COL
# Where the peer's next over may start behind our last sample  [see
# VaraStationHandshake._stream_over_500].
_EXPECT_LEAD = int(0.6 * MK.FS)
# Audio behind our answer that holds a top-row QAM double, keyed up to the lead
# behind our last sample, with slack for the gap between decodes, which an L16
# decode under load puts 2.2 s apart. Longer requested rows extend this bound
# in _expected_window_samples. The first read is
# tried once a single frame of the shortest row can be whole, and again once the
# buffer has grown a symbol, each looking only for a burst that ended in the
# audio since the last. They start at most every half second, and spend at most
# half the time: a burst's end may draw on a second's saving at once, which a
# read on the cadence leaves half of.
_EXPECT_SLACK = int(2.5 * MK.FS)
_EXPECT_WINDOW = {bw: _phy.burst_samples(bw, _phy.TOP[bw], 2) + _EXPECT_LEAD + _EXPECT_SLACK
                  for bw in _phy.TOP}
# The shortest DATA over any bandwidth keys, an OFDM single; every base record
# is longer.
_SHORTEST_OVER = min(_phy.burst_samples(bw, lv) for bw, levels in _phy.FRAME_BYTES.items()
                     for lv in levels if lv > 4)
_EXPECT_FIRST = int(3.6 * MK.FS)
_EXPECT_STEP = 1152
_EXPECT_EVERY = 0.5
_EXPECT_SHARE = 0.5
_EXPECT_CREDIT = 1.0
_EXPECT_RESERVE = 0.5
# Audio waiting behind the reader past which it reads only at a burst's end.
_EXPECT_BEHIND = 0.5
# Blocks either side of an edge in the expected row's band power: a burst's
# end is a halving behind a burst's length of power, its start a doubling
# ahead of what came before  [see VaraStationHandshake._track_emission].
_EDGE_BLOCKS = 5


def _band_bins(row) -> np.ndarray:
    hz = np.fft.rfftfreq(_EXPECT_STEP, 1 / MK.FS)
    if isinstance(row, _TONE.ToneRecord):
        return np.abs(hz - 1500) < row.step * (row.nb + 1) / 2
    df = _OFDM.FS / _OFDM.TU
    return np.abs(hz / df - row.first_bin - (row.carriers - 1) / 2) < (row.carriers + 1) / 2


_ROW_BANDS = {key: _band_bins(row) for key, row in {**_TONE.ROWS, **_OFDM.ROWS}.items()}
# The grid lock that says a burst was a base-level over, readable or not, and
# how many envelope rises are tried for it  [see _unread_over_500].
_UNREAD_LOCK = _phy.BASE_REFERENCE_LOCK
# K5FIT's lost over of 2026-09-24 05:30Z opened on the envelope's fifth-steepest
# rise. Its grid locks when asked 40-140 ms behind the energy's rise (the nine
# lead-in columns are silent), so each rise is asked at two lags inside that.
_UNREAD_RISES = 8
_UNREAD_LAGS = (int(0.06 * MK.FS), int(0.12 * MK.FS))
_OVER500_HZ = np.fft.rfftfreq(_OVER500_COL, 1 / MK.FS)
_OVER500_BAND = (_OVER500_HZ >= _RX500.BURST_BAND[0]) & (_OVER500_HZ <= _RX500.BURST_BAND[1])
_BAND_COLS = {bw: (_OVER500_HZ >= lo) & (_OVER500_HZ <= hi) for bw, (lo, hi) in {
    "500": _RX500.BURST_BAND,
    **{bw: tuple(b * MK.FS / MK.NFFT for b in MK.band_for(bw)) for bw in ("2300", "2750")}}.items()}


class _LastAbove:
    """The last index of a growing series whose value is above a level that
    moves: only a value above everything behind it can be that index, and those
    fall as the index rises, so the level is one bisection."""

    def __init__(self):
        self._at, self._below = [], []      # index, and minus its value

    def extend(self, first: int, values: np.ndarray) -> None:
        for at, value in enumerate(values.tolist(), first):
            while self._below and -self._below[-1] <= value:
                self._at.pop()
                self._below.pop()
            self._at.append(at)
            self._below.append(-value)

    def last(self, level: float) -> int | None:
        n = bisect.bisect_left(self._below, -level)
        return self._at[n - 1] if n else None


def _exact_candidates(track, templates, shifts, pair=False):
    """exact_control_candidates over a track, kept incrementally where the track
    is a scheduled view  [see ControlView.exact_candidates]."""
    if isinstance(track, ControlView):
        found = track.exact_candidates(templates, shifts, pair)
        if found is not None:
            return found
    bins, clear, _ = track
    if pair:
        return exact_control_candidates(np.sort(bins[:, :2], axis=1), clear[:, 1], templates, shifts)
    return exact_control_candidates(bins[:, 0], clear[:, 0], templates, shifts)


def _span(kind: VF.BurstKind) -> int:
    """Audio one burst of ``kind`` occupies, first sample to last."""
    return ((len(kind.preamble) + kind.n_payload - 1) * MK.HOP + MK.STRIDE)


# The same for the short frames a peer keys during the data phase, and both ends of
# the family: the longest is 32 symbols on the hop with the last one whole, 1.37 s,
# and the shortest is the responder's release at 17, 0.73 s. The first is what a
# buffer carries between scans; the second is when a fresh one is first worth
# scanning  [see _stream_grant, _stream_answer].
_SESSION_NEED = _span(VF.SESSION_DRAINED_RESPONDER)
_SESSION_MIN = _span(VF.SESSION_TURN_RELEASE_RESPONDER)
# And the 11-symbol control burst, whole: the shortest frame a peer keys at us
# and the one it polls with after our release  [see _took_poll].
_POLL_MIN = (VF.CONNECTED_ACK_NSYM - 1) * MK.HOP + MK.STRIDE
# How far above its row's median bin the weaker carrier of a poll's last pair
# stands before the poll is taken as ended  [see _peer_setup_poll].
_POLL_TAIL = 4.0
# ... and how flat the band behind it lies, row by row: the median over rows
# of each row's strongest bin against its median bin. Band noise reads 5.8-6.7
# behind W0TRM's polls (2026-11-08); a burst still keyed there reads thousands.
_POLL_FLAT = 12.0
# No single row of the answer's hold at the tail's end may read above this:
# noise's worst row there was 17, a carrier keyed into it reads thousands.
_POLL_ROW_FLAT = 40.0
# Behind a poll, in the channel and in time: no 5 ms of the answer's hold may
# stand this far above the tail's median 5 ms, and none of the newest three,
# read unfiltered, the second far. W0TRM's noise behind its two polls passes
# at 73 of 80 holds from 0.10 to 0.49 s, and the stream scans each tail four
# times.
_POLL_EDGE_S = 0.005
_POLL_EDGE = 8.0
_POLL_NEWEST = 4.0
_POLL_UNFILTERED = 3
# The last 20 symbols of the responder's 1078/63, 0.85 s: what of it the answer
# search holds behind its end, which carries 1.37 s between scans, and what is
# left behind a stream that resumed 0.35 s after our unkey (PAT-NOISE-6).
_TURN_IDLE_TAIL = 20
_TURN_IDLE_SPAN = (_TURN_IDLE_TAIL - 1) * MK.HOP + MK.STRIDE
# The longest the band stays lit for the peer's 0.48 s poll; its 1078/63 is 1.39 s.
_POLL_LIT_S = 0.8
# A frame's fitted end is not its end while the band behind it stays at its
# level. At 0.6 RMS the peer's poll sits about 4 dB under the band's noise: behind
# the real ends of 17 polls and seven 1078/63 the band came 0.77 of
# the way up at most, and behind the head of a DATA over 0.91  [see _lit_behind].
_FELL_TO = 0.85
# Holding the turn with nothing queued, a VARA HF station keys its control burst,
# frame 1, into the handover's turnaround, again on this cadence, and closes after
# this many: VARA HF stations at BW500 and BW2300, 2026-09-28  [see _hold_idle].
# Behind a turn grant the first gap is shorter, 11.14-11.16 s in r1b, r2a and
# r4a; behind a release or drained handover it is the cadence, 12.04 s in r3a.
_IDLE_POLL_FIRST_S = 11.15
_IDLE_POLL_S = 12.06
_IDLE_POLLS = 7
# The level a delivery closes at, from which a CHAT ON station hands the empty
# turn back in 11 symbols rather than with the 17-symbol f20: L6 at BW500 (L5
# drew the f20, 2026-10-18 pairs), L5 at BW2300 and BW2750 where L4 drew the f20
# (2026-10-22)  [VF.idle_answer].
_IDLE_HANDBACK_LEVEL = {"500": 6, "2300": 5, "2750": 5}
# A VARA HF BW500 answerer handed an empty turn by the caller's f20 keys its first
# poll 10.085 s past that frame's end, CHAT ON and OFF (item2, 2026-10-18).
_HOLD_FIRST_POLL_S = 10.08
# A CHAT ON caller whose host wrote behind its f20 asks the turn back 0.29-0.30 s
# later with the 17-symbol request, 0.73 s long (2026-10-18 pairs; BW500 and
# BW2300, 2026-10-22). A VARA HF answerer asks
# with frame 0 0.12 s behind the f20 and the two collide by 0.28 s; the caller's
# request wins, 1.2 s on at BW2300 and 9.8 s on at BW500 through both 32-symbol
# requests. Ours waits the request out and grants it  [see _hold_released_turn].
_F20_REASK_S = 1.5
# A VARA HF station repeats an unanswered control burst every 2.3 s (gate 4).
_CONTROL_REPEAT_S = 2.3
# A BW500 caller answers the holder's poll 0.06-0.11 s behind it with its
# 1.37 s keepalive-b.
_POLL_ANSWER_S = 1.6
# An unanswered close ask goes again only once the holder's repeated poll, and
# our answer behind it, would be over: repeated on the poll's own 2.3 s clock it
# lands on that poll every time (rx2b gate 2, three asks 0.01-0.04 s behind
# the peer's polls). A holder that polls draws the ask into its turnaround instead.
_CLOSE_ASK_REPEAT_S = _CONTROL_REPEAT_S + _POLL_ANSWER_S
# The holder's next poll is due this long before and after a cadence from its
# last: a close ask keyed in that window lands on the poll (the ask 0.02 s
# behind the peer's poll, 0.44 s under it) and waits for its turnaround instead.
_POLL_DUE_S = 1.0
_POLL_LATE_S = 1.5
# A VARA HF station keys its answer 0.11-0.14 s behind a peer's idle; a
# 32-symbol over-NAK keyed 0.35 s or more behind the BW500 responder's poll
# lands on its next one (2026-10-20).
_IDLE_ANSWER_S = 0.25
# The shortest BW500 over a NAK can draw, and its turnaround: a peer polling
# again sooner than this behind our NAK never resent (gate 3).
_UNHEARD_NAK_S = 3.8
# `_peer_data_over`'s third answer, told apart by identity: the audio IS an over —
# its reference columns line up — and the frame will not decode, so there is no
# body to hand back and the peer is still owed a reply. `None` keeps its meaning of
# not an over, and nothing owed.
_UNDECODED = b"<over identified, frame not decoded>"
_UNREAD_OVER = b"<over behind an acknowledged one, nothing in it decoded>"
#: Columns of 512 an all-bad BW500 burst spans before it is claimed as the
#: peer's over behind one we acknowledged  [see _peer_data_over_500]. Our own
#: answer can come back through the receiver and fail to decode, and the longest
#: of them is the 32-symbol session frame, 130 columns; the shortest over the
#: ladder keys is one base-level frame, 403.
_UNREAD_OVER_MIN_COLS = 300
# Overs identified by their reference columns and not decodable, answered with the
# NAK token, before the link is closed instead.
#
# Two, because a NAK asks for the over again and that repair has exactly one thing
# to fix: a fade over the frame we happened to be handed. A repeat that fails the
# same way puts the fault on this station's decoder, which the peer cannot mend by
# sending it a third time — so a third ask is a keying loop with a known answer.
# Both ways of getting this wrong end the same, with a peer transmitting into a
# shared channel to a station that has stopped taking part: on 2026-08-18 an
# 18-of-24 over would not decode, this station went quiet, and KC9GHZ went on
# transmitting. The budget is what makes answering safe rather than a second way
# to be that station.
_OVER_NAK_MAX = 2
_OVER_RETRY_MAX = 3  # Confirmed retransmissions of one unacknowledged over.
_FINAL_QUERY_MAX = 3  # Successfully keyed answer solicitations per pending frame.
_FINAL_QUERY_REPLY_S = 2.0  # The peer's reply ended 1.46 s after query unkey.
# A VARA HF BW500 caller whose over drew no answer keys its first query 1.2 s past
# its unkey, each next one 1.75 s past the last one's unkey, and closes after the
# eighteenth  [vara_frames.SESSION_ANSWER_QUERIES_SHORT].
_BW500_QUERY_FIRST_S = 1.2
_BW500_QUERY_GAP_S = 1.75
_BW500_QUERY_MAX = 18
# Interactive chat should fail promptly instead of spending a VARA HF station's
# entire mail recovery allowance on the same unconfirmed transmission, but not
# before a peer that cannot hear the queries keys its own recovery: on its idle
# cadence, 12.06 s behind its unkey at the latest  [_IDLE_POLL_S], and our tick
# 10 s behind ours. Seven queries a little over 2 s apart hold the link 16 s;
# four closed it at 10.5 s (simulated air, -17 dB one way, 2026-10-28).
_CHAT_QUERY_MAX = 7
# A VARA HF BW500 answerer queries its own unanswered over 1.355 s past its unkey
# (unread DATA, 2026-10-18).
_ANSWER_QUERY_S = 1.35
# VARA HF fo-resp-ack / fo-caller-ack, both wide BWs, 2026-10-30.
_WIDE_FINAL_QUERY_S = {'initiator': 1.32, 'responder': 2.25}
# How long an outstanding DATA over waits before this station keys for it again.
# A VARA HF caller holding one it has had no answer for keys at 1.822 s past its own
# unkey  [2026-09-12], and what makes that safe is that the answer is long
# finished by then: a peer opens
# 0.09-0.17 s behind our last sample, the longest thing it keys there is the 0.47 s
# control burst, so 0.64 s ends it and the 0.8 s of audio `GAP_WINDOW` holds is what
# the reader gets to decide on.
#
# WHAT IT IS NOT IS A CLEAR CHANNEL. A peer's turnaround is not one burst: behind
# our own retries on 2026-09-18 K0SI keyed a 1.37 s turn-request opening at
# +0.875 s, another at +2.325 s, and more out to +9.6 s. No interval dodges those,
# and ten seconds dodged nothing either — that turnaround's last peer frame ended
# at +9.557 s and the retry behind it keyed at +10.01. What keeps this off the peer
# is the gate, read at the instant of the decision  [kestrel_connect.mail_session,
# AudioVaraIO.receiving], and the interval only decides when to start asking.
#
# The ten seconds this used to take were the IDLE cadence's, reached because
# `_retry_data_over` hangs off `idle_keepalive`: 10 s answers "I have nothing to say,
# are you there", and a retransmission asks something else. On 2026-09-18 KC9GHZ
# answered our second DATA over at +0.12 s, asked for the next one in a frame this
# build could not read, and never transmitted again — the three retries that followed
# went into a channel it had left, at +10.24, +10.24 and +10.16 s.
_OVER_RETRY_S = 1.8
_RELEASE_ASK_GAP_S = 0.295
# Where a VARA HF caller keys `session-over-nak` behind the responder's idle: 0.242 s
# after the idle's last sample on both arms of 2026-09-11, inside the 1.7-1.9 s
# the idle's listening gap runs  [see _stream_recovery_cue]. The scan that keys it
# is due there exactly: on the quarter-block grid it would land anywhere up to
# 0.12 s later, and the frame's recogniser names it before its tail has arrived.
_OVER_NAK_LEAD_S = 0.24
# How old, on our stream, a BW500 peer frame is when the answer to it is keyed.
# A VARA HF station answers 0.195-0.235 s behind the frame on the air
# (all 11 VARA HF pairs with a query). On
# 2026-10-21 our answers reached the peer 0.08-0.16 s behind the
# stream age they were keyed at, 0.115 s at the median over 14 matched answers;
# keyed at 0.10 they land near 0.215 s. Answers were keyed when the frame was
# named, 0.0-0.31 s behind.
_ANSWER_HELD_S = 0.10
# VARA HF wide final-query requests draw handover at +0.19–0.21 s
# (fo-caller-ack and fo-resp-ack sessions, 2026-10-30).
_FINAL_REQUEST_HELD_S = 2 * _ANSWER_HELD_S
# How long behind our 17-symbol release a BW500 caller waits for the peer's answer
# before asking without it: the answer starts 0.08-0.09 s on and lasts 0.48 s
# (2026-10-18 pairs), our receive stream runs up to 0.2 s behind the clock at
# nice 19, and the answer's age is held on top.
_RELEASE_ANSWER_WAIT_S = 1.0
# And behind a release that answers the peer's 1078/1, where a VARA HF peer answers with
# its over or with 1078/63, 0.08-0.17 s on and 1.39 s long, never with the poll
# (TURN-REQUEST-63): the ask clears its next one, 3.17 s on, from up to 1.8 s.
_TURN_IDLE_WAIT_S = 1.8
# The longest a close waits on a busy band: two of the peer's 1.4 s frames.
_CLOSE_WAIT_S = 3.0
# B2F's quit alone in an over: the station that sent it closes the link.
_B2F_QUIT = b"FQ\r"
# How long a host DISCONNECT behind the peer's quit waits for the peer's close.
# A stock quitter keyed its close 0.66-1.67 s behind the end of its quit over,
# and the close with its CW ident lasted 3.68 s (2026-09/10 fetch runs); either
# one ends the link here, so the last of it is heard within 5.4 s.
_QUIT_CLOSE_WAIT_S = 6.0
# The power share of the last 0.75 s, against the 6 s screened, that leaves a
# 3.25 s ident followed by a quiet band, not by an over.
_IDENT_QUIET = 0.25

# --- connected-ack recognition (step 5) ------------------------------------- #
# Tone-track resolution. Every alignment hypothesis reads the same analysis
# windows, so they are computed once on this lattice instead of once per
# hypothesis; the exact-match plateau is ~1400 samples wide [vara_mfsk], so 32
# samples costs nothing.
_ACK_GRID = 32
# The ack's fixed preamble, and where its symbols land on the lattice.
_ACK_PRE = np.array(VF.CONNECTED_ACK_PREAMBLE, dtype=np.int32)
_ACK_PRE_OFF = np.rint((np.arange(len(_ACK_PRE)) * MK.HOP + MK._WOFF)
                       / _ACK_GRID).astype(np.int64)
# The preamble symbols actually compared, and their offsets from the first of them.
# The leading symbol is not required. Two things take it and nothing else: the tail
# of our own transmission, which leaves this station's input dead past the 0.12-0.17 s
# a peer answers in, and an ordinary fade. Both are measured, the second in the
# corpus — qso_vara_ns0a.wav carries a real gateway ack at 19.379 s whose symbols
# 1-3 are exact and whose symbol 0 reads (61, 64) for (64, 67), one carrier of the
# pair lost. The four-symbol form rejects it, which is a recogniser that fails on
# real HF rather than a gate doing its job.
_ACK_MATCH = _ACK_PRE[1:]
_ACK_MATCH_OFF = _ACK_PRE_OFF[1:] - _ACK_PRE_OFF[1]
_ACK_SPAN = int(_ACK_MATCH_OFF[-1])
# Consecutive lattice offsets the preamble must hold for. A real symbol grid reads
# the same way over most of a symbol, so a genuine ack matches over a wide plateau:
# measured, the nine recordings that hold ``_ACK_MATCH`` at all hold it for 7 to 59
# lattice points -- the list is below -- and the four 2026-07 acks for 62-63, at
# BW500, BW2300 and BW2750 alike. Chance does not survive a step.
#
# Measured over every real recording the project holds at every alignment on the
# lattice — 243 of them, this station's own connect attempts (one 83 minutes long),
# the shared regression corpus (PACTOR-1/2/3, ARDOP, FT8, WSPR and band noise from
# four continents), the off-air gateway sessions, the verified clear channel and the
# witnessed attempts: 31,393,466 alignments. Nine recordings hold ``_ACK_MATCH`` at
# any alignment and all nine carry a VARA session's own two-tone control bursts;
# the other 234 hold it nowhere. Those nine hold for 7, 24, 31, 48, 50, 50, 52, 52
# and 59, so three is under half the narrowest and the floor under it is zero.
_ACK_PLATEAU = 3
# Carriers of the three compared preamble symbols that must be comparable before an
# alignment can hold at all  [see :func:`_ack_hold`]. Six is every carrier of every
# symbol, and requiring six is what an exact match asks for.
#
# Six is too many, and the recordings say so twice. `qso_vara_ns0a.wav` carries a
# real gateway ack whose symbol 0 is already conceded to a fade (``_ACK_MATCH``);
# under the clearance rule its symbol 1 loses a carrier too, and at six it is
# refused — a recogniser failing on the one real ack the corpus was kept for. On
# 2026-08-19 W8MW answered a link-setup on 80 m with an ack whose lower carriers sit
# under a busy channel: four of its six stand clear, all four are the preamble's,
# and it holds for 24 alignments while nothing else in that recording reaches four
# at all.
#
# Four is where the population puts the cut. Over the 31,393,466 alignments above,
# no recording without a VARA session on it holds four comparable carriers clean at
# any alignment, and the best any of them reaches is three. Every genuine ack in the
# corpus clears it: 7, 24, 31, 48, 50, 50, 52, 52 and 59 lattice points. Five would
# lose W8MW's and shorten NS0A's to 14; three is one exact pair and one dominant
# carrier, which is not enough evidence to bring a link up on.
_ACK_MIN_CARRIERS = 4
# Symbols of the three that may have a carrier under another station and still hold
# [see :func:`_ack_held`]. One, for the reason ``_ACK_MATCH`` concedes one preamble
# symbol and no more: each concession is a symbol the alignment is no longer pinned
# by, and two of three leaves one.
#
# It is the whole of what a busy frequency costs, and it is what six unconnected
# arms were. On 2026-08-26 KD0PYG answered a link-setup on 40 m over an occupant
# 8.9 dB up: its preamble symbols 1 and 2 read (56, 74) and (64, 69) exactly, and
# symbol 3's own upper carrier 78 sits 5.9 dB under the occupant's 95/96, which
# takes its place in the pair. Two carriers right and one displaced, at every
# alignment across the burst — `preamble holds for 0 alignments`. Read as one
# crowded symbol it holds for 27.
#
# One rather than two is what the population pays for. Measured over every
# recording this station holds — 331 of them, 28,577 s, 42,802,089 alignments, the
# shared regression corpus and 283 on-air captures included: at one crowded symbol
# the recordings that hold are the sixteen the exact-pair rule already held plus
# the KD0PYG ack, and every one of the seventeen carries a VARA session's own
# two-tone control bursts. Nothing else reaches four comparable carriers clean at
# any alignment and the best anything else reaches is three, which is the floor the
# exact-pair rule was measured against and it has not moved.
#
# At two, `pos_p1_twosided_14110.wav` — a two-tone PACTOR-1 exchange with no VARA
# anywhere in it, kept because it holds NOTHING at zero offset — reaches four
# carriers clean over two consecutive alignments, one short of :data:`_ACK_PLATEAU`.
# A floor of zero and a floor of one alignment under the bar are not the same
# thing to bring a link up on.
_ACK_MAX_CROWDED = 1
# How late after the link-setup an ack may still begin. The ack names nobody, so
# what makes it ours is only that it answers the over we just sent; the wider the
# window, the more of a busy frequency's other sessions we are exposed to. Measured
# off air: this gateway starts its connect-response 0.121-0.158 s after our last
# transmitted sample (six attempts) and a VARA HF station's own session with it was answered
# 0.171 s after the link-setup's last sample. A second is six times that, and it
# holds the exposure to 3 s an attempt — against the ~710 s of listening on this
# frequency that turned up one unrelated station's ack.
_ACK_WINDOW = int(1.0 * MK.FS)
# The same window held against a bracket, whose start is reckoned back from the
# stream's position: the stream runs up to a capture chunk ahead of the bracket's
# end, and the segmenter's tail trim can take a few frames more. Without it a
# stranger's burst 5.8 s behind our link-setup completed the connect
# (W9SSJ-1 to W9SSJ, 7105 kHz, 2026-10-28).
_ACK_BRACKET_SLACK = int(0.5 * MK.FS)
# --- the same burst read whole -------------------------------------------- #
# Everything above scores three preamble symbols: six carriers of the twenty-two
# an 11-symbol burst carries. The other sixteen are known as well — a link's
# tails are keyed to the callsign that CALLED it, and every link this station
# has is one it called  [vara_frames, control_bursts] — and no reader here has
# ever looked at them.
#
# That cost five of the thirty-two bursts nine gateways keyed on 2026-09-17/18.
# NS0A answered two DATA overs and VE3WLR one with all seven tail symbols exact
# and preamble symbols 1-2 taken by the channel; K9KDJ and KB8AY answered a
# link-setup the same way. The preamble test refused all five at full strength,
# and loosening it does not reach them: at three comparable carriers and three
# crowded symbols — past every floor the constants above are measured against —
# four of the five are still refused. The gates are not mistuned. They are
# reading a sixth of the frame.
#
# So this reads the same evidence whole, and softly. Per symbol the expected
# pair's share of its own analysis window's band power is compared with the
# 2/N a flat band would leave there, and the frame's score is the mean of the
# logs  [see :func:`_burst_match`]. No symbol has a veto: one under this
# station's own mute contributes a ratio near 2 and a term near 0, one carrier
# lost contributes about half a clean symbol's, and fourteen good carriers
# behind a broken head carry the frame. It is the argument `_onair_llr` already
# made for a column's whole band over its argmax, at a symbol instead of a bin.
#
# IT IS A SECOND ROUTE AND NEVER A REPLACEMENT. It knows one tail per link and
# the preamble belongs to every station: the captured `CONNECTED_ACK_2300`
# scores 0.44 here and holds the preamble for 59 alignments, so a peer keying a
# tail this file does not hold is read by the test above and by nothing else.
_BURST_MATCH = 1.5
# Where the population puts the cut. Swept the way `_ACK_PLATEAU` was, over the
# 28 recordings of the shared regression corpus that carry no VARA session,
# nine grids from -0.5 to +0.5, 11,144,889 alignments per table:
#
#   bar          0.6     0.8     1.0     1.2     1.5
#   responder 2300     4934     310       0       0       0
#   responder 2750     8368     689       0       0       0
#   responder 500    292515   91102   12738    1011      94
#
# and on 1,106,539 alignments of this station's own 2026-09-17/18 on-air tapes,
# away from any answer window, at each session's own grid, shift and table, the
# ceiling is 0.976. Nothing without a VARA control burst in it has reached 1.0
# anywhere. Real bursts off the air run 1.96 to 3.21 and a synthesised one
# scores 3.14, so 1.5 is half-way between the two populations in the log the
# statistic is taken in, and 0.5 clear of every alignment ever measured under
# it. Against `_ack_plateau` on the 23 bursts BOTH readers take it is worth a
# median +1.0 dB of added noise (-1.5 to +8.5); the five above it recovers
# outright.
#
# 1.2 would be worth +3.5 dB instead and the corpus holds nothing there either.
# It is not taken, because a false accept here is not recoverable: a VARA DATA
# over carries no block index, its acknowledgement carries no sequence field
# [spec 05 §5.7, and the seven state symbols are identical at every occurrence],
# and a NAK can only ask for the outstanding over — which, once we have wrongly
# advanced, is the next one. An over retired early is a block neither end can
# name again. So the bar buys margin rather than dB.
#
# THE BW500 TAIL IS NOT IN THIS. Its seven state symbols lie on carriers 50-76,
# inside the span a two-tone PACTOR-1 exchange works, and the table shows what
# that costs: `pos_p1_twosided_14110.wav` — the recording that already sets this
# file's floor one carrier low — reaches 1.596 against it. The wide tails reach
# 1.0 nowhere. So this route runs at the two bandwidths whose tails stand clear
# of the corpus, and BW500 keeps the reader it has  [see _peer_burst_match].
_BURST_MATCH_BW = ("2300", "2750")
# The one BW500 burst read whole anyway: the connected-ack, in the step that
# answers our link-setup  [see VaraStationHandshake._ack_whole_500]. Its tail is
# keyed to our own call, and over the 24 recordings of the shared regression
# corpus that carry no VARA at all, nine grids and three carrier shifts, 1.26 M
# alignments, it reaches 1.596 once — `pos_p1_twosided_14110.wav` again, 21
# alignments over 1.5 — and nothing reaches 1.8. Clean VARA HF acks
# score 3.15, and KB0WZI's weak-headed one off 40 m 2.17-2.24.
_ACK_WHOLE_500 = 1.8
# Base single overs a BW500 delivery keys, each continued at frame 0, before
# its sender goes to two frames a burst  [see VaraStationHandshake._pair].
_SINGLES_BEFORE_PAIR = 6
# The receiver's continue names the sender's next host level as a step off the
# one it answers: frame 0 holds, 6 one up, 4 two, 7 three, 8 four, 5 one down.
# A high speed capable ISS keys exactly the level asked on 428 of 428 delivered frames
# at every bandwidth (docs/protocols/vara/evidence/ACK-LEVEL-REQUEST.md), and
# eight speed limited BW500 VARA HF pairs step the same way below level 4.
_LEVEL_STEP = {0: 0, 6: 1, 4: 2, 7: 3, 8: 4, 5: -1}
# Speed limited BW500 only: one down with only the first frame of a pair read,
# the second re-sent (the byte count is 43 short without it).
_SECOND_LOST_500 = {10: -1}
_STEP_FRAME = {step: frame for frame, step in _LEVEL_STEP.items()}
# A query behind an over is answered on the 288 stream at the frame its continue
# would have keyed, 1 + 62*frame: WC9P-10 keyed 288/249 to every query behind a
# record-1 over it had continued at frame 4, 2026-09-27.
_QUERY_ANSWERS = {0: VF.SESSION_INTERMEDIATE_QUERY_ANSWER,
                  4: VF.SESSION_RETRY_QUERY_ANSWER,
                  5: VF.SESSION_RESPONDER_OVER_ANSWER,
                  6: VF.SESSION_RETRY_QUERY_ANSWER_B} | {
    f: replace(VF.SESSION_INTERMEDIATE_QUERY_ANSWER, preadv=1 + 62 * f) for f in (7, 8)}
# The caller's positive answers on its own 32-symbol stream, 60/(1 + 62*frame):
# a VARA HF caller keys frames 0, 4, 6, 7 and 8 at a callee ISS's first over, 55
# of 57 ladders (docs/protocols/vara/evidence/ACK-LEVEL-REQUEST.md), and
# answered our query with frame 5 (VE6SCL, 12 exact repeats) and frame 8 (a
# lost continue), 2026-10-24. Missing DATA drew frame 18, which is deliberately
# not a positive continuation.
_CALLER_QUERY_ANSWERS = {
    frame: replace(kind, seed_off=60, name=f"session-caller-query-answer-{frame}")
    for frame, kind in _QUERY_ANSWERS.items()
}

# The cell SNR, dB, our IRS wants a frame read at before it asks for each level:
# turbo and constellation need plus 3 dB. Ours (VARA-LEVELS-DESIGN-0926 §5). A
# BW500 or BW2750 row takes the BW2300 row of its shape: a tone row the one with
# its code, an OFDM row the one at its place in the family. BW500 L5 and BW2750
# L10 have no BW2300 twin and sit a row outside it.
_REQUIRED_SNR = {
    "2300": {5: -2, 6: 0, 7: 2, 8: 4, 9: 6,
             10: 8, 11: 10, 12: 12, 13: 13, 14: 15, 15: 18, 16: 21},
    "500": {5: -4, 6: -2,
            7: 8, 8: 10, 9: 12, 10: 13, 11: 15, 12: 18, 13: 21},
    "2750": {5: -2, 6: 0, 7: 2, 8: 4, 9: 6, 10: 8,
             11: 8, 12: 10, 13: 12, 14: 13, 15: 15, 16: 18, 17: 21},
}
# dB over a row before it is asked for: level 6 asked off a 1.9 dB level-5 read
# did not read at 1.2 dB.
_CLIMB_MARGIN = 3.0
# The channel SNR, dB, a clean index-law read must show before the level
# it names is asked, and under which a base read asks record 2: the level-5
# and level-6 tone rows read whole from -4 and -2 dB on 2026-09-26,
# record 3 from -6 (8 of 8, none at -9), and each floor is asked at 3 dB over
# it. The level-5/6 rows of _REQUIRED_SNR are on the tone decoder's own
# scale, not this one. A read below the base never asks more than one up.
#
_INDEX_CLIMB = {4: ((6, -1.0), (5, -2.0)), 3: ((4, -4.0),)}
_INDEX_FALL = -5.8
# BW500 only, and ours: under record 3 nothing has been measured, so a read
# there under the floor record 3 was measured to keeps stepping down, and
# climbs back only at 3 dB over it. Level 2 is where the step stops; under it
# only a NAK's fall goes. A VARA HF IRS steps a frame read at low SN down one
# (GEARSHIFT-OBSERVED §3, levels 4 and up), and a VARA HF sender follows frame 5
# at its low records (KC9GHZ, kc9ghz-downshift-0920); no VARA HF receiver has
# been seen asking it there.
_INDEX_CLIMB_500 = _INDEX_CLIMB | {2: ((3, -3.0),), 1: ((2, -3.0),)}
_CONFIRM_START = {VF.SESSION_CONFIRM: 4} | {
    replace(VF.SESSION_CONFIRM, preadv=1 + 30 * f): f + 1 for f in (0, 1, 2, 4, 5)}
_CONFIRM_LONG = {start: replace(VF.SESSION_KEEPALIVE_A, name='session-confirm-32',
                               preadv=1 + 62 * ((kind.preadv - 1) // 30))
                 for kind, start in _CONFIRM_START.items()}
# VARA HF BW500 caller, independently observed at 15/15 and 31/31 payload tones:
# short index 6 starts level 7; its long followup uses the same stream index.
_RESPONDER_CONFIRM_START_500 = _CONFIRM_START | {
    replace(VF.SESSION_CONFIRM, preadv=181): 7}
_RESPONDER_CONFIRM_LONG_500 = {
    start: replace(VF.SESSION_KEEPALIVE_A, name='session-confirm-32',
                   preadv=1 + 62 * ((kind.preadv - 1) // 30))
    for kind, start in _RESPONDER_CONFIRM_START_500.items()}
# Tone measure of the connect-response  [_greeting_ask] a caller wants before it
# starts the callee above 4. Ours: three and six dB over the level-4 ask.
_START_FLOORS = ((6, 18.0), (5, 15.0))
_NARROW_DOWN, _NARROW_UP = 10, 6
# The BW500 receiver says what record it will read, and a sender that keys any
# other is not heard. VARA's short close ends ``<level> <field>`` where our
# renderer keys a constant ``04 82``: a gateway that heard our connect at -10 dB
# closes its greeting ``03 42`` or ``02 42``, and its peer's next delivery comes
# at that host level. On 2026-09-24 a VARA HF station, having closed ``04``,
# read none of our record-1 overs and not our record-2 first over, even clean,
# and read record 4 at noise 0.6; after an over-NAK it read record 0 and only
# record 0 until its continue said otherwise  [_LEVEL_STEP]. A BW2300 pair does
# the same with its close: B closed ``02 02`` and A's delivery came at level 2;
# K5FIT and AA5AF closed ``02`` at us on 40 m and read none of our level-4 overs.
# Times we will re-send the link-setup when the gateway repeats its
# connect-response (it did not hear the first one).
_LINKSETUP_MAX_TX = 3
# Times an unanswered link-setup sends the attempt back to step 1. Raise it only
# on evidence that a later restart completes a connect; each one is worth another
# _LINKSETUP_MAX_TX transmissions of a 4.36 s over.
_CONNECT_MAX_RESTARTS = 2

# --- the peer's answer to an intermediate over (step 6) --------------------- #
# The control burst above answers the LAST over of a delivery and only that one.
# Every over before it draws an eight-symbol burst instead, and until this was read
# an outbound message longer than one over had nothing to advance it: we would key
# the first 89 bytes and wait out the answer that arrived. It has never bitten on
# the air only because the B2F login block is one over.
#
# THERE IS NO PREAMBLE HERE TO LOCK. Fourteen copies across five recorded
# sessions share exactly one symbol — the first, which is the control burst's own
# opening pair — and the seven behind it move from over to over: the two a VARA HF
# responder keyed into one 178-byte delivery differ in all seven. So what names the
# burst is its shape, and the shape is what our own frames do not have: eight
# consecutive symbols each carrying a clean two-carrier pair, opening on that pair,
# where every generated frame in this family is one tone per symbol.
_CONT_OFF = np.rint((np.arange(VF.OVER_CONTINUE_NSYM) * MK.HOP + MK._WOFF)
                    / _ACK_GRID).astype(np.int64)
_CONT_SPAN = int(_CONT_OFF[-1])
# Consecutive lattice offsets the shape must hold for, measured the way
# `_ACK_PLATEAU` is. Over the 31 recordings of the shared regression corpus, the
# five declared quiet stretches and 3404 s of this station's own off-air captures —
# band noise on four bands, two channel senses, ten gateway sessions and the 80 m
# QRN pair — nothing holds past 5, and the worst of those is 80 m band noise. The
# one recording that reaches further is `qso_vara_ns0a.wav` at 17, which is a real
# VARA session's own control burst and is claimed by the reader above before this
# one runs. Genuine copies hold for 54 to 60, and still for 53 under additive noise
# at 0 dB SNR. Twelve is over twice the floor and under a quarter of the narrowest
# copy.
_CONT_PLATEAU = 12
#: Audio the answer search takes before its first scan, which is this burst's own
#: span: the shortest frame the search can name is what says when it is worth
#: looking, and the family's shortest is now 0.34 s rather than 0.73. Every tenth
#: of a second here is a tenth the peer waits for the over it asked for. This
#: burst alone is looked for that early — it is the only one of the six that has
#: to be whole before its own recogniser will take it  [see _stream_answer].
_ANSWER_MIN = (VF.OVER_CONTINUE_NSYM - 1) * MK.HOP + MK.STRIDE


def _after_frame(x: np.ndarray, mag: np.ndarray, r) -> np.ndarray:
    """The audio behind the frame ``mag`` was read at, to within the column its
    alignment was found on.

    ``mag`` runs from the frame's first column to the end of ``x``, so what is
    left behind the frame is everything past its own record's worth of that —
    plus the column the onset search swept inside, which is kept rather than cut:
    a whole record has to line up before anything is read out of it, and one
    column of the frame just read cannot be mistaken for the start of another.
    """
    keep = (len(mag) - r.ncols + 1) * r.dw50
    return x[-keep:] if 0 < keep < len(x) else x[:0]


#: What the audio behind a decoded frame says about the peer  [see _window_state].
_KEYING, _QUIET, _UNKNOWN = "keying", "quiet", "unknown"


def _next_frame_here(tail: np.ndarray, r) -> int:
    """Reference columns of a frame starting where ``tail`` does that light the
    bin their own class fixes  [see varahf2300._column_roles].

    THE STRUCTURE AND NOT THE LEVEL. A record's reference columns are lit by
    class rather than by payload, so each one is a sixteenth of a chance on
    noise and about nine in ten on a real frame — which is what separates a
    second block from an empty band where the level cannot. On the window the
    2026-09-09 fetch lost, the level read 0.304 of the frame in front of it and
    every reference column of the block behind it hit.

    THE CALLER REQUIRES ALL OF THEM, and the two readings are held the other way
    round from each other on purpose. Missing a block costs mail; holding an
    answer for a window that is not there costs the whole bound, which is far
    worse than the 341 ms the probe itself spends. So the level holds on its own
    where it is confident and the probe holds only on a full house: one in 256 on
    noise against four in five on a real frame, and between them they miss about
    one window in forty where the level alone missed one in eight.
    """
    cols, want = _RX2300._ROLES[r.level][:2]
    return sum(int(np.argmax(tail[c]) + r.first_bin == w)
               for c, w in zip(cols[:_PROBE_REFS], want[:_PROBE_REFS])
               if c < len(tail))


def _window_state(mag: np.ndarray, r) -> str:
    """Is the peer still keying behind the frame ``mag`` was read at?

    Three answers, because two do not fit the evidence. The level reading over
    six columns is fast and right at its ends — silence between transmissions
    reads 0.000 and a block under way reads 1.0 — and its middle is where the
    populations meet: a peer still keying has been measured at 0.28 and a quiet
    band at 0.41, so a threshold there misses about one window in eight, which is
    what the 2026-09-09 draws show. In that middle the answer waits for
    :data:`_PROBE_COLS` columns and the structure decides
    [see :func:`_next_frame_here`].
    """
    tail = mag[r.ncols:]
    if len(tail) < _KEYING_COLS:
        return _UNKNOWN
    ref = _lit(mag[:r.ncols] ** 2)
    now = _lit(tail[:_KEYING_COLS] ** 2)
    if now >= max(_KEYING_FRAC * ref, _NOISE_LIT):
        return _KEYING
    if now <= _QUIET_FRAC * ref:
        return _QUIET
    if len(tail) < _RX2300._ROLES[r.level][0][_PROBE_REFS - 1] + 1:
        return _UNKNOWN
    return _KEYING if _next_frame_here(tail, r) == _PROBE_REFS else _QUIET


def _lit(p: np.ndarray) -> float:
    """How strongly these column powers read as an over: the median column's
    peak against its own band median  [see _window_state]."""
    return float(np.median(p.max(1) / (np.median(p, axis=1) + 1e-18)))



def _delivery_stage(hint: int) -> str:
    """The fit hint and the step it permits, before the SNR rule."""
    step = ("down one", "hold", "hold", "up to +1", "up to +2",
            "up to +3", "SNR rule", "SNR rule")[hint]
    return f"h{hint}: {step}"


# Columns: first missing, later missing, first heard, second heard, later heard.
_RESEND_LADDERS = {
    "500": {
        1: (1, 1, 1, 1, 1),
        2: (1, 1, 1, 1, 1),
        3: (1, 1, 2, 2, 2),
        4: (1, 1, 3, 3, 3),
        5: (3, 3, 4, 4, 4),
        6: (4, 4, 5, 5, 5),
        7: (5, 5, 6, 6, 6),
        8: (6, 6, 6, 7, 7),
        9: (7, 7, 7, 8, 8),
        10: (8, 8, 8, 9, 9),
        11: (9, 9, 9, 10, 10),
        12: (9, 10, 9, 11, 11),
        13: (9, 11, 9, 12, 12),
        14: (12, 12, 12, 13, 13),
        15: (13, 13, 13, 14, 14),
    },
    "2300": {
        1: (1, 1, 1, 1, 1),
        2: (1, 1, 1, 1, 1),
        3: (1, 1, 2, 2, 1),
        4: (2, 2, 3, 3, 2),
        5: (3, 3, 4, 4, 3),
        6: (4, 4, 5, 5, 4),
        7: (5, 5, 6, 6, 5),
        8: (6, 6, 6, 7, 6),
        9: (6, 6, 6, 8, 7),
        10: (7, 7, 7, 9, 8),
        11: (8, 8, 8, 10, 9),
        12: (9, 9, 9, 11, 10),
        13: (10, 10, 10, 12, 11),
        14: (11, 11, 11, 13, 12),
        15: (12, 12, 12, 14, 13),
        16: (13, 13, 13, 15, 14),
    },
    "2750": {
        1: (1, 1, 1, 1, 1),
        2: (1, 1, 1, 1, 1),
        3: (1, 1, 2, 2, 1),
        4: (2, 2, 3, 3, 2),
        5: (3, 3, 4, 4, 3),
        6: (4, 4, 5, 5, 4),
        7: (5, 5, 6, 6, 5),
        8: (6, 6, 6, 7, 6),
        9: (6, 6, 6, 8, 7),
        10: (7, 7, 7, 9, 8),
        11: (8, 8, 8, 10, 9),
        12: (9, 9, 9, 11, 10),
        13: (10, 10, 10, 12, 11),
        14: (11, 11, 11, 13, 12),
        15: (12, 12, 12, 14, 13),
        16: (13, 13, 13, 15, 14),
        17: (14, 14, 14, 16, 15),
    },
}


_PASSED_OVER = {"2300": frozenset({7, 8, 11, 14}),
                "2750": frozenset({7, 8, 9, 12, 15})}


def _fall(bw: str, level: int, run: int, missing: bool, steep: bool = False) -> int:
    """One wideband fall, passing over records the peer does not land on.
    ``steep`` is the reported fall of 4 after a climb of 12 or more (16 to 12
    at BW2300, one unverified on-air report); a reference implementation
    falls 3 there."""
    fall = 4 if steep and run >= 12 else 3 if run >= 6 else 2 if run >= 4 or missing else 1
    to = max(level - fall, 1)
    if to > 1 and to in _PASSED_OVER[bw]:
        to -= 1
    return to


def _climbed(climb: tuple[int, int | None], level: int) -> tuple[int, int]:
    """The upward steps since the last fall, and the latest host level."""
    run, last = climb
    return (run + level - last if last is not None and level >= last else 0, level)


def _resend_level(bw: str, start: int, failures: tuple[bool, ...],
                  run: int | None = None, steep: bool = False) -> int:
    """Host level after each NAK; True denotes missing DATA. ``run`` is a wideband
    high speed capable sender's climb run at the chain's first NAK, as our sender
    keys it or as our receiver tracks the peer's. Above level 4 its falls follow
    it rather than the table, whose rows there were only partly captured
    (2026-10-20 ladders). BW500, a speed limited link (None) and any fall
    from 4 or under keep the table."""
    level = min(max(start, 1), max(_RESEND_LADDERS[bw]))
    for step, missing in enumerate(failures):
        if run is None or bw == "500" or level <= 4:
            column = (0 if step == 0 else 1) if missing else 2 + min(step, 2)
            level = _RESEND_LADDERS[bw][level][column]
        else:
            level = _fall(bw, level, run if step == 0 else 0, missing,
                          steep=steep if step == 0 else False)
    return level


def _over_load(bw: str, level: int) -> int:
    """Payload bytes a full over at host ``level`` carries, at every record a
    high speed capable link reads  [see arq.phy.body_size]."""
    return _phy.body_size(bw, _phy.level_key(bw, level)) - 1


def _index_step(level: int, quality: float | None, ceiling: int, bw: str = "2300") -> int:
    """The step off a clean read at record 3 or under, by its channel SNR:
    up to the level whose floor it clears by 3 dB, at most two, and one down
    from 4 or 3 near record 3's own floor  [see _INDEX_CLIMB, _INDEX_FALL].
    With no measure a clean read asks one up, as it always did."""
    rows = _INDEX_CLIMB_500 if bw == "500" else _INDEX_CLIMB
    if quality is None or level not in rows:
        return 6 if level < ceiling else 0
    if level in ((3, 4) if bw == "500" else (4,)) and quality < _INDEX_FALL:
        return 5
    for to, floor in rows[level]:
        if to <= ceiling and quality >= floor:
            return _STEP_FRAME[to - level]
    return 0


def _irs_frame(level: int, quality: float | None, ceiling: int, bw: str) -> int:
    """The step frame our IRS answers a high speed capable over read clean at ``level``
    with  [see _LEVEL_STEP]: up by the rows above it the frame's SNR
    clears by _CLIMB_MARGIN, at most four and never by a jump onto the top two,
    one down under its own row, and never above ``ceiling``. With no reading it
    holds. At 4 and under the reading is the channel SNR off the index-law
    frame itself  [see _index_step]. An over that did not read draws frame 1
    [see VaraStationHandshake._irs_nak]."""
    if level > ceiling:
        return 5
    if level < 4:
        return _index_step(level, quality, ceiling, bw)
    if level == 4:
        return _index_step(level, quality, ceiling, bw)
    if quality is None:
        return 0
    rows = _REQUIRED_SNR[bw]
    if quality < rows[level]:
        return 5
    up = 0
    while (up < 4 and level + up < ceiling
           and quality >= rows[level + up + 1] + _CLIMB_MARGIN):
        up += 1
    if up > 1 and level + up >= _phy.TOP[bw] - 1:
        up = max(_phy.TOP[bw] - 2 - level, 1)
    return _STEP_FRAME[up]


def _frame_field(overs_after: int, base_close: bool = False) -> int:
    """The explicit low-record ladder's announcement (2026-09-09 fetch)."""
    if not overs_after:
        return 0x89 if base_close else 0x81
    return 0x80 | (4 * (min(overs_after, 4) + 2) + 1)

# --- connect-response located by payload (step 2) --------------------------- #
# Payload tones a connect-response must confirm when it is found by what it says
# instead of by its preamble. The preamble path needs no such number: it locks 8
# fixed tones first and then judges the payload by the module's acceptance
# fraction (12 of 15). This path has no preamble to lock and searches thousands of
# alignments instead of one, so it is held to a stricter bar than a whole burst
# ever was.
#
# Measured over 397 s of real off-air HF — the 150 s call to a gateway (our own
# eight transmissions heard back through the receiver, the gateway's two answers,
# and a third station's narrowband traffic from ~99 s on), the two BW2300
# gateway sessions, and the verified clear-channel capture — scored against five
# callsigns each at every alignment on the 32-sample grid, negative starts
# included: 2,937,720 alignments, of which the best non-response reaches 5 of 15.
# (288 s stood here until 2026-08-19 — those four recordings less the NS0A
# session, against an alignment count only the four of them reach.)
# All four genuine answers in the corpus (KB9MMT twice, NS0A twice — repeating is
# what gateways do) reach 15 of 15. 13 leaves eight tones of room on either side of
# that gap, and cannot be met by fewer than 13 comparable symbols.
#
# Both searches multiply that population by :data:`_RESP_SHIFTS` since 2026-08-15,
# and the floor is re-measured across the shift axis rather than assumed to carry;
# :meth:`VaraStationHandshake.on_rx_stream` is held to the same number against a
# far larger population again, measured separately in its docstring.
_RESP_MIN_TONES = 13

# Tones a muted receiver never delivered are not tones the gateway got wrong, and
# on this station most of a connect-response's payload arrives while the receiver
# is still muted. Measured on 2026-08-06, calling KC9GHZ on 7103.5 kHz with a
# KiwiSDR witnessing the same minutes from another site: the gateway answered three
# of our eight requests, and its payload opens ~0.18 s after our own last
# transmitted sample (six detections across the two receivers, 14 consecutive
# correct tones at the witness). This station's input was dead from TX_end+0.02 to
# TX_end+0.44 that night, so six payload tones landed in the mute and nine reached
# the demodulator. All nine are correct in all three answers, and 9 < 13.
#
# So a symbol whose window the receiver was deaf through is scored as not
# comparable, and an alignment that confirms every one of at least this many
# comparable tones is accepted on that.
#
# The mute has since been most of the way repaired, and the ceiling that number
# implied went with it. Read off the recordings themselves as the interval between
# the last transmitted sample and the first frame back over _DEAF_DBFS, this
# station's mute runs 430 ms on 2026-08-02, 420 on 2026-08-06 00:59, 224 three
# minutes later, 120-130 on 2026-08-09/10, and 167-180 from 2026-08-15 on. 250 ms
# of that was a deliberate hold past the last sample and is gone; what remains is
# the rig's own T/R recovery and the codec under it. At 167 ms all fifteen payload
# tones of an answer 0.18 s behind us reach the demodulator, so nothing here is
# choosing between nine and thirteen any more, and the number below is the corpus
# floor and only that.
#
# The floor is what the corpus says. Measured over 212 s of this station's own
# off-air audio — the three calls of 2026-08-06 and the receiver mutes in them —
# scored against the 340 published gateway callsigns not on any of them, with the
# live mask applied: 106,394,234 alignments, and not one wrong callsign sweeps ANY
# comparable set clean. What that measurement bounds is the confirmed count, not
# the threshold: the best a wrong callsign reaches is 6 of 15 comparable tones, 5
# at nine or ten comparable, and 3 where eight are comparable. It does not locate a
# knee — 4 would sweep this corpus exactly as clean — so what it supports is that
# eight sits two tones above anything the population has ever confirmed, on the
# same footing as the 13-of-15 above sitting eight tones above its own best of 5.
# The per-tone arithmetic is the other half: a payload symbol draws from 35 tones
# (measured across that panel), so a clean sweep of eight is 35**-8 = 4.4e-13 per
# alignment against the ~90,000 an attempt searches.
_RESP_MIN_HEARD = 8

# Tone shifts a response is scored at, in carriers of 23.4375 Hz. A station tuned
# off frequency moves every tone by the same amount, so a matcher that compares bin
# indices at zero offset scores its answer at chance and reports silence.
#
# Measured on air 2026-08-15, calling N0LCR-1 on 7103.5 kHz
# (logs/onair/20260815T020415Z-W9SSJ-N0LCR-1.wav): the gateway answered our second
# connect-request at 18.35 s and its whole burst sits one carrier low, -23 Hz. At
# zero offset no alignment anywhere in those 60 s confirms more than 4 of 15 payload
# tones, and the attempt resent the request until it ran out; at -1 the answer
# confirms 14 of 15 with all fifteen comparable. `tools/vara_monitor.py` reads that
# burst off the same file, because it has searched +-3 carriers since it was
# written.
#
# Two carriers rather than three, and the bound is our own next transmission rather
# than this search: 2 carriers is 47 Hz, and a VARA HF station stops decoding a link-setup
# somewhere between +60 and +90 Hz of offset (2026-08-14 §4) — so an answer
# taken at +-3 can come from a station that cannot read the link-setup we would
# answer it with.
#
# It costs nothing measurable. Over 2342 s of real off-air HF in 37 recordings —
# this station's own calls, the gateway sessions, the verified clear channel, the
# 2026-08-14 slot's 6800 kHz and quiet-40 m controls, and the 31 of the shared
# regression corpus — scored against every panel callsign not on the recording at
# every alignment and every one of these five shifts: 134,094,970 alignment-shifts,
# best non-response 5 of 15. That is the number the zero-offset population alone
# already reached, so the shift axis multiplies the search without raising the floor
# it is measured against, and no wrong callsign sweeps any comparable set clean at
# any shift (``test_no_wrong_callsign_sweeps_a_comparable_tone_set_clean``, 0
# against the 8 of ``_RESP_MIN_HEARD``).
_RESP_SHIFTS = tuple(range(-2, 3))

#: Below this the receiver was not hearing the band — it is muted, not quiet. The
#: mute reads -83 dBFS on this station against a band noise of -13 to -21.
_DEAF_DBFS = -50.0

#: How far a symbol's tone has to stand clear of the next peak outside its own main
#: lobe, in dB, before it is scored as a tone at all.
#:
#: :data:`_DEAF_DBFS` catches the window a muted receiver delivered nothing
#: through. It cannot catch the one either side of it, where the receiver is
#: delivering the band at a fraction of the level it settles to a few symbols
#: later: an argmax always returns a bin, that bin reads well over an absolute
#: floor, and the difference between a tone and a noise peak is not in the level
#: but in whether anything else in the band came close to it.
#:
#: Measured against exact ground truth over 446,900 labelled symbol reads — this
#: station's own connect-requests lifted out of 113 of its own recordings, where
#: they read 41 of 41 back through the transmit mute, then buried in the verified
#: clear-channel capture at ten levels from +30 to -6 dB. P(the tone read is the
#: tone sent) runs 0.26, 0.33, 0.42, 0.51, 0.61, 0.69, 0.75, 0.82 over half-dB
#: steps up from zero, and crosses even odds at 1.9 dB. Under 2 dB a read is
#: likelier wrong than right, so it is evidence for nothing and is scored as
#: nothing; over it, 95.0% of reads are the tone that was sent, rising past 99% by
#: 6 dB.
#:
#: This does not lower the bar. A symbol dropped here leaves both the confirmed
#: count and the comparable count, so the clean-sweep route still has to sweep
#: :data:`_RESP_MIN_HEARD` of them and the 13-tone route gets no easier. Measured
#: over the false-accept population of :meth:`VaraStationHandshake.on_rx_stream`:
#: 110,319,450 alignment-shifts of real off-air HF scored against every panel
#: callsign not on the recording, best non-response 5 of 15 with the rule and 5 of
#: 15 without it, and not one alignment sweeps a comparable set of eight or wider
#: clean at 1, 1.5, 2 or 3 dB.
_CLEAR_DB = 2.0

# --- an answer that names nobody (step 2) ----------------------------------- #
# Preamble symbols of the eight that have to be comparable before a burst may be
# read as a connect-response addressed to somebody we cannot name. Every
# comparable one must be exact; this is how many of them there have to be.
#
# Seven, and the eighth is conceded for the reason ``_ACK_MATCH`` concedes one:
# the answer opens inside this station's own post-transmit mute. Measured on the
# two 2026-08-26 KB3AC-10 arms, where the burst begins 4 ms after the receiver
# comes back — preamble symbol 0 reads 0.80 and 0.96 dB of clearance on the two
# recordings and is not comparable at any alignment, and symbols 1 through 7 are
# exact at every alignment across the burst.
#
# It is a strong signature and not a loose one: the preamble is eight fixed
# carriers taking seven distinct values out of the seventy the tone track can
# return, so no steady tone and no slow drift can hold it. Measured over the
# negative corpus — the 31 shared regression fixtures, the verified clear
# channel and the two 2026-08-06 calls nobody answered, 1362 s and 9,967,325
# alignment-shifts — nothing reaches seven comparable preamble symbols exact at
# any shift. Six is reached four times, all four in recordings of VARA HF stations
# sessions, and none of the four carries a payload this generator could have
# emitted.
_UNATTR_MIN_PRE = 7


@dataclass(frozen=True)
class PeerAnswer:
    """A burst carrying the dialled station's OWN payload, at whichever frame of
    its stream it sits on.

    Every one carries the CRC-16/GENIBUS of the callsign this station had just
    dialled, exactly; only the pre-advance ever differed from the connect-response
    the search was regenerating, and that is what read them as answers from nobody.

    An observation. The bandwidth's own connect-response is accepted by the
    callsign route ahead of this one; nothing here brings a link up.
    """
    at: float                       #: seconds into the attempt the payload began
    position: int                   #: frame of the callsign's stream  [VF.payload_position]
    shift: int                      #: carriers the burst arrived off frequency by
    tones: int                      #: payload tones confirmed
    comparable: int                 #: payload tones the receiver delivered clear
    payload: tuple[int, ...]        #: the tones read, -1 where not comparable


@dataclass(frozen=True)
class UnattributedAnswer:
    """A connect-response this station heard and cannot put a name to.

    Both routes that accept an answer are keyed to the callsign we dialled, so a
    burst that is unmistakably a connect-response and is addressed to somebody
    else reaches neither and is reported as silence. That happened twice in one
    slot on 2026-08-26 and was found by ear.

    An observation, never an authorisation. Nothing here advances the handshake,
    keys anything, or is offered to :meth:`VaraStationHandshake.on_rx_tones` — the
    callsign check is what brings a link up, and this route exists precisely
    because the callsign check said no.
    """
    shift: int                      #: carriers the burst arrived off frequency by
    preamble: int                   #: comparable preamble symbols, all of them exact
    payload: tuple[int, ...]        #: the payload tones read, -1 where not comparable
    states: tuple[int, ...]         #: generator states that emit them  [VF.payload_states]
    best_call: str                  #: the panel callsign its payload comes nearest
    best_tones: int                 #: how many of the payload's tones that one has

    @property
    def heard(self) -> int:
        """Payload tones the receiver delivered clear."""
        return sum(1 for t in self.payload if t >= 0)


# --- connect-response found on the receive stream (step 2) ------------------ #
# Grid offsets of a connect-response's symbols on the _ACK_GRID lattice, and the
# number of lattice points one burst covers.
_RESP_NSYM = len(VF.CONNECT_RESPONSE.preamble) + VF.CONNECT_RESPONSE.n_payload
_RESP_OFF = np.rint((np.arange(_RESP_NSYM) * MK.HOP + MK._WOFF)
                    / _ACK_GRID).astype(np.int64)
_RESP_SPAN = int(_RESP_OFF[-1])
# Audio gathered before the search runs again. Each pass re-transforms the NFFT-1
# samples straddling its end, so a short block pays that overhead over and over;
# half a second keeps it under 5% and still reads a burst within ~0.5 s of its
# last symbol, against the up-to-6 s a bracket waits for its gate to close.
_STREAM_BLOCK = MK.FS // 2
# ...and the grid a buffer emptied by our own keying is scanned on until the peer's
# answer to that keying has had its chance to arrive whole.
#
# THE TURNAROUND IS NOT A PLACE FOR HALF-SECOND QUANTISATION. VARA HF stations
# answer each other's bursts 0.075-0.126 s after the last sample [vara_frames,
# SESSION_TURN_RELEASE_RESPONDER], so a scan due one whole block behind the frame
# cannot put our answer inside the window the peer is listening in, however early
# the first scan comes. On 2026-08-29 that cost 1.10 s of the 1.31-1.36 s this
# station took to answer a gateway's handover, and six greetings never resumed.
#
# A quarter block holds the wait under the peer's own turnaround at four scans
# spent per changeover, and only across the one block where an answer to a burst
# of ours can be  [see _next_scan].
_TURNAROUND_STEP = _STREAM_BLOCK // 4
# ...and the over route's, which is finer again. An over's last sample IS the
# peer's unkey, so the scan that takes it cannot come before the frame ends and
# every sample of grid behind it is dead time in front of our answer: swept over
# where our own keying can leave the cursor, a quarter block answers three real
# gateway overs at +0.037, +0.087 or +0.137 s decided by nothing else, while the
# peer keys its own repeat 1.43-1.65 s later against an answer 1.37 s long.
# Under the 0.02 s the transport polls the stream on, so the poll is the grid in
# a live session and this is only the bound on what a caller feeding smaller
# pieces can spend: 9 ms of alignment per scan, 4-11 of them per turnaround.
_OVER_TURNAROUND_STEP = _STREAM_BLOCK // 16
# How far behind a buffer's newest audio the peer's answer to our turn-request may
# be named. A frame that closed stays fittable after the peer has keyed again —
# the fit is allowed a start outside the audio and the carry keeps just under one
# frame — so nothing in the waveform separates the answer to our request from an
# older burst of the peer's, and what does is its age. Over the 222 grants of the
# 2026-09-03/04 fetches, the 210 whose DATA over the peer then read were named
# 0.00-0.37 s behind the newest audio and the twelve whose over it did not read
# 0.91-2.33 s. One block is the longest a frame complete in the buffer can wait
# for the scan that names it  [see _next_scan, _stream_grant].
_GRANT_FRESH_S = _STREAM_BLOCK / MK.FS
# How far the audio heard since our unkey may trail the wall clock before the
# stream counts as stopped. A live one trails by a transport poll and the 167-180 ms
# its input stays dead behind a keying; a query held for audio that is not coming
# leaves only the mail timeout to end the session  [see _due_in].
_STREAM_STALL_S = _STREAM_BLOCK / MK.FS
# The audio since our last keying that the query's own last look reads
# [see _held_answer_read]. The answer scan keeps 1.37-1.87 s, and a second query
# keys 4.5 s behind the first: KD0SFY's 288/1 to query 1 on 2026-09-23 had left
# that buffer three seconds before query 2 keyed over it.
_ANSWER_HOLD = int(4.5 * MK.FS) + _STREAM_BLOCK
# How far the link's continue has to score over its NAK before a query is spared
# on the strength of it  [see _held_continue]. Every answer the 2026-09-19..23
# census reads as a continue, 75 of them on nineteen tapes, clears its own link's
# NAK by 0.86 or more; the one eight-symbol NAK on them (KC9GHZ, 09-20) scores
# 2.51 against a continue of 0.54. Half a nat is inside both.
_CONT_OVER_NAK = 0.5
# The link-setup NAK's soft floor, and how far it must clear every other position
# of the called station's 289 stream  [see _link_setup_nacked]. Over 303 VARA arm
# tapes of 09-17..23, 6.6 h at each link's own grid, the called station's payload
# reaches 0.71 away from its own frames and twenty other stations' 0.87. The eight
# frames on them, six behind a link-setup and two behind DATA, run 1.95 (KC9GHZ
# 09-23, under the bin-22 carrier) to 3.93 and clear the other positions by 2.29.
_LINKSETUP_NAK_MATCH = 1.5
_LINKSETUP_NAK_MARGIN = 0.5
_NAK_STREAM_POSITIONS = 24
# Audio past a soft-scored continue's last symbol before it is taken. At the edge
# of the buffer the best alignment is the latest one there is, and N5TW's
# continues on 2026-09-23 score over the floor there 21 ms before their end.
_CONT_TAIL_HELD = MK.HOP // 2
# The floor for every step frame but 0 and 5. The same sweep that holds frames
# 0 and 5 under 1.44 takes frame 4 to 1.88 — KB2PCN-8's frame 4 at BW2300 on a
# PACTOR-1 two-tone recording — and to 1.61 inside N5TW's own DATA over on the
# 09-23 tape. VE3WLR's two, their heads lost, score 2.34 and 2.26.
_STEP_CONT_MATCH = 2.0


# Where released Kestrel keyed the idle answer before it was drawn as frame 20:
# fixed pairs of the answer stream, by role and bandwidth. Read still, so a
# link with one keeps its idle exchanges.
_RELEASED_IDLE_PAIRS = ({"500": range(133, 142), "2300": range(133, 142), "2750": range(133, 142)},
                        {"500": (135, 136, 137), "2300": (140,), "2750": (139,)})


@banks.cached(maxsize=64)
def _idle_forms(called: str, bw: str, role: int) -> tuple:
    """Every idle answer the ``role`` end may key (0 caller, 1 responder):
    frame 20, then the pairs released Kestrel keyed  [VF.idle_answer]."""
    released = (VF.CONNECTED_ACK_PREAMBLE + VF.answer_pairs(called, VF._ANSWER_SEED[role], bw, pair)
                for pair in _RELEASED_IDLE_PAIRS[role][str(bw)])
    return tuple(dict.fromkeys((VF.idle_answer(called, bw)[role], *released)))


# --- the 11-symbol two-tone frames read on their weaker carrier ------------- #
# A VARA HF peer answered kestrel's final over with its frame-1 control burst eleven
# times on 2026-10-23 (noise 0.9 RMS on kestrel's input, -11.8 dB in
# 2.9 kHz) and not one was read: `_complete_responder_pair` wants every pair's
# two carriers to be the two strongest bins of their window, 2 dB clear, and at
# that SNR they are on 2-3 of the 11 symbols. The over had been read fine — a
# 32-symbol single-tone frame reads 28-32 of 32 there — and the close died on
# the farewell's 30 s drain (2026-10-22).
#
# The band-share score `_frame_fit` takes cannot stand in: one strong carrier
# earns a symbol most of its credit, so a PACTOR-1 exchange on these carriers
# reaches 1.77 against the BW500 tails where the real acks at -11.8 dB score
# 1.24-1.51  [see _BURST_MATCH_BW]. So a two-tone symbol is scored on its
# WEAKER expected carrier: the lesser of the pair's two bins over the mean of
# the window's band without its three strongest, in natural log, clipped to
# ±_SOFT_PAIR_CAP so neither one dead symbol nor one loud one carries the frame.
# A single tone, however strong, earns nothing; both carriers at the per-tone
# +6 dB that -11.8 dB leaves earn about 1.2 a symbol.
#
# Three floors, each measured over the 33 recordings of the shared regression
# corpus (PACTOR-1/2/3, ARDOP, FT8, WSPR, clipped audio, band noise, other
# stations' VARA) and 807 s of two noisy recorded links away from the
# acks, 2.85 M alignments at five carrier shifts:
#
#   * the frame's mean over _SOFT_PAIR_MATCH. The real acks run 0.78-1.44 at
#     -11.8 dB and 1.34-1.86 at -9.4; `pos_p1_twosided_14110.wav` reaches 1.07
#     and nothing else 0.72;
#   * _SOFT_PAIR_MARGIN over every other frame of the link's family at the same
#     alignment  [see _control_family]. The forms share their four-pair preamble
#     and differ in five to seven of the seven behind it, so the margin is what
#     names the frame; the acks stand 0.43-1.62 clear;
#   * _SOFT_PAIR_HOP over the same frame one symbol early or late. A control
#     burst hops its pair every symbol and loses its whole score a symbol off
#     (the acks stand 1.25-3.17 clear); PACTOR's tones hold their bins for the
#     length of the frame, and this is the floor that excludes it: at the two
#     above alone the two-sided PACTOR-1 tape holds 40 alignments, at 0.8 ten,
#     and at 1.0 none anywhere.
#
# The eight-symbol continue family is NOT read this way. With one shared lead
# and seven pairs behind it the same statistic leaves 168 alignments of the
# two-sided PACTOR-1 tape and 48 of the PACTOR-2 reference over every floor a
# -12 dB continue could pass, so those frames keep their exact readers.
_SOFT_PAIR_CAP = 2.5
_SOFT_PAIR_MATCH = 0.8
_SOFT_PAIR_MARGIN = 0.4
_SOFT_PAIR_HOP = 1.0


@banks.cached(maxsize=64)
def _control_family(caller: str, called: str, bw: str) -> tuple:
    """Every distinct 11-symbol two-tone frame either end of the link keys: both
    roles' control frames 0 and 1, the grants, and the idle handbacks."""
    forms = (*VF.control_bursts(caller, bw, 0), *VF.control_bursts(caller, bw, 1),
             VF.turn_grant(called, bw), VF.caller_turn_grant(called, bw),
             *_idle_forms(called, bw, 0), *_idle_forms(called, bw, 1))
    return tuple(dict.fromkeys(tuple(map(tuple, form)) for form in forms))


def _power_rows(power) -> tuple[np.ndarray, int]:
    """``(band power rows, sample of row 0)`` behind a reader's power: the array
    itself on the analysis grid, or a scheduled view's retained rows."""
    if isinstance(power, ControlView):
        source = power.source
        if power.stop <= power.first:
            return np.empty((0, source.power.shape[1])), 0
        rows = source.power[source.interval(power.first, power.stop)]
        return rows, source.origin + power.first * _ACK_GRID - power.start
    return np.asarray(power), 0


def _soft_pairs(power, pairs, family, band: tuple[int, int], shift: int = 0,
                cut: int = 0) -> int | None:
    """Sample offset into the audio behind ``power`` at which ``pairs`` stands
    on its weaker carriers, or None  [see _SOFT_PAIR_MATCH]. ``cut`` leading
    pairs are taken as lost under the transport's echo guard, from every form
    of the family alike."""
    mag, base = _power_rows(power)
    want = np.asarray(pairs, dtype=np.int64)[cut:]
    offs = np.rint((np.arange(len(want)) * MK.HOP + MK._WOFF) / _ACK_GRID).astype(np.int64)
    n = len(mag) - int(offs[-1])
    if n <= 0:
        return None
    nb = band[1] - band[0] + 1
    if isinstance(power, ControlView) and nb == 70:
        source = power.source
        ref = source.pair_floor[source.interval(power.first, power.stop)]
    else:
        ref = np.partition(mag, nb - 3, axis=1)[:, :nb - 3].mean(1) + 1e-30
    idx = np.arange(n)[:, None] + offs

    def evidence(form, rows):
        cols = np.clip(form + shift - band[0], 0, nb - 1)
        weaker = mag[rows[:, :, None], cols[None, :, :]].min(2)
        return np.clip(np.log(np.maximum(weaker, 1e-30) / ref[rows]),
                       -_SOFT_PAIR_CAP, _SOFT_PAIR_CAP).mean(1)

    score = evidence(want, idx)
    best = int(score.argmax())
    hop = MK.HOP // _ACK_GRID
    beside = [score[best - hop]] if best >= hop else []
    if best + hop < n:
        beside.append(score[best + hop])
    if (score[best] < _SOFT_PAIR_MATCH or not beside
            or score[best] - max(beside) < _SOFT_PAIR_HOP):
        return None
    mine = tuple(map(tuple, pairs))
    rivals = [evidence(np.asarray(form, dtype=np.int64)[cut:], idx[best:best + 1])[0]
              for form in family if form != mine]
    if rivals and score[best] - max(rivals) < _SOFT_PAIR_MARGIN:
        return None
    return base + best * _ACK_GRID


@lru_cache(maxsize=1)
def _setup_query_filter() -> np.ndarray:
    """BW500 channel isolation, matching the passive monitor's 750 Hz channel."""
    n = np.arange(801) - 400
    return 2 * firwin(801, 375, fs=MK.FS) * np.cos(2 * np.pi * 1500 * n / MK.FS)


def _read_whole(heard: np.ndarray, expected: np.ndarray, head: int = 3) -> bool:
    """A single-tone frame read behind its ``head``: no tone the receiver
    delivered clear disagrees, and three quarters of the rest agree.

    Up to three leading symbols may be cut by the transport's echo guard or
    misread on the peer's key-up (a peer's release on 2026-10-22
    read 16/17 with its first tone one bin high). Behind them every clear tone
    used to have to agree, which refused the peer's 32-symbol turn-request six times
    running at -11.8 dB (2026-10-23), read 29-31 of 32 with one to three tones under the clearance."""
    heard, expected = np.asarray(heard)[head:], np.asarray(expected)[head:]
    delivered = heard >= 0
    return (not np.any(delivered & (heard != expected))
            and int(np.count_nonzero(heard == expected)) >= -(-3 * len(expected) // 4))


def _next_scan(seen: int, first: int, step: int = _TURNAROUND_STEP) -> int:
    """Length the buffer must reach before the scan after this one.

    ``seen`` is the audio the buffer has taken since our own keying emptied it,
    which is its own length: every carry here is longer than the turnaround window
    below, so nothing is trimmed away while that window is open.
    """
    return seen + (step if seen < first + _STREAM_BLOCK else _STREAM_BLOCK)


# Grid offsets of a bare payload's fifteen symbols  [see _peer_answer].
_PAY_OFF = _RESP_OFF[:VF.CONNECT_RESPONSE.n_payload]

# The three lower-speed offers, alongside the canonical level-4 descriptor.
# Observed VARA HF caller transmissions on 2026-09-20 establish speed selection, not rejection:
# BW2300 positions 14..17, BW2750 0..3, BW500 21..24 select host levels 1..4.
_ANSWER_LATTICE = (14, 15, 16)
_ANSWER_LATTICE_BY_BW = {"2300": _ANSWER_LATTICE, "2750": (0, 1, 2), "500": (21, 22, 23)}
#: One payload burst's span in seconds — the plateau a single burst is read over,
#: and how far apart two detections have to be to be two bursts.
_ANSWER_SPAN_S = (_PAY_OFF[-1] * _ACK_GRID) / MK.FS

# --- the link's own frequency, between our bins -------------------------------- #
# EVERY STATION ON HF IS SOMEWHERE BETWEEN OUR BINS. Dial error, a drifting
# reference and Doppler all land in the same place, and 23.4375 Hz of carrier
# spacing makes half a bin about 12 Hz — inside what a correctly tuned pair of
# radios differ by on an ordinary day. A single-tone burst shrugs that off,
# because the peak bin still wins below half a bin and every one of this file's
# payload readers is single-tone. A two-tone symbol does not: its second carrier
# splits its energy over two bins and the neighbour takes the slot, which reads
# as a preamble the peer got wrong. K0SI transmitted 8 Hz low of us on
# 2026-09-18 and its 11-symbol control burst held for 0 alignments on our grid
# and 35 half a bin below it, while its single-tone frames read 16 of 16 in the
# same turnarounds — one gateway readable one way and deaf the other, for want
# of a number every gateway needs.
#
# So the grid is measured once and everything is read on it, rather than each
# reader searching either side of its own. A measurement costs no alignments:
# one grid, one hypothesis per reader, exactly as at zero. A search costs three
# times the alignments a recording gets to hold on, against thresholds swept at
# zero offset only.
#
# Symbols a read must have confirmed before its residual is allowed to move the
# grid. Six is half a connect-response's payload and the whole of the shortest
# single-tone frame here worth taking one from; below it a median is one or two
# windows and a fade decides the link's frequency.
_OFFSET_MIN_TONES = 6
# How far toward each reading the grid moves. Measured over the two K0SI arms of
# 2026-09-18 — fifteen clean single-tone reads across 71 s and 102 s — the
# station's offset sits at -0.35 of a bin and every individual read lands within
# 0.06 of that, with no trend either way: a value fixed at the connect would have
# served both sessions. What it would NOT have served is the connect itself,
# where both sessions read shallowest (-0.315 and -0.333, against -0.41 later in
# the same minute), so a grid pinned there starts a tenth of a bin short of the
# frames it is for. Half-way to each new reading tracks that out in two frames,
# halves the scatter of any one of them, and leaves a wrong read worth half a
# grid rather than a whole one — which matters on a band where the thing being
# tracked really does move.
_OFFSET_SLEW = 0.5
# How far the grid has to have moved before the transcript says so, and says so
# again. An eighth of a bin is 3 Hz, under what any reader here notices and over
# what a clean read's own scatter reaches, so the line appears when the peer is
# genuinely off our frequency and not once per frame after that.
_OFFSET_SAY = 0.125


def _top3_track(x: np.ndarray, grid: int = _ACK_GRID,
                band: tuple[int, int] | None = None, *,
                bin_offset: float = 0.0, frontend=None, origin: int = 0
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three strongest tone-band bins at every ``grid``-spaced offset in ``x``,
    each outside the Hann main lobe of the ones above it, the two ratios between
    them in dB, and where the strongest one really sits between bins.

    :func:`vara_mfsk.demod_tones` reads symbol *k* of a burst at a fixed offset
    from the burst start, so a scan over candidate burst starts re-transforms the
    same windows once per symbol — twenty-three times over, for a connect-response.
    Transforming each window once and indexing into the result gives the same
    tones for every hypothesis at a fraction of the cost, which is what makes the
    widened search below affordable. Band-limited to the tone alphabet for the
    same reason :func:`vara_mfsk.demod_tones` is: an unbounded peak reads a
    received tone's own 3f image, not the tone. ``band`` is the session's
    [vara_mfsk, band_for]; omitted, it is BW2300's.

    One transform serves both families: the single-tone bursts read column 0, the
    two-tone connected-ack [spec 04 §4.2C] reads both, and an initiator waiting
    out its link-setup is looking for one of each on the same audio.

    The clearances fall out of the same peaks and cost one more log apiece. They
    are what :data:`_CLEAR_DB` is read against, and each search reads the one that
    answers its own question: an argmax always returns a bin, so a single-tone
    burst asks whether the peak stood clear of the next one (column 0), while a
    two-tone symbol emits its carriers at equal amplitude and asks instead whether
    the SECOND of them stood clear of the rest of the band (column 1). Reading the
    first ratio for a pair would score every clean two-tone symbol as noise.

    THE RESIDUAL IS A MEASUREMENT AND NOT A SEARCH, which is the whole of why this
    file is allowed to act on it. A Hann window's main lobe spans three bins and
    its shape is known, so a tone at ``b + d`` leaves ``2(R - L) / (L + 2C + R)``
    over those three magnitudes equal to ``d`` — to better than 0.001 of a bin on
    a clean tone, at every ``d`` in the half-bin either side. It reads against
    whatever grid the transform was taken on, so a track taken at ``bin_offset``
    reports how much further the signal still is from there, and a reader can
    close on a peer's real frequency instead of hoping it lands on a bin
    [see :meth:`VaraStationHandshake._note_peer_offset`].
    """
    if frontend is not None and origin % 8 == 0 and origin >= frontend.oldest_start:
        track = frontend.track(origin, origin + len(x), band or (MK.BIN_LO, MK.BIN_HI),
                               bin_offset=bin_offset, grid=grid)
        tail = _fullrate_top3_track(x[len(track[0]) * grid:], grid, band, bin_offset=bin_offset)
        return tuple(np.concatenate((a, b)) for a, b in zip(track, tail))
    return _fullrate_top3_track(x, grid, band, bin_offset=bin_offset)


def _fullrate_top3_track(x, grid=_ACK_GRID, band=None, *, bin_offset=0.):
    lo, hi = band or (MK.BIN_LO, MK.BIN_HI)
    n = len(x) - MK.NFFT + 1
    if n <= 0:
        return (np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2)),
                np.zeros(0))
    starts = np.arange(0, n, grid)
    win = np.hanning(MK.NFFT)
    # Evaluate the same bins on an adjacent fractional grid. Returned indices
    # stay on the integer lattice; physical frequency is index + bin_offset.
    # The ordinary path keeps its real FFT and its existing output unchanged.
    if bin_offset:
        win = win * np.exp(-2j * np.pi * bin_offset
                           * np.arange(MK.NFFT) / MK.NFFT)
    span = np.arange(MK.NFFT)
    out = np.empty((len(starts), 3), dtype=np.int32)
    clear = np.empty((len(starts), 2))
    resid = np.empty(len(starts))
    for i in range(0, len(starts), 512):          # bounded working set
        blk = x[starts[i:i + 512, None] + span] * win
        spectrum = (np.fft.fft(blk, axis=1) if bin_offset
                    else np.fft.rfft(blk, axis=1))
        full = np.abs(spectrum)
        mag = full[:, lo:hi + 1]                  # a view; zeroed below
        cols = np.arange(mag.shape[1])
        rows = np.arange(len(blk))
        peak = []
        for k in range(3):
            j = np.argmax(mag, axis=1)
            out[i:i + len(blk), k] = lo + j
            if k == 0:                            # before the skirts are zeroed
                b = lo + j
                left, mid, right = (full[rows, b - 1], full[rows, b],
                                    full[rows, b + 1])
                resid[i:i + len(blk)] = (2 * (right - left)
                                         / (left + 2 * mid + right + 1e-20))
            peak.append(mag[rows, j])
            mag[np.abs(cols[None, :] - j[:, None]) <= MK._PAIR_SKIRT] = 0
        for k in range(2):
            clear[i:i + len(blk), k] = 20 * np.log10(
                (peak[k] + 1e-20) / (peak[k + 1] + 1e-20))
    return out, clear, resid


def _tone_track(x: np.ndarray, grid: int = _ACK_GRID) -> np.ndarray:
    """Dominant tone at every ``grid``-spaced offset in ``x``."""
    return _top3_track(x, grid)[0][:, 0]


def _live_track(x: np.ndarray, grid: int = _ACK_GRID) -> np.ndarray:
    """Was the receiver hearing the band in each analysis window of ``x``?

    One flag per entry of :func:`_tone_track`, from the window's own RMS. A
    transmitting rig mutes its own receive audio and this station's stays muted
    for 167-180 ms after the last transmitted sample — 420 ms until the 250 ms
    hold past the last sample came out on 2026-08-06 — so the samples exist and
    the band is not in them, and a tone read there is not the gateway getting one
    wrong. Cumulative sums, because the mask has to cost nothing beside the
    transform.

    This is the coarse half of comparability and it only catches the windows with
    nothing in them at all. :data:`_CLEAR_DB` is the other half, and it is the one
    that catches the ramp out of the mute.
    """
    p = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)])
    n = len(x) - MK.NFFT + 1
    if n <= 0:
        return np.zeros(0, dtype=bool)
    i = np.arange(0, n, grid)
    rms = np.sqrt(np.maximum(p[i + MK.NFFT] - p[i], 0.0) / MK.NFFT)
    return 20 * np.log10(rms + 1e-15) > _DEAF_DBFS


def _control_live(x, track):
    return track.live if isinstance(track, ControlView) else _live_track(x)


def _pair_track(x: np.ndarray, grid: int = _ACK_GRID) -> np.ndarray:
    """The connected-ack's two carriers at every offset, sorted so a comparison
    need not care which of them came out on top  [spec 04 §4.2C]."""
    return np.sort(_top3_track(x, grid)[0][:, :2], axis=1)


def _ack_held(bins: np.ndarray, clear: np.ndarray, live: np.ndarray,
              shift: int = 0) -> np.ndarray:
    """Where in a tone-pair track the connected-ack's fixed preamble stands
    [spec 04 §4.2C]: one flag per lattice offset.

    Offsets index preamble symbol 1, not the burst start — see ``_ACK_MATCH``.

    A carrier is compared only where it was delivered and stood clear. Both halves
    of comparability apply here exactly as they do to a connect-response's payload
    [see :data:`_CLEAR_DB`], and this reader needs them more: a two-tone symbol's
    second carrier is a second argmax, so where one carrier of the pair is under
    the band the reader still returns a bin for it, and the symbol was being scored
    as a preamble the peer got wrong rather than as one this receiver did not
    deliver. Every ack refused on 2026-08-19 was refused that way.

    So a symbol contributes two carriers when the pair stands :data:`_CLEAR_DB`
    clear of the rest of the band, one when only its stronger carrier does, and
    none through a dead window. An alignment holds when at least
    :data:`_ACK_MIN_CARRIERS` carriers were comparable and every comparable one is
    the preamble's — the same shape as :func:`_answers`, which is what keeps a fade
    from being read as a contradiction without letting an unread band be read as
    agreement.

    A shared channel takes the second carrier the other way, and that is a third
    case rather than either of those two. The pair a symbol reads is the two
    strongest bins of the band, so a station louder than one of the ack's own
    carriers takes its slot: the pair then stands clear, holds one carrier that IS
    the preamble's, and was being scored as two comparable carriers and two wrong.
    It reads as a contradiction where the truth is one carrier delivered and one
    occupied, and the occupied one says nothing either way — so it counts as one
    carrier, confirmed. :data:`_ACK_MAX_CROWDED` is what bounds it.

    The first of the three has to be one of them, and that is what holds the
    relaxation at one symbol. ``_ACK_MATCH`` has already conceded the leading
    preamble symbol to the mute; conceding the one behind it too leaves the burst
    unpinned in time, and a stretch of audio carrying only the last two symbols
    would be accepted however clean those two are. A notch inside the burst is the
    other case and it is not the same one: there the opening symbol still says
    where the burst began, and the corpus fade sweep drops a symbol out of the
    middle without losing the ack.

    ``shift`` is the peer's measured tuning offset in carriers, never a search:
    see ``VaraStationHandshake._peer_shift`` for why this one is read off the
    connect-response rather than looked for here.
    """
    n = max(len(bins) - _ACK_SPAN, 0)
    idx = np.arange(n)[:, None] + _ACK_MATCH_OFF               # (n, 3)
    want = _ACK_MATCH + shift
    pair = np.sort(bins[idx][:, :, :2], axis=2)                # (n, 3, 2)
    top = bins[idx][:, :, 0]
    c12, c23 = clear[idx][:, :, 0], clear[idx][:, :, 1]
    on = live[idx]
    both = on & (c23 >= _CLEAR_DB)
    lone = on & ~both & (c12 + c23 >= _CLEAR_DB)
    found = (pair[:, :, :, None] == want[None, :, None, :]).any(3).sum(2)
    crowded = both & (found == 1)
    per_symbol = np.where(both, np.where(crowded, 1, 2), lone.astype(np.int64))
    confirmed = np.where(both, found,
                         (lone & ((top == want[:, 0])
                                  | (top == want[:, 1]))).astype(np.int64))
    comparable = per_symbol.sum(1)
    return ((per_symbol[:, 0] > 0) & (comparable >= _ACK_MIN_CARRIERS)
            & (confirmed.sum(1) == comparable)
            & (crowded.sum(1) <= _ACK_MAX_CROWDED))


def _widest(held: np.ndarray) -> tuple[int, int]:
    """Start and width of the widest run of True in ``held``, or ``(0, 0)``."""
    ok = np.concatenate([[False], held, [False]])
    edge = np.flatnonzero(np.diff(ok.astype(np.int8)))
    if not len(edge):
        return 0, 0
    start, stop = edge[::2], edge[1::2]
    i = int(np.argmax(stop - start))
    return int(start[i]), int(stop[i] - start[i])


def _ack_hold(bins: np.ndarray, clear: np.ndarray, live: np.ndarray,
              shift: int = 0) -> int:
    """Width of the widest run of offsets :func:`_ack_held` holds over."""
    return _widest(_ack_held(bins, clear, live, shift))[1]


def _ack_plateau(x: np.ndarray, shift: int = 0, track: tuple | None = None,
                 band: tuple[int, int] | None = None,
                 bin_offset: float = 0.0) -> int:
    """:func:`_ack_hold` over raw audio, or over a transform already taken of it."""
    if isinstance(track, ControlView):
        return _widest(track.pair_held('ack', _ACK_MATCH + shift, _ACK_MATCH_OFF,
                                     _ACK_MIN_CARRIERS, _ACK_MAX_CROWDED))[1]
    x = np.asarray(x, dtype=np.float64)
    bins, clear, _ = (_top3_track(x, band=band, bin_offset=bin_offset)
                      if track is None else track)
    return _ack_hold(bins, clear, _control_live(x, track), shift)


def _band_power(x: np.ndarray, band: tuple[int, int], bin_offset: float = 0.0,
                grid: int = _ACK_GRID) -> np.ndarray:
    """Power in every tone-alphabet bin at every ``grid``-spaced offset in ``x``.

    :func:`_top3_track` keeps the three strongest bins of each window, which is
    all a reader comparing argmaxes can use. A reader that knows which bins it
    expects wants the magnitudes themselves, including the ones a stronger
    neighbour would have hidden — that is the whole of what makes the score
    below soft — so this keeps the band and throws the ranking away.

    Same windows, same Hann taper and the same fractional grid as the track, so
    the two read one signal the same way  [see :func:`_top3_track`].
    """
    lo, hi = band
    n = len(x) - MK.NFFT + 1
    if n <= 0:
        return np.zeros((0, hi - lo + 1))
    starts = np.arange(0, n, grid)
    win = np.hanning(MK.NFFT)
    if bin_offset:
        win = win * np.exp(-2j * np.pi * bin_offset
                           * np.arange(MK.NFFT) / MK.NFFT)
    span = np.arange(MK.NFFT)
    out = np.empty((len(starts), hi - lo + 1))
    for i in range(0, len(starts), 512):          # bounded working set
        blk = x[starts[i:i + 512, None] + span] * win
        spectrum = (np.fft.fft(blk, axis=1) if bin_offset
                    else np.fft.rfft(blk, axis=1))
        out[i:i + len(blk)] = np.abs(spectrum[:, lo:hi + 1]) ** 2
    return out


def _tone_db(mag: np.ndarray) -> float:
    """How far a single-tone burst's tones stand over the band, dB: the median
    over ``mag``'s windows of the strongest bin against the band's mean without
    its three strongest  [see _ASK_FLOORS, _OFFER_FLOORS]."""
    ranked = np.sort(mag, axis=1)
    return float(10 * np.log10(np.median(ranked[:, -1] / (ranked[:, :-3].mean(1) + 1e-30)) + 1e-30))


def _burst_match(x: np.ndarray, tones, band: tuple[int, int], shift: int = 0,
                 bin_offset: float = 0.0) -> float:
    """How well ``x`` carries the two-tone frame ``tones``, at its best alignment.

    One number per lattice offset and the largest of them, in nats per symbol.
    For each symbol the expected pair's share of its window's band power is put
    against the ``2/N`` a flat band would leave there; the frame's score is the
    mean of those logs. Band noise sits at 0, a symbol whose pair took the whole
    band at ``log(N/2)``, and everything real in between.

    Nothing here is a gate and nothing here is a search. Symbols are not scored
    against a clearance and not dropped for failing one, so a fade or a mute
    costs the frame that symbol's share of the evidence and no more, and one
    louder station on one carrier costs half of one. The alignment is the only
    free parameter and the frame's own span pins it: ``tones`` is eleven symbols
    over 0.47 s, which chance does not walk into  [see :data:`_BURST_MATCH`].
    """
    return _frame_score(_band_power(np.asarray(x, dtype=np.float64), band,
                                    bin_offset), tones, band, shift)


def _frame_score(mag: np.ndarray, tones, band: tuple[int, int],
                 shift: int = 0) -> float:
    """:func:`_burst_match` on a :func:`_band_power` already taken, so several
    frames can be scored on one transform."""
    return _frame_fit(mag, tones, band, shift)[0]


def _frame_fit(mag: np.ndarray, tones, band: tuple[int, int],
               shift: int = 0) -> tuple[float, int]:
    """:func:`_frame_score` and the sample its best alignment starts the frame at."""
    if isinstance(mag, ControlView):
        return mag.frame_fit(tones, shift)
    tones = np.asarray(tones, dtype=np.int64)
    offs = np.rint((np.arange(len(tones)) * MK.HOP + MK._WOFF)
                   / _ACK_GRID).astype(np.int64)
    nb = band[1] - band[0] + 1
    n = max(len(mag) - int(offs[-1]), 0)
    if n <= 0:
        return 0.0, 0
    idx = np.arange(n)[:, None] + offs
    cols = np.clip(tones + shift - band[0], 0, nb - 1)
    pair = mag[idx[:, :, None], cols[None, :, :]].sum(2)
    ratio = nb * pair / (mag.sum(1)[idx] + 1e-30)
    score = np.log(np.maximum(ratio, 1e-9) / 2.0).mean(1)
    best = int(score.argmax())
    return float(score[best]), best * _ACK_GRID


def _cont_held(bins: np.ndarray, clear: np.ndarray, live: np.ndarray,
               shift: int = 0) -> np.ndarray:
    """One flag per lattice offset where all eight continue symbols stand.

    Every symbol must be live and its pair at least :data:`_CLEAR_DB` clear, and
    the lead must be the fixed opening pair exactly. A peer whose carriers sit
    between our bins rounds that lead to the wrong pair and is read on its own
    grid instead, which is a measurement of the link and not a tolerance here
    [see :meth:`VaraStationHandshake._note_peer_offset`].
    """
    n = max(len(bins) - _CONT_SPAN, 0)
    idx = np.arange(n)[:, None] + _CONT_OFF
    pair = np.sort(bins[idx][:, :, :2], axis=2)
    want = _ACK_PRE[0] + shift
    both = live[idx] & (clear[idx][:, :, 1] >= _CLEAR_DB)
    return both.all(1) & (pair[:, 0] == want).all(1)


def _cont_plateau(x: np.ndarray, shift: int = 0, track: tuple | None = None,
                  band: tuple[int, int] | None = None,
                  bin_offset: float = 0.0) -> int:
    """Width of the widest run of offsets :func:`_cont_held` holds over."""
    x = np.asarray(x, dtype=np.float64)
    bins, clear, _ = (_top3_track(x, band=band, bin_offset=bin_offset)
                      if track is None else track)
    return _widest(_cont_held(bins, clear, _control_live(x, track), shift))[1]


def _ack_lock(x: np.ndarray, shift: int = 0) -> int | None:
    """Sample at which a connected-ack's first symbol begins in ``x``, or None.

    :func:`_ack_plateau` answers whether the preamble stands and how widely;
    reading the seven state symbols behind it needs where as well. The lattice
    indexes preamble symbol 1 [see ``_ACK_MATCH``], so the burst opens one symbol
    and one analysis-window offset ahead of the alignment that held — and the
    plateau's midpoint is the alignment furthest from either edge of it.

    A burst with less than a symbol of audio in front of it has nowhere to be
    located from and returns None: pass the samples before key-up as well.
    """
    x = np.asarray(x, dtype=np.float64)
    bins, clear, _ = _top3_track(x)
    start, wide = _widest(_ack_held(bins, clear, _live_track(x), shift))
    if wide < _ACK_PLATEAU:
        return None
    a = (start + wide // 2) * _ACK_GRID - (MK.HOP + MK._WOFF)
    return a if a >= 0 else None


def _answers(m, c):
    """Do ``m`` confirmed tones of ``c`` comparable ones say the gateway answered?

    Either route on its own: thirteen tones keyed to the callsign we dialled, or a
    comparable set of at least :data:`_RESP_MIN_HEARD` with nothing in it wrong.
    Scalars or arrays; one definition, because the search that ranks hypotheses and
    the two call sites that judge the winner have to mean the same thing by it. They
    did not, and a clean sweep the rule would have taken was being beaten to the one
    slot per pass by an alignment scoring higher and accepting nothing.
    """
    return (m >= _RESP_MIN_TONES) | ((c >= _RESP_MIN_HEARD) & (m == c))


def _best_fit(heard: np.ndarray, comparable: np.ndarray, tones: np.ndarray,
              npre: int) -> tuple[int, int, int, int]:
    """``(row, shift, confirmed, comparable)`` of the hypothesis that fits best.

    A hypothesis is an alignment — one row of ``heard``, holding the tones that
    alignment reads and masked by the symbols the receiver actually delivered —
    together with a tone shift from :data:`_RESP_SHIFTS`, which is what a peer
    tuned off frequency does to all of them at once.

    Ranked by :func:`_answers` first, then most tones confirmed, then fewest left
    unconfirmed, across alignments and shifts alike: an answer that arrived late
    and one that arrived off frequency are the same kind of hypothesis and are
    chosen between on the same evidence.

    The preamble is carried but not scored, because for the connect-response it is
    precisely the part that goes missing when the answer overlaps our own
    transmission.
    """
    hd, ok, want = heard[:, npre:], comparable[:, npre:], tones[npre:]
    c = ok.sum(1)
    best = (0, 0, -1, 0)
    for shift in _RESP_SHIFTS:
        m = ((hd == want + shift) & ok).sum(1)
        r = int(np.lexsort((c - m, -m, ~_answers(m, c)))[0])
        rank = (bool(_answers(m[r], c[r])), int(m[r]), int(m[r] - c[r]))
        if rank > (bool(_answers(best[2], best[3])), best[2], best[2] - best[3]):
            best = (r, shift, int(m[r]), int(c[r]))
    return best


def _payload_fit(x: np.ndarray, kind: VF.BurstKind, tones: np.ndarray,
                 track: tuple | None = None,
                 band: tuple[int, int] | None = None) -> tuple[np.ndarray, int]:
    """:func:`_payload_alignment` and the sample offset into ``x`` it put the
    burst's first symbol at.

    The offset is negative where the fit runs off the front of ``x`` and past
    ``len(x)`` where it runs off the back — both are ordinary, for the reason the
    tones themselves may be incomparable — so a caller wanting the audio held past
    the burst subtracts ``offset + _span(kind)`` and accepts either sign  [see
    :meth:`VaraStationHandshake._peer_responder_release`].
    """
    if isinstance(track, ControlView):
        return track.payload_fit(tones, len(kind.preamble))
    bins, clear, _ = _top3_track(x, band=band) if track is None else track
    return _array_payload_fit(bins[:, 0], clear[:, 0], tones, _RESP_SHIFTS,
                              len(kind.preamble), len(x), len(tones), MK.HOP,
                              MK._WOFF, MK.STRIDE, _ACK_GRID, _CLEAR_DB,
                              _RESP_MIN_TONES, _RESP_MIN_HEARD)


def _payload_alignment(x: np.ndarray, kind: VF.BurstKind, tones: np.ndarray,
                       track: tuple | None = None,
                       band: tuple[int, int] | None = None) -> np.ndarray:
    """The tones ``x`` carries at the alignment that best fits ``tones``, read back
    at zero frequency offset whatever offset they arrived on.

    One entry per symbol of the burst, ``-1`` where that symbol's analysis window
    falls outside the audio, or read a tone that never stood :data:`_CLEAR_DB`
    clear of the band — so a caller reads ``heard == tones`` for the tones
    confirmed and ``heard >= 0`` for the tones that were comparable at all.

    A hypothesis is a single number: the virtual burst start ``s``, with symbol *k*
    read at ``s + k*HOP``. ``s`` is allowed to be negative, because the piece the
    segmenter hands us may be the tail of a burst whose head it already cut away —
    or, when the peer starts answering before we have finished transmitting, of a
    burst whose head our own receiver was muted through. A symbol outside the audio
    is not comparable rather than wrong, which is what lets those two cases be
    scored at all.

    ``track`` is a :func:`_top3_track` already taken of ``x``. Several of these
    frames may be looked for in one piece of audio and the transform is the whole
    cost of doing it  [see :meth:`VaraStationHandshake._stream_answer`].
    """
    return _payload_fit(x, kind, tones, track, band)[0]


# Map burst symbol-count -> BurstKind (counts are distinct: 41/23/16/32/17)
# [spec 04 §4.2.2, spec 05 §5.3.3, §5.6]. The connected-ack is deliberately absent:
# it is not a member of this family and is recognised by :func:`_ack_plateau`.
# The 16-symbol disconnect-final shares SESSION_CONFIRM's count; on_rx_tones
# separates them by what the tones say, in the one state both can arrive in.
_NSYM = {len(k.preamble) + k.n_payload: k
         for k in (VF.CR, VF.CONNECT_RESPONSE, VF.SESSION_CONFIRM,
                   VF.SESSION_KEEPALIVE_A, VF.SESSION_TURN_RELEASE)}
# The two keepalives share a symbol count; _NSYM resolves to A and the recognizer
# falls through to B  [spec 05 §5.3.3].
#
# The three handshake pairs keep one another's counts exactly — every request is
# 41 and every response 23 — so a symbol count cannot separate them on its own;
# they differ in the generator state behind the preamble, and at BW500 in the
# alphabet. The session bandwidth supplies what the count cannot, and
# :func:`_kind_for` is where the two meet. The session frames are the SAME kinds
# at every bandwidth — one descriptor read over that bandwidth's alphabet
# [vara_frames, for_bw] — so the tables carry them unchanged and only the
# handshake pair is swapped out. They hold the CANONICAL kinds so the ``is``
# comparisons on_rx_tones runs against what it received go on holding.
_NSYM_BW = {bw: {**_NSYM, **{len(k.preamble) + k.n_payload: k
                             for k in pair.values()}}
            for bw, pair in VF.HANDSHAKE_BY_BW.items()}


#: Every kind a symbol count can stand for, for the reader that names a bracket
#: by recognising it rather than by dividing its length  [see on_rx_audio]. The
#: counts collide — the two keepalives share 32, the confirm and the
#: disconnect-final share 16 — and the callsign is what separates them.
_CANDIDATES = {}
for _k in (VF.CR, VF.CONNECT_RESPONSE, *_CONFIRM_START,
           VF.SESSION_DISCONNECT_FINAL, VF.SESSION_KEEPALIVE_A,
           VF.SESSION_KEEPALIVE_B, VF.SESSION_TURN_RELEASE,
           VF.SESSION_TURN_RELEASE_RESPONDER):
    _CANDIDATES.setdefault(len(_k.preamble) + _k.n_payload, []).append(_k)
_CANDIDATES_BW = {
    bw: {n: [pair.get(k, k) for k in ks] for n, ks in _CANDIDATES.items()}
    for bw, pair in VF.HANDSHAKE_BY_BW.items()}
for _bw, _cands in _CANDIDATES_BW.items():
    _cands[32].append(VF.connect_request_retry(_bw))


#: The BW2300 requests a station listening at BW2750 answers  [spec 04 §4.2.2].
_NARROW_REQUESTS = (VF.connect_request("2300"), VF.connect_request_retry("2300"))
_CANDIDATES_LISTEN_2750 = {n: ks + [k for k in _NARROW_REQUESTS
                                    if len(k.preamble) + k.n_payload == n]
                           for n, ks in _CANDIDATES_BW["2750"].items()}


def _candidates_for(bw: str, listening: bool = False) -> dict:
    """The symbol counts this bandwidth can carry, and what each can stand for."""
    if listening and bw == "2750":
        return _CANDIDATES_LISTEN_2750
    return _CANDIDATES_BW.get(bw, _CANDIDATES)


def _padded(x: np.ndarray, n_sym: int) -> np.ndarray:
    """``x``, zero-extended to hold ``n_sym`` symbols if it is short of them."""
    need = (n_sym - 1) * MK.HOP + MK.STRIDE
    return x if len(x) >= need else np.concatenate([x, np.zeros(need - len(x))])


def _kind_for(n_sym: int, bw: str) -> VF.BurstKind | None:
    """The handshake burst a station running at BW keys with N_SYM symbols."""
    return _NSYM_BW.get(bw, _NSYM).get(n_sym)

CALLER_UNKNOWN = "UNKNOWN"      # mfsk_only responder: no link-setup ever arrives

# Which of the two continue-class frames answers an INTERMEDIATE over
# [see :meth:`VaraStationHandshake._tx_over_response`]. Both continue a delivery
# against a VARA HF station and neither ever ends one, so what separates them is where they
# came from — and that is why the setting exists rather than a constant.
#
# GENERATED is built per callsign from the solved lattice, so it is correct for a
# station nobody has recorded, and it is the only continue-class answer that has
# drawn a further over out of a real gateway: three overs at two gateways,
# KB3AC-10 twice on 2026-08-31 and VE3KPG on 2026-09-03. BURST is the 8-symbol
# two-tone continue, drawn now from the called station's own answer stream
# [vara_frames, over_continue]; keyed as one link's copy it had one VARA HF
# station and no gateway, 0 of 2 on the air.
#
# This air evidence originally selected GENERATED for a session's first
# delivery at BW2300; it remains explicitly selectable. A gateway keys its next over 0.15-0.25 s
# after the generated frame's last symbol — K0SI, KE8LVA and VE3KPG, off their
# own tapes — so it waits the frame out, reads it and answers it; the copied
# burst, keyed at VE3KPG on the same channel six minutes earlier at the same
# +0.16 s, read back 8 of 8 at an independent receiver and drew the idle cadence.
#
# AFTER A HANDOVER THE ANSWER IS ITS OWN SETTING  [see
# VaraStationHandshake._tx_over_response]. The first over a gateway keys after
# taking the turn back drew the idle cadence from the generated frame five times
# at three gateways on 2026-09-06, the idle keyed at our last symbol, where the
# next over comes 0.15-0.25 s after it before a handover. Recorded clean, the
# phase is measurable: a VARA HF responder waits the 1.366 s frame out during its
# first delivery and re-keys 1.37-1.43 s after its own unkey once it is sending
# again, before the frame has ended, eight runs of eight. So the frame that
# answers there has to end early, and two do. BURST ends at +0.5 s and
# carried six consecutive post-handover overs, 732 bytes
# byte-exact, in every fetch of 2026-09-03/04 — but it is the copied constant
# VE3KPG refused. SHORT is the 32-symbol frame's 16-symbol sibling on the same
# lattice (SEED_OFF 61, the callsign-keyed family every gateway reads), off this
# station's own tape at NS0A; it ends at about +0.85 s and carried the same six
# overs byte-exact on 2026-09-07. It is the default because the one thing the
# air has said about content favours the lattice family; no gateway has been
# keyed either frame after a handover.
#
# AT BW500 THE SAME LENGTH DECIDES THE OTHER WAY, and the default follows the
# bandwidth. A BW500 sender re-keys 0.520-0.556 s after its own unkey on every
# intermediate over, so the generated frame's last sample would land 0.9 s
# inside the sender's next transmission; the 8-symbol burst clears the re-key
# by 0.073-0.104 s, and it is what a 65-byte delivery completed behind, 65 of
# 65 byte-exact with the reply drawn  [spec 05 §5.5].
OVER_CONTINUE_GENERATED = "generated"
OVER_CONTINUE_BURST = "burst"
OVER_CONTINUE_SHORT = "short"
OVER_CONTINUE_ANSWERS = (OVER_CONTINUE_GENERATED, OVER_CONTINUE_BURST,
                         OVER_CONTINUE_SHORT)
#: What the log calls each of them, so the operator reads the frame and not the
#: setting  [see VaraStationHandshake._tx_continue_answer].
OVER_CONTINUE_NAMED = {
    OVER_CONTINUE_GENERATED: "generated 32-symbol session-over-response",
    OVER_CONTINUE_BURST: "generated 8-symbol continue burst",
    OVER_CONTINUE_SHORT: "generated 16-symbol session-over-response-short",
}
#: What answers an intermediate over once the turn has been ours and gone back,
#: when nobody picked one.
OVER_CONTINUE_AFTER_DEFAULT = OVER_CONTINUE_SHORT


#: Initial continuation choices have separate bandwidth evidence. BW500's
#: 0.52-0.56 s repeat window needs the 0.341 s 8-symbol burst. At BW2750 the
#: copied tail worked for a prior W1AW/267-byte greeting, but the exact
#: KC9GHZ/225-byte greeting required idle/re-ACK recovery on both full frames.
#: Its generated 16-symbol answer advances those frames immediately and takes
#: half the generated 32-symbol frame's duration; this changes the measured
#: greeting latency, not the diagnosis of live outbound silence.
#: At BW2300 the exact greeting also advances directly with generated16; with
#: generated32 its late re-ACK overlapped the peer's next DATA on the host clocks
#: and only 136 of 225 greeting bytes reached the caller. Explicit generated32
#: retains the prior real-gateway initial-delivery option.
def over_continue_default(bw: str) -> str:
    """The initial continuation answer unless the caller explicitly selects one."""
    if bw in ("2300", "2750"):
        return OVER_CONTINUE_SHORT
    return OVER_CONTINUE_BURST if bw == "500" else OVER_CONTINUE_GENERATED


class VaraIO:
    """Sink the handshake drives; the modem implements it over PHY + host API."""
    # The live transport's tx suppression, made readable. `AudioVaraIO` decides at
    # key-up whether the transmitter came up (`_refused`) and stops calling on a
    # rig whose unkey never confirmed (`rig.retired`); its `tx()` plays nothing
    # while either stands, and `tx()` itself returns None either way. These class
    # defaults say the rest: a transport without a rig transmits everything.
    rig = None
    _refused = False

    # A keyed region is open on the channel right now, so anything the idle
    # cadence keys lands on top of it. False on a transport that cannot tell.
    receiving = False
    cq_sink = None

    @property
    def kiss_receiving(self):
        return self.receiving

    def key(self, on: bool) -> None: ...             # PTT ON/OFF around a burst
    def tx(self, samples: np.ndarray) -> None: ...   # transmit one burst of audio
    def pending(self) -> None: ...                   # host PENDING notification
    def channel_activity(self, busy: bool) -> None: ...  # receive detector state
    def connected(self, caller: str, called: str, bw: str) -> None: ...
    def log(self, msg: str) -> None: ...

    def snr(self, sn: float) -> None: ...

    def bitrate(self, level: int, bps: int, tx: bool) -> None: ...

    def warning(self, message: str) -> None:
        self.log(f"warning: {message}")

    def compression_error(self, message: str) -> None:
        """One warning per damaged receive direction; host adapters route to TCP."""
        self.log(message)

    def admit_kiss(self, modem):
        from ..tx.ui import KissTxDisposition
        if self.rig is not None:
            if self.rig.retired:
                return KissTxDisposition.REFUSED_BEFORE_KEY
            if self.rig.keyed:
                return KissTxDisposition.CONTENDED
        return None

    def kiss_tx_result(self):
        from ..tx.ui import KissTxDisposition
        if self.tx_went_out():
            return KissTxDisposition.SENT
        return (KissTxDisposition.REFUSED_BEFORE_KEY if self._refused
                else KissTxDisposition.PARTIAL)

    def tx_went_out(self) -> bool:
        """Whether the burst just handed to :meth:`tx` reached the transmitter.

        Read it inside the keyed region it belongs to — after ``tx()``, before
        ``key(False)`` — because ``_refused`` is decided afresh at every key-up
        and an unkey that fails can retire the rig only after the burst played."""
        return not self._refused and not (self.rig is not None and self.rig.retired)

    def tx_playback_end(self) -> float | None:
        """Monotonic last-sample time of the latest TX, if the transport knows.

        This excludes drain/unkey return overhead. None leaves the station's
        pre-playback timestamp plus rendered duration as the fallback.
        """
        return None

    def data(self, payload: bytes) -> None:
        """Payload decoded off a peer's DATA over -> the host's data port.

        The default reports rather than discards: a transport that never
        implemented this would otherwise drop received mail without a trace,
        and silence is indistinguishable from a gateway that sent nothing."""
        self.log(f"[unrouted] {len(payload)} decoded payload bytes: no data sink")


class _IndexAlignment(tuple):
    def __new__(cls, level, hits, of, mag, sample_start=None):
        value = super().__new__(cls, (level, hits, of, mag))
        value.sample_start = sample_start
        return value


class VaraStationHandshake:
    """Transport-agnostic VARA connect-handshake driver (one station)."""

    def __init__(self, mycalls: Sequence[str], io: VaraIO,
                 bw: str = "2300", mfsk_only: bool = False,
                 panel: Sequence[str] = (),
                 over_continue: str | None = None,
                 over_continue_after: str | None = None,
                 max_link_setups: int = _LINKSETUP_MAX_TX,
                 cr_retry_form: str = "full",
                 allow_data_retries: bool = True,
                 probe_intermediate_query: bool = True,
                 tx_level: int | None = None,
                 high_speed: bool = False,
                 compression: str = "OFF", payload_limit: int = 65536,
                 chat: bool = False, low_confirm: bool = False,
                 answer_cipher_modes: str = "none", regulatory: str = ""):
        if tx_level is not None and (bw != "2750" or type(tx_level) is not int
                                     or tx_level not in (1, 2, 3, 4)):
            raise ValueError("tx_level requires BW2750 and host level 1, 2, 3 or 4")
        # The station keys and reads under the bank it was built under, whoever calls it.
        self.bank = banks.current()
        # The host's level number is one above the wideband index record.
        # An explicit choice fixes DATA geometry; link setup follows the peer's
        # offer independently.
        self._tune_epoch = self._decoder_epoch = 0
        self._input_clock = self._capture_start = 0
        self._decode_context = None
        self._route_frontiers = {}
        self.receive_context = None
        self._pending_receive = None
        self._admission_decisions = {}
        self._admission_ceiling = False
        self.tx_level = tx_level
        self._tx_level = 99 + tx_level if tx_level is not None else _phy.base_level(bw)
        if not isinstance(max_link_setups, int) or max_link_setups < 1:
            raise ValueError("max_link_setups must be a positive integer")
        self.max_link_setups = max_link_setups
        #: Retained for API compatibility. Missing feedback never licenses
        #: DATA retransmission; a decoded NAK does, independently of this flag.
        self.allow_data_retries = allow_data_retries
        #: Bounded intermediate-answer recovery; False is retained for
        #: diagnostic callers that deliberately disable solicitation.
        self.probe_intermediate_query = probe_intermediate_query
        self._pending_answer_at = None
        self._over_keyed_at = None
        self._intermediate_query_attempted = False
        self._intermediate_query_attempts = 0
        self._intermediate_query_for = None
        self._intermediate_query_at = 0.0
        self._intermediate_query_samples = 0
        self._matched_intermediate_answer = None
        self._matched_data_nak = None
        self._continue_frame: tuple | None = None
        self._data_nak_wait_samples = 0
        self._unkeyed_at = 0.0
        self._heard = 0
        #: Seconds past a healthy host's delivery lag that the newest streamed
        #: audio, and the audio in hand now, had waited  [see _fresh_age].
        self._stream_backlog = self._backlog = 0.0
        self._ack_from = 0              # ``_heard`` when our last link-setup went out
        #: Which request goes out on a re-key: "full" is our 41-symbol one,
        #: "rekey32" the 32-symbol form a VARA HF caller re-keys  [VF.connect_request_retry].
        self.cr_retry_form = cr_retry_form
        #: Confirm a weak link-setup's ask of 1-3 with confirm frames 0-2
        #: rather than the canonical frame 3  [see _tx_session_confirm].
        self.low_confirm = low_confirm
        self.chat = chat
        self.compression = COMP.validate_mode(compression)
        self._rx_compression = COMP.ReceiveCompression()
        self._rx_window = RW.ReceiveWindow()
        self._compression_negotiated = False
        if answer_cipher_modes not in CIPHER.ANSWER_MODES:
            raise ValueError(f"answer_cipher_modes must be one of {', '.join(CIPHER.ANSWER_MODES)}")
        self._answered_cipher_modes = CIPHER.ANSWER_MODES[answer_cipher_modes]
        self.regulatory = regulatory
        self._cipher_mode, self._cipher, self._cipher_level = 0, None, 4
        self._preconnect_writes: list[bytes] = []
        from .ledger import PayloadLedger
        self.payload_ledger = PayloadLedger(payload_limit)
        self.mycalls = [c.upper() for c in mycalls]
        self.io = io
        self.cq_detector = None
        self.bw = bw
        self._scan_band: tuple[int, int] | None = None
        self._listened_at: tuple | None = None   # [see _narrow_to]
        self.mfsk_only = mfsk_only
        #: Which continue-class frame answers an intermediate over of the peer's
        #: first delivery; None takes the bandwidth's own  [see
        #: OVER_CONTINUE_ANSWERS, _tx_over_response].
        self.over_continue = over_continue or over_continue_default(bw)
        #: The same, once the turn has been ours and gone back
        #: [see OVER_CONTINUE_AFTER_DEFAULT].
        self.over_continue_after = over_continue_after or OVER_CONTINUE_AFTER_DEFAULT
        # Every station this end could put a name to. It is the published gateway
        # panel where a driver has one, and what it is for is the answer that
        # arrives from somebody we did not dial: an empty panel leaves such a burst
        # reported by its tones alone  [see _unattributed_answer].
        self.panel = [c.upper() for c in panel]
        #: Offers found by the payload-only search, in arrival order.
        self.answers: list[PeerAnswer] = []
        #: Compatibility with older drivers. An offer now sends setup directly;
        #: it never asks the driver to send another connect request.
        self.answer_retry = False
        #: Connect-responses heard that name nobody, in the order they arrived.
        #: Read by whatever reports the attempt; nothing in this class acts on it.
        self.unattributed: list[UnattributedAnswer] = []
        self.state = VaraState.DISCONNECTED
        self.role: str | None = None
        self.step: str | None = None
        self.caller = ""            # our own call (initiator) / learned (responder)
        self.called = ""            # the gateway/destination call
        self._linksetup_tx = 0
        self._setup_level = 4
        self._setup_nacked = False  # the peer NAKed a link-setup of this exchange
        self._setup_ask = 4         # the level our link-setup asked the greeting at
        self._request_db = None     # the last connect-request on the tone measure
        self._offer_level = 4       # the setup level our connect-response offers
        self._setup_read = 4        # ... and the lowest a failed link-setup is NAKed at
        # Restarts spent  [see _CONNECT_MAX_RESTARTS]. Not cleared by `originate`,
        # which is also how the CR train re-keys.
        self._cr_restarts = 0
# Bodies of the last DATA over delivered to the host, in emission order. A
        # gateway that missed our per-over response repeats the over; the repeat is
        # answered again but must not reach the host twice. Equality of the WHOLE
        # over is the duplicate test [ours — INFERRED, no retransmission has been
        # captured off air yet]: distinct overs differ at least in the per-frame
        # field of their last body, observed stepping across one real session's
        # overs. Per over rather than per body, because a BW500 over carries two
        # blocks about as often as one and a repeat of it repeats both — tested
        # against a first block that does not equal the second.
        # Bodies of the DATA overs we have keyed SINCE THE PEER LAST TRANSMITTED.
        # A DATA over names nobody, so this is the only thing that tells our own
        # transmission returning through the rig's monitor from a burst the peer
        # sent: the ninety bytes are ours and we have them. What the link-setup's
        # callsign does for the connect phase [see _peer_data_over], this does for
        # the data phase.
        #
        # The window is what keeps it from refusing real traffic. A body is not
        # ours by nature — it is ours by having just been keyed. Short payloads
        # frame identically in both directions, because arq.phy.vara_body's whole
        # trailer (0x14, the CALLER callsign's CRC-16 high byte, zeros) is the
        # caller's from either end: a gateway echoing `FQ\r` back at us produces
        # byte-for-byte the body we sent, and a set that never emptied refused it
        # for the rest of the session. Bounding it to the last thing we said
        # leaves the filter exactly where the echo it catches can be — our own
        # transmission comes back through the monitor before the peer's next
        # burst, never after it — and lets the byte pattern be reused afterwards.
        self._keyed_bodies: set[bytes] = set()
        # Transmit turn and the queue behind it. A connect starts with the turn at
        # the peer: the gateway speaks first in every session held.
        self._turn = _TURN_PEER
        self._tx_recovery_levels: list[int] = []
        self._tx_recovering = False
        self._txq: list[bytes] = []
        self._tx_pending: tuple[bytes, int, int] | None = None  # body, over, level
        self._tx_retries = 0
        self._reset_final_ack_recovery()
        self._over = 0              # position in the session's preamble stream
        self._query_retry_phase = 0
        self._delivery_keyed = 0    # overs keyed in this delivery, retries too
        self._full_keyed = 0        # full overs keyed in the delivery going out
        self._singles = 0           # overs delivered in a row at the top level
        #                             [see _pair]
        self.high_speed = high_speed
        self._link_high_speed = False
        self.peer_high_speed = None  # A decoded caller marker, not our own flag.
        self._heard_db: float | None = None   # the connect-response, tone measure
        self._rx_read: tuple[int, float | None] = (4, None)   # host level, quality
        #                             of the peer's last over read
        self._expect_level = 4      # the level we asked the peer's next over at
        self._lv_restart()
        self._lv_due, self._lv_armed = _EXPECT_FIRST, False
        self._lv_quiet: int | None = None   # audio read empty since the last fall
        self._lv_next = 0.0         # the clock the next cadence decode may start at
        self._lv_owed = False       # the peer's next over is due at _expect_level
        self._confirm_start = 4     # the level our confirm started the callee at
        self._confirm_at = 0.0
        self._lv_prompt = False     # ... keyed within the lead of our last sample
        self._level_read: _phy.LevelRead | None = None
        self._rx_resend: tuple[int, tuple[bool, ...], int | None] | None = None
        # (climb run, last over's level), started at 4: every observed link began its
        # data there, so a link put straight at a level falls as if it climbed to it.
        self._rx_climb: tuple[int, int | None] = (0, 4)
        self._rx_hold: tuple[int, int | None] | None = None
        self._peer_steep: bool | None = None
        self._rx_retry_rates: set[int] = set()
        self._delivery_read = False   # an over of the peer's current delivery was read
        self._rx_failed = False     # the peer's last over was not read
        # The high speed capable session's lead stream  [see _over_lead]; None on a
        # speed limited link, whose L4 preamble keeps the over-numbered stream
        # the pinned captures hold.
        self._lead: VB6Rnd | None = None
        self._tx_requested: int | None = None
        self._tx_resend: tuple[int, tuple[bool, ...], int | None] | None = None
        self._tx_climb = (0, 4)
        self._rec500 = _phy.base_level(bw)   # the record the link is held at
        self._close_low = 4         # the lowest host level a close of the peer's named
        self._expect_500 = 0        # the host level the peer's next over is due at
        self._peer_turn_proven = False  # [see _stream_connect_ask_read]
        self._expect_tried: dict[int, int] = {}
        self._peer_run_500 = 0      # the peer's singles in a row at one level
        self._peer_paired_500 = False
        self._pair_loss_500 = False
        self._next_500 = 4          # ... as we have asked for it
        self._resend_decoded = None
        self._reset_shared_front()
        self._em_buf = self._em_env = self._em_hist = np.zeros(0)  # [see _over_heard]
        self._em_wide, self._em_fine = _LastAbove(), _LastAbove()  # [see _band_quiet_s]
        self._em_recent, self._em_sorted = deque(), []
        self._em_quiet = (None, None)
        self._em_lit_at: int | None = None  # [see _release_answer_heard]
        self._fall_woken = None             # [see _wake_at_band_fall]
        self._tx_pair: tuple | None = None   # (pending, first body) of a pair
        self._asked = 0             # turn-requests keyed since the last grant
        self._receive_ack_recovery = None  # None, 'ack', or 'request'; BW500 CHAT
        self._hand_back_due = False   # our idle answered its last over  [see _peer_idle_hand_back]
        self._ack_answered: tuple | None = None   # (progress, time) of our f20 answering the ack  [see _ack_again]
        self._tail_due: int | None = None   # stream count by which a named burst's tail is in  [see _chat_tail_due]
        self._release_answer_due = False  # [see _release_answer_owed]
        self._close_owed_at: float | None = None  # [see disconnect]
        self._peer_quit_at: float | None = None   # [see _QUIT_CLOSE_WAIT_S]
        self.quit_answered = False  # our own FQ was acknowledged, and we closed on it
        self._answer_held_from: int | None = None  # [see _answer_early]
        self._handed_high = False   # our last handover was the 11-symbol idle answer
        self._ask_owed = False      # a send() that arrived mid-burst, still to ask
        self._query_ask_until = None
        self._ask_not_before = 0.0
        self._quiet_peer_ask_at: float | None = None
        self._into_our_turn = 0     # DATA overs keyed into our turn since the last
        #                             one the peer answered  [see _TURN_YIELD_AFTER]
        self._released = False      # our release is on the air and the peer has
        #                             spent nothing of what it was handed
        self._release_owed = False  # the transport declined that handover
        self._release_traffic = False   # ... and it was granting announced traffic
        self._release_idle = False      # ... or handing back an empty turn
        self._handed_over = False   # the turn has been ours and gone back, and
        #                             `over_continue_after` answers from here
        #                             [see _tx_over_response]
        self._polled = False        # the peer polled since our last tick  [see _took_poll]
        self._peer_poll_at: float | None = None   # when it last did  [see _peer_poll_due]
        self._poll_at: float | None = None   # our next idle poll  [see _hold_idle]
        self._confirm_acks: int | None = None   # [see _took_confirm_ack]
        self._idle_polls = 0
        # Idle-cadence bursts keyed since the session last moved forward
        # [see _MAX_WITHOUT_PROGRESS]. Named for progress rather than for traffic
        # because the difference is the bug: everything this end keys is traffic,
        # and a clock our own transmitter winds keeps a dead link up by definition.
        self._since_progress = 0
        # Raised only across the delivery inside _answer_data_over, where the mail
        # client re-enters through send(). One burst answers one over, and while
        # this is up send() queues and keys nothing.
        self._answering = False
        # Raised by the first call to on_rx_stream and never lowered: a transport
        # that feeds the raw receive stream hands the connect-response to that
        # search, and on_rx_audio stops accepting one from a bracket. Both routes
        # see the same burst — the stream within a pass of its last symbol, the
        # bracket up to SEG_MAX_S later, when the energy gate finally closes — and
        # nothing downstream can tell a second detection of one answer from a
        # gateway genuinely repeating itself: a real repeat comes 2.4 s apart
        # (NS0A) and a bracket can lag by more, so no guard window separates them.
        # Measured on the 2026-07-26 recording: brackets alone send 2 link-setups,
        # the stream alone sends 2, both together send 3 — one wasted 4.4 s
        # transmission out of a budget of _LINKSETUP_MAX_TX.
        self._stream_owns_response = False
        self._stream_link_setup_at = None
        self._stream_owns_connect_ask = False
        self._stream_owns_connect_request = False
        self._stream_owns_turn_request = False
        self._reset_connect_ask_search()
        self._reset_connect_request_search()
        # Carriers the peer's connect-response arrived off frequency by, which is
        # how far off frequency its connected-ack will arrive too. Measured, not
        # searched, and that distinction is the whole of why the ack is allowed to
        # use it: a shift the ack looked for on its own would be six bins of fixed
        # preamble against a whole band (see on_rx_stream, where a PACTOR-1 exchange
        # holds that preamble for 51 alignments one carrier low), while a shift the
        # response established came with thirteen or more tones keyed to the callsign
        # we dialled. Cleared by :meth:`originate`, so it lives for one attempt.
        self._peer_shift = 0
        # Said once a session, the first time a burst needed its tail to be read
        # [see :meth:`_peer_burst_match`].
        self._burst_match_said = False
        self._soft_pairs_said = False
        # ...and the fraction of a carrier under it, which is the rest of the same
        # measurement and is what every two-tone reader here is scored on
        # [see :meth:`_note_peer_offset`]. Cleared by :meth:`originate` too.
        self._peer_offset: float | None = None
        self._peer_offset_said = 0.0
        # The same hand-off for the data phase, and raised the same way: by the
        # over search actually running, never by a promise that it will. A
        # transport that feeds the stream through the connect and then stops —
        # which is exactly what `mail_session` used to do — leaves this False and
        # keeps the bracket route it is still relying on.
        self._stream_owns_over = False
        # ...and for the short frames of the data phase, which the stream owns on
        # the wide bandwidths only  [see _stream_answer].
        self._stream_owns_answer = False
        self._stream_owns_responder_control = False
        self._short_nak_keying = None  # (over id, delivery keying) already NAKed
        self._short_nak_unkeyed_at = 0.0
        self._awaiting_caller_confirm = False
        self._initial_answer_turn = False
        self._setup_answer_for = None
        # (progress, time) of our connected-ack, until the caller is heard behind it.
        self._acked_at: tuple[int, float] | None = None
        self._ack_turn_ask_at = 0.0
        self._ack_turn_asked = False
        self._chat_opening: int | None = None    # progress at a CHAT ack, until a turn is taken
        self._chat_profile = False
        self._close_asked_at: float | None = None
        self._close_asks = 0
        self._close_answer_by: float | None = None   # the last budgeted close ask's  [see disconnect]
        self._nak_unkeyed_at: float | None = None
        self._over_answer: tuple | None = None
        self._continue_step = 0         # the step frame our last continue carried
        self._poll_answer_by = 0.0
        self._last_tx_level = 4
        self._nak_unheard = False
        self._released_form: str | None = None
        self._progress_at = 0.0
        self._greeting_at = None
        self._setup_greeting_at = None
        self._setup_grant_pending = False
        self._recovery_naks = 0
        self._rx_silence_tries = 0
        self._recovery_wait_shown = None
        self._answer_query_at: float | None = None
        self._answer_queries = 0
        self._hops = _RX2300.HopBands(_OVER_CARRY + 2 * _STREAM_BLOCK)
        self._speculated: deque = deque(maxlen=16)
        self._reset_over_search()
        # And the same again for the short frames in the connected state that had
        # no stream route at all  [see _stream_grant, _stream_answer].
        self._reset_grant_search()
        self._reset_answer_search()
        # Audio held past the peer's answer to our turn — its release or its
        # drained frame — when it was last named, in seconds  [see _peer_drained,
        # _peer_responder_release, _stream_grant, _took_responder_release].
        self._grant_held = 0.0
        # The same for its answer to an over of ours  [see _peer_over_answer].
        self._answer_held = 0.0
        # And for its NAK of one  [see _peer_responder_nak].
        self._nak_held = 0.0
        # And for its own idle cadence, with the frame of the two that was named
        # [see _peer_responder_idle]. The figure is what says the peer's listening
        # gap is still open, which is the only instant a re-acknowledgement is
        # worth keying into  [see _reack].
        self._idle_held = self._idle_age = 0.0
        self._idle_end = 0.0
        self._idle_kind = VF.SESSION_RESPONDER_IDLE
        # What the peer still owes us for the answer we keyed at its last over,
        # and where the ladder that asks again has got to  [see _OWED_OVER,
        # _reack]. Nothing here records an answer the peer took: an over that
        # decodes behind it, its release, or its control burst clear all of it.
        self._release_asks = 0
        self._answer_owed: str | None = None
        self._reacks = 0
        self._positive_reacks = 0
        # The continue-class frame that answer went out as, so the first rung
        # repeats it rather than guessing  [see OVER_CONTINUE_ANSWERS].
        self._reack_frame: str | None = None
        # A rung keyed into the peer's own turnaround since the last cadence tick.
        # The cadence is the backstop behind that and not a second ladder.
        self._keyed_on_peer_burst = False
        self._peer_hint: int | None = None
        self._peer_compressed = False
        self._holds_epoch = self._holds_any = 0
        self._hold_answered: object | None = None
        self._hold_window: object | None = None
        self._last_hold_window: object | None = None
        self._holds_asked_from: int | None = None
        self._holds_nak_sent = False
        self._holds_nak_double = self._holds_retry_double = False
        self._holds_nak_level = self._holds_retry_level = None
        self._holds_envelope = "inconclusive"
        # The unmasked field still selects the limited BW500 answer symbols.
        self._decoded_frame_end = self._frame_audio_at = self._rx_audio_at = None
        self._stream_backlog = self._backlog = 0.0
        self._query_start = None
        self._rx_key_sent = False
        self._rx_key_active = False
        self._rx_turn_changed = False
        self._receive_reports = []
        self._peer_over_state: tuple[int, int] | None = None
        self._read_streak = 0       # overs read in a row at the peer's level
        self._rx_recent = np.zeros(0)  # the last two seconds heard, for the ask
        # DATA transmissions of the peer's this session has read, repeats aside:
        # what the log calls the over a stall is at. One of them may carry two
        # overs  [see _peer_data_over].
        self._peer_over = 0
        # `_peer_over` when we handed the turn to a peer that said it has
        # traffic  [see _granted_over_unread].
        self._traffic_granted: int | None = None
        self._peer_heard_at = 0.0           # the peer's last named frame, progress or not
        self._peer_received_phase: int | None = None
        self._peer_answered: int | None = None
        self._peer_fresh = False
        self._peer_query_phase: int | None = None
        self._peer_delivery_open = False
        # A keyed handover or failed DATA owes a query reply, without
        # arming the ACK ladder or identifying an all-bad burst as the peer's.
        self._query_data_due = False
        self._handover_unheard = False
        # A NAK proves DATA unread even if it cannot key. A grant alone
        # does not: the peer may be idle, and we must still be able to ask.
        self._nak_data_due = False
        # An acknowledgement decided and not yet keyed, as (last, a release is
        # owed behind it), with the audio taken since  [see _answer_over]. A
        # station that is transmitting cannot hear us, and a VARA HF sender keys two
        # overs in one window once it has had a run of successes.
        self._held_answer: tuple[bool, bool] | None = None
        self._held_samples = 0
        self._held_at: float | None = None
        # Idle frames named while that answer was held. They do not make the
        # emission a gap to key into, but they do say what was inside it
        # [see _a_gap, _release_held_answer].
        self._held_idles = 0
        self._held_idle_at = 0
        self._idle_pair_seen = False
        self._held_idle_early = False
        self._idle_complete_exact = False
        # (age in s, input sample its last symbol ended on) of a frame the last
        # full-payload fit found only past the listening gap, the end None when
        # the gap had closed before it could search; and that end for the last
        # one logged as such.
        self._idle_missed = self._query_missed = None
        self._idle_end_at = 0
        self._stale_logged_end = -np.inf
        # This tick was asked for by the peer's poll rather than by our own
        # clock  [see _took_poll, idle_keepalive].
        self._answering_poll = False
        # A block of the peer's this station keyed across and never read. The peer
        # thinks the window was taken whole; asking for it again is the only thing
        # that gets it  [see _release_held_answer].
        self._owed_block = False
        # Ordered bodies of this receive window and the preceding one. A shared
        # prefix is held until the window ends or differs [see _deliver].
        # Overs identified and not decoded since the last one that was, and the
        # budget behind the NAKs answering them  [see _OVER_NAK_MAX].
        self._undecoded = 0
        # An over of the peer's would not decode and nothing is keyed into its
        # turnaround — its first, or one behind an over we acknowledged — and the
        # ask waits for the peer's idle  [see _undecoded_over,
        # _stream_recovery_cue].
        self._owed_recovery = False
        # Times this session has moved forward, for anything pacing itself on the
        # link from outside  [see _progressed].
        self.progress = 0
        # Idle-cadence bursts this end keyed, for the clock that drives the
        # cadence: an answer keyed into the peer's turnaround is the cadence's
        # burst keyed early, not one more on top of it  [see _took_poll].
        self.idle_keyed = 0
        # Answers keyed back at the PEER's idle cadence, counted apart from
        # `idle_keyed` because they must not restart the driver's keepalive clock
        # [see _answer_peer_idle, kestrel_connect.mail_session].
        self.idle_answers = 0
        self._reset_stream()

    def _progressed(self) -> None:
        """The session moved forward, by the one definition `_MAX_WITHOUT_PROGRESS`
        is written against: a payload delivered, an answer from the peer, or the
        link coming up. Never a burst of our own.

        The counter is public because the idle cadence is driven from outside this
        object and had no other way to tell the two apart. `mail_session` used to
        restart its ~10 s clock on any burst the segmenter bracketed, which on a
        live band is a clock that never comes due: replaying the 102 s after the
        2026-08-20 NAK hands the gate 42 brackets at a longest gap of 8.50 s, none
        of them anything this station could name. The cadence never ran, so
        `_since_progress` never rose, so the budget that closes a link nobody is
        answering on sat behind a branch nothing could reach.
        """
        self._setup_answer_for = None
        self._recovery_naks = 0
        self._rx_silence_tries = 0
        self._recovery_wait_shown = None
        self._since_progress = 0
        self._released = False
        self._ask_not_before = 0.0
        self._progress_at = time.monotonic()
        self.progress += 1

    def _recovery_report(self, state: str) -> None:
        """Operator evidence, independent of verbosity and RF control decisions."""
        peer = self.caller if self.role == 'responder' else self.called
        elapsed = max(0.0, time.monotonic() - self._progress_at)
        pending = self.payload_ledger.pending
        retry = self._rx_resend is not None
        candidates = self._read_levels() or (self._expect_level,)
        levels = ', '.join(map(str, candidates))
        noun = 'level' if len(candidates) == 1 else 'levels'
        waiting = (f'waiting for a valid retry at {noun} {levels} or a recognizable peer poll'
                   if retry else 'waiting for protocol progress from the peer')
        if state == 'requested':
            text = (f'Recovery: {peer}: retry request transmitted; {waiting}. '
                    'Receipt of the request is unknown.')
        elif state == 'received':
            text = (f'Recovery: {peer}: CRC-checked DATA received at level {self._rx_read[0]}; '
                    'receive retry ended.')
        elif state == 'queued':
            text = (f'Recovery: {peer}: {pending} outgoing bytes held while {waiting}; '
                    'requesting the transmit turn could acknowledge missing data.')
        else:
            prefix = 'Closing link locally' if state == 'closing' else 'Recovery'
            text = (f'{prefix}: {peer}: no protocol progress for {elapsed:.0f} s '
                    f'({self._since_progress}/{_MAX_WITHOUT_PROGRESS} idle checks); {waiting}. '
                    f'{self._recovery_naks} NAK(s) transmitted since last progress; '
                    f'{pending} outgoing bytes unacknowledged. '
                    'Undecoded activity does not establish whether the peer replied.')
        self.io.log(f'link-recovery {state}: {text}')

    def _retry_receive_on_silence(self) -> bool | None:
        """Solicit a lost retry without seizing its turn or acknowledging it.

        Only an established BW500 chat receive-retry transaction qualifies.
        The stream must have caught up and finished all pending candidates;
        channel activity and deferred answers take precedence. Use the existing
        missing-DATA NAK and rate history, with two extra requests at most.
        This is a local recovery policy, not a claim about a VARA HF timer.
        """
        if (self.state != VaraState.CONNECTED or not self.chat
                or self.bw != '500' or self.role != 'initiator'
                or self.turn != _TURN_PEER or self._rx_resend is None
                or self._nak_unkeyed_at is None or self._tx_pending is not None
                or self._rx_silence_tries >= _RX_SILENCE_RETRIES
                or self._reacks >= _REACK_MAX
                or not self._stream_owns_over or self._stream_stalled()
                or self._held_answer is not None or self._release_owed
                or self._expect_500 or self._lv_found or self._lv_await_end
                or (self._base_rx is not None and self._base_rx.pending)
                or getattr(self.io, 'receiving', False) or self._band_busy()
                or time.monotonic() - self._nak_unkeyed_at < _RX_SILENCE_WAIT_S
                or self._heard / MK.FS < _RX_SILENCE_WAIT_S):
            return None
        if not self._nak_owed_over(quiet_retry=True):
            return False
        self._rx_silence_tries += 1
        return True

    def _owe_nothing(self) -> None:
        """The peer took the answer we keyed, so the ladder behind it is spent
        and its state goes with it  [see _reack]."""
        self._answer_owed = None
        self._receive_ack_recovery = None
        self._release_asks = 0
        self._reacks = 0
        self._positive_reacks = 0
        self._reack_frame = None
        self._pair_loss_500 = False
        self._keyed_on_peer_burst = False
        self._owed_recovery = False

    def _first_over_owed(self) -> bool:
        """Is the peer's first DATA over still owed, with nothing of ours on the
        air that could come back as one?

        The one window an all-bad narrow burst can be claimed in. Such a burst
        names nothing, and everywhere else it is refused for that
        [see _peer_data_over_500]; here no DATA body has been keyed, none
        delivered, the turn is the peer's and the link is up, so the burst is
        the over this station could not read. The K5FIT greeting of 2026-09-11
        sat in this state for 78 s while nothing retained the debt.
        """
        return (self.role == "initiator" and self.state == VaraState.CONNECTED
                and self.turn == _TURN_PEER and self._peer_over == 0
                and not self._peer_delivery_open and not self._keyed_bodies)

    def _unread_over_follows_ack(self) -> bool:
        """Has the peer keyed an over behind one we acknowledged, while the
        ladder for that acknowledgement is still live?

        The other window an all-bad narrow burst is claimed in, and the window
        where no rung may go out. The over behind the acknowledgement says the
        peer took it; a continue-class frame keyed now is read as the
        acknowledgement of the burst we could not read. On BW500 on
        2026-09-11 a VARA HF sender took rung 3 for over #6 that way — `BUFFER
        162, 153` — and 18 bytes of its greeting never reached the host.
        """
        return (self.role == "initiator" and self.state == VaraState.CONNECTED
                and self.turn == _TURN_PEER and self._peer_delivery_open
                and self._answer_owed == _OWED_OVER and not self._owed_block
                and self._held_answer is None)

    def _stalled(self) -> bool:
        """Is this end waiting on the peer for something it has said it wants?

        The turn law reads the peer's NAK and its continue burst only while the
        turn is ours, which is where they belong in a delivery of ours. It is also
        where they were unreachable on 2026-09-08: the frames a peer keys when it
        did not read our acknowledgement arrive while the turn is ITS own, and the
        recognisers for them sat behind a turn state that could not be true
        [see _reack, _stream_answer, _read_burst].
        """
        return self._answer_owed is not None or self.turn == _TURN_ASKED

    def _uncovered_base(self, direction: str) -> str | None:
        """The refusal when the table bank in effect lacks a level up to 4 at
        this bandwidth: the handshake and keepalives key all of them."""
        bank = banks.current()
        if bank is banks.BUILTIN or bank.ceiling(self.bw) >= 4:
            return None
        return _phy.uncovered(self.bw, bank.ceiling(self.bw) + 1, direction)

    def _key(self, on: bool) -> None:
        """Key or unkey, and drop what the over search was holding.

        A half-duplex transport stops delivering the channel while we transmit —
        `AudioVaraIO.tx` advances its receive cursor past everything that arrived
        under the burst and the echo guard behind it — so the samples either side
        of a keying are not one signal and cannot be scored as one. `_ov_buf` used
        to run straight across the join.

        What that costs is measured on 2026-08-20, where a keepalive went out 3.7 s
        into a gateway's over: the front of the frame spliced to the band behind
        the keying holds 16-19 of the 24 reference columns — over `_OVER_GUARD_MIN`,
        so it is claimed as an over — and fails its CRC, which is `_UNDECODED` and
        a NAK. The same audio unbroken decodes at 19 of 24 with a clean CRC. A
        missed over costs a retry; a NAK for a frame we broke ourselves asks the
        peer to repair a channel that was fine and spends a budget meant for a
        decoder that cannot read what arrived.
        """
        if on and (refusal := self._uncovered_base("TX setup")):
            raise ValueError(refusal)
        if on:
            self._hand_back_due = False
            self._held_final_request = None
            self._quiet_peer_ask_at = None
            self._stream_link_setup_at = None
            self._peer_turn_proven = False
            self._reset_shared_front()
            self._reset_over_search()
            self._reset_grant_search()
            self._reset_answer_search()
            self._reset_connect_ask_search()
            self._reset_connect_request_search()
            # Whatever is going out now is the burst the queue was waiting behind,
            # so nothing is still owed to a clear channel. An over answered under
            # an owed ask puts the queue in `_answer_data_over`'s hands, which asks
            # at the end of the delivery rather than on top of the rest of it.
            self._ask_owed = self._ask_owed and self._host_ask_blocked()
            self._query_ask_until = None
            # Any keying of ours after a release is answered in its own right.
            self._release_answer_due = False
            # The peer's next delivery follows ours, at the level it held.
            if self.turn == _TURN_OURS:
                self._lv_owed, self._lv_prompt = True, False
        else:
            self._unkeyed_at, self._heard = time.monotonic(), 0
            self._tail_due = None
            self._em_buf = self._em_env = np.zeros(0)
            self._em_wide, self._em_fine = _LastAbove(), _LastAbove()
            self._em_lit_at = None
            self._fall_woken = self._answer_held_from = None
            self._lv_restart()
            self._lv_due, self._lv_next = _EXPECT_FIRST, 0.0
            self._lv_quiet = None if self._lv_prompt else 0
            self._lv_armed = (self._link_high_speed and bool(self._read_levels())
                              and self.turn != _TURN_OURS and self._lv_owed)
            if self.bw == "500" and self.role == "initiator":
                self._expect_500, self._expect_tried = self._next_500, {}
        self.io.key(on)

    # ---- transmit turn ---------------------------------------------------
    def _tx_turn_request(self) -> bool:
        """Ask for the transmit turn: the caller-keyed turn-request frame. True
        when it reached the air.

        A VARA HF station keys this the moment its host hands it a payload, without
        waiting for the idle cadence, and starts its DATA overs once the peer has
        answered."""
        if self._nak_data_due or self._host_ask_blocked():
            self._ask_owed = True
            return False
        if self._receive_ack_recovery == 'ack':
            return self._repeat_final_ack()
        # `_asked` counts requests that reached the air — it is the budget that
        # eventually gives the turn back as unanswered, and a request the
        # transport declined was never put where the peer could answer it. The
        # turn state still advances: the _TURN_ASKED idle cadence is the retry
        # engine for exactly this kind of lost request.
        self.turn = _TURN_ASKED
        # A VARA HF CHAT ON caller asks with the 17-symbol request, ending before
        # the answerer's first poll  [2026-10-18; BW2300 and BW2750,
        # 2026-10-22].
        sent = self._send_burst(VF.SESSION_TURN_REQUEST_SHORT if self.chat
                                and self._receive_ack_recovery is None
                                else VF.SESSION_TURN_REQUEST)
        if sent:
            self._asked += 1
        return sent

    def _unverified_rx_context(self) -> str:
        peer = self.caller if self.role == 'responder' else self.called
        return f"expected peer {peer or 'unknown'}; identity unverified"

    def _host_ask_blocked(self) -> bool:
        return (self._granted_over_unread() or self.bw in ('2300', '2750')
                and (self._handover_unheard or self._answer_owed == _OWED_OVER
                     or self._peer_delivery_open))

    def _granted_over_unread(self) -> bool:
        """The peer asked for the turn with traffic, we granted it, and no over
        of that delivery has been read.

        A plain handover proves nothing unread: the peer may have nothing to
        send. This grant does, at every bandwidth, and an ask keyed into it is
        taken as the acknowledgement of the over we missed. VA2OPS, 20 m BW500,
        2026-11-08 20:07Z: the over our caller-turn-grant asked for went unread
        under our periodic CW ID, our host's chat line keyed the turn-request,
        VA2OPS answered with session-drained-responder, and the block never
        reached the host. Its idle draws the missing-DATA NAK instead
        [see _ask_for_turn, _reack_on_idle]."""
        return (self._traffic_granted is not None
                and self._traffic_granted == self._peer_over
                and self.turn != _TURN_OURS and self.state == VaraState.CONNECTED)

    def _ask_for_turn(self) -> bool:
        """Ask for the turn from a clear channel, or owe the ask to one.

        The check the 2026-08-26 links put on :meth:`send` belongs to every ask
        and not to the host's alone. Of the 182 requests keyed across 32
        fetches, 26 went out while the peer was already transmitting: the ask that
        ends a delivery is composed inside the host's answer to the over it
        delivered, the mail client takes 1.4 s over a gateway's greeting, and
        nothing was reading the channel while it did.

        Owed rather than dropped: :meth:`_ask_if_owed` keys it in the turnaround
        the burst under it opens, :meth:`on_rx_stream` keys it at the first poll
        that finds the channel clear after the release gap, and
        :meth:`idle_keepalive` forces the ask after that gap.
        It costs one request a turn against this responder — 8 or 9
        an exchange where 6 did before — because the moment the channel clears is
        the peer's own 0.96 s turnaround and this frame is 1.39 s, so the request
        that takes the turn is the one after it. That is inside ``_TURN_MAX_ASK``
        and it is a burst that is not on top of anybody.
        """
        if self._host_ask_blocked():
            self._ask_owed = True
            return False
        if self._confirm_open():
            # A VARA HF caller asks in answer to the callee's first poll, not across its
            # acknowledgement of our confirm  [see _took_confirm_ack].
            if not self._ask_owed:
                self._ask_owed = True
                self.io.log(f"{len(self._txq)} block(s) queued — asking in answer "
                            f"to {self.called}'s poll")
            return False
        if getattr(self.io, "receiving", False):
            if not self._ask_owed:
                self._ask_owed = True
                self.io.log(f"channel activity ({self._unverified_rx_context()}) — {len(self._txq)} "
                            "block(s) queued, asking after the activity")
            return False
        if (self._release_answer_owed() or self._peer_over_outstanding() or self._nak_data_due
                or self._rx_window.W is not None or self._band_busy()):
            # The band is lit, or was a moment ago: under noise the gate missed
            # the peer's 0.48 s answer to our release and the ask started 0.28-0.38
            # s into it. It goes behind it, at the age
            # any answer of ours is keyed at  [see _ANSWER_HELD_S, _peer_poll_held].
            # A VARA HF receiver never asks while an over of the peer's is owed:
            # the sender takes the ask as that over's acknowledgement
            # (2026-10-21, 19 VARA HF pairs). The over a continue of ours asked
            # for is owed before it starts: faded under the gate, it drew an
            # ask 3.6 s in whose turn change dropped the answer every later
            # query needed (BW500 CHAT, 3 dB moderate). An answer held for the end of the
            # peer's window is that debt too: under CHAT it says our traffic
            # with frame 0 when it goes  [see _answer_over].
            if (self._rx_resend is not None or self._nak_data_due) and not self._ask_owed:
                self._recovery_report('queued')
            self._ask_owed = True
            return False
        self._ask_owed = False
        if self._release_answer_heard():
            return self._ask_behind_poll()
        return self._tx_turn_request()

    def _ask_if_owed(self) -> None:
        """Key the ask a mid-burst :meth:`send` owed, in the turnaround that burst
        opened.

        The bracket closing IS the clear channel :meth:`_ask_for_turn` deferred
        to, and it is the only gap wide enough. Measured against a VARA HF responder
        on 2026-09-03: idling between our overs it keys every 3.4 s and listens for
        1.96 s, and this frame is 1.37 s, so an ask left to the 12 s cadence went
        out 6.3 s behind an unkey — into a gap that was the peer's again. A gate
        open again by the time the bracket closes belongs to the next burst and the
        ask waits for that turnaround instead.
        """
        if not (self._ask_owed and (self._txq or self._tx_pending is not None)
                and not self._confirm_open()
                and self.turn == _TURN_PEER
                and self.state == VaraState.CONNECTED
                and self.role == "initiator"
                and not getattr(self.io, "receiving", False)):
            return
        if self._ask_for_turn():
            self.io.log(f"{self.called} unkeyed — asking for the turn in its "
                        f"turnaround, {len(self._txq)} block(s) queued")

    def _release_turn(self, idle: bool = False, traffic: bool = False,
                      recovered: bool = False) -> bool:
        """Hand the channel back: key the release, then stop holding the turn.

        The peer may key a DATA over only while it holds the turn  [spec 05 §5.4],
        so this burst is the whole of what stands between a drained sender and the
        reply already sitting on the far side's data port. VARA HF
        stations passing the turn to each other on 2026-08-26 keyed it
        0.13-0.14 s after the answer to their own over and drew the peer's next
        over 0.07-0.10 s later, in every handover of every session
        [vara_frames, SESSION_TURN_RELEASE].

        Until that capture the turn went back as an assignment and nothing went on
        the air, which is a release only this process can read: KE8LVA held the
        link to its own inactivity timeout on it, and a VARA HF station reproduced that
        seven times with its answer queued and unsendable.
        """
        # Below the BW500 base a VARA HF caller hands over with the 32-symbol
        # frame: 1.49 s of key behind its last level-1 over on the noisy links
        # of 2026-09-23, where on clean ones it keys the 17-symbol release. Station
        # A answered nothing after our 17-symbol release at record 0.
        low = self.bw == "500" and self._rec500 < _phy.base_level(self.bw)
        answerer = self.role == 'responder'
        # Under CHAT ON a VARA HF caller hands back an empty turn, behind the
        # peer's frame-1 answer, with the f20 member  [phase-census 2026-10-18].
        # That is true below the base record too: a record-2 link negotiated by VARA HF
        # departure test delivers the bytes but keeps retrying frame 1 after
        # SESSION_DRAINED. The f20 establishes its 10 s idle hold. A later
        # turn request must not be needed to repair this confirmation.
        kind = ((VF.SESSION_TURN_IDLE_RESPONDER_SHORT if idle else VF.SESSION_TURN_RELEASE_RESPONDER)
                if answerer else VF.SESSION_TURN_IDLE_SHORT if idle and self.chat and self.bw == '500'
                else VF.SESSION_DRAINED if low
                else VF.SESSION_TURN_IDLE_SHORT if idle else VF.SESSION_TURN_RELEASE)
        # The initial answering DATA delivery has its own handover: independent
        # BW500 greeting traces between VARA HF stations (2026-10-20) use called-keyed
        # responder answer frame 13, not the later single-tone release.
        initial = answerer and self._initial_answer_turn and not idle
        # Behind a last over above the base level VARA's release family is
        # its 11-symbol form: the grant for frame 0, the idle pair for frame 1.
        high = answerer and self._last_tx_level >= _IDLE_HANDBACK_LEVEL[self.bw]
        if initial or high and not idle:
            keyed = self._tx_responder_grant()
        elif high:
            # Recovered: the caller's 850/63 repeats a final ACK we never read,
            # and this confirms it; the caller's 850/1 and our grant follow.
            keyed = self._tx_responder_reply(
                VF.idle_answer(self.called, self.bw)[1],
                'session-recovery-confirmation' if recovered else 'session-post-delivery-idle')
        else:
            keyed = self._send_burst(kind)
        # A retry keeps what the refused release was granting  [see _granted_over_unread].
        traffic = traffic or self._release_owed and self._release_traffic
        self._release_owed, self._release_traffic = not keyed, traffic
        self._release_idle = idle
        if not keyed:
            self.io.log("turn release was not transmitted — retaining the turn "
                        "for a retry")
            return False
        if answerer:
            self._released_form = ('grant' if initial or high and not idle else
                                   'idle' if high else 'f20' if idle else 'f13')
        self._hand_turn_over()
        if traffic:
            self._traffic_granted = self._peer_over
        # Behind the 17-symbol release a CHAT OFF VARA HF peer answers every time,
        # 0.08 s on with its 0.48 s control burst (2026-10-18 pairs); the ask waits for
        # that answer to be heard and ended, or for longer than it could take
        # [see _release_answer_owed]. A CHAT ON peer answers nothing there until
        # its poll 1.5 s on (gate 5a), and its own caller asks 0.29 s behind.
        self._release_answer_due = (self.bw == "500" and self.role == "initiator"
                                    and not self.chat and kind is VF.SESSION_TURN_RELEASE)
        if self._release_answer_due:
            self._ask_not_before = time.monotonic() + _RELEASE_ANSWER_WAIT_S
        peer = self.caller if self.role == "responder" else self.called
        self.io.log(f"turn released to {peer} — {len(self._txq)} block(s) queued")
        return keyed

    def _grant_peer_turn(self) -> bool:
        """Select the granted turn; return whether it needs a new receive G."""
        changed = self.turn != _TURN_PEER
        self.turn = _TURN_PEER
        if changed:
            self._traffic_granted = None
        # T discards the previous turn's debt. Establish G after it; setup
        # can also select PEER before any grant. An existing W/A preserves
        # this turn's obligation even after DATA spends the greeting exemption.
        granted = changed or self._rx_window.W is None and self._rx_window.A is None
        if granted:
            self._grant_rx_window()
        self._consume_setup_grant()
        return granted

    def _hand_turn_over(self) -> None:
        if self._grant_peer_turn():
            self._query_data_due = True
        self._ask_not_before = time.monotonic() + _RELEASE_ASK_GAP_S
        self._released = self._handed_over = True
        self._handed_high = False
        self._poll_at = None
        # The handover unkeyed with the turn still ours, so nothing armed the
        # reader for the over the peer keys 0.07-0.10 s behind it.
        self._lv_armed = (self._link_high_speed and bool(self._read_levels())
                          and self._lv_owed)

    def _tx_turn_idle(self) -> bool:
        """Hold the turn with nothing to fill it — what a VARA HF station keyed on the
        idle cadence through both off-air sessions after taking the turn. True when
        it reached the air."""
        return self._send_burst(VF.SESSION_TURN_IDLE)

    def _tx_payload_size(self) -> int:
        """Payload capacity of our selected DATA record, excluding its field."""
        return _phy.body_size(self.bw, self._tx_level) - 1

    def _queued_rest(self, start: int = 1) -> int:
        """Payload behind a frame, stopping at this delivery's short close."""
        rest = 0
        for i, block in enumerate(self._txq):
            level = (self._tx_recovery_levels[i] if i < len(self._tx_recovery_levels)
                     else self._tx_level)
            if i >= start:
                rest += len(block)
            if len(block) < _phy.body_size(self.bw, level) - 1:
                break
        return rest

    def _fit_field(self, level: int, rest: int) -> int:
        return 0x81 | (_phy.fit_code(self.bw, _phy.host_level(self.bw, level),
                                    rest, 1, _phy.TOP[self.bw]) << 2)

    def _over_level(self, payload: bytes) -> int:
        """The record the over carrying ``payload`` is keyed at.

        The base level, except for the over that CLOSES a delivery that ran past
        one over, which drops to record 2 the way every VARA HF delivery on tape
        does behind a full over announcing ``0x81``  [see arq.phy.close_level].
        A close too long for record 2's 48-byte body stays where it is, and so
        does a delivery that fits in a single short over — no full over went out
        in front of that one, and a VARA HF responder has read 36 of them
        byte-exact off the base level.

        A high speed capable link is held wherever the peer's last close or continue
        put it  [see _note_close_level, _step_level].
        """
        if self._tx_recovery_levels:
            return self._tx_recovery_levels[0]
        if self._link_high_speed:
            return self._rec500
        if self.tx_level is not None:
            # A new delivery starts at the negotiated base. Each full frame
            # announces one downward step until the requested target; a short
            # close resets _full_keyed for the next delivery. A VARA HF receiver
            # rejects a first lower-level DATA frame even when its waveform is valid.
            return max(self._tx_level, _phy.base_level(self.bw) - self._full_keyed)
        close = _phy.close_level(self.bw)
        if (close != _phy.base_level(self.bw) and self._full_keyed
                and len(payload) < _phy.body_size(self.bw, close)):
            return close
        return _phy.base_level(self.bw)

    def _tx_data_over(self) -> bool:
        """Transmit the next queued DATA over. False when there is nothing to key.

        The over rides the same base-level burst as the link-setup, at whichever
        record the bandwidth's base level is — rec3 at BW2300, its 20-bin twin at
        BW2750, level 4 at BW500 — and carries that level's own body length
        [see arq.phy.body_size]. The one that closes a delivery drops a record
        [see :meth:`_over_level`].

        One block an over, except where a BW500 delivery has run six single
        overs: a VARA HF receiver then expects two  [see :meth:`_pair`].

        Nothing commits until the transport confirms the burst went out: the
        block is somebody's mail, and an over that never happened must cost
        nothing — not the queue entry, not the over number, not the duplicate
        gate. Committing after the verdict, rather than popping and undoing,
        leaves no undo path to get wrong. A held over still returns True — the
        transmit slot was taken, and the callers' else-branch keys an idle frame
        that would claim an empty queue. Once transmitted, the block moves from
        the unsent queue into `_tx_pending`; only an acknowledgment retires it.
        A later call with a pending frame solicits its answer instead of advancing.
        """
        if self._tx_pending is not None:
            self._retry_data_over()
            return True
        if not self._txq or self.bw not in _OVER_BW:
            return False
        self._poll_at = None
        if (self.tx_level is None and not self._tx_recovery_levels
                and self._rec500 != _phy.base_level(self.bw)):
            self._relevel(self._rec500, "a new delivery")
        payload = self._txq[0]
        level = self._over_level(payload)
        field = (_frame_field(0, level <= self._tx_level)
                 if self.tx_level in (1, 2, 3) and not self._tx_recovery_levels
                 else self._fit_field(level, self._queued_rest()))
        if self.bw == "500" and len(payload) < _phy.body_size(self.bw, level) - 1:
            self._next_500 = self._read_level()
        body = self._tx_body(payload, tail=field,
                              level=self._close_byte(),
                              body_len=_phy.body_size(self.bw, level))
        first, bodies = None, [body]
        if (second := self._pair(level)) is not None:
            first, body = body, second
            bodies.append(body)
        over = self._over + 1
        lead = self._over_lead(first=not self._full_keyed)
        audio = self._render_over(bodies, over, level, lead)
        if audio is None:
            return True
        self._key(True)
        keyed_at = time.monotonic()
        try:
            sent = self._transmit_audio(audio, packet_kind="data", level=level, modulation=_phy.tx_modulation(self.bw, level), frame_count=len(bodies), over_id=over, retry=False)
            if sent:
                playback_end = self._tx_playback_end(keyed_at, len(audio))
        finally:
            self._key(False)
        if sent:
            self._commit_lead(lead)
            self._bind_text_over(bodies)
        if not sent:
            self.io.log(f"DATA over was not transmitted — {len(self._txq)} "
                        "block(s) stay queued")
            return True
        if first is not None:
            self._keyed_bodies.add(first)
            payload = self._txq.pop(0) + self._txq[0]
            if self._tx_recovery_levels:
                self._tx_recovery_levels.pop(0)
        self._txq.pop(0)
        if self._tx_recovery_levels:
            self._tx_recovery_levels.pop(0)
        self._reset_final_ack_recovery()
        self._tx_pending = (body, over, level)
        self._short_nak_keying = None
        # Queued playback cannot receive its answer before the rendered end,
        # for the original keying just as for a successful retry.
        self._short_nak_unkeyed_at = playback_end
        asked = self._tx_requested or _phy.host_level(self.bw, level)
        self._tx_climb = _climbed(self._tx_climb, asked)
        self._tx_resend = (asked, (), self._tx_climb[0])
        self._tx_pair = None if first is None else (self._tx_pending, first)
        # A new, successfully keyed frame owns a new recovery opportunity.
        # Repeated queries and refused transmissions never renew this budget.
        self._intermediate_query_attempted = False
        self._intermediate_query_attempts = 0
        self._intermediate_query_for = None
        self._intermediate_query_at = 0.0
        self._intermediate_query_samples = 0
        self._pending_answer_at = self._over_keyed_at = time.monotonic()
        self._tx_retries = 0
        self._keyed_bodies.add(body)
        self._over = over
        self._delivery_keyed += 1
        self._full_keyed = (self._full_keyed + 1
                            if not _phy.over_is_last(body, self.caller) else 0)
        if not self._full_keyed:
            self._query_retry_phase = 0
            self._singles = 0
        at = "" if level == _phy.base_level(self.bw) else f" at record {level}"
        two = " in two frames" if first is not None else ""
        self.io.log(f"tx DATA over #{self._over}{at}{two} ({len(payload)} payload "
                    f"bytes, {len(self._txq)} block(s) still queued)")
        return True

    def _over_lead(self, first: bool = False) -> VB6Rnd | None:
        """The session lead stream for the DATA over about to render: every
        keying draws its row's cost from it, retries included, and the first
        over of each delivery one more  [see vara_frames.lead_state]. A copy,
        taken up only once the over went out."""
        if self._lead is None:
            return None
        lead = VB6Rnd(self._lead.state)
        if first:
            lead.draw()
        return lead

    def _render_over(self, bodies, over: int, level: int, lead: VB6Rnd | None):
        if self._cipher is not None:
            try:
                bodies = [self._encrypt_body(body, level) for body in bodies]
            except Exception as exc:
                self._cipher_failed(exc)
                return None
            self._keyed_bodies.update(bodies)
        if lead is None:
            return OF.data_over_tx(bodies, over=over, bw=self.bw, level=level)
        return OF.data_over_tx(bodies, over=over, bw=self.bw, level=level, lead=lead)

    def _commit_lead(self, lead: VB6Rnd | None) -> None:
        if lead is not None:
            self._lead = lead

    def _pair(self, level: int) -> bytes | None:
        """The second body of a double over, or None to key one frame.

        A high speed capable sender keys two frames a burst after six delivered at the
        top level, while two full loads remain: 52 of 52 on recorded VARA HF links, and
        none before the sixth. A speed limited BW500 sender does the same at
        level 4, and its receiver counts along: handed a seventh single over it
        keys nothing at all. A VARA HF station did that to this station
        twice, at the seventh over of a 525-byte delivery both times; there the
        close may ride as the second frame, full length behind ``0x81``.
        """
        if (self.tx_level is not None or self._singles < _SINGLES_BEFORE_PAIR
                or len(self._txq) < 2
                or len(self._txq[0]) != _phy.body_size(self.bw, level) - 1):
            return None
        if self._link_high_speed:
            if level != self._top_key() or len(self._txq[1]) != len(self._txq[0]):
                return None
        elif (self.bw != "500" or self._tx_recovery_levels
              or level != _phy.base_level(self.bw)):
            return None
        second = self._txq[1]
        field = self._fit_field(level, self._queued_rest(2))
        return self._tx_body(second, tail=field,
                              body_len=_phy.body_size(self.bw, level))

    def _over_bodies(self, body: bytes) -> list[bytes]:
        """What the pending over keys: its own body, behind the first frame of a
        pair when it is the second of one."""
        if self._tx_pair is not None and self._tx_pair[0] == self._tx_pending:
            return [self._tx_pair[1], body]
        return [body]

    def _unpair(self) -> None:
        """Split a pending pair back into its first frame, pending, and its
        second, queued, before a NAK reshapes the delivery."""
        if self._tx_pair is None or self._tx_pair[0] != self._tx_pending:
            return
        body, over, level = self._tx_pending
        second = self._tx_payload(body)
        self._txq.insert(0, second)
        self._tx_pending = (self._tx_pair[1], over, level)
        self._tx_pair = None

    def _pending_context(self) -> str:
        """Delivery ownership for logs, without exposing payload contents."""
        queued = sum(map(len, self._txq))
        if self._tx_pending is None:
            return f"no pending DATA, {queued} queued bytes"
        body, over, level = self._tx_pending
        payload = self._tx_payload(body)
        final = _phy.over_is_last(body, self.caller)
        queries = (self._final_query_attempts if final and self.bw != "500"
                   else self._intermediate_query_attempts)
        return (f"over #{over}, record {level}, {len(payload)} pending bytes, "
                f"{queued} queued bytes, {'final' if final else 'intermediate'} "
                f"queries {queries}/{self._query_budget()}, "
                f"NAK retries {self._tx_retries}/{_OVER_RETRY_MAX}")

    def _reset_final_ack_recovery(self) -> None:
        self._answer_query_for = None
        self._answer_query_samples = 0
        self._answer_query_sent_at = 0.0
        self._final_query_attempts = 0
        self._final_query_for = None
        self._final_query_at = 0.0
        self._final_query_samples = 0
        self._final_ack_confirmed = None
        self._final_request_granted = False
        self._held_final_request = None

    def _final_short_over(self) -> bool:
        """A final, short DATA over of ours is the only thing outstanding: the last
        over of a delivery with the queue behind it drained  [see phy.over_is_last]."""
        return (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_OURS
                and self._tx_pending is not None and not self._txq
                and _phy.over_is_last(self._tx_pending[0], self.caller))

    def _query_record_candidate(self) -> bool:
        """Recovery uses the outstanding record's geometry, including rate changes."""
        if self._tx_pending is None:
            return False
        body, _, level = self._tx_pending
        records = {"500": range(_phy.TOP["500"] + 1),
                   **{bw: {_phy.level_key(bw, lv) for lv in (1, 2, 3, *_phy.FRAME_BYTES[bw])}
                      for bw in ("2300", "2750")}}
        return (level in records.get(self.bw, ())
                and len(body) == _phy.body_size(self.bw, level))

    def _final_ack_candidate(self) -> bool:
        """Final query/request/drained at supported wideband records."""
        return (self.bw in ("2300", "2750")
                and self.state is VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_OURS and self._tx_pending is not None
                and _phy.over_is_last(self._tx_pending[0], self.caller)
                and self._query_record_candidate())

    def _final_over_was_read(self) -> bool:
        """Is this turn-request the responder's ANSWER to our final short over?

        The BW2300 equivalent of the BW2750 query/drained confirmation, and it
        takes the same caution, because the frame alone does not say what it is
        answering. A responder asks for the turn on its own schedule too, and a
        final over that FADED draws exactly that ask a cadence later — retiring on
        it would drop the last block of the operator's message unread.

        So three things beyond the shape  [see _final_short_over]: the request is
        the stream's own complete, fresh frame rather than a bracket's guess
        [see _stream_connect_ask]; our final over has actually gone out, which is
        what ``_pending_answer_at`` records at key-down; and the request arrived
        inside the window a responder answers an over in, which is measured off
        the K0SI tape and recorded VARA HF links rather than borrowed from the query
        reply  [see ``_TURN_REQUEST_ANSWER_S``].
        """
        return (self._final_short_over() and self.bw in ("2300", "500")
                and self._stream_owns_turn_request
                and self._pending_answer_at is not None
                and (time.monotonic() - self._pending_answer_at
                     <= _TURN_REQUEST_ANSWER_S
                     # A VARA HF station at BW500 answered each query about our record-0
                     # close with its turn-request, three times, 2026-09-24.
                     or (self.bw == "500" and self._intermediate_query_fresh())))

    def _final_query_fresh(self) -> bool:
        return (self._final_query_for is not None
                and self._final_query_for is self._tx_pending
                and 0 <= time.monotonic() - self._final_query_at <= _FINAL_QUERY_REPLY_S
                and self._final_query_samples <= _FINAL_QUERY_REPLY_S * MK.FS)

    def _query_final_answer(self) -> bool:
        """Solicit a final answer; a successful query alone retires no bytes."""
        if not self._final_ack_candidate():
            return False
        if self._final_ack_confirmed == self._tx_pending:
            return self._finish_final_answer()
        if self._final_query_fresh():
            return False  # One query per open response window.
        if self._final_query_attempts >= _FINAL_QUERY_MAX:
            self.io.log("final-answer query budget exhausted — closing with "
                        f"delivery unconfirmed; {self._pending_context()}")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return False
        self._final_query_for = None
        if not self._send_burst(VF.SESSION_FINAL_ANSWER_QUERY):
            self.io.log(f"final-answer query refused — retaining {self._pending_context()}")
            return False
        self._final_query_for = self._tx_pending
        self._final_query_at = time.monotonic()
        self._final_query_samples = 0
        self._final_query_attempts += 1
        self._since_progress += 1
        self.idle_keyed += 1
        self.io.log(f"final-answer query {self._final_query_attempts}/"
                    f"{_FINAL_QUERY_MAX} (60/683) — retaining {self._pending_context()}")
        return True

    def _finish_final_answer(self) -> bool:
        """Commit a solicited final answer only after the measured drained TX."""
        if not (self._final_ack_candidate()
                and self._final_ack_confirmed == self._tx_pending):
            return False
        if not self._send_burst(VF.SESSION_DRAINED):
            self.io.log("final-answer handover was not transmitted — "
                        f"retaining the confirmed answer and {self._pending_context()}")
            return False
        self._close_echo_window()
        self._owe_nothing()
        self._settle_host_payload()
        self._tx_pending = None
        self._tx_recovering = False
        self._tx_retries = 0
        self._reset_final_ack_recovery()
        self._into_our_turn = 0
        self._progressed()
        self._hand_turn_over()
        self._release_owed = False
        self._final_request_granted = True
        self.io.log("solicited final answer confirmed — final over retired, "
                    f"drained handover transmitted to {self.called}")
        return True

    def _intermediate_answer_candidate(self) -> bool:
        """A full pending record with further queued DATA at a supported bandwidth,
        or at BW500 any pending over: a VARA HF receiver that missed a close answers
        the query with the same over-NAK, and BW500 has no final query of its own."""
        if (not self.probe_intermediate_query
                or self.state != VaraState.CONNECTED or self.role != "initiator"
                or self.bw not in ("500", "2300", "2750") or self.turn != _TURN_OURS
                or self._tx_pending is None
                or not self._query_record_candidate()
                or not (self._txq or self.bw == "500")):
            return False
        body = self._tx_pending[0]
        if self.bw == "500" and _phy.over_is_last(body, self.caller):
            return True
        return (not _phy.over_is_last(body, self.caller)
                and len(self._tx_payload(body))
                == len(body) - 1)

    def intermediate_query_due_in(self) -> float | None:
        """Solicit after DATA, then allow each query its complete reply window."""
        request = self.final_request_due_in()
        if request is not None:
            return request
        if self.role == "responder":
            return self._answer_query_due_in()
        if (self._final_ack_candidate() and self._pending_answer_at is not None
                and self._held_answer is None and not self._release_owed):
            deadline = (self._final_query_at + _FINAL_QUERY_REPLY_S
                        if self._final_query_attempts else
                        max(self._pending_answer_at, self._over_keyed_at or 0.0)
                        + _WIDE_FINAL_QUERY_S[self.role])
            return self._due_in(deadline)
        if (not self._intermediate_answer_candidate()
                or self._pending_answer_at is None
                or self._held_answer is not None or self._release_owed):
            return None
        gap, first = ((_BW500_QUERY_GAP_S, _BW500_QUERY_FIRST_S) if self.bw == "500"
                      else (4.5, _OVER_RETRY_S))
        deadline = (self._intermediate_query_at + gap
                    if self._intermediate_query_attempted
                    else self._pending_answer_at + first)
        return self._due_in(deadline)

    def _due_in(self, deadline: float) -> float:
        """Until ``deadline``, and until the stream has delivered the audio up to
        it unless the stream has stopped."""
        due = deadline - time.monotonic()
        if self._scans_answers() and not self._stream_stalled():
            due = max(due, deadline - self._unkeyed_at - self._heard / MK.FS)
        return max(0.0, due)

    def _stream_trail(self) -> float:
        """How far the audio the stream has handed us trails the clock, where
        a BW500 turnaround is measured against it."""
        if self.bw != "500" or not self._unkeyed_at:
            return 0.0
        # The backlog is already in the fresh age it is added to.
        return max(0.0, time.monotonic() - self._unkeyed_at - self._heard / MK.FS
                   - self._stream_backlog)

    def _peer_polled(self) -> None:
        """A peer that heard our last NAK resends at once; one polling again
        sooner than an over could follow it did not, and its ladder has not
        stepped."""
        if (self.bw == "500" and self._nak_unkeyed_at is not None
                and time.monotonic() - self._nak_unkeyed_at < _UNHEARD_NAK_S):
            self._nak_unheard = True

    def _stream_stalled(self) -> bool:
        return (time.monotonic() - self._unkeyed_at - self._heard / MK.FS
                > _STREAM_STALL_S)

    def _idle_fresh(self, limit: float) -> bool:
        return (self._idle_missed is None
                and self._idle_age + self._stream_trail() <= limit)

    def _idle_stale(self, limit: float) -> bool:
        """True, and said in the log, when a rung keyed now would miss the
        listening gap behind the peer's idle."""
        if self._idle_fresh(limit):
            return False
        age = self._idle_age + self._stream_trail()
        self._log_stale(self._idle_kind.name, self.called,
                        *(self._idle_missed or (age, self._idle_end_at)))
        return True

    def _log_stale(self, name: str, peer: str, age: float, end: int) -> None:
        # Without this a transcript shows the frame named and nothing after it,
        # which reads as an answer that went out (3.9x slower host, 2026-11-17).
        # The frame stays in the buffer and later scans name it again, older;
        # it is told apart by input sample, since a host that slow falls behind
        # the wall clock.
        if abs(end - self._stale_logged_end) < MK.HOP:
            return
        self._stale_logged_end = end
        self.io.log(f"rx {name} — {peer} named {age:+.3f} s from its last symbol, "
                    "past its listening gap — nothing keyed")

    def _answerable_query_fit(self, x, kind, want, track=None):
        at = self._complete_query_fit(x, kind, want, track)
        if self._query_missed is not None and self._query_missed[1] is not None:
            self._log_stale(kind.name, self.caller, *self._query_missed)
        return at

    def _scans_answers(self) -> bool:
        return (self._stream_owns_answer and self.bw in _RX2300.BASE_LEVELS
                and not self._owed_recovery)

    def _answer_scan_clear(self) -> bool:
        """Nothing already heard answers the over, so a query may key.

        The answer scan runs on a half-second stride once the turnaround window
        closes, and a keying discards what it holds  [see _key]: an answer that
        landed between the last scan and the deadline would be keyed over unread.
        So the whole buffer is scanned first, and a frame whose tail is still due
        holds the query until the scan at that tail has named it.
        """
        if not self._scans_answers():
            return True
        if not self._ans_wake and len(self._ans_buf) >= _ANSWER_MIN:
            self._ans_due = 0
            if self._stream_answer(()) or self._held_answer_read():
                return False
        return not self._ans_wake or self._stream_stalled()

    def _held_answer_read(self) -> bool:
        previous = getattr(self, '_control_reader', None)
        self._control_reader = 'held'
        try:
            return self._held_answer_read_read()
        finally:
            self._control_reader = previous

    def _held_answer_read_read(self) -> bool:
        """The query's last look: everything heard since our keying, read whole.

        The stream readers decide symbol by symbol and a symbol under the
        clearance is lost to them. KD0SFY, 2026-09-23: five queries keyed over
        answers that were on the air and whole — four continues with one to
        three head symbols 4-10 dB low behind our own receiver's recovery, and a
        288/1 with 25 of 31 exact, none wrong, and its last symbol unclear. The
        query that follows costs a round trip each time, so here, and only
        here, the same audio is read the way the census read it.
        """
        if self._held_answer is not None or not self._ans_held_n:
            return False
        x = (self._front_raw.raw[-min(self._ans_held_n, self._front_heard):]
             if self._control_schedule is not None else np.concatenate(self._ans_held))
        if self._peer_query_turn_idle(
                x, self._cached_control(x, band=self._band, bin_offset=self._grid)):
            self._reset_answer_search()
            self._took_query_turn_idle()
            return True
        if self._held_continue(x):
            self.io.log(f"rx over-continue from {self.called} — read whole before "
                        "the query, the over was heard and the next one is asked for")
            self._reset_answer_search()
            self._took_over_continue()
            return True
        if (self._intermediate_query_open() and self._peer_intermediate_query_answer(
                x, self._cached_control(x, band=self._band, bin_offset=self._grid), whole=True)):
            self._reset_answer_search()
            self._took_intermediate_query_answer(whole=True)
            return True
        return False

    def _held_continue(self, x: np.ndarray) -> bool:
        """The link's continue, scored soft, clear of the floor and of its NAK.

        The floor is :data:`_BURST_MATCH` and it holds at eight symbols. The
        continue and its descent, at every link's tails, at nine grids across the
        whole shared regression corpus and the quiet stretches — 465 million
        alignments — reach 1.44 at most; this station's nineteen 09-19..23 VARA
        tapes away from their continues reach 1.32. The census continues run
        1.55 to 3.19. The step frames other than 0 and 5 have their own floor
        [see _STEP_CONT_MATCH].

        The stream asks at every scan once the hard readers have passed, so the
        frame must have ended: the best alignment is taken only with
        :data:`_CONT_TAIL_HELD` of audio behind it.
        """
        if (self.bw not in _BURST_MATCH_BW or self.state != VaraState.CONNECTED
                or self.role != "initiator" or self.turn != _TURN_OURS
                or not self._txq or self._tx_pending is None
                or _phy.over_is_last(self._tx_pending[0], self.caller)):
            return False
        mag = self._cached_power(x, self._band, self._grid)
        fits = [(_frame_fit(mag, tail, self._band, self._peer_shift), k)
                for k, tail in self._peer_continue_tails().items()]
        taken = [f for f in fits if f[0][0] >= self._continue_floor(f[1])]
        if not taken:
            return False
        (best, at), frame = max(taken)
        nak = _frame_score(mag, VF.nak(self.called, self.bw)[1], self._band,
                           self._peer_shift)
        if best - nak < _CONT_OVER_NAK:
            return False
        if len(x) - at - VF.OVER_CONTINUE_NSYM * MK.HOP < _CONT_TAIL_HELD:
            # Its last symbol may still be arriving: half a symbol early scores
            # over the floor too, and the over would key into it.
            return False
        self._continue_frame = (self._tx_pending, frame)
        return True

    def query_intermediate_answer(self) -> bool:
        """Driver entry: call when due and the transport is not receiving."""
        if self._held_final_request_valid():
            return self.service_final_request()
        due = self.intermediate_query_due_in()
        if due is None or due > 0 or not self._answer_scan_clear():
            return False
        if self.role == "responder":
            return self._query_answerer_over()
        if self._final_ack_candidate():
            sent = self._query_final_answer()
            self._over_keyed_at = time.monotonic()
            return sent
        before = self._intermediate_query_attempts
        self._retry_data_over()
        return self._intermediate_query_attempts > before

    def _answer_query_due_in(self) -> float | None:
        """Query at the record's measured deadline, then after each reply window."""
        if (self.state is not VaraState.CONNECTED
                or self._tx_pending is None or self._pending_answer_at is None
                or self._held_answer is not None):
            return None
        asked = (self._answer_query_at is not None
                 and self._answer_query_at >= self._pending_answer_at)
        gap = _BW500_QUERY_GAP_S if self.bw == "500" else _FINAL_QUERY_REPLY_S
        first = (_WIDE_FINAL_QUERY_S[self.role] if self.bw in ('2300', '2750')
                 and _phy.over_is_last(self._tx_pending[0], self.caller)
                 else _ANSWER_QUERY_S)
        return self._due_in(self._answer_query_at + gap if asked
                            else self._pending_answer_at + first)

    def _answer_query_budget(self) -> int:
        # K9KDJ BW2300 (2026-09-27) polled four times; clean, a peer kept going
        # twelve or more. The caller's three-query wide limit is too short here.
        return min(_BW500_QUERY_MAX, _CHAT_QUERY_MAX) if self.chat else _BW500_QUERY_MAX

    def _query_answerer_over(self) -> bool:
        if self._answer_scan_last_look():
            return False
        if (self._answer_query_at is None
                or self._answer_query_at < self._pending_answer_at):
            self._answer_queries = 0
        if self._answer_queries >= self._answer_query_budget():
            self.io.log("DATA answer unconfirmed after the query budget — closing; "
                        f"retaining {self._pending_context()}")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return False
        self._answer_query_for = None
        pending = self._tx_pending
        phase = (self._delivery_keyed - 1) % 2
        sent = self._tx_responder_reply(VF.answer_query(self.called, self.bw, phase),
                                        'answer-query')
        self._answer_query_at = time.monotonic()
        if sent:
            self._answer_query_for = pending
            self._answer_query_samples = 0
            self._answer_query_sent_at = time.monotonic()
            self._answer_queries += 1
            self.io.log(f"no answer to our over — queried {self.caller} "
                        f"({self._answer_queries}/{self._answer_query_budget()})")
        return sent

    def _answer_scan_last_look(self) -> bool:
        """Read the turnaround's audio once more before a query goes out. Past
        its first half second the scan steps every half second  [_next_scan],
        and a continue that ended between two steps was first read behind the
        query keyed over it."""
        if not len(self._ans_buf) or len(self._ans_buf) >= self._ans_due:
            return False
        self._ans_due = 0
        return self._stream_responder_control(np.empty(0))

    def _caller_query_answer_fresh(self) -> bool:
        return (self.role == 'responder'
                and self.state is VaraState.CONNECTED and self.turn == _TURN_OURS
                and self._tx_pending is not None
                and self._answer_query_for is self._tx_pending
                and not _phy.over_is_last(self._tx_pending[0], self.caller)
                and 0 <= time.monotonic() - self._answer_query_sent_at <= _FINAL_QUERY_REPLY_S
                and self._answer_query_samples <= _FINAL_QUERY_REPLY_S * MK.FS)

    def _caller_over_nak_fresh(self) -> bool:
        return (self.role == 'responder'
                and self.state is VaraState.CONNECTED and self.turn == _TURN_OURS
                and self._tx_pending is not None
                and self._answer_query_for is self._tx_pending
                and 0 <= time.monotonic() - self._answer_query_sent_at <= _FINAL_QUERY_REPLY_S
                and self._answer_query_samples <= _FINAL_QUERY_REPLY_S * MK.FS)

    def _take_unsolicited_short_nak(self, buf, track=None, *, stream=False) -> bool:
        """A complete call-keyed short NAK repeats the pending over unchanged.

        Queried replies retain their existing ladder and phase guards. In
        particular, the peer can NAK a wrong-phase query after a successful retry;
        that reply must not be promoted to unsolicited feedback.

        A consumed NAK disarms its keying, including when its retry is refused.
        An emission can answer original or retried DATA only after it unkeys
        and a complete short NAK can have aired, on the wall or sample clock.
        """
        if (self.state != VaraState.CONNECTED or self.turn != _TURN_OURS
                or not self.called or len(buf) >= _DATA_OVER_MIN):
            return False
        if self._tx_pending is not None:
            if self.role == 'responder':
                # Expiry closes admission, not the identity of a queried reply.
                if self._answer_query_for is self._tx_pending:
                    return False
            elif (self._intermediate_query_for is self._tx_pending
                  or self._final_query_for is self._tx_pending):
                return False
        kind = VF.for_bw(VF.SESSION_OVER_NAK_SHORT if self.role == 'responder'
                         else VF.SESSION_OVER_NAK_RESPONDER_SHORT, self.bw)
        if len(buf) < _span(kind):
            return False
        expected = np.asarray(self._burst_tones(self.called, kind))
        heard, at = _payload_fit(buf, kind, expected, track, self._band)
        if (at < -MK.HOP or at + _span(kind) > len(buf)
                or not np.array_equal(heard[1:], expected[1:])):
            return False
        if self._tx_pending is not None:
            heard_until = max(time.monotonic(), self._unkeyed_at + self._heard / MK.FS)
            began = heard_until - (len(buf) - at + getattr(self, '_callback_lag', 0)) / MK.FS
            consumed = (self._short_nak_keying is not None
                        and self._short_nak_keying[0] == self._tx_pending[1]
                        and (self._short_nak_keying[1] == self._delivery_keyed
                             or time.monotonic() < self._over_keyed_at))
            if consumed or began < self._short_nak_unkeyed_at:
                # Premature or repeated audio owns no new retry. Swallow it here
                # so the bracket cannot reinterpret it as a caller confirm.
                self._reset_answer_search()
                return True
        self._reset_answer_search()
        if self._tx_pending is not None:
            self._handover_unheard = False
            self._close_echo_window()
            self.io.log(f'rx unsolicited {kind.name} — repeating pending over at the same level')
            self._retry_data_over(peer_asked=True)
        return True

    def _take_caller_over_nak(self, buf, track) -> bool:
        """VA7RMM 2026-10-25: a long caller NAK answers our DATA query.

        Both final and nonfinal DATA can be lost. Require a complete called-keyed
        reply to a successful query for this exact pending over; consume that
        query before retrying so repeated audio cannot spend another retry.
        """
        if not self._caller_over_nak_fresh() or len(buf) < _SESSION_NEED:
            return False
        kind = VF.SESSION_OVER_NAK
        expected = np.asarray(self._burst_tones(self.called, kind))
        heard, at = _payload_fit(buf, kind, expected, track, self._band)
        if (at < 0 or at + _span(kind) > len(buf)
                or not np.array_equal(heard[1:], expected[1:])):
            return False
        if not self._caller_over_nak_fresh():
            return False
        self._answer_query_for = None
        self._reset_answer_search()
        self.io.log(f'rx {kind.name} — {self.caller} did not read our over')
        self._retry_data_over(peer_asked=True, adapt=True, nak_step=2)
        return True

    def _caller_step_answer_due(self) -> bool:
        """A high speed capable caller's 32-symbol answer may stand for its
        continue unasked: it keys one at our first over  [_tx_over_response]."""
        return (self.bw == '500' and self.role == 'responder' and self._link_high_speed
                and self.state is VaraState.CONNECTED and self.turn == _TURN_OURS
                and self._tx_pending is not None
                and not _phy.over_is_last(self._tx_pending[0], self.caller))

    def _caller_answer_open(self) -> bool:
        return self._caller_query_answer_fresh() or self._caller_step_answer_due()

    def _take_caller_query_answer(self, buf, track) -> bool:
        """A complete caller answer, solicited or the one a high speed capable
        caller keys unasked, names the continue's rate."""
        if not self._caller_answer_open() or len(buf) < _SESSION_NEED:
            return False
        for frame, kind in _CALLER_QUERY_ANSWERS.items():
            expected = np.asarray(self._burst_tones(self.called, kind))
            heard, at = _payload_fit(buf, kind, expected, track, self._band)
            # On the terms the caller reads the answerer's 288 forms on: every
            # payload tone that came through clear is exact, twenty of them at
            # least, and the last among them  [_peer_intermediate_query_answer].
            # All 31 exact read 2 of 20 at -17 dB on simulated air.
            clear = heard[1:] >= 0
            if (at < 0 or at + _span(kind) > len(buf) or clear.sum() < 20
                    or not clear[-1]
                    or not np.array_equal(heard[1:][clear], expected[1:][clear])):
                continue
            if not self._caller_answer_open():
                return False
            pending = self._tx_pending
            self._answer_query_for = None
            self._reset_answer_search()
            self._continue_frame = (pending, frame)
            self.io.log(f'rx caller 32-symbol answer frame {frame} — outstanding DATA heard')
            self._took_over_continue()
            return True
        return False

    def _release_ask_at(self) -> float | None:
        """When a lost final handover is next asked after, or None: one idle
        cadence behind the last progress  [see _recover_caller_release]."""
        if not (self.role == 'responder' and self.bw == '500' and self.chat and self._txq
                and self._tx_pending is None and self._answer_owed == _OWED_RELEASE
                and self.turn in (_TURN_PEER, _TURN_ASKED)
                and self._over_answer is not None and not self._owed_block
                and self._held_answer is None and self._close_asked_at is None
                and self._release_asks < _TURN_MAX_ASK):
            return None
        return max(self._progress_at + _IDLE_POLL_S, self._ask_not_before)

    def _release_ask_clear(self) -> bool:
        quiet = self._band_quiet_s()
        return ((quiet is None or quiet >= _ANSWER_HELD_S)
                and not getattr(self.io, 'receiving', False))

    def _recover_caller_release(self) -> bool:
        """Ask again for a lost final handover; never infer a grant from silence.

        VA7RMM 2026-10-25: the caller's drained frame faded after our final
        answer. Queued text waited until the close's short request solicited a
        fresh drained frame. Use that request for queued DATA too, after the
        normal idle interval, preserving the receive debt until a grant arrives.
        """
        ask = self._release_ask_at()
        now = time.monotonic()
        if ask is None or now < ask or not self._release_ask_clear():
            return False
        self._ask_not_before = now + _IDLE_POLL_S
        if not self._send_burst(VF.SESSION_TURN_REQUEST_RESPONDER_SHORT):
            return False
        self.turn = _TURN_ASKED
        self._release_asks += 1
        self.io.log(f'caller release missing — requested the turn for queued DATA '
                    f'({self._release_asks}/{_TURN_MAX_ASK}); waiting for a fresh grant')
        return True

    def _answerer_tick(self) -> None:
        if self._held_answer is not None:
            self._release_held_answer(0, clock=True)
            return
        if self._service_query_ask():
            return
        if getattr(self.io, "receiving", False):
            return
        if self._ack_unheard() and time.monotonic() - self._acked_at[1] >= _ACK_UNHEARD_S:
            self.io.log(f"nothing from {self.caller} in {_ACK_UNHEARD_S:.0f} s behind our "
                        "connected-ack — the caller never confirmed the link; closing it, "
                        f"{len(self._txq)} block(s) still queued")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return
        if self.bw in ('2300', '2750') and self._ack_unheard():
            now = time.monotonic()
            if now >= self._ack_turn_ask_at:
                kind = VF.for_bw(VF.SESSION_TURN_REQUEST_RESPONDER, self.bw)
                if self._send_burst(kind):
                    self._ack_turn_asked = True
                # The peer's cadence, and never less than its listening gap behind
                # our unkey: an ask that reception delayed must not be followed
                # at once by the next one, across the caller's answer.
                gap = _ACK_UNHEARD_ASK_REPEAT_S - _span(kind) / MK.FS
                self._ack_turn_ask_at = max(self._ack_turn_ask_at + _ACK_UNHEARD_ASK_REPEAT_S,
                                            time.monotonic() + gap)
            return
        if self._chat_ack_repeats():
            if time.monotonic() >= self._ack_turn_ask_at:
                self._tx_connected_ack()
                self._ack_turn_ask_at = max(self._ack_turn_ask_at + _CHAT_ACK_REPEAT_S,
                                            time.monotonic() + _CHAT_ACK_REPEAT_S - _POLL_MIN / MK.FS)
            return
        # Before the window's first DATA — an over owed, granted or NAKed, or an
        # empty turn handed back — only the caller's silence ends the link: VARA HF
        # times out 60 s after the peer's last frame whoever holds the turn.
        # The setup greeting has its own cap.
        before = self._rx_window.before_data
        since = time.monotonic() - (max(self._progress_at, self._peer_heard_at) if before
                                    else self._progress_at)
        if ((not before or self._setup_greeting_at is None)
                and since >= _ANSWERER_SILENCE_S):
            self._recovery_report('closing')
            self.io.log(f"nothing from {self.caller} for "
                        f"{time.monotonic() - self._progress_at:.0f} s — closing the link, "
                        f"{len(self._txq)} block(s) still queued")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return
        if self._tx_pending is not None:
            due = self._answer_query_due_in()
            if due is not None and due <= 0:
                self._query_answerer_over()
        elif self._recover_caller_release():
            pass
        elif self._holding_idle():
            self._idle_poll()
        elif self._released_form is not None and self._txq and self.turn != _TURN_OURS:
            self._ask_answerer_turn()
        else:
            ask = self._quiet_peer_ask_due_at()
            if ask is not None and time.monotonic() >= ask:
                if self._ask_answerer_turn(not_before=ask):
                    kind = VF.for_bw(VF.SESSION_TURN_REQUEST_RESPONDER, self.bw)
                    gap = _ACK_UNHEARD_ASK_REPEAT_S - _span(kind) / MK.FS
                    self._quiet_peer_ask_at = max(ask + _ACK_UNHEARD_ASK_REPEAT_S,
                                                  self._unkeyed_at + gap)

    def _quiet_peer_ask_due_at(self) -> float | None:
        if not (self.role == 'responder' and self.state is VaraState.CONNECTED
                and not self._chat_profile
                and self._released_form is None and self.turn in (_TURN_PEER, _TURN_ASKED)
                and self._txq and self._tx_pending is None and self._answer_owed is None
                and self._held_answer is None and self._close_asked_at is None
                and not self._release_owed and self._poll_at is None
                and self._rx_resend is None and not self._nak_data_due
                and not self._ack_unheard() and not getattr(self.io, 'receiving', False)):
            return None
        # VARA HF (2026-08-30, BW2300) asks 0.18 s after queueing, 8.8 s after unkey;
        # 2026-09-16 setup supports the 5.7 s first delay; 20260826T191653Z
        # supports 3.64 s start-to-start repeats. Peer-over debt holds every ask
        # [test_bw500_unread_retry_1021]. CHAT-on is excluded: queued data gets idle
        # (VE6DNL recording 20261024T151004Z, query with data queued).
        if self.turn == _TURN_ASKED and self._quiet_peer_ask_at is not None:
            kind = VF.for_bw(VF.SESSION_TURN_REQUEST_RESPONDER, self.bw)
            gap = _ACK_UNHEARD_ASK_REPEAT_S - _span(kind) / MK.FS
            return max(self._quiet_peer_ask_at, self._unkeyed_at + gap)
        return self._unkeyed_at + _ACK_UNHEARD_ASK_FIRST_S

    def data_retry_due_in(self) -> float | None:
        """Time until the outstanding DATA answer needs recovery, or None.

        Its own clock rather than the idle cadence's  [see ``_OVER_RETRY_S``].
        None wherever `idle_keepalive` would do something else with the tick: a
        deferred answer, an owed release, a turn that is not ours, or the budget
        that closes a link nobody is answering on, which stays that method's to
        spend. None too while a final-answer query has a reply window open, so the
        solicitation this would otherwise repeat gets the 2 s it was measured with.
        """
        if (self._tx_pending is None or self._intermediate_answer_candidate()
                or self._final_ack_candidate()
                or self._over_keyed_at is None
                or self.state is not VaraState.CONNECTED
                or self.role != "initiator"
                or self.turn != _TURN_OURS
                or self._held_answer is not None or self._release_owed
                or self._since_progress >= _MAX_WITHOUT_PROGRESS
                or self._final_query_fresh()):
            return None
        return self._due_in(self._over_keyed_at + _OVER_RETRY_S)

    def retry_data_over(self) -> bool:
        """Driver entry: call when due and the transport is not receiving.

        The clock moves even on a refused query to avoid a tight retry loop.
        The legacy return value counts DATA repeats only; timeout recovery now
        solicits feedback or closes, and never authorizes such a repeat.
        """
        due = self.data_retry_due_in()
        if due is None or due > 0 or not self._answer_scan_clear():
            return False
        before = self._tx_retries
        self._retry_data_over(final_query=True)
        self._over_keyed_at = time.monotonic()
        if self._tx_retries == before:
            return False
        self._since_progress += 1
        self.idle_keyed += 1
        return True

    def _probe_intermediate_answer(self) -> bool:
        """Ask for state without replaying DATA or retiring any pending bytes."""
        if (not self._intermediate_answer_candidate()
                or self._query_window_open()
                or self._intermediate_query_attempts >= self._query_budget()):
            return False
        pending = self._tx_pending
        # Every successfully keyed full DATA frame, including a NAK retry,
        # advances phase. Repeated queries and refused writes retain it.
        if self.bw == "500":
            # VARA HF CHAT ON at record 4 uses the full query even first;
            # the short first query is measured at the higher records.
            full = self._intermediate_query_attempted or (self.chat and pending[2] == 4)
            kind = (VF.SESSION_INTERMEDIATE_ANSWER_QUERIES if full
                    else VF.SESSION_ANSWER_QUERIES_SHORT)[(self._delivery_keyed - 1) % 2]
        else:
            kind = VF.SESSION_INTERMEDIATE_ANSWER_QUERIES[
                (self._full_keyed + self._query_retry_phase - 1) % 2]
        self._intermediate_query_for = None
        self._intermediate_query_attempted = True
        self._intermediate_query_at = time.monotonic()
        if not self._send_burst(kind):
            self.io.log(f"intermediate query refused — retaining {self._pending_context()}")
            return False
        self._intermediate_query_for = pending
        self._intermediate_query_at = time.monotonic()
        self._intermediate_query_samples = 0
        self._intermediate_query_attempts += 1
        self._reset_answer_search()
        self._since_progress += 1
        self.idle_keyed += 1
        self.io.log(f"intermediate query {self._intermediate_query_attempts}/"
                    f"{self._query_budget()} ({kind.seed_off}/{kind.preadv}) — "
                    f"retaining {self._pending_context()}")
        return True

    def _query_budget(self) -> int:
        budget = _BW500_QUERY_MAX if self.bw == "500" else _FINAL_QUERY_MAX
        return min(budget, _CHAT_QUERY_MAX) if self.chat else budget

    def _query_window_open(self) -> bool:
        """Whether the last query's reply window still bars the next query."""
        if self.bw != "500":
            return self._intermediate_query_fresh()
        return (self._intermediate_query_open()
                and 0 <= time.monotonic() - self._intermediate_query_at < _BW500_QUERY_GAP_S)

    def _intermediate_query_fresh(self) -> bool:
        return (self._intermediate_query_open()
                and 0 <= time.monotonic() - self._intermediate_query_at <= 4.5
                and self._intermediate_query_samples <= 4.5 * MK.FS)

    def _intermediate_query_open(self) -> bool:
        return (self._intermediate_answer_candidate()
                and self._intermediate_query_for is not None
                and self._intermediate_query_for == self._tx_pending)

    def _query_turn_idle_candidate(self) -> bool:
        """A fresh query of the final over of one measured CHAT delivery."""
        return (self.bw == "500" and self.chat and self._intermediate_query_fresh()
                and self._tx_pending[2] in (2, 4, 5)
                and _phy.over_is_last(self._tx_pending[0], self.caller))

    def _peer_query_turn_idle(self, samples, track=None) -> bool:
        """A solicited idle confirms the final over and the peer holding the turn.

        VARA HF caller, 2026-10-24: after its record-4 final DATA and
        60/683 query, both KE8PLM's native 1078/63 and the generated frame
        retire BUFFER and draw 60/1241. Silence repeats the query instead.
        Scope this to that final short over, not an unacknowledged full record.
        Later host writes may be queued behind it: settlement credits only the
        pending over and leaves those later deliveries untouched.

        N3MEL, 2026-10-24: the same caller-keyed 1078/63 follows queries of
        our record-2 seven-byte close (29 exact clear payload tones and a
        complete tail). Restricting this transition to record 4 left that
        acknowledged close pending through fifteen queries with no accepted reply.

        W0TRM, 2026-10-25: the same idle (32 exact tones) followed queries of
        our record-5 final over. A queued farewell must not exclude that ACK
        or inherit its delivery credit.
        """
        if not self._query_turn_idle_candidate() or len(samples) >= _DATA_OVER_MIN:
            return False
        return self._peer_turn_idle_frame(samples, track, wake=True)

    def _peer_turn_idle_frame(self, samples, track=None, *, wake=False) -> bool:
        """Complete caller-keyed 1078/63, with the existing exact-tone guard."""
        kind = VF.for_bw(VF.SESSION_TURN_IDLE_RESPONDER, self.bw)
        tones = np.asarray(VF.handshake_tones(self.caller, kind))
        heard, at = _payload_fit(samples, kind, tones, track, self._band)
        clear = heard[1:] >= 0
        if clear.sum() < 20 or np.any(heard[1:][clear] != tones[1:][clear]):
            return False
        held = len(samples) - at - _span(kind)
        if held < _ANSWER_HELD_S * MK.FS:
            if wake:
                self._wake_answer_scan(int(np.ceil(_ANSWER_HELD_S * MK.FS - held)))
            return False
        return bool(clear[-1] and self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS)

    def _peer_setup_turn_idle(self, samples) -> bool:
        return (self.connect_setup_pending and self.chat and self.bw == "500"
                and not self.mfsk_only and len(samples) < _DATA_OVER_MIN
                and self._peer_turn_idle_frame(samples))

    def _peer_setup_poll(self, samples) -> bool:
        """The called station's frame-1 idle poll, keyed to our call, whole
        in ``samples`` and ended no more than a grant's freshness ago.

        W0TRM, 2026-11-08: its answer to our level-4 link-setup did not reach
        us, and it went on polling every 3.0 s from 3.1 s after the setup's
        last sample, a peer holding the turn of a link it had taken up. The
        connected-ack's window does not bound this frame: its tail names our
        call, so it is ours whenever it comes."""
        if (not self.connect_setup_pending or self.mfsk_only or self.bw != "500"
                or not _POLL_MIN <= len(samples) < _DATA_OVER_MIN):
            return False
        power = _band_power(np.asarray(samples, dtype=np.float64), self._band, self._grid)
        poll, answer = (VF.control_bursts(self.caller, self.bw, f)[1] for f in (1, 0))
        score, at = _frame_fit(power, poll, self._band, self._peer_shift)
        if score < _BURST_MATCH or score <= _frame_score(power, answer, self._band,
                                                         self._peer_shift):
            at = self._soft_read(power, poll)
        if (at is None or at < 0 or not _ANSWER_HELD_S * MK.FS
                <= len(samples) - at - _POLL_MIN
                or self._fresh_held(len(samples) - at - _POLL_MIN) > _GRANT_FRESH_S * MK.FS):
            return False
        # Its last pair stands and the channel behind it is quiet: the frame
        # has ended, and keying behind it does not key over the peer.
        first = at // _ACK_GRID
        last = first + int(np.rint(((VF.CONNECTED_ACK_NSYM - 1) * MK.HOP
                                    + MK._WOFF) / _ACK_GRID))
        after = (at + _POLL_MIN) // _ACK_GRID + 1
        if after >= len(power):
            return False
        cols = np.asarray(poll[-1]) + self._peer_shift - self._band[0]
        tail = power[after:]
        peaks = tail.max(1) / (np.median(tail, 1) + 1e-30)
        suffix = peaks[int(-_ANSWER_HELD_S * MK.FS) // _ACK_GRID:]
        if not (power[last, cols].min() > _POLL_TAIL * np.median(power[last])
                and np.median(peaks) < _POLL_FLAT and suffix.max() < _POLL_ROW_FLAT):
            return False
        # The rows' windows taper the newest samples away. The hold is read
        # in the channel 5 ms at a time through a causal filter; the newest
        # 15 ms, which that filter's 8.3 ms delay leaves part-read, unwindowed
        # as well.
        edge = int(_POLL_EDGE_S * MK.FS)
        hold = int(_ANSWER_HELD_S * MK.FS) // edge
        x = np.asarray(samples[at + _POLL_MIN:], dtype=np.float64)
        x = x[len(x) % edge:]
        y = oaconvolve(x, _setup_query_filter(), mode='full')[:len(x)] ** 2
        held = y.reshape(-1, edge).mean(1)
        hz = np.fft.rfftfreq(edge, 1 / MK.FS)
        spectra = np.abs(np.fft.rfft(x.reshape(-1, edge), axis=1)) ** 2
        raw = spectra[:, np.abs(hz - 1500) <= 250].sum(1)
        return bool(held[-hold:].max() <= _POLL_EDGE * np.median(held)
                    and raw[-_POLL_UNFILTERED:].max() <= _POLL_NEWEST * np.median(raw))

    def _took_setup_turn_idle(self, said: str = "turn-idle-responder") -> None:
        # VARA HF caller, K0EPI controls 2026-10-24: this named idle after a
        # transmitted setup completes the link and draws 60/1241, not confirm.
        # No DATA has been acknowledged; preserve any queued host payload.
        # The idle poll is the same state keyed the other way, answered alike.
        self._reset_stream()
        self.io.log(f"rx {said} from {self.called} after link setup — CONNECTED")
        self._connected(confirm=False)
        # Preserve the negotiated first-over reader established by _connected:
        # the peer may next key DATA above the base levels without another setup.
        self._hand_turn_over()
        self._send_burst(VF.SESSION_KEEPALIVE_B)

    def _took_query_turn_idle(self) -> None:
        """Retire only the positively acknowledged final over, then answer idle."""
        if not self._query_turn_idle_candidate():
            return
        self._handover_unheard = False
        self.io.log(f"rx turn-idle-responder from {self.called} after our final query — "
                    f"acknowledged {self._pending_context()}; peer holds the turn")
        self._close_echo_window()
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        self._settle_host_payload()
        self._last_tx_level = _phy.host_level(self.bw, self._tx_pending[2])
        self._tx_pending = None
        self._tx_recovering = False
        self._tx_retries = 0
        self._intermediate_query_for = None
        self._reset_final_ack_recovery()
        self._hand_turn_over()
        self._release_owed = False
        # The ACK already settled delivery. A refused keepalive must not turn
        # it into another DATA retransmission, as with an ordinary peer poll.
        self._send_burst(VF.SESSION_KEEPALIVE_B)

    def _peer_intermediate_query_answer(self, samples, track=None, *,
                                        whole: bool = False) -> bool:
        """Called-keyed query ACK with a complete tail and bounded payload errors.

        BW500 requires >=20 clear payload tones, all exact; BW2300/2750 require
        >=15 exact payload tones with at most two wrong clear tones.

        A VARA HF peer acknowledged an intermediate DATA that reached its host with this
        frame after its ordinary eight-symbol continue went unread. The live
        KC9GHZ query answer has 26 exact clear payload symbols. This recognizer
        is reachable only after our successful query for the same pending body;
        neither an unsolicited turn request nor a final-short answer qualifies.

        ``whole`` is the next query's last look at audio held since this one
        [see _held_answer_read]: the frame need only have ended inside the
        reply window, and its last symbol may be unclear.
        """
        self._matched_intermediate_answer = None
        self._intermediate_answer_wait_samples = 0
        if not (self._intermediate_query_open() if whole
                else self._intermediate_query_fresh()):
            return False
        if self._link_high_speed:
            kinds = list(_QUERY_ANSWERS.values())
        else:
            kinds = [VF.SESSION_INTERMEDIATE_QUERY_ANSWER]
            if (self._retried_low()
                    or (self.bw != "500" and self.tx_level is None
                        and self._tx_recovery_levels)):
                kinds += [VF.SESSION_RETRY_QUERY_ANSWER, VF.SESSION_RETRY_QUERY_ANSWER_B]
            # 288/311 acknowledges DATA and selects a lower next record. Observed
            # VARA HF caller behaviour holds with four blocks still queued; it is
            # not restricted to a short closing boundary.
            if (self._can_accept_downshift()
                    or (len(self._txq) == 1
                        and len(self._txq[0]) < len(self._tx_pending[0]) - 1)):
                kinds.append(VF.SESSION_RESPONDER_OVER_ANSWER)
        for template in kinds:
            kind = VF.for_bw(template, self.bw)
            tones = np.asarray(VF.handshake_tones(self.called, kind))
            heard, at = _payload_fit(samples, kind, tones, track, self._band)
            clear = heard[1:] >= 0
            held = len(samples) - at - _span(kind)
            matches = int(((heard[1:] == tones[1:]) & clear).sum())
            wrong = int(clear.sum()) - matches
            # test_query_answer_floor measures off-air best fits <=9 exact
            # and other responder frames <=8 (all three BWs, clean to -15 dB).
            # The -10 dB BW2300 Xara query replies have 15-20 exact, 0-2 wrong.
            # At the wide BWs, fifteen exact with at most two wrong keeps six
            # tones of margin. BW500 retains its twenty-clear, all-exact floor.
            fits = (matches >= 15 and wrong <= 2 if self.bw in ("2300", "2750")
                    else matches >= 20 and wrong == 0)
            if fits and held < 0:
                # A scan just before the final symbol must resume at its tail.
                # The ordinary half-second stride can next see a complete reply
                # only after the half-second freshness window has expired.
                wait = int(np.ceil(-held))
                if (not self._intermediate_answer_wait_samples
                        or wait < self._intermediate_answer_wait_samples):
                    self._intermediate_answer_wait_samples = wait
            # Alignment is fitted on the payload; the independently unaligned
            # lead must not veto an otherwise complete called-keyed reply.
            if fits and whole and 0 <= held and (
                    self._intermediate_query_samples - held <= 4.5 * MK.FS):
                self._matched_intermediate_answer = (self._tx_pending, kind)
                return True
            if fits and clear[-1] and 0 <= held and self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS:
                self._matched_intermediate_answer = (self._tx_pending, kind)
                return True
        return False

    def _took_intermediate_query_answer(self, *, whole: bool = False) -> None:
        # Revalidate immediately before retirement: a bracket replay or another
        # callback must not apply this answer to the next distinct pending body.
        if not (self._intermediate_query_open() if whole
                else self._intermediate_query_fresh()):
            return
        match = self._matched_intermediate_answer
        kind = match[1] if match and match[0] == self._tx_pending else None
        if not self._link_high_speed and self.bw == "500" and kind == VF.for_bw(
                VF.SESSION_RETRY_QUERY_ANSWER, self.bw):
            self._retry_returns_to_base()
        name = (f"{kind.name} ({kind.seed_off}/{kind.preadv})" if kind
                else "solicited intermediate answer")
        self.io.log(f"rx {name} — acknowledged {self._pending_context()}")
        self._matched_intermediate_answer = None
        frame = (kind.preadv - 1) // 62 if kind is not None else None
        if frame is not None and (self._link_high_speed
                                  or (self.bw != "500" and frame in (4, 6))):
            self._continue_frame = (self._tx_pending, frame)
            self._took_over_continue()
            return
        if kind == VF.for_bw(VF.SESSION_RESPONDER_OVER_ANSWER, self.bw):
            self._lower_acked_delivery()
        self._took_control_burst(continue_reply=True)

    def _retried_low(self) -> bool:
        """The pending over is the two-step retry an over-NAK draws."""
        return (self.tx_level is None and self._tx_retries > 0
                and self._tx_pending is not None
                and self._tx_pending[2] == _phy.base_level(self.bw) - 2)

    def _retry_returns_to_base(self) -> None:
        """Re-cut a BW500 retry's held remainder whole at base, keeping its close.
        Later host writes stay separate."""
        count = len(self._tx_recovery_levels)
        if count:
            delivery, take = b"".join(self._txq[:count]), self._tx_payload_size()
            queue = [delivery[i:i + take] for i in range(0, len(delivery), take)]
            if not queue or len(queue[-1]) == take:
                queue.append(b"")
            self._txq = queue + self._txq[count:]
            self._tx_recovery_levels.clear()

    def _can_accept_downshift(self) -> bool:
        """Measured wideband ACK/downshift with a complete queued delivery."""
        if (self.bw not in ("2300", "2750") or self.tx_level not in (None, 4)
                or self._tx_pending is None or not self._txq
                or self._tx_pending[2] not in _RX2300.INDEX_LEVELS_BW[self.bw]):
            return False
        capacity = len(self._tx_pending[0]) - 1
        return any(len(block) < capacity for block in self._txq)

    def _lower_acked_delivery(self) -> None:
        """Retain only unsent bytes, repacked for the acknowledged speed change.

        Both generated 288/311 and KC9GHZ's September 20 native reply made
        a VARA HF caller retire 89 pending bytes and send the next 47 at record 102.
        Later host writes remain separate deliveries and keep their own plan.
        """
        if not self._can_accept_downshift():
            return
        capacity = len(self._tx_pending[0]) - 1
        stop = next(i + 1 for i, b in enumerate(self._txq) if len(b) < capacity)
        delivery = b"".join(self._txq[:stop])
        lower = _phy.lower_level(self.bw, self._tx_pending[2])
        take = _phy.body_size(self.bw, lower) - 1
        queue = [delivery[i:i + take] for i in range(0, len(delivery), take)]
        if not queue or len(queue[-1]) == take:
            queue.append(b"")
        self._txq = queue + self._txq[stop:]
        self._tx_recovery_levels = [lower] * len(queue) + self._tx_recovery_levels[stop:]
        self._tx_recovering = True
        self.io.log(f"peer requested record {lower} after ACK — "
                    f"{len(delivery)} unsent bytes repacked into {len(queue)} blocks")

    def _data_nak_fresh(self, kind) -> bool:
        """DATA rejection with its complete delivery in hand: a full over needs
        the delivery's boundary queued behind it, and a short final over is its
        own  [doc 28]."""
        if (self.state != VaraState.CONNECTED
                or self.role != "initiator" and not self._link_high_speed
                or self.turn != _TURN_OURS or self.bw not in ("500", "2300", "2750")
                or self.tx_level is not None or self._tx_pending is None):
            return False
        if self._tx_pending[2] not in self._level_keys():
            return False
        body = self._tx_pending[0]
        if (len(body) != _phy.body_size(self.bw, self._tx_pending[2])
                or not (_phy.over_is_last(body, self.caller)
                        or any(len(block) < len(body) - 1 for block in self._txq))):
            return False
        if (kind == VF.for_bw(VF.SESSION_DATA_NAK_QUERY, self.bw)
                and self._intermediate_query_fresh()):
            return True
        # N0XYZ also sends 288/63 directly after rejected DATA. An expired
        # query cannot borrow this direct window: attempted queries exclude it.
        return (not self._intermediate_query_attempted
                and self._pending_answer_at is not None
                and 0 <= time.monotonic() - self._pending_answer_at <= 4.5)

    def _peer_data_nak(self, samples, track=None) -> bool:
        """Called-keyed negative feedback, held past its complete frame interval."""
        self._matched_data_nak = None
        self._data_nak_wait_samples = 0
        if len(samples) >= _DATA_OVER_MIN:
            return False
        if self.role == "initiator" and self._data_nak_fresh("session-data-pair-nak"):
            at = self._peer_nak_at(samples, track)
            if at is None:
                at = self._held_nak_at(samples)
            if at is not None:
                held = len(samples) - at - 8 * MK.HOP
                if 0 <= held < .06 * MK.FS:
                    self._data_nak_wait_samples = int(np.ceil(.06 * MK.FS - held))
                elif .06 * MK.FS <= held and self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS:
                    self._matched_data_nak = (self._tx_pending, self._pending_answer_at,
                                              "session-data-pair-nak")
                    return True
        for template in (VF.SESSION_DATA_NAK_SHORT, VF.SESSION_DATA_NAK_QUERY):
            kind = VF.for_bw(template, self.bw)
            if not self._data_nak_fresh(kind):
                continue
            tones = np.asarray(VF.handshake_tones(self.called, kind))
            heard, at = _payload_fit(samples, kind, tones, track, self._band)
            clear = heard[1:] >= 0
            held = len(samples) - at - _span(kind)
            if not (clear.sum() >= (13 if kind.n_payload == 15 else 20)
                    and np.all(heard[1:][clear] == tones[1:][clear])):
                continue
            # W1HPC 2026-10-25 repeatedly answered our query with all 29
            # leading payload tones exact and the final two erased. Identity
            # and turnaround completion are separate: a clear final tone is
            # not required to identify this strongly matched solicited NAK,
            # but the full nominal frame plus guard must still have elapsed.
            # This never grants positive delivery credit. Other bandwidths,
            # direct replies, shorter prefixes and any wrong clear tone retain
            # their existing acceptance rules.
            erased_tail = (self.bw == '500'
                           and kind == VF.for_bw(VF.SESSION_DATA_NAK_QUERY, self.bw)
                           and self._intermediate_query_fresh()
                           and np.array_equal(heard[1:-2], tones[1:-2]))
            tail = bool(clear[-1] or erased_tail)
            if held < 0 or tail and held < .06 * MK.FS:
                # Named before its tail, or just after it: wake past the tail
                # guard rather than on the half-second stride, which can read
                # a direct NAK only after the query deadline has keyed over it.
                self._data_nak_wait_samples = int(np.ceil(.06 * MK.FS - held))
            elif tail and self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS:
                self._matched_data_nak = (self._tx_pending, self._pending_answer_at, kind)
                return True
        return False

    def _data_nak_level(self, missing: bool = False) -> int:
        level = self._tx_pending[2]
        if self._link_high_speed:
            start, failures, run = self._tx_resend or (
                _phy.host_level(self.bw, level), (), self._tx_climb[0])
            failures += (missing,)
            host = _resend_level(self.bw, start, failures, run,
                                 steep=bool(self._peer_steep))
            return _phy.level_key(self.bw, min(host, _phy.tx_ceiling(self.bw)))
        return 0 if self.bw == "500" else _phy.lower_level(self.bw, level)

    def _took_data_nak(self) -> None:
        match = self._matched_data_nak
        if (match is None or match[:2] != (self._tx_pending, self._pending_answer_at)
                or not self._data_nak_fresh(match[2])):
            self._matched_data_nak = None
            return
        self._handover_unheard = False
        kind = match[2]
        label = kind if isinstance(kind, str) else f"{kind.name} ({kind.seed_off}/{kind.preadv})"
        level = self._data_nak_level()
        self.io.log(f"rx {label} — NAK; retaining {self._pending_context()}, "
                    f"retrying at record {level}")
        self._close_echo_window()
        try:
            self._retry_data_over(peer_asked=True, adapt=True, nak_step=1)
        finally:
            self._matched_data_nak = None

    def _nak_repacketization(self, step: int = 2) -> tuple[tuple[bytes, int, int], list[bytes], list[int]] | None:
        """Prepare a measured NAK retry without committing any bytes.

        Preserve delivery boundaries, explicit TX levels and unconfirmed data.
        """
        answerer = self.role == "responder"
        final = (_phy.over_is_last(self._tx_pending[0], self.caller) if step == 1
                 else ((self.bw == "2300" or self._link_high_speed) and self._final_ack_candidate()
                       and self._final_query_fresh())
                 or ((answerer or self.bw == "500")
                     and _phy.over_is_last(self._tx_pending[0], self.caller)))
        if step == 1:
            match = self._matched_data_nak
            if (match is None or match[:2] != (self._tx_pending, self._pending_answer_at)
                    or not self._data_nak_fresh(match[2])):
                return None
        elif not (final or answerer or self._intermediate_query_fresh()):
            return None
        if (self.tx_level is not None
                or (step != 1 and not final and not answerer
                    and not self._intermediate_answer_candidate())):
            return None
        body, over, level = self._tx_pending
        capacity = _phy.body_size(self.bw, level) - 1
        # A whole-over NAK rejects both frames of a pair. Keep its identity
        # intact while checking authorization and preparing the retry: splitting
        # it here invalidates the matched NAK and changes pending ownership even
        # if the transport subsequently refuses the transmission.
        payload = b"".join(self._tx_payload(b) for b in self._over_bodies(body))
        # A short final already contains the complete delivery boundary.
        stop = (0 if final else next((i + 1 for i, block in enumerate(self._txq)
                                     if len(block) < capacity), None))
        if stop is None:
            return None  # No complete delivery boundary to preserve.
        delivery = payload + b"".join(self._txq[:stop])
        if self._link_high_speed:
            lower = self._data_nak_level(missing=step != 1)
        elif step == 1 or self.bw == "500":
            lower = self._data_nak_level()
        else:
            lower = _phy.lower_level(self.bw, level, step)
        take = _phy.body_size(self.bw, lower) - 1
        remainder = delivery[take:]
        # The lower record holds through this delivery. A speed limited wide link has
        # no ladder of its own; it follows the high speed one, 4 -> 2 -> 1
        # -> 1 on missing DATA (2026-10-20, resend ladders).
        queue = [remainder[i:i + take] for i in range(0, len(remainder), take)]
        if len(delivery) >= take and (not queue or len(queue[-1]) == take):
            queue.append(b"")
        field = self._fit_field(lower, len(remainder))
        retry = self._tx_body(delivery[:take], tail=field,
                               level=self._close_byte(),
                               body_len=_phy.body_size(self.bw, lower))
        return (retry, over, lower), queue + self._txq[stop:], [lower] * len(queue)

    def _retry_data_over(self, *, final_query: bool = False,
                         peer_asked: bool = False, adapt: bool = False,
                         nak_step: int = 2) -> None:
        """Solicit missing feedback; repeat DATA only for a decoded peer NAK.

        A timeout does not say whether the peer received the block. A state
        query retains it until positive feedback arrives. Unsupported recovery
        and exhausted query budgets close with delivery unconfirmed.
        A qualified DATA NAK can repacketize the current delivery into its
        measured lower retry. Other NAKs retain the original geometry.
        A transport refusal spends no transmit budget.

        ``peer_asked`` is a NAK the peer keyed rather than a timeout of ours, and
        it resends even where host retries are disabled: the budget still bounds
        it, and a keyed ask is not the silence that gate guards against  [see
        :meth:`_took_responder_nak`].
        """
        if self._tx_pending is None:
            return
        if self.state != VaraState.CONNECTED:
            return
        if not peer_asked:
            if self._final_ack_candidate():
                self._query_final_answer()
                return
            if self._intermediate_answer_candidate():
                if (self._query_window_open()
                        or self._intermediate_query_attempts < self._query_budget()):
                    self._probe_intermediate_answer()
                    return
            self.io.log("DATA answer unconfirmed — closing without blind DATA "
                        f"retransmission; retaining {self._pending_context()}")
            if self.role == "initiator":
                self._recording_reason = 'inactivity or recovery budget exhausted'
                self.disconnect()
            else:
                self._disconnected('answer unconfirmed')
            return
        # Shared by solicited and unsolicited NAKs. Consume before attempting
        # playback: a refused retry has not created a new keying to reject.
        self._short_nak_keying = (self._tx_pending[1], self._delivery_keyed)
        if self._tx_retries >= _OVER_RETRY_MAX:
            self.io.log("DATA over retry budget exhausted — closing with "
                        f"delivery unconfirmed; {self._pending_context()}")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return
        replacement = self._nak_repacketization(nak_step) if adapt else None
        body, over, level = replacement[0] if replacement else self._tx_pending
        bodies = [body] if replacement else self._over_bodies(body)
        self._final_query_for = self._final_ack_confirmed = None
        self._intermediate_query_for = None
        lead = self._over_lead()
        audio = self._render_over(bodies, over, level, lead)
        if audio is None:
            return
        self._key(True)
        keyed_at = time.monotonic()
        try:
            sent = self._transmit_audio(audio, packet_kind="data", level=level, modulation=_phy.tx_modulation(self.bw, level), over_id=over, retry=True)
            if sent:
                playback_end = self._tx_playback_end(keyed_at, len(audio))
        finally:
            self._key(False)
        if sent:
            # Some transports queue playback without advancing monotonic time.
            # Even then, another NAK cannot precede the rendered DATA's end.
            self._short_nak_unkeyed_at = playback_end
            self._commit_lead(lead)
            self._bind_text_over(bodies)
            if replacement is not None:
                self._tx_pending, self._txq, self._tx_recovery_levels = replacement
                self._tx_pair = None
                self._tx_recovering = True
                if self.bw == "500" or self._link_high_speed:
                    self._rec500 = level
                if self._link_high_speed:
                    start, failures, run = self._tx_resend or (
                        _phy.host_level(self.bw, level), (), self._tx_climb[0])
                    self._tx_resend = (start, failures + (nak_step != 1,), run)
                    self._tx_requested = _resend_level(
                        self.bw, *self._tx_resend,
                        steep=bool(self._peer_steep))
                    self._tx_climb = (0, self._tx_requested)
                self.io.log(f"NAK recovery repacketized at record {level}: "
                            f"{len(body) - 1} bytes pending, remaining bytes queued")
            self._tx_retries += 1
            self._delivery_keyed += 1
            if not _phy.over_is_last(body, self.caller):
                # A VARA HF sender toggles the query phase after a keyed full retry
                # too. Keep this separate from the sender's rate-ladder index.
                self._query_retry_phase ^= 1
            # A NAK-requested retry has its own reply window. The previous
            # query's deadline may already have elapsed during DATA playback.
            self._pending_answer_at = self._over_keyed_at = time.monotonic()
            # A keyed retry is a new frame and owns a new query budget, as a
            # new over does; _OVER_RETRY_MAX bounds the whole.
            self._intermediate_query_attempted = False
            self._intermediate_query_attempts = 0
            self._reset_final_ack_recovery()
            self._keyed_bodies.add(body)
            self.io.log(f"retry DATA over #{over} "
                        f"({self._tx_retries}/{_OVER_RETRY_MAX}); {self._pending_context()}")
        else:
            self.io.log(f"NAK retry was not transmitted — retaining {self._pending_context()}")

    def _peer_nak_at(self, samples, track: tuple | None = None, *,
                     min_symbols: int = 8) -> int | None:
        """Where the peer's NAK sits in ``samples``, or None. Partial matches
        only veto a continue; all eight symbols are required to trigger a retry."""
        return self._peer_pairs_at(samples, VF.nak(self.called, self.bw), track,
                                   min_symbols=min_symbols)

    def _peer_nak_query_start(self, samples, track=None) -> float | None:
        """Audio onset of a complete, fresh NAK requesting an IRS re-answer."""
        at = self._peer_query_pair_at(samples, VF.nak(self.called, self.bw), track)
        if at is None:
            return None
        return self._query_audio_at() - (len(samples) - at
            + getattr(self, '_callback_lag', 0)) / MK.FS

    def _held_nak_at(self, samples) -> int | None:
        """Where the link's NAK starts, scored soft and whole, or None: over
        :data:`_BURST_MATCH` and clear of every continue by :data:`_CONT_OVER_NAK`,
        the terms :meth:`_held_continue` reads a continue on. K5FIT's NAK behind a
        record-2 over, 2026-09-27, scored 2.75 with two of its eight pairs under
        :data:`_CLEAR_DB`."""
        if self.bw not in _BURST_MATCH_BW or len(samples) >= _DATA_OVER_MIN:
            return None
        mag = self._cached_power(np.asarray(samples, dtype=np.float64), self._band, self._grid)
        score, at = _frame_fit(mag, VF.nak(self.called, self.bw)[1], self._band,
                               self._peer_shift)
        if score < _BURST_MATCH:
            return None
        rival = max(_frame_score(mag, tail, self._band, self._peer_shift)
                    for tail in self._peer_continue_tails().values())
        return at if score - rival >= _CONT_OVER_NAK else None

    def _peer_over_poll_at(self, samples, track: tuple | None = None) -> int | None:
        """Where the peer's poll behind an over we did not answer sits in
        ``samples``, or None  [vara_frames, over_poll]. It is the answerer's
        frame-12 query as well, timed as that is: the timing bound decides it,
        and a start left by an earlier query reads it as one from before our
        answer."""
        at = self._peer_query_pair_at(samples, VF.over_poll(self.called, self.bw), track)
        if at is not None:
            self._place_query(samples, at)
        return at

    def _peer_query_pair_at(self, samples, pair: tuple, track=None) -> int | None:
        """A full exact poll with its complete last symbol and a fresh tail."""
        at = self._peer_pairs_at(samples, pair, track)
        if at is None:
            return None
        span = (len(pair[0]) - 1) * MK.HOP + MK.STRIDE
        held = len(samples) - at - span + getattr(self, '_callback_lag', 0)
        if held < 0:
            self._wake_answer_scan(int(np.ceil(-held)))
        age = self._fresh_age(len(samples) - at - span)
        if held >= 0 and age > _GRANT_FRESH_S:
            self.io.log('query listening gap has gone — waiting for a fresh query')
        return at if held >= 0 and age <= _GRANT_FRESH_S else None

    def _peer_answer_query_phase(self, samples, track: tuple | None = None) -> int | None:
        """The phase of the answerer's query, or None [vara_frames, answer_query]."""
        frames = (11, 12)
        for frame, pairs in VF.over_continue_frames(self.called, self.bw, frames).items():
            if (at := self._peer_query_pair_at(samples, pairs, track)) is not None:
                self._place_query(samples, at)
                return frame - 11
        return None

    def _place_query(self, samples, at: int) -> None:
        # This whole-frame fit places the query's end; the band envelope can
        # still read lit across its tail.
        self._answer_held_from = (self._heard - len(samples) + at
                                  + VF.OVER_CONTINUE_NSYM * MK.HOP)
        self._query_start = self._query_audio_at() - (len(samples) - at
            + getattr(self, '_callback_lag', 0)) / MK.FS

    def _peer_pairs_at(self, samples, pair: tuple, track: tuple | None,
                       min_symbols: int = 8) -> int | None:
        if len(samples) >= _DATA_OVER_MIN:
            return None
        want = np.asarray(pair[self.role != "responder"])
        want = np.sort(want + self._peer_shift, axis=1)
        x = np.asarray(samples, dtype=np.float64)
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        if isinstance(track, ControlView):
            key = (track.reader, 'pairs', tuple(map(tuple, want)), tuple(_CONT_OFF))
            score = track.source.pairs.get(key)
            if score is None or score.stop is None or score.stop >= track.first:
                held = track.pair_held('pairs', want, _CONT_OFF, min_symbols)
                start, width = _widest(held)
                return ((start + width // 2 + track.first) * _ACK_GRID
                        + track.source.origin - track.start) if width >= _CONT_PLATEAU else None
        bins, clear, _ = track
        idx = np.arange(max(len(bins) - _CONT_SPAN, 0))[:, None] + _CONT_OFF
        heard = np.sort(bins[idx][:, :, :2], axis=2)
        matches = (heard == want).all(axis=2)
        held = ((_live_track(x)[idx] & (clear[idx][:, :, 1] >= _CLEAR_DB)).all(1)
                & matches[:, 0] & (matches.sum(axis=1) >= min_symbols))
        start, width = _widest(held)
        return (start + width // 2) * _ACK_GRID if width >= _CONT_PLATEAU else None

    def _took_nak(self, *, query_start=None) -> None:
        """The peer failed to read the acknowledgement we keyed at its own over
        and is asking for it again — the frame the ladder is for  [see
        :meth:`_reack`].

        With an over of ours outstanding the same burst is a DATA NACK, and only
        its own reader acts on it: behind the tail guard, inside its reply window,
        and one record down  [see :meth:`_peer_data_nak`]. A NAK outside that
        window authorizes nothing, and recovery stays with the query.
        """
        self._handover_unheard = False
        self._close_echo_window()
        self.io.log(f"rx NAK from {self.called} — it did not read our answer")
        self._rx_query(query_start=self._query_start if query_start is None else query_start)

    def _took_over_poll(self) -> None:
        self._took_answer_query(1, query_start=self._query_start)

    def _took_answer_query(self, phase: int = 0, *, query_start=None) -> None:
        self._handover_unheard = False
        self._close_echo_window()
        self._peer_polled()
        self._answer_caller_query(None, query_phase=phase, query_start=query_start)

    def _took_responder_nak(self) -> None:
        """The peer could not read a DATA over of ours and is asking for it again
        [vara_frames, SESSION_OVER_NAK_RESPONDER].

        A NAK the peer keyed is a positive ask, so it licenses one bounded resend
        of the outstanding over even where host retries are disabled: the silence
        ``allow_data_retries=False`` guards against is exactly what a keyed NAK is
        not. The retry budget still bounds it  [see :meth:`_retry_data_over`].
        """
        self._handover_unheard = False
        self._close_echo_window()
        if self._tx_pending is None:
            self.io.log(f"rx responder NAK from {self.called} — nothing "
                        "outstanding to repeat")
            return
        self.io.log(f"rx responder NAK from {self.called} — repeating the "
                    f"outstanding over, named {self._nak_held:+.3f} s from its "
                    "last symbol")
        self._retry_data_over(peer_asked=True, adapt=True)

    def _took_responder_nak_out_of_turn(self) -> None:
        """The same NAK while the turn is the peer's: what it could not read is
        the acknowledgement we keyed at ITS over, not an over of ours.

        So the answer goes out again and no DATA does — an over keyed into the
        peer's turn is what :meth:`_over_into_our_turn` counts against a station,
        and the frame does not ask for one. This is the caller-side NAK's own
        split  [see :meth:`_took_nak`, which re-acks when nothing is pending].

        NOT :meth:`_took_stall_answer`, which is the shape this used to borrow and
        the one thing that cannot happen here: it calls :meth:`_owe_nothing`, and
        with the debt cleared the ladder is spent — the answer the peer has just
        said it could not read would never be keyed again. Measured: a station
        owing `_OWED_OVER` keys four ladder rungs, and four became none.

        NOR :meth:`_progressed`, which this reached for and which is the opposite
        of what the frame says: a peer keying "I could not read you" has read
        nothing of ours. It zeroes `_since_progress` and moves the pair
        `kestrel_connect.mail_session` restarts its keepalive deadline on, so a
        responder keying one NAK per tick interval held a CONNECTED link open for
        ever — measured, 13 consecutive NAKs behind a spent ladder left
        `_since_progress` at 0 with nothing keyed. What a rung costs is
        :meth:`_reack`'s own charge, and the ladder's budget bounds it.

        WITH NOTHING OWED the turn is `_TURN_ASKED` — that is the only other way
        :meth:`_stalled` is true — and there is no answer to say again. The frame
        is then an observation: the request this station is waiting on is the
        turn-request, and that goes again on its own cadence.
        """
        self._handover_unheard = False
        self._close_echo_window()
        if self._answer_owed is None:
            self.io.log(f"rx responder NAK from {self.called} while our "
                        f"turn-request is outstanding, named "
                        f"{self._nak_held:+.3f} s from its last symbol — the "
                        "request goes again on its cadence")
            return
        self.io.log(f"rx responder NAK from {self.called} — it did not read our "
                    f"answer, named {self._nak_held:+.3f} s from its last symbol")
        self._rx_query(query_start=self._query_start)

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, state: str) -> None:
        if state in (VaraState.DISCONNECTED, VaraState.LISTENING, VaraState.CONNECTING):
            self._lv_pending = self._lv_pending_deadline = self._lv_pending_activity = None
            # Receive debts belong to one link, in either direction. A close
            # still waiting to key (DISCONNECTING) has not ended that link.
            if hasattr(self, '_answering') and not self._rx_key_active and not self._rx_window.closed:
                self._perform_rx_actions(self._receive_window_event('T',
                    new_session=state in (VaraState.LISTENING, VaraState.CONNECTING)))
            self._reset_peer_holds(confirmed=True)
            self._query_data_due = False
            self._setup_greeting_at = None
            self._setup_grant_pending = False
            self._nak_data_due = False
            self._handover_unheard = False
            self._traffic_granted = None
            if state in (VaraState.LISTENING, VaraState.CONNECTING) and hasattr(self, '_answering'):
                self._owe_nothing()
                self._over_answer = self._held_answer = None
                self._owed_block = self._peer_delivery_open = self._rx_failed = False
                self._rx_resend = None
                self._reset_resend_models()
                self._rx_retry_rates.clear()
                self._nak_unkeyed_at = None
        self._state = state

    @property
    def turn(self) -> str:
        return self._turn

    @turn.setter
    def turn(self, turn: str) -> None:
        if turn != self._turn:
            self._lv_pending = self._lv_pending_deadline = self._lv_pending_activity = None
            if hasattr(self, '_answering'):
                if self._rx_key_active:
                    self._rx_turn_changed = True
                else:
                    self._perform_rx_actions(self._receive_window_event('T'))
            self._reset_peer_holds(confirmed=True)
            self._quiet_peer_ask_at = self._peer_poll_at = None
            self._held_answer = None
            if turn == _TURN_OURS:
                self._setup_grant_pending = False
                self._query_data_due = self._nak_data_due = False
                self._peer_delivery_open = False
        self._turn = turn

    @property
    def data_pending(self) -> bool:
        """Host bytes still queued or awaiting the peer's acknowledgement."""
        return bool(self._txq or self._tx_pending is not None)

    @property
    def pending_bytes(self) -> int:
        """Pending host BUFFER units: originals for OFF/TEXT, wire for FILES."""
        if self.session_compression == 'TEXT':
            # VARA's TEXT mode reports remaining originals, independently of the
            # provisional/encoded representation of the outstanding over.
            return self.payload_ledger.pending
        depth = sum(map(len, self._txq))
        if self._tx_pending:
            body = self._tx_pending[0]
            depth += len(_phy.vara_payload(body, caller=self.caller, body_len=len(body)))
            if self._tx_pair:
                first = self._tx_pair[1]
                depth += len(_phy.vara_payload(first, caller=self.caller, body_len=len(first)))
        return depth

    def _settle_host_payload(self):
        # Keying a final is not a delivery boundary: a NAK can repacketize it
        # into more nonfinal overs whose queries must retain the delivery phase.
        if (self._tx_pending is not None
                and _phy.over_is_last(self._tx_pending[0], self.caller)):
            self._delivery_keyed = 0
        if self._tx_pending is None or not self.payload_ledger.accepted:
            return  # Untracked protocol-only frame fixtures earn no host credit.
        body = self._tx_pending[0]
        n = len(_phy.vara_payload(body, caller=self.caller, body_len=len(body)))
        if self._tx_pair is not None and self._tx_pair[0] == self._tx_pending:
            first = self._tx_pair[1]
            n += len(_phy.vara_payload(first, caller=self.caller, body_len=len(first)))
        self.payload_ledger.settle(n)

    def _tx_payload(self, body):
        """Original bytes represented by one of our pending DATA bodies."""
        wire = _phy.vara_payload(body, caller=self.caller, body_len=len(body))
        if self.session_compression == 'TEXT' and body[-1] & COMP.TEXT_FLAG:
            decoded = COMP.decode_text(wire)
            if decoded.error:
                raise ValueError('invalid locally encoded TEXT body: ' + decoded.error)
            return decoded.data
        return wire

    def _tx_body(self, payload, *, tail=0, body_len=None, level=4):
        """Encode a TEXT over at its actual PHY capacity; retain plain fallback.

        The scheduling queue stays in original bytes. Every encoded over has an
        explicit prose header, so retries can re-encode at another body size.
        A partial coded intermediate uses the measured 00 field form and a
        trailer instead of accidentally terminating the host's delivery.
        """
        if body_len is None:
            body_len = _phy.body_size(self.bw, self._tx_level)
        plain = _phy.vara_body(payload, self.caller, tail=tail,
                               body_len=body_len, level=level)
        # A VARA HF receiver accepts plain fallback within a TEXT delivery. Keep the
        # terminal over plain: our coded terminal construction has not passed
        # a VARA HF peer, although coded intermediate overs do. Ending with
        # the established plain layout also leaves its level/trailer intact.
        if (self.session_compression != 'TEXT' or not payload
                or len(payload) < body_len-1):
            return plain
        packed = COMP.encode_text(payload)
        if len(packed) >= len(payload):
            return plain
        field = (tail | COMP.TEXT_FLAG) & ~1
        key = VF.trailer_marker(self.caller)
        if field in VF.trailer_markers(self.caller):
            return plain  # Preserve the measured overlapping-CRC ambiguity.
        body = bytearray(body_len)
        body[:len(packed)] = packed
        trailer = bytes((0x14, key))
        room = body_len-1-len(packed)
        body[len(packed):len(packed)+min(room, 2)] = trailer[:room]
        body[-1] = field
        return bytes(body)

    def _bind_text_over(self, bodies):
        if self.session_compression != 'TEXT' or not self.payload_ledger.accepted:
            return
        original = b''.join(self._tx_payload(body) for body in bodies)
        wire = b''.join(_phy.vara_payload(body, caller=self.caller, body_len=len(body))
                        for body in bodies)
        self.payload_ledger.bind_prefix(wire, original)

    def retire_payload(self):
        original = self.payload_ledger.retire()
        self._txq.clear()
        self._preconnect_writes.clear()
        self._tx_pending = self._tx_pair = None
        return original

    def _report_snr(self, sn: float) -> None:
        report = getattr(self.io, "snr", None)
        if report is not None:
            report(sn)

    @property
    def clean_verdict(self) -> str:
        """The host interface's CLEANTXBUFFER answer now: data taken into a turn
        we hold or have asked for cannot be cleared, nor can
        data waiting for a link."""
        if not self.data_pending and not self._preconnect_writes:
            return "BUFFEREMPTY"
        if (self._tx_pending is not None or self.state != VaraState.CONNECTED
                or self.turn in (_TURN_OURS, _TURN_ASKED)):
            return "FAILED "
        return "OK"

    def clean_tx_buffer(self) -> str:
        verdict = self.clean_verdict
        if verdict != "OK":
            return verdict
        self.payload_ledger.clear()
        self._txq.clear()
        self._preconnect_writes.clear()
        self._tx_recovery_levels.clear()
        self._tx_recovering = False
        self._ask_owed = False
        return "OK"

    @property
    def preconnect_data(self) -> tuple[bytes, ...]:
        """Original host writes awaiting mode negotiation, for transport rebinding."""
        return tuple(self._preconnect_writes)

    def retry_connect(self) -> bool:
        """One bounded retry requested by the transport's connection cadence."""
        if self.role != "initiator" or self.state != VaraState.CONNECTING:
            return False
        if self.step == _I_CR_SENT:
            # The stream reads the answer in half-second blocks, so one that
            # ended since the last block is buffered and unread. Read it before
            # keying a request over the peer's answer to that request.
            self.on_rx_stream(np.zeros(0), flush=True)
            if self.step != _I_CR_SENT:
                return True
            return self.originate(self.called, self.caller, retry=True)
        if self.step == _I_LINKSETUP_SENT:
            return self.resend_link_setup()
        return False

    @property
    def connect_request_pending(self) -> bool:
        return (self.role == 'initiator' and self.state == VaraState.CONNECTING
                and self.step == _I_CR_SENT)

    @property
    def connect_setup_pending(self) -> bool:
        return (self.role == 'initiator' and self.state == VaraState.CONNECTING
                and self.step == _I_LINKSETUP_SENT and self._linksetup_tx > 0)

    def set_compression(self, mode: str) -> None:
        """Host preference for the next outgoing connection, never a live switch."""
        self.compression = COMP.validate_mode(mode)

    @property
    def session_compression(self) -> str:
        return self._rx_compression.mode

    def _cipher_link(self, level: int | None = None) -> CIPHER.LinkContext:
        return CIPHER.LinkContext(
            self._cipher_mode, self.caller, self.called, int(self.bw),
            _phy.host_level(self.bw, self._tx_level) if level is None else level,
            self.role == "initiator", False)

    def _cipher_open(self, setup_level: int):
        """``(cipher, why not)`` for this link, opened at the level of the
        link-setup both stations saw."""
        mode, provider = self._cipher_mode, CIPHER.provider()
        if provider is None:
            return None, CIPHER.unsupported(mode)
        try:
            cipher = provider.open(self._cipher_link(setup_level))
        except Exception as exc:
            return None, f"{CIPHER.unsupported(mode)} (the payload cipher failed to open: {exc!r})"
        return cipher, None if cipher is not None else CIPHER.unsupported(mode)

    def _open_cipher(self, mode: int, setup_level: int) -> str | None:
        """Attach the provider's cipher for a link announcing ``mode``; why
        not, when no provider serves it."""
        self._cipher_mode, self._cipher, self._cipher_level = mode, None, setup_level
        if not mode:
            return None
        self._cipher, refused = self._cipher_open(setup_level)
        if refused:
            return refused
        if self.regulatory == "part97":
            peer = self.called if self.role == "initiator" else self.caller
            self.io.warning(CIPHER.part97_notice(mode, peer))
        return None

    def _cipher_apply(self, op: str, payload: bytes, level: int) -> bytes:
        out = bytes(getattr(self._cipher, op)(payload, self._cipher_link(level)))
        if len(out) != len(payload):
            raise ValueError(f"{op} turned a {len(payload)}-byte payload into {len(out)} bytes")
        return out

    def _encrypt_body(self, body: bytes, level: int) -> bytes:
        payload = _phy.vara_payload(body, caller=self.caller, body_len=len(body))
        return (self._cipher_apply("encrypt", payload, _phy.host_level(self.bw, level))
                + body[len(payload):])

    def _cipher_failed(self, exc: Exception) -> None:
        peer = self.called if self.role == "initiator" else self.caller
        self.io.warning(f"link with {peer}: the payload cipher failed ({exc!r}); dropping the link")
        self._disconnected("payload cipher failed")
        self._owe_nothing()
        self.turn = _TURN_PEER

    def _start_compression(self, mode: str) -> None:
        self._perform_rx_actions(self._receive_window_event('T', new_session=True))
        self._rx_compression = COMP.ReceiveCompression(mode)
        self._rx_window = RW.ReceiveWindow(mode, high_speed=self._link_high_speed)
        self._compression_negotiated = True
        # Pre-connect host writes have provisional plain framing. Rebuild them
        # once the caller's mode is known, before any DATA can be transmitted.
        if self._preconnect_writes:
            writes, self._preconnect_writes = self._preconnect_writes, []
            self._txq.clear()
            self.payload_ledger.reframe()
            for payload in writes:
                self._queue_host_payload(payload, accept=False)

    def _queue_host_payload(self, payload: bytes, *, accept=True) -> None:
        if accept and self.payload_ledger.pending+len(payload) > self.payload_ledger.limit:
            raise BufferError('VARA original payload queue full')
        if self.session_compression == "FILES":
            for i in range(0, len(payload), COMP.DELIVERY_LIMIT):
                original = payload[i:i + COMP.DELIVERY_LIMIT]
                wire = COMP.encode_files(original)
                offset = 0
                for start in range(0, len(original), COMP.BLOCK_LIMIT):
                    size = 2 + (int.from_bytes(wire[offset:offset+2], 'big') & 0x7fff)
                    self.payload_ledger.queue(wire[offset:offset+size],
                        original[start:start+COMP.BLOCK_LIMIT], atomic=True, accept=accept)
                    offset += size
                self._queue_wire_payload(wire)
        else:
            # TEXT is staged in original units; each actual over chooses coded
            # prose or VARA's flag-clear fallback at the selected PHY capacity.
            self.payload_ledger.queue(payload, payload, accept=accept)
            self._queue_wire_payload(payload)

    def _queue_wire_payload(self, payload: bytes) -> None:
        if (payload and self._txq and self.tx_level is None
                and not self._tx_recovering and not self._tx_recovery_levels
                and not (self._tx_pending is not None
                         and _phy.over_is_last(self._tx_pending[0], self.caller))
                and self.session_compression != "FILES"):
            stop = 0
            if (self._full_keyed or (self._tx_pending is not None
                                    and not _phy.over_is_last(self._tx_pending[0], self.caller))):
                n = self._tx_payload_size()
                stop = next((i + 1 for i, block in enumerate(self._txq)
                             if len(block) < n), len(self._txq))
            payload, self._txq = b"".join(self._txq[stop:]) + payload, self._txq[:stop]
        if self.tx_level is not None and payload:
            # Every host write is a separately closed delivery. Plan its entry
            # ladder from base, even when it queues behind a pending delivery.
            # Never squeeze an already queued base-size block into a lower PHY.
            blocks = []
            offset, level = 0, _phy.base_level(self.bw)
            while True:
                n = _phy.body_size(self.bw, level) - 1
                block = bytes(payload[offset:offset + n])
                blocks.append(block)
                offset += len(block)
                if len(block) < n:
                    break
                level = max(self._tx_level, level - 1)
        else:
            n = self._tx_payload_size()
            blocks = [bytes(payload[i:i + n]) for i in range(0, len(payload), n)]
            if blocks and len(blocks[-1]) == n:
                # A full over carries no trailer and says another one follows it,
                # so a delivery cannot end on one and a payload that is an exact
                # multiple of the block owes an empty over to close on
                # [see phy.over_is_last]. Without it the peer is never told the
                # message ended: 356 bytes went out as four full overs and the
                # turn never came back.
                blocks.append(b"")
        self._txq += blocks

    def send(self, payload: bytes) -> None:
        """Host data to put on the air, split into DATA-over blocks.

        Queueing is always allowed; keying is not, and there are two ways it is
        not. An idle link keys at once: a VARA HF station put its turn-request on the
        air 0.17 s after its own host handed it a payload, breaking a 12 s
        keepalive cadence to do so, with its peer nine seconds from transmitting
        [vara_frames, SESSION_TURN_REQUEST]. Inside the delivery of an over the
        peer holds the turn for, it keys nothing: the host is answering a burst
        this station is still composing its own answer to, and that answer is one
        frame  [see :meth:`_answer_data_over`]. What the host hands us there goes
        into the queue and into the choice of that frame instead.
        """
        if self.state == VaraState.DISCONNECTING:
            raise ValueError('VARA contact is closing')
        if self.payload_ledger.pending+len(payload) > self.payload_ledger.limit:
            raise BufferError('VARA original payload queue full')
        if self.state in (VaraState.DISCONNECTED, VaraState.LISTENING):
            self.rx_discontinuity()
            self._compression_negotiated = False
            self._rx_compression = COMP.ReceiveCompression()
        if self.state == VaraState.CONNECTED and not self._compression_negotiated:
            # The MFSK-only responder has no link-setup frame. Its session is
            # explicitly plain; these are live writes, not pre-connect data.
            self._start_compression("OFF")
        if not self._compression_negotiated:
            self._preconnect_writes.append(bytes(payload))
        self._queue_host_payload(payload)
        self.io.log(f"queued {len(payload)} bytes as {len(self._txq)} block(s)")
        if (self.state is not VaraState.CONNECTED or self._answering
                or self._release_owed):
            return
        if self.role == 'responder' and self._awaiting_caller_confirm:
            # CONNECTED can cause the external host to post its greeting
            # immediately. The caller still owns the confirmation turnaround.
            return
        if self.turn != _TURN_OURS and self._host_ask_blocked():
            self._ask_owed = True
            return
        if (self._answer_owed == _OWED_RELEASE and self.turn != _TURN_OURS
                and (self.role == 'responder' or self.bw == '500' or self.chat)):
            # The host may reply as soon as the peer's BUFFER drains, while
            # its final handover is already arriving. A quiet energy gate is
            # not permission to interrupt that owed peer frame: Pat's reply
            # keyed a turn-request 0.0-0.1 s behind our answer to the last over,
            # across the peer's handover 0.29 s behind it (2026-10-21), and
            # VarAC's QSY opening keyed one 0.06 s behind our frame-1 answer at
            # BW2300, under the peer's 11-symbol hand-over 0.11 s behind it (10.9 s
            # to the re-ask).
            return
        # A third way keying is not allowed, and the one the links of 2026-08-26
        # found: the host writes on its own clock, and a burst keyed while the
        # peer is mid-burst lands on top of it. That run put 1.63 s of
        # turn-request across the middle of a 1.4 s frame, drew nothing, and spent
        # the whole ask budget into a peer that had stopped listening. The queue is
        # set either way; a request waits for a quiet channel and is keyed there
        # [see _ask_for_turn], which is where a VARA HF station's 0.17 s ask was
        # measured: the turnaround the burst under it opens [see _ask_if_owed].
        if (self.role == 'responder' and (not self.mfsk_only or self.bw == '500'
                                         or self._chat_profile)
                and self.turn != _TURN_OURS):
            if self._released_form is not None and self.turn == _TURN_PEER:
                self._ask_answerer_turn()
            return
        # An over we already hold the turn for waits for the cadence.
        if self.turn == _TURN_OURS:
            if self._tx_pending is not None:
                return  # Host writes cannot bypass the outstanding acknowledgment.
            if self._poll_at is not None:
                self._ask_held_turn()
                return
            if getattr(self.io, "receiving", False):
                self.io.log(f"channel activity ({self._unverified_rx_context()}) — "
                            f"{len(self._txq)} block(s) queued, keying on the cadence")
                return
            self._tx_data_over()
        elif self.turn == _TURN_PEER:
            self._ask_for_turn()

    def _close_echo_window(self) -> None:
        """Some other station has transmitted, so nothing we keyed before it can
        still be arriving as an echo  [see ``_keyed_bodies``].

        *Some other station*, deliberately, and not *the peer*: neither recogniser
        that calls this can name the transmitter. A DATA over carries no address
        [see :meth:`_peer_data_over`] and the short control burst is accepted on a
        fixed preamble with a measured, non-zero false-accept floor [see
        :meth:`_peer_control_burst`]. So a stranger's burst, or an accept on band
        noise, closes the window too, and our own transmission arriving after it
        would be delivered to the host as received. What bounds that is the
        transport rather than this: :class:`AudioVaraIO` skips the receive stream
        through the end of every transmission plus 0.1 s, so on the live audio path
        the echo this filters never reaches the state machine at all. This is the
        layer behind that one.
        """
        self._keyed_bodies.clear()

    def _over_into_our_turn(self) -> None:
        """A DATA over arrived while we hold the turn. Count it, and give the turn
        back once the count says our model of it is the thing that is wrong.

        One over settles nothing: it is the peer taking the turn back or a station
        we are not in session with, and the frame says which of those it is nowhere
        [see :meth:`_peer_data_over`]. Conceding on the first would cost a
        stranger's single transmission the turn we hold and the queue behind it.
        Never conceding costs more, and costs it to the traffic that matters: the
        turn would be a state with no way out, the queue would never drain, a later
        ``send`` would key a 5.4 s over on top of a gateway mid-delivery, and the
        idle cadence would tell a station that is transmitting that we hold the turn
        and have nothing, which is how the sessions behind this file died before the
        turn law was read off the recordings.

        So the turn is not conceded on one over and not held against a run of them.
        Each over answered in the ordinary way — by whichever burst the over itself
        asks for  [see :meth:`_tx_over_response`] — and at ``_TURN_YIELD_AFTER`` of
        them, with no lawful answer from the peer in between, the turn goes back
        where the traffic says it is. The queue is kept: :meth:`_answer_data_over`
        asks for the turn again on the very over that yields it, and
        :meth:`idle_keepalive` carries the request from there, which is the
        recovery an unanswered turn-request already had.

        What a stranger costs, then: one per-over response each, and
        ``_TURN_YIELD_AFTER`` consecutive ones — with our own peer answering nothing
        in between — before the turn goes back. Back, and not across: yielding puts
        the turn where it started the session and keys a turn-request for it, which
        is the state a stranger cannot profit from, and the queue stays where it is
        through all of it.
        """
        self._into_our_turn += 1
        if self._into_our_turn < _TURN_YIELD_AFTER:
            return
        self.io.log(f"{self._into_our_turn} DATA overs keyed into our turn and no "
                    f"answer to ours — the turn is the other station's, "
                    f"{len(self._txq)} block(s) still queued")
        self.turn = _TURN_PEER
        self._into_our_turn = 0

    def _peer_control_burst(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the peer answering us while we hold the turn.

        Length alone would key the transmitter at our own frames coming back
        through the receiver — a turn-idle answering a turn-idle, forever — so
        the audio has to be positively a control burst. Two recognisers, both
        already measured: the 11-symbol two-tone burst by its fixed four-pair
        preamble (:func:`_ack_plateau`, whose false-accept floor is measured over
        9319 s of real off-air HF), and — at BW500, the only bandwidth whose
        vocabulary a recording fixes — the short DBPSK token by its pattern. Our
        own session frames are single-tone on the same grid and match neither.

        The token table is not consulted at BW2300. Everything it could name there
        it names wrongly: it reads none of the thirteen short control bursts of the
        one two-sided BW2300 recording held, and off air it returns 1-2 hits per
        session, the same rate it returns on 73.7 s of DATA overs holding no
        responder burst at all  [see vara_control].

        The preamble is matched at the peer's measured offset, whole carriers and
        the fraction under them alike, as step 5's reader matches it  [see
        ``_peer_shift``, :meth:`_note_peer_offset`, :meth:`_ack_evidence`]. The
        fraction is what this reader could least do without: K0SI's copy of this
        burst was delivered whole and clean on 2026-09-18 and refused by one
        symbol, because two of its three compared preamble pairs had lost their
        second carrier to the neighbouring bin 8 Hz away.
        """
        x = np.asarray(samples, dtype=np.float64)
        if len(x) >= _DATA_OVER_MIN:
            return False
        if (_ack_plateau(x, self._peer_shift, track, self._band, self._grid)
                >= _ACK_PLATEAU):
            return True
        if self._peer_burst_match(x) or self._soft_control_frame(x) is not None:
            return True
        return self.bw == "500" and VC.detect_token(x) is not None

    def _soft_control_frame(self, x) -> int | None:
        """The peer's control frame, 0 or 1, whole in ``x`` on its weaker
        carriers, or None  [see _soft_pairs]."""
        if self.bw != "500":
            return None
        x = np.asarray(x, dtype=np.float64)
        power = self._cached_power(x, self._band, self._grid)
        for frame in (0, 1):
            pairs = VF.control_bursts(self.caller, self.bw, frame)[self.role != "responder"]
            at = self._soft_read(power, pairs)
            if at is not None and 0 <= at and at + _POLL_MIN <= len(x):
                return frame
        return None

    def _peer_burst_match(self, x: np.ndarray) -> bool:
        """The peer's own 11-symbol burst, scored whole rather than by its head.

        The preamble belongs to every station and the seven behind it belong to
        this link, so this is the one reader here with a frame keyed to the
        callsign we dialled rather than a shape  [see :data:`_BURST_MATCH`]. It
        answers where the test in front of it cannot: NS0A's answers to two DATA
        overs and VE3WLR's to one, 2026-09-18, seven of seven tail symbols exact
        behind a preamble the channel had taken.

        Role picks the peer's tail out of the link's two, the same way
        :meth:`_tx_control_burst` picks ours  [vara_frames, control_bursts].

        Our OWN burst does not pass: it is the other half of the same pair, and
        this station's copy bleeding through its own mute scores 0.39 where the
        peer's scores 3.14. The preamble test cannot tell them apart at all.
        """
        if self.bw not in _BURST_MATCH_BW or self.caller == CALLER_UNKNOWN:
            return False
        theirs = VF.control_bursts(self.caller, self.bw)[self.role != "responder"]
        if _burst_match(x, theirs, self._band, self._peer_shift,
                        self._grid) < _BURST_MATCH:
            return False
        if not self._burst_match_said:
            self._burst_match_said = True
            # NOT an `rx <frame>` line: those say a burst was taken, and this
            # says how it had to be read  [see :meth:`_note_peer_offset`].
            self.io.log(f"{self.called}'s control burst reads whole and not by "
                        "its preamble — the head of its bursts is not reaching "
                        "us")
        return True

    def _peer_over_continue(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the peer answering an INTERMEDIATE over of ours
        [vara_frames, over_continue].

        What it asks for is the next over, and reading it is what lets an outbound
        message be longer than one over. A build that locks the 11-symbol burst
        alone reads the end of its own delivery and nothing before it.

        Read off the responder's side of two recorded sessions, the only
        audio held anywhere in which a VARA HF responder answers a VARA HF CALLER's
        intermediate overs: three copies, eight symbols, 0.340-0.345 s at the key,
        0.170-0.175 s behind the caller's last transmitted sample, and two of the
        three tone for tone identical. It sits on no callsign's lattice — every
        generated frame here is one tone per symbol over 15 or 31 payload symbols,
        and this is eight two-tone ones  [see :func:`_cont_held`].

        THE CONTROL BURST IS DECIDED FIRST, here rather than by the caller's
        ordering, because this shape is that burst's own first eight symbols.
        Their four-pair preamble separates them outright: over every copy on the
        recordings the 11-symbol bursts hold it for 59-60 alignments and the
        eight-symbol ones for none. The two answers ask for different things, so
        guessing between them is not available.

        THE HALF-BIN CASE IS NOT THIS READER'S TO SOLVE and used to be: KB5LZK's
        carriers lay between our bins on 2026-09-11, its lead pair rounded to
        (64,67) where the frame keys (63,66), and a real request for the next body
        frame was discarded. What stood here was a search of the half bin either
        side, which is three grids for one frame against a plateau swept on one —
        and it answered for this reader alone, so the same station's control burst
        went on being refused. The link's frequency is measured once now and every
        reader is scored on it  [see :meth:`_note_peer_offset`].
        """
        self._continue_frame = None
        x = np.asarray(samples, dtype=np.float64)
        if len(x) >= _DATA_OVER_MIN:
            return False
        # A damaged NAK must not become an acknowledgment just because its
        # common lead survived. Leave near matches to the timeout retry.
        if self._peer_nak_at(x, track, min_symbols=6) is not None:
            return False
        if (_ack_plateau(x, self._peer_shift, track, self._band, self._grid)
                >= _ACK_PLATEAU):
            return False
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        if isinstance(track, ControlView):
            want = np.tile(_ACK_PRE[0] + self._peer_shift, (len(_CONT_OFF), 1))
            held = track.pair_held('continue', want, _CONT_OFF)
        else:
            held = _cont_held(track[0], track[1], _control_live(x, track), self._peer_shift)
        at, width = _widest(held)
        if width >= _CONT_PLATEAU:
            offsets = at + width // 2 + _CONT_OFF
            signature = tuple(tuple(int(v - self._peer_shift) for v in sorted(pair))
                              for pair in track[0][offsets, :2])
            known = {pairs: k for k, pairs in self._peer_continue_tails().items()}
            if (self.role != "initiator" or self._tx_pending is None
                    or signature in known):
                if signature in known:
                    self._continue_frame = (self._tx_pending, known[signature])
                return True
            # ACK and NACK share this entire eight-symbol shape. Unknown tails
            # require called-keyed query confirmation before any DATA is retired.
            if (self.turn == _TURN_OURS and self._pending_answer_at is not None
                    and 0 <= time.monotonic() - self._pending_answer_at <= 4.5):
                self.io.log("unclassified eight-symbol DATA reply — retaining "
                            f"{self._pending_context()} for query confirmation")
            return False
        return (self._peer_known_continue(x, track)
                or self._peer_head_cut_continue(x, track))

    def _peer_known_continue(self, samples, track: tuple) -> bool:
        """Read the link's ACK through weak pairs.

        K0SI, 2026-09-20: all eight expected pairs reached the receiver after
        DATA #4 and #6, but one/two fell below the pair-clearance threshold.
        The generic shape requires eight clear pairs because it knows no tail.
        Here all seven tail pairs must match the link's own, remain live, and
        include a clear final pair; at least six pairs must be clear. Only an
        unclear leading pair may disagree. No interior erasure or clear
        contradictory pair is waived. The tail does not move with the record,
        so a lowered one is read too.
        """
        if (self.state != VaraState.CONNECTED or self.role != "initiator"
                or self.turn != _TURN_OURS or not self._txq
                or self._tx_pending is None
                or _phy.over_is_last(self._tx_pending[0], self.caller)):
            return False
        known = self._peer_continue_tails()
        bins, clear, _ = track
        idx = np.arange(max(len(bins) - _CONT_SPAN, 0))[:, None] + _CONT_OFF
        live = _control_live(samples, track)[idx]
        strong = live & (clear[idx, 1] >= _CLEAR_DB)
        heard = np.sort(bins[idx, :2], axis=2)
        for frame, pairs in known.items():
            exact = (heard == np.asarray(pairs) + self._peer_shift).all(2)
            held = (exact[:, 1:].all(1) & live[:, 1:].all(1)
                    & strong[:, -1] & (strong.sum(1) >= 6)
                    & (exact[:, 0] | ~strong[:, 0]))
            # Eight offsets span 5.3 ms. The weak native #6 holds nine;
            # unlike the generic shape, every tail pair is fixed here.
            if _widest(held)[1] >= 8:
                self._continue_frame = (self._tx_pending, frame)
                return True
        return False

    def _continue_floor(self, frame: int) -> float:
        """The score a held continue at ``frame`` must reach  [see _held_continue]:
        the step frames other than 0 and 5 take the stricter floor, but a
        speed limited link's 7 and 10 keep the one they were validated at."""
        if frame in (0, 5) or not self._link_high_speed and frame in (7, 10):
            return _BURST_MATCH
        return _STEP_CONT_MATCH

    def _peer_continue_tails(self) -> dict[int, tuple]:
        """The peer's continues on this link by frame, every step it can ask
        [see _LEVEL_STEP]."""
        steps = VF.over_continue_frames(self.called, self.bw,
                                        (*_LEVEL_STEP, *_SECOND_LOST_500))
        steps |= {0: VF.over_continue(self.called, self.bw),
                  5: VF.over_continue_down(self.called, self.bw)}
        role = self.role != "responder"
        return {k: pair[role] for k, pair in steps.items()}

    def _peer_head_cut_continue(self, samples, track: tuple) -> bool:
        """The link's continue with its lead removed by the RX mute.

        KC9GHZ's 2026-09-12 reply retained seven pairs identical to four recorded
        intermediate answers. Its first analysis window was below -75 dBFS.
        A loud wrong lead, any lost interior symbol, or another link has no
        exception. The caller applies the ordinary ACK and known-NAK vetoes
        before reaching this path; the generic eight-symbol shape stays strict.
        The tail does not move with the record, so a lowered one is read too.
        """
        pairs = self._peer_continue_tails()[0]
        if (self.bw == "500" or self.state != VaraState.CONNECTED
                or self.role != "initiator" or self.turn != _TURN_OURS
                or self._tx_pending is None
                or not self._txq):
            return False
        body, _, level = self._tx_pending
        if (_phy.over_is_last(body, self.caller)
                or len(self._tx_payload(body))
                != _phy.body_size(self.bw, level) - 1):
            return False
        # The transport's post-TX guard may omit the lead altogether. Restore
        # its missing time, not its evidence: all seven measured tail pairs
        # must still be present, live and clear in actual received samples.
        # Without this, an onset before sample zero cannot enter the search.
        samples = np.pad(np.asarray(samples), (MK.HOP, 0))
        bins, clear, _ = self._cached_control(samples, band=self._band,
                                     bin_offset=self._grid)
        live = _live_track(samples)
        n = max(len(bins) - _CONT_SPAN, 0)
        idx = np.arange(n)[:, None] + _CONT_OFF
        found = np.sort(bins[idx][:, 1:, :2], axis=2)
        expected = np.asarray(pairs[1:], dtype=np.int32) + self._peer_shift
        exact_tail = (found == expected).all(axis=(1, 2))
        complete_tail = (live[idx[:, 1:]]
                         & (clear[idx[:, 1:], 1] >= _CLEAR_DB)).all(1)
        dead_lead = ~live[idx[:, 0]]
        return _widest(dead_lead & complete_tail & exact_tail)[1] >= _CONT_PLATEAU

    def _peer_asks_behind_release(self, samples, track=None) -> bool:
        """The BW500 answerer's 16-symbol turn-request, 1079/1, behind a release
        of ours: it is still asking, so it never read the release. VA7RMM
        2026-10-25: a VARA HF caller whose release faded answered this ask with
        a fresh copy of it  [see _recover_caller_release]. Read whole and fresh,
        since it is answered by keying."""
        if not (self.bw == '500' and self._released and self.turn != _TURN_OURS
                and self._tx_pending is None):
            return False
        x = np.asarray(samples, dtype=np.float64)
        kind = VF.SESSION_TURN_REQUEST_RESPONDER_SHORT
        _, at, matched = self._peer_frame(x, kind, self.caller, track)
        if not matched:
            return False
        held = len(x) - at - _span(kind)
        if held < 0:
            self._wake_answer_scan(-held)
            return False
        return (self._fresh_held(held + getattr(self, '_callback_lag', 0))
                <= _GRANT_FRESH_S * MK.FS)

    def _peer_idle_hand_back(self, samples, track=None, *, fresh: bool = True) -> bool:
        """The answerer handing back an empty turn behind our frame 1 at its last
        over: its f20, or above the hand-back level its 11-symbol idle pair
        (s2s-2300 and s2s-2750 50.9 s, 2026-10-22). Read whole, and on the
        stream fresh; a bracket is its turnaround."""
        if not (self._hand_back_due and self.chat and self.turn == _TURN_PEER
                and self._tx_pending is None and self._receive_ack_recovery is None):
            return False
        x = np.asarray(samples, dtype=np.float64)
        if len(x) >= _DATA_OVER_MIN:
            return False
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        kind = VF.SESSION_TURN_IDLE_RESPONDER_SHORT
        _, at, matched = self._peer_frame(x, kind, self.called, track)
        if matched:
            held = len(x) - at - _span(kind)
        else:
            power = self._cached_power(x, self._band, self._grid)
            if isinstance(power, ControlView):
                # Its own preamble-cut templates, as the recovery reader keeps its own.
                power = ControlView(power.source, power.start, power.end, 'idle-hand-back')
            if not any(self._complete_responder_pair(x, pairs, track, power)
                       for pairs in _idle_forms(self.called, self.bw, 1)):
                return False
            held = len(x) - self._responder_pair_at - _POLL_MIN
        if held < 0:
            self._wake_answer_scan(int(np.ceil(-held)))
            return False
        return not fresh or (self._fresh_held(held + getattr(self, '_callback_lag', 0))
                             <= _GRANT_FRESH_S * MK.FS)

    def _hold_handed_back_turn(self) -> None:
        """Hold the empty turn the answerer handed back: our frame 1 was the
        first poll, and the next comes on the cadence behind a hand-back, 11.15 s
        on, as VARA HF keys it (s2s-2300 62.0 s). Text queued since asks with
        frame 0 and goes out on the answerer's drained frame, as VARA HF's does
        from a turn it holds (s2s-2300 73.0 s)  [see _ask_held_turn]."""
        self._hand_back_due = self._handover_unheard = False
        self.turn = _TURN_OURS
        self._into_our_turn = 0
        self._owe_nothing()
        self._progressed()
        self._idle_polls = 1
        self._poll_at = time.monotonic() + _IDLE_POLL_FIRST_S
        self.io.log(f"rx {self.called} handed back an empty turn — holding it, "
                    f"{len(self._txq)} block(s) queued")
        if self._close_asked_at is not None or self._close_owed_at is not None:
            self.disconnect(acquire=True)
        elif self._txq:
            self._ask_held_turn()

    def _peer_receive_ack_confirmation(self, samples, track=None) -> bool:
        if (self._receive_ack_recovery != 'ack' or self.bw != '500'
                or self.role != 'initiator' or not self.called):
            return False
        x = np.asarray(samples, dtype=np.float64)
        if len(x) >= _DATA_OVER_MIN:
            return False
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        # A VARA HF peer may confirm the repaired delivery with its short turn-idle
        # (lost ACK, 2026-10-25). It still owes a grant.
        kind = VF.SESSION_TURN_IDLE_RESPONDER_SHORT
        _, at, matched = self._peer_frame(x, kind, self.called, track)
        if matched:
            held = len(x) - at - _span(kind)
            if held >= 0:
                return self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS
            self._wake_answer_scan(int(np.ceil(-held)))
        power = self._cached_power(x, self._band, self._grid)
        if isinstance(power, ControlView):
            # This recovery-only reader has its own four bounded preamble-cut
            # templates; do not consume the generic answer reader's registry.
            power = ControlView(power.source, power.start, power.end,
                                'receive-ack-confirmation')
        return any(self._complete_responder_pair(x, pairs, track, power)
                   for pairs in _idle_forms(self.called, self.bw, 1))

    def _peer_idle_response(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the gateway's answer to an idle frame of ours
        [vara_frames, SESSION_IDLE_RESPONSE].

        Located by payload rather than by preamble: the frame opens on a single
        tone, which identifies nothing and gives :func:`vara_mfsk.lock_preamble`
        nothing to lock. Its 31 payload tones are fixed by the call we dialled, so
        the same alignment search that recovers a connect-response out from under
        our own transmission finds this one too, and the ordinary recogniser then
        decides  [see :meth:`_response_by_payload`].

        Measured both ways. It accepts all ten occurrences across the two off-air
        gateway sessions, at 31/31 tones where the burst lies whole inside the
        window; over the shared regression corpus — 33 recordings of real off-air
        HF from four continents, none of it addressed to us — it accepts nothing,
        0 of 4975 (window, callsign) trials, and no wrong callsign accepts anywhere
        in the 216 s of the two sessions that do hold it.
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called or len(x) >= _DATA_OVER_MIN:
            return False
        kind = VF.SESSION_IDLE_RESPONSE
        _, at, matched = self._peer_frame(x, kind, self.called, track)
        if matched and self._receive_ack_recovery == 'ack':
            # A partial identity is not a listening gap. The recovery request
            # must wait for the long confirmation's last symbol, just as the
            # short confirmation and the subsequent grant do.
            held = len(x) - at - _span(kind)
            if held < 0:
                self._wake_answer_scan(int(np.ceil(-held)))
                return False
            return self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS
        return matched

    def _peer_responder_idle(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the gateway keying its own idle cadence
        [vara_frames, SESSION_RESPONDER_IDLE, SESSION_RESPONDER_OVER_IDLE].

        It is not addressed to us and asks for nothing: a gateway keys it while IT
        holds the turn, on its own clock, whether or not we have said anything.
        What it settles is the one thing `_MAX_WITHOUT_PROGRESS` is counting the
        absence of — a peer that is still transmitting — and until this was read
        nothing did. KE8LVA keyed it thirteen times in 47.7 s on 2026-08-23, every
        3.406 s, and the give-up budget closed the link on a station that had never
        stopped talking.

        Located by payload, and with no length guard, for :meth:`_peer_drained`'s
        reasons. Measured over both 2026-08-23 tapes, sliding 1.9 s windows every
        0.5 s: 73 accepting windows on KE8LVA, in sixteen runs 3.4 s apart, and
        NONE at all on KB3AC-10, which keyed this frame never. Nothing on either
        tape reads it as `session-idle-response` or `session-drained-responder`, and
        the ten windows that do take a drained-responder are KB3AC-10's two turn
        grants and are not these.

        TWO FRAMES ARE THIS CADENCE AND NEITHER NAMES THE SITUATION. 683 is what a
        VARA HF responder keys when its last over went unacknowledged — sixteen
        keyings on a 3.155 s cadence with 1587 bytes still in its own queue, off
        the links of 2026-09-09 — and it is the same frame it keys with nothing
        left at all, so the frame cannot tell a stall from an idle. 745 is what it
        answers a turn-request with while it still holds the turn, four keyings
        3.2 s apart before the grant on those links; on the air KC9GHZ keyed it
        thirteen times after our answer to its second greeting over on 2026-08-20,
        which is the stall position. Both mean the peer is transmitting and
        listening between bursts, and 745 in particular is NOT a grant  [see
        _peer_drained]. What separates a stall from an idle is the turnaround
        geometry and what this end is owed, never the frame  [see _reack].

        An accept records which of the two it was and how much audio was already
        held past its last symbol, which is what says whether the peer's own
        listening gap is still open  [see :meth:`_reack`, :meth:`_peer_drained`].
        """
        x = np.asarray(samples, dtype=np.float64)
        self._idle_complete_exact = False
        if not self.called:
            return False
        kinds = (VF.SESSION_RESPONDER_IDLE, VF.SESSION_RESPONDER_OVER_IDLE)
        if self._owes_turn() or self._rx_resend is not None:
            # The 16-symbol forms open the callee's poll for a lost ack  [see
            # _owes_turn]; with an over of its unread they draw the over-NAK.
            kinds += (VF.SESSION_RESPONDER_IDLE_SHORT, VF.SESSION_RESPONDER_OVER_IDLE_SHORT)
        for kind in kinds:
            _heard, at, matched = self._peer_frame(x, kind, self.called, track)
            if matched:
                self._idle_kind = kind
                self._idle_held = self._query_age(len(x) - at - _span(kind))
                self._idle_age = self._idle_held + self._backlog
                self._idle_end_at = self._input_clock - (len(x) - at - _span(kind))
                self._idle_end = self._query_audio_at() - (len(x) - at - _span(kind)
                                 + getattr(self, '_callback_lag', 0)) / MK.FS
                # The ordinary idle reader accepts a partial payload and
                # can name DATA as an idle. A positive answer needs an
                # independent full-payload fit, complete and fresh.
                native = VF.for_bw(kind, self.bw)
                want = np.asarray(VF.handshake_tones(self.called, native))
                fit = self._complete_query_fit(x, native, want, track)
                self._idle_complete_exact = fit is not None
                self._idle_missed = self._query_missed
                if self._idle_missed is not None and self._idle_missed[1] is None:
                    self._idle_missed = (self._fresh_age(len(x) - at - _span(kind)),
                                         self._idle_end_at)
                if fit is not None:
                    exact_at = fit
                    held = self._query_age(len(x) - exact_at - _span(native))
                    self._peer_polled()
                    self._idle_held = held
                    self._idle_age = held + self._backlog
                    self._idle_end = self._query_audio_at() - (len(x) - exact_at - _span(native)
                                     + getattr(self, '_callback_lag', 0)) / MK.FS
                return True
        return False

    def _a_gap(self) -> bool:
        if self._pair_pending_500() or not self._idle_complete_exact:
            return False
        if self._rx_window.W is not None:
            self._held_idle_early = True
            self._query_start = self._idle_end - _span(self._idle_kind) / MK.FS
            return False
        return True

    def _peer_drained(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the gateway saying its own queue has drained
        [vara_frames, SESSION_DRAINED_RESPONDER] — what it answers a turn-request
        with.

        Three occurrences, two sessions, one gateway: KC9GHZ keyed this frame
        0.100-0.105 s after our turn-request's last sample on 2026-08-17 (73.923 s)
        and twice on 2026-08-22 (79.141 s, 90.916 s), at 29-31 of 32 tones through
        our own receiver and 32/32 through an independent receiver 103 mi away.
        Located by payload for :meth:`_peer_idle_response`'s reason: the frame
        opens on a single tone that identifies nothing.

        NO LENGTH GUARD, unlike every other recogniser here, and that is the half
        of this the waveform does not supply. On the 2026-08-22 session the gate
        rode the band noise open past every one of these answers and force-closed
        at ``SEG_MAX_S``, so what the segmenter handed the handshake was a 6.016 s
        bracket holding a 1.387 s frame — over :data:`_DATA_OVER_MIN`, which is
        what silently declined it. Sliding that whole session in 6 s windows
        accepts only the two that hold an answer, best clean window 7 of 32.

        WHAT IS GUARDED IS THE BURST'S LAST SYMBOL. A start may sit before the
        audio — the head a bracket cut away, or the head our own mute swallowed,
        is what a fit is allowed to score around — but a last symbol past its end
        is a burst still arriving, and this frame is answered by keying a 4.4 s
        DATA over at a half-duplex peer. What :meth:`_stream_grant` puts in front
        of this is a window length, which is a proxy: it measures the buffer, and
        a buffer carrying turnaround silence ahead of the answer passes it while
        the answer is still on the air. Measured with the buffer opened at our own
        key-down rather than at our last sample, which is that much silence: the
        grant was taken 0.49 s into a 1.39 s answer and the over went out across
        the rest of it, and the peer read none of it in 3 fetches of 3.
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called:
            return False
        kind = VF.SESSION_DRAINED_RESPONDER
        _heard, at, matched = self._peer_frame(x, kind, self.called, track)
        if not matched:
            return False
        self._grant_held = (len(x) - at - _span(kind)) / MK.FS
        return self._grant_held >= 0     # the last symbol is in the audio

    def _drained_hands_over(self, samples, track: tuple | None = None) -> bool:
        """True when the frame :meth:`_peer_drained` names is the handover this
        station is already waiting for.

        THE FRAME SAYS THE PEER'S QUEUE AND NOT THE TURN, so what makes it a
        handover is this end's own state: the last over of the peer's delivery
        was acknowledged and its release is owed  [see :meth:`_key_over_answer`].
        Both BW500 arms of 2026-09-11 put
        a VARA HF peer there — this frame 0.74 s behind our final ACK and again
        every 11.4 s, where the run before it keyed the 17-symbol release — and
        it is the frame a VARA HF callee keys to a VARA HF caller after a delivery,
        at 55.586-56.963 s of a recorded VARA HF exchange. That caller answered 0.242 s
        after its last sample; this one spent two rungs of the release ladder,
        25.9 s per arm, before the turn-request drew the next copy.

        AN EMPTY QUEUE TAKES IT TOO. That exchange's caller had nothing
        queued, and its poll drew the callee's idle-response. Declined, the frame
        held the turn the peer's: on 2026-10-31, at BW2300, it
        had a VARA HF callee key it 0.6 s behind our answer to its L3 close with a
        2000-byte reply written in the same instant, and again behind each of
        our four control-burst rungs, 10.6 s apart; its reply never went out and
        the link closed on 83 s without progress.

        Nothing else here moves. A release that is not owed leaves the frame to
        :meth:`_stream_grant`'s own window — between a request of ours and its answer, which is the
        `_TURN_ASKED` state this one is not — and a ladder already spent owes
        nothing to take it with.

        IT IS THE STATE THAT MAKES IT A HANDOVER, NOT THE BANDWIDTH. The narrow
        bandwidth is where it was first read, but K0SI on 40 m keyed the
        drained-responder at BW2300 twice on 2026-09-16 — 67.3 and 76.7 s, 31/31
        tones, 0.12 s after our final ACK — and the run named "no release in
        cadence" and re-keyed. So the same state test and freshness bound apply
        at every session bandwidth; a wide gateway also keys it at a turn-request
        of ours, which is `_stream_grant`'s own window and the `_TURN_ASKED`
        state this end is not in here.

        The length guard and the age bound are `_stream_grant`'s, for its
        reasons: this frame is answered by keying into its turnaround — a 4.4 s
        DATA over with a queue, the frame-1 poll without one — so it is taken
        neither from audio too short to hold the frame — `_peer_drained` carries
        no length guard of its own — nor from audio whose newest sample is a
        block past its last symbol, where the peer's own gap has gone.
        """
        return (self._answer_owed == _OWED_RELEASE
                and len(samples) >= _SESSION_NEED
                and self._peer_drained(samples, track)
                and self._grant_held + self._backlog <= _GRANT_FRESH_S)

    def _peer_responder_release(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the peer handing the turn over
        [vara_frames, SESSION_TURN_RELEASE_RESPONDER].

        The responder's counterpart of the release this station keys, and until
        the VARA HF links of 2026-08-26 read it whole it was in this file as a
        refusal. Two gateways answered our FIRST turn-request with it — KE8LVA at
        50.603 s of the 2026-08-26 12:59z recording, KB3AC-10 at 75.575 s of the
        2026-08-23 04:52z one — and this station logged "did not grant the turn"
        and asked again, at both. The second ask drew SESSION_DRAINED_RESPONDER,
        which is the same state at 32 symbols, and that one was taken. So both
        sessions granted the first request and neither grant was acted on.

        Located by payload and with no length guard, for :meth:`_peer_drained`'s
        reasons. Over the three sessions on disk that hold no such answer — 550 s,
        sliding 1.9 s windows every 0.5 s — it accepts none of 947.

        An accept also records how much audio was already held past the frame's
        last symbol, which is the part of the answer's own delay this file owns
        and the part that had to be read back off a recording the one time the
        fix flew  [see :meth:`_took_responder_release`].
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called:
            return False
        kind = VF.SESSION_TURN_RELEASE_RESPONDER
        _heard, at, matched = self._peer_frame(x, kind, self.called, track)
        if not matched:
            return False
        self._grant_held = (len(x) - at - _span(kind)) / MK.FS
        return self._grant_held >= 0      # the last symbol is in the audio [_peer_drained]

    def _peer_turn_grant(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the peer's 11-symbol turn grant: answer-stream
        frame 13 keyed to the CALLED station  [vara_frames, turn_grant].

        The same handover as the 17- and 32-symbol frames above, at the length a
        Trimode station keys it: KB8AY answered our acknowledgement of its last over
        with it twice on 2026-09-26, 0.14-0.16 s behind our last sample, frame 13
        at 2.65-2.67 where the next frame of any stream scores 1.12
        (recorded at 59.2 and 100.1 seconds).

        Scored whole rather than by its preamble, which every control burst
        shares  [see _burst_match, :meth:`_peer_burst_match`]. The last symbol
        has to be in the audio, for :meth:`_peer_drained`'s reason.
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called or len(x) >= _DATA_OVER_MIN:
            return False
        tones = VF.turn_grant(self.called, self.bw)
        power = self._cached_power(x, self._band, self._grid)
        score, at = _frame_fit(power, tones, self._band, self._peer_shift)
        if self.bw == "500":
            # Band-share alone can be carried by one tone (known PACTOR
            # false grants score 1.5–1.8). Keep the exact-pair reader for a
            # clean frame; otherwise require the measured weaker-carrier,
            # linked-family and symbol-hop evidence, even above that floor.
            # The two paths match _complete_responder_pair, without allowing
            # its echo-truncated preamble in this peer grant.
            if track is None:
                track = self._cached_control(x, band=self._band, bin_offset=self._grid)
            bins, clear, _ = track
            indices = np.rint((at + np.arange(len(tones))*MK.HOP + MK._WOFF)
                              / _ACK_GRID).astype(np.int64)
            exact = (score >= _BURST_MATCH and indices[0] >= 0
                     and indices[-1] < len(bins)
                     and np.all(clear[indices, 1] >= _CLEAR_DB)
                     and np.array_equal(np.sort(bins[indices, :2] - self._peer_shift, axis=1),
                                        np.asarray(tones)))
            if not exact:
                at = self._soft_read(power, tones)
                if at is None or at < 0:
                    return False
                # The mean alone read this grant off the head of a K0AOD DATA
                # over and the silence before it (opennms, 178 bytes): every
                # symbol must have been received, as for the responder's soft read.
                held = np.rint((at + np.arange(len(tones))*MK.HOP + MK._WOFF)
                               / _ACK_GRID).astype(np.int64)
                if held[-1] >= len(bins) or not np.all(_control_live(x, track)[held]):
                    return False
        elif score < _BURST_MATCH:
            return False
        self._grant_held = (len(x) - at - _POLL_MIN) / MK.FS
        if isinstance(power, ControlView):
            analyzed = power.source.origin + (power.stop - 1) * 32 + MK.NFFT
            if power.start + at + _POLL_MIN > analyzed:
                self._wake_answer_scan(power.start + at + _POLL_MIN + 64 - analyzed)
                return False
        return self._grant_held >= 0

    def _peer_poll_held(self, samples) -> tuple[float, str] | None:
        """Seconds of audio behind the last symbol of the peer's poll scored
        whole, and its name, or None where there is none.

        Two frames poll. One is its control burst, frame 1. Its listening gap is
        1.76 s and our ask 1.37 s, so an ask that clears its next poll starts
        within 0.39 s of this one's end. At 0.6 RMS on kestrel's input
        the preamble read 8 of 19 polls, one of them 0.20 s in, and
        the ask keyed off that went 0.43 s into it; scored whole, all 19 read
        1.48-1.80 and placed their ends to the block.

        The other is 1078/63, a BW500 responder holding a turn we handed it
        with nothing to send, every 3.17 s. A VARA HF caller with data asks 0.10 s
        behind its end and only there (TURN-REQUEST-63, three VARA HF pairs); an
        ask 0.13 s behind our release on tip3-b2a0.6-1 went out on top of it.
        At BW2300 and BW2750 a VARA HF CHAT ON answerer polls with frame 1 alone."""
        if self.role != "initiator" or not self.called:
            return None
        x = np.asarray(samples, dtype=np.float64)
        if len(x) >= _DATA_OVER_MIN:
            return None
        polls = []
        if self.bw == "500" or self.chat:
            polls.append((VF.control_bursts(self.caller, self.bw, 1)[1], _POLL_MIN, "control-burst poll"))
        # A wide CHAT OFF holder's 32-symbol idle: VARA HF callers ask behind 1078/63
        # at BW500 and behind the callee's 32-symbol polls at BW2300 (2026-09-29);
        # a wide 1078/63 itself is Xara's, not yet on a VARA HF tape.
        if self.bw == "500" or not self.chat:
            idle = self._burst_tones(self.caller, VF.SESSION_TURN_IDLE_RESPONDER)
            polls.append(([(t, t) for t in idle[-_TURN_IDLE_TAIL:]], _TURN_IDLE_SPAN,
                          VF.SESSION_TURN_IDLE_RESPONDER.name))
        power = self._cached_power(x, self._band, self._grid)
        (score, at), span, name = max(
            ((_frame_fit(power, tones, self._band, self._peer_shift), span, name)
             for tones, span, name in polls),
            key=lambda fit: fit[0][0])
        if score < _BURST_MATCH:
            # The half-second grid named them up to a block late, and an age
            # past 0.39 s on the air is the next poll's.
            self._wake_answer_scan(_TURNAROUND_STEP // 2)
            return None
        if isinstance(power, ControlView):
            analyzed = power.source.origin + (power.stop - 1) * 32 + MK.NFFT
            if power.start + at + span > analyzed:
                self._wake_answer_scan(power.start + at + span + 64 - analyzed)
                return None
        held = len(x) - at - span
        if held < 0:
            self._wake_answer_scan(-held)
            return None
        if held >= _ANSWER_HELD_S * MK.FS and self._lit_behind(x, at + span):
            self._wake_answer_scan(_TURNAROUND_STEP // 2)
            return None
        return held / MK.FS, name

    def _poll_whole(self, x, frame: int = 1) -> bool:
        """The peer's control frame, scored whole and
        ended  [see _lit_behind]. The head of a 4.95 s DATA over carries the
        preamble the plateau reads, and drew a keepalive 0.59 s into the over
        (tip4-b2a0.6-3, 84.19 s). Whole, it scores 0.45; the peer's polls on
        that input score 1.48-1.84."""
        x = np.asarray(x, dtype=np.float64)
        power = self._cached_power(x, self._band, self._grid)
        pairs = VF.control_bursts(self.caller, self.bw, frame)[1]
        score, at = _frame_fit(power, pairs, self._band, self._peer_shift)
        if score < _BURST_MATCH:
            at = self._soft_read(power, pairs)
        return at is not None and not self._lit_behind(x, at + _POLL_MIN)

    def _ask_outstanding(self) -> bool:
        """An ask of ours, for the turn or for the close, that the peer's poll
        draws into its turnaround  [see _took_poll]."""
        return (self.turn != _TURN_OURS and not self._confirm_open()
                and (self._close_asked_at is not None or self.turn == _TURN_ASKED
                     or bool(self._txq) and self._tx_pending is None))

    def _peer_wants_turn(self, samples, track: tuple | None = None) -> bool:
        """True when the peer is asking to become the sender
        [vara_frames, SESSION_TURN_REQUEST_RESPONDER].

        Keyed to the CALLER, as both turn frames in that file are, so it is scored
        against our own callsign and not the peer's.

        The frame this tree spent whole sessions not holding: a VARA HF station
        with a reply on its data port keyed it eleven times into the gap
        after our release on 2026-08-26 and never transmitted, and three earlier
        sessions of the same shape ended with twelve askings, no greeting and no
        payload either way. Answering it is what a caller with an empty queue owes
        a peer that has something to send.

        ALONE AMONG THE `_peer_*` RECOGNISERS THIS ONE IS ANSWERED BY
        TRANSMITTING, so it carries the two guards the others can do without. A
        6 s bracket of 40 m band noise off the KC9GHZ session takes it at three
        consecutive windows without one: `recognize` scores the comparable tones
        and `_payload_alignment` sweeps a start every 32 samples, so the wider the
        window the more chances noise has to put eight of them in agreement. The
        others survive that because a grant is only looked for between a request of
        ours and its answer, and this one is asked at any time — so what bounds it
        is its own shape: a bracket that can hold this frame and little else, and
        a payload most of which the receiver actually delivered. `recognize` scores
        the comparable tones and lets the rest go, which is right for a frame read
        through our own transmit mute and wrong for one that keys back. Swept every
        half second over 971 windows of a clear 40 m channel and two gateway
        sessions, at both the bare frame length and the padded bracket, it accepts
        three — and all three are one burst, at 15.88 s of the KC9GHZ 2300 session,
        seen from the starts either side of it. That one is the frame: 30 of the 30
        tones its alignment finds comparable, where nothing else in the recording
        reaches 20. Without the payload bound the same sweep takes band noise.
        """
        return self._turn_request_at(samples, track) is not None

    def _turn_request_at(self, samples, track: tuple | None = None) -> int | None:
        """The existing turn-request evidence, with its fitted first sample."""
        x = np.asarray(samples, dtype=np.float64)
        if not self.caller:
            return None
        kind = VF.SESSION_TURN_REQUEST_RESPONDER
        n_sym = len(kind.preamble) + kind.n_payload
        frame = (n_sym - 1) * MK.HOP + MK.STRIDE
        # The gate's own padding, in symbols: four frames of pre-roll and six of
        # hangover is ten 1024-sample frames, which is five HOPs, and the closing
        # frame can add a sixth. Below the frame length the burst is not all here.
        tail = (_STREAM_BLOCK if self._final_ack_candidate() and self._final_query_fresh()
                else 6 * MK.HOP)
        if not frame - MK.HOP <= len(x) <= frame + tail:
            return None
        fitted, at, matched = self._peer_frame(x, kind, self.caller, track)
        # An unread hand-over (TURN-REQUEST-63) costs a false accept one more
        # release of the peer's turn, never DATA; Xara's -10 dB repeat fits 17-22.
        minimum = (_LINK_ASK_MIN_HEARD if (
            self.state == VaraState.CONNECTING and self.step == _I_LINKSETUP_SENT
            or self.state == VaraState.CONNECTED and self.role == "initiator"
            and self._released and self.turn != _TURN_OURS and self._tx_pending is None)
            else _ASK_MIN_HEARD)
        if sum(1 for t in fitted if t >= 0) < minimum:
            return None
        return at if matched else None

    def _reset_connect_request_search(self) -> None:
        self._request_origin = getattr(self, "_front_heard", 0)
        self._connect_request_buf = np.zeros(0)
        self._connect_request_due = _span(VF.connect_request_retry(self.bw))
        self._connect_request_track = (np.zeros((0, 3), dtype=np.int32),
                                       np.zeros((0, 2)), np.zeros(0))

    def _stream_connect_request(self, samples) -> bool:
        """Answer a complete, recent full or retry request before the gate closes."""
        listening = self.state == VaraState.LISTENING
        if not (listening or self._awaiting_link_setup()):
            self._reset_connect_request_search()
            return False
        self._stream_owns_connect_request = True
        full = VF.connect_request(self.bw)
        buf = np.concatenate([self._connect_request_buf, np.asarray(samples, float)])
        effective = len(buf)
        if effective < self._connect_request_due:
            self._connect_request_buf = buf
            return False
        whole = buf
        buf = whole[:effective]
        drop = max(0, (len(buf) - _span(full) - 6 * MK.HOP + _ACK_GRID - 1)
                   // _ACK_GRID) * _ACK_GRID
        buf = buf[drop:]
        origin = self._request_origin + drop
        track = tuple(a[drop // _ACK_GRID:] for a in self._connect_request_track)
        offset = len(track[0]) * _ACK_GRID
        new = _top3_track(buf[offset:], band=self._band,
                          frontend=self._control, origin=origin + offset)
        track = tuple(np.concatenate((a, b)) for a, b in zip(track, new))
        keep = max(0, (len(buf) - _span(full) - MK.HOP + _ACK_GRID - 1)
                   // _ACK_GRID) * _ACK_GRID
        self._connect_request_buf = whole[drop + keep:]
        self._request_origin = origin + keep
        self._connect_request_track = tuple(a[keep // _ACK_GRID:] for a in track)
        self._connect_request_due = len(buf) - keep + _TURNAROUND_STEP
        calls = self.mycalls if listening else (self.called,)
        for bw, kind in self._requests(listening):
            start = max(0, (len(buf) - _span(kind) - 6 * MK.HOP) // _ACK_GRID)
            x = buf[start * _ACK_GRID:]
            part = tuple(a[start:] for a in track)
            lo = -MK.HOP
            hi = (len(x) - (len(kind.preamble) + _CR_MIN_HEARD - 1) * MK.HOP
                  - MK.NFFT)
            if hi < lo:
                continue
            origins = np.arange(lo, hi + 1, _ACK_GRID)
            off = (np.arange(len(kind.preamble), len(kind.preamble) + kind.n_payload)
                   * MK.HOP + MK._WOFF)
            idx = np.rint((origins[:, None] + off) / _ACK_GRID).astype(np.int64)
            valid = (idx >= 0) & (idx < len(part[0]))
            j = np.clip(idx, 0, len(part[0]) - 1)
            comparable = (part[1][j, 0] >= _CLEAR_DB) & valid
            count = comparable.sum(1)
            enough = count >= _CR_MIN_HEARD
            if not np.any(enough):
                continue
            candidates = part[0][j[enough], 0]
            comparable = comparable[enough]
            need = VF._ACCEPT_FRAC * count[enough]
            for call in calls:
                tones = np.asarray(self._burst_tones(call, kind, bw), dtype=np.int32)
                if not any(np.any(((candidates == tones[len(kind.preamble):] + shift)
                                   & comparable).sum(1) >= need)
                           for shift in _RESP_SHIFTS):
                    continue
                heard, at = _payload_fit(x, kind, tones, part, self._band)
                held = len(x) - at - _span(kind)
                if (at < -MK.HOP or not self._matches(heard, call, kind, bw)
                        or np.count_nonzero(heard[len(kind.preamble):] >= 0) < _CR_MIN_HEARD):
                    continue
                if held < 0:
                    self._connect_request_due = len(self._connect_request_buf) + min(
                        _TURNAROUND_STEP, -held)
                    continue
                if held > 6 * MK.HOP:
                    continue
                self._reset_connect_request_search()
                self.io.log(f"rx {kind.name} on the receive stream "
                            f"({held / MK.FS:.3f} s past its last symbol)")
                self._request_db = self._request_measure(x, kind, at)
                self.on_rx_tones(heard, kind)
                if self._awaiting_link_setup() and self.called == call:
                    got = np.flatnonzero(heard == tones)
                    idx = np.rint((at + got * MK.HOP + MK._WOFF) / _ACK_GRID).astype(np.int64)
                    if len(idx):
                        shift = int(part[0][idx[0], 0]) - int(tones[got[0]])
                        self._note_peer_offset(part[2], idx, shift)
                return True
        return False

    def _reset_connect_ask_search(self) -> None:
        self._connect_ask_buf = np.zeros(0)
        self._connect_ask_due = _SESSION_NEED

    def _stream_connect_ask(self, samples) -> bool:
        previous = getattr(self, '_control_reader', None)
        self._control_reader = 'request'
        try:
            return self._stream_connect_ask_read(samples)
        finally:
            self._control_reader = previous

    def _stream_connect_ask_read(self, samples) -> bool:
        """Read a complete, recent turn request during setup or a held link.

        K0SI's 2026-09-09 replies match the existing caller-keyed recognizer,
        including 31/31 payload tones, but its energy brackets omit the frame
        or cut it below the length guard. Search a bounded raw-audio window with
        the SAME evidence. A fitted frame must have ended a symbol ago: accepting
        a partial payload immediately would transmit across the peer's tail.
        Only the newest window is searched, so a delayed poll cannot answer an
        old request after the peer has resumed transmitting.

        KC9GHZ's 2026-09-11 morning recording also holds five complete requests
        after our final DATA frame, while CONNECTED. The energy gate kept the
        first two inside one ten-second bracket, so neither reached the bounded
        bracket reader. Use the same complete-and-fresh evidence in that state.
        A request with our DATA still pending is observed but keys nothing; the
        rest of this audio must still reach the ACK and DATA searches.
        """
        connecting = (self.state == VaraState.CONNECTING
                      and self.step == _I_LINKSETUP_SENT)
        connected = self.state == VaraState.CONNECTED
        if self.role != "initiator" or not (connecting or connected):
            self._reset_connect_ask_search()
            return False
        if connecting:
            self._stream_owns_connect_ask = True
            if not len(self._connect_ask_buf):
                # A setup answer can be the 16-symbol NAK. Waiting for a
                # 32-symbol turn request makes a prompt NAK stale before its
                # first scan (K0SI, 2026-09-20 04:08 UTC). Subsequent scans keep
                # the existing turnaround cadence and both recognizers retain
                # their complete-and-fresh guards.
                self._connect_ask_due = _span(
                    VF.for_bw(VF.SESSION_LINK_SETUP_NAK, self.bw))
        self._stream_owns_turn_request = True
        if self._control_schedule is not None:
            length = min(self._front_heard, len(self._connect_ask_buf) + len(samples))
            buf = self._front_raw.raw[-length:] if length else np.empty(0)
        else:
            buf = np.concatenate([self._connect_ask_buf, np.asarray(samples, float)])
        if connected and self._peer_turn_proven and self.turn == _TURN_PEER:
            # A peer keying overs we read holds the turn and has no reason to ask
            # for it, however long it is quiet: only our keying can have handed
            # or contested the turn. A release of its that we missed comes again
            # as a release, to the readers for that. The proof lapses when we
            # key, and the reader then scans the audio it kept.
            self._connect_ask_buf = buf[-(_SESSION_NEED + MK.HOP):]
            self._connect_ask_due = len(self._connect_ask_buf)
            return False
        if len(buf) < self._connect_ask_due:
            self._connect_ask_buf = buf
            return False
        solicited = connected and self._final_ack_candidate() and self._final_query_fresh()
        tail = _STREAM_BLOCK if solicited else 6 * MK.HOP
        buf = buf[-(_SESSION_NEED + tail):]
        keep = _SESSION_NEED + (_STREAM_BLOCK if solicited else MK.HOP)
        self._connect_ask_buf = buf[-keep:]
        self._connect_ask_due = len(self._connect_ask_buf) + _TURNAROUND_STEP
        at = self._turn_request_at(buf)
        if at is None:
            # The same fresh answer slot can hold the peer's NAK of the link-setup.
            return connecting and self._link_setup_nacked(buf)
        held = (len(buf) - at - _span(VF.SESSION_TURN_REQUEST_RESPONDER)
                + getattr(self, '_callback_lag', 0))
        behind = len(buf) - at
        query_reply = at >= 0 and self._final_query_samples >= behind
        fresh = self._fresh_held(held)
        if solicited and query_reply and 0 <= held and fresh <= _STREAM_BLOCK:
            self._reset_connect_ask_search()
            self._hold_final_request(held, buf, VF.SESSION_TURN_REQUEST_RESPONDER, at)
            return self.service_final_request()
        guard = (_FINAL_REQUEST_HELD_S * MK.FS
                 if connected and self._final_ack_candidate() and self._final_query_fresh()
                 else MK.HOP)
        if held < guard:
            # A request already named needs its remaining tail/guard, not a
            # whole additional scan interval (notably on 0.5 s input blocks).
            self._connect_ask_due = len(self._connect_ask_buf) + min(
                _TURNAROUND_STEP, int(np.ceil(guard - held)))
            return False
        # Only the solicited window is an answer window; the unsolicited one
        # keeps a link-up request for its evidence, so it stays on the samples.
        if (fresh if solicited else held) > tail:
            if held <= tail:
                self._log_stale(VF.SESSION_TURN_REQUEST_RESPONDER.name, self.called,
                                fresh / MK.FS,
                                self._input_clock - (len(buf) - at
                                                     - _span(VF.SESSION_TURN_REQUEST_RESPONDER)))
            return False
        # Consuming the complete request drops its whole match plateau, even
        # when pending DATA prevents us from transmitting. The stream owns the
        # bracket route too, so the same burst cannot be reported again later.
        self._reset_connect_ask_search()
        if connecting:
            self.io.log(f"rx turn-request from {self.called} on the receive stream "
                        f"({held / MK.FS:.3f} s past its last symbol) — the link is up")
            self._connected(confirm=False)
            self._took_turn_request()
            # A QUEUE IS STILL OWED A CHANNEL. With a block queued the request
            # is declined — "retaining the turn" — but the turn came up the
            # PEER's, so retaining it retains nothing and no ask is ever
            # keyed: on the 2026-09-16 K0SI tape the link came up at 2.9 s and
            # the block was still queued through six keepalives at the close.
            # Answered here rather than in `_took_turn_request`, whose contract
            # is the frame and not the state a connect leaves behind.
            if self.turn == _TURN_PEER and self._txq:
                self._ask_for_turn()
            return True
        self.io.log(f"rx turn-request from {self.called} on the receive stream "
                    f"({held / MK.FS:.3f} s past its last symbol) — already connected")
        self._handover_unheard = False
        return self._took_turn_request(raw=True, query_reply=query_reply)

    def _hold_final_request(self, held: int, buf: np.ndarray,
                            kind: VF.BurstKind, at: int) -> None:
        """Keep the validated emission until its age, independently of RX callbacks."""
        sample_deadline = self._heard + max(0, _FINAL_REQUEST_HELD_S * MK.FS - held)
        sample_until = self._heard + _GRANT_FRESH_S * MK.FS - self._fresh_held(held)
        # The hard fit names the first point on a symbol-match plateau. Power
        # centers that same emission for a deadline independent of callback size.
        tones = self._burst_tones(self.caller, kind)
        _, center = _frame_fit(_band_power(buf, self._band, self._grid),
                               [(t, t) for t in tones], self._band, self._peer_shift)
        if 0 <= center - at <= MK.HOP // 2:
            held -= center - at
        now = time.monotonic()
        query_at = (self._final_query_at if self.role == 'initiator'
                    else self._answer_query_sent_at)
        self._held_final_request = (
            self._tx_pending, query_at,
            now + max(0.0, _FINAL_REQUEST_HELD_S - held / MK.FS),
            min(query_at + _FINAL_QUERY_REPLY_S,
                now + _GRANT_FRESH_S - self._fresh_held(held) / MK.FS),
            sample_deadline, sample_until)
        self.io.log(f'rx solicited final turn-request ({held / MK.FS:.3f} s '
                    'past its last symbol) — handover at its request deadline')

    def _held_final_request_valid(self) -> bool:
        if self._held_final_request is None:
            return False
        pending, query_at, _, until, _, sample_until = self._held_final_request
        current = (self._final_query_for, self._final_query_at) if self.role == 'initiator' else (
            self._answer_query_for, self._answer_query_sent_at)
        samples = (self._final_query_samples if self.role == 'initiator'
                   else self._answer_query_samples)
        if (self.state != VaraState.CONNECTED or self.turn != _TURN_OURS
                or pending is not self._tx_pending or pending is not current[0]
                or query_at != current[1] or time.monotonic() > until
                or self._heard > sample_until
                or samples > _FINAL_QUERY_REPLY_S * MK.FS):
            self._held_final_request = None
            return False
        return True

    def final_request_due_in(self) -> float | None:
        """Validated request's turnaround, runnable while the RX bracket trails."""
        if not self._held_final_request_valid():
            return None
        return (0.0 if self._heard >= self._held_final_request[4] else
                max(0.0, self._held_final_request[2] - time.monotonic()))

    def service_final_request(self) -> bool:
        """Answer only a retained complete request, even if its RX gate is open."""
        if not self._held_final_request_valid():
            return False
        if (time.monotonic() < self._held_final_request[2]
                and self._heard < self._held_final_request[4]):
            return False
        self._held_final_request = None
        if self.role == 'responder':
            return self._finish_responder_final_request()
        self._final_ack_confirmed = self._tx_pending
        return self._finish_final_answer()

    def _link_setup_nacked(self, buf) -> bool:
        """The called station's CRC-reject of our link-setup, and the resend it asks
        for  [vara_frames, SESSION_LINK_SETUP_NAK; docs/protocols/vara/26].

        This frame was read as a connect confirmation, and both links it brought
        up on air, K7EK-10 on 09-20 and K0SI on 09-23, stall-closed without a byte
        either way; K0SI had keyed it behind our link-setup on three nights before,
        and never answered the retries that followed 8-12 s later. VARA HF keys the
        same payload when a frame's CRC fails, and a VARA HF responder behind a good
        link-setup keys the two-tone connected-ack and nothing else. So the peer is
        saying it heard a link-setup and could not read it.

        Scored soft and whole, because on 2026-09-23 KC9GHZ's copy stood under a
        co-channel carrier at bin 22: the right tone ranked first to sixth in all
        fifteen symbols and the argmax held four. It must clear
        :data:`_LINKSETUP_NAK_MATCH` and every other position of the called
        station's 289 stream by :data:`_LINKSETUP_NAK_MARGIN`, and have ended a
        symbol ago, since the answer to it is keyed at once. BW500 has no
        measured floor and reads it hard.

        The resend goes one level down  [see resend_link_setup]. FM4TI NAKed our
        level-3 link-setup on 2026-11-08 and answered none of the level-3 resends
        behind it, as KB8AY on 09-27 and K5FIT on 09-24 had; K5FIT's level-1
        offer after the restart connected. Having NAKed, the peer listens below
        the level it could not read. What a VARA HF caller does after this frame
        has never been recorded.
        """
        if not self.called:
            return False
        kind = VF.for_bw(VF.SESSION_LINK_SETUP_NAK, self.bw)
        payload = replace(kind, preamble=())
        window = buf[-(_span(kind) + 6 * MK.HOP):]
        if len(window) < _span(payload) + MK.HOP:
            return False
        if self.bw in _BURST_MATCH_BW:
            mag = self._cached_power(window, self._band, self._grid)

            def fit(k):
                return _frame_fit(mag, [(t, t) for t in VF.payload_bins(self.called, k)],
                                  self._band, self._peer_shift)

            score, at = fit(payload)
            if score < _LINKSETUP_NAK_MATCH:
                return False
            step = VF.lattice_step(kind)
            rival = max(fit(replace(payload, preadv=1 + step * p))[0]
                        for p in range(_NAK_STREAM_POSITIONS) if p != 1)
            if score - rival < _LINKSETUP_NAK_MARGIN:
                return False
            held = len(window) - at - _span(payload)
            how = f"scores {score:.2f}, {score - rival:.2f} over the stream's other positions"
        else:
            # No soft floor has been measured at BW500, so the payload is read hard.
            fitted, at, matched = self._peer_frame(window, kind, self.called)
            heard = sum(1 for t in fitted if t >= 0)
            if heard < _RESP_MIN_TONES or not matched:
                return False
            held = len(window) - at - _span(kind)
            how = f"{heard} tones heard"
        if not MK.HOP <= held <= 6 * MK.HOP:
            return False
        self._reset_connect_ask_search()
        self.io.log(f"rx link-setup NAK (289/31) from {self.called} on the receive "
                    f"stream — {how}, {held / MK.FS:.3f} s past its last symbol; "
                    "the peer could not read our link-setup")
        self._setup_nacked = True
        if self._linksetup_tx >= self.max_link_setups:
            self.io.log(f"link-setup budget spent ({self._linksetup_tx}) — not resending")
            return True
        self.io.log(f"resending the link-setup at once, at level "
                    f"{max(1, self._setup_level - 1)} (floor 1): a peer that NAKed a "
                    "link-setup listens below the level it could not read")
        self.resend_link_setup()
        return True

    def _peer_over_answer(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the gateway answering a DATA over of ours
        [vara_frames, SESSION_RESPONDER_OVER_ANSWER].

        One occurrence, because one over: KE8LVA keyed it 0.17 s after the last
        sample of the first payload over this station ever put on the air, at 32 of
        32 tones, and the session's remaining 110 s hold nothing else from it. The
        log called that whole stretch "nothing back from KE8LVA" while the answer
        to the over was on the tape.

        It settles that the over was heard, which with a queue is the same thing
        the two shorter answers settle and continues the delivery. With nothing
        left to send it stays what it was: the one recording that holds it holds
        no second gateway transmission afterwards, so no recording says what a
        station keys here with an empty queue  [see _stream_answer]. Swept the
        same way as :meth:`_peer_responder_release`, it accepts none of the 947
        windows of gateway audio that hold no over of ours.

        An accept also records how much audio was already held past the frame's
        last symbol. The frame is named off a third of it — 0.4 s of the 1.366 s —
        and keying there puts our next over across a second of a peer that is
        still transmitting, which a half-duplex peer decodes none of.
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called:
            return False
        kind = VF.SESSION_RESPONDER_OVER_ANSWER
        _heard, at, matched = self._peer_frame(x, kind, self.called, track)
        if not matched:
            return False
        self._answer_held = (len(x) - at - _span(kind)) / MK.FS
        return True

    def _peer_responder_nak(self, samples, track: tuple | None = None) -> bool:
        """True when this audio is the peer NAKing a DATA over of ours
        [vara_frames, SESSION_OVER_NAK_RESPONDER].

        The responder counterpart of the NAK this station keys during recovery,
        keyed to the CALLED station and at the family's responder SEED_OFF. KC9GHZ
        answered every final-answer query of ours with it on the 2026-09-16 BW2750
        tape — three copies, 30-31 of 32 payload tones each. Located by payload for
        :meth:`_peer_over_answer`'s reasons, and it is a positive ask rather than a
        cadence: taking it resends the outstanding over  [see
        :meth:`_took_responder_nak`].

        THE LAST SYMBOL HAS TO BE IN THE AUDIO, because what this draws is a 4.4 s
        DATA over keyed at a half-duplex peer. The frame runs 1.366 s and the arm
        above it opens at ``_SESSION_MIN``, 0.726 s, so the fit names it off its
        first two thirds: driven over the KC9GHZ tape in 0.125 s blocks the accept
        lands 0.616 s INSIDE the burst and the over goes out on top of the NAK it
        is answering, spending two rungs of the retry budget on one ask. The next
        scan names the same NAK 0.134 s past its last symbol, so waiting costs
        nothing  [see :meth:`_peer_drained`, which guards the same way for the same
        reason]. Past ``_GRANT_FRESH_S`` the peer's own listening gap has gone and
        the ask is stale.
        """
        x = np.asarray(samples, dtype=np.float64)
        if not self.called:
            return False
        self._responder_nak_wait_samples = 0
        kind = VF.SESSION_OVER_NAK_RESPONDER
        _heard, at, matched = self._peer_frame(x, kind, self.called, track)
        if not matched:
            kind = VF.SESSION_OVER_NAK_RESPONDER_SHORT
            at = self._short_over_nak_at(x, track)
            if at is None:
                kind, at = self._held_over_nak(x) or (kind, None)
            if at is None:
                return False
        self._nak_held = (len(x) - at - _span(kind)) / MK.FS
        if (stale := self._nak_held + self._backlog) > _GRANT_FRESH_S:
            # Say so. A NAK the scan reached too late is the peer asking and
            # being answered with nothing, and a transcript that prints only the
            # asks it acted on reads that as a peer which never spoke  [see
            # _stream_grant, which reports its own stale grants the same way].
            if not self._stale_nak_logged:
                self._stale_nak_logged = True
                self.io.log(f"{kind.name} from {self.called} named "
                            f"{stale:.2f} s behind the newest audio — "
                            "the peer's listening gap has gone, so the over it "
                            "asks for is not keyed on it")
            return False
        if self._nak_held < 0:
            # A payload fit can identify the NAK before its tail arrives. Wake
            # at that tail instead of the next half-second scan: the latter
            # rejected K0SI's complete queries at +0.51 s on 2026-09-19.
            self._responder_nak_wait_samples = int(np.ceil(-self._nak_held * MK.FS))
            return False
        self._query_start = self._query_audio_at() - (
            len(x) - at + getattr(self, '_callback_lag', 0)) / MK.FS
        return True

    def _first_query_fresh(self) -> bool:
        return not self._tx_retries and (
            self._intermediate_query_attempts == 1 and self._intermediate_query_fresh()
            or self._final_query_attempts == 1 and self._final_query_fresh())

    def _short_over_nak_at(self, x: np.ndarray, track: tuple | None) -> int | None:
        """Where the 16-symbol over-NAK starts in ``x``, or None, on the bar the
        short DATA NAK is held to — 13 of 15 payload tones exact and clear, none
        wrong  [see _peer_data_nak].

        Read only as the answer to the first query of an over never retried,
        which is where VE3WLR keyed it and then 288/1117 to the second. A VARA HF
        responder keyed it too to a wrong-phase query behind a retry it had read
        on 2026-09-19, so there it is still nothing  [doc 24]."""
        if not self._first_query_fresh():
            return None
        kind = VF.for_bw(VF.SESSION_OVER_NAK_RESPONDER_SHORT, self.bw)
        tones = np.asarray(VF.handshake_tones(self.called, kind))
        if isinstance(track, ControlView):
            heard, at = track.payload_fit(tones, len(kind.preamble), require_match=True)
        else:
            heard, at = _payload_fit(x, kind, tones, track, self._band)
        clear = heard[1:] >= 0
        if clear.sum() < 13 or np.any(heard[1:][clear] != tones[1:][clear]):
            return None
        return at

    def _held_over_nak(self, x: np.ndarray) -> tuple[VF.BurstKind, int] | None:
        """The over-NAK answering a query of ours, scored soft and whole on the
        terms :meth:`_held_nak_at` reads the eight-symbol NAK on, and with its
        tail held as :meth:`_held_continue` holds a continue's. K5FIT, 2026-09-27
        15:18Z, answered all three queries about a level-6 over with it: 289/541
        at 2.53 with 6 of 15 tones exact, 288/1117 at 2.46 with 11 of 31, and
        only the third copy, 3.7 dB up, reached the hard bar."""
        if (self.bw not in _BURST_MATCH_BW or len(x) >= _DATA_OVER_MIN
                or self.role != "initiator" or self.turn != _TURN_OURS
                or not (self._intermediate_query_fresh() or self._final_query_fresh())):
            return None
        short = self._first_query_fresh()
        kinds = (VF.SESSION_OVER_NAK_RESPONDER, VF.SESSION_OVER_NAK_RESPONDER_SHORT)
        rivals = (VF.SESSION_DATA_NAK_SHORT, VF.SESSION_DATA_NAK_QUERY,
                  *_QUERY_ANSWERS.values())
        mag = self._cached_power(x, self._band, self._grid)

        def pairs(kind):
            return [(t, t) for t in VF.handshake_tones(self.called, VF.for_bw(kind, self.bw))]
        fits = [(_frame_fit(mag, pairs(k), self._band, self._peer_shift), k)
                for k in kinds[:1 + short]]
        (score, at), kind = max(fits, key=lambda f: f[0][0])
        if score < _BURST_MATCH:
            return None
        rival = max(_frame_score(mag, tones, self._band, self._peer_shift)
                    for tones in (*self._peer_continue_tails().values(),
                                  VF.nak(self.called, self.bw)[1],
                                  *map(pairs, rivals)))
        if score - rival < _CONT_OVER_NAK:
            return None
        held = len(x) - at - _span(kind)
        if held < _CONT_TAIL_HELD:
            self._responder_nak_wait_samples = _CONT_TAIL_HELD - held
            return None
        return kind, at

    def _took_turn_request(self, *, raw: bool = False, query_reply: bool = False) -> bool:
        """The peer asked to become the sender [vara_frames,
        SESSION_TURN_REQUEST_RESPONDER].

        With nothing of our own queued the answer is the release, whatever we
        believe the turn already is — a peer that is still asking has not read the
        one we keyed, and the frame is the only thing that says so. With a queue
        the turn stays here: our own over drains it and the release follows on the
        peer's answer to that, which is where VARA HF stations put it.

        Behind a hand-over of ours the queue does not matter: a VARA HF peer repeats an
        unread hand-over for as long as the peer repeats 1078/1, with data
        queued, and asks behind the 1078/63 that follows (TURN-REQUEST-63).

        Kestrel over the OpenSlot air loop, 3 dB moderate fading, 2026-11-10:
        repeating 850/63 for a lost final ACK, the caller missed the answerer's
        confirmation, and the answerer, having released, asked for the turn.
        Held as unproven, the ask left each end waiting on the other for 78 s.
        """
        self._handover_unheard = False
        if self._final_request_granted and self.turn == _TURN_PEER:
            return raw and self._send_burst(VF.SESSION_DRAINED)
        if self._released and self.turn != _TURN_OURS and self._tx_pending is None:
            self.io.log(f"rx turn-request from {self.called} behind our release — "
                        f"it went unread, releasing again, {len(self._txq)} block(s) queued")
            return self._release_on_ask(idle=self._release_idle)
        if self._receive_ack_recovery is not None:
            # A peer asks only once it has retired its delivery, so it took the
            # final ACK we were repeating and its confirmation went unread. Its
            # ask stands in for that confirmation; ours, 850/1, follows as it
            # does behind the confirmation, and the grant opens our over.
            if self._receive_ack_recovery == 'ack':
                self._owe_nothing()
                self._receive_ack_recovery = 'request'
                self._progressed()
            self.io.log(f"rx turn-request from {self.called} — it took our final "
                        "DATA acknowledgement; requesting the turn")
            return self._tx_turn_request()
        if self._txq or self._tx_pending is not None:
            if self._final_ack_candidate():
                self.io.log(f"rx turn-request from {self.called} — "
                            "a final short over is still unacknowledged")
                if (raw and query_reply and self._stream_owns_turn_request
                        and self._final_query_fresh()):
                    self._final_ack_confirmed = self._tx_pending
                    return self._finish_final_answer()
                return self._query_final_answer()
            if raw and self._final_over_was_read():
                # A responder always keys the ACK before a turn-request, and no
                # VARA HF tape holds a turn-request without a preceding ACK, so a
                # turn-request IN THE TURNAROUND OF our final short over is proof
                # it was read — the BW2300 equivalent of the BW2750 final-answer
                # confirmation the 2026-09-10 BW2300/BW2750 handovers
                # measured, where every wide handover released on the
                # 17-symbol form [K0SI 40 m 2026-09-16]. Grant the turn rather
                # than retaining it and closing.
                self.io.log(f"rx turn-request from {self.called} behind our final "
                            "over — a responder acks before it asks, so the over "
                            "was read; granting the turn")
                changes_turn = self.turn != _TURN_PEER
                if not self._release_on_ask():
                    # The release never reached the air, so the turn is still ours
                    # and so is the over: retiring it here would drop the last
                    # block of the message on a burst the peer never heard. And
                    # the release is NOT owed — `_release_turn` owes it on every
                    # refusal, and that branch runs ahead of the retry and hands
                    # the turn away with the over still pending, which strands it
                    # where nothing retries it  [see idle_keepalive]. The over
                    # comes first; the turn goes back when it is acknowledged.
                    self._release_owed = False
                    self.io.log("the release was not transmitted — retaining the "
                                "turn and the final over for the retry")
                    return False
                self._close_echo_window()
                self._owe_nothing()
                self._settle_host_payload()
                self._tx_pending = None
                self._tx_recovering = False
                self._tx_retries = 0
                self._reset_final_ack_recovery()
                self._into_our_turn = 0
                if changes_turn:
                    self._progressed_past_release()
                return True
            pending = int(self._tx_pending is not None)
            self.io.log(f"rx turn-request from {self.called} — "
                        f"{pending} unacknowledged block(s), "
                        f"{len(self._txq)} queued; retaining the turn (not progress)")
            return False
        changes_turn = self.turn != _TURN_PEER
        keyed = self._release_on_ask()
        if keyed and changes_turn:
            self._progressed_past_release()
        return keyed

    def _release_on_ask(self, idle: bool = False) -> bool:
        """The release the peer's 1078/1 asked for. What answers it is the
        peer's over or its 1078/63, not the poll. Waiting on the poll, the ask
        went 0.45-1.07 s into 1078/63 four times: the band dipped inside it, or never read lit under it, and the
        poll's wait ran out  [see _TURN_IDLE_WAIT_S]."""
        keyed = self._release_turn(idle=idle)
        if keyed and self._release_answer_due:
            self._release_answer_due = False
            self._ask_not_before = time.monotonic() + _TURN_IDLE_WAIT_S
        elif keyed and self.bw != "500" and self.role == "initiator" and not self.chat:
            # The wide CHAT OFF answer is taken to come as BW500's does.
            self._ask_not_before = time.monotonic() + _TURN_IDLE_WAIT_S
        return keyed

    def _progressed_past_release(self) -> None:
        """Progress behind a release just keyed, which keeps that release's
        state: its answer is still due. Cleared, the ask behind it went out
        0.13 s on, across the peer's 1078/63 (tip3-b2a0.6-1)."""
        wait = self._ask_not_before
        self._progressed()
        self._released, self._ask_not_before = True, wait

    def _took_idle_response(self) -> None:
        """The peer answered an idle frame of ours [vara_frames,
        SESSION_IDLE_RESPONSE].

        What it settles is that the peer is listening, and while the turn is ours
        that is the precondition for the next over — so a queue drains on it
        exactly as it drains on the peer's control burst. What it does NOT settle
        is the turn itself: no recording holds this frame answering a turn-request.

        An empty queue keys nothing, and gives nothing back either. The VARA HF station
        that recorded these sessions took this answer and said nothing for 11.7 s,
        and that silence is a station which had ALREADY RELEASED THE TURN: the
        consequence, not the act. Reading it as "do not key this instant" is what
        left the 2026-08-22 session holding a turn it could not spend and probing
        for an answer the gateway had no way to give. The release is the idle
        cadence's [see idle_keepalive], which reads the queue once a tick rather
        than once per burst the peer chooses to answer with.
        """
        self._handover_unheard = False
        if self._receive_ack_recovery == 'request':
            self.io.log('duplicate ACK confirmation while awaiting turn grant (not progress)')
            return
        if self._receive_ack_recovery == 'ack':
            # A VARA HF peer accepted our repeated final-DATA acknowledgement. It has
            # not granted the turn: ask with the long recovery request first.
            self._owe_nothing()
            self._receive_ack_recovery = 'request'
            self._progressed()
            self.io.log('peer confirmed final DATA acknowledgement; '
                        'requesting the turn')
            self._tx_turn_request()
            return
        self._close_echo_window()
        self._into_our_turn = 0
        # The peer answered a burst of ours, which is what the idle budget is
        # counting the absence of  [see _MAX_WITHOUT_PROGRESS].
        self._progressed()
        if self.turn == _TURN_OURS and (self._txq or self._tx_pending is not None):
            action = ("soliciting the outstanding over's answer" if self._tx_pending else
                      f"keying the next of {len(self._txq)} queued over(s)")
            self.io.log("rx session-idle-response — the peer is listening; "
                        + action)
            self._tx_data_over()
        else:
            self.io.log("rx session-idle-response — the peer is listening")

    def _peer_low_record_answer(self, x: np.ndarray, track: tuple) -> bool:
        """A VARA HF BW500 receiver's answer to a record-0 or record-1 over of ours:
        the 32-symbol frame on the 288 stream at the continue's own frame index,
        ``1 + 62*frame``  [vara_frames, SESSION_RETRY_QUERY_ANSWER].

        Read off the noisy VARA HF pair of 2026-09-23: B answered each level-1
        over the caller keyed with 288/1 or 288/373 0.04 s behind its last
        sample and nothing eight symbols long, and the caller took each as the
        continue it stands for."""
        if (self.bw != "500" or self.role != "initiator" or self.turn != _TURN_OURS
                or self._tx_pending is None or self._tx_pending[2] > 1
                or len(x) < _SESSION_NEED):
            return False
        for frame in sorted((*_LEVEL_STEP, *_SECOND_LOST_500)):
            kind = replace(VF.SESSION_INTERMEDIATE_QUERY_ANSWER, preadv=1 + 62 * frame)
            _heard, at, matched = self._peer_frame(x, VF.for_bw(kind, self.bw),
                                                   self.called, track)
            if (matched and 0 <= (held := len(x) - at - _span(kind))
                    and self._fresh_held(held) <= _GRANT_FRESH_S * MK.FS):
                self._continue_frame = (self._tx_pending, frame)
                return True
        return False

    def _took_over_continue(self) -> None:
        """A continue or its query-stream answer confirms delivery and says
        where the next over goes."""
        pending, frame = self._continue_frame or (None, 0)
        self._continue_frame = None
        if pending is not None and pending == self._tx_pending and self.tx_level is None:
            if self._link_high_speed:
                self._singles = (self._singles + 1 if pending[2] == self._top_key()
                                 else 0)
                self._step_level(pending[2], _LEVEL_STEP.get(frame, 0), frame)
            else:
                self._step_speed_limited(pending, frame)
        if not self._link_high_speed and self.bw == "500":
            self._singles = self._singles + 1 if frame == 0 else 0
        self._took_control_burst(continue_reply=True)

    def _step_speed_limited(self, pending, frame: int) -> None:
        """A speed limited link: host levels 1-4 and BW500's frame-10 pair loss."""
        if frame in _SECOND_LOST_500:
            self._unpair()
        step = {**_LEVEL_STEP, **_SECOND_LOST_500}.get(frame)
        if step is not None and pending[2] in self._level_keys():
            self._step_level(pending[2], step, frame)

    def _level_space(self) -> tuple[int, int]:
        """The host levels this link runs through, lowest and highest: 4 to the
        bandwidth's top when high speed capable, and under 4 where a close of the
        peer's or a NAK's fall has put it  [see _note_close_level, _resend_level]; 1 to 4
        when not."""
        if not self._link_high_speed:
            low, top = 1, 4
        else:
            low = min(4, self._close_low, _phy.host_level(self.bw, self._rec500))
            top = _phy.TOP[self.bw]
        bank = banks.current()
        # A partial table bank holds the whole link under its coverage.
        return low, top if bank is banks.BUILTIN else min(top, bank.ceiling(self.bw))

    def _level_keys(self) -> tuple[int, ...]:
        lo, top = self._level_space()
        return tuple(_phy.level_key(self.bw, h) for h in range(lo, top + 1))

    def _top_key(self) -> int:
        return _phy.level_key(self.bw, self._level_space()[1])

    def _step_level(self, key: int, step: int, frame: int) -> None:
        """Move the link ``step`` levels off ``key``, clamped to the level space
        and to what this station keys  [see arq.phy.TX_CEILING]."""
        if not step:
            return
        lo, top = self._level_space()
        host = _phy.host_level(self.bw, key)
        asked = min(max(host + step, lo), top)
        keyed = min(asked, _phy.tx_ceiling(self.bw))
        if asked > keyed:
            self.io.log(f"peer asked level {asked}, keying {keyed} (ceiling)")
        self._relevel(_phy.level_key(self.bw, keyed),
                      f"{self.called} continued at frame {frame}")
        self._tx_requested = asked

    def _relevel(self, level: int, why: str) -> None:
        """Re-carve what is left of the delivery at ``level``, and hold the link
        there: the next delivery starts at it too.

        A pair's second frame is back at the head of the queue by the time a
        continue at frame 10 is taken, so the lower over re-sends it."""
        if refusal := _phy.uncovered(self.bw, _phy.host_level(self.bw, level), "TX"):
            self.io.log(refusal)
            return
        if self.tx_level is not None:
            return
        moved, self._rec500 = level != self._rec500, level
        if moved or self._tx_requested is None:
            self._tx_requested = _phy.host_level(self.bw, level)
        base = _phy.base_level(self.bw)
        caps = [_phy.body_size(self.bw, lv) - 1 for lv in self._tx_recovery_levels]
        caps += [self._tx_payload_size()] * (len(self._txq) - len(caps))
        stop = next((i + 1 for i, (b, c) in enumerate(zip(self._txq, caps))
                     if len(b) < c), None)
        if stop is not None:
            delivery = b"".join(self._txq[:stop])
            take = _phy.body_size(self.bw, level) - 1
            queue = [delivery[i:i + take] for i in range(0, len(delivery), take)]
            if not queue or len(queue[-1]) == take:
                queue.append(b"")
            self._txq = queue + self._txq[stop:]
            self._tx_recovery_levels = [] if level == base else [level] * len(queue)
        if moved:
            self.io.log(f"{why} — the link goes to level "
                        f"{_phy.host_level(self.bw, level)}"
                        + ("" if self._link_high_speed else f" (record {level})"))

    def _took_control_burst(self, *, continue_reply: bool = False, idle: bool = False,
                            ask: bool = False, unresolved: bool = False,
                            recovered: bool = False) -> None:
        """The lawful answer to an over of ours: the turn is ours after all,
        whatever arrived into it before this  [see _over_into_our_turn].

        With no over of ours out it answers our idle poll: a VARA HF peer answered
        the first of seven with a control burst on 2026-09-28."""
        self._handover_unheard = False
        if (unresolved and self.chat and self.bw == "500"
                and self._tx_pending is not None
                and _phy.over_is_last(self._tx_pending[0], self.caller)):
            # A shared preamble does not identify the peer's ACK/idle tail.
            # Waiting once for that tail is not permission to credit DATA if
            # it remains unnamed. Preserve query/retry state and host debt.
            self.io.log("unnamed CHAT control tail — retaining final DATA "
                        "without delivery credit or turn release")
            return
        if self._holding_idle():
            self._close_echo_window()
            self._progressed()
            if ask and not self._txq:
                self._grant_held_turn()
                return
            if idle:
                # Frame 1 is a poll, never the answer to ours: the peer holds the
                # turn, and unanswered it repeats every 2.3 s.
                self.io.log(f"rx control burst frame 1 from {self.called} — its "
                            "poll; the turn is its own")
                self._hand_turn_over()
                self._took_poll()
                return
            self.io.log(f"rx control burst — {self.called} answered our poll")
            return
        if (self._intermediate_query_for is not None
                and self._intermediate_query_for == self._tx_pending
                and not continue_reply
                and not _phy.over_is_last(self._tx_pending[0], self.caller)):
            self.io.log("control after intermediate query probe is not a "
                        "validated continue — retaining pending DATA (not progress)")
            return
        self._intermediate_query_for = None
        self._close_echo_window()
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        self._settle_host_payload()
        closed = (self._tx_pending is not None
                  and _phy.over_is_last(self._tx_pending[0], self.caller))
        quitting = closed and not self._txq and self._pending_is_quit()
        if self._tx_pending is not None:
            self._last_tx_level = _phy.host_level(self.bw, self._tx_pending[2])
        high = (closed and self.chat and self.role == "initiator"
                and self._last_tx_level >= _IDLE_HANDBACK_LEVEL[self.bw])
        if closed:
            self._tx_recovering = False
        self._tx_pending = None
        self._tx_retries = 0
        self._reset_final_ack_recovery()
        if quitting:
            # A stock quitter keys its close 0.1 s behind the answer to its
            # quit, with no release and no ask, host DISCONNECT or not
            # (handover1, handover2, 2026-08-26).
            self.io.log("our quit was answered — closing")
            self.quit_answered = True
            self.disconnect()
            return
        if closed and high and (idle or ask) and not self._txq:
            # Behind a delivery that closed at level 6 or above a VARA HF CHAT ON
            # caller can hand over in 11 symbols [data-census 2026-10-18].
            if idle:
                self._answer_final_ack_idle()
            else:
                self._grant_held_turn()
            return
        if closed or not self._tx_data_over():
            if self._release_turn(idle, traffic=ask, recovered=recovered) and self._txq:
                self._ask_owed = True

    def _pending_is_quit(self) -> bool:
        if (self.chat or self._tx_pending is None
                or self._tx_pair is not None and self._tx_pair[0] == self._tx_pending):
            return False
        return self._tx_payload(self._tx_pending[0]) == _B2F_QUIT

    def _answer_final_ack_idle(self) -> None:
        """Confirm the peer's empty turn after a high-speed final DATA ACK."""
        if self.bw == "500":
            # A stock peer delivers DATA to its host even when it rejects
            # this handback, and a QSY then leaves it repeating frame 1 on the
            # old frequency. The complete f20 holds there at every record
            # (2026-10-25 departure bench); the 11-symbol form KI5IXX's peer
            # took on that bench is frame 20  [VF.idle_answer], not yet keyed
            # here on the air.
            self._release_turn(idle=True)
            return
        if not self._tx_responder_reply(VF.idle_answer(self.called, self.bw)[0],
                                        "caller-idle-answer"):
            return
        self.io.log(f"tx caller-idle-answer keyed-by={self.called} — turn released, "
                    "nothing queued")
        self._hand_turn_over()
        self._handed_high = True

    def _grant_held_turn(self) -> None:
        """The peer's frame 0 while the turn is ours, or behind our 11-symbol
        handover, with nothing here: it has traffic, and a VARA HF holder grants it the
        turn with the caller's frame 13."""
        if not self._tx_responder_reply(VF.caller_turn_grant(self.called, self.bw),
                                        "caller-turn-grant"):
            return
        self.io.log(f"tx caller-turn-grant keyed-by={self.called} — {self.called} "
                    "has traffic")
        self._hand_turn_over()
        self._traffic_granted = self._peer_over

    def _took_stall_answer(self) -> None:
        """The peer answered while it still owed us something: whatever the ladder
        was asking for, it read us  [see :meth:`_reack`, :meth:`_stalled`].

        Nothing is keyed. The frame settles that the peer is listening, which is
        what the give-up budget counts, and the turn is where it already was.
        """
        self._handover_unheard = False
        if self._owed_block:
            self.io.log(f"{self.called} answered a control, but the unread "
                        "window still needs retransmission")
            return
        self._close_echo_window()
        self._progressed()
        self._owe_nothing()

    def _took_responder_release(self) -> None:
        """The peer handed the channel over without being asked: take it, and key
        into the turnaround it opened  [vara_frames, SESSION_TURN_RELEASE_RESPONDER].

        A gateway releases after its own over has been answered, whether or not
        anything asked — three arms of 2026-08-29 keyed it 0.13-0.15 s behind our
        control burst, and it is the same handover read between VARA HF
        stations. Nothing ran the search there: `_stream_grant` owns this frame only
        between a request of ours and its answer, and the turn was the peer's.

        What is owed is a transmission into the turnaround it opened. With a queue
        it is the over; without one the channel goes straight back. Not the idle
        poll of an 11-symbol grant  [see _hold_idle]: the frame is what tells the
        two apart. A grant follows a peer's short close, drained (KD7UHR, and a
        VARA HF station on 2026-09-28); this release followed a full 89-byte greeting over
        broken mid-word, with more to come (KB5LZK, N5TW, 2026-08-29). Neither
        answer is proven here on air: the one release keyed back in time, KE8LVA
        2026-08-30 at 77 ms, drew nothing further.

        The turnaround is short: our answer went out 1.31-1.36 s after the
        gateway's release on 2026-08-29, against the 0.075-0.126 s a caller answers
        in, and by then the gateway had stopped listening  [see :func:`_next_scan`].

        The figure is logged because that fix flew once with its own number
        nowhere in the log, and had to be read back off the recording: on
        2026-08-30 at 05:00z the gateway's last symbol landed at 100.693 s and
        this station keyed at 100.770, so the whole turnaround was 77 ms against
        a window of 126.

        WHAT IS PRINTED IS THE FIRST HALF OF THAT and not the whole of it: the
        audio already held past the release's last symbol when the frame was
        named, which is the term :func:`_next_scan` moves and the only one this
        file can shorten. The rest is the transmit path, which no counter here
        sees. A negative figure is a frame named before its own tail arrived —
        the partial-payload tolerance allows it and it costs nothing.
        """
        self._handover_unheard = False
        self.turn = _TURN_OURS
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        self.io.log(f"rx session-turn-release-responder — {self.called} handed "
                    f"the channel over unasked, named {self._grant_held:+.3f} s "
                    "from its last symbol")
        if self._close_asked_at is not None or self._close_owed_at is not None:
            self.disconnect(acquire=self._close_asked_at is not None)
        elif not self._tx_data_over():
            self._release_turn()

    def _took_drained_handover(self) -> None:
        """The peer's delivery has drained while its release was owed: the turn
        is ours, and a queue goes into the turnaround the frame opened
        [see :meth:`_drained_hands_over`].

        Empty, the turn is held and polled as behind the 11-symbol grant
        [see :meth:`_hold_idle`]: a recorded VARA HF caller keyed
        its frame-1 poll 0.24 s behind this frame, and the callee answered with
        its idle-response, or asks with what it has since queued.
        """
        self._handover_unheard = False
        self.turn = _TURN_OURS
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        self.io.log(f"rx session-drained-responder — {self.called}'s delivery "
                    f"has drained, taking the turn, named "
                    f"{self._grant_held:+.3f} s from its last symbol")
        if self._close_asked_at is not None:
            self.disconnect(acquire=True)
        elif not self._tx_data_over():
            self._hold_idle()

    def _took_turn_grant(self) -> None:
        """The same handover at 11 symbols  [see :meth:`_peer_turn_grant`]."""
        self._handover_unheard = False
        self.turn = _TURN_OURS
        self._asked = 0
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        self.io.log(f"rx turn grant — {self.called}'s control burst handed the "
                    f"channel over unasked, named {self._grant_held:+.3f} s from "
                    "its last symbol")
        if self._close_asked_at is not None:
            self.disconnect(acquire=True)
            return
        if not self._tx_data_over():
            self._hold_idle()

    def _hold_idle(self) -> None:
        """Hold a turn we were handed with nothing to send: poll the peer rather
        than hand the turn straight back.

        VARA HF stations at BW500 and BW2300, 2026-09-28: handed the turn empty, a
        station keys its control burst, frame 1, into the grant's turnaround, then
        every 12.06 s; the peer answers each with session-idle-response, and after
        seven the holder keys the disconnect. Session-drained is keyed by a station
        whose own delivery has just drained, and never again. KD7UHR, 40 m,
        2026-09-28: handed the turn empty, we keyed session-drained at once and on
        every tick after, it answered none of them and dropped the link.
        Behind the 11-symbol grant and the 32-symbol drained frame; the 17-symbol
        handover keeps the release  [see _took_responder_release].
        """
        self._idle_polls = 0
        self._poll_at = time.monotonic()
        self._idle_poll()

    def _holding_idle(self) -> bool:
        """Polling a turn we hold empty, or asking from it for data that came."""
        return (self._poll_at is not None and self.state is VaraState.CONNECTED
                and self._tx_pending is None
                and (self.turn, bool(self._txq)) in ((_TURN_OURS, False),
                                                     (_TURN_ASKED, True)))

    def _ask_held_turn(self, behind: float = 0.0) -> None:
        """Host data for a turn we hold and poll: ask with our control burst,
        frame 0, and deliver once the peer answers with its drained frame.

        VARA HF stations at BW500, 2026-09-29: data queued between polls went out as frame 0 0.16 s after the
        queue, the callee answered 288/807 0.58 s later, and the over followed.
        Keyed straight, our over went unread and the peer timed out (q1, q2).
        Unanswered, frame 0 goes again on the poll's cadence and within its
        count: no recording has shown a VARA HF station's frame 0 go unanswered.

        ``behind`` holds the ask for a frame of the peer's that is due first,
        as our poll's answer is: asked across it, frame 0 lands on it and goes
        unheard (2026-10-21). A VARA HF station asks behind it."""
        self.turn = _TURN_ASKED
        now = time.monotonic()
        self._poll_at = max(now + behind, self._poll_answer_by if self.role == "responder" else 0.0)
        if self._poll_at > now:
            return
        if not getattr(self.io, "receiving", False):
            self._idle_poll()

    def idle_poll_due_in(self) -> float | None:
        """Time until the next idle poll of a turn we hold empty, or until a
        lost handover is asked after, or None. The driver's own tick is 10 s
        behind progress, and the ask's cadence is 12.06: on the tick alone it
        went out 20 s behind the handover it was missing."""
        if self._close_owed_at is not None:
            return max(0.0, self._close_owed_at + _CLOSE_WAIT_S - time.monotonic())
        if self.bw in ('2300', '2750') and self._ack_unheard() or self._chat_ack_repeats():
            if self._held_answer is not None or getattr(self.io, 'receiving', False):
                return None
            return self._due_in(min(self._ack_turn_ask_at, self._acked_at[1] + _ACK_UNHEARD_S))
        if self._holding_idle():
            return self._due_in(self._poll_at)
        ask = self._quiet_peer_ask_due_at()
        if ask is not None:
            return self._due_in(ask)
        ask = self._release_ask_at()
        return None if ask is None or not self._release_ask_clear() else self._due_in(ask)

    def _idle_poll(self) -> None:
        """The poll due now, or the close once the last has gone unspent.

        Outside chat the count is not reset by answers: a VARA HF holder closed
        after seven polls, all answered. Chat keeps polling while answers reset
        the separate no-progress budget."""
        if time.monotonic() < self._poll_at:
            return
        if not self.chat and self._idle_polls >= _IDLE_POLLS:
            self.io.log(f"{_IDLE_POLLS} polls with nothing to send either way — "
                        f"closing the link to {self.called}")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return
        if self.chat:
            if self._since_progress >= _MAX_WITHOUT_PROGRESS:
                self._recovery_report('closing')
                self._recording_reason = 'inactivity or recovery budget exhausted'
                self.disconnect()
                return
            self._since_progress += 1
        self._idle_polls += 1
        first = self._idle_polls == 1 and self.role == "initiator"
        self._poll_at = time.monotonic() + (_IDLE_POLL_FIRST_S if first else _IDLE_POLL_S)
        self.idle_keyed += 1
        count = (f"{self._idle_polls} polls" if self.chat
                 else f"{self._idle_polls}/{_IDLE_POLLS}")
        peer = self.caller if self.role == "responder" else self.called
        if self._txq:
            if self._tx_control_burst():
                self.io.log(f"{len(self._txq)} block(s) queued — asking "
                            f"{peer} for the turn we hold ({count})")
        elif self._tx_control_burst(frame=1):
            self._poll_answer_by = time.monotonic() + _POLL_ANSWER_S
            self.io.log(f"holding the turn with nothing queued — polled "
                        f"{peer} ({count})")

    def _confirm_open(self) -> bool:
        """Our confirm is on the air and the callee has neither delivered nor
        polled since."""
        return (self._confirm_acks is not None and self._confirm_acks < 3
                and self._peer_over == 0 and self.turn != _TURN_OURS)

    def _peer_control_frame(self, x) -> int | None:
        """Which of the peer's control frames, 0 or 1, this burst carries, by its
        tail, or None while the tail is not yet whole. The preamble has already
        said it is one of them."""
        theirs = [VF.control_bursts(self.caller, self.bw, f)[self.role != "responder"]
                  for f in (0, 1)]
        scores = [_burst_match(np.asarray(x, dtype=np.float64), t, self._band,
                               self._peer_shift, self._grid) for t in theirs]
        if max(scores) < _BURST_MATCH:
            return self._soft_control_frame(x)
        return int(scores[1] > scores[0])

    def _took_confirm_ack(self) -> None:
        """The callee acknowledged our confirm with its control burst, frame 0:
        key the confirm again at 32 symbols, which hands it the turn.

        A VARA HF caller does, every time and at both bandwidths: VARA HF stations,
        2026-09-28/29, five sessions. 1551/181 is answered by the ack and the ack by 1550/373 0.57 s
        behind it, the same lattice position at 32 symbols; the callee then
        polls, or delivers if it has something. Keepalive-A, 1550/187, is that
        frame for a confirm at level 4. Without it the callee asked for the turn
        5.4 s later, took our release and keyed 1078/63 every 3.2 s until it
        timed out (p1, p2)."""
        self._confirm_acks += 1
        self._progressed()
        self._released = True
        long = _CONFIRM_LONG[self._confirm_start]
        self.io.log(f"rx control burst — {self.called} acknowledged our confirm")
        self._send_burst(long)

    def _took_peer_close(self, kind='session-disconnect-request-responder') -> None:
        """The callee closed the link  [vara_frames, SESSION_DISCONNECT_REQ_RESPONDER].
        Nothing answers a close  [see disconnect]."""
        self.io.log(f"rx {kind} — {self.called} "
                    "closed the link")
        self._disconnected()

    def _peer_short_close(self, samples, track=None) -> bool:
        """The callee's 16-symbol close, every payload tone and its last symbol
        in the audio: a short frame matched loosely is too easily found."""
        if self.role != 'initiator' or not self.called:
            return False
        kind = VF.SESSION_DISCONNECT_REQ_RESPONDER_SHORT
        if track is None:
            track = _top3_track(samples, band=self._band, bin_offset=self._grid)
        tones = np.asarray(self._burst_tones(self.called, kind), np.int32)
        if not _exact_candidates(track, tones[None, 1:5], _RESP_SHIFTS)[0]:
            return False
        heard, at = _payload_fit(samples, kind, tones, track, self._band)
        return (at + _span(kind) <= len(samples)
                and bool(np.array_equal(heard[1:], tones[1:])))

    def _peer_receiver_close(self, samples, track) -> bool:
        """A complete called-keyed frame-2 close, never a generic ACK shape."""
        if self.role != 'initiator' or len(samples) < _ANSWER_MIN:
            return False
        expected = VF.receiver_disconnect(self.called, self.bw)
        if not _exact_candidates(track, np.asarray(expected)[None, :4], [self._peer_shift],
                                 pair=True)[0]:
            return False
        mag = self._cached_power(samples, self._band, self._grid)
        _score, at = _frame_fit(mag, expected, self._band, self._peer_shift)
        if at + _ANSWER_MIN > len(samples):
            return False
        indices = np.rint((at + np.arange(len(expected)) * MK.HOP + MK._WOFF)
                          / _ACK_GRID).astype(np.int64)
        bins, clear, _ = track
        if indices[-1] >= len(bins):
            return False
        heard = np.sort(bins[indices, :2] - self._peer_shift, axis=1)
        return (bool(np.all(clear[indices, 1] >= _CLEAR_DB))
                and bool(np.array_equal(heard, np.asarray(expected))))

    def _chat_frame(self, x) -> int | None:
        """The peer's control frame where CHAT ON reads it: frame 1 says it has
        nothing queued, frame 0 that it has traffic."""
        if not self.chat:
            return None
        return self._peer_control_frame(x)

    def _chat_tail_due(self, frame: int | None) -> bool:
        """Wait for a control burst's tail under CHAT ON, on the stream, to the
        seven tail symbols behind the preamble that named it; after that it is
        taken unread, with the flown handover. A wake cannot push the next scan
        later, so a one-scan wait came round before the tail was in, and the
        answer to our last over went unread (Kestrel pair, BW500 and BW2300)."""
        if frame is not None or not self.chat:
            self._tail_due = None
            return False
        if self._tail_due is None:
            self._tail_due = self._heard + 8 * MK.HOP
        if self._heard < self._tail_due:
            # Each symbol, so the frame is read as soon as its tail is in.
            self._wake_answer_scan(MK.HOP)
            return True
        self._tail_due = None
        return False

    def _took_peer_control(self, frame: int | None) -> None:
        """The peer's control burst in its own turn behind our release. Under
        CHAT ON frame 0 is its ask, and a VARA HF caller with nothing queued
        answers it with the f13 release; anything else is its poll."""
        self._handover_unheard = False
        if frame == 1 and self._ack_again():
            self.io.log(f"rx {self.called}'s connected-ack again — our f20 went unheard; "
                        "answering it again")
            if self._release_turn(idle=True):
                self._ack_answered = (self.progress, time.monotonic())
            return
        # Any other frame ends the setup: from here frame 1 is a poll.
        self._ack_answered = None
        if frame == 0 and not self._txq and self._tx_pending is None:
            if self._handed_high:
                self._grant_held_turn()
                return
            self.io.log(f"rx control burst frame 0 from {self.called} — it has "
                        "traffic, handing the turn over")
            self._release_turn(traffic=True)
            return
        self._took_poll()

    def _took_poll(self, said: str = "control-burst poll") -> None:
        """The peer's control burst while the turn is its own and nothing is
        queued here: it is polling, and the answer is the idle cadence's burst
        keyed into its turnaround.

        A VARA HF responder handed the channel keys this burst every
        2.3 s from 0.4 s after our release, for 60 s if nothing answers it, with
        its reply queued the whole while. On 2026-09-03 the reply came in every
        run where a keepalive of ours landed whole in the gap behind one poll: the
        poll after it was the last, the responder keyed its turn-request 5.5 s
        later, our release answered that and the over followed — 5 of 5. Keyed
        across a poll the keepalive was not heard and the polling ran on; keyed
        on our own cadence it lands across one two times in five. A release in
        the poll's turnaround restarts the polling: 38 of them answered 28 polls
        on 2026-09-03 and drew nothing.

        Every poll is answered, with keepalive-B, and none is charged: VARA HF
        stations on 2026-09-28 answered all seven of the callee's polls so,
        0.57 s behind each, and the callee closed the link itself at ~84 s. The
        2.3 s polls of 2026-09-03 are the same frame, control stream 1080 frame 1
        (read off 20260903T044347Z-turn-release-rx.wav): the poll repeated
        because nothing answered it, where an answered one comes every 12.06 s.
        """
        self._handover_unheard = False
        self._polled = True
        self._peer_poll_at = time.monotonic()
        self._confirm_acks = None
        if self._close_asked_at is not None or self._close_owed_at is not None:
            self.io.log(f"rx {said} from {self.called} — closing, "
                        "asking in its turnaround")
            if not self._host_ask_blocked():
                self._close_owed_at = None
            if self._close_asks < _TURN_MAX_ASK:
                self._ask_to_close()
            else:
                self.disconnect()
            return
        if self._txq and self._tx_pending is None:
            # A VARA HF station asks in answer to the poll
            # [2026-09-28].
            self.io.log(f"rx {said} from {self.called} — "
                        f"{len(self._txq)} block(s) queued, asking for the turn")
            self._ask_owed = False
            self._ask_behind_poll()
            return
        self.io.log(f"rx {said} from {self.called} — answering in "
                    "its turnaround")
        # Through the cadence, because everything else it decides still applies
        # here — the give-up budget that closes a peer we cannot reach, an owed
        # release, an owed ask, a rung of the ladder. What the flag says is that
        # this tick was ASKED FOR: the peer's turn keys nothing on our own clock,
        # and a poll is not our own clock  [see idle_keepalive].
        self._answering_poll = True
        try:
            self.idle_keepalive()
        finally:
            self._answering_poll = False

    def _took_poll_across_ask(self, said: str = "control burst") -> None:
        """A BW500 control burst other than frame 13 is the peer polling from a
        turn it still holds: ask again in its turnaround and keep the queue
        (gate 5a, 2026-10-21)."""
        self._handover_unheard = False
        self._close_echo_window()
        self.io.log(f"rx {said} from {self.called} across our turn-request "
                    "— not its grant; asking again in its turnaround, "
                    f"{len(self._txq)} block(s) queued")
        self._ask_behind_poll()

    def _ask_behind_poll(self) -> bool:
        """The turn-request in the turnaround of the peer's poll. The poll
        carries the next one too: a repeat on our own clock lands on its
        repeating poll and goes unheard  [see _peer_poll_held]."""
        keyed = self._tx_turn_request()
        self._keyed_on_peer_burst |= keyed
        return keyed

    def _turn_granted(self, samples, said: str | None = None) -> None:
        """The peer answered our turn-request. Take the turn and start sending.

        What the answer *says* is read and logged, never required: an answer named
        by its own waveform passes ``said``, and the control-burst route reads the
        two-tone tail, which carries session state no other route has. What is
        required is that an answer arrived at all — the same positional evidence
        that accepts the connected-ack.
        """
        self._handover_unheard = False
        payload_grant = said is not None
        self.turn = _TURN_OURS
        self._asked = 0
        self._into_our_turn = 0
        self._progressed()
        self._owe_nothing()
        if said is None and len(samples):
            said = VF.control_state(MK.demod_tone_pairs(
                samples, VF.CONNECTED_ACK_NSYM, self._band))
        age = (f", named {self._grant_held:+.3f} s from its last symbol"
               if payload_grant else "")
        self.io.log(f"turn granted (peer answered with {said or 'unread'}{age})")
        if self._close_asked_at is not None or self._close_owed_at is not None:
            self.disconnect(acquire=self._close_asked_at is not None)
        elif not self._tx_data_over():
            self._tx_turn_idle()

    # ---- burst rendering -------------------------------------------------
    def _tx_went_out(self) -> bool:
        """The transport's verdict on the burst just handed to ``tx()``
        [see :meth:`VaraIO.tx_went_out`].

        Asked rather than required, because the seam is duck-typed by design —
        ``station.mail``'s transports never import this module — and a transport
        without the verdict transmits everything it is handed."""
        verdict = getattr(self.io, "tx_went_out", None)
        return verdict() if verdict is not None else True

    def _burst_tones(self, callsign: str, kind: VF.BurstKind,
                     bw: str | None = None) -> list[int]:
        """``kind``'s carriers for ``callsign`` on this session's own alphabet,
        or on ``bw``'s."""
        return VF.handshake_tones(callsign, VF.for_bw(kind, bw or self.bw))

    def _matches(self, tones, callsign: str, kind: VF.BurstKind,
                 bw: str | None = None) -> bool:
        """True when ``tones`` are ``kind`` keyed to ``callsign``, read on this
        session's own alphabet or on ``bw``'s  [vara_frames, for_bw]."""
        return VF.recognize(tones, callsign, VF.for_bw(kind, bw or self.bw))

    def _requests(self, listening: bool) -> tuple[tuple[str, VF.BurstKind], ...]:
        """``(bandwidth, kind)`` for each connect request this station answers.
        Listening at BW2750 that includes BW2300's, which VARA HF brings up at 2300
        [spec 04 §4.2.2]; at any other width, or once a call is pending, only the
        width's own."""
        own = tuple((self.bw, k) for k in (VF.connect_request(self.bw),
                                           VF.connect_request_retry(self.bw)))
        if listening and self.bw == "2750":
            return own + tuple(("2300", k) for k in _NARROW_REQUESTS)
        return own

    def _narrow_to(self, bw: str) -> None:
        """Run the session about to come up at ``bw``, below the width listened
        at; ``listen`` restores that width."""
        self._listened_at = self._listened_at or (self.bw, self.tx_level, self._tx_level)
        self.io.log(f"BW{bw} request heard at BW{self.bw} — session at BW{bw}")
        self.bw, self.tx_level = bw, None
        self._tx_level = self._rec500 = _phy.base_level(bw)

    @property
    def _band(self) -> tuple[int, int]:
        if self._scan_band is not None:
            return self._scan_band
        shift = (0 if self.state in (VaraState.LISTENING, VaraState.DISCONNECTED)
                 else self._peer_shift)
        return MK.band_for(self.bw, shift)

    @contextmanager
    def _mfsk_scan(self):
        # Offset measurements may move the peer mid-scan; power columns must
        # keep the band they were cut on until all fits have finished.
        previous = self._scan_band
        self._scan_band = self._band
        try:
            yield
        finally:
            self._scan_band = previous

    @property
    def _grid(self) -> float:
        """The bin offset every reader on this link is scored on — the peer's own
        measured frequency, or ours until it has been measured."""
        return 0.0 if self._peer_offset is None else self._peer_offset

    @property
    def _peer_hz(self) -> float:
        """Where the peer's carriers sit off our grid, which the index-law
        records are read at: a record-0 bin is 23 Hz wide."""
        return MK.carrier_to_hz(self._peer_shift + self._grid)

    def _note_peer_offset(self, resid: np.ndarray, idx: np.ndarray,
                          base: float) -> None:
        """Take the link's own frequency off a frame this station has just read.

        ``idx`` are the lattice offsets of the symbols that came back confirmed and
        ``resid`` the track they were read from, ``base`` bins off ours — the tone
        shift the frame was matched at plus the grid its track was cut on — so each
        one says how far that symbol's carrier stood from the bin it was counted at
        [see :func:`_top3_track`]. Their median puts the link at ``base +
        residual``, and the first frame to say so sets it outright: the
        alternative is a reader scored half-way between two stations' idea of the
        frequency, which is the one place a two-tone symbol is worse off than at
        either. After that the grid moves :data:`_OFFSET_SLEW` of the way to each
        new reading — a first-order track of the peer's frequency, the way the
        PACTOR receiver in this tree tracks its own.

        The whole offset is tracked and then split into the nearest bin,
        ``_peer_shift``, and the fraction under it, ``_peer_offset``. A peer that
        drifts through half a bin moves the shift rather than pinning the fraction
        at its edge: AA5AF sat at +0.44 on shift -1.

        WHAT MAY MOVE THE GRID IS A FRAME ALREADY IDENTIFIED, never audio a search
        liked the look of. Every caller here has a burst keyed to a callsign in
        hand and :data:`_OFFSET_MIN_TONES` of its symbols confirmed on that
        callsign's own tones, which is the same evidence ``_peer_shift`` is taken
        on and for the same reason: a frequency this file went looking for would
        have nothing to keep it honest, and the readers downstream would then be
        scored on a grid the band chose.

        It is single-tone frames that pay for this and two-tone frames that spend
        it. A half-bin error costs the first nothing, so the reads that measure it
        are exactly the reads it cannot damage.
        """
        if len(idx) < _OFFSET_MIN_TONES:
            return
        measured = base + float(np.median(resid[idx]))
        if self._peer_offset is None:
            total = measured
        else:
            total = self._peer_shift + self._peer_offset
            total += _OFFSET_SLEW * (measured - total)
        self._peer_shift = round(total)
        self._peer_offset = total - self._peer_shift
        if abs(total - self._peer_offset_said) < _OFFSET_SAY:
            return
        self._peer_offset_said = total
        # NOT an `rx <frame>` line, and the transcript's own convention is why:
        # those say a burst was taken, and this says where the station is. A
        # reader counting what a session took reads one as the other.
        peer = self.caller if self.role == 'responder' else self.called
        if self._awaiting_link_setup():
            peer = ''
        self.io.log(f"{peer or 'the peer'}'s carriers sit "
                    f"{MK.carrier_to_hz(total):+.1f} Hz off our grid "
                    "— reading it there")

    def _peer_frame(self, x: np.ndarray, kind: VF.BurstKind, callsign: str,
                    track: tuple | None = None):
        """``(heard, at, matched)`` for ``kind`` keyed to ``callsign`` in ``x``.

        The one way this file reads a peer's payload frame, so that every clean
        read of one also measures where the peer is transmitting
        [see :meth:`_note_peer_offset`].
        """
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        tones = np.asarray(self._burst_tones(callsign, kind), dtype=np.int32)
        if isinstance(track, ControlView):
            heard, at = track.payload_fit(tones, len(kind.preamble), require_match=True)
        else:
            heard, at = _payload_fit(x, kind, tones, track, self._band)
        matched = self._matches([int(t) for t in heard], callsign, kind)
        got = np.flatnonzero(heard == tones)
        if matched and len(got):
            if isinstance(track, ControlView):
                rows = np.rint((track.start - track.source.origin + at
                                + got * MK.HOP + MK._WOFF) / _ACK_GRID).astype(np.int64)
                slots = rows % track.source.capacity
                shift = int(track.source.bins[slots[0], 0]) - int(tones[got[0]])
                self._note_peer_offset(track.source.residual, slots, shift + track.source.offset)
                return heard, at, matched
            idx = np.rint((at + got * MK.HOP + MK._WOFF) / _ACK_GRID).astype(np.int64)
            shift = int(track[0][idx[0], 0]) - int(tones[got[0]])
            self._note_peer_offset(track[2], idx, shift + self._grid)
        return heard, at, matched

    def _query_audio_at(self) -> float:
        return time.monotonic() if self._rx_audio_at is None else self._rx_audio_at

    def _query_age(self, trailing: int) -> float:
        return ((trailing + getattr(self, '_callback_lag', 0)) / MK.FS
                + (0 if self._rx_audio_at is None else time.monotonic() - self._rx_audio_at))

    def _fresh_age(self, trailing: int) -> float:
        """The age a freshness limit is held to. The limits were proven on
        healthy hosts with their own delivery lag inside them, so only the
        backlog past that counts against them; leads and wakes keep the
        stream age."""
        return self._query_age(trailing) + self._backlog

    def _fresh_held(self, held: int) -> float:
        """Held samples as a freshness limit sees them  [see _fresh_age]."""
        return held + self._backlog * MK.FS

    def _complete_query_fit(self, x, kind, want, track=None):
        """All clear payload symbols agree at one complete, fresh alignment."""
        if track is None:
            track = self._cached_control(x, band=self._band, bin_offset=self._grid)
        self._query_missed = None
        bins, clear, _ = track
        if not len(bins):
            return None
        end = len(x) - _span(kind)
        first = end - round((_GRANT_FRESH_S - self._fresh_age(0)) * MK.FS)
        starts = np.arange(-(-first // _ACK_GRID) * _ACK_GRID, end + 1, _ACK_GRID)
        if not len(starts):
            # The gap closed before this search could start: whatever is in the
            # buffer is past it, though only a caller that named a frame knows
            # one is there.
            self._query_missed = self._fresh_age(0), None
            return None
        indices = np.rint((starts[:, None] + np.arange(1, len(want)) * MK.HOP
                           + MK._WOFF) / _ACK_GRID).astype(np.int64)
        inside = (indices >= 0) & (indices < len(bins))
        slots = np.clip(indices, 0, len(bins) - 1)
        known = inside & (clear[slots, 0] >= _CLEAR_DB)
        counts = known.sum(1)
        eligible = (counts >= -(-3 * (len(want) - 1) // 4)) & known[:, -1]
        best = None
        for shift in _RESP_SHIFTS:
            exact = bins[slots, 0] - shift == want[1:]
            good = eligible & np.all(~known | exact, axis=1)
            if not np.any(good):
                continue
            score = int(counts[good].max())
            at, width = _widest(good & (counts == score))
            row = at + width // 2
            if best is None or score > best[0]:
                best = score, int(starts[row])
        if best is None:
            return None
        if (age := self._fresh_age(len(x) - best[1] - _span(kind))) > _GRANT_FRESH_S:
            self._query_missed = age, self._input_clock - (len(x) - best[1] - _span(kind))
            return None
        return best[1]

    def _peer_phase(self) -> int:
        return self._rx_window.alt

    def _repeat_query_500(self) -> bool:
        a = self._rx_window.A
        return bool(a and a.phase == 1 and a.kind in ('continue', 'final'))

    def _received_data_phase(self) -> None:
        self._query_data_due = False
        self._handover_unheard = False
        self._final_request_granted = False
        self._peer_fresh = True
        self._peer_query_phase = None
        self._peer_received_phase = self._rx_window.alt

    def _named_peer_phase(self, phase: int) -> None:
        self._peer_query_phase = phase

    def _tx_playback_end(self, fallback_start: float, samples: int) -> float:
        evidence = getattr(self.io, 'tx_playback_end', None)
        end = evidence() if evidence is not None else None
        return fallback_start + samples / MK.FS if end is None else end

    def _transmit_audio(self, audio, *, packet_kind, level=None, modulation="MFSK",
                        **details) -> bool:
        """Supply identity from the sender, independently of receiving its audio."""
        note = getattr(self.io, "tx_metadata", None)
        if note is not None:
            if level is not None:
                details = _phy.tx_geometry(self.bw, level) | details
            note(protocol="VARA", packet_kind=packet_kind, label=packet_kind,
                 speed_level=level, bandwidth_hz=int(self.bw), modulation=modulation,
                 link_state=self.state, local_role=self.role,
                 caller=self.caller, called=self.called, **details)
        self.io.tx(audio)
        sent = self._tx_went_out()
        # A regrant can start DATA even while the peer already owns the turn.
        # An idle confirmation of its existing empty turn cannot: new traffic
        # there first asks with control f0. Only a new idle hand-back grants DATA.
        handover = packet_kind in (
            VF.SESSION_TURN_RELEASE.name, VF.SESSION_TURN_RELEASE_RESPONDER.name,
            VF.SESSION_DRAINED.name, VF.SESSION_DRAINED_RESPONDER.name,
            'session-turn-grant', 'caller-turn-grant',
            VF.SESSION_CONFIRM.name, 'session-confirm-32')
        idle_handback = packet_kind in (
            VF.SESSION_TURN_IDLE_SHORT.name, VF.SESSION_TURN_IDLE_RESPONDER_SHORT.name,
            'session-post-delivery-idle', 'caller-idle-answer')
        if sent and (handover or idle_handback and self.turn != _TURN_PEER):
            self._handover_unheard = self.bw in ('2300', '2750')
            if self._handover_unheard:
                self._query_data_due = True
        if self._rx_key_active:
            self._rx_key_sent |= sent
        return sent

    def _send_burst(self, kind: VF.BurstKind) -> bool:
        """Key up, synth the MFSK burst, transmit, key down. True when the burst
        reached the transmitter.

        Which callsign keys the burst is the kind's own property and never the
        caller's to choose: every frame in the family is keyed to the CALLED
        station except the two turn frames, which name the station transmitting
        them  [spec 05 §5.3.3]. Which alphabet it goes out on is the session's
        [vara_frames, for_bw], and this is the one place every generated burst
        passes through."""
        callsign = self.caller if kind.keyed_by == "caller" else self.called
        kind = VF.for_bw(kind, self.bw)
        # `finally`, always: an exception between key-up and key-down leaves the
        # transmitter keyed. On a shared band, with an unattended run, that is the
        # one failure here with consequences outside this process.
        self._key(True)
        try:
            sent = self._transmit_audio(MK.synth_burst(callsign, kind), packet_kind=kind.name)
        finally:
            self._key(False)
        # The tx line must say what happened: logging `tx ... keyed-by=` after a
        # tx() the transport declined puts a transmission in the transcript and
        # silence on the band, and `keyed-by=` is what onair_session reads as
        # proof the attempt reached the air.
        self.io.log(f"tx {kind.name} keyed-by={callsign}" if sent
                    else f"{kind.name} was not transmitted")
        if (sent and kind.name in (VF.SESSION_OVER_NAK.name, VF.SESSION_OVER_NAK_SHORT.name)
                and self.bw == "500"):
            # Whichever path keyed it, the answer is a record-0 resend: AA5AF's
            # came 0.3 s behind the one our idle answer keyed on 2026-09-24,
            # CRC-clean offline, and nothing was looking for it.
            self._next_500 = 1
        return sent

    def _tx_session_confirm(self) -> None:
        """Step 6: the initiator's post-CONNECTED confirm burst, keyed to the CALLED
        callsign  [spec 05 §5.3.3]. A VARA HF station expects this after the connected-ack;
        without it the peer sees a silent link.

        On a high speed capable link its frame index starts the called station's first
        over at level 4, 5 or 6  [see _CONFIRM_START]: 4 unless our receiver
        reads higher and the connect-response came in over that level's floor."""
        start = 4
        low = self._link_high_speed and self._setup_ask < 4
        if low and self.low_confirm:
            # Off by default: frames 0-2 sit on the 1 + 30*i lattice VARA HF keys
            # 3, 4, 5 and 6 on (ACK-LEVEL-REQUEST.md; 181 from a VARA HF BW500
            # caller), and no VARA HF station has been seen keying or answering
            # them. A callee that cannot read the confirm loses it.
            start = self._setup_ask
        elif self._link_high_speed and self._heard_db is not None and not low:
            start = next((lv for lv, floor in _START_FLOORS
                          if lv <= _phy.rx_ceiling(self.bw) and self._heard_db >= floor), 4)
        # Under CHAT the answerer greets at the link-setup's ask whatever the
        # confirm says  [_start_at], and that is where we read it.
        expect = self._setup_ask if low and self._chat_profile else start
        self._expect_level, self._lv_owed, self._lv_prompt = expect, True, False
        self._confirm_start, self._confirm_at = start, time.monotonic()
        kind = next(k for k, lv in _CONFIRM_START.items() if lv == start)
        if self._send_burst(kind):
            self._grant_peer_turn()
            self._confirm_acks = 0

    def _start_at(self, start: int, source: str = "confirm") -> None:
        """The level the caller's confirm starts our first over at, within what
        we key."""
        keyed = min(start, _phy.tx_ceiling(self.bw))
        self.io.log(f"the caller's {source} starts our first over at level {start}"
                    + (f", keying {keyed} (ceiling)" if keyed < start else ""))
        self._rec500 = _phy.level_key(self.bw, keyed)
        self._tx_requested = start
        if self._chat_profile:
            # With no confirm to carry it, the level the caller's own overs climb
            # to is its ask: L4 first, then the ask (two VARA HF pairs at BW2300
            # and BW2750, 2026-10-22). The base finder reads the rest.
            self._expect_level = start

    def _connect_answer(self) -> VF.BurstKind:
        return (VF.chat_setup_response(self.bw, self._offer_level) if self._chat_profile
                else VF.connect_response(self.bw, self._offer_level))

    def _offer_for(self) -> int:
        """The setup level our connect-response offers, from how well the request
        reached us: a VARA HF responder grades the request it heard and a weak
        caller gets a lower setup, which is the frame its reader can take
        [see _OFFER_FLOORS]. A request read without the measure is offered the
        base level, as every one was before."""
        heard, self._request_db = self._request_db, None
        # The floors are BW500's: a wide offer stays at the base level.
        if heard is None or self.bw != "500":
            return 4
        level = next((lv for lv, floor in _OFFER_FLOORS if heard >= floor), 1)
        self.io.log(f"the request reached us at {heard:.1f} on the tone measure "
                    f"— offering setup level {level}")
        return level

    def _request_measure(self, x: np.ndarray, kind: VF.BurstKind, at: int) -> float:
        """A connect-request's tones over the band  [_tone_db], read at the payload
        symbols of the fit ``at`` placed in ``x``."""
        mag = self._cached_power(x, self._band, grid=_ACK_GRID)
        off = np.arange(len(kind.preamble), len(kind.preamble) + kind.n_payload) * MK.HOP + MK._WOFF
        idx = np.rint((at + off) / _ACK_GRID).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < len(mag))]
        return _tone_db(mag[idx]) if len(idx) else 0.0

    def _awaiting_link_setup(self) -> bool:
        """Step 4 pending: our connect-response is out and the caller's link-setup
        is the burst that completes the connect."""
        return (self.role == "responder" and self.state == VaraState.CONNECTING
                and self.step == _R_RESP_SENT)

    def _tx_connected_ack(self) -> bool:
        """Step 5: the responder's connected-ack — the link's 11-symbol control
        burst  [spec 04 §4.2C]. True when it reached the transmitter."""
        sent = self._tx_control_burst(int(self._chat_profile))
        self.io.log("tx connected-ack" if sent
                    else "connected-ack was not transmitted")
        return sent

    def _tx_control_burst(self, frame: int = 0) -> bool:
        """The 11-symbol two-tone control burst for our end of the link, frame 0
        unless asked  [see _idle_poll]. True when it reached the air.

        A link's two bursts are keyed to the station that CALLED it AND to the
        bandwidth it came up at, and role picks ours out of the two
        [vara_frames, control_bursts]. The difference is read: the responder's
        keyed from this end leaves a VARA HF station idling to its own timeout, and the
        caller's frees it in the turnaround.

        An MFSK-only responder never learns the caller, so its tail is keyed to
        ``CALLER_UNKNOWN`` and is no link's. It still goes out — a kestrel caller
        reads the preamble and nothing behind it — but not silently.
        """
        if self.caller == CALLER_UNKNOWN:
            self.io.log("the caller was never named — keying a control burst "
                        "whose tail is no link's")
        burst = VF.control_bursts(self.caller, self.bw, frame)[self.role == "responder"]
        self._key(True)
        try:
            sent = self._transmit_audio(MK.synth_tone_pairs(burst), packet_kind="session-control")
        finally:
            self._key(False)
        # Our idle at the answerer's last over, first or repeated, is the last
        # thing keyed: its empty hand-back is due behind it  [see _peer_idle_hand_back].
        self._hand_back_due = (sent and self.role == "initiator" and frame == 1
                               and self.turn == _TURN_PEER and self._over_answer == ("control", 1))
        return sent

    def _tx_over_continue(self) -> bool:
        """The 8-symbol answer to an over with another one behind it
        [vara_frames, over_continue]. True when it reached the air.

        A shorter two-tone burst than the one below, and either it or the
        32-symbol `session-over-response` is the whole difference between reading
        a delivery and taking its first over: answered with the 11-symbol burst at
        its FIRST over a VARA HF responder released the turn with 267 of a 356-byte
        greeting still queued, which is the shape seven gateways returned,
        byte-count and all.

        Its seven state symbols are the link's, keyed to the called station
        [vara_frames, over_continue]. It is behind `OVER_CONTINUE_BURST` at
        the wide bandwidths rather than the default for a session's first
        delivery: at KB5LZK on 2026-08-30 another link's copy drew sixteen
        `session-responder-idle` and no over 2, and the generated 16-symbol
        answer has carried every greeting since. After a handover it answers
        whatever is set  [see _tx_over_response]. BW500 keeps it as the initial
        default: a sender re-keys 0.52-0.56 s after its unkey.

        AT BW500 THE CALLER'S SEVEN REPORT THE OVER JUST ANSWERED — its level,
        and whether its field is 0x81  [vara_frames, over_continue_state]. A
        state never seen on tape has no tail, and an initiator in one declines
        this form; `_tx_continue_answer` selects generated short16 instead.
        """
        burst = self._continue_tail()
        if burst is None:
            return False
        self._key(True)
        try:
            return self._transmit_audio(MK.synth_tone_pairs(burst), packet_kind="over-continue")
        finally:
            self._key(False)

    def _continue_tail(self) -> tuple | None:
        """Our 8-symbol continue on this link, carrying the level we ask the
        peer's next over at  [see _LEVEL_STEP, _answer_step, _irs_step]. The
        step it carries is kept for a query's answer  [see _reanswer_over]."""
        if self.bw == '500' and self._pair_loss_500:
            frame = 10
        elif self._rx_key_active and self._rx_window._pending_key.reanswer:
            frame = self._rx_window._pending_key.step
        elif self._link_high_speed:
            frame = self._irs_step()
        elif self.bw == "500" and (self.role == "initiator"
                                    or (self._peer_over_state is not None
                                        and self._peer_over_state[0] > 1
                                        and self._peer_over_state[1] == 0x81)):
            state = self._peer_over_state
            if not state:
                return None
            frame = self._answer_step()
            ladder = (1, 2, 3, 4)
            self._next_500 = ladder[min(max(state[0] - 1 + {5: -1, 6: 1}.get(frame, 0), 0), 3)]
        else:
            frame = 0
        self._continue_step = frame
        return VF.over_continue_frames(self.called, self.bw, (frame,))[frame][self.role == "responder"]

    def _irs_step(self, closing: bool = False) -> int:
        """The step frame answering the high speed capable over just delivered, and the
        level the peer's next one is then due at  [see _irs_frame]. ``closing``
        is the over that ends the delivery, which our close answers by naming
        that level  [see _close_byte]."""
        self._note_recovery()
        level, quality = self._rx_read
        if self.bw == "500" and level <= 4 and quality is not None:
            # Read on the P0 host scale; the index-law rule is on the channel's.
            quality = _RX500.channel_snr(quality)
        frame = _irs_frame(level, quality, _phy.rx_ceiling(self.bw), self.bw)
        hint = self._peer_hint
        if self._link_high_speed and not closing and hint is not None and _LEVEL_STEP[frame] >= 0:
            if hint == 0:
                frame = 5 if level > 1 else 0
            elif hint in (1, 2):
                frame = 0
            elif hint in (3, 4, 5):
                frame = _STEP_FRAME[min(_LEVEL_STEP[frame], hint - 2)]
        if self._rx_hold is not None:
            failed, mark = self._rx_hold
            if mark is None:
                mark = self._peer_over
                self._rx_hold = (failed, mark)
            since = self._peer_over - mark
            if since >= 4:
                self._rx_hold = None
            elif level > 4 and _LEVEL_STEP[frame] > 0:
                step = 1 if since == 0 else _LEVEL_STEP[frame]
                if level + step == failed:
                    step -= 1
                frame = _STEP_FRAME[step]
        if closing and (quality is None or frame != 5):
            # A VARA HF close names the level it heard; ours names one lower only
            # on a measured weak read, and never climbs on one.
            frame = 0
        self._expect_level = min(max(level + _LEVEL_STEP[frame], 1), _phy.TOP[self.bw])
        self._next_500 = min(self._expect_level, 4)
        self._rx_resend, self._rx_failed = None, False
        return frame

    def _answer_step(self) -> int:
        """The continue frame for the over just read: one level up after two
        read clean in a row below the base, and otherwise the same level.

        We asked for more on a fixed table: two levels up behind every level-2
        over and one behind every level-1 over, whatever the channel. K5FIT
        on 40 m, 2026-09-24 05:30Z, went from level 2 to 4 on it, and the
        next level-4 over was lost. A VARA HF receiver steps one level at a time,
        on the strength of what it hears; ours steps on what it has read."""
        level, marker = self._peer_over_state
        if level > 1 and marker == 0x81:
            return 5
        if level < 4 and self._read_streak >= 2:
            self._read_streak = 0
            return 6
        return 0

    def _read_level(self) -> int:
        """The host level our close names for the peer's next delivery: the one
        we last read it at, where a VARA HF close names what its receiver heard.
        We used to name 4 whatever we could read."""
        state = self._peer_over_state
        return state[0] if self.bw == "500" and state else _phy._VARA_SHORT_END[0]

    def _limited_peer(self) -> None:
        """The callee keyed its first over at 4 where our confirm started it
        higher, with nothing of ours between and inside the first window. A
        high speed capable station obeys the confirm, so this one is speed limited: the link
        runs levels 1-4 from here. Behind our NAK, or a first over we never
        heard, a high speed capable station falls to 4 as well, and proves nothing."""
        self._link_high_speed, self._lead, self._lv_armed = False, None, False
        self._expect_level = self._rx_read[0]
        self.io.log(f"{self.called} keyed its first over at level 4 against our "
                    f"confirm's {self._confirm_start} — a speed limited station; the link "
                    "runs levels 1-4")

    def _close_byte(self) -> int:
        """The byte ahead of ``82`` in our close: the level we will read the
        peer's next delivery at, which on a high speed capable link is the one our
        last continue asked  [see _irs_step, _note_close_level]."""
        return self._expect_level if self._link_high_speed else self._read_level()

    def _tx_over_response(self, last: bool) -> None:
        """Answer one identified DATA over and leave the peer transmitting
        [spec 05 §5.3.3].

        ``last`` picks the burst, and the over itself is what says which
        [see :func:`arq.phy.over_is_last`]: a full body has another over behind it
        and draws a continue-class frame, a short body closes the delivery and
        draws the 11-symbol control burst below.

        Three continuation forms remain selectable: generated 32-symbol
        (1.366 s), generated 16-symbol (0.683 s), and the 8-symbol burst (0.341 s).
        ``over_continue`` governs the initial delivery and
        ``over_continue_after`` the deliveries after a handover. Defaults are
        generated16 at BW2300/BW2750 and the burst at BW500;
        post-handover defaults remain generated16. The BW2750 choice avoids the
        repeated-idle recovery seen with a copied tail on the exact KC9GHZ
        greeting; its original W1AW success did not establish that tail's
        portability between sessions. The final ACK below is unchanged by this
        choice [see OVER_CONTINUE_ANSWERS, over_continue_default].

        The control burst was measured between VARA HF stations
        passing the turn to each other on 2026-08-26, each direction recorded
        separately so every burst is attributed by which recording holds it. Across three sessions each station answered
        every DATA over with this burst and with nothing else — thirteen
        occurrences, 0.470 s, 0.16 s into the turnaround, preamble 4 of 4 at every
        one — and the peer's release followed 0.13-0.14 s later. Not one
        32-symbol frame appears in either direction in any of the three, so
        `session-over-response` is not what a real caller keys here.

        Every over in those three was a LAST over: no delivery in them ran past
        one, which is why the burst above did not appear until a link moved 600
        bytes. "Every DATA over" was true of what was on those tapes and not of
        the protocol, and reading it as the protocol is what took one over out of
        every gateway greeting this station has ever been sent.

        What that cost, measured the same way: answered with the 32-symbol
        frame a responder repeats its over four times and then falls into its own
        idle cadence; answered with this one it hands the turn straight back.

        The seven state symbols behind the fixed preamble are the link's, as at
        step 5  [vara_frames, control_bursts]: each VARA HF station answered
        every over of the three sessions with its own unchanging tail.

        Whatever the last over still owed is settled here: the peer sending on is
        the answer to it having landed, since a sender that was not acknowledged
        repeats instead  [see :meth:`_reack`]. What this one owes is set behind
        the burst that goes out.
        """
        self._owe_nothing()
        self._released_form = None
        # A close ends the peer's delivery: nothing more is due from it at a
        # level until the turn has been ours.
        self._lv_owed = self._lv_prompt = not last
        if last:
            if (self._link_high_speed and self.bw == "500" and self._rx_read
                    and self._rx_read[0] <= 4):
                # The close carries no step, and our next close names the
                # level we read this one at, stepped by its reading: a weak
                # path's next delivery starts lower, as a delivered frame read
                # at low SN steps down  [_irs_step].
                self._irs_step(closing=True)
            # Under CHAT a VARA HF station says idle with frame 1 and traffic
            # with frame 0, the caller at the answerer's last over as well
            # (BW500 pairs 2026-10-18; s2s-2300 and s2s-2750, 2026-10-22);
            # plain answers frame 0 either way.
            chat = self._chat_profile or self.role == 'initiator' and self.chat
            frame = int(chat and not self._txq)
            self._over_answer = ("control", frame)
            if self._tx_control_burst(frame):
                if self.bw in ('2300', '2750'):
                    self._ask_owed = False
                self._notify_received_over_acknowledged()
                self._peer_run_500, self._peer_paired_500 = 0, False
                self._peer_delivery_open = False
                self.io.log("tx per-over response — 11-symbol control burst "
                            "(the over is short, so the delivery ends here)")
            return
        answer = self.over_continue_after if self._handed_over else self.over_continue
        if self._link_high_speed:
            # A high speed capable caller answers the callee's first over with the
            # 32-symbol frame, and every other answer is the burst; both carry
            # the step  [see _tx_continue_answer].
            answer = (OVER_CONTINUE_GENERATED
                      if self.role == "initiator" and self._peer_over <= 1
                      else OVER_CONTINUE_BURST)
        # Accepting DATA creates the ACK obligation even when the transport
        # cannot key now. A fresh peer gap must retry that ACK, not a keepalive.
        self._answer_owed = _OWED_OVER
        self._reack_frame = answer
        # The obligation exists even when keying is refused. A later query
        # must repeat this ACK, never the previous delivery's saved answer.
        self._over_answer = ("continue", answer)
        why = ("(the over is full, so another follows it"
               + (", and the peer is sending again after a handover)"
                  if self._handed_over else ")"))
        went = self._tx_continue_answer(answer)
        if went is None:
            self.io.log("per-over ACK transmission declined — acknowledgement still owed")
            return
        self._reack_frame = went
        self._over_answer = ("continue", went)
        self.io.log(f"tx per-over response — {OVER_CONTINUE_NAMED[went]} {why}")

    def _tx_continue_answer(self, answer: str, step: int | None = None) -> str | None:
        """Key one continue-class answer to an intermediate over, and return which
        of them reached the air  [see OVER_CONTINUE_ANSWERS]. None when none did.

        The generated frame is the fallback rather than a fourth setting: an
        8-symbol burst that did not go out still owes the peer an answer.
        ``step`` is the step frame it carries again, where a query asks after
        an answer already keyed  [see _reanswer_over].
        """
        # A BW500 caller's tail reports the over's state, and one never seen on
        # tape has none; generated short16 is the bounded fallback, including
        # when the recovery ladder selects the burst again.
        if answer == OVER_CONTINUE_BURST and self._continue_tail() is None:
            self.io.log(f"no continue tail is known for {self.called} in this "
                        "state — using the generated short answer")
            answer = OVER_CONTINUE_SHORT
        if self._rx_key_active and not self._rx_window._pending_key.reanswer:
            self._reack_frame = answer
        if answer == OVER_CONTINUE_BURST and self._tx_over_continue():
            return OVER_CONTINUE_BURST
        # Generated continues use the same role split as the two-tone answer
        # stream: caller 60/61, responder 288/289. The established solicited
        # intermediate ACK (SESSION_INTERMEDIATE_QUERY_ANSWER) is the responder's
        # 32-symbol frame at this same position; the handshake ACK is separate.
        role_offset = 228 if self.role == 'responder' else 0
        short = replace(VF.SESSION_OVER_RESPONSE_SHORT,
                        seed_off=VF.SESSION_OVER_RESPONSE_SHORT.seed_off + role_offset)
        if answer == OVER_CONTINUE_SHORT:
            self._continue_step = 0
            if self._send_burst(short):
                return OVER_CONTINUE_SHORT
        kind = replace(VF.SESSION_OVER_RESPONSE,
                       seed_off=VF.SESSION_OVER_RESPONSE.seed_off + role_offset)
        if step is not None:
            self._continue_step = step
        elif self._link_high_speed:
            self._continue_step = self._irs_step()
        else:
            self._continue_step = 0
        kind = replace(kind, preadv=1 + 62 * self._continue_step)
        if self._send_burst(kind):
            return OVER_CONTINUE_GENERATED
        return None

    def _reack(self, *, query_start=None, recognized=None) -> bool:
        if (self._rx_window.A is None and self._rx_window.W is None
                and self._answer_owed == _OWED_OVER and (self._owed_block or self._rx_failed)):
            self._grant_rx_window(greeting=False)
        if self._answer_owed == _OWED_RELEASE and (
                self._rx_window.A is None or self._rx_window.A.kind != 'final'):
            keyed = self._reack_release()
            if keyed:
                self._keyed_on_peer_burst = True
                self._since_progress += 1
                self.idle_keyed += 1
            return keyed
        if self._answer_owed is None and self._rx_window.A is None:
            return False
        if self._owed_block and not self._has_idle_over_nak() and not self._nak_on_tape() and self.bw != '500':
            self.io.log("unread window still missing — no caller's NAK is on tape; closing")
            self._record_rx_report(self._rx_window._report(
                'R8', "unread window still missing — no caller's NAK is on tape"))
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return False
        if recognized is None:
            recognized = bool(self._answering_poll)
        return self._rx_query(event='R', explicit=False, recognized=recognized,
                              query_start=query_start)

    def _has_over_nak_frame(self) -> bool:
        """The called-keyed ``SESSION_OVER_NAK`` is generated for this link.

        The CALLSIGN generates the frame, and the bandwidth does not: VARA HF W9SSJ
        keys it behind the responder's 683 idle at both wide bandwidths — all 32
        symbols on the 2026-09-16 BW2750 VARA HF recording, and 31 of 31 across 20
        keyings at BW2300  [docs/protocols/vara/20-peer-turn-measurements.md].
        Says nothing about the responder role, where no such frame is on tape.
        """
        return self.role == "initiator" and self.caller.upper() == "W9SSJ"

    def _has_idle_over_nak(self) -> bool:
        """Measured wideband caller RECOVERY, distinct from the short NAK and from
        the idle answer above.

        VARA HF W9SSJ at BW2750 requests unread DATA behind the responder's idle
        using the called-keyed SESSION_OVER_NAK, and the responder returns the
        missing bytes at levels 2,3,4
        [see _reack_over, _stream_recovery_cue].

        Only that bandwidth has the retransmission ladder on tape, so only it
        drives the recovery.

        Widening this to BW2300 on 2026-09-18 was wrong and is recorded here so it
        is not tried again from the same reasoning. The unread-window recovery and
        the caller's own NAK are different mechanisms: at BW2300 an over that will
        not decode is answered with the caller's NAK  [vara_frames.nak]
        [test_vara_nak.py::test_the_caller_keys_its_own_nak_when_an_over_will_not_decode],
        and routing that case through this predicate keyed nothing at all. Eight
        tests across four files caught it. Whether BW2300 should ALSO have an
        idle-anchored ask is open, but it is a second frame in a second situation,
        not this predicate.
        """
        return self._has_over_nak_frame() and self.bw == "2750"

    def _answer_peer_idle(self) -> bool:
        """The one burst a VARA HF caller keys back at the peer's own idle cadence,
        with the turn the peer's and nothing owed. True when it went out.

        Measured 2026-09-16 against a VARA HF station, 45 of 45 idles answered at
        both bandwidths: `session-responder-idle` (683) draws one
        `session-over-nak` and `session-responder-over-idle` (745) one
        `session-keepalive-a`, each 0.11-0.14 s behind the idle's tail, one per
        idle, on the peer's cadence rather than ours
        [docs/protocols/vara/20-peer-turn-measurements.md].

        NEITHER IS CHARGED TO THE GIVE-UP BUDGET. The budget counts the peer's
        silence, and a frame this station read and answered is the opposite of
        silence; charging it closed a live link in twenty seconds at the peer's own
        3.5 s idle rate, over a log holding the six bursts it had just read
        [see idle_keepalive, ``_MAX_WITHOUT_PROGRESS``]. Nor is either progress:
        the frame says the peer is transmitting and nothing more, which is what a
        stalled session looks like too  [see _peer_responder_idle].

        AND NEITHER MAY DEFER THE TICK THAT SPENDS THAT BUDGET. ``idle_keyed`` is
        not a statistic: :func:`kestrel_connect.mail_session` restarts its
        keepalive deadline whenever ``(progress, idle_keyed)`` moves, so counting
        an answer there pushes the give-up tick back by a whole cadence. The
        answers go out at the PEER's rate, which is faster than ours — modelled
        against a 745 every 3.5 s, no tick ever fired, `_since_progress` stayed at
        zero and the link held for 115 transmissions in 400 s, which is the
        2026-08-16 failure `_MAX_WITHOUT_PROGRESS` exists to stop. So this path
        keeps its own count and leaves the driver's clock alone.
        """
        if self._rx_window.W is not None or self._rx_window.A is not None:
            return self._rx_query(event='R', explicit=False, recognized=True)
        if self._txq or self._tx_pending is not None:
            return self._ask_in_gap()
        if self._idle_kind is VF.SESSION_RESPONDER_OVER_IDLE:
            kind = VF.SESSION_KEEPALIVE_A
        elif self._has_over_nak_frame():
            if self._first_over_owed() or self._query_data_due:
                self._grant_rx_window(greeting=False)
                return self._rx_query(event='R', explicit=False, recognized=True)
            kind = VF.SESSION_OVER_NAK
        else:
            return False
        if not self._send_burst(kind):
            return False
        # One rung per turnaround: the idle tick must not key a second burst into
        # the gap this one already answered  [see _reack, idle_keepalive].
        self._keyed_on_peer_burst = True
        self.idle_answers += 1
        return True

    def _owes_turn(self) -> bool:
        """A caller in the peer's turn with DATA of its own waiting, and nothing
        of the peer's unread: every idle the peer keys is answered with the
        turn-request.

        VARA HF stations at BW500 and BW2300, 2026-09-29 (four sessions; eight more
        without a resend): the caller's s852 idx0 ack of the
        callee's last over is lost, and the callee polls 289/361 then 288/745,
        or 8-symbol idx11, 289/331 then 288/683, every 3.13 s. The caller answers
        every one with the turn-request 0.08-0.14 s behind it, twelve in a row
        with no cap, and never keepalive-a, a second control burst or an
        over-NAK. The callee releases with 288/807 to the first it hears."""
        return (self.role == "initiator" and self.state == VaraState.CONNECTED
                and self.turn != _TURN_OURS
                and bool(self._txq or self._tx_pending is not None)
                and self._answer_owed != _OWED_OVER and not self._owed_block
                and self._held_answer is None and self._rx_resend is None
                and not self._nak_data_due and not self._granted_over_unread())

    def _peer_over_outstanding(self) -> bool:
        """An over of the peer's delivery is due: the next one our continue
        asked for, or the resend our NAK did. No ask goes across either.

        The continue counts only while its window still holds the answer: a
        turn change drops it, and a debt nothing can repeat or read must not
        hold the queue."""
        return (self._rx_resend is not None or self._answer_owed == _OWED_OVER
                and (self._rx_window.A is not None or self._rx_window.W is not None))

    def _ask_in_gap(self) -> bool:
        """The turn-request, keyed into the gap the peer's idle just opened.

        The gap is already the caller's to key in  [see _a_gap], so the transport
        still reading the idle's tail is no reason to wait: K5FIT, 40 m BW500,
        2026-09-29 01:14Z, named its 745 +0.045 s behind the last symbol, and the
        ask deferred there was charged as spent, keepalive-a went out instead and
        cleared it, fourteen times over, to the mail timeout.

        Not charged to the give-up budget and not ``idle_keyed``, for
        :meth:`_answer_peer_idle`'s reasons: the peer keying is the opposite of
        the silence the budget counts."""
        if self._needs_final_ack_recovery():
            return self._repeat_final_ack()
        if not self._tx_turn_request():
            return False
        self._ask_owed = False
        self._keyed_on_peer_burst = True
        self.idle_answers += 1
        self.io.log(f"asked for the turn in {self.called}'s gap "
                    f"({self._asked} unanswered), {len(self._txq)} block(s) queued")
        return True

    def _needs_final_ack_recovery(self) -> bool:
        return (self.bw == '500' and self.chat and self.role == 'initiator'
                and self._answer_owed == _OWED_RELEASE
                and self._tx_pending is None and not self._owed_block
                and self._held_answer is None and self._rx_resend is None
                and bool(self._txq))

    def _repeat_final_ack(self) -> bool:
        if not self._rx_key_active and self._rx_window.A is not None and self._rx_window.A.kind == 'final':
            self._consume_located_unread()
            return self._perform_rx_actions(self._receive_window_event('Q',
                budget=self._since_progress < _MAX_WITHOUT_PROGRESS), final_repeat=True)
        # After losing the final ACK,
        # a VARA HF caller repeats caller-keyed 850/63, then asks with 850/1 only after
        # the peer's idle-response. A short request skips that recovery stage.
        if not self._send_burst(VF.SESSION_TURN_IDLE):
            return False
        self._receive_ack_recovery = 'ack'
        self.turn = _TURN_PEER
        self._ask_owed = False
        self._keyed_on_peer_burst = True
        self.idle_answers += 1
        self.io.log('repeating final DATA acknowledgement; waiting for peer '
                    'confirmation before requesting the turn')
        return True

    def _reack_over(self, *, query_start=None) -> bool:
        return self._rx_query(event='R', explicit=False, recognized=True, query_start=query_start)

    def _missing_nak(self, other: VF.BurstKind) -> VF.BurstKind:
        """The missing-DATA NAK, ``other`` but for a BW500 caller. VARA HF keys 60/1117
        while nothing of the delivery has been read and 61/541 once an over of
        it has. Pat at 0.6 RMS of noise,
        2026-10-21: 60/1117 behind four read overs drew only the peer's idles, four
        times, and the link closed with the message unread."""
        if self.bw != "500" or self.role != "initiator":
            return other
        return VF.SESSION_OVER_NAK_SHORT if self._delivery_read else VF.SESSION_OVER_NAK

    def _nak_owed_over(self, *, quiet_retry=False) -> bool:
        if (self._rx_window.A is None and self._rx_window.W is None
                and (self._lv_owed or self._rx_failed or self._owed_block)):
            self._grant_rx_window(greeting=False)
        return self._rx_query(event='R', explicit=False, recognized=not quiet_retry)

    def _key_rx_nak(self, *, quiet_retry=False, reanswer=False, budgeted=True) -> bool:
        """A high speed capable peer idling with an over of its due is waiting for the
        answer to one this end did not read, and a positive frame there is
        read as that over's acknowledgement: the over is lost. A VARA HF IRS
        keys its short over-NAK behind the ISS's poll, and the resend comes
        lower  [docs 06 §6.2, GEARSHIFT-OBSERVED §3; see _resend_level]. A BW500
        caller keys 60/1117 there instead, 0.1 s behind the responder's short
        idles on 2026-09-27  [vara_frames,
        SESSION_RESPONDER_IDLE_SHORT]."""
        if budgeted and self._reacks >= _REACK_MAX:
            return self._reack_spent()
        if getattr(self, '_rx_nak_form', None) == 'crc' and not reanswer:
            again = self._rx_failed
            if self.bw == '500' and self.role == 'initiator':
                again = not self._delivery_read
            if again:
                sent = self._send_burst(VF.SESSION_DATA_NAK_SHORT if self.role == 'responder'
                                        else VF.SESSION_DATA_NAK_CALLER_SHORT)
            else:
                burst = VF.nak(self.called, self.bw)[self.role == 'responder']
                self._key(True)
                try:
                    sent = self._transmit_audio(MK.synth_tone_pairs(burst), packet_kind='data-nak')
                finally:
                    self._key(False)
            if sent:
                self._advance_resend(missing=False)
                self._peer_run_500, self._peer_paired_500 = 0, False
                self._nak_unkeyed_at, self._nak_unheard = time.monotonic(), False
                self._lv_armed = bool(self._read_levels())
                self._recovery_naks += 1
                self._recovery_report('requested')
                self.io.log(f'rx expected DATA at level {self._rx_read[0]} failed '
                            f'({self._unverified_rx_context()}): NAK, '
                            f'retry due at level {self._expect_level}')
            return sent
        if self._owed_recovery or getattr(self, '_rx_nak_form', None) == 'direct':
            generated = self._has_idle_over_nak() or (
                self.bw == '500' and self.role == 'initiator')
            sent = (self._send_burst(self._missing_nak(VF.SESSION_OVER_NAK))
                    if generated else self._tx_nak())
            if sent:
                self._reacks += int(budgeted)
                self.io.log(f'tx NAK ({self._reacks}/{_REACK_MAX}) — unread window still missing')
                self._peer_run_500, self._peer_paired_500 = 0, False
            elif self._nak_on_tape() or generated:
                self.io.log('NAK transmission declined — unread window still owed')
            return sent
        kind = self._missing_nak(VF.SESSION_OVER_NAK_SHORT)
        if self.role == "responder":
            kind = (VF.SESSION_OVER_NAK_RESPONDER if self._rx_resend
                    else VF.SESSION_OVER_NAK_RESPONDER_SHORT)
        if not self._send_burst(kind):
            return False
        self._peer_run_500, self._peer_paired_500 = 0, False
        self._reacks += int(budgeted)
        level = self._expect_level
        if not self._nak_unheard:
            self._advance_resend(missing=True)
        elif self._rx_resend and not self._rx_resend[1][-1]:
            # The peer queried across our NAK of a read-but-bad over: to it that
            # over probably drew this missing-DATA NAK instead. Timing does not
            # prove the direct NAK was unheard: retain the rate reached if it
            # heard both replies, for complete CRC-clean base DATA only.
            # KL7QR 2026-10-25 sent L3 after 6,N,M while we predicted 6,M,M=L1.
            start, failures, run = self._rx_resend
            self._rx_retry_rates.add(_resend_level(self.bw, start, failures + (True,), run))
            self._rx_resend = start, failures[:-1], run
            self._advance_resend(missing=True)
        self._nak_unkeyed_at, self._nak_unheard = time.monotonic(), False
        self._lv_armed = bool(self._read_levels())
        self._recovery_naks += 1
        self._recovery_report('requested')
        peer = self.caller if self.role == "responder" else self.called
        timing = 'after a quiet receive timeout' if quiet_retry else 'in its cadence'
        self.io.log(f"{peer}'s over due at level {level} was not read — "
                    f"NAK ({self._reacks}/{_REACK_MAX}) {timing}, "
                    f"its resend due at level {self._expect_level}")
        return True

    def _reack_on_idle(self) -> bool:
        """The peer's idle, answered by one rule on a high speed capable link in
        its turn with an over of its due. Begun too soon behind a positive answer
        for an over between, it did not hear the answer, which goes again;
        behind our NAK, or behind an emission as long as an over, an over of its
        went unread, and it draws the over-NAK. KC9GHZ, 2026-09-27 05:32Z: its
        greeting went unread behind our NAK, which owes nothing, and its 745
        drew keepalive-a. With neither, it draws what a VARA HF caller keys  [see
        _answer_peer_idle]. A spent ladder with the over still owed starts
        again rather than fall to keepalive-a."""
        receiving = self._link_high_speed and self.turn == _TURN_PEER and self._lv_owed
        detected = receiving and not self._answer_unheard() and self._over_heard()
        # An existing obligation can dispatch the NAK too; record the DATA
        # event before either route can consume its answer's phase.
        if detected:
            self._owe_unread_over()
        if self._reack(recognized=True):
            return True
        if self._answer_owed is None and receiving and (self._rx_failed or detected):
            self._answer_owed = _OWED_OVER
            return self._reack(recognized=True)
        return False

    def _track_band(self, samples) -> None:
        buf = np.asarray(samples, np.float64)
        if len(self._em_buf):
            buf = np.concatenate([self._em_buf, buf])
        self._em_buf = buf
        n = len(buf) // _OVER500_COL
        if not n:
            return
        self._em_buf = buf[n * _OVER500_COL:]
        e = self._band_columns(buf)
        env = self._em_env = np.concatenate([self._em_env, e])
        self._em_hist = np.concatenate([self._em_hist, e])[-_OVER500_HIST:]
        # The caller's band is read every block of a turn that can run minutes:
        # a column's means are taken once, and the floor's window kept sorted.
        for track, kernel in ((self._em_wide, _LIT_KERNEL), (self._em_fine, _FINE_KERNEL)):
            first = max(0, len(env) - n - len(kernel) + 1)
            if len(env) >= len(kernel):
                track.extend(first, np.convolve(env[first:], kernel, "valid"))
        for value in e.tolist():
            self._em_recent.append(value)
            bisect.insort(self._em_sorted, value)
            if len(self._em_recent) > _LIT_HIST:
                self._em_sorted.pop(bisect.bisect_left(self._em_sorted, self._em_recent.popleft()))

    def _band_quiet_s(self) -> float | None:
        """Seconds of the band at its floor behind the last column the peer lit
        since our unkey, negative while it is lit, None before anything is."""
        env, hist = self._em_env, self._em_hist
        if self._em_quiet[0] is env:
            return self._em_quiet[1]
        cols = min(_LIT_COLS, len(env))
        if cols < 3 or len(hist) < _FLOOR_SPAN:
            quiet = None
        else:
            # A low quantile of the last 10 s, not the floor `_over_heard` takes: our
            # mute residue and digital silence sit far under the band and would call
            # the band itself lit, a 20 s median lags a band that drifts, and the peer's
            # overs fill up to two thirds of a busy exchange.
            ranked, mid = self._em_sorted, len(self._em_sorted) // 2
            lit_at = _LIT_RATIO * (ranked[mid] if len(ranked) % 2
                                   else (ranked[mid - 1] + ranked[mid]) / 2)
            if cols == _LIT_COLS:
                k = self._em_wide.last(lit_at)
            else:
                lit = np.flatnonzero(np.convolve(env, np.ones(cols) / cols, "valid") > lit_at)
                k = lit[-1] if len(lit) else None
            if k is None:
                quiet = None
            else:
                # The wide window says a burst was there; three columns place its
                # end, which the wide one smears by up to its own length.
                fine = self._em_fine.last(lit_at)
                end = (fine + 2 if fine is not None and fine >= k else k + cols // 2)
                quiet = (-1.0 if end >= len(env) - 1
                         else (len(env) - 1 - end) * _OVER500_COL / MK.FS)
        self._em_quiet = (env, quiet)
        if quiet is not None and self._em_lit_at is None:
            self._em_lit_at = len(env)
        return quiet

    def _band_columns(self, x) -> np.ndarray:
        """The band's energy in each whole column of ``x``."""
        n = len(x) // _OVER500_COL
        spec = np.fft.rfft(x[:n * _OVER500_COL].reshape(n, _OVER500_COL), axis=1)
        return (np.abs(spec[:, _BAND_COLS[self.bw]]) ** 2).sum(1)

    def _lit_behind(self, x, end: int) -> bool:
        """The band behind sample ``end`` of ``x``, where a frame was fitted to
        end, still at that frame's level: the mean of its next four columns past
        ``_FELL_TO`` of the way up from the band's floor to the median of the
        frame's last sixteen."""
        k = min(end // _OVER500_COL, 16)
        cols = self._band_columns(x[end - k * _OVER500_COL:])
        behind = cols[k:k + 4]
        if k < 4 or len(behind) < 4:
            return True
        ranked = self._em_sorted
        floor = ranked[len(ranked) // 10] if ranked else cols.min()
        return behind.mean() - floor > _FELL_TO * (np.median(cols[:k]) - floor)

    def _release_answer_heard(self) -> bool:
        """The peer's poll answering our 17-symbol release has been on the band,
        and quiet behind it for an answer's age. A run lit longer is 1078/63,
        1.39 s and read whole  [see _peer_poll_held]: the band fell 0.11 s
        inside one still 0.12 s from its end (tip3-b2a0.6-1, 89.76 s)."""
        if not self._release_answer_due:
            return False
        quiet = self._band_quiet_s()
        if quiet is None or quiet < _ANSWER_HELD_S:
            return False
        lit = (len(self._em_env) - self._em_lit_at) * _OVER500_COL / MK.FS - quiet
        return lit <= _POLL_LIT_S

    def _release_answer_owed(self) -> bool:
        """The answer to our 17-symbol release may still be on the air: not
        heard, and inside its wait or lit since our unkey. A VARA HF peer answers every
        time, 0.08 s on, with its 0.48 s poll or with 1078/63, which runs past
        the wait; the ask goes behind either."""
        return not self._release_answer_heard() and (
            time.monotonic() < self._ask_not_before
            or self._release_answer_due and self._em_lit_at is not None)

    def _peer_poll_due(self) -> bool:
        """The holder's next 12.06 s poll is imminent or just late."""
        if self._peer_poll_at is None:
            return False
        since = time.monotonic() - self._peer_poll_at
        return _IDLE_POLL_S - _POLL_DUE_S <= since <= _IDLE_POLL_S + _POLL_LATE_S

    def _band_busy(self) -> bool:
        """A BW500 or CHAT ON caller's band lit, or quiet for less than an
        answer's age. A VARA HF CHAT ON caller closed 0.09 s behind the end of the
        answer its poll drew at BW2300 and BW2750."""
        if self.role != "initiator" or not (self.bw == "500" or self.chat):
            return False
        quiet = self._band_quiet_s()
        return quiet is not None and quiet < _ANSWER_HELD_S

    def _wake_at_band_fall(self) -> None:
        """Scan as the peer's burst ends rather than on the half-second grid,
        which named its frames 0.0-0.5 s late: the answer is then keyed at its
        own age  [see _ANSWER_HELD_S]."""
        quiet = self._band_quiet_s()
        if quiet is None or not 0 <= quiet < _LIT_COLS * _OVER500_COL / MK.FS:
            return
        # Twice per fall, as it is seen and at the answer's age. A scan on every
        # block between them was 0.15 of a point of a core on the recorded
        # twenty-over gate (2026-10-21).
        fall = len(self._em_env) - round(quiet * MK.FS / _OVER500_COL)
        aged = quiet >= _ANSWER_HELD_S
        if self._fall_woken in ((fall, aged), (fall, True)):
            return
        self._fall_woken = (fall, aged)
        self._wake_answer_scan(1)
        self._grant_due = min(self._grant_due, len(self._grant_buf) + 1)

    def _answer_early(self) -> int:
        """Samples to wait before answering a BW500 peer frame just named, so the
        answer reaches it where a VARA HF station's would  [see _ANSWER_HELD_S];
        0 to answer now. Only behind a fall the band tracker saw: a frame named
        with the band lit, or never lit, is answered as before."""
        if self.bw != "500" or self.role != "initiator":
            return 0
        quiet = self._band_quiet_s()
        if self._answer_held_from is None:
            self._answer_held_from = self._heard
        waited = (self._heard - self._answer_held_from) / MK.FS
        # A frame named whole has ended even where the band's average still
        # reads lit across its tail; the hold is bounded by its own length.
        age = max(0.0 if quiet is None else quiet, waited)
        if quiet is None or age >= _ANSWER_HELD_S:
            self._answer_held_from = None
            return 0
        return int(np.ceil((_ANSWER_HELD_S - age) * MK.FS))

    def _over_heard(self) -> bool:
        """Something as long as an over was on the air behind our unkey, by
        the band's floor tracked by _track_band.
        AA5AF, 2026-09-27 08:21Z, idled 85.7 s on the CMS with its greeting
        owed and nothing between its idles."""
        env, hist = self._em_env, self._em_hist
        heard = hist[hist > 0.05 * np.median(hist)] if len(hist) else hist
        if len(env) < _DATA_OVER_MIN // _OVER500_COL or len(heard) < _FLOOR_SPAN:
            return False
        floor = np.convolve(heard, np.ones(_FLOOR_SPAN) / _FLOOR_SPAN, "valid").min()
        sm = np.convolve(env, np.ones(_FLOOR_SPAN) / _FLOOR_SPAN, "same")
        on = sm > max(0.15 ** 2 * sm.max(), _OVER500_FLOOR * floor)
        edge = np.diff(on.view(np.int8), prepend=np.int8(0), append=np.int8(0))
        runs = np.flatnonzero(edge < 0) - np.flatnonzero(edge > 0)
        return bool(len(runs)) and runs.max() * _OVER500_COL >= _DATA_OVER_MIN

    def _receive_frame_count(self, level: int) -> int:
        w, k = self._rx_window.W, self._rx_window.K
        if self._peer_may_double() or w is not None and w.level == level and 2 in w.expected:
            return 2
        if k is not None and k.level == level and len(k.frames) == 2:
            return 2
        return 1

    def _companion_samples(self) -> int:
        """Shortest companion on the decoded frame's own record/level grid."""
        level = self._rx_read[0]
        return (_phy.burst_samples(self.bw, level, 2)
                - _phy.burst_samples(self.bw, level))


    def _note_frame_end(self, end: int, samples: int, *, audio_at=None) -> None:
        self._frame_audio_at = self._query_audio_at() if audio_at is None else audio_at
        self._decoded_frame_end = self._frame_audio_at - (samples - end + getattr(self, '_callback_lag', 0)) / MK.FS

    def _answer_unheard(self, query_start: float | None = None) -> bool:
        began = (self._idle_end - _span(self._idle_kind) / MK.FS
                 if query_start is None else query_start)
        span = (_phy.burst_samples(self.bw, self._expect_level)
                if self._link_high_speed and self._expect_level > 4 else _SHORTEST_OVER)
        ended = self._idle_end if query_start is None else began + _span(self._idle_kind) / MK.FS
        if self.bw == '500':
            if not self._link_high_speed or self._expect_level <= 4:
                rec = _RX500.INDEX_RECORDS.get(self._expect_level)
                span = ((rec.lead + rec.ncols) * rec.dw if rec else
                        (_RX500._PREAMBLE + _RX500.NSYM) * _RX500.H)
            level = self._rx_read[0]
            if level <= 4:
                rec = _RX500.INDEX_RECORDS.get(level)
                slot = rec.ncols * rec.dw if rec else _RX500.NSYM * _RX500.H
                span = min(span, slot)
        return ended > self._unkeyed_at and began - self._unkeyed_at < span / MK.FS

    def _reack_answer(self, *, query_start=None) -> bool:
        return self._rx_query(event='R', explicit=False, recognized=True, query_start=query_start)

    def _over_expected(self) -> bool:
        """The over our last answer asked for may still be on the air: the
        window behind our unkey that holds it whole has not passed."""
        return (self._lv_prompt and self.turn != _TURN_OURS
                and time.monotonic() - self._unkeyed_at
                < self._expected_window_samples() / MK.FS)

    def _expected_window_samples(self) -> int:
        # A lower retry can outlast the predicted row; retain its whole burst.
        return max(_EXPECT_WINDOW[self.bw],
                   max(_phy.burst_samples(self.bw, level,
                                          self._receive_frame_count(level))
                       for level in (self._expect_level, *self._read_levels()))
                   + _EXPECT_LEAD + _EXPECT_SLACK)

    def _reack_release(self) -> bool:
        if not self._rx_key_active and self._rx_window.A is not None and self._rx_window.A.kind == 'final':
            return self._rx_query(event='R', explicit=False, recognized=True)
        """The ladder for the release a delivery's last over owes us  [see
        :meth:`_reack`].

        With nothing queued it is the control burst again: the peer's release
        follows our acknowledgement of its last over  [vara_frames,
        SESSION_TURN_RELEASE_RESPONDER]. With a queue it is the turn-request and
        only that, which a VARA HF callee releases to  [see _owes_turn]. An ask the
        channel defers is still owed and nothing is spent on it.
        """
        if self._needs_final_ack_recovery():
            return self._repeat_final_ack()
        if self._txq or self._tx_pending is not None:
            # A VARA HF responder that read the over answers the caller's query
            # with its own 1078/1  [VF.SESSION_ANSWER_QUERIES_SHORT]; the caller's
            # 17-symbol request from us went unread four times (Kestrel pair,
            # 3 dB moderate, 2026-11-10).
            if not (self._ask_answerer_turn(not_before=0.0) if self.role == 'responder'
                    else self._ask_for_turn()):
                return False
            self._reacks += 1
            peer = self.caller if self.role == 'responder' else self.called
            self.io.log(f"no release in {peer}'s cadence — asking for the "
                        f"turn ({self._asked} unanswered)")
            return True
        if self._reacks >= _REACK_MAX:
            return self._reack_spent()
        saved = (self._rx_window.A.original if self._rx_key_active
                 and self._rx_window.A is not None and self._rx_window.A.kind == 'final'
                 else self._over_answer)
        frame = saved[1] if isinstance(saved, tuple) and saved[0] == 'control' else 0
        if not self._tx_control_burst(frame):
            return False
        self._notify_received_over_acknowledged()
        self._peer_run_500, self._peer_paired_500 = 0, False
        self._peer_delivery_open = False
        self._reacks += 1
        self.io.log(f"no release in {self.called}'s cadence — re-keying the "
                    f"11-symbol control burst ({self._reacks}/{_REACK_MAX})")
        return True

    def _reack_spent(self) -> bool:
        """The ladder is out of rungs: say so, stop owing, and put the queue where
        the ordinary cadence can still reach it."""
        owed, spent = self._answer_owed, self._reacks
        self._owe_nothing()
        if owed == _OWED_RELEASE:
            self.io.log(f"{self.called} never released the turn, {spent} attempt(s) "
                        f"spent — {len(self._txq)} block(s) still queued")
            return False
        left = ("" if self._peer_hint is None else
                f" (the peer had said {_delivery_stage(self._peer_hint)})")
        self.io.log(f"over #{self._peer_over} unacknowledged after {spent} "
                    f"attempt(s){left} — {len(self._txq)} block(s) queued")
        if self._txq or self._tx_pending is not None:
            return self._ask_for_turn()
        return False

    def idle_keepalive(self) -> None:
        """Key the idle-cadence burst for the turn we are in  [spec 05 §5.3.3].
        Call on the ~10-12 s idle cadence of spec 05 §5.5.

        With an unacknowledged over, solicit its state within a bounded budget. An
        idle response is evidence the peer is listening, not an acknowledgment
        of the data. Only after the outstanding frame is acknowledged may an
        empty queue release the turn.

        Holding the turn WITH SOMETHING STILL QUEUED but no outstanding over,
        that is the turn-idle frame
        — 12 of them, 13.2 s apart and unchanging, across the two off-air
        sessions — which prompts the peer for the answer that draws the next over.
        Holding it drained and acknowledged, the turn goes back on the air
        [see _release_turn]. A refused release is retried on this cadence too.
        Handed the turn with nothing queued, it is the idle poll  [see _hold_idle];
        the release is keyed once, when our own delivery drains, and never repeated.

        With an answer owed for the peer's last over and no rung keyed into a gap
        of the peer's since the last tick, that is the next rung of the
        re-acknowledgement ladder  [see :meth:`_reack`].

        Otherwise, in the peer's turn with nothing owed, it keys NOTHING. A VARA HF
        caller left alone there keys nothing for 60 s and then disconnects on a
        silence timer  [2026-09-16]; the one prompted burst is the answer to
        the peer's control-burst poll, which is a keepalive-B  [see _took_poll].
        The session read as keepalive-A at
        10.2 s and keepalive-B at 12.3, 24.4 and 36.5 s is the same law seen from
        the other side: that ~12 s spacing is the responder's own poll cadence of
        12.07 s, so those are four answers rather than a cadence of the caller's.

        THE 11-SYMBOL POLL BELONGS HERE AND IT DOES NOT WORK. VARA HF stations
        on 2026-08-30 say a caller with an empty queue keys the
        11-symbol control burst every 12.07 s and its responder answers every one,
        while our keepalives drew no key-up at all across 59 s. Flown
        against a VARA HF station on 2026-09-02 it answers the poll and **does not key
        the over it is
        holding**: the responder's queued reply reached our host in 4 of 4 sessions
        on this cadence and in 1 of 5 on the poll, over the same code and the same
        audio path. Keying a `session-turn-release` by hand at the same instant does not
        draw it either (0 of 1). So what the poll is missing is not the frame, and
        the frame that draws a held over is still open.

        With a request outstanding the cadence carries the request again. No
        recording holds a gateway answering one, so a peer that never does is a
        live possibility rather than a hypothetical: after ``_TURN_MAX_ASK`` the
        queue is left where it is and the turn goes back to the peer, which keeps
        the link up and puts the failure in the log instead of in a silence.

        AND KEEPING THE LINK UP IS NOT FREE. Every branch here keys, so the cadence
        that holds a live link open is also what a station talking to nobody spends
        the channel on: giving the turn back drops into the keepalive branch, which
        had no counter, no deadline and no way out, and on 2026-08-16 it keyed
        twenty-three times into a 40 m channel the operator could hear was empty
        [see ``_MAX_WITHOUT_PROGRESS``].
        ``_MAX_WITHOUT_PROGRESS`` bounds that, and closes the link when it is spent
        rather than leaving the decision to whoever is listening.
        """
        if self.state is not VaraState.CONNECTED:
            return
        if self._close_expired_greeting():
            return
        if self._held_answer is not None:
            self._release_held_answer(0, clock=True)
            return
        if self._pair_pending_500():
            return
        if self._close_owed_at is not None:
            self.disconnect(acquire=True)
            return
        if self._held_final_request_valid():
            self.service_final_request()
            return
        if self.role == "responder":
            self._answerer_tick()
            return
        if self.role != "initiator":
            return
        idle_before = self.idle_keyed
        if self._since_progress >= _MAX_WITHOUT_PROGRESS:
            # The counter spans the run of bursts since the session last moved,
            # never the session, and "nothing this build can read back" read as a
            # verdict on both: it closed a KB3AC-10 link on 2026-08-30 over a log
            # holding fifteen frames named from that gateway. What is measured is
            # that no turnaround in THIS run read as an answer — not that none
            # carried one, and not that none ever did — so the session's own
            # count goes out beside it.
            self._recovery_report('closing')
            self.io.log(f"{self._since_progress} idle checks without protocol "
                        f"progress — closing the stalled link to {self.called}. "
                        "Recognized idle traffic does not advance the exchange; "
                        f"{self.progress} progress event(s) in this session, "
                        f"{len(self._txq)} block(s) still queued")
            self._recording_reason = 'inactivity or recovery budget exhausted'
            self.disconnect()
            return
        receive_retry = self._retry_receive_on_silence()
        if receive_retry is not None:
            # Transmitting recovery consumes the existing no-progress budget;
            # it never resets that budget or credits host payload.
            self._keyed_on_peer_burst = False
            return
        if self._rx_resend is not None:
            snapshot = (self._since_progress, self._expect_level, self.payload_ledger.pending)
            if snapshot != self._recovery_wait_shown:
                self._recovery_wait_shown = snapshot
                self._recovery_report('waiting')
        if self._release_owed:
            keyed = self._release_turn(idle=self._release_idle)
            if keyed and self._txq:
                self._ask_owed = True
        elif self.turn == _TURN_OURS:
            if self._tx_pending is not None:
                before = self._tx_retries
                self._retry_data_over(final_query=True)
                keyed = self._tx_retries > before
            elif self._txq:
                keyed = self._tx_turn_idle()
            elif self._poll_at is None:
                keyed = self._release_turn()
            else:
                self._idle_poll()
                keyed = False
        elif self.turn == _TURN_ASKED and self._close_asked_at is not None:
            # The close's asks are its own  [see disconnect].
            keyed = False
        elif self.turn == _TURN_ASKED and self._poll_at is not None:
            self._idle_poll()
            keyed = False
        elif self.turn == _TURN_ASKED:
            if self._keyed_on_peer_burst:
                # The peer's own cadence is carrying the ask  [see _owes_turn].
                keyed = False
            elif self._peer_over_outstanding():
                # The peer took the turn back with a delivery we continued: the
                # ask waits behind its last over, and an unanswered one draws
                # the ladder rather than another request. Behind a NAK a VARA HF
                # receiver keys nothing until the resend or the sender's query,
                # so that wait spends the silence budget.
                keyed = False
                if self._rx_resend is not None:
                    if not getattr(self.io, 'receiving', False):
                        self._since_progress += 1
                elif not self._over_expected():
                    keyed = self._reack()
            elif self._asked < _TURN_MAX_ASK and self._band_busy():
                # Our clock is not the peer's: at 0.6 RMS of noise these asks
                # went 0.8-1.1 s into the peer's 1.4 s query, which the gate never
                # opened on. The ask goes behind it instead.
                self.io.log(f"turn-request {self._asked}x unanswered — "
                            f"channel activity ({self._unverified_rx_context()}), asking behind it")
                self._ask_owed = True
                keyed = False
            elif self._asked < _TURN_MAX_ASK:
                self.io.log(f"turn-request {self._asked}x unanswered — "
                            "asking again")
                keyed = self._tx_turn_request()
            else:
                self.io.log(f"turn-request unanswered {self._asked}x — giving the "
                            f"turn back, {len(self._txq)} block(s) still queued")
                self.turn = _TURN_PEER
                self._asked = 0
                self._ask_owed = False
                keyed = False
        elif (self._ask_owed and not self._peer_over_outstanding()
              and not self._host_ask_blocked()):
            # Spend the owed ask once: a stuck receive gate must not starve it.
            keyed = False
            if time.monotonic() >= self._ask_not_before and not self._band_busy():
                self._ask_owed = False
                keyed = self._tx_turn_request()
        elif self.bw == "500" and self._expect_500 and not self._answering_poll:
            # The peer's over may be under way where we cannot hear it. A VARA HF
            # record-2 message, noise 0.9, 2026-09-24, began 0.05 s
            # behind our release, and a second release 3.4 s later keyed into it
            # and wiped the half the reader held; at 1.1 a re-ack keyed into its
            # 11 s pair the same way. A poll says no over is under way.
            keyed = False
            if (self._rx_resend is not None and not self._keyed_on_peer_burst
                    and not getattr(self.io, 'receiving', False) and not self._band_busy()):
                self._since_progress += 1
        elif self._answer_owed is not None:
            # The backstop behind the peer's own turnaround  [see _reack]: a peer
            # whose cadence this build cannot name still owes an answer, and a
            # keepalive is not what asks for one. Only when no rung went out in a
            # gap of the peer's since the last tick — a ladder keyed twice per
            # turnaround is two stations transmitting at once.
            keyed = (False if self._keyed_on_peer_burst or self._over_expected()
                     else self._reack())
        else:
            # In the peer's turn a VARA HF caller keys NOTHING on its own clock: with
            # no peer frames it stays silent for ~60 s and then disconnects on a
            # silence timer, not on a cadence of its own [2026-09-16]. The
            # peer's own idles draw their single answer in the gap they open
            # [see _answer_peer_idle], and an owed over draws the ladder above.
            #
            # UNLESS THE PEER ASKED. Its control-burst poll is a prompt, not our
            # clock: a VARA HF responder handed the channel with a reply queued keys
            # that burst every 2.3 s and releases only once one of ours lands in
            # the gap behind one, 5 of 5 on 2026-09-03  [see _took_poll]. The
            # answer and the tick behind it are not charged: a polling peer is
            # alive, and a VARA HF caller waits for it to close  [2026-09-28].
            if self._answering_poll:
                if self._send_burst(VF.SESSION_KEEPALIVE_B):
                    self.idle_keyed += 1
                keyed = False
            elif self._polled:
                self._polled = False
                keyed = False
            else:
                # WHAT THIS TICK SPENDS IS THE PEER'S SILENCE, and that is the
                # peer's whatever this station's transmitter is doing — so it is
                # charged unconditionally. `tx_went_out` cannot be asked here:
                # `_refused` is decided afresh at each key-up and is stale outside
                # a keyed region  [see VaraIO.tx_went_out], so reading it latched a
                # dead rig's refusal and left the budget at zero on a link nothing
                # was answering. The transmissions-not-intentions rule still
                # governs every branch that keys; this one does not key.
                keyed = False
                self._since_progress += 1
        # A budget spends transmissions, not intentions [see originate]: a burst the
        # transport declined put nothing on the air for the peer to answer, so the
        # silence it left is not the peer's.
        if keyed and self.idle_keyed == idle_before:
            self._since_progress += 1
            self.idle_keyed += 1
        self._keyed_on_peer_burst = False

    def _tx_link_setup(self, offer: int = 4, *, measure: bool = True) -> bool:
        """Step 4: TX the link-setup over carrying the caller (MYCALL)  [spec 05
        §5.3 step 4]. True when it went out (or was skipped by policy).

        The caller-ID frame rides the session bandwidth's ordinary wideband burst
        (spec 04 §4.2A), synthesised byte-exact by ``varahf2300_tx`` or
        ``varahf500_tx``. A VARA HF station requires this over to complete the
        connect, and on 2026-08-15 a VARA HF station completed to CONNECTED on
        the BW500 one.

        Once the peer has NAKed a link-setup, each one keyed goes a level below
        the last, down to level 1: the one it left unanswered was keyed above
        where it listens  [see _link_setup_nacked], and never above the
        ``offer`` a repeated connect-response makes. A burst that does not go
        out moves nothing, the level or the greeting expected behind it.
        """
        if self.mfsk_only:
            self.io.log("link-setup SKIPPED (mfsk_only) — a VARA HF station will not complete it")
            return True
        if self.bw not in OF.LINK_SETUP_BW:
            # Keying another bandwidth's frame instead would put its whole
            # occupied width into this channel: the peer cannot decode it either
            # way, and only one of the two splatters across its neighbours.
            self.io.log(f"link-setup SKIPPED at BW{self.bw} — no link-setup "
                        "waveform for this bandwidth; the connect cannot complete")
            return True
        prior = self._setup_level, self._next_500, self._expect_500
        if self._setup_nacked:
            self._setup_level = min(offer, max(1, self._setup_level - 1))
        ask, grade = self._greeting_ask(measure)
        self._link_high_speed = self.high_speed
        lead = None
        if self.high_speed:
            # A high speed capable VARA HF caller grades its ask as well: 06 on the
            # clean recorded links, 05 from KD2WNY and 01 from a BBS gateway on the air.
            # Only a strong path asks the top level.
            if ask >= 4:
                ask = 6
            if self._lead is None:
                self._lead = VB6Rnd(VF.lead_state(self.caller, False, self.bw))
            lead = VB6Rnd(self._lead.state)
        cipher = self._cipher
        if self._cipher_mode and self._cipher_level != self._setup_level:
            cipher, refused = self._cipher_open(self._setup_level)
            if refused:
                self.io.warning(f"call to {self.called}: {refused}")
                self._disconnected("encryption unsupported")
                return False
        self._key(True)
        try:
            sent = self._transmit_audio(OF.link_setup_tx(self.caller, bw=self.bw, level=self._setup_level,
                                        ask=ask, grade=grade, high_speed=self.high_speed,
                                        lead=lead, compression=self.session_compression,
                                        encryption=self._cipher_mode), packet_kind="link-setup", level=self._setup_level, modulation="index modulation")
        finally:
            self._key(False)
        if sent and lead is not None:
            self._lead = lead
        if sent:
            self._setup_ask = ask
            self._cipher, self._cipher_level = cipher, self._setup_level
        else:
            self._setup_level, self._next_500, self._expect_500 = prior
        self.io.log(f"tx link-setup caller={self.caller} level={self._setup_level} "
                    f"asking level {ask}"
                    + (" (high speed capable by our flag; the callee's first over confirms it)"
                       if self.high_speed else "") if sent
                    else "link-setup was not transmitted")
        return sent

    def _greeting_ask(self, measure: bool = True) -> tuple[int, int]:
        """The level our link-setup asks the called station's greeting at, and
        the field's grade bits, from how well its connect-response reached us.

        We asked for level 4 whatever we heard, and the gateways sent it: AA5AF
        and K5FIT keyed level-4 greetings we could not read on 2026-09-24. A
        VARA HF caller asks by what it heard  [vara_frames.link_setup_frame]; on
        clean links its asks fell at 11.9, 11.3-9.4, 9.1 and 8.8 on the measure
        below, which reads 8-23 off the air. The called station's own offer is
        the same path heard the other way, and the lower of the two is asked.
        """
        if measure or self._heard_db is None:
            seg = self._rx_recent[-int(1.15 * MK.FS):-int(0.05 * MK.FS)]
            self._heard_db = (None if len(seg) < MK.NFFT * 4 else
                              _tone_db(self._cached_power(seg, self._band, self._grid)))
        heard = self._heard_db
        if heard is None:
            return 4, 0x80
        level = next((lv for lv, floor in _ASK_FLOORS if heard >= floor), 1)
        ask = min(level, self._setup_level)
        grade = 0x80 if heard >= _ASK_FLOORS[0][1] else 0x40 if ask > 1 else 0x00
        self._next_500 = ask
        self.io.log(f"{self.called}'s answer reached us at {heard:.1f} on the "
                    f"tone measure — asking its greeting at level {ask}")
        return ask, grade

    def _rx_link_setup(self, samples) -> bool:
        """Step 4 (responder): decode the initiator's link-setup over to learn the
        caller, then complete the connect  [spec 05 §5.3.2, §5.3 step 5].

        :func:`vara_ofdm.link_setup_rx` reads each bandwidth's own base-level
        burst: rec3 at BW2300, its 20-bin twin at BW2750, level 4 at BW500. A
        bandwidth with no decoder leaves the responder CONNECTING rather than
        acking a caller it could not identify."""
        if self.bw not in OF.LINK_SETUP_BW:
            self.io.log(f"rx wideband burst at BW{self.bw}: no link-setup decoder "
                        "for this bandwidth — waiting")
            return False
        x = np.asarray(samples, dtype=np.float64)
        tuned = _phy._retune(x, self.bw, self._peer_hz)
        frame = OF.link_setup_read(tuned, bw=self.bw, quality_samples=x,
                                  on_quality=self._report_snr)
        if frame is None:
            self.io.log("rx wideband burst but no link-setup decoded — waiting")
            return False
        return self._take_link_setup(frame)

    def _stream_link_setup_500(self) -> None:
        """Step 4 on the receive stream: the link-setup is BW500's base-level
        burst, and the locator the data phase reads overs with places and decodes
        it where the energy gate sees nothing. KD2WNY's on 40 m, 2026-10-23
        11:13Z, stood −2.3 dB over the band in 1150–1850 Hz: the gate never
        opened, the burst reached no reader, and the connect died at
        CANCELPENDING twice. Fed the same audio the locator reads it CRC-clean
        0.09 s behind its last column."""
        while self._base_ready:
            over = self._base_ready.pop(0)
            if over.generation != self._front_generation:
                continue
            frame = next((f for f in over.frames if f.crc_ok), None)
            if frame is None:
                self.io.log("rx wideband burst on the receive stream but no "
                            "link-setup decoded — waiting")
                continue
            raw = self._front_raw
            delay = _shift500.DELAY if self._base_shift.hz else 0
            x = raw.raw[max(0, over.candidate.start - delay - raw.origin):
                        max(0, over.end - delay - raw.origin)]
            sn = _RX500.quality(x) if len(x) else None
            if sn is not None:
                self._report_snr(sn)
            if self._take_link_setup(bytes(frame.frame_bytes)):
                return

    def _take_link_setup(self, frame: bytes) -> bool:
        """Complete the connect on a decoded link-setup frame  [spec 05 §5.3.2,
        §5.3 step 5]. A clean frame that is not a link-setup is waited out."""
        if not VF.is_link_setup(frame):
            self.io.log("rx a clean frame that is not a link-setup — waiting")
            return False
        self.caller = caller = VF.caller_from_link_setup(frame)
        marked, ask = VF.link_setup_marks(frame)
        mode = VF.link_setup_encryption(frame)
        if mode == CIPHER.UNDEFINED:
            self.io.warning(CIPHER.undefined(mode, caller))
            self._disconnected("encrypted link declined")
            return False
        if mode and CIPHER.provider() is not None and mode not in self._answered_cipher_modes:
            self.io.warning(CIPHER.declined(mode, caller))
            self._disconnected("encrypted link declined")
            return False
        self._start_compression(VF.link_setup_compression(frame))
        try:
            setup_level = VF.link_setup_level(frame, self.bw)
        except ValueError:
            setup_level = None
        if mode and setup_level is None:
            refused = (f"{CIPHER.kind(mode)} link-setup of {len(frame)} bytes matches no "
                       "link-setup form; the payload cipher is not opened")
        else:
            refused = self._open_cipher(mode, setup_level)
        if refused:
            self.io.warning(f"link request from {caller}: {refused}")
            self._disconnected("encryption unsupported")
            return False
        # The caller's marks say which level space it keys and reads; our flag
        # only says whether we may join it.
        self._link_high_speed = self.high_speed and marked
        if self._link_high_speed:
            self._lead = VB6Rnd(VF.lead_state(caller, True, self.bw))
        self.io.log(f"rx link-setup — caller is {caller} "
                    f"({'high speed capable' if marked else 'speed limited'}, ask {ask})"
                    + (" — the link runs levels 1-4" if self.high_speed and not marked
                       else ""))
        self._setup_ask = ask
        if self.bw == "500" and not self._link_high_speed and 1 <= ask < 4:
            # The ask is the caller's reading of our connect-response, the weak
            # direction's measure: a VARA HF caller that asked 3, 2 or 1 drew its
            # greeting at that level  [VF.link_setup_frame].
            self._rec500 = _phy.level_key(self.bw, ask)
            self._tx_requested = ask
            self.io.log(f"the caller's link-setup asks our first over at level {ask}")
        # The link is up when the ack is on the air, and not before. An ack the
        # transport declined leaves the initiator re-sending its link-setup, and
        # this is the state that answers those repeats — from CONNECTED a repeat
        # arrives as a data-phase burst and is refused for being a link-setup, so
        # a connect both ends want cannot recover from either.
        self._setup_answer_for = None
        if not self._tx_connected_ack():             # step 5
            return False
        self.peer_high_speed = marked
        self.state = VaraState.CONNECTED
        self._setup_grant_pending = True
        # The caller's confirmation grants the initial answering turn at
        # every HF bandwidth. CONNECTED-time host writes must wait for it.
        self._awaiting_caller_confirm = not self._chat_profile
        self._initial_answer_turn = False
        self._released_form = None
        self._progressed()
        self._acked_at = (self.progress, time.monotonic())
        self._ack_turn_ask_at = self._acked_at[1] + (
            _CHAT_ACK_REPEAT_S - _POLL_MIN / MK.FS if self._chat_ack_repeats()
            else _ACK_UNHEARD_ASK_FIRST_S)
        self._ack_turn_asked = False
        self._chat_opening = self.progress if self._chat_profile else None
        # VE6DNL 2026-10-24, BW500 CHAT: a full called-keyed
        # 60/683 after setup draws caller-keyed 1078/63 (32/32, three replies),
        # even with a greeting queued. a BBS gateway on 2026-10-25 queries high-speed-flagged.
        # Wide and non-CHAT extrapolate: session frames share one lattice;
        # only the alphabet changes [VF.for_bw]. No VARA HF wide or non-CHAT
        # caller has been recorded querying after setup. Xara keys
        # this query at every bandwidth after a missed ack and reads 1078/63
        # as link proof.
        self._setup_answer_for = (self.caller, self.called, self.progress)
        if self._chat_profile and self._link_high_speed:
            # No confirm follows under CHAT; the link-setup's ask is the start.
            self._start_at(ask, "link-setup")
        self._record_connected()
        self.io.connected(self.caller, self.called, self.bw)
        return True

    def _ack_unheard(self) -> bool:
        """Our connected-ack is the last thing on this link: the caller has not
        been heard behind it and nothing has moved."""
        return (self.role == 'responder' and self.state == VaraState.CONNECTED
                and self._acked_at is not None and self._acked_at[0] == self.progress)

    def _chat_ack_repeats(self) -> bool:
        """Our BW500 CHAT connected-ack is still unanswered, and is keyed again
        on a VARA HF answerer's cadence until it is  [_CHAT_ACK_REPEAT_S]. The caller read
        our ack and answered it with its f20, which faded (Kestrel pair, 3 dB
        moderate, 2026-11-10): keyed once, the link waited out our 30 s bound."""
        return self.bw == '500' and self._chat_profile and self._ack_unheard()

    def _repeated_link_setup(self, frame: bytes) -> bool:
        """The caller re-keying its link-setup behind our ack, which it did not
        hear. BW500 re-acks (7105 kHz, 2026-10-28, three calls of four);
        VARA HF wide ignores repeats (2026-09-16 setups, K0SI/AJ4GU)."""
        if not (VF.is_link_setup(frame) and self._ack_unheard()
                and VF.caller_from_link_setup(frame) == self.caller):
            return False
        if self.bw in ('2300', '2750'):
            self.io.log(f"rx repeated link-setup from {self.caller} — not re-acked")
            return True
        self.io.log(f"rx repeated link-setup from {self.caller} — our connected-ack "
                    "was not heard; resending it")
        if self._tx_connected_ack():
            self._acked_at = (self.progress, time.monotonic())
            self._ack_turn_ask_at = self._acked_at[1] + _CHAT_ACK_REPEAT_S - _POLL_MIN / MK.FS
        return True

    # ---- host-driven entry points ---------------------------------------
    def originate(self, called: str, caller: str | None = None,
                  retry: bool = False) -> bool:
        """Host ``CONNECT``: begin an outbound session to ``called`` (gateway).
        True when the connect-request reached the transmitter.

        ``retry`` is a re-key of a request already made, which under
        ``cr_retry_form="rekey32"`` goes out in the shorter form a VARA HF caller uses
        [VF.connect_request_retry].

        The caller drives the CR train, so the caller owns its budget — and a
        budget spends transmissions, not intentions: a request the transport
        declined put nothing where the gateway could answer it and must not cost
        one of the attempts. What it does cost is the interval, exactly as a sent
        one does; a rig refusing every key-up is re-keyed on the cadence rather
        than as fast as the loop comes round.

        The step still advances, because the state that says *waiting for a
        connect-response* is what the caller's resend fires on: a refusal that
        left it behind would end the attempt on its first silent burst.

        AND NOTHING FROM A PREVIOUS CONTACT COMES WITH US. Everything below
        describes a link — whose turn it is, what we last delivered, which half of
        the keepalive alternation is owed, where in the over stream we are — and a
        call being placed has no link to describe. Left standing, the last body
        delivered to the host suppresses an identical first over from the next
        session, which is exactly what a Winlink gateway sends when you call it
        twice: the same SID greeting, dropped as a repeat, and the exchange dies
        before it starts. The turn is the same defect with the channel at stake —
        a session inherits `ours`, keys turn-idle at a gateway that is mid-greeting
        and answers its overs as intrusions.
        [The queue is NOT one of these: bytes the host wrote before the link came
        up are the caller's, and `_connected` transmits them. Neither is
        `_cr_restarts`, which is this attempt's own ladder.]
        """
        if refusal := self._uncovered_base("TX setup"):
            self.io.log(refusal)
            return False
        self.role = "initiator"
        self._chat_profile = False
        self.peer_high_speed = None
        self.called = called.upper()
        self.caller = (caller or (self.mycalls[0] if self.mycalls else "")).upper()
        self._setup_level = 4
        if not (retry and self._compression_negotiated):
            self._cipher_mode = 0
            provider = None if self.mfsk_only else CIPHER.provider()
            try:
                mode = (provider.offered_mode(self._cipher_link(self._setup_level))
                        if provider is not None else 0)
                refused = self._open_cipher(mode, self._setup_level)
            except Exception as exc:
                refused = f"the payload cipher failed to offer a mode: {exc!r}"
            if refused:
                self.io.warning(f"call to {self.called}: {refused}")
                self._disconnected("encryption unsupported")
                return False
            self._start_compression(COMP.caller_mode(
                self.compression, self.high_speed and not self.mfsk_only))
        self.state = VaraState.CONNECTING
        self._linksetup_tx = 0
        self._setup_nacked = False
        self._peer_shift = 0
        self._peer_offset = None
        self._peer_offset_said = 0.0
        self._burst_match_said = False
        self._soft_pairs_said = False
        self._keyed_bodies.clear()
        self._over = 0
        self._query_retry_phase = 0
        self._delivery_keyed = 0
        self._peer_received_phase = self._peer_answered = None
        self._peer_fresh = False
        self._peer_query_phase = None
        self._full_keyed = 0
        self._singles = 0
        self._rec500 = _phy.base_level(self.bw)
        self._close_low = 4
        self._link_high_speed = False
        self._lead = None
        self._tx_requested, self._tx_resend, self._rx_resend = None, None, None
        self._reset_resend_models()
        self._delivery_read = False
        self._expect_500 = 0
        self._next_500 = 4
        self._tx_pair = None
        self._tx_recovery_levels.clear()
        self._tx_recovering = False
        self._tx_pending = None
        self._tx_retries = 0
        self._reset_final_ack_recovery()
        self._pending_answer_at = None
        self._over_keyed_at = None
        self._intermediate_query_attempted = False
        self._intermediate_query_attempts = 0
        self._intermediate_query_for = None
        self._intermediate_query_at = 0.0
        self._intermediate_query_samples = 0
        self._release_owed = False
        self._owe_nothing()
        self._peer_hint = None
        self._peer_over_state = None
        self._peer_over = 0
        self._traffic_granted = None
        self._peer_delivery_open = False
        self._held_answer = None
        self._owed_block = False
        self.turn = _TURN_PEER
        self._perform_rx_actions(self._receive_window_event('T', new_session=True))
        self._handed_over = False
        self._initial_answer_turn = False
        self._asked = 0
        self._into_our_turn = 0
        self._progressed()
        self.answer_retry = False
        kind = (VF.connect_request_retry(self.bw)
                if retry and self.cr_retry_form == "rekey32"
                else VF.connect_request(self.bw))
        sent = self._send_burst(kind)                    # step 1, keyed to CALLED
        self.step = _I_CR_SENT
        return sent

    def resend_link_setup(self) -> bool:
        """Key step 4 again on a driver's clock. True when it went out.

        The handshake's own resend answers a REPEATED connect-response; a gateway
        that heard nothing repeats nothing, and that silence is what a clock is for.
        Same ``max_link_setups`` budget, charged only by a burst that went out,
        and the ack window reopens with it as it does on that path.
        """
        if self._linksetup_tx >= self.max_link_setups:
            return False
        # The answer measured is the connect-response's: on this clock the
        # recent audio is whatever followed the setup, the peer's polls among it
        # (W0TRM, 2026-11-08: 15.9 at its response, 6.9 off its polls).
        sent = self._tx_link_setup(measure=False)
        if sent:
            self._linksetup_tx += 1
            self._reset_stream()
            self._ack_from = self._heard
        return sent

    def link_setup_unanswered(self) -> bool:
        """The link-setups drew no connected-ack: go back to the connect-request
        exchange, step 4's budget fresh. False when the ladder is spent
        [see ``_CONNECT_MAX_RESTARTS``] and the attempt is over.

        The CR itself is the driver's cadence to key, which is where requests that
        reach the air are counted.
        """
        if self.role != "initiator" or self.step != _I_LINKSETUP_SENT:
            return False
        if self._cr_restarts >= _CONNECT_MAX_RESTARTS:
            self.io.log(f"no connected-ack for {self._linksetup_tx} link-setup(s) "
                        f"after {self._cr_restarts} restart(s) — the attempt is over")
            return False
        self._cr_restarts += 1
        self.io.log(f"no connected-ack for {self._linksetup_tx} link-setup(s) — back "
                    f"to the connect-request exchange (restart {self._cr_restarts} "
                    f"of {_CONNECT_MAX_RESTARTS})")
        self._linksetup_tx = 0
        self._setup_level = 4
        self._setup_nacked = False
        self.step = _I_CR_SENT
        return True

    def listen(self, on: bool = True) -> None:
        """Host ``LISTEN ON/OFF``: arm/disarm the responder.

        Re-arming is also the way out of a close whose final burst was lost:
        a responder that acked a disconnect-request and heard nothing more is
        DISCONNECTING forever on its own, because nothing it may key ends the
        wait."""
        if on and self.state in (VaraState.DISCONNECTED,
                                 VaraState.DISCONNECTING):
            self._awaiting_caller_confirm = False
            self._initial_answer_turn = False
            self._acked_at = self._chat_opening = None
            self._compression_negotiated = False
            self._rx_compression = COMP.ReceiveCompression()
            self._cipher_mode, self._cipher = 0, None
            self.peer_high_speed = None
            self.role = None
            self._stream_owns_connect_request = False
            if self._listened_at:
                self.bw, self.tx_level, self._tx_level = self._listened_at
                self._listened_at = None
                self._rec500 = _phy.base_level(self.bw)
            self._reset_connect_request_search()
            contact_ended(self, 'listen reset')
            self.state = VaraState.LISTENING
        elif not on and self.state == VaraState.LISTENING:
            self._disconnected()

    def disconnect(self, acquire: bool = False) -> None:
        """Host ``DISCONNECT``: key the close  [spec 05 §5.6].

        **One burst, and nothing answers it.** A VARA HF station keys the 32-symbol
        `session-disconnect-request` once, immediately ahead of its own CW ident,
        and the only thing that follows is the peer's ident
        [vara_frames, SESSION_DISCONNECT_REQ]. A run of 2026-09-02
        confirms it from the other side: after our close its host reports
        DISCONNECTED on its own inactivity timer and its PTT ledger holds no
        key-up at all, through four more closes of ours. So the acknowledgement
        this used to wait for — and the `session-disconnect-final` it answered
        with — is a reading off an early recording and not a frame any peer sends,
        and waiting for it ended every session `NOT DISCONNECTED`.

        The close is therefore complete when the burst reaches the air. A burst
        the transport declined puts nothing on the band, so the session stays
        DISCONNECTING and calling this again re-keys it — the driver's retry.
        The answering station uses the independently observed responder close
        descriptor. Both roles retire only after their own burst was transmitted.
        """
        if (self.role not in ("initiator", "responder")
                or self.state not in (VaraState.CONNECTED,
                                      VaraState.DISCONNECTING)):
            return
        if (acquire and self.state == VaraState.CONNECTED and self._peer_quit_at is not None
                and time.monotonic() - self._peer_quit_at < _QUIT_CLOSE_WAIT_S):
            # A stock station that read the peer's quit keys only its answer
            # and waits for the quitter's close; ours collided with it on air
            # (KD7UHR, N5TW, September).
            return
        if (acquire and (self.bw == "500" or self.chat) and self.state == VaraState.CONNECTED
                and (self._host_ask_blocked() or self._close_owed_at is not None
                     and time.monotonic() - self._close_owed_at >= _CLOSE_WAIT_S)):
            self._ask_to_close()
            return
        # A CHAT ON caller holding the turn empty asks for it all the same, with
        # frame 0 as it asks for data, and closes in the grant: f13 at BW500
        # (P0 item7 caller-disc 48.77), the drained frame at BW2300 and BW2750
        # (2026-10-22).
        self._answer_query_for = None
        holding = (self.role == "initiator" and self.chat and self.turn == _TURN_OURS
                   and self._tx_pending is None and self._close_asked_at is None)
        asking = (acquire and (self.bw == "500" or self.chat) and self.state == VaraState.CONNECTED
                  and (self.turn != _TURN_OURS or holding))
        if (asking and self._close_answer_by is not None
                and time.monotonic() < self._close_answer_by):
            # The last ask is owed its answer as the others were: closed at once,
            # the holder's grant keyed across our close (Kestrel pair, 2026-11-10).
            return
        if asking and self._close_asks < _TURN_MAX_ASK:
            # A VARA HF station closes in its own turn: it asks, the peer grants,
            # and the close goes there (VARA HF pairs, caller and called closes). The caller and an answerer behind its 11-symbol
            # forms ask with control frame 0; behind its 17-symbol release the
            # answerer asks with its 1079 short request.
            if holding and self._band_busy() and (self._close_owed_at is None or time.monotonic()
                                                  - self._close_owed_at < _CLOSE_WAIT_S):
                # Across the answer to our own poll the ask goes unheard: it
                # waits for the band as the close does, keyed from the stream.
                if self._close_owed_at is None:
                    self._close_owed_at = time.monotonic()
                    self.io.log(f"channel activity ({self._unverified_rx_context()}) — "
                                "asking to close behind it")
                return
            if (self.role == "initiator" and self.turn == _TURN_PEER
                    and self._close_asked_at is None and self._peer_poll_due()):
                # The holder's poll is about to key: the ask goes into its
                # turnaround, where the holder listens  [see _took_poll].
                if self._close_owed_at is None:
                    self._close_owed_at = time.monotonic()
                    self.io.log(f"{self.called}'s poll is due — asking to close "
                                "in its turnaround")
                return
            if not (getattr(self.io, "receiving", False) or self._close_asked_at is not None
                    and time.monotonic() - self._close_asked_at < _CLOSE_ASK_REPEAT_S):
                self._ask_to_close()
            return
        self.state = VaraState.DISCONNECTING
        if self._band_busy() and (self._close_owed_at is None or time.monotonic()
                                  - self._close_owed_at < _CLOSE_WAIT_S):
            # A close keyed 0.84 s into the peer's 1.4 s query went unheard and the
            # link died unclosed (bn2-b2a0.6-1, PAT-NOISE-6): it waits for the
            # band like any ask of ours, keyed from the stream.
            if self._close_owed_at is None:
                self._close_owed_at = time.monotonic()
                self.io.log(f"channel activity ({self._unverified_rx_context()}) — "
                            "closing behind it")
            return
        self._close_owed_at = None
        # The burst no longer says it: what goes out is the release, and the log
        # is where a close is legible now.
        self.io.log(f"disconnecting from {self.called}")
        kind = (VF.SESSION_DISCONNECT_REQ if self.role == "initiator"
                else VF.SESSION_DISCONNECT_REQ_RESPONDER)
        if self._send_burst(kind):
            self._disconnected()
            self.io.log(f"close keyed to {self.called} — session closed")

    # ---- RX ---------------------------------------------------------------
    def _expected_kind(self) -> VF.BurstKind | None:
        """The MFSK handshake burst we are waiting for in the current state.

        The connected-ack (step 5) is deliberately absent: it is not a member of
        this family and on_rx_audio recognises it separately  [spec 04 §4.2C]. A
        gateway that did not hear our link-setup repeats its connect-response,
        which is why that burst stays expected after we have sent one.
        """
        if self.state == VaraState.LISTENING:
            return VF.connect_request(self.bw)
        if self.role == "initiator" and self.step in (_I_CR_SENT, _I_LINKSETUP_SENT):
            return VF.connect_response(self.bw)
        return None

    def _ack_evidence(self, samples) -> bool:
        """True when this audio holds the responder's connected-ack  [spec 04 §4.2C].

        The ack names nobody. It is 11 two-tone symbols whose first four are a
        fixed preamble and whose last seven carry session state, so unlike every
        other burst in the handshake it cannot be checked against the callsign we
        dialled — there is nothing in it that depends on one. What can be checked
        is the preamble: eight carriers, identical in every capture held, at
        BW500, BW2300 and BW2750, from two live gateways and from other recordings.

        The evidence that it is *our* ack and not somebody else's is therefore
        positional, not cryptographic: we sent a link-setup naming ourselves, and
        this arrived in the turnaround window that answers it. That is weaker than
        the 15-tone callsign match that confirms step 2, and it is what the
        waveform offers.

        This is the segmented-burst route, kept for transports that only bracket.
        A rejection here says nothing about whether the gateway answered: over a
        real audio path the ack is found by :meth:`on_rx_stream`, which reads audio
        no energy gate brackets.
        """
        wide = _ack_plateau(samples, self._peer_shift, band=self._band,
                            bin_offset=self._grid)
        if wide < _ACK_PLATEAU and self._ack_whole_500(samples):
            self.io.log("connected-ack reads whole and not by its preamble — "
                        f"{self.called}'s opening symbols are not reaching us")
            return True
        if wide < _ACK_PLATEAU:
            self.io.log(f"bracketed burst is not the connected-ack: preamble holds "
                        f"for {wide} alignments (need {_ACK_PLATEAU})")
            return False
        return True

    def _soft_connected_ack(self) -> int | None:
        """The BW500 connected-ack in the ack window's audio on its weaker
        carriers  [see _soft_pairs]: the responder's control burst keyed to our
        call — frame 1 from a VARA HF CHAT ON answerer (2026-10-23), frame 0 from KB0WZI  [see _ack_whole_500] — whole
        in what the stream has held since our link-setup. Its frame, or None."""
        if self.bw != "500" or len(self._st_raw) < _POLL_MIN:
            return None
        power = _band_power(self._st_raw, self._band)
        for frame in (1, 0):
            at = self._soft_read(power, VF.control_bursts(self.caller, self.bw, frame)[1])
            if at is not None and 0 <= at and at + _POLL_MIN <= len(self._st_raw):
                return frame
        return None

    def _short_connected_ack(self) -> bool:
        """VARA's 17-symbol connected-ack to a greeting ask below level 4, whole
        in the ack window's audio  [vara_frames, SESSION_CONNECTED_ACK_SHORT]."""
        kind = VF.SESSION_CONNECTED_ACK_SHORT
        if self.bw != "500" or len(self._st_raw) < _span(kind):
            return False
        tones = np.asarray(self._burst_tones(self.caller, kind), dtype=np.int32)
        heard, at = _payload_fit(self._st_raw, kind, tones, band=self._band)
        return (0 <= at and at + _span(kind) <= len(self._st_raw)
                and _read_whole(heard, tones))

    def _ack_whole_500(self, samples) -> bool:
        """The BW500 connected-ack scored whole, the peer's control burst keyed
        to our call  [see _peer_burst_match].

        KB0WZI acked a level-1 link-setup on 2026-09-24 with its opening four
        symbols at 1.08 and the whole frame at 2.24, and the preamble test
        refused it twice. One bracket
        shorter than an over, in the step that answers our own link-setup, held
        to :data:`_ACK_WHOLE_500`.
        """
        x = np.asarray(samples, dtype=np.float64)
        if self.bw != "500" or len(x) >= _DATA_OVER_MIN:
            return False
        theirs = VF.control_bursts(self.caller, self.bw)[1]
        return _burst_match(x, theirs, self._band, self._peer_shift,
                            self._grid) >= _ACK_WHOLE_500

    def _response_by_payload(self, samples) -> list[int] | None:
        """The gateway's connect-response found by what it says, or None.

        A gateway that hears no link-setup answers again, and the second answer is
        the one an attempt most needs: the first has already been lost or the
        gateway would not be repeating itself. Off air on 2026-07-26 KB9MMT
        answered twice, and its repeat began 138 ms before our own eighth
        connect-request ended — so all eight of its preamble symbols, and the first
        of its payload, lay under our own transmission and the receiver mute that
        follows it. :func:`vara_mfsk.lock_preamble` has nothing to lock onto and
        returns None, and a burst whose fifteen payload tones are all intact is
        thrown away as silence.

        The preamble is not the only thing about the burst that is known in
        advance. Every payload tone is fixed by the callsign we dialled, so the
        response can be located by the payload instead, scoring every virtual burst
        start including the negative ones. Returns the tones read at the best alignment — the preamble
        positions included, whatever they turned out to be — so the state machine
        judges this burst by exactly the recogniser it judges a preamble-locked one
        by, with no evidence invented on the way.

        Strictly a fallback, and reached only once the lock has already failed, so
        every millisecond it costs is added to the turnaround: 71 ms on a 6 s
        bracket, against 67 ms for the failed lock ahead of it. A preamble that does
        lock is better evidence anyway — eight fixed tones and one alignment, where
        this has fifteen tones and ten thousand alignments to choose the best of.
        """
        for level in (4, 3, 2, 1):
            kind = VF.connect_response(self.bw, level)
            npre = len(kind.preamble)
            tones = np.asarray(self._burst_tones(self.called, kind), dtype=np.int32)
            heard = _payload_alignment(np.asarray(samples, dtype=np.float64), kind,
                                       tones, band=self._band)
            c = int((heard[npre:] >= 0).sum())
            m = int((heard[npre:] == tones[npre:]).sum())
            if _answers(m, c):
                self.io.log(f"rx connect-response for {self.called} located by payload "
                            f"({m}/{c} tones, level {level}) — its preamble did not lock")
                return [int(t) for t in heard]
        return None

    def _accept_connect_response(self, level: int) -> None:
        """Answer a callsign-validated offer at its requested setup speed, or
        after a link-setup NAK a level below the last link-setup keyed."""
        if self.role != "initiator" or self.step not in (_I_CR_SENT, _I_LINKSETUP_SENT):
            return
        if self._linksetup_tx >= self.max_link_setups:
            self.io.log(f"rx repeated connect-response — link-setup already sent "
                        f"{self._linksetup_tx}x, not repeating")
            self._reset_stream()
            return
        if not self._setup_nacked:
            self._setup_level = level
        self.answer_retry = False
        self.io.log(f"rx connect-response confirmed for {self.called}, level {level}"
                    + (" (repeat — resending link-setup)"
                       if self.step == _I_LINKSETUP_SENT else ""))
        if self._tx_link_setup(level):
            self._linksetup_tx += 1
        elif self.state == VaraState.DISCONNECTED:
            return
        self._ack_from = self._heard
        self.step = _I_LINKSETUP_SENT
        self._reset_stream()

    def _peer_answer(self, track: np.ndarray, clear: np.ndarray, live: np.ndarray,
                     lat: int, resid: np.ndarray | None = None,
                     include_base: bool = False) -> bool:
        """Recognize lower-speed connect offers by the called station's payload.

        A VARA HF caller accepts these responses and sends its caller-ID frame
        at the selected speed. A damaged request can provoke a lower-speed offer;
        that observation never established the previous rejection interpretation.

        Every alignment whose payload has ended is read, as the level-4 fit reads
        every one whose frame has. Sizing these rows by the whole response left a
        lower offer waiting eight symbols past its own end for the next scan: the
        four on record, K0SI's level 1 of 2026-09-23 and KC9GHZ's level 3 at
        BW2750 and BW500 on 09-20, were answered 0.60-0.67 s after they ended
        against 0.00-0.20 for level 4, and none of those link-setups drew a reply.
        """
        if not self.called or self.role != "initiator" or self.step not in (
                _I_CR_SENT, _I_LINKSETUP_SENT):
            return False
        kind = VF.connect_response(self.bw)
        n = len(track) - int(_PAY_OFF[-1])
        if n <= 0:
            return False
        idx = np.arange(n)[:, None] + _PAY_OFF
        heard = track[idx][:, :, 0]
        comparable = live[idx] & (clear[idx][:, :, 0] >= _CLEAR_DB)
        c = comparable.sum(1)
        top = (kind.preadv - 1) // VF.lattice_step(kind)
        positions = _ANSWER_LATTICE_BY_BW.get(self.bw, ()) + ((top,) if include_base else ())
        for position in positions:
            level = 4 + position - top
            if level not in (1, 2, 3, 4):
                continue
            want = np.asarray(VF.payload_bins(self.called,
                              VF.connect_response(self.bw, level)), dtype=np.int32)
            for shift in _RESP_SHIFTS:
                m = ((heard == want + shift) & comparable).sum(1)
                rows = np.flatnonzero(_answers(m, c))
                if not len(rows):
                    continue
                r = int(rows[np.lexsort((c[rows] - m[rows], -m[rows]))[0]])
                at = (lat + r) * _ACK_GRID / MK.FS
                self.answers.append(PeerAnswer(
                    at, position, shift, int(m[r]), int(c[r]),
                    tuple(int(t) - shift if lv else -1
                          for t, lv in zip(heard[r], comparable[r]))))
                self._peer_shift = shift
                if resid is not None:
                    took = comparable[r] & (heard[r] == want + shift)
                    self._note_peer_offset(resid, idx[r][took], shift)
                off = f", {MK.carrier_to_hz(shift):+.0f} Hz off frequency" if shift else ""
                self.io.log(f"rx {self.called} BW{self.bw} connect-response "
                            f"at lattice frame {position}: level {level} "
                            f"({int(m[r])}/{int(c[r])} tones{off})")
                self._accept_connect_response(level)
                return True
        return False

    def _unattributed_answer(self, heard: np.ndarray, comparable: np.ndarray,
                             kind: VF.BurstKind) -> None:
        """Record a connect-response that answered nobody we can name, if this
        pass holds one. Reports; never advances anything.

        THE TWO ROUTES THAT ACCEPT AN ANSWER ARE BOTH KEYED TO THE CALLSIGN WE
        DIALLED. :meth:`on_rx_stream` and :meth:`_response_by_payload` regenerate
        the fifteen payload tones for ``self.called`` and look for them, so a burst
        that is unmistakably a connect-response and is addressed to somebody else
        reaches neither, and the attempt reports silence. "No connect-response"
        then covers three different things — nobody transmitted, the gateway
        transmitted and we could not read it, and somebody transmitted a
        well-formed answer we cannot attribute — and an operator in a live slot has
        no way to tell them apart. On 2026-08-26 the third happened on both
        KB3AC-10 arms and was found by ear.

        So the burst is read by its own structure instead. Two things about a
        connect-response are fixed for every station on the band:

          * the eight-tone preamble, which takes seven distinct values out of the
            seventy carriers the tone track can return, so no steady tone and no
            drift holds it  [see :data:`_UNATTR_MIN_PRE` for the population];
          * the payload is the output of ONE generator whose only free parameter
            is the callsign's own start state, so :func:`vara_frames.payload_states`
            asks whether ANY station's connect-response carries these tones —
            the whole callsign space at once, rather than the few hundred a panel
            holds.

        That second half is the rejection this route stands on, and it is what
        keeps a sighting from being minted out of noise the way ten symbols of a
        steady tone once minted an ARDOP frame type. A payload symbol draws from
        35 of the alphabet's 70 carriers, so the eight comparable tones
        :data:`_RESP_MIN_HEARD` asks for are one of 35**8 sequences against 2**24
        states: an arbitrary eight land on a state 7e-6 of the time, and a burst
        that reaches a state has 14 or 15 tones behind it in practice.

        Measured with a callsign dialled that is on none of them — so that every
        genuine answer falls through to this route instead of being taken ahead of
        it — over the 16 real off-air gateway recordings and the two KB3AC-10 arms,
        3030 s and 22,595,490 alignment-shifts: it fires three times. NS0A's own
        connect-response, which a station that had dialled NS0A would never see
        here, and the two KB3AC-10 bursts. Over the negative
        corpus — the 31 shared regression fixtures, the verified clear channel
        and the two 2026-08-06 calls nobody answered, 1362 s and 9,967,325
        alignment-shifts — it fires not at all. The one thing in the whole
        population that holds the preamble and not the generator is a burst at
        44.888 s of the 2026-08-19 05:12z call, whose payload reads five to ten
        drifting tones and lands on no state at any alignment; the generator is
        what rejects it and the preamble alone would not.

        The panel search is what turns the reading into a name where there is one:
        a connect-response is keyed to the station being CALLED, so an answer
        addressed to another gateway is that gateway answering somebody else's
        call in our turnaround, and saying which gateway is worth more than saying
        none. A non-match means the station is not on the panel at all — not a
        published gateway, or not published under the callsign it is answering
        with — which is what both KB3AC-10 bursts turned out to be.
        """
        npre = len(kind.preamble)
        pre = np.asarray(kind.preamble, dtype=np.int32)
        hp, cp = heard[:, :npre], comparable[:, :npre]
        npay = comparable[:, npre:].sum(1)
        # A burst reads the same tones over most of a symbol, so the alignments
        # that hold the preamble carry a handful of distinct payload readings
        # between them and the edges of the plateau are where the misreads are.
        # Every distinct reading is offered to the generator, best first, because
        # comparability does not separate an alignment half a symbol early from the
        # one in the middle: both deliver fifteen tones and only one of them is what
        # the peer sent. Measured over the corpus below, the widest set of readings
        # one pass has ever held is eight, and the negative corpus reaches this
        # line at all in none of its 1362 s.
        readings: dict[tuple[int, ...], tuple[int, int, int]] = {}
        for shift in _RESP_SHIFTS:
            ok = (((hp == pre + shift) | ~cp).all(1)
                  & (cp.sum(1) >= _UNATTR_MIN_PRE) & (npay >= _RESP_MIN_HEARD))
            for r in np.flatnonzero(ok):
                payload = tuple(int(t) - shift if lv else -1
                                for t, lv in zip(heard[r, npre:], comparable[r, npre:]))
                rank = (int(cp[r].sum()), int(npay[r]), shift)
                if rank > readings.get(payload, (-1, -1, 0)):
                    readings[payload] = rank
        for payload, (n_pre, n_pay, shift) in sorted(
                readings.items(), key=lambda kv: kv[1], reverse=True):
            states = VF.payload_states(payload, kind)
            if states:
                break
        else:
            return
        # An answer from the station we dialled belongs to :meth:`_peer_answer`,
        # whichever frame of that station's stream it is. This route is for the
        # answer that is somebody else's, and every burst it was built on turned
        # out to be the dialled station's own.
        if VF.payload_position(payload, self.called, kind) is not None:
            return
        # The scan window overlaps its predecessor by one burst's span, so a burst
        # arriving on the seam is offered twice; the state is what tells the two
        # detections apart from two bursts. It also folds a station that answered
        # twice into one record, which is the right trade here — what this reports
        # is that somebody answered, and a repeat says nothing further.
        if any(a.states == states for a in self.unattributed):
            return
        call, m, _n = VF.best_match(payload, self.panel, kind) if self.panel else ("", 0, 0)
        self.unattributed.append(UnattributedAnswer(
            shift, n_pre, payload, states, call, m))
        off = f", {MK.carrier_to_hz(shift):+.0f} Hz off frequency" if shift else ""
        named = (f"the nearest of {len(self.panel)} panel callsigns is {call} at "
                 f"{m} of {kind.n_payload}" if self.panel else
                 "there is no panel here to search")
        self.io.log(
            f"rx a connect-response that names nobody on the receive stream "
            f"({n_pre}/{npre} preamble tones exact, {n_pay}/{kind.n_payload} payload "
            f"tones the receiver delivered{off}) — its payload is this generator's "
            f"own output and {named}. Somebody answered and it is not "
            f"{self.called or 'the station we called'}; nothing is taken from it")

    def _record_connected(self):
        inherit_boundaries(self, self.io)
        local, peer = ((self.called, self.caller) if self.role == 'responder'
                       else (self.caller, self.called))
        if getattr(self, '_recording_key', None) is None:
            self._recording_reason = 'disconnect'
        contact_established(self, 'vara', local, peer)

    def _disconnected(self, reason=None):
        contact_ended(self, reason or getattr(self, '_recording_reason', 'disconnect'))
        self.state = VaraState.DISCONNECTED

    def _connected_by_ack(self, frame: int | None) -> None:
        """Step 5 accepted on the answerer's control burst, ``frame`` read off
        its tail under CHAT ON.

        A VARA HF CHAT ON answerer acknowledges the link-setup with frame 1, its
        idle, and the caller answers it instead of confirming: the f20 0.13 s
        behind it, and the 851 request once its host has written (2026-10-18
        pair, chat-w9-on-callerclose). An answerer that holds its idle until it
        is answered so, as Xara does, otherwise repeats it until it closes.
        Frame 0, or a tail not read, takes the confirm."""
        self._ack_tail_due = None
        if not (self.chat and frame == 1):
            self._connected()
            return
        self._connected(confirm=False)
        # No greeting is owed: the peer has said it holds nothing.
        self._setup_grant_pending = False
        if self.bw == '500' and self._setup_ask < 4:
            # A VARA HF caller's overs start at L4 and climb to its ask; a path
            # whose setup was read below the base starts at that level.
            self._rec500 = _phy.level_key(self.bw, self._setup_ask)
        if self._txq:
            self._hand_turn_over()
            self._tx_turn_request()
        elif self._release_turn(idle=True):
            self._ack_answered = (self.progress, time.monotonic())

    def _ack_again(self) -> bool:
        """The answerer's frame 1 behind the f20 that answered its connected-ack,
        nothing moved since and sooner than its first poll of a held turn
        [_HOLD_FIRST_POLL_S]: the same ack again, our f20 unheard
        [_CHAT_ACK_REPEAT_S]."""
        if self._ack_answered is None:
            return False
        progress, at = self._ack_answered
        return (progress == self.progress and self.bw == '500' and not self._txq
                and self._tx_pending is None and time.monotonic() - at < _HOLD_FIRST_POLL_S)

    def _connected(self, confirm: bool = True) -> None:
        """Step 5 accepted: the link is up, and the initiator confirms it
        [spec 05 §5.3 steps 5-6].

        ``confirm`` is False where the link came up on a frame that owes an answer
        of its own: the turnaround holds one burst, and keying the confirm into it
        would have the peer answering that while we key what the frame asked for
        on top of the answer  [see :meth:`on_rx_audio`]. With no confirm to
        start it, a high speed capable callee keys its greeting at the level our
        link-setup asked, and that is where it is expected.
        """
        self.state = VaraState.CONNECTED
        self._setup_grant_pending = True
        self.step = _I_CONNECTED
        self._undecoded = 0
        self._progressed()
        self._record_connected()
        self.io.connected(self.caller, self.called, self.bw)
        if not confirm:
            if self._link_high_speed:
                self._expect_level, self._lv_owed, self._lv_prompt = self._setup_ask, True, False
            return
        self._tx_session_confirm()
        if self._txq:                    # host queued data before the link came up
            self._ask_for_turn()

    def _reset_stream(self) -> None:
        if self.bw in _RX2300.BASE_LEVELS and self._awaiting_link_setup():
            self._reset_over_search()
        self._response_origin = getattr(self, "_front_heard", 0)
        self._st_buf = np.zeros(0)
        self._st_raw = np.zeros(0)       # the ack window's audio, read whole
        self._ack_tail_due = None        # stream count by which a heard ack's tail is in
        self._setup_idle_scan_samples = 0
        self._st_track = np.zeros((0, 3), dtype=np.int32)
        self._st_clear = np.zeros((0, 2))
        self._st_resid = np.zeros(0)                # sub-bin, where each tone sat
        self._st_live = np.zeros(0, dtype=bool)     # the receiver was hearing there
        self._st_lat = 0                 # lattice offsets already scanned and dropped
        self._near_miss_at = None        # last below-offer connect-response near-miss

    def _admit_receive_observation(self, observation, *, expired=False):
        origin = observation.origin
        if not self.origin_is_current(origin):
            return 'DISCARD'
        saved = self._admission_decisions.get((observation.ordinal, origin))
        if saved is not None:
            return saved
        context = self.receive_context
        eligible = origin.bandwidth_hz == 500 and origin.level in (1, 2, 4)
        classification = CLEAR if context is None else context.ledger.classify(origin)
        if classification == STALE:
            return 'X'
        if eligible and context is not None and context.watermark <= origin.end_sample:
            return 'X' if expired else 'HOLD'
        return 'X' if classification == CONTESTED or observation.body is None else 'F'

    def _gate_receive_attempt(self, observations, resume):
        observations = tuple(observations)
        if not observations:
            return ()
        decisions = tuple(self._admit_receive_observation(o) for o in observations)
        if 'DISCARD' in decisions:
            return None
        pending = self._pending_receive
        if pending is not None:
            # Route ownership permits refinements of this attempt, never a
            # second attempt overtaking a held head.
            old = {(o.ordinal, o.origin) for o in pending['observations']}
            if not any((o.ordinal, o.origin) in old for o in observations):
                return None
            if len(observations) >= len(pending['observations']):
                pending['observations'], pending['resume'] = observations, resume
            return None
        if 'HOLD' in decisions:
            context = self.receive_context
            self._pending_receive = dict(observations=observations, resume=resume,
                deadline=context.input_clock + HOLD_SAMPLES, deferred=[], started=time.monotonic())
            return None
        return decisions

    def _release_receive_attempt(self, *, ceiling=False):
        pending = self._pending_receive
        if pending is None:
            return
        expired = ceiling or self.receive_context.input_clock >= pending['deadline']
        decisions = tuple(self._admit_receive_observation(o, expired=expired)
                          for o in pending['observations'])
        if 'HOLD' in decisions:
            return
        self._pending_receive = None
        if 'DISCARD' in decisions:
            return
        self._admission_decisions = {(o.ordinal, o.origin): d
            for o, d in zip(pending['observations'], decisions)}
        self._admission_ceiling = ceiling
        epoch = self._decoder_epoch
        try:
            pending['resume']()
            if not ceiling and epoch == self._decoder_epoch:
                for kind, kwargs in pending['deferred']:
                    self._perform_rx_actions(self._receive_window_event(kind, **kwargs))
        finally:
            self._admission_decisions = {}
            self._admission_ceiling = False

    def _receive_window_event(self, kind, **kwargs):
        if kind == 'T':
            self._pending_receive = None
        elif kind == 'C':
            self._release_receive_attempt(ceiling=True)
        elif kind in ('E', 'Q'):
            if self._admission_ceiling:
                return []
            if self._pending_receive is not None:
                deferred = self._pending_receive['deferred']
                deferred[:] = [(k, v) for k, v in deferred if k != kind]
                deferred.append((kind, kwargs))
                return []
        return self._rx_window.event(kind, **kwargs)

    def _resume_data_read(self, samples, *, result=None, read=None, hold=False):
        previous = self._resend_decoded, self._level_read
        self._resend_decoded, self._level_read = result, read
        try:
            return self._answer_data_over(samples, hold=hold)
        finally:
            self._resend_decoded, self._level_read = previous

    def _covered_observations(self, observations):
        context = self.receive_context
        return context is not None and any(context.ledger.classify(o.origin) != CLEAR
                                           for o in observations)

    def _span_data_bodies(self, observations, decisions, non_data_origins=(), *, matches=True):
        # Keep rejected positions as holes; a clear companion still needs
        # ordinary DATA eligibility before the window may commit it.
        return [o.body if d == 'F' and matches and o.body not in self._keyed_bodies
                and o.origin not in non_data_origins else None
                for o, d in zip(observations, decisions)]

    def bind_capture(self, tune_epoch, decoder_epoch):
        self._pending_receive = None
        if self._input_clock:
            # What was heard before joining this capture was counted on another
            # axis; its first block sets the clock.
            self.rx_gap(0)
            self._input_clock = 0
            del self._input_end
        self._tune_epoch = tune_epoch
        self._decoder_epoch = max(self._decoder_epoch, decoder_epoch)

    def capture_context(self, sample_start=None, *, signal_delay=0):
        return CaptureContext(self._tune_epoch, self._decoder_epoch,
                              self._capture_start if sample_start is None else sample_start,
                              MK.FS, signal_delay)

    def origin_is_current(self, origin):
        return (origin.tune_epoch == self._tune_epoch
                and origin.decoder_epoch == self._decoder_epoch)

    def rx_gap(self, sample_start):
        # Missing input, our own keying included, voids what the searches hold
        # but not what the peer has already said: a held final request or a
        # link-setup the stream has answered is still owed or still answered.
        self._restart_rx_searches()
        self._input_clock = max(self._input_clock, sample_start)
        self._input_end = sample_start
        self._capture_start = sample_start

    def set_receive_frontier(self, route, sample):
        self._route_frontiers[route] = sample

    @property
    def receive_frontiers(self):
        reach = _phy.RECEIVE_BACKWARD_REACH
        stream = [self._input_clock]
        if self._front_heard:
            stream.append(self._front_start + self._front_raw.origin - reach)
        if self._base_rx is not None:
            stream.append(self._base_rx.frontier)
        if len(self._ov_buf):
            stream.append(self._ov_start - reach)
        if getattr(self, '_ov_inflight_start', None) is not None:
            stream.append(self._ov_inflight_start - reach)
        stream.extend(f.origin.training_origin for o in self._base_ready for f in o.frames
                      if f.origin is not None)
        fallback = [self._input_clock]
        if len(self._lv_buf):
            fallback.append(self._lv_start - reach)
        if self._level_read is not None:
            fallback.extend(o.origin.training_origin for o in self._level_read.observations)
        if self._pending_receive is not None:
            retained = min(o.origin.training_origin
                           for o in self._pending_receive["observations"])
            stream.append(retained)
            fallback.append(retained)
        return dict(streaming=min(stream), fallback=min(fallback),
                    segmented=self._route_frontiers.get('segmented', self._input_clock))

    def _reset_shared_front(self) -> None:
        self._pending_receive = None
        self._decoder_epoch += 1
        self._front_start = self._capture_start
        self._front_audio_at = time.monotonic()
        self._rx_front = None
        self._control = None
        self._control_schedule = None
        self._base_rx = None
        self._base_front = None
        if not hasattr(self, '_base_shift'):
            self._base_shift = _shift500.PeerShift()
        self._base_ready = []
        self._front_raw = _locator500.RawCarry()
        self._front_heard = 0
        self._ident_screen_at = 0
        self._front_mode = None
        self._front_generation = getattr(self, '_front_generation', 0) + 1

    def rx_discontinuity(self) -> None:
        self._held_final_request = None
        self._stream_link_setup_at = None
        self._restart_rx_searches()

    def _restart_rx_searches(self) -> None:
        self.__dict__.pop('_input_end', None)
        self._base_shift = _shift500.PeerShift()
        self._reset_shared_front()
        self._reset_stream()
        self._reset_connect_request_search()
        self._reset_grant_search()
        self._reset_answer_audio()
        self._reset_connect_ask_search()
        self._reset_over_search()
        self._lv_restart()

    def retuned(self, *, tune_epoch=None):
        """Discard old-frequency RX searches, preserving all protocol/byte debt."""
        self._tune_epoch = self._tune_epoch + 1 if tune_epoch is None else tune_epoch
        if self.receive_context is not None and self.receive_context.ledger.tune_epoch != self._tune_epoch:
            self.receive_context.retune(self._tune_epoch, self._input_clock)
        self.rx_discontinuity()
        self._reset_answer_search()
        self._em_buf = self._em_env = np.zeros(0)
        self._em_wide, self._em_fine = _LastAbove(), _LastAbove()
        self._em_lit_at = None
        self._fall_woken = self._answer_held_from = None
        self._lv_restart()

    def _feed_shared_front(self, samples) -> None:
        audio_at = time.monotonic() if self._rx_audio_at is None else self._rx_audio_at
        # The locator runs from the connect-response on: the caller's link-setup
        # is the first base-level burst it has to find  [see _stream_link_setup_500].
        armed = self.bw == '500' and (self.state == VaraState.CONNECTED
                                      or self._awaiting_link_setup())
        mode = (self.bw, armed, self.role, self.caller, self.called, self.turn if armed else None)
        if self._front_mode != mode:
            self._reset_shared_front()
            self._front_mode = mode
            self._rx_front = _locator500.FeatureTrack(stage='all' if armed else 'front')
            # A new receive search follows a protocol boundary, never a small
            # re-estimate inside an over. Keep oscillator phase across searches.
            self._base_shift.hz = _shift500.correction(self._peer_hz) if armed else 0.
            self._control = ControlTrack(deaf_dbfs=_DEAF_DBFS)
            if armed and self.role == "initiator":
                self._control_schedule = ControlSchedule(
                    generation=self._front_generation, offset=self._grid, retained=self._control)
            self._reset_stream()
            self._reset_connect_request_search()
            if armed:
                self._base_front = (_locator500.FeatureTrack() if self._base_shift.hz
                                    else self._rx_front)
                if self._base_front is not self._rx_front:
                    self._rx_front.stage = 'front'
                    self._rx_front.feed(np.zeros(8192))
                self._base_rx = _locator500.Receiver(front=self._base_front,
                    generation=self._front_generation,
                    context=self.capture_context(self._front_start,
                        signal_delay=_shift500.DELAY if self._base_shift.hz else 0))
                if self._base_front is self._rx_front:
                    self._front_raw = self._base_rx.raw
        self._front_audio_at = audio_at
        decision_sample = (self._front_heard + len(samples) + getattr(self, '_callback_lag', 0)
                           if armed else 0)
        decode_budget = [max(1, -(-len(samples) // 1024))]
        for j in range(0, len(samples), 1024):
            block = np.asarray(samples[j:j + 1024], dtype=float)
            scores = self._rx_front.feed(block)
            if self._base_rx is None or self._front_raw is not self._base_rx.raw:
                self._front_raw.feed(block)
            self._front_heard += len(block)
            self._control.feed(self._rx_front.last_low, self._front_heard, raw=block)
            if self._control_schedule is not None:
                self._control_schedule.feed(self._rx_front.last_low, block)
            if self._base_rx is not None:
                if self._base_front is not self._rx_front:
                    tuned = self._base_shift.feed(block)
                    scores = self._base_front.feed(tuned)
                else:
                    tuned = block
                self._base_ready.extend(self._base_rx.feed(tuned, batches=scores,
                    may_pair=lambda level, start: self._peer_pairs_500(level),
                    decision_sample=decision_sample, _budget=decode_budget))
                if len(self._base_ready) > 4:
                    raise RuntimeError('BW500 completed over queue overflow')

    def _scheduled_control(self, x, band, offset, grid):
        source = self._control_schedule
        reader = getattr(self, '_control_reader', None)
        if source is None or reader is None or band != (29, 98) or grid != 32:
            return None
        if source.offset != offset:
            source.rebuild(offset, self._control)
        source.set_context(reader, (self.state, self.turn, self.caller, self.called,
                                    id(self._tx_pending), self._owes_turn(),
                                    self._intermediate_query_open(), self._first_query_fresh(),
                                    self._released, self._confirm_open()))
        return source.view(self._front_heard - len(x), self._front_heard, reader)

    def _cached_control(self, x, grid=_ACK_GRID, band=None, *, bin_offset=0.):
        view = self._scheduled_control(x, band, bin_offset, grid)
        if view is not None:
            return view
        raw = self._front_raw
        if (self._control is None or len(x) > len(raw.raw) or not len(x)
                or not np.array_equal(x, raw.raw[-len(x):])):
            return _top3_track(x, grid, band, bin_offset=bin_offset)
        start = self._front_heard - len(x)
        if start % 8 or start < self._control.oldest_start:
            return _top3_track(x, grid, band, bin_offset=bin_offset)
        track = self._control.track(start, self._front_heard,
                                   band or (MK.BIN_LO, MK.BIN_HI),
                                   bin_offset=bin_offset, grid=grid)
        offset = len(track[0]) * grid
        tail = _top3_track(x[offset:], grid, band, bin_offset=bin_offset)
        return tuple(np.concatenate((a, b)) for a, b in zip(track, tail))

    def _cached_power(self, x, band, bin_offset=0., grid=_ACK_GRID):
        view = self._scheduled_control(x, band, bin_offset, grid)
        if view is not None:
            return view
        raw = self._front_raw
        if (self._control is None or len(x) > len(raw.raw) or not len(x)
                or not np.array_equal(x, raw.raw[-len(x):])):
            return _band_power(x, band, bin_offset, grid)
        start = self._front_heard - len(x)
        if start % 8 or start < self._control.oldest_start:
            return _band_power(x, band, bin_offset, grid)
        power = self._control.power(start, self._front_heard, band,
                                    bin_offset=bin_offset, grid=grid)
        tail = _band_power(x[len(power) * grid:], band, bin_offset, grid)
        return np.concatenate((power, tail))

    def _base_window_owned(self) -> bool:
        # An ask leaves the turn with the peer until it hands over: a resend
        # keyed across our ask is still the over we NAKed. With nothing owed,
        # an over there is a repeat of one we answered (W5JAB).
        owed = self._rx_resend is not None or self._nak_data_due or self._owed_block
        return (self.bw == '500' and self.state == VaraState.CONNECTED
                and self.role in ('initiator', 'responder') and bool(self.caller)
                and bool(self.called)
                and (self.turn == _TURN_PEER or self.turn == _TURN_ASKED and owed))

    def on_rx_stream(self, samples, *, sample_start=None, flush: bool = False,
                     backlog: int = 0) -> None:
        """``backlog`` is how many samples past a healthy host's delivery lag
        capture had run beyond the end of ``samples``."""
        previous_at = self._rx_audio_at
        if previous_at is None:
            self._rx_audio_at = time.monotonic()
            self._stream_backlog = self._backlog = backlog / MK.FS
        try:
            with self._mfsk_scan():
                self._on_rx_stream(samples, sample_start=sample_start, flush=flush)
        except RuntimeError as exc:
            self.io.log(f"receive stream reset after invariant failure: {exc}")
            self.rx_discontinuity()
        finally:
            self._rx_audio_at = previous_at

    def _on_rx_stream(self, samples, *, sample_start=None, flush: bool = False) -> None:
        """Search the raw receive stream for the gateway's answers, gate or no gate.

        Feed this every sample the receiver produces, ahead of and independently of
        whatever the burst segmenter brackets. It runs only while an initiator is
        waiting for a connect-response — :meth:`_expected_kind` decides, so there is
        one definition of that window — and drops its state the moment it is not.

        Calling it at all supersedes the bracket route for this one burst:
        :meth:`on_rx_audio` stops accepting a connect-response from a segmented
        burst (see ``_stream_owns_response``), and keeps every other thing it
        recognises. Both routes are handed the same audio, so leaving both live
        means answering one answer twice.

        An energy gate cannot see this burst. Measured on the 2026-07-26 recording
        inside the 400-2700 Hz SSB passband, KB9MMT's reply is 1.6 dB *below* the
        band noise a second after it; 75% of its energy sits outside the passband,
        in the odd-harmonic images of an overdriven receive chain, and it is that
        splatter the segmenter's broadband frame RMS reads. The gate opens on it
        only because our own transmission ends 138 ms earlier and the 2.1 s receiver
        mute that follows pulls the tracked floor 20x below the reply; against a
        floor read from the band noise one second later the margin is 2.18x on an
        enter threshold of 2.0. That is 0.8 dB, none of it earned by the signal, and
        no threshold recovers it — a correctly-configured receiver, which is to say
        one that does not splatter, hands the gate nothing at all.

        So the burst is found by what it says. Every payload tone is fixed by the
        callsign we dialled, so the stream is scored the way :func:`_payload_alignment`
        scores a bracket — the same 32-sample lattice, the same tone track, the same
        :func:`_best_fit`, which searches where the answer sits in time and where the
        peer sits in frequency together — and the winner goes to :meth:`on_rx_tones`,
        the recogniser a preamble-locked burst goes to. There is no second way to
        accept a response.

        Two differences from the bracket search, both narrowing:

          * only alignments whose every symbol is inside the retained track are
            scored. A bracket may be the tail of a burst whose head was cut away, so
            there a symbol outside the audio is *not comparable*; a continuous stream
            has no missing head, so 13 confirmed tones here always means 13 of 15
            rather than 13 of 13 visible. The bracket path keeps that tolerance and
            so keeps covering the case this one cannot — a transport that drops the
            audio under our own transmission.
          * the retained track is dropped on an accept, so the ~44 lattice points
            across one burst's match plateau cannot each advance the handshake.

        False accepts. A stream search examines far more alignments than a
        per-burst one, and :data:`_RESP_SHIFTS` multiplies them again, so its floor
        is measured rather than inherited. Over 2342 s of real off-air HF in 37
        recordings — the on-air calls, the BW2300 gateway sessions, the verified
        clear-channel capture, the 2026-08-14 slot's two negative controls, and the
        31 of the shared regression corpus (PACTOR-1/2/3, ARDOP, FT8, WSPR and band
        noise from four continents), each band-limited to the SSB passband and
        scored against every panel callsign not on it at every shift the search
        uses: 134,094,970 alignment-shifts, of which the best non-response reaches
        5 of 15 — the same 5 the zero-offset population alone reaches. The score
        distribution is geometric: survival falls by 11-27x per extra confirmed tone
        (0.093, 0.055, 0.037, 0.038 measured at 2..5), so extrapolating the eight
        tones from 5 to ``_RESP_MIN_TONES`` puts a false accept far below 1e-15 per
        alignment against the ~450,000 alignment-shifts a 60 s connect attempt
        searches. The genuine answers in that corpus — KB9MMT at 56.01 s and NS0A
        at 9.78 s — reach 15 of 15, and N0LCR-1's of 2026-08-15, one carrier low,
        reaches 14 of 15.

        :data:`_CLEAR_DB` widens what this search will take without moving that
        floor, and the second half is measured rather than argued: over the same
        population, 110,319,450 alignment-shifts, no alignment sweeps a comparable
        set of :data:`_RESP_MIN_HEARD` or wider clean once the low-clearance reads
        are dropped, and the best non-response is the same 5 of 15 either way. What
        it buys, over every recording this station holds: 583 connect-requests on
        file, 63 answers accepted against 56 before, none lost.

        The connected-ack rides here too, once the link-setup has gone out, and it
        is the burst that most needs to. Measured on the on-air recordings: NS0A
        starts its connect-response 0.12-0.16 s after our last transmitted sample
        (six attempts), and it answered a VARA HF station's link-setup 0.17 s after that
        burst's last sample — while this station's input stayed dead for 0.4 s after
        every transmission, and stays dead for 167-180 ms of it now. What reaches an
        energy gate in that window is band noise against a floor the dropout has
        collapsed, so the ack was being judged on audio it was never in. The stream
        carries every sample the receiver did produce, which is all that is ours to
        fix from here.

        Cost: ~1.1% of real time, in one batched transform per pass, shared by both
        searches. The track is band-limited to the tone alphabet by
        :func:`_top3_track`, which sits inside the SSB passband, so band-limited
        audio and splattering audio give the same answer and no filter is needed
        here.
        """
        indexed, had_samples = sample_start is not None, bool(len(samples))
        sample_start = self._input_clock if sample_start is None else sample_start
        previous = getattr(self, '_input_end', sample_start)
        if sample_start > previous:
            self.rx_gap(sample_start)
        skip = max(0, previous - sample_start)
        samples = samples[skip:]
        sample_start += skip
        if not len(samples) and (indexed or had_samples):
            return
        if self.state == VaraState.CONNECTED and self.bw == '500' and len(samples) > 4096:
            try:
                for j in range(0, len(samples), 1024):
                    block = samples[j:j + 1024]
                    self._callback_lag = len(samples) - j - len(block)
                    self.on_rx_stream(block, sample_start=sample_start + j)
            finally:
                self._callback_lag = 0
            return
        self._capture_start = sample_start
        self._input_end = sample_start + len(samples)
        self._input_clock = max(self._input_clock, self._input_end)
        if self.receive_context is not None:
            self.receive_context.feed(samples, sample_start, sink=self.io.cq_sink)
            self.receive_context.advance(self.receive_frontiers)
            self._release_receive_attempt()
        elif self.cq_detector is not None:
            for result in self.cq_detector.feed(samples, ui=self.state != VaraState.CONNECTED):
                self.io.cq(result)
        self._feed_shared_front(samples)
        self._stream_owns_response = True
        self._heard += len(samples)
        if self.state is VaraState.CONNECTING:
            self._rx_recent = np.concatenate(
                [self._rx_recent, np.asarray(samples, dtype=np.float64)])[-2 * MK.FS:]
        if self._answer_query_for is not None:
            self._answer_query_samples += len(samples)
        if self._final_query_for is not None:
            self._final_query_samples += len(samples)
        if self._intermediate_query_for is not None:
            self._intermediate_query_samples += len(samples)
        if self.service_final_request():
            return
        if self.state == VaraState.CONNECTED and self._close_owed_at is not None:
            self.disconnect(acquire=True)
            if self.state != VaraState.CONNECTED:
                return
        if self._stream_connect_request(samples):
            return
        if self._stream_connect_ask(samples):
            return
        if self.bw == '500' and self._awaiting_link_setup():
            self._stream_link_setup_500()
            return
        if self.bw in _RX2300.BASE_LEVELS and self._awaiting_link_setup():
            self._stream_over(samples)
            return
        if self.state == VaraState.CONNECTED and self.role == 'responder':
            self._stream_owns_responder_control = True
            self._stream_owns_over = True
            if self._service_query_ask():
                return
            if (self._ask_owed and self._released_form is not None and self._txq
                    and self.turn == _TURN_PEER and self._ask_answerer_turn()):
                return
            if self._stream_responder_control(samples):
                self._release_held_answer(len(samples))
                return
            if self.bw == '500':
                self._stream_over_500(samples)
            else:
                # The wide bandwidths' over finder, as the caller runs it; a
                # answerer at BW2300 or BW2750 had no reader for the
                # caller's overs at all before 2026-10-22.
                self._stream_over(samples)
            self._release_held_answer(len(samples))
            return
        if (self.state == VaraState.DISCONNECTING and self._close_owed_at is not None
                and self.role == "initiator"):
            self._track_band(samples)
            if not self._band_busy() or time.monotonic() - self._close_owed_at >= _CLOSE_WAIT_S:
                self.disconnect()
            return
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and (self._link_high_speed or self.bw == "500" or self.chat)):
            self._track_band(samples)
            if self._close_owed_at is not None:
                self.disconnect(acquire=True)
            if self.bw == "500":
                self._wake_at_band_fall()
        # Once the link is up the burst worth finding is the peer's DATA over, and
        # it needs finding for the same reason and against the same gate.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.bw in _RX2300.BASE_LEVELS):
            self._stream_owns_over = self._stream_owns_answer = True
            # Before the over search, and instead of it when either fires: an
            # answer taken keys, and the audio either side of that keying is not
            # one signal for `_stream_over` to score  [see _key]. An ask owed to a
            # clear channel is due here for the same reason and on the same terms.
            if self._ask_owed:
                if self._query_data_due:
                    # An ask can acknowledge the peer's pending DATA. Read its
                    # query first so unread DATA draws a NAK instead of credit.
                    self._ans_due = 0
                elif self._ask_for_turn():
                    return
            if self._owed_recovery and self._has_idle_over_nak():
                if not self._stream_recovery_cue(samples):
                    self._stream_over(samples)
            elif not self._stream_grant(samples) and not self._stream_answer(samples):
                self._stream_over(samples)
            if self._ask_owed and self.turn == _TURN_PEER and self._ask_for_turn():
                return
            # Last, and after the over search this block fed: an answer held for
            # the peer's turnaround is keyed the moment the channel goes quiet,
            # and a second over of the same window replaces it before that
            # [see _answer_over, _release_held_answer].
            self._release_held_answer(len(samples))
            return
        # BW500 finds its overs by span, and everything shorter the same way the
        # wide bandwidths do. The bracket was all it had for those, and on air a
        # gateway's short burst does not open it: on 2026-09-24 KB0WZI keyed its
        # turn release, its turn grant and three over-NAKs at us, 3.5-3.7 on the
        # whole-frame score, and not one reached a reader. A VARA HF station
        # keys the same over-NAK after an
        # over of ours it did not hear, and the bracket missed it there too.
        if (self.state == VaraState.CONNECTED and self.role in ("initiator", "responder")
                and self.bw == "500"):
            self._stream_owns_over = True
            if self._owed_recovery:
                if not self._stream_recovery_cue(samples):
                    self._stream_over_500(samples)
                self._release_held_answer(len(samples), certain_only=True)
                return
            self._stream_owns_answer = True
            if self._ask_owed and self._ask_for_turn():
                return
            if not self._stream_grant(samples) and not self._stream_answer(samples):
                self._stream_over_500(samples)
            self._release_held_answer(len(samples), certain_only=True)
            return
        self._reset_over_search()
        if self._expected_kind() is not VF.connect_response(self.bw):
            self._reset_stream()
            return
        self._st_buf = np.concatenate(
            [self._st_buf, np.asarray(samples, dtype=np.float64)])
        if self.step == _I_LINKSETUP_SENT and (self.bw == "500" or self.chat):
            # Under CHAT the ack's tail says what answers it  [see _connected_by_ack].
            self._st_raw = np.concatenate(
                [self._st_raw, np.asarray(samples, dtype=np.float64)])[-(_ACK_WINDOW + (1 + self.chat) * _POLL_MIN):]
            if self._ack_tail_due is not None:
                if self._heard >= self._ack_tail_due:
                    frame = self._chat_frame(self._st_raw)
                    self._reset_stream()
                    self.io.log("rx connected-ack on the receive stream, its tail "
                                f"{'frame ' + str(frame) if frame is not None else 'unread'}"
                                " — CONNECTED")
                    self._connected_by_ack(frame)
                return
        if self.step == _I_LINKSETUP_SENT and self.bw == "500":
            self._setup_idle_scan_samples += len(samples)
            idle_span = _span(VF.for_bw(VF.SESSION_TURN_IDLE_RESPONDER, self.bw))
            # A complete frame plus held tail is needed before any FFT work.
            # Scan at most every 0.1 s, inside the 0.1..0.5 s fresh-tail window.
            if (len(self._st_raw) >= idle_span + int(_ANSWER_HELD_S * MK.FS)
                    and self._setup_idle_scan_samples >= int(0.1 * MK.FS)):
                self._setup_idle_scan_samples = 0
                if self._peer_setup_turn_idle(self._st_raw):
                    self._took_setup_turn_idle()
                    return
                # Past the ack window only: inside it this frame is the
                # connected-ack, read below and confirmed.
                if (self._heard - self._ack_from >= _ACK_WINDOW + _POLL_MIN
                        and self._peer_setup_poll(self._st_raw)):
                    self._took_setup_turn_idle("idle poll keyed to our call")
                    # This burst's bracket is still to come, and is answered.
                    self._stream_owns_over = self._stream_owns_answer = True
                    return
        effective = len(self._st_buf)
        if effective < MK.NFFT + (_ACK_GRID if flush else _STREAM_BLOCK):
            return
        # Windows start at buf[0], which stays lattice-aligned because exactly the
        # samples consumed by the windows just taken are dropped.
        nwin = (effective - MK.NFFT) // _ACK_GRID + 1
        span = MK.NFFT + (nwin - 1) * _ACK_GRID
        # ON OUR OWN GRID, WHOEVER THE PEER TURNS OUT TO BE. This lattice
        # accumulates across blocks, so it can only be taken at one offset, and
        # the one it has to be taken at is the one the link has not been measured
        # on yet. The response is what measures it  [see _note_peer_offset], and
        # a single-tone payload is read the same either way.
        cached = (self._response_origin % 8 == 0
                  and self._response_origin >= self._control.oldest_start)
        if cached:
            bins, clear, resid = _top3_track(self._st_buf[:span], band=self._band,
                                            frontend=self._control, origin=self._response_origin)
            live = self._control.live(self._response_origin, self._response_origin + span)
            live = np.concatenate((live, _live_track(self._st_buf[len(live) * _ACK_GRID:span])))
        else:
            bins, clear, resid = _top3_track(self._st_buf[:span], band=self._band)
            live = _live_track(self._st_buf[:span])
        self._st_track = np.concatenate([self._st_track, bins])
        self._st_clear = np.concatenate([self._st_clear, clear])
        self._st_resid = np.concatenate([self._st_resid, resid])
        self._st_live = np.concatenate([self._st_live, live])
        self._st_buf = self._st_buf[nwin * _ACK_GRID:]
        self._response_origin += nwin * _ACK_GRID
        n = len(self._st_track) - _RESP_SPAN
        if n <= 0:
            return
        track, lat, live = self._st_track, self._st_lat, self._st_live
        clear, resid = self._st_clear, self._st_resid
        self._st_track = track[n:]               # keep only the unscored tail
        self._st_clear = clear[n:]
        self._st_resid = resid[n:]
        self._st_live = live[n:]
        self._st_lat = lat + n
        # The ack first: a gateway that repeats its connect-response is telling us
        # it never heard the link-setup, so the two cannot both be true, and this
        # is the one whose preamble no other burst on the band has ever matched.
        #
        # It is matched at the offset the response came in on, and at that one only.
        # The gateway that answers one carrier low acks one carrier low, so a zero-only
        # ack cannot complete the connect the response search has just opened — but
        # the ack names nobody, six bins over three symbols is the whole of its
        # evidence, and a shift IT went looking for would have nothing to keep it
        # honest.
        # Measured over the corpus below: at zero offset the preamble holds only
        # where a VARA session's own control bursts are, while at -1 carrier it holds
        # for 52 consecutive alignments in pos_p1_twosided_14110.wav — a two-tone
        # PACTOR-1 exchange with no VARA in it, and a wider plateau than the ack of
        # 2026-08-19 this recogniser was rebuilt to find.
        # ``_peer_shift`` is not that search: it is thirteen or more tones keyed to
        # the callsign we dialled, already confirmed on this attempt.
        if self.step == _I_LINKSETUP_SENT and lat * _ACK_GRID < _ACK_WINDOW:
            last = _ACK_WINDOW // _ACK_GRID - lat        # alignments still in window
            keep = slice(None, last + _ACK_SPAN)
            wide = _ack_hold(track[keep], clear[keep], live[keep], self._peer_shift)
            if wide >= _ACK_PLATEAU:
                frame = self._chat_frame(self._st_raw)
                if self.chat and frame is None and self._ack_tail_due is None:
                    # Its tail says what answers it, and may not all be in yet.
                    self._ack_tail_due = self._heard + _POLL_MIN
                    return
                self._reset_stream()
                self.io.log(f"rx connected-ack on the receive stream (preamble "
                            f"holds for {wide} alignments) — CONNECTED")
                self._connected_by_ack(frame)
                return
            if (frame := self._soft_connected_ack()) is not None:
                self._reset_stream()
                self.io.log("rx connected-ack on the receive stream, read on its "
                            "weaker carriers — CONNECTED")
                self._connected_by_ack(frame)
                return
            if self._short_connected_ack():
                self._reset_stream()
                self.io.log(f"rx {VF.SESSION_CONNECTED_ACK_SHORT.name} on the receive "
                            "stream — CONNECTED")
                # Frame 1 of the answerer's 16-symbol connect stream: its idle.
                self._connected_by_ack(1)
                return
        idx = np.arange(n)[:, None] + _RESP_OFF
        heard = track[idx][:, :, 0]
        comparable = live[idx] & (clear[idx][:, :, 0] >= _CLEAR_DB)
        kind = VF.connect_response(self.bw)
        npre = len(kind.preamble)
        tones = np.asarray(self._burst_tones(self.called, kind), dtype=np.int32)
        best, shift, m, c = _best_fit(heard, comparable, tones, npre)
        if not _answers(m, c):
            if self._peer_answer(track, clear, live, lat, resid, include_base=True):
                return
            if m >= _RESP_MIN_TONES - 1:
                # The called station keyed the connect-response itself and it fell
                # one tone short of the offer gate. This describes our reception
                # of the reply, not the peer's reception of our request. Previously the
                # attempt read silence; a 12/13 K7EK-10 frame is what that hid.
                at = (lat + best) * _ACK_GRID / MK.FS
                if (self._near_miss_at is None
                        or abs(at - self._near_miss_at) >= _ANSWER_SPAN_S):
                    self._near_miss_at = at
                    self.io.log(
                        f"rx {self.called} keyed the connect-response but only "
                        f"{m}/{c} of {kind.n_payload} tones reached us — one short "
                        "of confirming the response")
            else:
                self._unattributed_answer(heard, comparable, kind)
            return
        self._reset_stream()                     # one accept per burst
        self._peer_shift = shift                 # where its ack will arrive too
        off = f", {MK.carrier_to_hz(shift):+.0f} Hz off frequency" if shift else ""
        self.io.log(f"rx connect-response for {self.called} found on the receive "
                    f"stream ({m}/{c} tones the receiver delivered, of "
                    f"{kind.n_payload}{off}) — no burst was gated")
        # ...and the fraction of a carrier under that shift, off the same symbols,
        # which is the first thing on the link that can say where the peer is
        # transmitting rather than which bin it lands nearest.
        took = comparable[best] & (heard[best] == tones + shift)
        self._note_peer_offset(resid, idx[best][npre:][took[npre:]], shift)
        # Symbols the receiver delivered no tone through go on as -1, not as
        # whatever the argmax happened to land on: the recogniser behind this scores
        # them as not comparable, and handing it the mute's own constant carrier —
        # or a noise peak out of the recovery — would be inventing evidence. The
        # rest go on at zero offset, so the recogniser judges what the peer said
        # rather than where it was tuned.
        self.on_rx_tones([int(t) - shift if lv else -1
                          for t, lv in zip(heard[best], comparable[best])], kind)

    # ---- DATA-over recognition ------------------------------------------- #
    def _reset_over_search(self) -> None:
        """Drop the over-search buffer and put its next scan back where a buffer
        with nothing carried into it belongs.

        The two are one act. A buffer starting empty carries nothing, so its first
        scan is due the instant it can hold a whole base over and not a sample
        later — making it wait for ``_OVER_CARRY`` would spend the longest record's
        span on a turnaround that may hold the shortest, and the block that used to
        sit on top of ``_OVER_NEED`` here spent half a second of every turnaround
        on a frame that was already whole in the buffer.
        """
        self._invalidate_receive_decoders()
        self._ov_start = self._capture_start
        self._ov_buf = np.zeros(0)
        self._ov_due = _OVER_NEED
        self._ov_scanned_at: float | None = None

    def _reset_grant_search(self) -> None:
        """The same for the turn-grant buffer  [see _stream_grant]."""
        self._grant_buf = np.zeros(0)
        self._grant_due = _SESSION_MIN

    def _reset_answer_search(self, skip: int = 0) -> None:
        """The same for the short-frame buffer  [see _stream_answer].

        ``skip`` discards the audio still arriving from a burst just named. A
        frame this end does not key back at leaves its own tail on the stream, and
        a fresh buffer takes that tail as a second frame: KB3AC-10 keyed fifteen
        responder-idles on 2026-08-30, 3.770 s apart, and thirty went into the
        log. The shortest gap any recording holds between two of these is 3.4 s,
        so dropping one frame's span costs nothing that has ever been seen.
        """
        self._reset_answer_audio(skip)
        self._ans_wake = False
        self._tail_due = None
        self._stale_nak_logged = False
        self._responder_nak_wait_samples = 0

    def _reset_answer_audio(self, skip: int = 0) -> None:
        self._ans_buf = np.zeros(0)
        self._ans_held, self._ans_held_n = deque(), 0
        self._ans_due = _ANSWER_MIN
        self._ans_skip = skip

    def _stream_over(self, samples) -> None:
        previous = self._decode_context
        self._ov_inflight_start = None
        try:
            self._stream_over_audio(samples)
        finally:
            self._ov_inflight_start = None
            self._decode_context = previous

    def _stream_over_audio(self, samples) -> None:
        """Search the raw receive stream for link-setup or DATA, gate or no gate.

        The data-phase half of :meth:`on_rx_stream`, and there for the reason its
        connect-phase half is there: an energy gate cannot see these bursts.
        Measured on the 2026-08-06 session with KC9GHZ, the one recording this
        project holds of a held VARA link, the gateway's greeting over is 4.1 dB
        over the band noise, and the mail client sat in "awaiting greeting" for
        227 s while the receive chain behind the gate — which decodes that same
        audio 24/24 with a clean CRC and answers it correctly — never ran.

        Lowering the threshold is not the repair, and the way to see that is to
        give the tracker a floor it could not have had: a q25 over the band audio
        that FOLLOWS the over. Across nine window lengths from 5 s to 90 s the
        loudest of the over's 198 frames reaches 1.83-1.99x that floor and not one
        window puts it at the 2.0x a bracket opens on. A gate set low enough to
        take it takes the band it is sitting in as well.

        What the burst does carry is structure. :meth:`_rec3_alignment` scores the
        24 reference columns, whose lit bins are fixed by column class rather than
        by payload, and that is a question about the audio rather than about its
        level. It is the accept here, and :meth:`_peer_data_over` behind it still
        has to turbo-decode the frame to a clean CRC before anything is delivered
        or keyed.

        False accepts. Over the whole 227 s of that recording at ``_OVER_ONSET_STEP``
        — 667,809 alignments of real 40 m HF, our own twenty transmissions and a
        third station's two connect-requests at 159.9 and 163.5 s included
        [`corpora.ONAIR_STRANGER_REQUESTS`] — the two genuine frames in it score 24
        of 24, and every alignment reaching
        12 or more is inside one of their two match plateaux: 51.589-51.599 s, our
        own link-setup back through the monitor, and 58.088-58.098 s, the gateway's
        greeting. Each plateau is 10.3 and 10.0 ms of onset — one column, since the
        record's ``dw50`` is 10.67 ms and that is the whole span this scan sweeps.
        Elsewhere the distribution stops at 11, twice, against six at 10 and eleven
        at 9.
        ``_OVER_GUARD_MIN`` is 16, five columns clear of that, and the CRC is behind
        it.

        A decline is not silence. A peer that drops a speed level goes on keying
        overs, and one of those scores 5 or 6 of 24 here — under the 11 this
        recording's noise reaches, so the base-level score alone cannot tell the
        drop from an empty band, and a stretch of log with our keepalives and no
        `rx` line reads the same either way. ``_RX2300.unread_over`` scores the
        rest of the index-law family on the same buffer and says so when one of
        them holds a frame: on a 2026-08-14 recorded link both
        stations' record-2 overs report their reference columns against nothing at
        all on noise, on the base-level overs of the same session, or on its
        control bursts. It costs 33 ms of the block below.

        A named over is then answered like any other, through the same
        :meth:`_answer_data_over` — the record it was named at is what
        :meth:`_peer_data_over` decodes it at. Both record-2 overs of that session
        read through here into their recorded payloads and draw one per-over
        response  [see tests/kestrel/test_bw2300_rec2.py].

        Cost: 4% of real time on a busy band — one :meth:`_rec3_alignment` and
        one family scan per ``_STREAM_BLOCK`` of new audio, 21 ms of the 500 on
        the buffer this carries, the family scan running wherever the base level
        declines. The stream's columns are transformed once as they arrive
        [see ``varahf2300.HopBands``]. Across the turnaround the step is a sixteenth
        of that, which is the longest an over can then wait between ending and
        being read, and it is what keeps the answer inside the window the gateway
        is listening in  [see ``_OVER_TURNAROUND_STEP``]. The scan rate stayed
        the block's when the buffer grew to hold a record-2 over, because what
        grew is what is carried between scans and not the threshold the first
        scan waits for  [see ``_OVER_CARRY``].
        """
        setup = self._awaiting_link_setup()
        if not setup and self._read_expected_level(samples):
            return
        samples = np.asarray(samples, dtype=np.float64)
        if not len(self._ov_buf):
            self._ov_start = self._capture_start
        self._ov_buf = np.concatenate([self._ov_buf, samples])
        self._hops.feed(samples)
        if len(self._ov_buf) < self._ov_due:
            return
        buf = self._ov_buf
        buf_start = self._ov_start
        self._ov_inflight_start = buf_start
        self._decode_context = self.capture_context(buf_start)
        # Only what cannot yet hold a whole frame is carried forward; everything
        # else has been scored at every alignment it has. The next scan is due
        # behind that rather than behind the whole buffer, which is what holds the
        # scan rate where it belongs now that what is carried is longer than the
        # shortest frame worth scoring.
        self._ov_buf = buf[-(_OVER_CARRY - 1):]
        self._ov_start = buf_start + len(buf) - len(self._ov_buf)
        self._ov_due = _next_scan(len(self._ov_buf), _OVER_NEED,
                                  _OVER_TURNAROUND_STEP)
        audio_at = time.monotonic() if self._rx_audio_at is None else self._rx_audio_at
        self._ov_scanned_at = audio_at - getattr(self, '_callback_lag', 0) / MK.FS
        lv, hits, of, mag = self._index_alignment(buf)
        if mag is None:
            return
        r = _RX2300.RECORDS[lv]
        if not len(mag) % r.ncols:
            # AN ALIGNMENT ENDING AT THE BUFFER'S LAST COLUMN IS NOT A VERDICT ON
            # THIS ROUTE, because here the buffer is still growing. A base over is
            # 4.36 s of emission around a 4.21 s frame and this rescans every
            # 31 ms, so a scan lands inside the 0.15 s between: the true alignment
            # is past where the buffer reaches, the scan takes the last one that
            # fits and reads the frame a column early, and that scores 18-20 of 24
            # — over `_OVER_GUARD_MIN`, so it is claimed — and cannot decode. That
            # is `_UNDECODED`: the NAK budget spent on a frame nobody broke, and
            # the search reset under audio that reads 24 of 24 one scan later. Six
            # of the 286 peer overs across 32 fetches were read there, five
            # of them costing the delivery. The bracket route has no such wait to
            # make — what it hands over is a burst that has closed — so the check
            # is here rather than in :meth:`_peer_data_over`. A whole multiple of
            # the record is the same reading for a window holding two overs, which
            # is a thing a VARA HF sender keys  [see _peer_data_over].
            # Keep an undecided edge on the fine cadence, as for _UNKNOWN
            # below. Lower records outlast the base turnaround interval; the
            # ordinary schedule there would defer this verdict by half a second.
            self._ov_due = len(self._ov_buf) + _OVER_TURNAROUND_STEP
            return
        if setup:
            # A caller keys only this frame before awaiting its connected-ack;
            # six tail columns protect alignment, but a keying verdict adds nothing.
            # It comes at the level offered until we NAK it. Behind our NAK our
            # caller keys each one a level lower, a silent retry included
            # [see _tx_link_setup], so any level may then complete the connect;
            # a failed one draws another NAK only down to a level a NAK of ours
            # has sent it to.
            record = _RX2300.BASE_LEVELS[self.bw] - 4
            nacked = self._setup_read < self._offer_level
            if lv < record + (1 if nacked else self._setup_read):
                return
            if len(mag) < r.ncols + _KEYING_COLS:
                self._ov_due = len(self._ov_buf) + _OVER_TURNAROUND_STEP
                return
            frame = _RX2300.frame_at(mag, lv)
            after = _after_frame(buf, mag, r)
            if not frame.crc_ok:
                # Refine this frame only: another over's CRC cannot acquit it.
                at = len(buf) - len(mag) * r.dw50
                start = at - 2 * r.dw50
                end = min(len(buf), at + (r.ncols + 2) * r.dw50)
                seg = np.concatenate([np.zeros(max(0, -start)),
                    _RX2300.retune(buf[max(0, start):end], self._peer_hz)])
                for onset, g, refined in _RX2300._alignments(seg, _RX2300._GUARD_TRIES, lv):
                    if _RX2300._guard_scores(refined[g:g + r.ncols], lv)[0][0] < _OVER_GUARD_MIN:
                        break
                    frame = _RX2300.frame_at(refined[g:], lv)
                    if frame.crc_ok:
                        after = buf[max(0, start + onset + (g + r.ncols) * r.dw50):]
                        break
            if not frame.crc_ok and lv < record + self._setup_read:
                self.io.log("rx link-setup failed CRC below the level our NAK "
                            "asked for — waiting")
                self._reset_over_search()
            elif not frame.crc_ok:
                self.io.log("rx link-setup failed CRC — sending link-setup NAK")
                # Evidence is BW2300; BW2750 uses the session alphabet via for_bw.
                if self._send_burst(VF.SESSION_LINK_SETUP_NAK):
                    self._setup_read = max(1, self._setup_read - 1)
                    self.io.log("taking a clean resend at any level; NAKing a failed "
                                f"one at level {self._setup_read} or above")
                self._reset_over_search()
            elif VF.is_link_setup(frame.frame_bytes):
                if frame.quality is not None:
                    self._report_snr(frame.quality)
                self._take_link_setup(bytes(frame.frame_bytes))
            else:
                self._ov_buf = after
                self._ov_start = buf_start + len(buf) - len(after)
                self._ov_due = _next_scan(len(self._ov_buf), _OVER_NEED,
                                          _OVER_TURNAROUND_STEP)
                return
            # _heard restarts on unkey, even for a refused ACK. Suppress only
            # brackets overlapping this read; a fresh retry may need that route.
            self._stream_link_setup_at = self._heard
            return
        state = _window_state(mag, r)
        if state is _UNKNOWN:
            # The frame is whole and what follows it does not say yet whether the
            # peer has finished. Waiting is bounded by the reading itself — at
            # `_PROBE_COLS` the structure decides — and it is the difference
            # between answering a window and answering the first block of one
            # [see _window_state]. On the FINE grid while it lasts: the buffer is
            # long by now and the standing schedule is half a second, which would
            # spend a whole block of turnaround waiting for 341 ms of columns.
            self._ov_due = len(self._ov_buf) + _OVER_TURNAROUND_STEP
            return
        self._note_frame_end(len(buf) - len(_after_frame(buf, mag, r)), len(buf), audio_at=audio_at)
        previous_open = getattr(self, '_window_read_open', False)
        self._window_read_open = True
        try:
            answered = self._answer_data_over(buf, hold=state is _KEYING)
        finally:
            self._window_read_open = previous_open
            self._decode_context = None
        if not answered:
            return
        if self._held_answer is None:
            self._reset_over_search()    # consumed, and we have just transmitted
            return
        # Nothing was keyed, so the audio behind the over we just read is still
        # the peer's and still arriving — the second over of a window it has not
        # unkeyed from. The ordinary carry would leave the FIRST over whole in the
        # buffer for another scan or two, where it reads as the peer repeating
        # itself and would replace the held answer with the one that ends a
        # delivery. So the buffer restarts at the frame's own end, to within the
        # column the alignment was found on.
        self._ov_buf = _after_frame(buf, mag, r)
        self._ov_start = buf_start + len(buf) - len(self._ov_buf)
        self._ov_due = _next_scan(len(self._ov_buf), _OVER_NEED,
                                  _OVER_TURNAROUND_STEP)

    def _stream_over_500(self, samples) -> None:
        seen = (self._front_generation, self._front_heard)
        if self._rx_front is None or getattr(self, '_base_stream_seen', None) == seen:
            self._feed_shared_front(samples)
        self._base_stream_seen = (self._front_generation, self._front_heard)
        if self._read_expected_level(samples):
            return
        if self._retire_ident_500() or self._screen_ident_500():
            return
        self._take_located_500()
        if self._expect_500 and self._base_rx is not None and not self._base_rx.pending:
            rec = _RX500.INDEX_RECORDS.get(self._expect_500)
            frames = 2 if self._peer_pairs_500(self._expect_500) else 1
            span = ((rec.lead + frames * rec.ncols) * rec.dw if rec else
                    (9 + frames * _RX500.NSYM) * _RX500.H)
            if self._front_heard >= _EXPECT_LEAD + span + _RX500._PAD:
                self._expect_500 = 0

    def _screen_ident_500(self) -> bool:
        """A stock ident holds its 750 Hz tone through every mark, so under noise
        it need lock no base record for the readers above to look at it: the
        stream is screened for it twice a second as well. Only an ident the
        band has gone quiet behind is a close; one with an over keyed right
        behind it is an identification mid-link."""
        if self.state != VaraState.CONNECTED or self._front_heard < self._ident_screen_at:
            return False
        self._ident_screen_at = self._front_heard + MK.FS // 2
        raw = self._front_raw
        x = raw.raw[max(0, self._front_heard - raw.origin - 6 * MK.FS):self._front_heard - raw.origin]
        quiet = int(.75 * MK.FS)
        if len(x) <= quiet or np.mean(x[-quiet:] ** 2) > _IDENT_QUIET * np.mean(x ** 2):
            return False
        return self._read_ident_500(self._front_heard)

    def _read_ident_500(self, end) -> bool:
        # A VARA HF closing ident can lock a base record under noise, from inside
        # its 3.25 s: it is read as the ident, from far enough back to hold all
        # of it, and is never asked for as an unread over.
        raw = self._front_raw
        if not self._peer_ident(raw.raw[max(0, end - raw.origin - 6 * MK.FS):end - raw.origin]):
            return False
        self._took_peer_ident()
        return True

    def _retire_ident_500(self) -> bool:
        """A record whose decode is still running is screened for the ident each
        callback, not after a failing decode has run its budgeted steps."""
        if self._base_rx is None or not self._base_window_owned():
            return False
        for over in self._base_rx.pending[:]:
            if over.work is not None and self._read_ident_500(self._front_heard):
                self._base_rx.retire(over)
                return True
        return False

    def _take_located_500(self) -> bool:
        if not self._base_window_owned():
            self._base_ready.clear()
            return False
        while self._base_ready:
            over = self._base_ready.pop(0)
            if over.generation != self._front_generation:
                continue
            if not over.frames:
                continue
            if self._front_heard - max(over.end, over.decision) > MK.FS:
                continue
            result = getattr(over, 'result', None)
            observations = (result.observations if result is not None
                            and any(f.origin is not None for f in over.frames) else ())
            broadcast = any(_BEACON.is_broadcast_frame(frame) for frame in over.frames)
            if not broadcast:
                raw = self._front_raw
                delay = _shift500.DELAY if self._base_shift.hz else 0
                start = max(raw.origin, over.candidate.start - delay - _OVER500_LEAD)
                end = min(raw.samples, over.end - delay + _OVER500_TAIL)
                x = raw.raw[start - raw.origin:end - raw.origin]
                if self._read_ident_500(end):
                    self._base_rx.history = [o for o in self._base_rx.history if o is not over]
                    return True
            decisions = self._gate_receive_attempt(observations,
                lambda over=over: self._resume_located_500(over))
            if decisions is None:
                return self._pending_receive is not None
            if 'X' in decisions and (self._covered_observations(observations)
                                      or self._admission_decisions):
                self._rx_read = (observations[0].origin.level, None)
                bodies = self._span_data_bodies(observations, decisions,
                    _phy.base_non_data_origins(over.frames),
                    matches=self._resend_matches(observations[0].origin.level)
                        or over.result.complete and all(f.crc_ok for f in over.result.data_frames)
                        and self._previous_base_retry_rate(observations[0].origin.level))
                self._holds_envelope = 'double' if len(bodies) > 1 else 'single'
                return self._accept_data_over(np.zeros(0), bodies, False,
                    (self._peer_run_500, self._peer_paired_500, self._peer_over_state))
            if broadcast:
                self._base_rx.history = [item for item in self._base_rx.history if item is not over]
                self.io.log('rx KISS broadcast while linked — not session DATA; not answering')
                continue
            if self._expect_500 and over.result.complete:
                count = 'two frames' if len(over.frames) == 2 else 'one frame'
                where = ('where it was due' if over.candidate.level == self._expect_level
                         else f'while level {self._expect_level} was predicted')
                self.io.log(f"rx {self.called}'s over at level {over.candidate.level} "
                            f"{where}, {count} located on the receive stream")
                self._expect_500 = 0
                self._expect_tried = {}
            if any(f.crc_ok for f in over.frames):
                sn = _RX500.quality(x)
                for frame in over.frames:
                    if frame.crc_ok:
                        frame.quality = sn
            # A high speed capable sender keys two frames a burst at the top
            # level only, "no frame at any other level is long" (GEARSHIFT-
            # OBSERVED §5): a weak read of a level-1 over that took it for a
            # pair answered frame 10 to a single over it had read, and the
            # sender queried it until it closed (simulated air, -17 dB).
            if (over.pair and not over.result.complete and over.frames[0].crc_ok
                    and not self._link_high_speed
                    and over.end <= self._front_heard
                    and not any(f.crc_ok for f in over.frames[1:])):
                body = bytes(over.frames[0].frame_bytes[:-2])
                if body not in self._keyed_bodies:
                    self._answer_pair_loss_500(over.frames[0], body)
                    self._peer_turn_proven = self.turn == _TURN_PEER
                    return True
            self._resend_decoded = over.result
            try:
                self._note_frame_end(over.end - delay, self._front_heard,
                                     audio_at=self._front_audio_at)
                taken = self._answer_data_over(x)
            finally:
                self._resend_decoded = None
            if any(f.crc_ok for f in over.frames) and self.turn == _TURN_PEER:
                self._peer_turn_proven = True
            if taken:
                return True
        return False

    def _resume_located_500(self, over):
        self._base_ready.insert(0, over)
        return self._take_located_500()

    def _peer_ident(self, x) -> bool:
        # Noise behind the last letter can read as one more dit.
        peer = self.caller if self.role == "responder" else self.called
        heard = _phy.ident(x)
        return heard is not None and heard.startswith(VF.normalize_callsign(peer).split("-")[0])

    def _took_peer_ident(self) -> None:
        # VARA HF keys its CW ident behind every close, and a caller that gives up
        # on its link keys only the ident.
        # A VARA HF caller reports the link closed behind the closer's ident, CHAT
        # ON and OFF (P0 item7 called-disc): at either end, at every bandwidth,
        # the link is closed.
        peer = self.caller if self.role == "responder" else self.called
        self.io.log(f"rx {peer}'s CW ident — it has closed the link")
        self._disconnected()

    def _answer_pair_loss_500(self, frame, body):
        self._close_echo_window()
        self._peer_poll_at = None
        self._rx_read = (frame.level, getattr(frame, 'quality', None))
        self._note_peer_window(frame.level, [body], False, False)
        self._peer_over += 1
        self._received_data_phase()
        self._deliver([body])
        self._rx_window.W.limited_pair = True
        self._perform_rx_actions(self._receive_window_event('X'))
        self._perform_rx_actions(self._receive_window_event('E'))

    def _unread_over_500(self) -> bool:
        if (not self._base_window_owned() or self._owed_recovery
                or self._answer_owed is None or self._base_rx is None):
            return False
        unread = any(o.refined_score >= _UNREAD_LOCK and o.candidate.level == 4
                   and not o.result.complete
                   and not (o.pair and o.frames and o.frames[0].crc_ok)
                   and 0 <= self._front_heard - o.end <= _OVER500_CARRY
                   for o in self._base_rx.history + self._base_rx.pending)
        if unread:
            self._received_data_phase()
            self.io.log(f"an over of {self.called}'s was on the air and nothing read it "
                        "— asking for it, not acknowledging")
        return unread

    def _read_expected_level(self, samples) -> bool:
        """The peer's next over on a high speed capable link, read above 4 at our
        requested level first, then at lower retry levels. True when it was taken.

        Found by decoding, not by reference columns, which the tone and OFDM
        rows do not have; the decoder places the burst itself, and finds one
        only once it is whole. An over is answered once every frame it holds is
        in: a single QAM frame is held until its pilots say whether a second
        runs on behind it  [see arq.phy.second_frame], which overrules the
        prediction  [see _peer_doubles] either way. A burst that did not read
        clean, or a double still short of its second frame when the window is
        full, draws our NAK  [see _irs_nak] and never a continue. A window
        that holds nothing slides on behind the peer's retry  [see
        _fall_expected]."""
        if not self._lv_armed or self.turn == _TURN_OURS:
            return self._pending_receive is not None
        samples = np.asarray(samples, np.float64)
        now = time.monotonic()
        if self._lv_t0 is None:
            self._lv_t0 = self._lv_seen = now - len(samples) / MK.FS
        self._lv_credit = min(_EXPECT_CREDIT,
                              self._lv_credit + _EXPECT_SHARE * (now - self._lv_seen))
        self._lv_seen = now
        if not len(self._lv_buf):
            self._lv_start = self._capture_start
        self._lv_buf = np.concatenate([self._lv_buf, samples])
        self._lv_heard += len(samples)
        self._track_emission()
        if self._pending_receive is not None:
            return True
        incomplete_end = False
        if self._current_lv_pending() is not None:
            unkeyed = self._lv_end_evidence(self._lv_pending)
            fell = self._lv_fell
            incomplete_end = (self._lv_pending_activity is not None and (unkeyed or
                fell is not None and (fell + _EDGE_BLOCKS) * _EXPECT_STEP
                    >= self._lv_pending_activity
                and self._lv_heard >= (fell + _EDGE_BLOCKS) * _EXPECT_STEP))
            if self._lv_pending_deadline is not None and self._lv_heard >= self._lv_pending_deadline:
                self._lv_armed = False
                self._irs_nak(self._lv_pending)
                self._lv_restart()
                self._reset_over_search()
                return True
        if incomplete_end:
            self._lv_ended = True
        if self._lv_await_end and _phy.emission_ended(self._lv_buf, self.bw,
                                                      self._expect_level):
            self._lv_await_end, self._lv_ended = False, True
        if len(self._lv_buf) < self._lv_due:
            return False
        ended = self._lv_ended
        head_ready = (self._peer_double_verdict() == 'CERTAIN'
                      and not self._lv_registered
                      and self._lv_first is not None
                      and self._lv_heard >= self._lv_first * _EXPECT_STEP
                          + _phy.burst_samples(self.bw, self._expect_level))
        if self._lv_credit < (0 if ended or self._lv_found else _EXPECT_RESERVE):
            return False
        if not ended and (now < self._lv_next and not head_ready
                          or now - self._lv_t0 - self._lv_heard / MK.FS > _EXPECT_BEHIND
                          or not self._lv_found and not head_ready
                          and self._lv_heard // _EXPECT_STEP < self._lv_hold):
            return False
        self._lv_ended = self._lv_found = False
        window = self._expected_window_samples()
        if (drop := len(self._lv_buf) - window) > 0:
            self._lv_buf = self._lv_buf[drop:]
            self._lv_start += drop
            if self._lv_quiet is not None:
                self._lv_quiet += drop
                if self._lv_quiet >= window and not self._fall_expected():
                    return False
        buf = self._lv_buf
        self._lv_due = len(buf) + (1 if head_ready else _EXPECT_STEP)
        # Leading silence behind our unkey does not exhaust the peer's window.
        onset = 0 if self._lv_first is None else self._lv_first * _EXPECT_STEP
        whole = self._lv_quiet is None and self._lv_heard - onset >= window
        heard = self._lv_heard
        fresh, self._lv_judged = heard - self._lv_judged, heard
        under = heard - self._lv_under
        if ended or whole or under >= _phy.LONGEST_BASE[self.bw]:
            self._lv_under = heard
        else:
            under = 0
        read = None
        ownership = {'expect_pair': self._peer_pairs_500} if self.bw == '500' else {}
        levels = ((self._lv_pending.level,) if self._lv_pending is not None
                  and self._lv_possible_nonqam(self._lv_pending.level) else self._read_levels())
        for level in levels:
            got = _phy.decode_level(buf, self.bw, level, fresh, under,
                                    self._peer_hz, context=self.capture_context(self._lv_start),
                                    receive_observations=self.receive_context is not None,
                                    **ownership)
            if got is None:
                continue
            if got.frames and not got.lost:
                read = got
                break
            # A tone-family candidate can report a lost burst on an OFDM over;
            # a later candidate may still read that over clean.
            read = read or got
        return self._take_expected_read(read, buf, now, ended, whole, heard,
                                        onset, window, incomplete_end)

    def _take_expected_read(self, read, buf, now, ended, whole, heard,
                            onset=0, window=None, incomplete_end=False):
        window = self._expected_window_samples() if window is None else window
        if read is not None and not read.acquired:
            read = None
        if read is not None:
            decisions = self._gate_receive_attempt(read.observations,
                lambda: self._take_expected_read(read, buf, now, ended, whole, heard,
                                                 onset, window, incomplete_end))
            if decisions is None:
                return self._pending_receive is not None
            if 'X' in decisions and (self._covered_observations(read.observations)
                                      or self._admission_decisions):
                self._rx_read = (read.level, None)
                bodies = self._span_data_bodies(read.observations, decisions,
                    read.non_data_origins, matches=self._read_matches(read))
                self._holds_envelope = 'double' if len(bodies) > 1 else 'single'
                self._accept_data_over(buf, bodies, False,
                    (self._peer_run_500, self._peer_paired_500, self._peer_over_state))
                self._lv_restart()
                self._reset_over_search()
                return True
            if read.broadcast or not self._read_matches(read):
                read = None
        if read is None and self._current_lv_pending() is not None:
            read = replace(self._lv_pending, end=(None if self._lv_pending.end is None
                           else self._lv_pending.end - heard + len(buf)))
        if read is not None:
            self._holds_envelope = _phy.burst_extent(buf, self.bw, read.level)
        doubles = self._peer_double_verdict(
            level=read.level if read is not None else self._expect_level) == "CERTAIN"
        unkey_pending = False
        if read is not None and read.located == 1:
            second = _phy.second_frame(buf, self.bw, read.level)
            absolute = replace(read, end=(None if read.end is None
                                          else heard - len(buf) + read.end))
            unkeyed = self._lv_end_evidence(absolute)
            possible = self._lv_possible_nonqam(read.level)
            unkey_pending = (not read.lost and second is not True
                             and (possible or not self._peer_may_double()) and not unkeyed)
            undecided = doubles or self._peer_may_double() and not (
                unkeyed if possible else ended)
            doubles = doubles or (undecided if second is None else second)
        incomplete = (read is not None and self._lv_pending_activity is not None
                      and (read.end is None or self._lv_pending_activity
                           > heard - len(buf) + read.end + _EDGE_BLOCKS * _EXPECT_STEP))
        unkey_pending = unkey_pending or incomplete
        self._lv_next = now + _EXPECT_EVERY
        self._lv_credit -= time.monotonic() - now
        if read is None:
            # An end read before the quiet behind the burst can judge it.
            self._lv_await_end = ended and self.bw == "500"
            if whole:
                self._fall_expected()
            return False
        if ((unkey_pending or read.located < 1 + doubles) and not whole and not incomplete_end
                or self._lv_registered and (read.lost or read.located < 1 + doubles)
                and self._certain_companion_pending()):
            # Register the decoded head without answering a partial over. The
            # whole-over callback still receives both frames when they arrive.
            self._lv_found = True
            if self._lv_pending is None:
                self._lv_pending = replace(read, end=(None if read.end is None
                                           else heard - len(buf) + read.end))
                self._lv_pending_deadline = onset + window
            if read.frames and not read.lost and not self._lv_registered:
                limited = self._peer_run_500, self._peer_paired_500, self._peer_over_state
                self._level_read = read
                try:
                    bodies = self._peer_data_over(buf)
                finally:
                    self._level_read = None
                if bodies:
                    self._lv_registered = len(bodies)
                    self._lv_registered_end = (None if read.end is None else
                                              heard - len(buf) + read.end)
                    self._accept_data_over(buf, bodies, True, limited)
            # False means the whole over has not been taken yet. In particular,
            # callers feeding until True must keep supplying the companion.
            return False
        if read.lost and self.bw == "500" and not whole and not _phy.emission_ended(
                buf, self.bw, read.level):
            # A BW500 base over under 4 locates as a failed tone burst while
            # it is still arriving; whole, the base read takes it. AA5AF's
            # level-1 greeting, 40 m 2026-09-27 08:21Z, drew our NAK 0.2 s
            # before it ended. Read again once the channel is quiet: this
            # waited for a base over's length behind our unkey, and the NAK
            # went 0.9-1.1 s behind the peer's over where a VARA HF caller's goes
            # 0.2-0.3 s behind (2026-10-21).
            self._lv_found = self._lv_await_end = True
            return False
        self._lv_armed = False
        if unkey_pending or read.lost or read.located < 1 + doubles:
            self._irs_nak(read)
        else:
            self.io.log(f"rx {self.called}'s over at level {read.level} (asked "
                        f"{self._expect_level})" + (", two frames" if len(read.frames) > 1
                                                   else ""))
            self._level_read = read
            try:
                self._answer_data_over(buf)
            finally:
                self._level_read = None
        self._lv_restart()
        self._reset_over_search()
        return True

    def _current_lv_pending(self) -> _phy.LevelRead | None:
        # A retained head decoded before a decoder reset is a stale result; it
        # owes neither a NAK nor a window position.
        pending = self._lv_pending
        if pending is not None and not all(self.origin_is_current(o.origin)
                                           for o in pending.observations):
            self._lv_pending = self._lv_pending_deadline = None
            self._lv_pending_activity = None
        return self._lv_pending

    def _lv_possible_nonqam(self, level: int) -> bool:
        row = _OFDM.ROWS.get((int(self.bw), level))
        return (self._peer_double_verdict(level=level) == 'POSSIBLE'
                and (row is None or not row.qam))

    def _lv_end_evidence(self, read: _phy.LevelRead) -> bool:
        if not np.any(self._lv_buf):
            return True
        if read.end is None:
            return False
        origin = self._lv_heard - len(self._lv_buf)
        tolerance = _EDGE_BLOCKS * _EXPECT_STEP
        start = read.end - _phy.burst_samples(self.bw, read.level)
        falls = [at for at in self._lv_falls if at * _EXPECT_STEP + tolerance < start]
        quiet = ((falls[-1] + _EDGE_BLOCKS) * _EXPECT_STEP if falls else
                 0 if origin == 0 else None)
        boundary = read.end
        if self._peer_may_double() and not self._lv_possible_nonqam(read.level):
            boundary += (_phy.burst_samples(self.bw, read.level, 2)
                         - _phy.burst_samples(self.bw, read.level))
        floor, activity = _phy.head_end_evidence(self._lv_buf, self.bw, read.level,
            head_end=read.end - origin, quiet_start=None if quiet is None else quiet - origin,
            boundary=boundary - origin, tolerance=tolerance)
        if activity is not None:
            self._lv_pending_activity = max(self._lv_pending_activity or 0, origin + activity)
        rose = self._lv_rose
        later = rose is not None and rose * _EXPECT_STEP > start
        fell = self._lv_fell
        edge = (fell is not None and abs(fell * _EXPECT_STEP - read.end) <= tolerance
                and self._lv_heard >= (fell + _EDGE_BLOCKS) * _EXPECT_STEP)
        return not later and (edge or floor)

    def _read_levels(self) -> tuple[int, ...]:
        """Where the peer's next over is decoded above 4: our prediction, then,
        in a wideband recovery, where each known sender's ladder stands at this
        point. A reference implementation's ladder (xara keys the same) and
        the reported steep one; a sender that keys neither is not searched for."""
        levels = (self._expect_level,)
        if self._rx_resend is not None and self.bw != "500" and self._link_high_speed:
            levels += tuple(_resend_level(self.bw, *self._rx_resend, steep=steep)
                            for steep in (False, True))
        bank = banks.current()
        return tuple(level for level in dict.fromkeys(levels)
                     if level > 4 and (bank is banks.BUILTIN or bank.covers(self.bw, level)))

    def _lower_retry(self, level: int) -> bool:
        """On a wideband high speed link whose first failure was above 4,
        admit a clean lower retry above 4 only at a current candidate, or at
        any level 1-4 below that first failure."""
        return (self.bw != "500" and self._link_high_speed
                and self._rx_resend is not None and self._rx_resend[0] > 4
                and 1 <= level < self._rx_resend[0]
                and (level <= 4 or level in self._read_levels()))

    def _resend_matches(self, level: int) -> bool:
        # The initial caller-side greeting may ignore the setup's predicted
        # retry level. Other receive turns still obey their requested ladder.
        return (self._rx_window.before_data and self._first_over_owed()
                or self._rx_resend is None
                or level == self._expect_level)

    def _read_matches(self, read: _phy.LevelRead) -> bool:
        """:meth:`_resend_matches`, or a complete clean retry at an earlier
        candidate or a level admitted by :meth:`_lower_retry`. A sender that
        missed our NAK keys the level it was keying: VA2OPS, 2026-11-08, sent its
        level-6 over again behind our NAK of it, predicting 5, read clean on the
        tone family's other row. A VARA HF receiver refuses every off-level
        resend (2026-10-20 ladders); above 4 we read only where a known sender
        keys."""
        clean = bool(read.frames) and not read.lost
        return (self._resend_matches(read.level)
                or (read.level in self._rx_retry_rates or self._lower_retry(read.level))
                and clean)

    def _previous_base_retry_rate(self, level: int) -> bool:
        """A peer may miss a NAK and retain an earlier requested retry rate.

        Only complete CRC-clean base DATA uses this exception; wide links must
        also be speed limited. Failed candidates cannot advance a ladder.

        Under a predicted high-speed retry any base level is the retry: VA2OPS,
        2026-11-08, answered our NAK of a level-6 over, predicting 5, with
        clean retries at level 4 and then level 1, and the frame is what it is.
        """
        if ((self.bw != '500' and (self.bw not in ('2300', '2750') or self._link_high_speed))
                or self._rx_resend is None or not 1 <= level <= 4):
            return False
        if self._expect_level > 4:
            return True
        start, failures = self._rx_resend[:2]
        return (level in self._rx_retry_rates
                or any(level == _resend_level(self.bw, start, failures[:n])
                       for n in range(len(failures))))

    def _advance_resend(self, *, missing: bool) -> None:
        if self._rx_resend is None:
            self._rx_retry_rates = set()
            run = (_climbed(self._rx_climb, self._expect_level)[0]
                   if self._link_high_speed and self.bw != "500" else None)
            self._rx_resend = (self._expect_level, (), run)
            self._rx_climb = (0, None)
        # A query can replace an unheard direct-NAK step in _rx_resend.
        # Preserve both known ladders in case the peer missed our NAK.
        self._rx_retry_rates.update(self._read_levels())
        self._rx_retry_rates.add(self._expect_level)
        start, failures, run = self._rx_resend
        self._rx_resend = (start, failures + (missing,), run)
        self._expect_level = _resend_level(self.bw, *self._rx_resend,
                                          steep=bool(self._peer_steep))
        self._rx_retry_rates.add(self._expect_level)
        self._rx_failed, self._lv_prompt = True, True
        self._lv_quiet = None
        self._next_500 = min(self._expect_level, 4)
        if self.bw == "500" and self.role == "initiator":
            self._expect_500, self._expect_tried = self._next_500, {}

    def _invalidate_receive_decoders(self):
        self._pending_receive = None
        # The streaming locator captures its epoch for resumable work; a
        # fallback reset must discard that work before advancing the epoch.
        if getattr(self, '_base_rx', None) is not None:
            self._reset_shared_front()
        else:
            self._decoder_epoch += 1

    def _lv_restart(self) -> None:
        self._invalidate_receive_decoders()
        self._lv_start = self._capture_start
        self._lv_buf, self._lv_heard = np.zeros(0), 0
        self._lv_env, self._lv_env0, self._lv_band = np.zeros(0), 0, None
        self._lv_first: int | None = None   # blocks: the rise a burst was keyed at
        self._lv_hold = 0                   # ... and where it has ended by
        self._lv_falling = self._lv_ended = False
        self._lv_rose: int | None = None    # the first rise since an end latched
        self._lv_fell: int | None = None    # ... and that end
        self._lv_falls: list[int] = []
        self._lv_judged = 0                 # audio heard when the last decode ran
        self._lv_under = 0                  # ... that looked under level 5
        self._lv_t0: float | None = None    # the clock the audio heard began at
        self._lv_seen = 0.0                 # the clock the last audio came at
        self._lv_credit = _EXPECT_CREDIT    # seconds of decoding in hand
        self._lv_found = False              # the last decode found a burst still arriving
        self._lv_registered = 0             # prefix already fed to W from this decoder buffer
        self._lv_registered_end = None      # its decoded end on the _lv_heard sample grid
        self._lv_pending: _phy.LevelRead | None = None
        self._lv_pending_deadline: int | None = None
        self._lv_pending_activity: int | None = None
        self._lv_await_end = False          # ... unread, and is read again once the channel is quiet

    def _track_emission(self) -> None:
        """The expected row's band power behind our unkey, a block at a time.
        A rise holds the cadence's decodes off until a burst keyed there has
        had time to end: a decode inside it cannot read it, and costs the poll
        that would see its end. A fall behind a burst's length of power
        latches a decode at once, a burst's length on from the rise it began
        at and from the last end latched: a band keyed short and often, or
        hovering at the fall, would otherwise latch one every block. Neither
        edge is judged against a floor,
        which our receiver's mute residue after a keying pins 30-50 dB under
        the band, nor across the passband, where a 500 Hz burst a few dB over
        the band falls 1-3 dB at its end."""
        step, m = _EXPECT_STEP, _EDGE_BLOCKS
        band = _ROW_BANDS.get((int(self.bw), self._expect_level))
        if band is None:
            return
        start = self._lv_heard - len(self._lv_buf)
        first = -(-start // step)
        if band is not self._lv_band:
            self._lv_band, self._lv_env, self._lv_env0 = band, np.zeros(0), first
        elif self._lv_env0 < first:
            self._lv_env = self._lv_env[first - self._lv_env0:]
            self._lv_env0 = first
        e0, have, done = self._lv_env0, self._lv_env0 + len(self._lv_env), self._lv_heard // step
        if done <= have:
            return
        blocks = self._lv_buf[have * step - start:done * step - start].reshape(-1, step)
        env = self._lv_env = np.concatenate(
            [self._lv_env, (np.abs(np.fft.rfft(blocks, axis=1)[:, band]) ** 2).sum(1)])
        frame = _phy.burst_samples(self.bw, self._expect_level) // step
        span = -(-_phy.burst_samples(self.bw, self._expect_level,
                                     self._receive_frame_count(self._expect_level)) // step) + 1
        for n in range(have + 1, done + 1):
            at = n - m
            if at < e0:
                continue
            ahead = env[at - e0:n - e0].mean()
            behind = env[max(at - m, e0) - e0:at - e0]
            if (behind.size or at == 0) and ahead > 2 * (behind.mean() if behind.size else 0):
                if self._lv_rose is None:
                    self._lv_rose = at
                if self._lv_first is None or at >= self._lv_hold:
                    self._lv_first = at
                if at <= self._lv_first + _EXPECT_LEAD // step:
                    self._lv_hold, self._lv_ended = at + span + 2 * m, False
            if at - frame >= e0:
                burst = env[at - frame - e0:at - e0].mean()
                falling = bool(burst > 0 and burst >= 2 * ahead)
                if (falling and not self._lv_falling
                        and all(n is None or at - n >= frame - 2 * m
                                for n in (self._lv_rose, self._lv_fell))):
                    self._lv_ended, self._lv_fell, self._lv_rose = True, at, None
                    self._lv_falls.append(at)
                self._lv_falling = falling

    def _irs_nak(self, read: _phy.LevelRead) -> None:
        if not self._resend_matches(read.level):
            return
        self._rx_read = (read.level, read.quality)
        self._rx_nak_form = 'crc'
        self._owed_recovery = False
        self._over_answer = None
        self._held_answer = None
        self._holds_asked_from = read.level
        self._received_data_phase()
        if self._rx_window.W is None:
            self._perform_rx_actions(self._receive_window_event('X', level=read.level,
                verdict='CERTAIN' if read.located > 1 else self._peer_double_verdict()))
        elif None not in self._rx_window.W.frames:
            self._perform_rx_actions(self._receive_window_event('X'))
        self._perform_rx_actions(self._receive_window_event('E'))

    def _fall_expected(self) -> bool:
        self._lv_quiet = 0
        self._lv_armed = bool(self._read_levels())
        return self._lv_armed

    def _reset_peer_holds(self, *, confirmed: bool = False) -> None:
        """Start a counting epoch; peer evidence alone clears the upper bound."""
        self._holds_epoch = 0
        self._hold_answered = None
        if confirmed:
            self._holds_any = 0
            self._holds_nak_sent = False
            self._holds_nak_double = self._holds_retry_double = False
            self._holds_nak_level = self._holds_retry_level = None
            self._holds_envelope = "inconclusive"
            self._holds_asked_from = None
            self._hold_window = None
            self._last_hold_window = None



    def _note_peer_window(self, level: int, bodies: list[bytes], repeat: bool,
                          hold: bool) -> None:
        if self._rx_window.W is None:
            asked = self._expect_level if self._link_high_speed or self.bw != '500' else self._next_500
            after_nak = self._holds_nak_sent
            retry_double, retry_level = self._holds_nak_double, self._holds_nak_level
            envelope = self._holds_envelope
            if after_nak or level != asked or (self._holds_asked_from is not None
                    and level == asked and level != self._holds_asked_from):
                self._reset_peer_holds(confirmed=True)
            self._holds_retry_double = after_nak and retry_double
            self._holds_retry_level = retry_level
            self._holds_envelope = envelope
            self._hold_window = object()
        self._peer_hint = _phy.fit_hint(bodies[-1][-1])
        self._peer_compressed = bool(bodies[-1][-1] & COMP.TEXT_FLAG)

    def _note_incomplete_double(self, frames=(), *, pair=False, level=None) -> None:
        w = self._rx_window.W
        self._holds_nak_double = bool(pair or w and (w.expected == frozenset((2,))
                                                   or len(w.frames) == 2))
        self._holds_nak_level = self._rx_read[0] if level is None else level

    def _peer_answer_keyed(self, frame: int) -> None:
        """Count the first keyed hold for this window in the current epoch."""
        if frame != 0:
            if frame == 1:
                self._holds_nak_sent = True
            else:
                self._reset_peer_holds()
            if frame != 1 or self._holds_asked_from is None:
                self._holds_asked_from = ((self._expect_level if self._link_high_speed
                                           or self.bw != "500" else self._next_500)
                                          if frame == 1 else self._rx_read[0])
        else:
            if self.bw != "500":
                self._expect_level = self._rx_read[0]
            if self._hold_window is None or self._hold_window is self._hold_answered:
                return
            if self._peer_compressed:
                self._reset_peer_holds(confirmed=True)
                return
            if self._peer_hint == 2:
                self._reset_peer_holds()
            else:
                self._holds_epoch += 1
            self._holds_any += 1
            self._hold_answered = self._hold_window

    def _peer_double_verdict(self, *, level=None, envelope=None, limited=None) -> str:
        if self._rx_window.no_doubles:
            return 'NONE'
        retry_double = self._holds_retry_double or self._holds_nak_sent and self._holds_nak_double
        if retry_double:
            previous_level = (self._holds_retry_level if self._holds_retry_double
                              else self._holds_nak_level)
            level = self._rx_read[0] if level is None else level
            envelope = self._holds_envelope if envelope is None else envelope
            if previous_level is not None and level <= previous_level:
                return ("NONE" if level < previous_level or
                        level == 1 and envelope == "single" else "POSSIBLE")
        if self.bw == "500" and not self._link_high_speed:
            run, paired, previous = limited or (self._peer_run_500,
                self._peer_paired_500, self._peer_over_state)
            level = self._rx_read[0] if level is None else level
            paired = (previous is not None and previous[0] == level
                      and _phy.fit_hint(previous[1]) != 2 and not previous[1] & COMP.TEXT_FLAG
                      and (run >= _SINGLES_BEFORE_PAIR or paired))
            return "CERTAIN" if paired else "NONE"
        if self._holds_epoch >= _SINGLES_BEFORE_PAIR:
            if self.bw != "500" or self._expect_level == _phy.TOP[self.bw]:
                return "CERTAIN"
        return "POSSIBLE" if self._holds_any >= _SINGLES_BEFORE_PAIR else "NONE"

    def _peer_doubles(self) -> bool:
        """Whether the hold history predicts two frames with certainty."""
        return self._peer_double_verdict() == "CERTAIN"

    def _peer_may_double(self) -> bool:
        return self._peer_double_verdict() != "NONE"

    def _pair_pending_500(self):
        return (self._base_window_owned() and self._base_rx is not None
                and any(over.pair for over in self._base_rx.pending))

    def _peer_pairs_500(self, level) -> bool:
        previous = self._peer_over_state
        if self._link_high_speed:
            return level == self._expect_level and self._peer_doubles()
        return (previous is not None and previous[0] == level
                and _phy.fit_hint(previous[1]) != 2 and not previous[1] & COMP.TEXT_FLAG
                and (self._peer_run_500 >= _SINGLES_BEFORE_PAIR or self._peer_paired_500))

    def _note_peer_500(self, level, bodies):
        same = self._peer_over_state is not None and self._peer_over_state[0] == level
        closes = bool(bodies[-1][-1] & 0x02)
        compressed = bool(bodies[-1][-1] & COMP.TEXT_FLAG)
        if not same or compressed:
            self._peer_run_500, self._peer_paired_500 = 0, False
        if not closes and not compressed:
            self._peer_paired_500 = len(bodies) > 1
            self._peer_run_500 = (0 if len(bodies) > 1
                                  else self._peer_run_500 + 1 if same else 1)
        self._peer_over_state = (level, bodies[-1][-1])

    def _stream_recovery_cue(self, samples) -> bool:
        """The responder's idle on the raw stream while an over of its is
        owed the recovery, answered with `session-over-nak` where a VARA HF caller
        keys it. True when that answer went out.

        The measured form, off VARA HF BW500 links of 2026-09-11: a
        caller that could not read the greeting keys nothing into the over's
        turnaround, the responder idles 1.5 s after its unkey, the caller keys
        this frame 0.242 s after the idle's last sample, and the responder
        re-sends from speed level 1 and climbs — twice, to the symbol. On a
        transport that only brackets the idle is `_read_burst`'s, at whatever
        offset its gate closes on; here the scan that answers it is due at the
        lead itself rather than on the quarter-block grid  [see _OVER_NAK_LEAD_S].
        Owns the idle only while the debt is owed, so every other BW500 idle
        stays the bracket route's.

        A VARA HF station at BW2750 uses the same generated request behind its idle
        after unread DATA (VARA HF recordings 2026-09-16). Its retransmission starts
        at host level 2; the receive search retains that bandwidth's own ladder.
        """
        self._stream_owns_answer = self._owed_recovery
        if not self._owed_recovery:
            self._reset_answer_search()
            return False
        samples = np.asarray(samples, dtype=np.float64)
        if self._ans_skip:
            drop = min(self._ans_skip, len(samples))
            self._ans_skip -= drop
            samples = samples[drop:]
        self._ans_buf = np.concatenate([self._ans_buf, samples])
        if len(self._ans_buf) < self._ans_due:
            return False
        buf = self._ans_buf
        self._ans_buf = buf[-_SESSION_NEED:]
        self._ans_due = _next_scan(len(self._ans_buf), _ANSWER_MIN)
        if (phase := self._peer_answer_query_phase(buf)) is not None:
            self._reset_answer_search(_SESSION_NEED)
            self._took_answer_query(phase, query_start=self._query_start)
            return True
        if self._peer_short_close(buf):
            self._reset_answer_search()
            self._took_peer_close(VF.SESSION_DISCONNECT_REQ_RESPONDER_SHORT.name)
            return True
        if (len(buf) < _SESSION_MIN or not self._peer_responder_idle(
                buf, self._cached_control(buf, band=self._band,
                                 bin_offset=self._grid))):
            return False
        # At BW500 our transmit path supplies most of that lead: keyed at the lead
        # on the stream, the request went out 0.40-0.45 s behind the peer's idle and
        # drew only idles (Pat at 0.6, 2026-10-21)  [see
        # _ANSWER_HELD_S].
        lead = _ANSWER_HELD_S if self.bw == "500" else _OVER_NAK_LEAD_S
        if self._idle_held < lead:
            self._ans_due = len(self._ans_buf) + int((lead - self._idle_held) * MK.FS)
            return False
        self._reset_answer_search(_SESSION_NEED)
        self.io.log(f"rx {self._idle_kind.name} — {self.called} is still "
                    f"transmitting, named {self._idle_held:+.3f} s from its "
                    "last symbol (not progress)")
        return (not self._idle_stale(_GRANT_FRESH_S) and self._a_gap()
                and self._reack(recognized=True))

    def _stream_grant(self, samples) -> bool:
        """Search the raw receive stream for the peer's answer to our turn-request,
        gate or no gate. True when the turn was taken on it.

        THE LAST BURST IN THE CONNECTED STATE THAT AN ENERGY GATE STILL HAD TO
        FIND, and it deadlocked two gateways before this. The connect-response, the
        connected-ack and the DATA over each got a stream route for the same
        reason: the gate opens at 2.0x its tracked floor, which is 6.02 dB, and a
        gateway's burst does not stand that far over the band it arrives in.

        Measured on the 2026-08-23 KB3AC-10 session, against the floor the live
        gate was actually tracking at each changeover: the gateway's three DATA
        overs stand +1.66, +1.02 and +0.90 dB over it and its three answers to our
        turn-requests +1.67, +4.37 and +5.00. Not one of the six could open the
        gate, and replaying that recording through the tool's own segmenter
        produces one bracket in 187 s. The overs still reached the host, because
        `_stream_over` owns them; the turn grants had nowhere to go, and the
        session ended `turn-request unanswered 3x — giving the turn back, 2
        block(s) still queued` with the gateway's answer on the tape.

        On the same tape :meth:`_peer_drained` takes those answers at 30/30 and
        30/31 payload tones, and takes them with anything from 0.00 to 0.60 s of
        their heads cut away — so what was missing was never the recogniser or the
        changeover blackout in front of it. It was that nothing ever ran it.

        Bounded to the window it is asked in: `_TURN_ASKED` marks a DATA
        request, and `_close_asked_at` marks a close request that preserves the
        peer's poll cadence. Both solicit the same named grant; without either
        request the search neither runs nor can accept.

        AND BOUNDED IN AGE. The last-symbol guard below asks whether the frame had
        closed; it cannot ask whether it had closed RECENTLY, and a buffer that
        keeps growing across a whole turnaround holds a burst the peer has since
        keyed over. On 2026-09-03 at 22:01z the grant was named at 120.06 out of
        audio whose newest sample was the peer's next burst, from a poll of its
        own that ended at 119.23 and with the peer keyed again since 119.58: the
        4.4 s DATA over went out across that and the responder read none of it,
        twice that evening. So a grant is refused once it is a block old and the
        buffer is dropped, which asks again on audio recorded since. Across the
        222 grants of those fetches the rule refuses those twelve — every one of them
        followed by an over the peer never logged — and none of the 210 whose over
        it read, which were named 0.00-0.37 s behind the newest audio they were
        found in.
        """
        # Closing asks through the peer's poll cadence without changing the DATA
        # turn state. Its named grant is nevertheless solicited: declining the
        # 32-symbol form here loses it while the 11-symbol grant still closes.
        if self.turn != _TURN_ASKED and self._close_asked_at is None:
            self._reset_grant_search()
            return False
        self._grant_buf = np.concatenate(
            [self._grant_buf, np.asarray(samples, dtype=np.float64)])
        if len(self._grant_buf) < self._grant_due:
            return False
        buf = self._grant_buf
        # Only what cannot yet hold a whole frame is carried forward; everything
        # else has been scored at every alignment it has.
        self._grant_buf = buf[-(_SESSION_NEED - 1):]
        self._grant_due = _next_scan(len(self._grant_buf), _SESSION_MIN)
        # Both answers to a turn-request are read off one transform, for the reason
        # `_stream_answer` takes three off one.
        track = self._cached_control(buf, band=self._band, bin_offset=self._grid)
        granted = VF.SESSION_DRAINED_RESPONDER.name
        # A grant is acted on by keying a 4.4 s DATA over, so it cannot be taken
        # from a buffer too short to hold the frame: `_peer_drained` carries no
        # length guard of its own, and the turnaround grid's first scans come
        # while a 32-symbol answer is still arriving — accepting there keys the
        # over across the tail of a peer that is still transmitting, and a
        # half-duplex peer decodes none of it.
        if len(buf) < _SESSION_NEED or not self._peer_drained(buf, track):
            if not self._peer_responder_release(buf, track):
                return False
            granted = VF.SESSION_TURN_RELEASE_RESPONDER.name
        if wait := self._answer_early():
            self._grant_due = len(self._grant_buf) + wait
            return False
        self._reset_grant_search()
        if (stale := self._grant_held + self._backlog) > _GRANT_FRESH_S:
            self.io.log(f"{granted} named {stale:.2f} s behind the "
                        "newest audio in the buffer — the peer has keyed since, "
                        "so the turn is not taken on it")
            return False
        self._close_echo_window()
        self._turn_granted(buf, granted)
        return True

    def _complete_responder_pair(self, buf, pairs, track, power=None, *, erased_pair=False) -> bool:
        """The whole frame, or behind our own keying the frame with at most three
        leading preamble pairs lost under the transport's echo guard; failing
        both, the 11-symbol frames on their weaker carriers  [see _soft_pairs]."""
        bins, clear, _ = track
        if power is None:
            power = self._cached_power(buf, self._band, self._grid)
        fresh = self._heard <= len(buf)
        cuts = range(4 if fresh else 1)
        if erased_pair or len(pairs) < 7 or exact_control_candidates(
                np.sort(bins[:, :2], axis=1), clear[:, 1],
                np.asarray(pairs)[None, 3:7], [self._peer_shift])[0]:
            for cut in cuts:
                want = pairs[cut:]
                _score, at = _frame_fit(power, want, self._band, self._peer_shift)
                if (at < 0 or at + (len(want)-1)*MK.HOP + MK.STRIDE > len(buf)
                        or cut and at > MK.HOP):
                    continue
                indices = np.rint((at + np.arange(len(want))*MK.HOP + MK._WOFF)
                                  / _ACK_GRID).astype(np.int64)
                if indices[0] < 0 or indices[-1] >= len(bins):
                    continue
                heard = np.sort(bins[indices, :2] - self._peer_shift, axis=1)
                if (np.all(clear[indices, 1] >= _CLEAR_DB)
                        and np.array_equal(heard, np.asarray(want))):
                    self._responder_pair_at = at - cut * MK.HOP
                    return True
                if erased_pair and cut == 0 and len(want) == 8:
                    # +3 dB fading probes: one weak pair hid otherwise exact
                    # wide continues. Seven clear exact pairs separate these
                    # frames (minimum distance six); clear ends bound the loss
                    # to an interior pair.
                    strong = clear[indices, 1] >= _CLEAR_DB
                    exact = np.all(heard == np.asarray(want), axis=1)
                    if strong[0] and strong[-1] and strong.sum() == 7 and np.all(exact[strong]):
                        self._responder_pair_at = at - cut * MK.HOP
                        return True
        for cut in cuts:
            at = self._soft_read(power, pairs, cut)
            if (at is not None and at >= 0 and not (cut and at > MK.HOP)
                    and at + (len(pairs) - cut - 1) * MK.HOP + MK.STRIDE <= len(buf)):
                want = np.asarray(pairs[cut:])
                offsets = np.rint((np.arange(len(want))*MK.HOP + MK._WOFF)
                                  / _ACK_GRID).astype(np.int64)
                indices = round(at / _ACK_GRID) + offsets
                if indices[0] < 0 or indices[-1] >= len(bins):
                    continue
                # The mean weak-carrier score cannot establish a frame whose
                # trailing symbols were never received: eight clean pairs can
                # outvote three silent windows. Echo loss is allowed only at
                # the explicitly cut head, never within the retained frame.
                if not np.all(_control_live(buf, track)[indices]):
                    continue
                heard = bins[indices, :2] - self._peer_shift
                shares = np.any(heard[:, :, None] == want[:, None, :], axis=(1, 2))
                # Noise can replace one of a valid pair's carriers (16 such
                # clear pairs in the 21 accepted noisy ACK fixtures).
                # A clear alternative pair sharing neither carrier contradicts
                # this frame, rather than merely masking its weaker carrier.
                if np.any((clear[indices, 1] >= _CLEAR_DB) & ~shares):
                    continue
                mag, base = _power_rows(power)
                rows = round((at - base) / _ACK_GRID) + offsets
                if rows[0] < 0 or rows[-1] >= len(mag):
                    continue
                selected = mag[rows]
                nb = selected.shape[1]
                cols = want + self._peer_shift - self._band[0]
                if np.any(cols < 0) or np.any(cols >= nb):
                    continue
                weaker = selected[np.arange(len(want))[:, None], cols].min(1)
                # A strong prefix cannot substitute for later pairs whose
                # expected-carrier power has fallen to quiet. Use the existing
                # quiet-power fraction against this frame's median, so steady
                # weak/noisy complete frames retain their soft evidence.
                quiet = weaker <= _QUIET_FRAC * np.median(weaker)
                # A BBS gateway's complete final ACK (2026-10-24 20:44Z) has
                # its first fixed preamble pair 15.8 dB below the frame's
                # median, but both expected carriers still rank first/second.
                # The validated soft fit and live/contradiction checks above
                # remain required. Allow that exact leading preamble evidence;
                # never let a quiet payload or terminal pair borrow its credit.
                fixed_head = np.arange(cut, len(pairs)) < 3
                exact_pair = np.all(np.sort(heard, axis=1) == np.sort(want, axis=1), axis=1)
                if np.any(quiet & ~(fixed_head & exact_pair)):
                    continue
                self._responder_pair_at = at - cut * MK.HOP
                return True
        return False

    def _final_ack_erased_head(self, buf, pairs, track, power) -> bool:
        """A final ACK may lose its first fixed pair away from the echo boundary.

        BBS gateway 2026-10-25 22:30Z: the other ten pairs, including the entire
        callsign/state tail, are exact. Require that evidence plus the existing
        soft-family fit; never forgive a second erasure or a missing tail.
        Only the outstanding final-over path calls this recovery reader.
        """
        at = self._soft_read(power, pairs)
        if at is None or at < 0 or at + (len(pairs)-1)*MK.HOP + MK.STRIDE > len(buf):
            return False
        offsets = np.rint((np.arange(len(pairs))*MK.HOP + MK._WOFF)
                          / _ACK_GRID).astype(np.int64)
        indices = round(at / _ACK_GRID) + offsets
        bins, _, _ = track
        if indices[0] < 0 or indices[-1] >= len(bins):
            return False
        want = np.asarray(pairs)
        heard = np.sort(bins[indices, :2] - self._peer_shift, axis=1)
        if not np.array_equal(heard[1:], want[1:]):
            return False
        if not np.all(_control_live(buf, track)[indices[1:]]):
            return False
        mag, base = _power_rows(power)
        rows = round((at - base) / _ACK_GRID) + offsets
        cols = want + self._peer_shift - self._band[0]
        if (rows[0] < 0 or rows[-1] >= len(mag)
                or np.any(cols < 0) or np.any(cols >= mag.shape[1])):
            return False
        weaker = mag[rows[:, None], cols].min(1)
        quiet = weaker <= _QUIET_FRAC * np.median(weaker)
        return bool(quiet[0] and not np.any(quiet[1:]))

    def _soft_read(self, power, pairs, cut: int = 0) -> int | None:
        """``_soft_pairs`` for one of this link's 11-symbol frames at the peer's
        shift, or None: at BW500, where its floors were measured, and for a
        link whose both callsigns the family is keyed to."""
        if (self.bw != "500" or len(pairs) != VF.CONNECTED_ACK_NSYM
                or self.caller in (CALLER_UNKNOWN, "") or not self.called):
            return None
        at = _soft_pairs(power, pairs, _control_family(self.caller, self.called, self.bw),
                         self._band, self._peer_shift, cut)
        if at is not None and not self._soft_pairs_said:
            self._soft_pairs_said = True
            peer = self.caller if self.role == "responder" else self.called
            self.io.log(f"{peer}'s control bursts read on their weaker carriers — "
                        "their pairs are not reaching us exact")
        return at

    def _take_caller_release(self):
        if self.turn == _TURN_OURS and self._tx_pending is not None:
            # A repeat of the handover our over already answers: the caller
            # re-releases when it misses our ask's answer, and that copy can
            # trail the over it started. The over's own answer settles it.
            self.io.log(f'rx caller handover again — over #{self._over} is out, '
                        'its answer is awaited')
            return
        self.turn = _TURN_OURS
        self._awaiting_caller_confirm = False
        self._initial_answer_turn = False
        self._handed_over = True
        self._released_form = None
        self._owe_nothing()
        self._progressed()
        self.io.log(f'rx caller handover — {self.caller} released the turn')
        if self._close_asked_at is not None or self._close_owed_at is not None:
            self.disconnect(acquire=self._close_asked_at is not None)
            return
        if self._txq:
            self._tx_data_over()
            return
        # A VARA HF station keys control frame 1 into this turnaround and then holds the
        # empty turn on its poll cadence (item7 plain-called-disc, 2026-10-18).
        self._idle_polls = 0
        self._poll_at = time.monotonic() + _IDLE_POLL_S
        if self._tx_control_burst(1):
            self.io.log('nothing queued — holding the turn')

    def _hold_released_turn(self):
        self.turn = _TURN_OURS
        self._awaiting_caller_confirm = False
        self._initial_answer_turn = False
        self._handed_over = True
        self._released_form = None
        self._owe_nothing()
        self._progressed()
        if self._close_owed_at is not None:
            self.disconnect()
            return
        self._idle_polls = 0
        self._poll_at = time.monotonic() + _HOLD_FIRST_POLL_S
        self.io.log(f'rx {self.caller} handed over an empty turn — holding it, '
                    f'{len(self._txq)} block(s) queued')
        if self._txq:
            # A chat caller may want the turn straight back  [_F20_REASK_S]; its
            # request is granted and our ask waits for its release.
            self._ask_held_turn(behind=_F20_REASK_S if self.chat else 0.0)

    def _keep_audio_behind_hand_back(self, buf, end: int) -> None:
        """Keep what the stream holds past a hand-back we now hold, and heard
        since our last unkey. A caller asks straight behind its release, 0.016 s
        on; named with the ask's head already read, the hand-back's reset dropped
        it and the ask went unheard (Kestrel pair, 2026-11-10, both kk3m seeds)."""
        if self._holding_idle():
            self._ans_buf = buf[max(0, end, len(buf) - self._heard):]

    def _notify_received_over_acknowledged(self):
        # Local owner fence only: successful final ACK and completed unkey.
        # This is not proof that the peer received our acknowledgement.
        notify = getattr(self.io, 'received_over_acknowledged', None)
        if notify is not None:
            notify()

    def _reanswer_over(self, *, query_phase=None, query_start=None) -> None:
        self._rx_query(phase=query_phase, query_start=query_start)

    def _answer_caller_query(self, kind, *, query_phase=None, query_held=0.0,
                             query_start=None) -> None:
        if (self.state != VaraState.CONNECTED or self._tx_pending is not None
                or self._close_asked_at is not None
                or self.turn not in (_TURN_PEER, _TURN_ASKED)):
            return
        # The setup reply keeps its named idle waveform for its own G's
        # unread debt only. An open DATA window must end on Q first.
        if self._setup_query_pending():
            if kind is VF.SESSION_INTERMEDIATE_ANSWER_QUERIES[0]:
                self._answer_setup_query()
            return
        if self._rx_window.A is None and self._rx_window.W is None:
            if self._query_data_due or self._first_over_owed():
                self._grant_rx_window()
            else:
                if kind is VF.SESSION_INTERMEDIATE_ANSWER_QUERIES[0]:
                    self._answer_setup_query()
                return
        self._rx_query(phase=query_phase, query_start=query_start)
        if (self.role == 'responder' and self._ask_owed and self._txq
                and self._answer_owed == _OWED_RELEASE
                and self._over_answer == ('control', 0)):
            remaining = max(0.0, _IDLE_ANSWER_S - query_held - self._backlog)
            self._query_ask_until = (time.monotonic() + remaining,
                                     self._heard + remaining * MK.FS)

    def _ask_to_close(self) -> None:
        if (self._close_owed_at is not None
                and time.monotonic() - self._close_owed_at >= _CLOSE_WAIT_S):
            self.disconnect()
            return
        if self._host_ask_blocked():
            if self._close_owed_at is None:
                self._close_owed_at = time.monotonic()
            return
        self._close_owed_at = None
        self._close_asked_at = time.monotonic()
        self._poll_at = None
        if self.role == "responder" and (self.bw != "500"
                                         or self._released_form not in ('grant', 'idle')):
            # A VARA HF answerer asks to close with the 17-symbol request at BW500
            # (item7 48.76) and, whatever it last handed over with, the 32-symbol
            # one at BW2300 and BW2750, where the caller's
            # control frame 1 is the go-ahead.
            asked = self._send_burst(VF.SESSION_TURN_REQUEST_RESPONDER_SHORT if self.bw == "500"
                                     else VF.SESSION_TURN_REQUEST_RESPONDER)
        else:
            asked = self._tx_control_burst(0)
        if asked:
            self._close_asks += 1
            if self._close_asks == _TURN_MAX_ASK:
                self._close_answer_by = time.monotonic() + _CLOSE_ASK_REPEAT_S
            if self.role == "responder" or self.turn == _TURN_OURS:
                self.turn = _TURN_ASKED
            peer = self.caller if self.role == "responder" else self.called
            self.io.log(f"disconnecting — asked {peer} for the turn to close in")

    def _caller_holds_released_turn(self) -> bool:
        return (self._released_form in ('f13', 'f20', 'grant', 'idle') and self.turn != _TURN_OURS
                and self._tx_pending is None and not self._initial_answer_turn)

    def _caller_holds_control(self, frame: int) -> None:
        self._handover_unheard = False
        self._peer_heard_at = time.monotonic()
        if self._idle_contact_is_progress():
            self._progressed()
        form = self._released_form
        if frame == 1:
            # Its poll holds an empty turn: no over of the traffic we granted
            # is coming.
            self._traffic_granted = None
        if frame == 0 and form == 'idle':
            # Behind the 11-symbol idle form VARA HF hands over with its drained
            # frame (VARA HF pair, L13 delivery, 2026-10-18). Frame 0 is
            # traffic: until its over is read no ask of ours may answer it.
            if self._send_burst(VF.SESSION_DRAINED_RESPONDER):
                self._traffic_granted = self._peer_over
        elif frame == 0:
            self._release_turn(traffic=True)
        elif form in ('f13', 'grant') and not self._txq:
            self._release_turn(idle=True)
        elif self._close_asked_at is not None and self.turn == _TURN_ASKED and self.bw != "500":
            # The caller's frame 1 behind our 32-symbol close ask is its go-ahead
            # (2026-10-22): close in the turn it hands us.
            self._take_caller_release()
        elif self._close_asked_at is not None:
            # The caller listens behind its poll: the close's ask goes there.
            self._ask_to_close()
        elif self._txq:
            self._ask_answerer_turn(not_before=0.0)
        elif self._send_burst(VF.SESSION_IDLE_RESPONSE):
            self.idle_answers += 1

    def _service_query_ask(self) -> bool:
        if self._query_ask_until is None:
            return False
        wall, samples = self._query_ask_until
        if (time.monotonic() > wall or self._heard > samples
                or self.state is not VaraState.CONNECTED
                or self.role != 'responder' or self.turn not in (_TURN_PEER, _TURN_ASKED)
                or self._tx_pending is not None or not self._txq
                or self._close_asked_at is not None or self._release_owed
                or self._answer_owed != _OWED_RELEASE or self._over_answer != ('control', 0)
                or self._host_ask_blocked() or self._held_answer is not None):
            self._query_ask_until = None
            return False
        return self._ask_answerer_turn(not_before=0.0)

    def _ask_answerer_turn(self, *, not_before: float | None = None) -> bool:
        if not_before is None:
            not_before = self._ask_not_before
        # An over still being read, or one we NAKed, is answered first: the
        # sender takes an ask behind it as that over's acknowledgement
        # [see _ask_for_turn].
        # The expected-level reader judges a burst it saw rise within its window.
        rose = self._lv_first
        reading = (self._pending_receive is not None or bool(self._base_ready)
                   or self._base_rx is not None and bool(self._base_rx.pending)
                   or self._lv_armed and rose is not None and self._lv_heard
                   < rose * _EXPECT_STEP + self._expected_window_samples()
                   or self._rx_resend is not None or self._nak_data_due)
        if (self._host_ask_blocked() or getattr(self.io, 'receiving', False)
                or time.monotonic() < not_before or reading):
            self._ask_owed = True
            return False
        self._ask_owed = False
        self._ask_not_before = time.monotonic() + _IDLE_POLL_S
        turn, self.turn = self.turn, _TURN_ASKED
        if not self._send_burst(VF.SESSION_TURN_REQUEST_RESPONDER):
            self.turn = turn
            self._ask_owed = True
            return False
        self._asked += 1
        self.io.log(f'{len(self._txq)} block(s) queued — asked {self.caller} for the turn')
        return True

    def _stream_responder_control(self, samples) -> bool:
        """Caller confirms/keepalives, independent of the energy gate.

        A VARA HF responder answers a confirm with its caller-keyed control
        frame 0, and the long followup/keepalives with frame 1. The transport's
        echo guard may cut at most three leading symbols. Every remaining
        symbol (at least thirteen) and the complete tail must be received.
        """
        self._ans_buf = np.concatenate([self._ans_buf, np.asarray(samples, np.float64)])
        if len(self._ans_buf) < self._ans_due:
            return False
        buf = self._ans_buf[-(_SESSION_NEED + _STREAM_BLOCK):]
        keep = (_SESSION_NEED + _STREAM_BLOCK if self.bw != '500'
                and self._caller_over_nak_fresh()
                and _phy.over_is_last(self._tx_pending[0], self.caller)
                else _SESSION_NEED - 1)
        self._ans_buf = buf[-keep:]
        buf = buf[(len(buf) - self._front_heard) % 8:]
        intermediate = (self.turn == _TURN_OURS and self._tx_pending is not None
                        and not _phy.over_is_last(self._tx_pending[0], self.caller))
        # A queried nonfinal over can draw a 32-symbol answer, not only its
        # original eight pairs. Keep the bounded turnaround scan cadence until
        # that complete reply can fit before our next query.
        shortest = (_SESSION_NEED if self._caller_query_answer_fresh()
                    else _ANSWER_MIN if intermediate else _SESSION_NEED)
        self._ans_due = _next_scan(len(self._ans_buf), shortest)
        track = self._cached_control(buf, band=self._band, bin_offset=self._grid)
        if self._take_unsolicited_short_nak(buf, track, stream=True):
            return True
        if (self.turn in (_TURN_PEER, _TURN_ASKED)
                and (self._rx_window.A is not None or self._rx_window.W is not None)
                and (phase := self._peer_answer_query_phase(buf, track)) is not None):
            self._reset_answer_search()
            self._took_answer_query(phase, query_start=self._query_start)
            return True
        power = self._cached_power(buf, self._band, self._grid)
        if self._take_caller_over_nak(buf, track):
            return True
        if (self.chat and self._holding_idle() and not self._txq
                and self._complete_responder_pair(
                    buf, VF.control_bursts(self.caller, self.bw, 0)[0], track, power)):
            # Frame 0 requests the turn for traffic or close (P0 item7
            # caller-disc; wide s2s caller-close-ask). An empty holder must
            # grant it too, rather than ignore it until the caller aborts.
            self._reset_answer_search()
            self._progressed()
            self._release_turn()
            return True
        if intermediate:
            # An intermediate over needs the caller's exact called-keyed tail,
            # including its requested rate step. The common eight-symbol shape
            # also carries NAK/close/unknown states and earns no credit alone.
            for frame, roles in VF.over_continue_frames(self.called, self.bw, _LEVEL_STEP).items():
                if self._complete_responder_pair(buf, roles[0], track, power,
                                                  erased_pair=self.bw in ('2300', '2750')):
                    self._reset_answer_search()
                    self._continue_frame = (self._tx_pending, frame)
                    self.io.log(f'rx caller over-continue frame {frame} — outstanding DATA heard')
                    self._took_over_continue()
                    return True
            if self._take_caller_query_answer(buf, track):
                return True
        if ((self._answer_owed == _OWED_RELEASE or self.turn == _TURN_ASKED
                or self._ack_turn_asked and self._ack_unheard())
                and self._complete_responder_pair(buf, VF.caller_turn_grant(self.called, self.bw), track, power)):
            self._reset_answer_search()
            self._take_caller_release()
            return True
        final_pending = (self.turn == _TURN_OURS and self._tx_pending is not None
                         and _phy.over_is_last(self._tx_pending[0], self.caller))
        repeat_initial_grant = (self.turn in (_TURN_OURS, _TURN_PEER)
                                and self._tx_pending is None and self._initial_answer_turn
                                and (self._released or self._release_owed))
        if final_pending or repeat_initial_grant:
            # The caller's full role-specific ACK can settle an outstanding
            # final over. A common preamble or our own responder tail cannot.
            pairs = VF.control_bursts(self.caller, self.bw)[0]
            if (self._complete_responder_pair(buf, pairs, track, power)
                    or final_pending and self._final_ack_erased_head(buf, pairs, track, power)):
                self._reset_answer_search()
                if repeat_initial_grant:
                    # A missed handover makes the caller repeat its final ACK.
                    # Re-grant without settling bytes or extending progress.
                    self._peer_heard_at = time.monotonic()
                    self._release_turn()
                else:
                    # Under CHAT frame 0 says the caller has traffic: its over
                    # is owed, and an ask keyed now lands on it  [_granted_over_unread].
                    self._took_control_burst(ask=self.chat)
                return True
            # Under CHAT the caller settles a final over with frame 1 when it
            # has nothing to send, and the release is the f20 form.
            idle_ack = VF.control_bursts(self.caller, self.bw, 1)[0]
            if final_pending and (self._complete_responder_pair(buf, idle_ack, track, power)
                    or self._final_ack_erased_head(buf, idle_ack, track, power)):
                self._reset_answer_search()
                self._took_control_burst(idle=True)
                return True
        if (self.turn == _TURN_PEER and self._released and self._initial_answer_turn
                and self._complete_responder_pair(
                    buf, VF.control_bursts(self.caller, self.bw, 1)[0], track, power)):
            self._reset_answer_search()
            self._peer_heard_at = time.monotonic()
            # A VARA HF caller polls once before acting on a newly queued
            # write, then asks with frame 0. Answering this poll is neither a
            # new grant nor DATA settlement and must not wind the idle clock.
            if self._tx_responder_reply(VF.idle_answer(self.called, self.bw)[1],
                                        'session-idle-response'):
                self.idle_answers += 1
            return True
        if ((self._answer_owed is not None or self._query_data_due)
                and self.turn in (_TURN_PEER, _TURN_ASKED)):
            if (self._answer_owed == _OWED_RELEASE and any(
                    self._complete_responder_pair(buf, pairs, track, power)
                    for pairs in _idle_forms(self.called, self.bw, 0))):
                # Behind a delivery that closed above the base level a VARA HF
                # caller hands over its empty turn in 11 symbols, not the f20:
                # its idle answer (chat-clean 57.075, 2026-10-18; an L13 close
                # on 2026-10-21)  [VF.idle_answer].
                self._reset_answer_search()
                if self._tx_pending is None:
                    self._hold_released_turn()
                    self._keep_audio_behind_hand_back(
                        buf, self._responder_pair_at + (VF.CONNECTED_ACK_NSYM - 1) * MK.HOP + MK.STRIDE)
                return True
            if (self._answer_owed == _OWED_RELEASE and self._over_answer == ('control', 1)
                    and self._complete_responder_pair(
                        buf, VF.control_bursts(self.caller, self.bw, 0)[0], track, power)):
                # Its frame 0 behind our idle answer to its last over asks for
                # the turn, as its 17- and 32-symbol requests do: Xara keys
                # the 11-symbol form first.
                self._reset_answer_search()
                self._answer_responder_control(VF.SESSION_TURN_REQUEST)
                return True
            if (self._complete_responder_pair(buf, VF.over_poll(self.called, self.bw)[0], track, power)
                    and 0 <= self._query_age(trail := len(buf) - self._responder_pair_at
                    - ((VF.OVER_CONTINUE_NSYM - 1) * MK.HOP + MK.STRIDE))
                    and self._fresh_age(trail) <= _GRANT_FRESH_S):
                query_start = (self._query_audio_at() - (len(buf) - self._responder_pair_at
                               + getattr(self, '_callback_lag', 0)) / MK.FS)
                self._reset_answer_search()
                self._answer_caller_query(None, query_start=query_start)
                return True
        if self._caller_holds_released_turn():
            # Behind a grant frame 0 is a close answer, except while the grant
            # it asked for is unanswered: then it is that ask again.
            grant = self._released_form in ('f13', 'grant') and not self._granted_over_unread()
            for frame in (1,) if grant else (1, 0):
                if self._complete_responder_pair(
                        buf, VF.control_bursts(self.caller, self.bw, frame)[0], track, power):
                    self._reset_answer_search()
                    self._caller_holds_control(frame)
                    return True
        kinds = (*_RESPONDER_CONFIRM_START_500, *_RESPONDER_CONFIRM_LONG_500.values(),
                     VF.SESSION_KEEPALIVE_A, VF.SESSION_KEEPALIVE_B,
                     VF.SESSION_TURN_REQUEST, VF.SESSION_TURN_REQUEST_SHORT,
                     VF.SESSION_TURN_RELEASE, VF.SESSION_TURN_IDLE_SHORT, VF.SESSION_TURN_IDLE,
                     VF.SESSION_DRAINED, VF.SESSION_OVER_NAK_SHORT,
                     *VF.SESSION_ANSWER_QUERIES_SHORT, *VF.SESSION_INTERMEDIATE_ANSWER_QUERIES,
                     VF.SESSION_DISCONNECT_REQ)
        context = (self.caller, self.called, self.bw)
        if getattr(self, '_responder_template_context', None) != context:
            self._responder_templates = tuple(np.asarray(self._burst_tones(
                self.caller if kind.keyed_by == 'caller' else self.called, kind), np.int32)
                for kind in kinds)
            self._responder_template_context = context
        bins, clear, _ = track
        # Four exact top bins in a row admit a kind to the fit below, which still
        # wants no clear tone behind the head wrong and three quarters exact  [_read_whole]. Asking the four to be
        # clear as well kept the peer's 32-symbol turn-idle out at -11.8 dB
        # (2026-10-23) while the fit read it 29 of 32. Any of three runs of four
        # admits: one faded symbol in the first kept the caller's close out
        # read 31 and 27 of 32 with none wrong (Kestrel pair, 3 dB moderate,
        # 2026-11-10).
        possible = np.asarray(exact_control_candidates(bins[:, 0], clear[:, 0],
            np.array([tones[head:head + 4] for head in (3, 7, 11)
                      for tones in self._responder_templates]),
            _RESP_SHIFTS, clearance=0)).reshape(3, len(kinds)).any(axis=0)
        for kind, expected, allowed in zip(kinds, self._responder_templates, possible):
            if not allowed:
                continue
            is_query = kind in (*VF.SESSION_ANSWER_QUERIES_SHORT, *VF.SESSION_INTERMEDIATE_ANSWER_QUERIES)
            fit = (self._answerable_query_fit(buf, kind, expected, track) if is_query
                   else _payload_fit(buf, kind, expected, track, self._band))
            if (fit is None and kind is VF.SESSION_INTERMEDIATE_ANSWER_QUERIES[0]
                    and self.bw == '500' and self._setup_query_pending()):
                # BBS gateway 2026-10-25: adjacent-slot energy leaks through the
                # short FFT window, hiding half of an otherwise complete query.
                filtered = oaconvolve(buf, _setup_query_filter(), mode='same')
                narrow_track = _top3_track(filtered, band=self._band, bin_offset=self._grid)
                fit = self._answerable_query_fit(filtered, kind, expected, narrow_track)
                if fit is not None and not 400 <= fit <= len(buf) - _span(kind) - 400:
                    fit = None
            if fit is None:
                continue
            if is_query:
                at = fit
            else:
                heard, at = fit
                if (at < -3*MK.HOP or at + _span(kind) > len(buf)
                        or not _read_whole(heard, expected)):
                    continue
            self._handover_unheard = False
            if (kind in (VF.SESSION_TURN_REQUEST, VF.SESSION_TURN_REQUEST_SHORT)
                    and self.bw != '500' and self._caller_over_nak_fresh()
                    and _phy.over_is_last(self._tx_pending[0], self.caller)):
                behind = len(buf) - at
                held = behind - _span(kind) + getattr(self, '_callback_lag', 0)
                if at < 0 or self._answer_query_samples < behind:
                    continue
                if held < 0:
                    return False
                if self._fresh_held(held) > _GRANT_FRESH_S * MK.FS:
                    continue
                self._reset_answer_search()
                self._hold_final_request(held, buf, kind, at)
                return self.service_final_request()
            self._reset_answer_search()
            self._query_start = self._query_audio_at() - (len(buf) - at
                + getattr(self, '_callback_lag', 0)) / MK.FS
            self._answer_responder_control(kind, query_held=(
                len(buf) - at - _span(kind) + getattr(self, '_callback_lag', 0)) / MK.FS)
            self._keep_audio_behind_hand_back(buf, at + _span(kind))
            return True
        return False

    def _finish_responder_final_request(self) -> bool:
        if not self._tx_responder_grant():
            return False
        self._close_echo_window()
        self._owe_nothing()
        self._settle_host_payload()
        self._last_tx_level = _phy.host_level(self.bw, self._tx_pending[2])
        self._tx_pending = None
        self._tx_recovering = False
        self._tx_retries = 0
        self._reset_final_ack_recovery()
        self._into_our_turn = 0
        self._progressed()
        self._hand_turn_over()
        self._release_owed = False
        self._released_form = 'grant'
        self._final_request_granted = True
        self.io.log(f'final-over query answered — granted the turn to {self.caller}')
        return True

    def _tx_responder_grant(self):
        return self._tx_responder_reply(VF.turn_grant(self.called, self.bw),
                                         'session-turn-grant')

    def _tx_responder_reply(self, pairs, packet_kind):
        self._key(True)
        try:
            return self._transmit_audio(MK.synth_tone_pairs(pairs), packet_kind=packet_kind)
        finally:
            self._key(False)

    def _setup_query_pending(self) -> bool:
        context = (self.caller, self.called, self.progress)
        machine = self._rx_window
        return (self._setup_answer_for == context and self.state == VaraState.CONNECTED
                and self.role == 'responder'
                and (self.turn == _TURN_PEER
                     or self.turn == _TURN_ASKED and self._released_form is None
                     and self._poll_at is None and not self._query_data_due)
                and self._tx_pending is None
                and self._answer_owed is None
                and machine.W is None
                and (machine.A is None or machine.before_data and machine.A.kind == 'nak')
                and time.monotonic() - self._progress_at < _MAX_WITHOUT_PROGRESS * _IDLE_POLL_S)

    def _idle_contact_is_progress(self) -> bool:
        """Keep an idle chat alive, but never extend an unfinished exchange."""
        return (not self._txq and self._tx_pending is None
                and self._answer_owed is None and self._held_answer is None
                and self._close_asked_at is None)

    def _answer_setup_query(self) -> bool:
        if not self._setup_query_pending():
            return False
        # Preserve pending host bytes and the peer's turn. Neither this query
        # nor our own reply advances the no-progress deadline. A refused reply
        # leaves this obligation available for the next complete query.
        if self._close_expired_greeting():
            return False
        sent = self._send_burst(VF.SESSION_TURN_IDLE_RESPONDER)
        if sent:
            if self._setup_grant_pending:
                # The setup idle grants a receive window without taking back
                # an outstanding ask of ours. Repeated queries only re-key it.
                self._grant_rx_window()
                self._consume_setup_grant()
            # The query proves the caller heard setup; its greeting now
            # belongs to the setup grant, not the unconfirmed-ack timer.
            self._acked_at = None
        self.io.log('rx post-setup answer query — ' +
                    ('sent responder idle' if sent else 'responder idle was not transmitted'))
        return sent

    def _answer_responder_control(self, kind, *, query_held: float = 0.0):
        self._handover_unheard = False
        self._peer_heard_at = time.monotonic()
        queries = (*VF.SESSION_ANSWER_QUERIES_SHORT, *VF.SESSION_INTERMEDIATE_ANSWER_QUERIES)
        if kind not in queries:
            self._setup_answer_for = None
        self._acked_at = None
        chat_opening = self._chat_opening == self.progress
        self._chat_opening = None
        if kind is VF.SESSION_DISCONNECT_REQ:
            self.io.log('rx disconnect-request — session closed')
            self._disconnected()
            return
        if kind in (VF.SESSION_TURN_REQUEST, VF.SESSION_TURN_REQUEST_SHORT):
            if self._final_request_granted and self.turn == _TURN_PEER:
                self._tx_responder_grant()
                return
            if (self._tx_pending is not None or self._held_answer is not None
                    or self._close_asked_at is not None):
                return
            repeated = (self.turn == _TURN_PEER
                        and self._answer_owed == _OWED_OVER)
            if repeated and not self._owed_block:
                # DATA already arrived in this turn. A late request cannot
                # replace its ACK with a missing-DATA obligation.
                return
            sent = self._tx_responder_grant()
            if sent:
                if repeated:
                    # A lost grant may be repeated, but that is neither a new
                    # receive transaction nor forward progress.
                    return
                # A request is traffic: its over follows at the level we last
                # asked, also from a turn we held while asking for it ourselves.
                self._lv_owed = True
                self._hand_turn_over()
                self._owe_nothing()
                self._over_answer = None
                self._answer_owed = _OWED_OVER
                self._owed_block = True
                self._poll_at = None
                self._released_form = None
                self._awaiting_caller_confirm = False
                self._progressed()
            return
        if kind is VF.SESSION_TURN_RELEASE:
            self._take_caller_release()
            return
        if kind is VF.SESSION_TURN_IDLE_SHORT:
            if self._tx_pending is None:
                self._hold_released_turn()
            return
        if kind is VF.SESSION_TURN_IDLE:
            # The caller holding its turn idle has nothing outstanding from us:
            # VARA HF keys it every 3.1 s behind eleven unanswered frame-1 acks
            # of our last over (2026-10-23, noise 0.55 and 0.9), where
            # an over it had not read draws its NAKs and queries instead.
            if (self.turn == _TURN_OURS and self._tx_pending is not None
                    and _phy.over_is_last(self._tx_pending[0], self.caller)):
                self.io.log(f"rx {kind.name} — {self.caller} holds the turn idle, "
                            "so our last over was taken")
                self._took_control_burst(idle=True, recovered=True)
            elif (self.turn == _TURN_PEER and self._released and self._initial_answer_turn
                    and self._tx_pending is None and not self._txq):
                # Behind the greeting's grant a caller with nothing to send
                # polls once in 11 symbols, then holds the turn in this form.
                # Like that poll's answer, this one winds no clock.
                self._peer_heard_at = time.monotonic()
                if self._send_burst(VF.SESSION_IDLE_RESPONSE):
                    self.idle_answers += 1
            elif self._caller_holds_released_turn():
                # The idle at 32 symbols is the poll control frame 1 is: a
                # VARA HF answerer answers it with the 32-symbol idle response,
                # and Xara repeats it unanswered until its watchdog closes.
                self._caller_holds_control(1)
            elif self._idle_contact_is_progress():
                self._progressed()
            return
        if kind in (*VF.SESSION_ANSWER_QUERIES_SHORT, *VF.SESSION_INTERMEDIATE_ANSWER_QUERIES):
            phase = next((i for group in (VF.SESSION_ANSWER_QUERIES_SHORT,
                VF.SESSION_INTERMEDIATE_ANSWER_QUERIES) for i, query in enumerate(group)
                if kind is query), None)
            self._answer_caller_query(kind, query_phase=phase, query_held=query_held,
                                      query_start=self._query_start)
            return
        if kind is VF.SESSION_DRAINED:
            # A caller polled from a held turn answers our frame 0 with its
            # drained frame, and the answerer's DATA follows. Below the base
            # level it is also the caller's hand-over behind our answer to its
            # last over, or behind the traffic we granted it, which it had
            # not  [see _release_turn, _granted_over_unread].
            if (self.turn == _TURN_ASKED or self.turn == _TURN_PEER
                    and (self._answer_owed == _OWED_RELEASE or self._granted_over_unread())):
                self._take_caller_release()
            return
        if kind is VF.SESSION_OVER_NAK_SHORT:
            if self._caller_over_nak_fresh():
                self._answer_query_for = None
                self.io.log(f'rx {kind.name} — {self.caller} did not read our over')
                self._retry_data_over(peer_asked=True, adapt=True, nak_step=2)
            return
        if (kind is VF.SESSION_KEEPALIVE_B and self.bw in ('2300', '2750')
                and self._answer_owed == _OWED_RELEASE
                and self._over_answer == ("control", 0)
                and self.turn in (_TURN_PEER, _TURN_ASKED)):
            phase = next((i for group in (VF.SESSION_ANSWER_QUERIES_SHORT,
                VF.SESSION_INTERMEDIATE_ANSWER_QUERIES) for i, query in enumerate(group)
                if kind is query), None)
            self._answer_caller_query(kind, query_phase=phase, query_held=query_held,
                                      query_start=self._query_start)
            return
        if kind is VF.SESSION_KEEPALIVE_B and self._holding_idle():
            self._progressed()
            self.io.log(f'rx {kind.name} — {self.caller} answered our poll')
            self._poll_answer_by = 0.0
            if self._txq and self.turn == _TURN_ASKED:
                self._poll_at = time.monotonic()
                self._idle_poll()
            return
        self.io.log(f'rx {kind.name} for {self.called} — answering with responder control')
        if kind in _RESPONDER_CONFIRM_START_500 and self._link_high_speed:
            start = _RESPONDER_CONFIRM_START_500[kind]
            if self._chat_profile:
                # Under CHAT the link-setup's ask already started us, and a
                # confirm (a VARA HF CHAT caller keys none) cannot raise it past
                # what the caller said it reads.
                start = min(start, self._setup_ask)
            self._start_at(start)
        short = kind in _RESPONDER_CONFIRM_START_500
        long = kind in _RESPONDER_CONFIRM_LONG_500.values() or kind is VF.SESSION_KEEPALIVE_A
        # Nothing waits for the confirm under CHAT, but the caller's 32-symbol
        # confirm behind our answer to its first still hands us the turn  [see
        # _took_confirm_ack], and a greeting queued at CONNECTED is delivered there.
        if chat_opening and short:
            self._chat_opening = self.progress
        opening = self._awaiting_caller_confirm or chat_opening and long and bool(self._txq)
        if opening and (short and self._txq or long):
            self.turn = _TURN_OURS
            self._initial_answer_turn = self.bw == '500'
            self._owe_nothing()
            if self._txq:
                self._tx_data_over()
                if self._tx_pending is not None:
                    self._awaiting_caller_confirm = False
                elif chat_opening:
                    self._chat_opening = self.progress   # the next confirm opens it again
                return
            self._awaiting_caller_confirm = False
            # An empty initial turn is held and polled, just like a later
            # handover. The peer answers this IDLE before a new host write
            # can ask with BREAK; sending DATA now collides with that answer.
            self._hold_idle()
            return
        # Under CHAT a VARA HF answerer says traffic with frame 0 and idle with
        # frame 1, and a caller holding the turn hands it over on frame 0. An
        # answerer with host data asks with frame 0 and waits for the caller's
        # handover (2026-10-18 VARA HF pairs), so a keepalive
        # behind an ask whose handover was lost is asked again.
        # With CHAT off, no VARA HF recording answers a caller keepalive with
        # data queued. A VARA HF BW2300 responder not holding the turn requested
        # it with 1078/1 when a payload arrived and transmitted after the grant
        # (2026-08-30; 2026-08-26 in vara_frames
        # SESSION_TURN_REQUEST_RESPONDER). The non-CHAT frame-0 answer is an
        # extrapolation at every bandwidth, for any keepalive reaching this
        # fallthrough with data queued.
        traffic = (bool(self._txq)
                   and self.turn in (_TURN_PEER, _TURN_ASKED)
                   and self._tx_pending is None and self._answer_owed is None)
        if self._tx_control_burst(0 if short or traffic else 1) and traffic and not short:
            self.turn = _TURN_ASKED
            self.io.log(f'{len(self._txq)} block(s) queued — asked {self.caller} '
                        'for the turn in answer to its keepalive')

    def _stream_answer(self, samples) -> bool:
        previous = getattr(self, '_control_reader', None)
        self._control_reader = 'answer'
        try:
            return self._stream_answer_read(samples)
        finally:
            self._control_reader = previous

    def _stream_answer_read(self, samples) -> bool:
        """Everything else the peer keys at us in the connected state, found on the
        raw receive stream. True when one of them was.

        `_stream_over` owns the wideband bursts and :meth:`_stream_grant` the answer
        to a turn-request. Between them they left the short frames a gateway keys
        during the data phase with no route but the energy gate — which is the gate
        that cannot see any of them, for the reason `_stream_grant` measures — and
        behind a ``_DATA_OVER_MIN`` length guard, which is what silently declined
        the ones it did bracket on 2026-08-22.

        Counted across the two 2026-08-23 sessions: seventeen short gateway bursts
        are on the tapes and two were recognised live — KE8LVA's connected-ack
        through the bracket and KB3AC-10's through the stream. The other fifteen,
        thirteen responder-idles and two turn grants, reached nothing at all.

        Seven frames, one buffer, because they are all 32 symbols or shorter and
        a peer keys only one of them at a time:

        * the eight-symbol continue burst while the turn is ours, which answers an
          INTERMEDIATE over of a delivery of ours and asks for the next one — the
          frame an outbound message longer than one over lives on  [see
          _peer_over_continue];
        * the 11-symbol two-tone control burst and ``SESSION_IDLE_RESPONSE`` while
          the turn is ours — both are the peer answering an over or an idle of
          ours, and both drain the queue  [see _took_control_burst,
          _took_idle_response] — and the same control burst while the turn is
          the peer's behind a release of ours, which is its poll  [see _took_poll];
        * ``SESSION_TURN_RELEASE_RESPONDER`` while the turn is the peer's, which is
          a gateway handing the channel over with nothing having asked for it, and
          ``SESSION_DRAINED_RESPONDER`` in the state that makes it the same
          handover at 32 symbols — the two frames here that owe an answer on the
          air  [see _took_responder_release, _drained_hands_over];
        * ``SESSION_RESPONDER_IDLE`` and ``SESSION_RESPONDER_OVER_IDLE`` in any
          turn state, which are the gateway's own cadence rather than an answer to
          anything — and the gap one of them opens is where a re-acknowledgement
          goes  [see _reack]; and
          ``SESSION_RESPONDER_OVER_ANSWER``, which is its answer to an over of
          ours — the same answer the continue burst carries when a queue is behind
          it, and otherwise nothing but the peer still transmitting, which is what
          the give-up budget counts  [see _peer_responder_idle, _peer_over_answer].

        The buffer runs from 0.34 s to 1.87 s — the shortest of these frames at its
        first scan, the longest plus a block at its widest — and stays under
        :data:`_DATA_OVER_MIN` throughout, so the length guard that makes the
        bracket route decline an over does not decline this. It used to wait for
        1.87 s before its FIRST scan, which is the longest frame's span plus a
        block spent looking for a 0.73 s one that was already whole: 1.10 s of the
        1.31-1.36 s this station took to answer the 2026-08-29 handovers was spent
        there, on audio it was holding  [see :func:`_next_scan`].

        One transform serves all four searches, for :func:`_top3_track`'s own
        reason: measured over a minute of band noise, the connected-state stream
        costs 5.9% of real time with this route and 1.8% without, against 12% when
        each search took its own. The fourth added 1.1 ms to a 0.5 s block, which
        is what a search that reuses the transform costs.
        """
        if self.state != VaraState.CONNECTED or self.role != "initiator":
            self._reset_answer_search()
            return False
        samples = np.asarray(samples, dtype=np.float64)
        if self._ans_skip:
            drop = min(self._ans_skip, len(samples))
            self._ans_skip -= drop
            samples = samples[drop:]
        if self._control_schedule is not None:
            length = min(self._front_heard, len(self._ans_buf) + len(samples))
            self._ans_buf = self._front_raw.raw[-length:] if length else np.empty(0)
        else:
            self._ans_buf = np.concatenate([self._ans_buf, samples])
        if len(samples):
            self._ans_held.append(samples)
            self._ans_held_n += len(samples)
            while self._ans_held_n - len(self._ans_held[0]) >= _ANSWER_HOLD:
                self._ans_held_n -= len(self._ans_held.popleft())
        if len(self._ans_buf) < self._ans_due:
            return False
        buf = self._ans_buf
        # A solicited erasure-tolerant NAK needs its strong prefix retained
        # while we wait past the nominal end and turnaround guard. Keeping
        # exactly one frame discarded that prefix before the guard expired.
        keep = (_SESSION_NEED + _STREAM_BLOCK
                if self.bw == '500' and self._intermediate_query_fresh()
                else _SESSION_NEED)
        self._ans_buf = buf[-keep:]
        self._ans_due = _next_scan(len(self._ans_buf), _SESSION_MIN)
        self._ans_wake = False
        track = self._cached_control(buf, band=self._band, bin_offset=self._grid)
        if self._take_unsolicited_short_nak(buf, track, stream=True):
            return True
        if self._peer_receiver_close(buf, track):
            self._reset_answer_search()
            self._took_peer_close('receiver-disconnect')
            return True
        if self._peer_short_close(buf, track):
            self._reset_answer_search()
            self._took_peer_close(VF.SESSION_DISCONNECT_REQ_RESPONDER_SHORT.name)
            return True
        took, aged, query_ends_window = None, False, False
        self._responder_nak_wait_samples = 0
        self._intermediate_answer_wait_samples = 0
        data_nak = self._peer_data_nak(buf, track)
        if self._data_nak_wait_samples:
            self._wake_answer_scan(self._data_nak_wait_samples)
        if data_nak:
            took = self._took_data_nak
        elif self._peer_query_turn_idle(buf, track):
            took = self._took_query_turn_idle
            aged = True
        elif (self.turn == _TURN_PEER and self._released and self._tx_pending is None
              and (poll := self._peer_poll_held(buf)) is not None
              and poll[1] == VF.SESSION_TURN_IDLE_RESPONDER.name):
            # The idle at 32 symbols, 1078/63: VARA HF holds a BW500 turn with it,
            # Xara polls the empty turn our release handed it with it. Either way
            # it is a poll, answered behind its end.
            if (took := self._answer_to_poll(*poll)) is None:
                return False
            aged = True
        elif self._peer_intermediate_query_answer(buf, track):
            took = self._took_intermediate_query_answer
        elif self._peer_receive_ack_confirmation(buf, track):
            took = self._took_idle_response
        elif self._peer_idle_hand_back(buf, track):
            took = self._hold_handed_back_turn
        elif self._peer_low_record_answer(buf, track):
            self.io.log(f"rx {self.called}'s answer to a record-"
                        f"{self._tx_pending[2]} over, frame "
                        f"{self._continue_frame[1]} — it was heard")
            took = self._took_over_continue
        elif (self.turn == _TURN_PEER and self._link_high_speed and self._lv_owed
              and self._held_answer is None
              and not self._repeat_query_500()
              and self._peer_over_poll_at(buf, track) is not None):
            # Ahead of the continue reader, whose generic eight-symbol shape
            # takes this frame as a stall answer and clears the debt.
            took = self._took_over_poll
        elif (self.turn in (_TURN_PEER, _TURN_ASKED)
              and (self._rx_window.W is not None
                   or self._answer_owed in (_OWED_OVER, _OWED_RELEASE) or self._first_over_owed()
                   or self._query_data_due
                   or (self._link_high_speed and self._lv_owed and self._rx_failed))
              and (phase := self._peer_answer_query_phase(buf, track)) is not None):
            took = lambda: self._took_answer_query(phase, query_start=self._query_start)
            query_ends_window = True
        elif ((self.turn == _TURN_OURS or self._stalled())
              and self._tx_pending is None
              and (query_start := self._peer_nak_query_start(buf, track)) is not None):
            took = lambda: self._took_nak(query_start=query_start)
        elif ((self.turn == _TURN_OURS or self._stalled())
              and self._tx_pending is not None
              and self._peer_over_continue(buf, track)):
            self.io.log(f"rx over-continue from {self.called} — the over was "
                        "heard and the next one is asked for")
            took = (self._took_over_continue if self.turn == _TURN_OURS
                    else self._took_stall_answer)
        elif self._held_continue(buf):
            # The fallback, at the first scan its span has ended in. VE3WLR's
            # transmitter loses the first two symbols of every burst, and on
            # 2026-09-23 every continue it keyed was left to the query's last
            # look: the next over went out 1.3-1.5 s late, and both that did
            # drew silence  [see _held_continue].
            self.io.log(f"rx over-continue from {self.called} — scored whole at "
                        f"frame {self._continue_frame[1]}, the over was heard and "
                        "the next one is asked for")
            took = self._took_over_continue
        elif (self.turn == _TURN_PEER and self._released and self._ask_outstanding()
              and (poll := self._peer_poll_held(buf)) is not None):
            # Read whole, so ahead of the length below: the peer's poll behind our
            # release ends 0.55 s past our unkey. Asked, its grant is read first.
            if (took := self._answer_to_poll(*poll)) is None:
                return False
            aged = True
        elif len(buf) < _SESSION_MIN:
            # The continue burst is the only frame here short enough to be whole
            # in a buffer this size, and its own recogniser needs all eight of its
            # symbols delivered. The others are named off a third of themselves —
            # the control burst off its four-pair preamble, the 32-symbol frames
            # off nine of their tones — and every one of them is answered by
            # keying, which at this length would go out across a peer that is
            # still transmitting.
            return False
        elif self._peer_asks_behind_release(buf, track):
            took = self._took_turn_request
        elif ((self.turn == _TURN_OURS or self._stalled())
              and self._peer_responder_nak(buf, track)):
            # Out of turn what the peer could not read is our acknowledgement, so
            # the ladder re-keys that and no DATA goes out  [see _took_nak, the
            # same split on the caller-side NAK].
            took = (self._took_responder_nak if self.turn == _TURN_OURS
                    else self._took_responder_nak_out_of_turn)
        elif ((self.turn == _TURN_OURS or self._receive_ack_recovery == 'ack')
              and self._peer_idle_response(buf, track)):
            took = self._took_idle_response
        elif self.turn == _TURN_OURS and self._peer_control_burst(buf, track):
            frame = self._chat_frame(buf)
            if self._chat_tail_due(frame):
                return False
            if (self.chat and self.bw == "500" and frame is None
                    and self._tx_pending is not None
                    and _phy.over_is_last(self._tx_pending[0], self.caller)):
                # No named answer was consumed and nothing keyed. Keep this
                # callback available to the over reader, including its tail.
                return False
            took = lambda: self._took_control_burst(idle=frame == 1, ask=frame == 0,
                                                 unresolved=frame is None)
        elif self.turn == _TURN_PEER and self._peer_responder_release(buf, track):
            took = self._took_responder_release
        elif self.turn == _TURN_PEER and self._drained_hands_over(buf, track):
            # The same handover at 32 symbols. `on_rx_audio` has owned it since
            # the BW500 arms of 2026-09-11, and at 2300/2750 the bracket route is
            # not where it arrives: K0SI keyed it at 67.334 and 76.734 s of the
            # 2026-09-16 40 m tape, 31/31 tones, and the energy gate that has
            # never seen a gateway's short burst missed both — the run named "no
            # release in K0SI's cadence" and re-keyed the control burst with the
            # handover on the tape  [see _drained_hands_over].
            took = self._took_drained_handover
        elif (self.turn in (_TURN_PEER, _TURN_ASKED)
              and self._peer_turn_grant(buf, track)):
            # Before the poll: both are control bursts by their preamble, and
            # only the tail tells the grant from it. Asked, it is the peer's answer
            # to our turn-request  [2026-09-28].
            took = self._took_turn_grant
        elif (self.turn == _TURN_ASKED and self._ask_outstanding()
              and (poll := self._peer_poll_held(buf)) is not None):
            if (took := self._answer_to_poll(*poll)) is None:
                return False
            aged = True
        elif (self.turn == _TURN_PEER and (self._released or self._confirm_open())
              and not (self.bw == "500" and not self.chat and self._ask_outstanding())
              and self._peer_control_burst(buf, track)):
            if not self._confirm_open():
                frame = self._chat_frame(buf)
                if self.chat and frame is None:
                    # The shared preamble cannot distinguish a traffic request
                    # (frame 0) from an idle poll (frame 1). Keep receiving the
                    # tail rather than answering an unfinished request as a poll.
                    self._wake_answer_scan(MK.HOP)
                    return False
                if self.bw == "500" and not self._poll_whole(buf, frame if self.chat else 1):
                    self._wake_answer_scan(_TURNAROUND_STEP // 2)
                    return False
                if self._chat_tail_due(frame):
                    return False
                took = lambda: self._took_peer_control(frame)
            else:
                frame = self._peer_control_frame(buf)
                if frame is None:
                    # Named off its preamble; the tail that says which is due.
                    self._wake_answer_scan(4 * MK.HOP)
                    return False
                if self.bw == "500" and not self._poll_whole(buf, frame):
                    # The callee delivers behind our 32-symbol confirm, and that
                    # over's head carries the preamble too.
                    self._wake_answer_scan(_TURNAROUND_STEP // 2)
                    return False
                took = self._took_confirm_ack if frame == 0 else self._took_poll
        elif self._peer_frame(buf, VF.SESSION_DISCONNECT_REQ_RESPONDER,
                              self.called, track)[2]:
            took = self._took_peer_close
        elif self._peer_responder_idle(buf, track):
            if self._idle_held < 0:
                self._wake_answer_scan(int(np.ceil(-self._idle_held * MK.FS)))
                # Its last symbol has not arrived, and this frame is named off
                # about a third of itself: the fit is allowed a start outside the
                # audio, which is what reads a burst our own mute cut the head
                # from. The buffer keeps it and the scan 0.34 s behind this one
                # names it whole, where taking it here would leave the gap it
                # opens unmeasurable until the peer keys another 3.4 s later.
                return False
            limit = (_IDLE_ANSWER_S if self.bw == "500" and self.role == "initiator"
                     else _GRANT_FRESH_S)
            if not self._idle_complete_exact:
                if self._idle_held < _ANSWER_HELD_S:
                    self._wake_answer_scan(int(np.ceil((_ANSWER_HELD_S - self._idle_held) * MK.FS)))
                    return False
                if self._held_answer is not None:
                    self._wake_answer_scan(_TURNAROUND_STEP // 2)
                    return False
                if self._idle_fresh(limit):
                    # The hold counts decode lag, so a slow scan reaches it
                    # before the last symbols are in and the fit cannot be
                    # exact yet; dropping the frame then misses the slot.
                    self._wake_answer_scan(MK.HOP // 2)
                    return False
            self._handover_unheard = False
            if (self.bw == "500" and self.role == "initiator"
                    and self._idle_held < _ANSWER_HELD_S and self._rx_resend is not None):
                # Our NAK is outstanding: the answer to the peer's query is due in
                # its window, not inside its turnaround  [see _ANSWER_HELD_S].
                self._wake_answer_scan(int(np.ceil(
                    (_ANSWER_HELD_S - self._idle_held) * MK.FS)))
                return False
            # NOT `_progressed`. The frame says the peer is transmitting and
            # nothing else, and a peer transmitting is exactly what a stalled
            # session looks like: on 2026-08-31 a reply over that
            # would not decode was followed by eighteen of these, each one zeroing
            # the give-up budget, and the session hung ~100 s on the mail timeout
            # with no route out. The budget counts turnarounds this build read an
            # ANSWER in  [see _MAX_WITHOUT_PROGRESS].
            self._reset_answer_search(_SESSION_NEED)
            # WHAT THE FIGURE BUYS is the one instant a rung is worth keying. The
            # frame opens the peer's own 1.7-1.9 s listening gap, and the audio
            # held past its last symbol is how much of that gap has already gone;
            # a scan that arrives a block or more late is naming a burst the peer
            # has keyed past  [see _reack, _GRANT_FRESH_S].
            self.io.log(f"rx {self._idle_kind.name} — {self.called} is still "
                        f"transmitting, named {self._idle_held:+.3f} s from its "
                        "last symbol (not progress)")
            if self._idle_stale(limit):
                return False
            if not self._a_gap():
                return False       # a window of the peer's is still open
            self._consume_located_unread()
            if self._owes_turn():
                return self._ask_in_gap()
            if self._reack_on_idle():
                return True
            # Nothing owed. Only in the peer's turn: holding the turn, the burst
            # due in this gap is our own DATA over or the grant we are reading for,
            # and a keepalive keyed on top of either is the frame that replaces it.
            if self.turn == _TURN_PEER and self._answer_peer_idle():
                return True
        elif self._peer_over_answer(buf, track):
            # With a queue this is the same answer the two shorter frames carry
            # and it continues the delivery. With none it is what it always was:
            # no recording says what a station keys at this frame with nothing
            # left to send, and the one that holds it holds no second gateway
            # transmission afterwards  [see _peer_over_answer].
            continues = self.turn == _TURN_OURS and bool(
                self._txq or self._tx_pending is not None)
            if continues and self._answer_held < 0:
                self._wake_answer_scan(int(np.ceil(-self._answer_held * MK.FS)))
                # Its last symbol has not arrived yet. Nothing is owed until it
                # has: the two shorter answers are whole when they are named and
                # this one is named off its first third.
                return False
            self.io.log(f"rx session-responder-over-answer — {self.called} "
                        "answered the DATA over")
            if continues:
                took = self._took_control_burst
            else:
                self._reset_answer_search(_SESSION_NEED)
                self._progressed()
        if took is not None and self._held_answer is not None and not query_ends_window:
            # A WINDOW OF THE PEER'S IS STILL OPEN. Whatever this frame was, the
            # peer cannot be answering us in the middle of its own transmission,
            # and the burst that would go out here lands on the block this
            # station is still waiting to decode  [see _answer_over]. The over
            # search keeps the audio either way.
            self.io.log(f"{self.called} is mid-window — not answering the frame "
                        "named in it")
            return False
        if took is None:
            if self._intermediate_answer_wait_samples:
                self._wake_answer_scan(self._intermediate_answer_wait_samples)
            if self._responder_nak_wait_samples:
                self._wake_answer_scan(self._responder_nak_wait_samples)
            # False even where the cadence was named: only a keying makes the
            # audio either side of this block two signals, and the over search is
            # still owed every sample of a block that keyed nothing  [see _key].
            return False
        if not aged and (wait := self._answer_early()):
            self._wake_answer_scan(wait)
            return False
        self._handover_unheard = False
        self._reset_answer_search()
        took()
        return True

    def _answer_to_poll(self, held: float, said: str):
        """The ask a poll draws, keyed behind its last symbol and not off its
        preamble: a VARA HF peer keys its next poll on its own clock whatever it hears.
        None until the answer's age has passed  [see _ANSWER_HELD_S]."""
        if held < _ANSWER_HELD_S:
            self._wake_answer_scan(int(np.ceil((_ANSWER_HELD_S - held) * MK.FS)))
            return None
        return partial(self._took_poll_across_ask if self.turn == _TURN_ASKED
                       else self._took_poll, said)

    def _wake_answer_scan(self, wait: int) -> None:
        """Scan again once ``wait`` more samples hold the tail of a frame named early."""
        self._ans_due = min(self._ans_due, len(self._ans_buf) + max(1, wait))
        self._ans_wake = True

    def _rec3_alignment(self, x: np.ndarray) -> tuple[int, np.ndarray | None]:
        """Best base-level frame alignment in ``x``: (reference-column hits, band
        magnitudes from the frame's first column).

        The base level is the session bandwidth's, so the name is BW2300's: at
        BW2750 this scores the same 395 columns on a 20-bin comb.

        Of the 395 emission columns of a base over, 24 are reference columns
        whose lit bin is fixed by the column's class rather than by the payload, so
        at the true frame start they all land where they are supposed to and
        anywhere else the match falls to chance (~1.5 of 24). That makes "is this
        audio a VARA wideband frame at all" a question that can be answered without
        decoding anything, which is what lets it run in front of a keying decision.

        Returns -1 when the audio cannot hold a whole frame — a piece shorter than
        395 columns (4.21 s) has no alignment to score, however long the segmenter's
        bracket was.

        THE FRAME MAY HAVE STARTED BEFORE THE BUFFER DID, which is why the record's
        own training columns are stood in as silence ahead of it. This station is
        deaf for 0.17-0.19 s after every keying — PTT held 0.14-0.15 s past the last
        sample, rig audio back 0.03 s after PTT-off — and :meth:`_key` empties the
        over-search buffer at each keying, so a peer that keys at or before our
        PTT-off is first heard 16-18 columns into its burst with nothing ahead of
        it. The search reaches no further back than the first sample it is given, so
        the frame's column 0 falls outside the buffer and the 24 reference columns
        fall to chance: the 2026-09-11 KC9GHZ greetings, whole and CRC-clean off the
        tape, score 5 and 6 of 24 from 128 ms and 85 ms in and read as an empty
        band. The reach is the record's own ``lead``, the same bound
        :func:`varahf2300.decode_over` stands in on the bracket route — 24 of 24 and
        a clean CRC on both of those greetings from 213 ms and 181 ms in. It cannot
        flatter the score, because no record carries a reference column inside its
        own lead (15 at both base records), and the columns it stands in read as
        erasures the turbo pass carries.

        The pad is local to this scan: ``mag`` is columns from the frame's first,
        which is what every caller consumes, and :func:`_after_frame` measures the
        audio behind the frame from the buffer's end, which the pad does not move.

        Onsets are ranked by hits and then by the reference bins' energy share, the
        way :func:`varahf2300._alignments` ranks them. On clean audio the hits
        saturate a third of a column either side of the true onset, and the
        earliest onset to reach them reads its data columns across two symbols.
        """
        hits, onset, g = self._rec3_at(x)
        if hits < 0:
            return hits, None
        return hits, self._rec3_mag(x, onset, g)

    def _rec3_at(self, x: np.ndarray, hz: float = 0.0) -> tuple[int, int, int]:
        """:meth:`_rec3_alignment` read ``hz`` off our grid, unread: ``(hits,
        onset, column)``, the onset into the audio behind the base record's lead."""
        base = _RX2300.BASE_LEVELS[self.bw]
        r = _RX2300.RECORDS[base]
        rows, d = self._hops.band(np.asarray(x, float), base, hz, r.lead * r.dw50)
        hits, j, g = _RX2300.best_whole(*_RX2300._onset_columns(rows, base), base)
        return hits, d + j * _RX2300.hop(base), g

    def _rec3_mag(self, x: np.ndarray, onset: int, g: int) -> np.ndarray:
        base = _RX2300.BASE_LEVELS[self.bw]
        r = _RX2300.RECORDS[base]
        x = np.concatenate([np.zeros(r.lead * r.dw50), np.asarray(x, float)])[onset:]
        return _RX2300._band_mag(x, base, len(x) // r.dw50)[g:]

    def _index_alignment(self, x) -> tuple[int, int, int, np.ndarray | None]:
        """Which index-law record this audio holds a frame of, and where its
        columns light: ``(level, hits, of, band magnitudes)``.

        The base level is asked first and on its own terms — it is what a healthy
        link runs at, :meth:`_rec3_alignment` is the cheap score, and every
        alignment it takes holds all 395 columns. Only when it declines is the rest
        of the family scored, and that is where a peer that dropped a
        gear turns up: a record-2 over reaches 24 of 24 of its own reference
        columns on audio the base level reads as 5. The family is the session
        bandwidth's: BW2750 includes its independently measured records 101/102,
        not the differently allocated BW2300 records 1/2.

        The magnitudes are None for audio that is not an over, and also for a
        record named in a window too short to hold it whole. Those are not the same thing and
        neither is a frame that failed — a window that does not reach the last
        column has shown nothing about the frame, so it is declined rather than
        counted against the NAK budget  [see :meth:`_undecoded_over`].

        ``hits`` and ``of`` are the record's own reference columns, not the base
        level's. Both records tabled here happen to carry 24, so the guard reads on
        one scale; the comparison is written as a ratio anyway, because that is the
        thing being claimed and the coincidence is not. The audio is read where
        the peer's carriers sit  [see _peer_hz].
        """
        hz = self._peer_hz
        x = np.asarray(x, float)
        base = _RX2300.BASE_LEVELS[self.bw]
        hits, onset, g = self._rec3_at(x, hz)
        if hits >= _OVER_GUARD_MIN:
            r = _RX2300.RECORDS[base]
            return _IndexAlignment(base, hits, _OVER_REF_COLS,
                self._rec3_mag(_RX2300.retune(x, hz), onset, g),
                onset + (g - r.lead) * r.dw50)
        others = tuple(lv for lv in _RX2300.INDEX_LEVELS_BW[self.bw] if lv != base)
        partial = None
        weak = []
        for lv, ref, of, at in _RX2300.index_guard(x, others, hz, self._hops):
            if not of or ref * _OVER_REF_COLS < _OVER_GUARD_MIN * of:
                r = _RX2300.RECORDS[lv]
                if (of == _OVER_REF_COLS and ref >= _OVER_CRC_MIN
                        and len(x) - at >= r.ncols * r.dw50
                        and (tried := self._speculated_at(x, lv, at))):
                    weak.append(tried)
                continue
            r = _RX2300.RECORDS[lv]
            seg = _RX2300.retune(x, hz)[at:]
            ncols = len(seg) // r.dw50
            if ncols < r.ncols:
                partial = partial or (lv, ref, of, None)
                continue
            # Keep the tail: the raw-stream route must distinguish a completed
            # low-speed window from a peer still keying its next frame.
            return _IndexAlignment(lv, ref, of, _RX2300._band_mag(seg, lv, ncols), at)
        # Reference loss is not necessarily payload loss: the robust decoder
        # can correct a frame that this fast detector would discard. Refine at
        # most two alignments per nominated record; only CRC-clean candidates
        # enter the ordinary tail, link-setup, echo and delivery checks. A failed
        # speculative decode remains unrecognized audio and must never key a NAK.
        tuned = _RX2300.retune(x, hz) if weak else x
        for lv, at in weak:
            for onset, g, mag in _RX2300._alignments(tuned, 2, lv):
                ref, _, _ = _RX2300._guard_scores(mag, lv)
                if ref[g] < _OVER_CRC_MIN:
                    continue
                if _RX2300.frame_at(mag[g:], lv).crc_ok:
                    return _IndexAlignment(lv, int(ref[g]), _OVER_REF_COLS, mag[g:],
                                           onset + g * _RX2300.RECORDS[lv].dw50)
            if at is not None:
                self._speculated.append((lv, at))
        return _IndexAlignment(*(partial or (base, max(hits, 0), _OVER_REF_COLS, None)))

    def _speculated_at(self, x: np.ndarray, lv: int, at: int) -> tuple | None:
        """Where on the stream the frame at ``x[at]`` sits, or None once a
        speculative decode of it has failed: a scan every 31 ms would otherwise
        decode it again for as long as it stays in the buffer."""
        start = self._hops.start(x)
        if start is None:
            return lv, None
        at += start
        half = _RX2300.RECORDS[lv].dw50 // 2
        if any(k == lv and abs(at - t) < half for k, t in self._speculated):
            return None
        return lv, at

    def _peer_data_over(self, samples) -> list[bytes]:
        """The bodies of the blocks a DATA over in this audio carries, or empty.

        **An over is one or two blocks** [spec 04 §4.1], and which is a property
        of the burst rather than of the bandwidth: at BW500 a 796-column burst
        carries two frames and a 403-column one carries one — 45 of one and 6 of
        the other over a whole logged session, and the burst's own measured length
        is what says which  [rx.varahf500.frames_carried]. The wide bandwidths key
        one block an over on every recording held, so their branch returns a list
        of one and the caller does not care which bandwidth it is reading.

        Ninety bytes at the wide base level, forty-eight at the record below it,
        forty-four at BW500 level 4 and thirty-five at its record 2: the level is
        not signalled anywhere but in the waveform, so it is
        :meth:`_index_alignment` — and at BW500 the reference-column score of
        ``decode_burst_frames`` — that names it and the body's length that
        follows. The host is handed the payload either way  [see :meth:`_deliver`].

        A recogniser and nothing else: it decides whether the audio is the one
        received burst an initiator answers by keying, and hands the body back for
        :meth:`_answer_data_over` to deliver and answer. Delivering from here was
        the fault: :meth:`VaraIO.data` runs the host's mail client, which answers
        the greeting by calling :meth:`send` straight back into this object, so
        the host would be answering a burst still being identified, with the echo
        window and the turn accounting untouched.

        Length used to be the whole test, and length is not evidence of anything.
        The segmenter force-closes a bracket at 6 s, so on a busy channel, or with
        the station's other modem running, or on band noise above the gate's enter
        threshold, it hands over 6-second pieces of whatever is on the frequency;
        answering those means keying the transmitter at an unrelated station.

        So the audio has to be positively identified, cheapest test first. A
        bandwidth with no validated codec is answered no, which is the fail-closed
        reading of having no recogniser rather than the old reading of having no
        objection.

          1. it carries an index-law frame — ``_OVER_GUARD_MIN`` of the 24
             reference columns of one of them line up (~35 ms base, +26 ms for the
             rest of the family, no decoding);
             a complete lower-speed frame with at least ``_OVER_CRC_MIN`` hits
             may instead be nominated for a CRC-only decode attempt;
          2. that frame turbo-decodes with a clean CRC-16;
          3. it is not a link-setup. A link-setup is step 4 of a *connect* and never
             an over to answer, and it is the only wideband frame that names a
             station — so this is where a stranger opening a session on our
             frequency is caught (it names them), and our own link-setup coming
             back through the receiver with it (it names us);
          4. it is not an over we keyed. A DATA over names nobody, so the frame
             carries nothing to tell ours from the peer's — but we have the ninety
             bytes we put on the air, and they are exact. Without this the whole
             connect-phase argument above has no data-phase counterpart: our own
             wideband bursts return through the rig's monitor decoding perfectly,
             because they are real and they are ours — measured on the 2026-08-06
             KC9GHZ recording, where our own link-setup comes back just after 51 s
             at 24 of 24 reference columns with a clean CRC and the callsign it
             names is this station's. A DATA over travels that path with nothing to
             name it, so delivering one hands our own outgoing mail back to the
             host as received mail.

        Anything that fails is not answered, with one exception: a burst that
        passes the strong reference gate in (1) and fails (2) has been identified as an over and cannot be
        read, and it returns ``[_UNDECODED]`` rather than nothing so that
        :meth:`_answer_data_over` can say so on the air. A missed over costs a
        retry; keying on someone else's transmission costs rather more than that.

        **BW500 needs a CRC-clean anchor for an unread-window verdict.** Its gates
        are one call — ``decode_stream`` scores the reference columns of both
        speed levels, decodes, and drops a link-setup for itself. Our own
        emission decodes from its detected span — the alignment lock is
        differential and reaches back over the nine lead-in columns the
        transmitter renders silent  [``tests/kestrel/test_bw500_cut_head``] —
        and is refused as a body we keyed (4). An all-bad burst names nothing
        and is not reported as an over we could not read: a CRC-clean non-echo
        frame inside an incomplete peer window identifies that window, and its
        missing partner draws the measured narrow NAK. The one window that
        needs no anchor is the peer's first over, where nothing of ours has
        been keyed and an all-bad burst cannot be ours  [see _first_over_owed].

        Whose turn it is is deliberately *not* a gate here. The turn law is strict
        alternation  [spec 05 §5.4], so an over arriving while we hold the turn is
        one of three things and not two: ours (4), a peer that has taken the turn
        back, or a station we are not in session with. No recording shows how a
        gateway asks for the turn — the one turn-request ever captured is the
        caller's, and our own has never been answered on air — so a peer that
        simply starts sending again is a live possibility, and refusing its overs
        on a turn state that stale would be a station that has stopped listening to
        a gateway still talking. Nothing in the frame separates that peer from the
        stranger, so :meth:`_answer_data_over` answers both alike and reads the
        turn off how many of them arrive  [see :meth:`_over_into_our_turn`].

        What this still cannot do is tell a stranger's mid-session DATA over from
        our peer's. Decoded off air, a base DATA over is 90 bytes of the session's
        byte stream and a 2-byte CRC — no address field, no session id, nothing
        outside the payload that names a station. So an over is not claimed to be
        addressed to us, only to be an over rather than a connect and not one of
        ours; what narrows it further is session state the caller holds (CONNECTED,
        initiator), not anything the frame carries.
        """
        x = np.asarray(samples, dtype=np.float64)
        secs = len(x) / MK.FS
        if (read := self._level_read) is not None:
            if not read.acquired:
                return []
            hold = getattr(self, '_admission_hold', False)
            # Buffer-relative PHY reads cannot identify a runtime generation
            # without its indexed receive context.
            observations = read.observations if self.receive_context is not None else ()
            decisions = self._gate_receive_attempt(observations,
                lambda: self._resume_data_read(x, read=read, hold=hold))
            if decisions is None:
                return []
            if (not self._read_matches(read)
                    and not self._covered_observations(observations)
                    and 'X' not in decisions):
                return []
            bodies = (self._span_data_bodies(observations, decisions, read.non_data_origins,
                                            matches=self._read_matches(read))
                      if observations else
                      [b for b in read.frames if b not in self._keyed_bodies])
            if any(d == 'X' for d in decisions):
                self._rx_read = (observations[0].origin.level, None)
                self._holds_envelope = 'double' if len(observations) > 1 else 'single'
                return bodies
            if read.broadcast:
                return []
            bodies = [b for b in bodies if b is not None]
            if bodies:
                if read.end is not None:
                    self._note_frame_end(read.end, len(x))
                if not (self.bw == '500' and 1 <= read.level <= 4):
                    self._peer_over_state = None
                    same = self._rx_read[0] == read.level
                    closes = _phy.over_is_last(bodies[-1], self.caller)
                    self._peer_paired_500 = len(bodies) > 1 and same and not closes
                    self._peer_run_500 = (0 if len(bodies) > 1 or closes
                                          else self._peer_run_500 + 1 if same else 1)
                self._rx_read = (read.level, read.quality)
                self._note_close_level([b for b in bodies if b is not None])
            return bodies
        if self.bw == "500":
            return self._peer_data_over_500(x, secs)
        if self.bw not in _RX2300.BASE_LEVELS:
            self.io.log(f"rx {secs:.1f} s burst at BW{self.bw}: no over recogniser "
                        "for this bandwidth — not answering")
            return []
        base = _RX2300.BASE_LEVELS[self.bw]
        # ONE WINDOW MAY HOLD TWO OVERS. A VARA HF sender keys them back to back
        # inside one PTT once a delivery has had a run of successes: on the links
        # of 2026-09-09 its keyings run 4.38 s until the seventh over of a
        # four-message fetch, where it keys 8.60 s. Read off that capture the two
        # frames are column-contiguous, 24 of 24 reference columns and CRC-clean
        # each, 89 payload bytes each — and a station that reads only the first
        # loses the other's 89 bytes outright and acknowledges a window it has
        # half of. What follows an over is searched rather than assumed to start
        # at the record's own next column: nothing measures the gap between two
        # overs of one window, and the alignment search is what would have to find
        # it either way. Nor is the first frame found the first keyed: two clean
        # frames tie on reference columns, and which one the search takes is a
        # matter of hundredths in the band share, so the audio ahead of it is
        # searched too.
        alignment = self._index_alignment(x)
        lv, hits, of, mag = alignment
        level = _phy.host_level(self.bw, lv)
        matches = self._resend_matches(level)
        lower = not matches and self._lower_retry(level)
        if not matches and not lower and not self._previous_base_retry_rate(level):
            return []
        rec = "" if lv == base else f" at record {lv}"
        if mag is None:
            why = ("not a wideband over" if lv == base
                   else "an over this buffer does not hold whole")
            useful, cp = _RX2300.cp_repetition(x)
            ofdm = (f", CP-OFDM {useful}+{_RX2300.CP_SAMPLES} at {cp:.2f}"
                    if cp >= _RX2300.CP_FLOOR else "")
            self.io.log(f"rx {secs:.1f} s burst: {hits}/{of} reference columns"
                        f"{rec} — {why}, not answering{ofdm}")
            return []
        fr = _RX2300.frame_at(mag, lv)
        reads = self._window_reads(x, (lv, hits, of, mag, fr,
                                     getattr(alignment, 'sample_start', None)))
        if lower and not all(item[3] is not None and item[3].crc_ok for item in reads):
            return []
        observations = tuple(LocatedFrame(i,
            frame.origin if frame is not None and frame.origin is not None else
            (self._decode_context or self.capture_context()).origin(
                start, end, _phy.host_level(self.bw, lv), int(self.bw)),
            bytes(frame.payload) if frame is not None and frame.crc_ok else None)
            for i, (lv, hits, of, frame, start, end) in enumerate(reads))
        decisions = self._gate_receive_attempt(observations, lambda: None)
        if decisions is None:
            return []
        if not fr.crc_ok and not any(item[3] is not None and item[3].crc_ok for item in reads):
            if not matches:
                return []
            self.io.log(f"rx {secs:.1f} s burst: {hits}/{of} reference columns"
                        f"{rec} but the frame will not decode")
            return [_UNDECODED]
        frame = bytes(fr.frame_bytes)
        if fr.crc_ok and self._repeated_link_setup(frame):
            return []
        if fr.crc_ok and VF.is_link_setup(frame):
            who = VF.caller_from_link_setup(frame)
            whose = ("our own transmission back through the receiver"
                     if who == self.caller else f"{who} opening a session")
            high_speed, ask = VF.link_setup_marks(frame)
            self.io.log(f"rx wideband link-setup naming {who} "
                        f"({'high speed capable' if high_speed else 'speed limited'}, ask {ask})"
                        f" — {whose}, not answering")
            return []
        if fr.crc_ok and bytes(fr.payload) in self._keyed_bodies:
            self.io.log(f"rx wideband over: {hits}/{of} reference columns{rec} "
                        "and a body we keyed — our own transmission back through "
                        "the receiver, not answering")
            return []
        clean = [item for item, decision in zip(reads, decisions) if decision == 'F']
        spans = [item[5] - item[4] for item in clean]
        if spans:
            self._note_frame_end(clean[-1][5], len(x))
        bodies = []
        for (lv, hits, of, frame, start, end), decision in zip(reads, decisions):
            if decision != 'F':
                bodies.append(None)
            else:
                self._rx_read = (_phy.host_level(self.bw, lv), frame.quality)
                bodies.append(bytes(frame.payload))
        self._note_close_level([b for b in bodies if b is not None])
        return bodies

    def _window_reads(self, x: np.ndarray, found: tuple | None = None,
                      offset: int = 0, followed: bool = False) -> list[tuple]:
        """Ordered located frames and energetic unknown intervals, with positions.

        Unknown and failed regions are holes in the same window. Audio
        ``followed`` by a located frame ends in that frame's lead-in, so keying
        at its end is the next frame, not a hole.
        """
        if found is None:
            alignment = self._index_alignment(x)
            lv, hits, of, mag = alignment
            fr, position = None, getattr(alignment, 'sample_start', None)
        else:
            lv, hits, of, mag, fr = found[:5]
            position = found[5] if len(found) > 5 else None
        r = _RX2300.RECORDS[lv]
        whole = r.ncols * r.dw50
        if mag is None:
            keyed = _RX2300.detect_overs(x, min_len=whole // 2)
            return [(lv, hits, of, None, offset, offset + len(x))] if keyed else []
        fr = fr or _RX2300.frame_at(mag, lv)
        if fr.crc_ok and (VF.is_link_setup(bytes(fr.frame_bytes))
                          or bytes(fr.payload) in self._keyed_bodies):
            return []
        start = max(len(x) - len(mag) * r.dw50, 0)
        end = len(x) - len(_after_frame(x, mag, r))
        if position is not None:
            capture = self._decode_context or self.capture_context()
            fr.onset, fr.column = position, 0
            fr.origin = capture.shifted(offset).origin(position,
                position + r.ncols * r.dw50, _phy.host_level(self.bw, lv), int(self.bw))
        ahead, behind = x[:start], x[end:]
        if len(behind) >= whole:
            trailing = self._window_reads(behind, offset=offset + end)
        elif (not followed and not getattr(self, '_window_read_open', False)
              and _window_state(mag, r) == _KEYING):
            trailing = [(lv, 0, 0, None, offset + end, offset + len(x))]
        else:
            trailing = []
        return ((self._window_reads(ahead, offset=offset, followed=True)
                 if len(ahead) >= whole else [])
                + [(lv, hits, of, fr, offset + start, offset + end)]
                + trailing)

    def _reset_resend_models(self) -> None:
        """A new link: both climb runs from level 4, where every observed link
        began, no hold, and nothing learned of the peer's ladder."""
        self._tx_climb = self._rx_climb = (0, 4)
        self._rx_hold = None
        self._peer_steep = None

    def _note_recovery(self) -> None:
        """A wideband chain recovered: hold its first failed level, and learn
        which fall model the peer sends by."""
        if self._rx_resend is not None and self.bw != "500" and self._link_high_speed:
            self._rx_hold = (self._rx_resend[0], None)
            start, failures, run = self._rx_resend
            if self._rx_read[0] != self._expect_level:
                self.io.log(f"retry admitted at level {self._rx_read[0]}; "
                            f"our prediction was {self._expect_level}")
            if (self._peer_steep is None and len(failures) == 1
                    and run is not None and run >= 12):
                normal = _resend_level(self.bw, start, failures, run)
                steep = _resend_level(self.bw, start, failures, run, steep=True)
                if normal != steep and self._rx_read[0] in (normal, steep):
                    # The first unambiguous fall decides once per link: a reference
                    # implementation never shows the steep fall as a sender, and the sender's
                    # model is assumed to match its receiver's expectation.
                    self._peer_steep = self._rx_read[0] == steep
                    model = "steep" if self._peer_steep else "reference implementation"
                    self.io.log(f"peer retry model learned: {model}, from level {start}")

    def _note_close_level(self, bodies: list[bytes]) -> None:
        """The level the peer's close names for our next delivery, which is the
        one level it will read it at: 1 to 4 on a speed limited link, up to what we key
        on a high speed capable one  [see arq.phy.TX_CEILING]."""
        if bodies:
            self._note_recovery()
            if self._rx_resend is not None:
                self._recovery_report('received')
            self._rx_resend, self._rx_failed = None, False
            self._nak_data_due = False
            self._delivery_read = not _phy.over_is_last(bodies[-1], self.caller)
        close = bodies[-1] if bodies else b""
        top = _phy.tx_ceiling(self.bw) if self._link_high_speed else 4
        if (self.tx_level is None and close
                and _phy.over_is_last(close, self.caller) and close[-2] >= 1):
            named = close[-2]
            level = _phy.level_key(self.bw, min(named, top))
            self._tx_requested = named
            if self._link_high_speed:
                self._close_low = min(self._close_low, named)
                if level != self._rec500:
                    self.io.log(f"{self.called}'s close names level {named} for "
                                "our next delivery")
            self._rec500 = level

    def _peer_data_over_500(self, x: np.ndarray, secs: float) -> list[bytes]:
        """:meth:`_peer_data_over` at BW500, where one call is all four gates.

        ``decode_stream`` uses the shared locator and retains incomplete over
        observations  [rx.varahf500.DecodeResult]. A
        link-setup decodes CRC-clean and is not a data frame, so gate 3 is that
        classification and needs nothing here.

        A partial read is not delivered. When a CRC-clean non-echo frame
        identifies the peer window, its missing partner creates unread DATA
        debt rather than leaving the preceding positive ACK outstanding.

        The peer's first over has no CRC-clean anchor to identify it by and is
        the one window that needs none: nothing of ours has been keyed, so an
        all-bad burst there is not our echo  [see _first_over_owed]. It is
        reported as an over that would not decode, which owes the measured
        recovery rather than a token  [see _undecoded_over].
        """
        if not self._base_window_owned():
            return []
        res = self._resend_decoded or _RX500.decode_stream(
            _shift500.retune(x, self._peer_hz), expect_pair=self._peer_pairs_500,
            quality_samples=x, context=self._decode_context or self.capture_context())
        # Under a high prediction this reader is only the clean base retry's.
        if (self._rx_resend is not None and self._expect_level > 4
                and not (res.complete and res.data_frames
                         and all(f.crc_ok and bytes(f.payload) + bytes([f.marker])
                                 not in self._keyed_bodies for f in res.data_frames))):
            return []
        observations = (res.observations if self.receive_context is not None
                        or any(f.origin is not None for f in res.frames) else ())
        hold = getattr(self, '_admission_hold', False)
        decisions = self._gate_receive_attempt(observations,
            lambda: self._resume_data_read(x, result=res, hold=hold))
        if decisions is None:
            return []
        if 'X' in decisions and (self._covered_observations(observations)
                                  or self._admission_decisions):
            self._rx_read = (observations[0].origin.level, None)
            self._holds_envelope = 'double' if len(observations) > 1 else 'single'
            return self._span_data_bodies(observations, decisions,
                _phy.base_non_data_origins(res.frames),
                matches=self._resend_matches(observations[0].origin.level)
                    or res.complete and all(f.crc_ok for f in res.data_frames)
                    and self._previous_base_retry_rate(observations[0].origin.level))
        if any(_BEACON.is_broadcast_frame(frame) for frame in res.frames):
            self.io.log('rx KISS broadcast while linked — not session DATA; not answering')
            return []
        got = res.data_frames
        if (got and not self._resend_matches(got[0].level)
                and not (res.complete and all(f.crc_ok for f in got)
                         and self._previous_base_retry_rate(got[0].level))):
            return []
        if not got:
            if any(f.crc_ok and self._repeated_link_setup(bytes(f.frame_bytes))
                   for f in res.frames):
                return []
            # A span that holds no frame the decoder could reach may still be
            # an over: its grid locks where its bytes do not  [_unread_over_500].
            locked = self._unread_over_500()
            if locked and self._first_over_owed():
                self.io.log(f"rx {secs:.1f} s burst at BW500 that will not decode "
                            f"— {self.called}'s first over is owed and this "
                            "burst is not ours")
                return [_UNDECODED]
            if locked and self._unread_over_follows_ack():
                self.io.log(f"rx {secs:.1f} s burst at BW500 that will not decode "
                            f"behind over #{self._peer_over}, which {self.called} "
                            "has taken our answer to — the unread over is owed, "
                            "not another acknowledgement")
                return [_UNREAD_OVER]
            self.io.log(f"rx {secs:.1f} s burst at BW500: no data frame in it — "
                        "not answering")
            return []
        good = [bytes(f.payload) + bytes([f.marker]) for f in got if f.crc_ok]
        if any(b in self._keyed_bodies for b in good):
            return []
        if not res.complete and not good:
            unread = res.refined_lock >= _UNREAD_LOCK or res.unread_shape
            if unread and self._first_over_owed():
                return [_UNDECODED]
            if (unread and self._unread_over_follows_ack()
                    and got[0].burst_columns >= _UNREAD_OVER_MIN_COLS):
                return [_UNREAD_OVER]
            return []
        single_override = False
        if not res.complete and good:
            one = good[0]
            if (self._link_high_speed and got[0].crc_ok
                    and self._peer_double_verdict(level=got[0].level) == 'NONE'
                    and (one[-1] & (COMP.TEXT_FLAG | 1) or _phy.over_is_last(one, self.caller))
                    and not any(f.crc_ok for f in got[1:])):
                got = got[:1]
                single_override = True
            elif not (self._peer_delivery_open or self._rx_window.W is not None
                      or self._rx_window.A is not None and self._rx_window.A.kind == 'nak'):
                return []
        bodies = [bytes(f.payload) + bytes([f.marker]) if f.crc_ok else None for f in got]
        if not res.complete and not single_override and any(b is not None for b in bodies):
            if len(bodies) == 1:
                bodies = ([None] + bodies if getattr(got[0], 'fk', 0) else bodies + [None])
        if any(b is None for b in bodies):
            if all(b is None for b in bodies):
                return [_UNDECODED] if self._first_over_owed() else []
            self._rx_read = (got[0].level, getattr(got[0], 'quality', None))
            return bodies
        if any(b in self._keyed_bodies for b in bodies):
            self.io.log(f"rx {secs:.1f} s burst at BW500 carries a body we keyed "
                        "— our own transmission back through the receiver, not "
                        "answering")
            return []
        if not self._resend_matches(got[0].level):
            self.io.log(f"CRC-clean retry at level {got[0].level}, predicted "
                        f"{self._expect_level} — accepting "
                        + ("a base-level retry" if self._expect_level > 4
                           else "an earlier requested rate"))
        last = self._peer_over_state
        same = bool(last) and last[0] == got[-1].level
        self._read_streak = self._read_streak + 1 if same else 1
        self._note_peer_500(got[-1].level, bodies)
        self._rx_read = (got[-1].level, getattr(got[-1], "quality", None))
        if self._resend_decoded is None:
            self._note_frame_end(max(_phy.base_frame_end(frame, i)
                                     for i, frame in enumerate(got)), len(x))
        self._note_close_level(bodies)
        self.io.log(f"rx BW500 burst: {len(bodies)} frame(s) at level "
                    f"{got[0].level}, CRC clean, not a connect — a DATA over of "
                    "this session")
        return bodies

    def _nak_on_tape(self) -> bool:
        """The responder's NAK at every bandwidth and the caller's at BW2300 are
        what a VARA HF sender has been taped dropping a record for; a caller's at
        the others never has."""
        return self.role == "responder" or self.bw == "2300"

    def _tx_nak(self) -> bool:
        """Key the 8-symbol NAK for our end of the link. True when a burst
        reached the air.

        Role picks ours out of the link's pair, as the control bursts do
        [vara_frames, nak]: the receiver that failed the over keys it — the caller
        in RESPONDER, the responder in CALLER.

        Only a NAK a VARA HF sender has been taped answering goes out
        [see :meth:`_nak_on_tape`].
        """
        if not self._nak_on_tape():
            self.io.log("no caller's NAK is on tape for this link")
            return False
        burst = VF.nak(self.called, self.bw)[self.role == "responder"]
        self._key(True)
        try:
            sent = self._transmit_audio(MK.synth_tone_pairs(burst), packet_kind="data-nak")
            if sent:
                self._peer_run_500, self._peer_paired_500 = 0, False
            return sent
        finally:
            self._key(False)

    def _owe_unread_over(self) -> bool:
        return self._undecoded_over(defer=True)

    def _consume_located_unread(self) -> None:
        if self._unread_over_500():
            self._pair_loss_500 = False
            self._owe_unread_over()

    def _undecoded_over(self, *, defer=False) -> bool:
        self._undecoded += int(not (self.bw == '500' and self.role == 'initiator'
                                   and not self._link_high_speed))
        if self._undecoded > _OVER_NAK_MAX:
            self._close_stalled_link()
            return True
        crc = self._link_high_speed and self._expect_level <= 4
        if crc:
            self._rx_read = self._expect_level, None
        self._received_data_phase()
        self._perform_rx_actions(self._receive_window_event('X', level=self._rx_read[0],
            verdict=self._peer_double_verdict()))
        deferred = defer or not crc and ((self.bw == '500' and self.role == 'initiator'
                            and not self._link_high_speed) or self._has_idle_over_nak())
        self._owed_recovery = deferred
        self._rx_nak_form = ('crc' if crc
                             else 'direct')
        if deferred:
            self.io.log(f"{self.called}'s over will not decode — keying nothing into its turnaround; "
                        'the acknowledgement ladder stops here')
        self._perform_rx_actions(self._receive_window_event('E', peer_keying=deferred))
        self._held_answer = None
        self._owed_block = self._nak_data_due = True
        self._answer_owed = _OWED_OVER
        return True

    def _close_stalled_link(self) -> None:
        self._recovery_report('closing')
        self.io.log('receive recovery budget exhausted — closing the link without progress')
        self._recording_reason = 'inactivity or recovery budget exhausted'
        self.disconnect()

    def _grant_rx_window(self, *, greeting=True) -> None:
        self._rx_nak_form = 'missing'
        if greeting and not self._rx_window.before_data:
            self._greeting_at = time.monotonic()
        self._receive_window_event('G', greeting=greeting)

    def _consume_setup_grant(self) -> None:
        # Only an aired grant consumes setup provenance. Refusal and query
        # reconstruction leave it pending; later handovers cannot renew it.
        if self._setup_grant_pending:
            self._setup_grant_pending = False
            if self._rx_window.before_data:
                self._setup_greeting_at = time.monotonic()

    def _close_expired_greeting(self) -> bool:
        if (self._rx_window.before_data and self._setup_greeting_at is not None
                and time.monotonic() - self._setup_greeting_at >= _PRE_GREETING_MAX_S):
            self.io.log('pre-greeting session give-up cap exhausted')
            self._perform_rx_actions(self._receive_window_event('R', session_budget=False))
            return True
        return False

    def _rx_query(self, *, event='Q', phase=None, query_start=None,
                  explicit=True, recognized=True) -> bool:
        if self._close_expired_greeting():
            return False
        self._consume_located_unread()
        if recognized:
            self._peer_heard_at = time.monotonic()
            self._peer_polled()
        machine = self._rx_window
        machine.high_speed = self._link_high_speed
        if machine.A is None and machine.W is None and self._query_data_due:
            self._grant_rx_window()
        start = query_start
        if start is None:
            start = (self._idle_end - _span(self._idle_kind) / MK.FS
                     if recognized and not explicit else self._query_audio_at())
        single = (machine.W is not None and self._decoded_frame_end is not None
                  and start < self._decoded_frame_end + self._companion_samples() / MK.FS)
        a = machine.A
        if machine.W is None and a is not None and a.kind in ('continue', 'frame10'):
            self._rx_nak_form = ('missing' if self._link_high_speed or phase is not None
                                 else 'direct')
        budget = (self._since_progress < _MAX_WITHOUT_PROGRESS
                  and (a is None or a.kind != 'nak' or self._reacks < _REACK_MAX))
        if not budget and a is not None and a.kind == 'nak':
            self.io.log('unread window still missing — recovery budget exhausted')
        actions = self._receive_window_event(event, phase=phase, inside=self._answer_unheard(start),
            single=single, explicit=explicit, recognized=recognized, budget=budget,
            bw500_poll=self.bw == '500' and phase == 1)
        return self._perform_rx_actions(actions)

    def _prepare_rx_window(self) -> bool:
        machine = self._rx_window
        machine.high_speed = self._link_high_speed
        w = machine.W
        prepared = []
        for frame in w.frames[:1] if w.partial else w.frames:
            payload = _phy.vara_payload(frame.body, caller=self.caller, body_len=len(frame.body))
            if self._cipher is not None:
                try:
                    payload = self._cipher_apply("decrypt", payload, w.level)
                except Exception as exc:
                    self._cipher_failed(exc)
                    return False
            if machine.mode == 'TEXT' and frame.compressed:
                decoded = COMP.decode_text(payload)
                prepared.append(RW.Prepared(decoded.data, decoded.error))
            else:
                prepared.append(RW.Prepared(payload))
        placement = machine.placement(prepared)
        parser = None
        parsed = None
        if machine.mode == 'FILES' and not placement.error:
            parser, parsed = self._rx_compression.preview_files(placement.new)
        actions = machine.commit(prepared, files=parsed,
            answer_before=self.turn != _TURN_PEER)
        return self._perform_rx_actions(actions, parser=parser)

    def _perform_rx_actions(self, actions, *, parser=None, final_repeat=False) -> bool:
        if not self._rx_window.before_data:
            self._setup_greeting_at = None
        keyed = False
        previous_answering = self._answering
        self._answering = True
        try:
            for action in actions:
                if isinstance(action, RW.Ready):
                    keyed |= self._prepare_rx_window()
                elif isinstance(action, RW.Commit):
                    if parser is not None:
                        self._rx_compression = parser
                        parser.files = self._rx_window.files
                    if action.progressed:
                        self._progressed()
                elif isinstance(action, RW.Emit):
                    self._deliver_block(action.data)
                elif isinstance(action, RW.Key):
                    if action.kind == 'nak' and action.budgeted and self._reacks >= _REACK_MAX:
                        self._rx_window.sent(action, False)
                        self._consume_located_unread()
                        self._perform_rx_actions(self._receive_window_event('R', budget=False))
                        continue
                    first = not self._rx_window.A.sent
                    if first:
                        self._peer_received_phase = self._rx_window.A.phase
                        self._peer_fresh = True
                    self._rx_key_active, self._rx_key_sent = True, False
                    try:
                        if action.reanswer:
                            self.io.log(f'answering again for over #{self._peer_over}: {action.kind}')
                            if action.kind == 'final':
                                if final_repeat:
                                    self._repeat_final_ack()
                                else:
                                    self._recover_rx_final()
                            elif action.kind == 'frame10':
                                self._pair_loss_500 = True
                                self._tx_over_continue()
                            elif action.kind == 'continue':
                                self.io.log('saved positive answer identified — re-keying it')
                                answer = (OVER_CONTINUE_GENERATED if action.form == 'query32'
                                          else self._rx_window.A.original)
                                self._tx_continue_answer(answer, action.step)
                            else:
                                self._key_rx_nak(reanswer=True, budgeted=action.budgeted)
                        elif action.kind == 'nak':
                            self._owed_block = self._nak_data_due = self._query_data_due = True
                            self._answer_owed = _OWED_OVER
                            self._held_answer = None
                            self._key_rx_nak(budgeted=action.budgeted)
                        elif action.kind == 'frame10':
                            self._held_answer = None
                            self._pair_loss_500 = self._owed_block = True
                            self._next_500 = self._expect_level = max(1, self._rx_read[0] - 1)
                            self._lv_owed = self._lv_prompt = True
                            self._answer_owed = _OWED_OVER
                            self._tx_over_continue()
                        else:
                            self._held_answer = None
                            self._owed_block = self._nak_data_due = self._query_data_due = False
                            self._tx_over_response(action.kind == 'final')
                            a = self._rx_window.A
                            a.step = self._continue_step
                            a.original = (self._over_answer if action.kind == 'final'
                                          else self._reack_frame)
                            if action.kind == 'final' and self.turn == _TURN_PEER:
                                self._answer_owed = _OWED_RELEASE
                    finally:
                        self._rx_key_active = False
                    sent = self._rx_key_sent
                    self._perform_rx_actions(self._rx_window.sent(action, sent))
                    if sent:
                        self._peer_answered = (None if action.kind == 'final'
                                               else self._rx_window.A.phase)
                        self._peer_fresh = False
                        self._peer_query_phase = None
                        if action.kind == 'final':
                            self._peer_delivery_open = False
                    if self._rx_turn_changed:
                        self._rx_turn_changed = False
                        self._perform_rx_actions(self._receive_window_event('T'))
                    keyed |= sent
                    if sent and first:
                        if action.kind == 'nak':
                            self._holds_nak_double = self._rx_window.A.retry_double
                            self._holds_nak_level = self._rx_window.A.retry_level
                        self._peer_answer_keyed(1 if action.kind == 'nak' else
                                                10 if action.kind == 'frame10' else self._continue_step)
                        if action.kind == 'frame10':
                            self._peer_run_500, self._peer_paired_500 = 0, False
                        if action.kind == 'final':
                            self._reset_peer_holds(confirmed=True)
                    if sent and action.reanswer and action.kind == 'continue':
                        self._positive_reacks += 1
                        self._since_progress += 1
                        self._keyed_on_peer_burst = True
                    elif sent and action.budgeted and (action.reanswer or action.kind == 'nak'):
                        self._keyed_on_peer_burst = True
                        self._since_progress += 1
                        self.idle_keyed += 1
                elif isinstance(action, RW.Close):
                    self._record_rx_report(action.report)
                    if action.report.code == 'budget':
                        self.io.log(f'over #{self._peer_over} unacknowledged after '
                                    f'{self._reacks} attempt(s) — closing the link')
                    if action.report.code == 'fault':
                        self.io.compression_error(
                            f'WRONG COMPRESSED DATA offset={self._rx_compression.offset}: '
                            + action.report.reason)
                    self._held_answer = None
                    self._disconnected({'fault': 'payload fault', 'budget': 'inactivity or recovery budget exhausted'}
                                       .get(action.report.code))
                    self._owe_nothing()
                elif isinstance(action, RW.Report):
                    self._record_rx_report(action)
                elif isinstance(action, RW.ResetDecoder):
                    self._rx_compression = COMP.ReceiveCompression(self.session_compression)
        finally:
            self._answering = previous_answering
        machine = self._rx_window
        if not machine.closed and machine.W is None and machine.A is not None and machine.A.kind == 'nak':
            self._held_answer = None
            self._owed_block = self._nak_data_due = self._query_data_due = True
            self._answer_owed = _OWED_OVER
        return keyed

    def _record_rx_report(self, report) -> None:
        self._receive_reports.append(report)
        held = sum(len(b.data) for b in report.blocks)
        self.io.log(f'receive close {report.code}: {report.reason}; '
                    f'unconfirmed=[{report.start},{report.frontier}), '
                    f'rejected={len(report.rejected)}, held={held}, pending={len(report.pending)}')

    def _recover_rx_final(self) -> None:
        a = self._rx_window.A
        saved = a.original if a is not None and a.kind == 'final' else self._over_answer
        if (self.bw in ('2300', '2750') and self._txq
                and saved == ('control', 0)):
            if self.role == 'initiator':
                self._ask_in_gap()
            else:
                self._ask_answerer_turn(not_before=0.0)
        else:
            self._reack_release()

    def _deliver(self, bodies: list[bytes], hold: bool = False, *, verdict=None) -> None:
        if not self._compression_negotiated:
            self._start_compression('OFF')
        self._rx_window.mode = self.session_compression
        verdict = self._peer_double_verdict() if verdict is None else verdict
        limited_pair = self.bw == '500' and not self._link_high_speed
        for body in bodies:
            if body is None:
                w = self._rx_window.W
                if w is not None and len(w.frames) == 2:
                    # Active audio beyond both slots is failure evidence for
                    # this window, not a third frame. Close it before any E
                    # can commit its otherwise clean pair.
                    self._finish_delivery_window(complete=False)
                    return
                self._perform_rx_actions(self._receive_window_event('X', level=self._rx_read[0],
                    verdict=verdict, envelope=self._holds_envelope, limited_pair=limited_pair))
                continue
            last = _phy.over_is_last(body, self.caller)
            ambiguous = last and body[-2:] == b'\x14\x80'
            try:
                _phy.vara_payload(body, caller=self.caller, body_len=len(body))
            except ValueError as exc:
                self._record_rx_report(RW.Report('malformed', str(exc), rejected=body))
                self._perform_rx_actions(self._receive_window_event('X', level=self._rx_read[0],
                    verdict=verdict, envelope=self._holds_envelope, limited_pair=limited_pair))
                continue
            frame = RW.Frame(body, full=bool(body[-1] & 1), last=last,
                compressed=bool(body[-1] & COMP.TEXT_FLAG), hint=_phy.fit_hint(body[-1]),
                ambiguous=ambiguous)
            self._perform_rx_actions(self._receive_window_event('F', frame=frame,
                level=self._rx_read[0], verdict=verdict,
                envelope=self._holds_envelope, limited_pair=limited_pair))

    def _retry_payload(self, body: bytes) -> bytes:
        """TEXT retries may re-encode the same plaintext at another over size."""
        payload = _phy.vara_payload(body, caller=self.caller, body_len=len(body))
        if self.session_compression == "TEXT" and body[-1] & COMP.TEXT_FLAG:
            decoded = COMP.decode_text(payload)
            if decoded.error is None:
                return decoded.data
        return payload



    def _finish_delivery_window(self, complete: bool = True) -> None:
        if self._rx_window.W is not None and (not complete or not self._certain_companion_pending()):
            self._perform_rx_actions(self._receive_window_event('E' if complete else 'C',
                single=complete, peer_keying=not complete))

    def _deliver_block(self, data: bytes) -> None:
        self._peer_quit_at = (time.monotonic() if data == _B2F_QUIT and not self.chat
                              else None)
        if data:
            self.io.data(data)
            self.io.log(f'delivered {len(data)} payload bytes to the host')





    def _answer_data_over(self, samples, hold: bool = False) -> bool:
        registered = self._lv_registered if self._level_read is not None else 0
        limited = self._peer_run_500, self._peer_paired_500, self._peer_over_state
        self._admission_hold = hold
        try:
            bodies = self._peer_data_over(samples)
        finally:
            self._admission_hold = False
        if not bodies:
            return False
        if bodies[0] is _UNDECODED:
            return self._undecoded_over()
        if bodies[0] is _UNREAD_OVER:
            self._acked_at = None
            return self._owe_unread_over()
        return self._accept_data_over(samples, bodies, hold, limited, registered=registered)

    def _accept_data_over(self, samples, bodies, hold, limited, *, registered=0) -> bool:
        """Feed newly decoded frames to W, retaining a partial over's reader."""
        pending_before = self.payload_ledger.pending
        clean = [b for b in bodies if b is not None]
        if not clean:
            self._rx_nak_form = 'direct'
            self._rx_window.high_speed = self._link_high_speed
            self._deliver(bodies, hold, verdict='CERTAIN' if len(bodies) == 2 else 'NONE')
            self._perform_rx_actions(self._receive_window_event('E', single=not hold,
                peer_keying=hold or getattr(self.io, 'receiving', False),
                envelope=self._holds_envelope))
            return True
        self._rx_climb = _climbed(self._rx_climb, self._rx_read[0])
        self._acked_at = None
        if self._rx_read[1] is not None:
            self._report_snr(_phy.host_sn(self.bw, *self._rx_read))
            bitrate = getattr(self.io, 'bitrate', None)
            if bitrate is not None:
                level = self._rx_read[0]
                bitrate(level, _phy.HOST_BPS[self.bw][level - 1], False)
        if (self._link_high_speed and not self._peer_over and self._confirm_start > 4
                and self._rx_read[0] == 4 and not self._rx_failed
                and time.monotonic() - self._confirm_at < _EXPECT_WINDOW[self.bw] / MK.FS):
            self._limited_peer()
        self._undecoded = 0
        self._pair_loss_500 = False
        self._close_echo_window()
        self._peer_poll_at = None
        if self.turn == _TURN_OURS:
            self._over_into_our_turn()
        if not self._admission_decisions and not any(b is None for b in bodies):
            self._holds_envelope = _phy.burst_extent(samples, self.bw, self._rx_read[0])
        self._note_peer_window(self._rx_read[0], clean, False, hold)
        if self._rx_window.W is None:
            self._peer_over += 1
            self._received_data_phase()
        self._peer_delivery_open = True
        says = ('' if self._peer_hint is None else
                f' — the peer says {_delivery_stage(self._peer_hint)}')
        self.io.log(f'rx DATA over #{self._peer_over} '
                    f'({len(samples) / MK.FS:.1f} s) — answering{says}')
        verdict = ('CERTAIN' if any(b is None for b in bodies) and len(bodies) == 2
                   and self._holds_envelope == 'double' else
                   self._peer_double_verdict(limited=limited))
        self._deliver(bodies[registered:], hold, verdict=verdict)
        w = self._rx_window.W
        if w is not None:
            if self._certain_companion_pending() or hold and len(w.frames) == 1:
                self._held_answer = (False, False)
                self._held_samples = self._held_idles = self._held_idle_at = 0
                self._held_at = time.monotonic()
                self._idle_pair_seen = False
                self._held_idle_early = self._idle_complete_exact = False
                reason = 'is still keying' if hold else 'has an open window'
                self.io.log(f'{self.called} {reason} — holding the answer '
                            'for the end of its window')
            else:
                incomplete = any(b is None for b in bodies)
                deferred = incomplete and (self._has_idle_over_nak() or
                    self.bw == '500' and self.role == 'initiator' and not self._link_high_speed)
                if incomplete:
                    self._owed_recovery = deferred
                    self._rx_nak_form = 'direct'
                self._perform_rx_actions(self._receive_window_event('E', single=not hold,
                    peer_keying=hold or deferred, envelope=self._holds_envelope))
        if (self.turn == _TURN_OURS and self._tx_pending is None and self._txq
                and self.payload_ledger.pending > pending_before
                and not getattr(self.io, 'receiving', False)):
            self._tx_data_over()
        return True

    def _certain_companion_pending(self) -> bool:
        """Keep a CERTAIN head while its companion's keying is still open."""
        w = self._rx_window.W
        if not (w is not None and w.verdict == 'CERTAIN'
                and w.expected == frozenset((2,)) and len(w.frames) == 1
                and w.frames[0] is not None):
            return False
        if self._decoded_frame_end is None:
            return True
        judged = self._query_audio_at()
        if self._stream_owns_over and self.bw in _RX2300.BASE_LEVELS and w.level <= 4:
            if self._ov_scanned_at is None:
                return True
            rec = _RX2300.RECORDS[_phy.level_key(self.bw, w.level)]
            judged = min(judged, self._ov_scanned_at - (_PROBE_COLS + 1) * rec.dw50 / MK.FS)
        if judged < self._decoded_frame_end + self._companion_samples() / MK.FS:
            return True
        # A decoder-buffer end is not peer end evidence. The emission tracker
        # must see a fall behind this head, with no later rise, and the reader
        # must scan its quiet lookahead before we can discard the companion.
        if w.level > 4 and self._lv_armed and self._lv_registered:
            fell, end = self._lv_fell, self._lv_registered_end
            return not (fell is not None and end is not None and self._lv_rose is None
                        and (fell + _EDGE_BLOCKS) * _EXPECT_STEP >= end
                        and self._lv_judged >= (fell + 2 * _EDGE_BLOCKS) * _EXPECT_STEP)
        return False

    def _answer_over(self, last: bool, owes_release: bool, hold: bool) -> None:
        if self._rx_window.W is not None and not self._certain_companion_pending():
            self._perform_rx_actions(self._receive_window_event('E', single=not hold,
                                                            peer_keying=hold))

    def _key_over_answer(self, last: bool, owes_release: bool) -> None:
        self._answer_over(last, owes_release, False)

    def _release_held_answer(self, taken: int, *, certain_only: bool = False,
                             clock: bool = False) -> None:
        pending = self._pending_receive
        if pending is not None:
            if self.receive_context.input_clock >= pending['deadline']:
                self._release_receive_attempt()
            if (self._pending_receive is not None
                    and time.monotonic() - pending['started'] >= _ANSWER_HOLD_MAX / MK.FS):
                self._perform_rx_actions(self._receive_window_event('C', peer_keying=(
                    not clock or self._band_busy() or getattr(self.io, 'receiving', False))))
            if self._pending_receive is not None:
                return
        w = self._rx_window.W
        if w is None:
            self._held_answer = None
            return
        if certain_only and w.verdict != 'CERTAIN':
            return
        self._held_samples += taken
        if self._held_at is not None:
            self._held_samples = max(self._held_samples,
                                    int(max(0, time.monotonic() - self._held_at) * MK.FS))
        if self._held_idle_early or self._idle_pair_seen:
            self._held_idle_early = self._idle_pair_seen = False
            self._rx_query(explicit=False, recognized=True, query_start=self._query_start)
        elif (w.verdict == 'CERTAIN' and self._rx_window.state == 'OPEN'
              and not self._certain_companion_pending()):
            self._answer_over(False, False,
                              self._band_busy() or getattr(self.io, 'receiving', False))
        elif self._held_samples >= _ANSWER_HOLD_MAX:
            self._owed_recovery = (self._has_idle_over_nak() or
                self.bw == '500' and self.role == 'initiator' and not self._link_high_speed)
            self._rx_nak_form = 'direct'
            self._perform_rx_actions(self._receive_window_event('C', peer_keying=(
                not clock or self._band_busy() or getattr(self.io, 'receiving', False))))
            if self._rx_window.A is not None and self._rx_window.A.kind == 'nak':
                self.io.log(f'{self.called} has been keying for '
                            f'{self._held_samples / MK.FS:.1f} s with no complete window '
                            '— no positive acknowledgement sent')
        if self._rx_window.W is None:
            self._held_answer = None

    def on_rx_audio(self, samples: np.ndarray, *, sample_start=None,
                    backlog: int = 0) -> None:
        """Read one received burst, then key anything its turnaround owes.

        ``backlog`` is the stream's, as for :meth:`on_rx_stream`, when the
        bracket is handed over."""
        previous_at, self._rx_audio_at = self._rx_audio_at, time.monotonic()
        previous_backlog, self._backlog = self._backlog, backlog / MK.FS
        # A bracket is a burst of its own and does not move the input clock
        # that tells stream rereads of one frame apart  [see _log_stale].
        self._stale_logged_end = -np.inf
        previous_context = self._decode_context
        self._decode_context = self.capture_context(sample_start)
        try:
            with self._mfsk_scan():
                self._read_burst(samples)
                self._release_held_answer(0, certain_only=True)
                self._ask_if_owed()
        finally:
            self._rx_audio_at = previous_at
            self._backlog = previous_backlog
            self._decode_context = previous_context

    def _read_burst(self, samples: np.ndarray) -> None:
        """Demodulate one received MFSK burst and advance the handshake.

        Over a real audio path burst segmentation is a couple of symbols
        imprecise, so when we are waiting for a specific handshake burst we demod
        at that burst's known symbol count if the measured length is close —
        rather than dropping it on an exact-length miss.
        """
        # The graceful close is over the moment the burst is on the air
        # [see disconnect], so this state is only ever the one a close the
        # transport declined leaves behind — and the recovery for that is
        # re-keying it, not answering the peer. Nothing is keyed into a link we
        # have already said goodbye on.
        if self.state == VaraState.CONNECTED and self._peer_ident(samples):
            self._took_peer_ident()
            return
        if self.state == VaraState.DISCONNECTING and self.role == "initiator":
            return

        if self._take_unsolicited_short_nak(samples):
            return

        if (self.state == VaraState.CONNECTED
                and self.turn in (_TURN_PEER, _TURN_ASKED)
                and (self._rx_window.A is not None or self._rx_window.W is not None)
                and (phase := self._peer_answer_query_phase(samples)) is not None):
            self._took_answer_query(phase, query_start=self._query_start)
            return

        if (self.state == VaraState.CONNECTED and self.role == 'responder'
                and not self._stream_owns_responder_control):
            for group in (VF.SESSION_ANSWER_QUERIES_SHORT,
                          VF.SESSION_INTERMEDIATE_ANSWER_QUERIES):
                for phase, kind in enumerate(group):
                    want = np.asarray(self._burst_tones(self.called, kind), np.int32)
                    at = self._answerable_query_fit(samples, kind, want)
                    if at is not None:
                        self._query_start = self._query_audio_at() - (
                            len(samples) - at + getattr(self, '_callback_lag', 0)) / MK.FS
                        self._answer_caller_query(kind, query_phase=phase,
                                                 query_start=self._query_start)
                        return

        # Step 5: the connected-ack is 11 two-tone symbols opening on a fixed
        # preamble  [spec 04 §4.2C] — not a member of the MFSK burst family, so it
        # is recognised here, ahead of the sizing that would try to read it as one.
        # This branch used to accept ANY audio as the ack: ten zero samples, an
        # empty array, a carrier from someone tuning up, our own link-setup tail
        # arriving late off the segmenter. On a live band the segmenter supplies
        # such a trigger almost immediately, so the connect could not fail, and
        # "CONNECTED" carried no evidence the gateway had answered at all.
        if self.role == "initiator" and self.step == _I_LINKSETUP_SENT:
            if self._peer_setup_turn_idle(samples):
                self._took_setup_turn_idle()
                return
            # The stream's count since our link-setup; a transport that only
            # brackets leaves it at zero.
            began = self._heard - self._ack_from - len(samples)
            if began >= _ACK_WINDOW + _ACK_BRACKET_SLACK:
                if self._peer_setup_poll(samples):
                    self._took_setup_turn_idle("idle poll keyed to our call")
                    return
                if self._ack_evidence(samples):
                    self.io.log(f"bracketed connected-ack began {began / MK.FS:.1f} s "
                                "after our link-setup — outside the answer window, "
                                "not ours")
            elif self._ack_evidence(samples):
                self.io.log("rx connected-ack (preamble confirmed) — CONNECTED")
                self._connected_by_ack(self._chat_frame(samples))
                return
            # Deliberately NOT a return. This branch used to swallow every burst that
            # arrived in this step, so one missed ack was terminal even while the
            # gateway was still talking: its repeated connect-response — which means
            # it did not hear our link-setup — could never be recognised.

        # Step 4 (responder): after our connect-response, the next wideband burst
        # should be the initiator's link-setup naming the caller. Only a decode
        # completes the connect; over-length audio that is not a link-setup is
        # waited out rather than acked  [spec 05 §5.3.2].
        if self._awaiting_link_setup() and len(samples) >= _DATA_OVER_MIN:
            if (self._stream_link_setup_at is None
                    or self._heard - len(samples) > self._stream_link_setup_at):
                self._rx_link_setup(samples)
            return

        # Data phase: a gateway DATA over is a wideband OFDM burst, far longer than
        # any MFSK burst. An initiator answers each one with the per-over response
        # (spec 05 §5.3.3) — a responder uses the short DBPSK data-ack instead, so
        # this is deliberately initiator-only. Without an answer the gateway stops.
        # Length is the cheap precondition and _peer_data_over is the decision:
        # answering on length alone keys the transmitter at whatever the segmenter
        # happened to bracket. Not a return — a piece that is not an over may still
        # be a handshake burst, and used to be swallowed here.
        #
        # This is the bracket route, kept for transports that only bracket (the
        # loopback is one). Where the receive stream is fed, _stream_over owns the
        # burst instead and both routes would answer the same over twice — one
        # wasted keying, and one the peer reads as a station transmitting out of
        # turn.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and not self._stream_owns_over
                and len(samples) >= _DATA_OVER_MIN
                and self._answer_data_over(samples)):
            return

        # The gateway granting the turn we asked for. First of the connected-state
        # branches because it is the only one that reads a burst longer than an
        # over, and because everything below would decline it on length alone —
        # which is what a gate riding the band noise open cost this station on
        # 2026-08-22, twice in one session  [see _peer_drained].
        #
        # The length guard is `_stream_grant`'s, for its reason: `_peer_drained`
        # carries none of its own, so a bracket too short to hold the frame can
        # take a grant out of a 32-symbol answer still arriving and key the over
        # across the peer's tail.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and (self.turn == _TURN_ASKED or self._close_asked_at is not None)
                and len(samples) >= _SESSION_NEED
                and self._peer_drained(samples)):
            self._close_echo_window()
            self._turn_granted(samples, VF.SESSION_DRAINED_RESPONDER.name)
            return

        # The gateway handing the channel over unasked, at the end of its own
        # delivery. `_stream_grant` owns this frame on the wide bandwidths and
        # only between a request of ours and its answer; at BW500 the stream route
        # owns the over and nothing shorter, so without this branch the release
        # reaches nothing
        # and the log says "rx burst with 17 symbols — not an MFSK handshake
        # burst". Measured against a VARA HF station on 2026-09-02: the responder
        # answered our control burst at its last over with
        # `session-turn-release-responder`, 17 of 17 carriers keyed to the station
        # we dialled, and then said nothing for 59 s while this station keyed
        # keepalives at a peer that had already given it the channel.
        #
        # The guard is a WINDOW round this frame's own span, the way
        # `_peer_wants_turn` bounds its own: a floor because the release is 17
        # symbols where the 32-symbol frames are twice that, so `_SESSION_NEED`
        # would decline a bracket holding the whole of it — and a ceiling because
        # the recogniser carries none and sweeping a six-second bracket for a
        # 0.73 s payload finds it in band noise. Unbounded it took six windows of
        # the 2026-08-06 KC9GHZ recording that hold no gateway over at all.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_PEER and not self._stream_owns_answer
                and _SESSION_MIN <= len(samples) <= _SESSION_MIN + 6 * MK.HOP
                and self._peer_responder_release(samples)):
            self._took_responder_release()
            return

        # The same handover at 32 symbols. VARA HF keyed the release above at
        # this position in the BW500 run of 2026-09-11 06:37z and
        # `session-drained-responder` at it in the 13:35z rerun, both arms, every
        # ~11.4 s until something took it; the branch above declines it on length
        # and the grant branch above that on the turn, so it reached the release
        # ladder instead and each arm paid 25.9 s of it. What makes it the handover rather than the
        # peer's own cadence is this end's state, and that is `_drained_hands_over`'s
        # [see _took_drained_handover]. `_stream_answer` names it first at the wide
        # bandwidths, where a gateway's short burst never opens the gate that
        # feeds this route at all; here it is BW500's and any transport that only
        # brackets.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_PEER and not self._stream_owns_answer
                and self._drained_hands_over(samples)):
            self._took_drained_handover()
            return

        # The answerer's empty hand-back behind our frame 1, for a transport
        # that only brackets  [see _peer_idle_hand_back].
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and not self._stream_owns_answer
                and len(samples) <= _SESSION_NEED + 6 * MK.HOP
                and self._peer_idle_hand_back(samples, fresh=False)):
            self._hold_handed_back_turn()
            return

        # The same handover as an 11-symbol control burst, named by its tail
        # before the poll below can name it by its preamble.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_PEER and not self._stream_owns_answer
                and _POLL_MIN <= len(samples) <= _POLL_MIN + 6 * MK.HOP
                and self._peer_turn_grant(samples)):
            self._took_turn_grant()
            return

        # The same peer polling with its control burst after our release. The
        # stream route names it first where it runs; here it is the bracket
        # route's, so a transport that only brackets answers it too, and the
        # window is the frame's own span for the release's reason above.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and self.turn == _TURN_PEER and self._released and not self._txq
                and not self._stream_owns_answer
                and _POLL_MIN <= len(samples) <= _POLL_MIN + 6 * MK.HOP
                and self._peer_control_burst(samples)):
            self._took_peer_control(self._chat_frame(samples))
            return

        # The gateway answering an idle frame of ours. Named before the positional
        # branch below can guess at it, because this one is an identification: 31
        # tones keyed to the call we dialled, not a length and a turnaround.
        #
        # What it settles is that the peer is listening, and while the turn is ours
        # that is the precondition for the next over — so a queue drains on it
        # exactly as it drains on the peer's control burst. What it does NOT settle
        # is the turn itself, and it is deliberately not wired to _turn_granted: no
        # recording holds it answering a turn-request, and what those requests drew
        # is the branch above  [vara_frames, SESSION_IDLE_RESPONSE].
        #
        # An empty queue keys nothing, and gives nothing back either. The real
        # VARA that recorded these sessions took this answer and said nothing for
        # 11.7 s, and that silence is a station which had ALREADY RELEASED THE
        # TURN: the consequence, not the act. Reading it as "do not key this
        # instant" is what left the 2026-08-22 session holding a turn it could not
        # spend and probing for an answer the gateway had no way to give. The
        # release is the idle cadence's [see idle_keepalive], which reads the queue
        # once a tick rather than once per burst the peer chooses to answer with.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and (self._peer_idle_response(samples)
                     or self._peer_receive_ack_confirmation(samples))):
            self._took_idle_response()
            return

        # The gateway's own idle cadence, which asks for nothing and is answered
        # only when it owes us something. `_stream_answer` owns it where the raw
        # stream is fed; here it is the bracket route's, and without this branch a
        # transport that only brackets logs every one of them as "not an MFSK
        # handshake burst" — which is what the loopback did through a whole
        # delivery the peer had stopped mid-way.
        #
        # THE BRACKET IS THE TURNAROUND. On the stream the frame's age decides
        # whether the peer is still listening; a bracket closes six quiet frames
        # after the last keyed sample, so a named idle in one is a gap that has
        # just opened  [see _ask_if_owed]. The window is the frame's own span, for
        # the release branch's reason above: this recogniser carries no length
        # guard and a six-second sweep finds a 32-symbol payload in band noise.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and not self._stream_owns_answer
                and _SESSION_NEED <= len(samples) <= _SESSION_NEED + 6 * MK.HOP
                and self._peer_responder_idle(samples) and self._idle_held >= 0):
            self._handover_unheard = False
            self.io.log(f"rx {self._idle_kind.name} — {self.called} is still "
                        "transmitting (not progress)")
            if self._idle_missed is not None:
                self._log_stale(self._idle_kind.name, self.called, *self._idle_missed)
                return
            if not self._a_gap():
                return
            if not self._owes_turn():
                self._reack_on_idle()
            elif getattr(self.io, "receiving", False):
                # The bracket closed, so a gate open again is the next burst,
                # and the ask is owed to its turnaround  [see _ask_for_turn].
                self._ask_for_turn()
            else:
                self._ask_in_gap()
            return

        # Bracket-only transports retain this route. The raw reader waits for
        # the fitted frame's complete tail and guard before taking the request;
        # it then owns this route to avoid acting twice on one received burst.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and not self._stream_owns_turn_request
                and self._peer_wants_turn(samples)):
            self._took_turn_request()
            return

        if (not self._stream_owns_answer
                and self._held_answer is None
                and self._peer_data_nak(samples)):
            self._took_data_nak()
            return

        # BW500 has no wideband answer scanner. A VARA HF sender can report a
        # failed lowest-record retry through the queried 288/1117 missing-DATA
        # answer instead of a direct CRC NACK. Keep this bracket route bound to
        # a solicited full lowest record; its existing retry preserves the rate.
        if (self.bw == "500" and not self._stream_owns_answer
                and self._held_answer is None
                and self._intermediate_answer_candidate()
                and self._intermediate_query_fresh()
                and self._tx_pending[2] == 0
                and self._peer_responder_nak(samples)):
            self._took_responder_nak()
            return

        if (not self._stream_owns_answer
                and self._held_answer is None
                and self._peer_query_turn_idle(samples)):
            self._took_query_turn_idle()
            return

        if (not self._stream_owns_answer
                and self._held_answer is None
                and self._peer_intermediate_query_answer(samples)):
            self._took_intermediate_query_answer()
            return

        # The same frame arriving BEFORE we consider ourselves connected is the
        # peer telling us the link is up: it is keyed only on a session, and a
        # station with a queue and no channel is what a gateway is the instant it
        # answers a call. A VARA HF caller reads it that way — keyed into the
        # turnaround behind its link setup it confirms the connect as often as the
        # connected-ack itself does (5 of 10 against 5 of 11), where the release
        # keyed into the same slot confirms nothing (0 of 9) and an empty slot
        # leaves it keying link setups to its own timeout.
        #
        # Which is what AJ4GU spent four keyings saying on 2026-08-29 — 72.857,
        # 96.618, 106.667 and 111.688 s, up to 32 of 32 tones — while this station
        # resent link setups and then fell back to connect requests at a gateway
        # that had already connected it.
        if (self.state == VaraState.CONNECTING and self.role == "initiator"
                and self.step == _I_LINKSETUP_SENT
                and not self._stream_owns_connect_ask
                and self._peer_wants_turn(samples)):
            self.io.log(f"rx turn-request from {self.called} before the "
                        "connected-ack — the link is up")
            self._connected(confirm=False)
            self._took_turn_request()
            return

        # The peer asking for the next over of a delivery of ours. The 8-symbol
        # burst, which the branch below cannot take: it carries only the lead pair
        # of the 11-symbol frame's four-pair preamble, and its own recogniser is
        # the one that reads it. `_stream_answer` owns it on the wide bandwidths
        # and the stream route does not run at BW500, so without this a delivery
        # of ours waits out the idle cadence between overs — 12 s where a VARA HF
        # pair turns round in half of one, measured against a VARA HF station on
        # 2026-09-02, and by the second over the peer had stopped reading.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and (self.turn == _TURN_OURS or self._stalled())
                and not self._stream_owns_answer and self._tx_pending is None
                and (query_start := self._peer_nak_query_start(samples)) is not None):
            self._took_nak(query_start=query_start)
            return
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and (self.turn == _TURN_OURS or self._stalled())
                and not self._stream_owns_answer
                and self._peer_over_continue(samples)):
            self.io.log(f"rx over-continue from {self.called} — the over was "
                        "heard and the next one is asked for")
            if self.turn == _TURN_OURS:
                self._took_over_continue()
            else:
                self._took_stall_answer()
            return

        # Our turn-request, or one of our own DATA overs, has been answered. Any
        # burst the peer keys in the turnaround is that answer: it is far shorter
        # than an over, and the peer transmits nothing else while we hold the turn.
        # What it says is read for the log by _turn_granted; what it settles is
        # that the peer is listening, which is the whole precondition for keying.
        # At BW500 only frame 13 grants: the peer's poll is a control burst too.
        if (self.state == VaraState.CONNECTED and self.role == "initiator"
                and not self._stream_owns_answer
                and self.turn != _TURN_PEER and self._peer_control_burst(samples)):
            # At every bandwidth the stream may already have consumed this
            # grant and keyed DATA. Re-reading its bracket in the new turn
            # would falsely acknowledge that DATA before the peer heard it.
            if self.turn == _TURN_ASKED and (self.bw == "500" or self.chat):
                if self._peer_turn_grant(samples):
                    self._took_turn_grant()
                else:
                    self._took_poll_across_ask()
            elif self.turn == _TURN_ASKED:
                self._close_echo_window()
                self._turn_granted(samples)
            else:
                frame = self._chat_frame(samples)
                self._took_control_burst(idle=frame == 1, ask=frame == 0,
                                         unresolved=frame is None)
            return

        # Lock onto the burst we are waiting for by its fixed preamble, rather than
        # trusting where the envelope segmenter thought the burst began. Measured on
        # real gateway audio: the segmenter handed us a 0.11 s fragment 176 ms before
        # a real gateway connect-response, and demodulating that fragment from sample 0
        # matched 0/8 preamble tones — which the log reports as the gateway not
        # answering. Locking first gives 8/8 and the response is recognised.
        if self.state == VaraState.LISTENING and self._stream_owns_connect_request:
            return
        exp = self._expected_kind()
        if exp is VF.connect_response(self.bw) and self._stream_owns_response:
            exp = None                  # found on the stream or not at all
        if exp is not None and len(exp.preamble) >= 2:
            at = MK.lock_preamble(samples, exp, band=self._band)
            if at is not None:
                n_sym = len(exp.preamble) + exp.n_payload
                need = (n_sym - 1) * MK.HOP + MK.STRIDE
                seg = samples[at:]
                if len(seg) < need:
                    seg = np.concatenate([seg, np.zeros(need - len(seg))])
                self.io.log(f"rx {exp.name} preamble locked at +{at} samples")
                self.on_rx_tones(MK.demod_tones(seg, n_sym, self._band), exp)
                return
            # No preamble to lock. A connect-response can still be found by its
            # payload, which is what recovers an answer that overlapped our own
            # transmission; nothing else here can be, so nothing else tries.
            if exp is VF.connect_response(self.bw):
                heard = self._response_by_payload(samples)
                if heard is not None:
                    self.on_rx_tones(heard, exp)
                    return

        n = len(samples)
        n_sym = max(1, round((n - MK.STRIDE) / MK.HOP) + 1)
        # NAMED BY RECOGNITION, NOT BY LENGTH. A bracket is the keyed region plus
        # the gate's pre-roll ahead of it and its hangover behind — ten frames of
        # 1024 samples between them, which is exactly five symbols — so dividing
        # its length puts every session frame five symbols long. Live on the links
        # of 2026-08-26 a peer's 32-symbol frames arrived as 37, a count `_NSYM`
        # has no key for, and every turn grant and turn-request of the session was
        # logged "not an MFSK handshake burst".
        #
        # Trimming the padding away was the wrong half to fix: the pre-roll is the
        # head of a burst the gate opened late on, and the hangover is the
        # trailing window `demod_tones` needs for the last symbol of a burst that
        # ends at the bracket's edge — without it a VARA HF station's connect-response
        # stops being readable and kestrel's own loopback stops connecting. So the
        # padding stays and the length stops being the name: each kind this
        # bandwidth can carry is demodulated at each start the gate could have
        # opened at, and the one the CALLSIGN takes is the burst. That is strictly
        # narrower than naming by length and recognising afterwards, which is what
        # let a 0.7 s noise swell be logged as a session-confirm.
        found = None
        head, step = ((2 * MK.HOP, MK.HOP // 2) if self.role == "initiator"
                      else (4 * MK.HOP, MK.HOP // 4))
        for off in range(0, head + 1, step):
            tail = samples[off:]
            if len(tail) < MK.STRIDE:
                break
            for want, cands in _candidates_for(
                    self.bw, self.state == VaraState.LISTENING).items():
                heard = MK.demod_tones(_padded(tail, want), want, self._band)
                matched = next((c for c in cands
                                if any(self._matches(heard, cs, c,
                                                     "2300" if c in _NARROW_REQUESTS else None)
                                       for cs in (self.called, *self.mycalls) if cs)), None)
                if matched is not None:
                    found = (matched, want, off)
                    break
            if found is not None:
                break
        if found is not None:
            kind, n_sym, at = found
            samples = samples[at:]
        else:
            kind = _kind_for(n_sym, self.bw)
        if kind is None and exp is not None:
            en = len(exp.preamble) + exp.n_payload
            if abs(n_sym - en) <= 3:                     # segmentation slop
                kind, n_sym = exp, en
        if kind is None:
            self.io.log(f"rx burst with {n_sym} symbols — not an MFSK handshake burst")
            return
        if kind is VF.connect_response(self.bw) and self._stream_owns_response:
            return                      # the same answer, arriving the slow way
        if any(kind == k for _, k in self._requests(True)):
            if self._stream_owns_connect_request:
                return
            self._request_db = self._request_measure(samples, kind, 0)
        self.on_rx_tones(MK.demod_tones(_padded(samples, n_sym), n_sym,
                                        self._band), kind)

    def on_rx_tones(self, tones: Sequence[int], kind: VF.BurstKind) -> None:
        """Advance the handshake given a demodulated burst of ``kind``."""
        # -- responder: inbound CR keyed to one of MYCALL (step 1) ----------
        listening = self.state == VaraState.LISTENING
        bw = next((b for b, k in self._requests(listening) if k == kind), None)
        request = bw is not None
        if request and listening:
            # A preamble lock names the burst by our own width's request; at
            # BW2750 the BW2300 one shares that preamble and only the callsign
            # tells them apart.
            bw, kind = next(((b, k) for b, k in self._requests(True)
                             if (k.preamble, k.n_payload) == (kind.preamble, kind.n_payload)
                             and any(self._matches(tones, c, k, b) for c in self.mycalls)),
                            (bw, kind))
            call, m, nn = VF.best_match(tones, self.mycalls, VF.for_bw(kind, bw))
            if self._matches(tones, call, kind, bw):
                admit = getattr(self.io, 'admit_contact', None)
                if admit is not None and not admit():
                    self.io.log('station contact admission refused — incoming call ignored')
                    return
                if bw != self.bw:
                    self._narrow_to(bw)
                self._peer_shift = 0
                self._peer_offset = None
                self._peer_offset_said = 0.0
                self.role = "responder"
                self._stream_link_setup_at = None
                self.called = call                   # CR is keyed to the CALLED
                self.state = VaraState.CONNECTING
                self._chat_profile = self.chat
                self.io.pending()                    # PENDING [spec 05 §5.2]
                self.io.log(f"rx CR matched MYCALL={call} ({m}/{nn})")
                self._offer_level = self._setup_read = self._offer_for()
                self._send_burst(self._connect_answer())   # step 2
                self.step = _R_RESP_SENT
                if self.mfsk_only:
                    # kestrel<->kestrel MFSK-only: no link-setup will come, so
                    # ack now and report the caller unlearned  [spec 05 §5.3.2].
                    self.caller = CALLER_UNKNOWN
                    if self._tx_connected_ack():     # step 5
                        self._start_compression("OFF")
                        self.state = VaraState.CONNECTED
                        self._progressed()
                        self._record_connected()
                        self.io.connected(self.caller, self.called, self.bw)
                # Otherwise stay CONNECTING: the ack answers the link-setup that
                # names the caller (step 4), which on_rx_audio decodes next.
            else:
                self.io.log(f"rx CR not for MYCALL (best {call} {m}/{nn}) — ignored")
            return

        # -- responder: an initiator that did not hear our connect-response
        # repeats its CR; answering the repeat is the only way this connect
        # recovers, exactly as the initiator treats a repeated connect-response.
        if request and self._awaiting_link_setup():
            if self._matches(tones, self.called, kind):
                self.io.pending()
                self.io.log(f"rx repeated CR for {self.called} — resending "
                            "connect-response")
                self._offer_level = self._setup_read = self._offer_for()
                self._send_burst(self._connect_answer())
            else:
                self.io.log("rx CR while awaiting the link-setup, not keyed to "
                            f"{self.called} — ignored")
            return

        # -- initiator: connect-response keyed to the gateway (step 2) ------
        # Also accepted after we have already sent the link-setup: a gateway that
        # did not hear it repeats this burst, and answering the repeat is the only
        # way an attempt recovers from a link-setup lost to the channel.
        if (kind is VF.connect_response(self.bw) and self.role == "initiator"
                and self.step in (_I_CR_SENT, _I_LINKSETUP_SENT)):
            level = next((level for level in (4, 3, 2, 1)
                          if self._matches(tones, self.called,
                                           VF.connect_response(self.bw, level))), None)
            if level is None:
                self.io.log("rx connect-response did NOT match dialled call — ignored")
            else:
                self._accept_connect_response(level)
            return

        # -- responder: the initiator's disconnect-request ends the session, and
        # nothing goes back  [see disconnect]. The acknowledgement this used to
        # key, and the final it waited for behind it, are a reading off an early
        # recording: on the 2026-08-26 links the closing station keys the request once
        # and the only thing that follows in either direction is the peer's own ident.
        # It shares the keepalives' symbol count, so it arrives here labelled as
        # one and the tones decide; anything else at that count falls through to
        # the keepalive branch below.
        if (self.role == "responder"
                and kind in (VF.SESSION_KEEPALIVE_A, VF.SESSION_DISCONNECT_REQ)
                and self.state in (VaraState.CONNECTED, VaraState.DISCONNECTING)
                and self._matches(tones, self.called, VF.SESSION_DISCONNECT_REQ)):
            self.io.log("rx disconnect-request — session closed")
            self._disconnected()
            return

        # -- responder: the initiator has handed the channel back. Nothing is
        # owed on the air — what the release settles is that this end may key an
        # over now  [vara_frames, SESSION_TURN_RELEASE].
        if (kind is VF.SESSION_TURN_RELEASE and self.role == "responder"
                and self.state == VaraState.CONNECTED):
            if self._matches(tones, self.called, kind):
                self._handover_unheard = False
                self.io.log(f"rx turn-release — {self.caller} has handed the "
                            "channel back")
            return

        if ((kind in _CONFIRM_START or kind is VF.SESSION_KEEPALIVE_A
             or kind is VF.SESSION_KEEPALIVE_B and self.bw in ('2300', '2750'))
                and self.state == VaraState.CONNECTED and self.role == "responder"):
            if self._stream_owns_responder_control:
                return
            recognized = next((k for k in (*_CONFIRM_START, VF.SESSION_KEEPALIVE_A,
                                           VF.SESSION_KEEPALIVE_B)
                               if self._matches(tones, self.called, k)), None)
            if recognized is not None:
                self._answer_responder_control(recognized)
            else:
                self.io.log(f"rx {kind.name} not keyed to {self.called} — ignored")
            return

        # -- initiator: the peer's answer to our confirm/keepalive is its ordinary
        # connect-response burst; expected on a live link, not an error.
        if (kind is VF.CONNECT_RESPONSE and self.state == VaraState.CONNECTED
                and self.role == "initiator"):
            self.io.log("rx session answer (connect-response) — link alive")
            return

        # ``kind`` may be nothing but a symbol count. on_rx_audio names a bracket by
        # its length when no preamble locked, and _NSYM has no tone in it: measured
        # over the 2026-08-06 call to KD9USW, a band-noise swell bracketed 0.70 s
        # long arrived here as a "session-confirm" and was logged as one — a frame
        # name, a role and a rejection, off a duration. Every branch above earns its
        # name with VF.recognize before acting on it; this one has to earn its name
        # before reporting it, or the log reads as an answer this station refused.
        if not any(self._matches(tones, cs, kind)
                   for cs in (self.called, *self.mycalls) if cs):
            self.io.log(f"rx burst with {len(tones)} symbols — not an MFSK "
                        "handshake burst")
            return
        self.io.log(f"rx {kind.name} unexpected in state={self.state} "
                    f"role={self.role} step={self.step} — ignored")


# Every entry point runs under the station's own bank, from any thread: a
# context variable does not follow a call into a worker thread.
for _name, _method in list(vars(VaraStationHandshake).items()):
    if not _name.startswith("_") and inspect.isfunction(_method):
        setattr(VaraStationHandshake, _name, banks.bound(_method))
del _name, _method
