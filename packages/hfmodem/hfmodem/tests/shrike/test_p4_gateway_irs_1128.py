# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)


import numpy as np
import pytest

# WHY: shared 1e-9 policy clears libm/SIMD last bits, not signal changes.
from hfmodem.tests.float_reference import fingerprint

from hfmodem.shrike import p4breakintx
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import replay
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word


@pytest.mark.parametrize('queued', [False, True])
@pytest.mark.parametrize('name,onset', [
    ('k4msu-1711', 24.107),
    ('ve3kpg-1712', 42.862),
    ('ve3kpg-1647', 46.615),
    ('ve3kpg', 45.365),
    ('ws8eoc-1127', 25.360),
    ('ve3kpg-standing', 35.361),
    ('ws8eoc', 24.113),
    ('k4msu-standing', 65.358),
])
def test_gateway_irs_v27_requests_only_with_eligible_output(name, onset, queued):
    probe = replay(name, onset + 1.00, queued=(onset - .5, SID) if queued else None)
    replies = [e for e in probe.heard if e.get('word') == 'V27'
               and not e['provisional'] and abs(e['onset_sample'] / FS - onset) < .015]
    assert replies
    first, = tapes.keyed(probe, onset, onset + 1.00)
    # This tape already has real login bytes: its recorded 43.787667 s
    # payload is queued by the replay at 42.487667 s, before the V27.
    recorded_output = name == 've3kpg-1712'
    if not (queued or recorded_output):
        assert (first['kind'], first['state'], first.get('payload', '')) == (
            Kind.WORD, State.IRS_ANSWER, '')
        return
    assert (first['kind'], first['status'], first['state'], first['payload']) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN, '')
    assert abs(first['at'] / FS - onset - .33) < .015
    assert first['waveform_sha256'] == fingerprint(
        p4breakintx.changeover_packet(b'', 0x40, word='Y27'))


@pytest.mark.parametrize('grant,kind,value', [
    ('V27', Kind.SHORT, 13),
    ('W27', Kind.NORMAL, None),
])
def test_gateway_irs_request_continues_by_grant(grant, kind, value):
    m, a = machine(role='irs', data='long', breakin='stock', managed_application=True)
    ack = propose_ack(m, ack_frame(FS, b'greeting', 1))
    m.keyed()
    a.on_host_data(b'queued after greeting')
    m.allow_breakin = True
    onset = ack.stream_sample + round(.924 * FS)
    m.observe(word('V27', onset, extent=.245, responds_to=ack.stream_sample),
              now=onset + round(.245 * FS))
    due = max(ack.stream_sample + round(1.25 * FS), onset + m.turnaround)
    request = m.decide(due - m.lead)
    assert (request.kind, request.status, request.state, request.stream_sample,
            request.payload) == (
        Kind.BODY, 0x40, State.IRS_BREAKIN, due, b'')
    m.keyed()
    grant_at = due + round(.924 * FS)
    m.observe(word(grant, grant_at, extent=.245, responds_to=due),
              now=grant_at + round(.245 * FS))
    follow = m.decide(grant_at + round(.30 * FS))
    assert (follow.kind, follow.value, follow.state) == (
        kind, value, State.ISS_LADDER if grant == 'V27' else State.ISS_DATA)


def test_turn_waveform_reference_rejects_changed_block():
    wave = p4breakintx.changeover_packet(b'', 0x40, word='Y27')
    reference = fingerprint(wave)
    changed = wave.copy()
    start = max(0, int(np.argmax(np.abs(changed))) - 24)
    changed[start:start + 48] *= 1.001
    assert fingerprint(changed) != reference
