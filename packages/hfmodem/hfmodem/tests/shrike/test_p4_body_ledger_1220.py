# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80 12-20 04:23Z: a BODY answering our empty request arrives once.

The gateway offered its turn in an empty 0x41 long, we keyed the empty 0x40
request, and it kept the turn with Y27 and a c0 BODY holding the message
header's first 31 bytes. After V27 it announced v61 and restarted the header
from byte zero in a c1 long (rule 7). The BODY owned no restart, so the mail
session read `unreadable SOH header`. VE3KPG-80 12-18 07:12Z, the same
restart behind our grant, is pinned in test_p4_duphead_1218.
"""
from functools import cache

import pytest

from hfmodem.shrike import compress, p4frame
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike import test_p4_duphead_1218 as duphead
from hfmodem.tests.shrike.test_p4turn import FS

CAPTURE = 'onair-20261220T040552041056Z-bb054e8f-9997-4e7a-a177-6a2d8d4d3c75'
HEAD = b'\x018Re: W9SSJ PACTOR long test vi'


@cache
def flight():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(duphead, 'CAPTURE', CAPTURE)
        duphead.recording.cache_clear()
        duphead.observation.cache_clear()
        try:
            probe, _ = duphead.recording()
            seed = next(e['audio_start'] for e in probe['emissions']
                        if round(e['audio_start'] / FS, 3) == 1019.892)
            return probe, duphead.replay(1020., 1058., seed)
        finally:
            duphead.recording.cache_clear()
            duphead.observation.cache_clear()


def fields(probe, start, end):
    """Each CRC-valid counted field once, in the order the gateway sent it."""
    last = None
    for row in probe['heard']:
        at = row['onset_sample'] / FS
        if start < at < end and row['kind'] == Kind.LONG and row.get('crc_ok'):
            identity = row['status'], row['data']
            if identity != last:
                last = identity
                yield source_payload(p4frame.Status.from_byte(row['status']),
                                     bytes.fromhex(row['data']))


def test_the_body_and_its_c1_restart_reach_the_host_once():
    probe, (delivered, effects, forced) = flight()
    assert not forced
    offer, body, first = effects[:3]
    assert (offer[0].kind, offer[0].frame.status.byte, offer[1]) == (Kind.LONG, 0x41, 0)
    assert (body[0].kind, body[0].frame.status.byte, body[1]) == (Kind.BODY, 0x00, 31)
    assert (first[0].kind, first[0].frame.status.byte) == (Kind.LONG, 0x61)
    assert (first[1], first[2].replayed_source_bytes) == (38, 31)
    assert delivered.startswith(HEAD) and delivered.count(HEAD) == 1
    # The c1 long restarts the header, so the longs alone are the whole stream.
    assert delivered == compress.Supervisor().feed(b''.join(fields(probe, 1031., 1058.)))


def test_the_mail_session_reads_the_header_and_keeps_receiving():
    probe, (delivered, _, _) = flight()
    proposal = b''.join(fields(probe, 968., 972.))
    assert proposal == b'FC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r'
    assert duphead.b2(proposal, delivered).stage == 'receiving'
