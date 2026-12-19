# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import partial

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.arq import PactorArq
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4observation import Registered
from hfmodem.shrike.p4turn import P4Turn
from hfmodem.tests.shrike import test_p4_flights_1211 as f11
from hfmodem.tests.shrike import test_p4_grant_flights_1212 as f12
from hfmodem.tests.shrike import test_p4_chirp_flight_1213 as mail
from hfmodem.tests.shrike import test_p4_counter_idle_1213 as idle
from hfmodem.tests.shrike import test_p4_body_long_1215 as body_long
from hfmodem.tests.shrike import test_p4_body_t27_1215 as body_t27
from hfmodem.tests.shrike import test_p4_k4msu_0053_1216 as k0053
from hfmodem.tests.shrike import test_p4_roles_1215 as roles
from hfmodem.tests.shrike import test_p4_reseg_1217 as reseg
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.ledger import Packet, Word, check, observed


CASES = {
    **{name: partial(f11.replay, name, f11.BASE) for name in (*f11.SECONDS, *f11.owed.FLIGHTS)},
    **{name: partial(f12.flown, name) for name in f12.FLIGHTS},
    **{name: partial(f12.later, name) for name in f12.LATER},
    'k4msu-1212-0727': f12.k4msu_0727,
    'k4msu-1212-1252': f12.k4msu_1252,
    'ws8eoc-1212-1433': f12.ws8eoc_1433,
    'ws8eoc-1212-1428': f12.ws8eoc_1428,
    'ws8eoc-1213-0021-mail': mail.flown,
    've3kpg-1213-1815-fsy': partial(idle.flown, 'counter'),
    'ws8eoc-1215-1529-mail': partial(roles.suffix, '1529', 21.885, 86., heard='Y27'),
    'ws8eoc-1215-2021-pm': partial(body_long.replay, 'ws8eoc'),
    'ws8eoc-1215-2021-greeting': partial(body_long.replay, 'ws8eoc', opening=True),
    'k4msu-1215-2028-partial': partial(body_long.replay, 'k4msu'),
    'k4msu-1215-2028-greeting': partial(body_long.replay, 'k4msu', opening=True),
    # K4MSU tape through NORMAL/Z, then S1's v8/X, v59/U, SF8/c3 twin.
    'k4msu-1216-0053-mail': k0053.replay,
    'ws8eoc-1217-1414-checked-source': reseg.replay,
}


@pytest.mark.parametrize('name', CASES)
def test_recorded_exchange_byte_ledger(name, monkeypatch, record_property):
    turns, sources, deliveries = [], {}, {}
    replies, queued = bytearray(), set()
    if name == 'ws8eoc-1215-1529-mail':
        login = body_t27.login('ws1529')
        source = roles.source('1529')
        assert source.startswith(login) and source.endswith(b'FQ\r')
        message = compress.Supervisor().feed(source[len(login):-3])
        original_source = roles.source
        monkeypatch.setattr(roles, 'source', lambda station:
                            login if station == '1529' else original_source(station))
    initialize, offer, callback = P4Turn.__init__, PactorArq.on_host_data, P4Host._callback

    def created(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        turns.append(self)

    def offered(self, blob, **kwargs):
        accepted = offer(self, blob, **kwargs)
        if accepted:
            sources.setdefault(id(self), bytearray()).extend(blob)
        return accepted

    def delivered(self, operation, *args):
        journal = self._delivery_journal if self._transaction else None
        replay = journal is not None and self._effect_cursor < len(journal['done'])
        result = callback(self, operation, *args)
        if operation == 'deliver' and not replay:
            deliveries.setdefault(id(self), bytearray()).extend(args[0])
            if name == 'ws8eoc-1215-1529-mail':
                replies.extend(args[0])
                for line, payload in ((b'FS Y\r', message), (b'FF\r', b'FQ\r')):
                    if line in replies and line not in queued:
                        queued.add(line)
                        turn = next(t for t in turns if t.adapter is self)
                        turn.outbox.arq.on_host_data(payload)
        return result

    monkeypatch.setattr(P4Turn, '__init__', created)
    monkeypatch.setattr(PactorArq, 'on_host_data', offered)
    monkeypatch.setattr(P4Host, '_callback', delivered)
    flights._cache.clear()
    replay = CASES[name]
    function = replay.func if isinstance(replay, partial) else replay
    if hasattr(function, 'cache_clear'):
        function.cache_clear()
    replay()
    assert turns, name
    counts = []
    for turn in turns:
        words = [Word(r.observation.stream_sample, r.observation.word, r.responds_to)
                 for r in turn.events if r.observation.word is not None
                 and not r.observation.provisional and not r.observation.weak
                 and not r.observation.unexpected and r.outcome not in (
                     Registered.EXPIRED, Registered.EXTENDED, Registered.DUPLICATE)]
        peer = observed(turn)
        if name == 'ws8eoc-1217-1414-checked-source':
            # Rows 6/11, rule 4: the independent full-width cuts own the
            # SL5 replay's source offsets, including c2's 108-byte prefix.
            peer = reseg.canonical_packets()
        source = compress.transparent(bytes(sources.get(id(turn.outbox.arq), b'')))
        sent, received = check(source=source,
            emissions=[Packet.proposal(p) for p in turn._emissions.values()], words=words,
            peer_packets=peer, delivered=bytes(deliveries.get(id(turn.adapter), b'')), name=name)
        if name == 'k4msu-1216-0053-mail':
            assert sent == source
            assert len(sent) == turn.outbox.arq.tx_acked_bytes == 492
            assert not turn.outbox.inflight and not turn.outbox.arq._outbuf
        counts.append(dict(committed=len(sent), delivered=len(received)))
    record_property('byte_ledger', counts)
