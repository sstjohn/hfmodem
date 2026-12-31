# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Run explicitly with pytest -s. Every link and office runs in process."""
from collections import Counter

import pytest

from hfmodem.contact.mailgate import office_tag
from hfmodem.radiopost.identity import OfficeKey
from hfmodem.rpoffice import network, relay
from hfmodem.rpoffice.common import decode, digest, encode, parse
from .test_carriage import contact, hear, inbox, net as net, submit


@pytest.mark.parametrize('size', [20, 50])
@pytest.mark.parametrize('indirect', [False, True])
def test_all_heard(net, indirect, size):
    stations = [net.station(i) for i in range(size)]
    assert len(net.offices) == 20
    origins = stations[:20]
    for i, site in enumerate(origins):
        source = origins[i-1]
        with site.office.transaction() as tx:
            network.configure(tx, dict(peers={source.host: dict(fingerprints=[digest(source.public)[:8].hex()])}))
            relay.keep_keys(tx, source.host, [encode(source.public)])
        source.store.trust(site.host, OfficeKey(site.public))
    messages = {}
    for i, site in enumerate(origins):
        messages[site.call] = submit(site, origins[(i+1) % 20], n=10)
    net.now += 901
    for site in origins:
        site.gateway.poll()

    # During the first interval, four offices are away from home.
    # Their neighbours heard their own-office reports earlier.
    away = {s.host for s in origins[::5]} if indirect else set()
    carriers = {p.call: dest for dest, p in zip(origins[::5], origins[2::5])} if indirect else {}
    for carrier in origins:
        if dest := carriers.get(carrier.call):
            hear(carrier, dest)
            carrier.store.trust(dest.host, OfficeKey(dest.public))
    net.now += 1
    baseline = []
    for group in (origins, stations[20:]):
        for site in stations:
            for peer in group:
                if peer == site:
                    continue
                if peer.host in away:
                    hear(site, peer, (office_tag(origins[1].host), 2, 0), hours='00-01')
                elif dest := carriers.get(peer.call):
                    hear(site, peer, (office_tag(dest.host), 1, 0), (office_tag(peer.host), 0, 0), signal=10)
                else:
                    hear(site, peer, signal=10 if peer in origins else 0)
        net.now += 121
        plans = [site.schedule.plan(net.now) for site in origins]
        if baseline:
            assert [(v.peer, v.batch) for v in baseline] == [(v.peer, v.batch) for v in plans]
        baseline = plans

    transfers, receipts, holders = Counter(), Counter(), Counter()
    sizes = set()

    def transfer(site, peer, visit):
        caller, answer, tokens = contact(site, peer, visit)
        assert Counter(caller.sent) == Counter(answer.received)
        transfers.update(answer.received)
        for token in tokens:
            receipts[parse(decode(token.split('.')[1]))['id']] += 1
            sizes.add(len(token.encode()))
        site.gateway.replay()

    for site in origins:
        if visit := site.schedule.plan(net.now):
            peer = next(s for s in stations if s.call == visit.peer)
            transfer(site, peer, visit)
    for site in stations:
        holders.update(mid for mid, in site.store._rows("select id from dispatch where kind='carry'"))
    if indirect:
        net.now += 600
        for site in stations:
            for peer in origins[::5]:
                if peer != site:
                    hear(site, peer, signal=10 if peer in origins else 0)
        net.now += 121
        for site in origins:
            if site.call in carriers:
                visit = site.schedule.plan(net.now)
                assert visit
                transfer(site, carriers[site.call], visit)
                source = origins[origins.index(carriers[site.call])-1]
                transfer(site, source, None)
                source.gateway.replay()
        for site in origins:
            while visit := site.schedule.plan(net.now):
                peer = next(s for s in stations if s.call == visit.peer)
                transfer(site, peer, visit)

    assert sum(len(inbox(s)) for s in origins) == 200
    assert set(transfers) == {m.id for batch in messages.values() for m in batch}
    assert transfers == receipts
    assert not any(s.schedule.plan(net.now) for s in stations)
    assert sum(transfers.values()) == (216 if indirect else 200)
    assert max(holders.values(), default=0) == int(indirect)
    print(size, 'stations, 20 offices, 200 messages, transfers per message', sum(transfers.values())/200,
          'receipts per message', sum(receipts.values())/200, 'most intermediate holders', max(holders.values(), default=0),
          'receipt bytes', min(sizes), max(sizes))
