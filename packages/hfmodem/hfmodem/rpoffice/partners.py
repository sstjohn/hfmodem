# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-7 windows and the operator's partner list."""
import base64
from dataclasses import dataclass
import json
import re
import tomllib

from hfmodem.radiopost.identity import Credential
from .common import call, decode, domain, dump, number, require

SEGMENTS = {
    'US': [(3585000, 3600000), (7100000, 7105000), (10140000, 10150000), (14095000, 14099500),
           (14100500, 14112000), (18105000, 18110000), (21090000, 21100000), (24925000, 24930000),
           (28120000, 28189000), (50100000, 54000000), (144100000, 148000000), (222000000, 225000000),
           (430000000, 450000000)],
    'GB': [(1810000, 2000000), (3500000, 3800000), (7000000, 7200000), (10100000, 10150000),
           (14000000, 14350000), (18068000, 18168000), (21000000, 21450000), (24890000, 24990000),
           (28000000, 29700000), (50000000, 52000000)],
}


def permitted(country, occupied):
    low, high = occupied
    return any(a <= low < high <= b for a, b in SEGMENTS.get(country, ()))


def opens(window, now):
    every = window['every_s']
    age = (now - window['at_s']) % every
    return now - age if age < window['length_s'] else now - age + every


def send_now(calling, partners, now):
    return partners[calling].get('online') is not False or not any(
        p.get('online') and opens(p['window'], now) <= now + 3600 for p in partners.values())


def read(path):
    if not path.exists():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
        switches = {'automatic', 'carry', 'use_carriers'}
        require(data.keys() <= switches | {'partners', 'offices', 'listen', 'beacon_dials'})
        require(all(type(data.get(key, False)) is bool for key in switches))
        if 'beacon_dials' in data:
            from hfmodem.contact.mailgate import band
            dials = data['beacon_dials']
            require(type(dials) is list and 1 <= len(dials) <= 32 and len(set(dials)) == len(dials)
                    and all(number(d) and band(d) for d in dials))
        require(isinstance(data.get('listen', []), list))
        for name, p in data.get('partners', {}).items():
            require(call(name) == name and re.fullmatch('[A-Z0-9]{1,9}(?:-(?:[1-9]|1[0-5]))?', name))
            require(domain(p['domain']) == p['domain'])
            require(p.keys() <= {'domain', 'forward', 'carry', 'window', 'ale'})
            require(type(p.get('forward', False)) is type(p.get('ale', False)) is bool)
            require(isinstance(p.get('carry', []), list) and all(domain(h) == h for h in p.get('carry', [])))
        for w in data.get('listen', []) + [p['window'] for p in data.get('partners', {}).values() if 'window' in p]:
            require(w.keys() == {'every_s', 'at_s', 'length_s', 'dials', 'mode', 'width'})
            require(number(w['at_s']) < number(w['every_s']) and 1 <= number(w['length_s']) <= w['every_s'])
            require(type(w['dials']) is list and 1 <= len(w['dials']) <= 32 and all(number(d) for d in w['dials']))
            require(number(w['width']) and re.fullmatch('[a-z0-9]+', w['mode']))
        for host, office in data.get('offices', {}).items():
            require(domain(host) == host and office.keys() <= {'api', 'public'})
            require(type(office['public']) is list and 1 <= len(office['public']) <= 16)
            keys = [bytes.fromhex(k) if len(k) == 64 else base64.b64decode(k, validate=True)
                    for k in office['public']]
            require(all(len(key) == 32 for key in keys) and len(set(keys)) == len(keys))
            office['public'] = [key.hex() for key in keys]
            if 'api' in office:
                from .gateway import endpoint
                endpoint(office['api'])
        return data
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f'Check the partners, office keys and windows in {path}.') from None


def attach(gateway, settings):
    from .gateway import Gateway
    store = gateway.store
    gateway.partners = settings.get('partners', {})
    gateway.automatic = settings.get('automatic', False)
    gateway.carry = settings.get('carry', False)
    gateway.use_carriers = settings.get('use_carriers', False)
    gateway.listen = settings.get('listen', [])
    if gateway.carry or gateway.use_carriers:
        from .carriage import Network
        gateway.network = Network(gateway, settings)
    else:
        gateway.network = None
    store.network = gateway.network
    require(gateway.settings['call'] not in gateway.partners)
    remote = settings.get('offices', {})
    require(gateway.settings['domain'] not in remote)
    with store._change() as db:
        db.execute('delete from office_key where domain!=?', (gateway.settings['domain'],))
        for host, config in remote.items():
            for public in config['public']:
                db.execute('insert into office_key values(?,?,null,null)', (host, bytes.fromhex(public)))
            if config.get('api'):
                gateway.offices[host] = Gateway(store, settings=dict(domain=host, api=config['api'],
                                                                     country=gateway.settings['country'],
                                                                     public=config['public']))
    if gateway.network:
        gateway.network.learn_keys({h: json.loads(raw) for h, raw in store._rows('select host,data from directory')})
    return Schedule(gateway)


@dataclass(frozen=True)
class Visit:
    peer: str
    dial: int
    mode: str
    width: int
    end: int
    role: int = 1
    destination: str | None = None
    outward: bool = True
    batch: tuple = ()


class Schedule:
    def __init__(self, gateway):
        self.gateway, self.store = gateway, gateway.store

    def history(self, peer):
        rows = self.store._rows('select data from route where peer=?', peer)
        return json.loads(rows[0][0]) if rows else {}

    def remember(self, peer, **state):
        with self.store._change() as db:
            db.execute('insert or replace into route values(?,?)', (peer, dump(state)))

    def plan(self, now, *, ale=None):
        g = self.gateway
        if not g.automatic:
            return
        if not g.checked:
            return
        windows = {name: dict(window=p['window'], online={0: False, 1: True}.get(self.store._get('online ' + name)))
                   for name, p in g.partners.items() if 'window' in p}
        links = self.store.links()
        candidates, reports = [], {}
        for peer, entry in windows.items():
            p, w = g.partners[peer], entry['window']
            if bool(p.get('ale')) != bool(ale):
                continue
            start, old = opens(w, now), self.history(peer)
            if start > now or now < old.get('retry', 0):
                continue
            attempts = old.get('tries', 0) if start == old.get('start') else 0
            if attempts >= 3:
                continue
            targets = []
            for host in p.get('carry', []):
                if host == g.settings['domain']:
                    continue
                items = self.store.items('carry', host) + self.store.items('relay', host)
                due = [m for m in items if not m.get('open') and m['retry'] <= now and peer not in m['proof']['path']]
                if not due:
                    continue
                if ale and host in links and host not in reports:
                    reports[host] = ale.who_can_reach(links[host]['partner'].partition('-')[0])
                score = max((h.quality for h in reports.get(host, ()) if h.via == peer.partition('-')[0]), default=0)
                targets.append((all(m['last'] == peer for m in due), -score, host))
            link = links.get(p['domain'])
            role, destination, outward = 1, None, True
            dials = w['dials']
            rank = (False, 1)
            if targets:
                same, score, destination = min(targets)
                rank = same, score
            elif link and link['partner'] == peer and any(
                    m['partner'] == peer and m['retry'] <= now for m in self.store.items('relay', p['domain'])):
                agreed = link['window']
                if agreed['dial_hz'] not in dials or opens(agreed, now) > now:
                    continue
                dials, role = [agreed['dial_hz']], 2
                rank = False, -101
            elif p.get('forward') and (not g.reachable(g.settings['domain']) or any(
                    not g.reachable(Credential.parse(decode(r['credential'])).domain)
                    for _, r in self.store.pending())):
                outward = send_now(peer, {k: v for k, v in windows.items() if g.partners[k].get('forward')}, now)
            else:
                continue
            end = start + w['length_s']
            if role == 2:
                end = min(end, opens(agreed, now) + agreed['length_s'])
            dial = dials[(old.get('round', 0) + attempts) % len(dials)]
            visit = Visit(peer, dial, w['mode'], w['width'], end, role, destination, outward)
            candidates.append(((*rank, old.get('at', 0)), visit))
        if candidates:
            return min(candidates, key=lambda pair: pair[0])[1]
        if not ale and g.network:
            return g.network.plan(now, self.history)

    def start(self, visit, now):
        old = self.history(visit.peer)
        if visit.batch:
            start = old.get('start', now) if old.get('tries', 0) < 3 else now
        else:
            start = opens(self.gateway.partners[visit.peer]['window'], now)
        tries = (old.get('tries', 0) if old.get('start') == start else 0) + 1
        self.remember(visit.peer, at=now, start=start, tries=tries, retry=now + 60, state='calling',
                      round=old.get('round', 0), dial=visit.dial,
                      **({'succeeded': old.get('succeeded', False)} if visit.batch else {}))

    def finish(self, visit, success, now):
        state = self.history(visit.peer)
        if success:
            state.update(tries=3, state='up', retry=now + 60 if visit.batch else visit.end, round=0)
            if visit.batch:
                state['succeeded'] = True
        else:
            state.update(state='down', retry=now + 60)
            if state['tries'] >= 3:
                count = min(6, state['round'] + 1)
                state.update(round=count, retry=max(now if visit.batch else visit.end, now + 60 * 2 ** count))
        self.remember(visit.peer, **state)
