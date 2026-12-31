# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Operator-approved peers. Network I/O stays outside office transactions."""
import base64
from contextlib import contextmanager
from http.client import HTTPException, HTTPSConnection
import json
import logging
import re
import shlex
import threading
import time
import tomllib
from urllib.parse import urlsplit

from hfmodem.radiopost.errors import Code, code_name
from hfmodem.radiopost.identity import key_id
from . import held, relay, transport
from .common import (BAD, DAY, MAX_EMAIL, call, decode, digest, domain, dump, encode, jws, number,
                     parse, require, unique, verify_jws)

FAILED = BAD + (OSError, HTTPException)


def txt(value):
    tags = {}
    for part in value.split(';'):
        if not part.strip():
            continue
        name, _, item = part.partition('=')
        name = name.strip()
        if name in tags:
            return
        tags[name] = item.strip()
    if tags.get('v') != 'RP1':
        return
    if tags.get('t') == 'api' and tags.get('url', '').startswith('https://'):
        return tags
    if tags.get('t') == 'key':
        try:
            raw = base64.b64decode(tags['p'], validate=True)
            if len(raw) == 32 and tags.get('kid') == key_id(raw).hex():
                return tags
        except (ValueError, KeyError):
            pass


def records(values):
    tags = [t for v in values if (t := txt(v))]
    urls = {t['url'] for t in tags if t['t'] == 'api'}
    keys = [dict(kid=t['kid'], public=encode(base64.b64decode(t['p']))) for t in tags if t['t'] == 'key']
    return (urls.pop() if len(urls) == 1 else None), keys


def https(url, raw=None, headers=None, limit=MAX_EMAIL):
    parts = urlsplit(url)
    require(parts.scheme == 'https' and parts.hostname and not parts.username and not parts.fragment)
    conn = HTTPSConnection(parts.hostname, parts.port, timeout=15)
    try:
        path = parts.path + ('?' + parts.query if parts.query else '')
        conn.request('POST' if raw else 'GET', path, body=raw, headers=headers or {})
        response = conn.getresponse()
        data = response.read(limit + 1)
        require(len(data) <= limit)
        return response.status, data
    finally:
        conn.close()


def lookup(resolver, host):
    status, data = https(f'{resolver}?name=_radiopost.{host}&type=TXT', headers={'Accept': 'application/dns-json'})
    require(status == 200)
    answer = parse(data)
    require(answer['Status'] == 0)
    strings = []
    for record in answer.get('Answer', []):
        if record['type'] == 16 and record['name'].rstrip('.').lower() == '_radiopost.' + host:
            text = record['data']
            strings.append(''.join(shlex.split(text)) if text.startswith('"') else text)
    return *records(strings), answer.get('AD') is True


def public_keys(keys):
    return [decode(k['public'], 32) for k in keys]


def document(url):
    status, raw = https(url)
    require(status == 200)
    return raw.decode()


def documents(api, keys, get=document, *, discover=False):
    anchors = public_keys(keys)
    result = dict(keys=keys)
    try:
        info = verify_jws(get(api + '/info'), anchors)
        additions = {}
        for k in info['keys']:
            require(key_id(decode(k['public'], 32)).hex() == k['kid'])
            for field in ('not_before', 'not_after'):
                if field in k:
                    number(k[field])
            additions[k['kid']] = k
        result['keys'] = list(({k['kid']: k for k in keys} | additions).values())
        result['info'] = info
    except FAILED:
        pass
    verified = public_keys(result['keys'])
    try:
        revocations = verify_jws(get(api + '/revocations'), verified)
        kids = revocations['kids']
        require(type(kids) is list and all(re.fullmatch('[a-f0-9]{8}', kid) for kid in kids))
        result.update(serials=[number(s) for s in revocations['serials']], kids=kids)
    except FAILED:
        pass
    if discover:
        try:
            entries = verify_jws(get(api + '/post-offices'), verified)['post_offices']
            result['found'] = [domain(entry['domain']) for entry in entries]
        except FAILED:
            pass
    try:
        records = verify_jws(get(api + '/gateways'), verified)['gateways']
        usable = []
        for record in records:
            try:
                name = call(record['callsign'])
                if 'copies' in record:
                    for field in ('users', 'days', 'max_air_bytes'):
                        number(record['copies'][field])
                usable.append(dict(record, callsign=name))
            except BAD:
                continue
        result['gateways'] = usable
    except FAILED:
        pass
    return result


def configure(tx, config):
    blocked = unique(domain(h) for h in config.get('blocked', []))
    discover = config.get('discover', False)
    require(type(discover) is bool and (not discover or config.get('resolver', '').startswith('https://')))
    tx.config.update(blocked=blocked, discover=discover)
    peers = {h: p for h, p in config.get('peers', {}).items() if h not in blocked}
    for host in blocked + list(peers):
        tx.sql('delete from discovered where domain=?', host)
    previous = {host: json.loads(raw) for host, raw in tx.sql('select * from peers')}
    for host in previous.keys() - peers.keys():
        tx.sql('delete from peers where domain=?', host)
        tx.room.sql('delete from held where home=?', host)
    for host, peer in peers.items():
        require(host == domain(host) and host != tx.domain)
        prints = [f.replace(' ', '').replace('-', '').lower() for f in peer.get('fingerprints', [])]
        require(all(re.fullmatch('[a-f0-9]{16}', f) for f in prints))
        require(prints or config.get('resolver', '').startswith('https://'))
        data = previous.get(host, dict(keys=[]))
        if prints != data.get('pins', []):
            data = dict(keys=[], pins=prints, fingerprints=prints)
        tx.sql('insert or replace into peers values(?,?)', host, dump(data))
    holder = config.get('holder')
    require(not holder or holder in peers)
    if holder != tx.config.get('holder'):
        tx.sql("update choices set state='waiting', asked=null")
    homes = unique(config.get('homes', []))
    require(all(host in peers for host in homes))
    for row in tx.room.sql('select distinct home from held').fetchall():
        if row[0] not in homes:
            tx.room.sql('delete from held where home=?', row[0])
    routes = [dict(via=call(r['via']), users_at=unique(call(c) for c in r['users_at']))
              for r in config.get('routes', [])]
    tx.config.update(holder=holder, homes=homes, room_mb=number(config.get('room_mb', 0)), routes=routes,
                     resolver=config.get('resolver'), gateways='listed' if config.get('listed') else 'any')
    for host in list(tx.config.get('links', {})):
        if host not in peers:
            relay.links(tx, dict(remove=host))
    for link in config.get('links', []):
        if tx.config.get('links', {}).get(link['domain']) != link:
            relay.links(tx, link)
    tx.save()
    tx.dirty = True
    held.prune(tx)


def discover_peers(office, resolver):
    with office.transaction() as tx:
        waiting = set()
        if tx.one("select 1 from sqlite_master where name='awaiting_key'"):
            waiting = {h for h, in tx.sql('select distinct domain from awaiting_key where expires>?', tx.now)}
        hosts = tx.sql('select domain from discovered where checked<? order by checked limit 10',
                       tx.now - 86400).fetchall()
    for host, in hosts:
        result = None
        try:
            api, keys, signed = lookup(resolver, host)
            if api:
                data = dict(api=api, keys=keys, dnssec=signed)
                if keys and host in waiting:
                    found = documents(api, keys)
                    if host in found.get('info', {}).get('domains', ()):
                        data.update(verified=True, keys=found['keys'], kids=found.get('kids', []),
                                    serials=found.get('serials', []))
                result = dump(data)
        except FAILED:
            pass
        with office.transaction() as tx:
            tx.sql('update discovered set data=coalesce(?,data),checked=? where domain=?', result, tx.now, host)


def health(tx):
    row = tx.one('select last_good_pass from worker')
    status = dict(last_good_pass=row[0] if row else None)
    for host, raw in tx.sql('select * from peers'):
        peer = json.loads(raw)
        if peer.get('stopped'):
            status.setdefault('stopped', []).append(host)
        elif peer.get('rejected'):
            status.setdefault('rejected_keys', []).append(host)
    if tx.config.get('discover'):
        status['seen'] = [dict(domain=host, **json.loads(data)) for host, data in tx.sql(
            'select domain,data from discovered where data is not null order by domain')]
    return status


def refresh(office, host, resolver, get=document):
    api, keys, _ = lookup(resolver, host)
    if not api or not keys:
        return
    with office.transaction() as tx:
        peer = json.loads(tx.one('select data from peers where domain=?', host)[0])
        if peer.get('stopped'):
            return
        if pins := peer.get('fingerprints'):
            public = public_keys(keys)
            if not any(digest(k)[:8].hex() in pins for k in public):
                peer.update(stopped=True, keys=[], gateways=[])
                tx.sql('update peers set data=? where domain=?', dump(peer), host)
                tx.dirty = True
                print(f'RadioPost stopped trusting {host}. No DNS key matches its fingerprint.')
                return
            if not set(public_keys(peer['keys'])).issubset(public):
                return
        config = tx.config
    data = documents(api, keys, get, discover=config.get('discover'))
    with office.transaction() as tx:
        for found in data.pop('found', []):
            tx.meet(found)
        peer = json.loads(tx.one('select data from peers where domain=?', host)[0])
        peer.pop('fingerprints', None)
        peer.pop('rejected', None)
        peer.update(data, api=api)
        tx.sql('update peers set data=? where domain=?', dump(peer), host)
        tx.dirty = True


def collect(office, host, api):
    with office.transaction() as tx:
        body = held.ask(tx, host)
    status, raw = https(api + '/held-copies/fetch', dump(body).encode(), {'Content-Type': 'application/json'},
                        limit=100_000_000)
    require(status in (200, 410))
    answer = parse(raw) if status == 200 else None
    with office.transaction() as tx:
        held.keep(tx, host, answer)


def send_peer(office, host, api):
    items = {}
    reserved = []
    with office.transaction() as tx:
        rows = tx.room.sql('''select o.*,s.air,s.proof from outgoing o join sent s on s.id=o.id
                         where o.peer=? and o.retry between 0 and ? order by o.retry,o.rowid limit 50''',
                      host, tx.now).fetchall()
        for row in rows:
            expires = row['queued'] + 7 * DAY
            if tx.now >= expires:
                transport.finish(tx, row, 'Delivery expired after seven days.')
                continue
            if not api or not relay.reserve(tx, row['id'], row['recipient'], 'https', 60):
                continue
            delay = min(300 * 2 ** min(row['attempts'], 7), 6 * 3600)
            tx.room.sql('update outgoing set retry=?,attempts=attempts+1 where id=? and recipient=?',
                   min(expires, tx.now + delay), row['id'], row['recipient'])
            reserved.append(row)
            items[row['id']] = dict(air=encode(row['air']), proof=json.loads(row['proof']))
        if not items:
            return
        key, now = tx.key(), tx.now
    raw = dump(dict(messages=list(items.values()))).encode()
    signature = jws(key, dict(sha256=digest(raw).hex(), time=now))
    status, data = https(api + '/relayed', raw, dict(Authorization='RadioPost-JWS ' + signature,
                                                   **{'Content-Type': 'application/json'}))
    if status == 200:
        results = {r['id']: r for r in parse(data)['results']
                   if isinstance(r, dict) and isinstance(r.get('id'), str) and r['id'] in items}
    elif status in (400, 403, 404, 410, 413, 422):
        results = {ident: dict(status='refused', code=Code.REFUSED_BY_POLICY, text=f'HTTP {status}')
                   for ident in items}
    else:
        raise HTTPException('Delivery deferred')
    permanent = {Code.UNSUPPORTED_VERSION, Code.MALFORMED, Code.CREDENTIAL_INVALID, Code.CREDENTIAL_EXPIRED,
                 Code.CREDENTIAL_REVOKED, Code.CREDENTIAL_REQUIRED, Code.SIGNATURE_INVALID, Code.NOT_AUTHORIZED,
                 Code.TOO_LARGE, Code.REFUSED_BY_POLICY, Code.UNKNOWN_MESSAGE}
    with office.transaction() as tx:
        for row in reserved:
            result = results.get(row['id'], {})
            if result.get('status') in ('accepted', 'duplicate'):
                unknown = result.get('unknown', [])
                if isinstance(unknown, list):
                    reason = 'Unknown recipient at the destination office.' if row['recipient'] in unknown else None
                    transport.finish(tx, row, reason, 'https')
            elif (result.get('status') == 'refused' and type(result.get('code')) is int
                  and result['code'] in permanent):
                text = result.get('text')
                transport.finish(tx, row, text if isinstance(text, str) and text else code_name(result['code']), 'https')


def run_pass(office, stop, smtp, refresh_at, collect_at):
    now = time.monotonic()
    with office.transaction() as tx:
        config = tx.config
        hosts = [r[0] for r in tx.sql('select domain from peers')]
        held.prune(tx)
        relay.expire_offers(tx)
    cache = {}

    def cached(url):
        if url not in cache:
            cache[url] = document(url)
        return cache[url]

    good = True

    def attempt(action, host, *args):
        nonlocal good
        try:
            action(office, host, *args)
        except Exception as error:
            good = False
            logging.error('RadioPost %s failed for %s (%s).', action.__name__, host, type(error).__name__)

    for host in hosts:
        if stop.is_set():
            return refresh_at, collect_at
        if config['resolver'] and now >= refresh_at:
            attempt(refresh, host, config['resolver'], cached)
        with office.transaction() as tx:
            peer = json.loads(tx.one('select data from peers where domain=?', host)[0])
        api = peer.get('api') if peer['keys'] else None
        if api and now >= collect_at and host in config['homes']:
            attempt(collect, host, api)
        if not smtp:
            attempt(send_peer, host, api)
    if config.get('discover') and not stop.is_set():
        discover_peers(office, config['resolver'])
    if good:
        with office.transaction() as tx:
            tx.sql('insert or replace into worker(rowid,last_good_pass) values(1,?)', tx.now)
        if now >= refresh_at:
            refresh_at = now + 5 * 3600
        if now >= collect_at:
            collect_at = now + 3300
    return refresh_at, collect_at


def worker(office, stop, smtp):
    refresh_at = collect_at = 0
    while not stop.is_set():
        try:
            refresh_at, collect_at = run_pass(office, stop, smtp, refresh_at, collect_at)
        except Exception as error:
            logging.error('RadioPost network pass failed (%s).', type(error).__name__)
        stop.wait(60)


@contextmanager
def connect(office, smtp=None):
    path = office.root / 'network.toml'
    if not path.exists():
        with office.transaction() as tx:
            if (tx.config.get('resolver') or tx.config.get('routes') or tx.config['gateways'] == 'listed'
                    or tx.one('select 1 from peers')):
                configure(tx, {})
        yield
        return
    with office.transaction() as tx:
        configure(tx, tomllib.loads(path.read_text()))
    stop = threading.Event()
    thread = threading.Thread(target=worker, args=(office, stop, smtp), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(2)
