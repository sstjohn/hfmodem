# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The gateway end of RP-5, for one operator-selected office."""
from http.client import HTTPException, HTTPSConnection
import threading
import time
from urllib.parse import quote, urlsplit

from hfmodem.radiopost.errors import Code, RadioPostError, code_name
from hfmodem.radiopost.identity import Credential, GATEWAY, OfficeKey, PostOffices, key_id, lowercase, same_address
from hfmodem.radiopost.message import id_bytes
from hfmodem.radiopost.session import RENEW_S
from hfmodem.radiopost.store import Proof
from .common import (MAX_AIR, MAX_EMAIL, call, decode, dump, encode, number, parse,
                     require, verify_jws)
from .network import lookup, public_keys


def unavailable(error):
    return error.code in (Code.POST_OFFICE_UNREACHABLE, Code.TIMEOUT, Code.BUSY,
                          Code.INTERNAL, Code.QUOTA_EXCEEDED)


def refusal(status, problem):
    for code in Code:
        if problem.get('code') == code:
            return code
    for code in Code:
        if problem.get('name') == code_name(code):
            return code
    return {400: Code.MALFORMED, 401: Code.NOT_AUTHORIZED, 403: Code.NOT_AUTHORIZED,
            404: Code.UNKNOWN_MESSAGE, 409: Code.ALREADY_HAVE, 410: Code.REFUSED_BY_POLICY,
            413: Code.TOO_LARGE, 422: Code.CREDENTIAL_INVALID, 429: Code.BUSY,
            502: Code.POST_OFFICE_UNREACHABLE, 504: Code.TIMEOUT,
            507: Code.QUOTA_EXCEEDED}.get(status, Code.REFUSED_BY_POLICY if status < 500 else Code.INTERNAL)


def endpoint(api):
    parts = urlsplit(api)
    if (parts.scheme != 'https' or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or api.endswith('/')):
        raise ValueError('Give the office HTTPS base URL, including /rp/v1.')
    return parts


class HTTPS:
    def __init__(self, api, context=None):
        self.parts, self.context = endpoint(api), context
        self.retry = {}

    def __call__(self, method, resource, body=None, token='', *, document=False):
        route = threading.get_ident(), method, resource.partition('?')[0].partition('/')[0]
        require(time.monotonic() >= self.retry.get(route, 0), Code.BUSY)
        conn = HTTPSConnection(self.parts.hostname, self.parts.port, timeout=5, context=self.context)
        try:
            headers = {'Content-Type': 'application/json'}
            if token:
                headers['Authorization'] = 'Bearer ' + token
            raw = dump(body).encode() if body is not None else None
            conn.request(method, self.parts.path + '/' + resource, raw, headers)
            response = conn.getresponse()
            if response.status == 429:
                seconds = response.getheader('Retry-After', '')
                self.retry[route] = time.monotonic() + (int(seconds) if seconds.isdecimal() else 60)
                raise RadioPostError(Code.BUSY)
            if 500 <= response.status < 600:
                raise RadioPostError(refusal(response.status, {}))
            data = response.read(MAX_EMAIL + 1)
            require(len(data) <= MAX_EMAIL, Code.TOO_LARGE)
            if response.status == 401:
                raise Unauthorized(Code.NOT_AUTHORIZED)
            if response.status >= 400:
                problem = parse(data) if data and response.getheader('Content-Type', '').startswith(
                    'application/problem+json') else {}
                raise RadioPostError(refusal(response.status, problem), problem.get('text', '')[:160])
            require(200 <= response.status < 300, Code.INTERNAL)
            return data.decode() if document else parse(data) if data else None
        except (OSError, HTTPException):
            raise RadioPostError(Code.POST_OFFICE_UNREACHABLE) from None
        finally:
            conn.close()


class Unauthorized(RadioPostError):
    pass


def login(request, api, account):
    challenge = request('POST', 'auth/challenge')
    nonce = decode(challenge['nonce'], 32)
    signature = account.device.sign(b'RadioPost-api-login-v1\0' + nonce + api.encode())
    return request('POST', 'auth/token', dict(credential=encode(account.credential.raw),
                                              nonce=challenge['nonce'], signature=encode(signature)))


def register(store, operator, api, station, country='', resolver='', *, status=True, context=None):
    api = api.rstrip('/')
    station = call(station)
    if store.settings and (store.settings['api'], store.settings['call']) != (api, station):
        raise ValueError('This gateway already serves a different call or office.')
    if resolver:
        endpoint(resolver)
    request = HTTPS(api, context)
    token = login(request, api, operator)['token']
    key = store.device
    signature = key.sign(b'RadioPost-api-gateway-v1\0' + (station + api).encode())
    record = dict(callsign=station, operator=operator.credential.operator, internet=True,
                  channels=store.settings.get('record', {}).get('channels', []),
                  copies=dict(users=50, days=7, max_air_bytes=MAX_AIR))
    reply = request('POST', 'gateways', dict(device=encode(key.public), signature=encode(signature),
                                             record=record), token)
    raw = decode(reply['credential'])
    settings = dict(api=api, call=station, country=country, resolver=resolver,
                    domain=operator.credential.domain, record=record, status=status)
    gateway = Gateway(store, context=context, settings=settings)
    documents = gateway.documents(raw)
    trust = documents[0]
    credential = trust.verify(raw, store._now(), GATEWAY)
    require(credential.device == key.public and credential.operator == station
            and credential.address == operator.credential.address, Code.CREDENTIAL_INVALID)
    store.configure(settings, raw, documents)
    if not status:
        gateway.ask('DELETE', 'status')
    return gateway


class Gateway:
    def __init__(self, store, *, context=None, settings=None, owner=None):
        self.store, self.owner = store, owner
        self.settings = settings or store.settings
        if not self.settings:
            raise ValueError('Run hfmodem rp gateway setup first.')
        self.api = self.settings['api']
        self.request = HTTPS(self.api, context)
        self._auth = threading.Lock()
        self._expires = 0
        self._scan = None
        self._deferred = None
        self.automatic = self.checked = self.carry = self.use_carriers = False
        self.network = None
        self.listen = []
        self.windows = []
        self.partners = {}
        self.offices = {self.settings['domain']: self}

    def reachable(self, host):
        office = self.offices.get(host)
        return bool(office and office.store._get('up ' + host) and
                    self.store._now() - office.store._get('up ' + host) < 60)

    def documents(self, bootstrap=None):
        domain = self.settings['domain']
        info = self.request('GET', 'info', document=True)
        if resolver := self.settings.get('resolver'):
            api, keys, _ = lookup(resolver, domain)
            require(api == self.api and keys, Code.UNKNOWN_POST_OFFICE)
            anchors = public_keys(keys)
        elif 'public' in self.settings:
            anchors = [bytes.fromhex(k) for k in self.settings['public']]
        elif bootstrap:
            # RP-1 §7.3. Only the key signing our new credential can introduce keys.
            kid = Credential.parse(bootstrap).kid
            anchors = [key for key in public_keys(parse(decode(info.split('.')[1]))['keys'])
                       if key_id(key) == kid]
        else:
            anchors = [self.store._get('anchor')]
        doc = verify_jws(info, anchors)
        require(domain in doc['domains'] and doc['version'] == 1, Code.UNKNOWN_POST_OFFICE)
        keys = {key_id(k): OfficeKey(k) for k in anchors}
        for k in doc['keys']:
            public = decode(k['public'], 32)
            require(k['kid'] == key_id(public).hex())
            keys[key_id(public)] = OfficeKey(public, number(k['not_before']), number(k['not_after']))
        trust = PostOffices()
        for key in keys.values():
            trust.trust(domain, key)
        rev = verify_jws(self.request('GET', 'revocations', document=True),
                         [k.public for k in keys.values()])
        previous = 'issued ' + domain if 'public' in self.settings else 'issued'
        require(number(rev['issued']) >= (self.store._get(previous) or 0), Code.CREDENTIAL_INVALID)
        trust.revoked_kids[domain] = {bytes.fromhex(kid) for kid in rev['kids']}
        trust.revoked_serials[domain] = {number(s) for s in rev['serials']}
        return trust, doc, rev

    def refresh(self):
        trust, info, rev = self.documents()
        if 'public' not in self.settings:
            self.store.configure(self.settings, None, (trust, info, rev))
            return
        host = self.settings['domain']
        with self.store._change() as db:
            db.execute('delete from revoked where domain=?', (host,))
            db.executemany('insert into revoked values(?,?,null)', [(host, s) for s in rev['serials']])
            db.executemany('insert into revoked values(?,null,?)', [(host, k) for k in trust.revoked_kids[host]])
            db.execute('insert or replace into account values(?,?)', ('issued ' + host, rev['issued']))

    def _renew(self, old, token, need=0):
        reply = self.request('POST', 'credentials', {}, token)
        cred = self.store.offices.verify(decode(reply['credential']), self.store._now(), need)
        require((old.operator, old.address, old.device, old.flags) ==
                (cred.operator, cred.address, cred.device, cred.flags), Code.CREDENTIAL_INVALID)
        return cred

    def renew_operator(self, operator):
        old = operator.credential
        require(old and not old.flags & GATEWAY and same_address(old.address, self.store.credential.address),
                Code.CREDENTIAL_REQUIRED)
        now = self.store._now()
        trust = self.store.offices
        if (old.expires - now >= RENEW_S and old.kid in trust.keys.get(old.domain, {})
                and old.kid not in trust.revoked_kids.get(old.domain, ())):
            trust.verify(old.raw, now)
            return
        token = login(self.request, self.api, operator)
        cred = self._renew(old, token['token'])
        operator.keep_credential(cred.raw)

    def _token(self):
        with self._auth:
            now = self.store._now()
            if self._expires <= now:
                token = login(self.request, self.api, self.store)
                old = self.store.credential
                if old.domain == self.settings['domain'] and (token.get('renew_only') or old.expires - now < RENEW_S):
                    cred = self._renew(old, token['token'], GATEWAY)
                    self.store.replace(cred.raw, self.store.offices.keys[cred.domain][cred.kid].public)
                    token = login(self.request, self.api, self.store)
                self._bearer, self._expires = token['token'], token['expires']
            return self._bearer

    def ask(self, method, path, body=None):
        try:
            return self.request(method, path, body, self._token())
        except Unauthorized:
            self._expires = 0
            return self.request(method, path, body, self._token())

    def channels(self, operator, channels):
        record = self.settings['record']
        windows = [w for w in self.windows if any(
            all(w['channel'].get(k) == value for k, value in c.items()) for c in channels)]
        if channels == record['channels'] and record.get('forwarding', []) == windows:
            return
        require(operator.credential.operator == record['operator']
                and operator.credential.domain == self.settings['domain'], Code.NOT_AUTHORIZED)
        token = login(self.request, self.api, operator)['token']
        updated = dict(record, channels=channels)
        if windows:
            updated['forwarding'] = windows
        else:
            updated.pop('forwarding', None)
        self.request('PUT', 'gateways/' + quote(record['callsign'], safe=''), dict(record=updated), token)
        self.settings['record'] = updated
        self.store._set('gateway', dump(self.settings))

    def poll(self, say=lambda line: None):
        host = self.settings['domain']
        cursor = 'cursor_copies' if self.store.credential.domain == host else 'copies ' + host
        after = self._scan or self.store._get(cursor) or ''
        extra = ''
        if cursor == 'cursor_copies':
            if self.partners or self.use_carriers:
                extra += '&claims=1'
            if self.network:
                extra += '&carriers=' + ('send' if self.use_carriers else 'receive')
        page = self.ask('GET', 'copies?wait=0&after=' + quote(after, safe='') +
                        extra)
        if self.network:
            self.network.learn_keys(page.get('offices', {}))
            for token in page.get('receipts', []):
                self.network.receive(token)
            self.network.recheck()
        skipped, deferred = self.store.place(page, cursor, advance=self._scan is None,
                                             remote=host if cursor != 'cursor_copies' else None)
        self.checked = True
        self.store._set('up ' + host, self.store._now())
        if skipped:
            say('RadioPost skipped copy items (' + ', '.join(f'{n} {k}' for k, n in skipped.items()) + ').')
        if deferred and self._deferred != (page['cursor'], deferred):
            say('RadioPost deferred copy items (' + ', '.join(f'{n} {k}' for k, n in deferred.items()) + ').')
            self._deferred = page['cursor'], deferred
        # RP-5 acknowledges every preceding page. Read ahead for drops without committing past a gap.
        if deferred or self._scan is not None:
            self._scan = page['cursor'] if page['items'] and page['cursor'] != after else None
            return self._scan is not None
        self._deferred = None
        self.ask('POST', 'copies/ack', dict(cursor=page['cursor']))
        return bool(page['items'])

    def claim(self, items):
        if not items or not self.store._get('claims'):
            return items
        try:
            result = self.ask('POST', 'copies/claim', dict(messages=[
                dict(id=m['id'], to=m['to']) for m in items]))
        except RadioPostError as error:
            if not unavailable(error):
                raise
            self.store._set('up ' + self.settings['domain'], 0)
            return []
        targets = {r['id']: r['to'] for r in result['messages']}
        return [dict(m, to=targets[m['id']], until=result['until']) for m in items if m['id'] in targets]

    def release_claims(self, items):
        if items:
            try:
                self.ask('POST', 'copies/claim', dict(messages=[
                    dict(id=m['id'], to=m['to'], until=m['until'], awaiting_receipt=m.get('awaiting', False))
                    for m in items]))
            except RadioPostError:
                pass

    def exchange_owner(self, *, sending_only=False):
        from hfmodem.mailroom.doors import Caller
        from .answering import exchange_local
        account = self.owner.credential
        if not account or not same_address(self.store.credential.address, account.address):
            raise ValueError('The local gateway belongs to a different RadioPost account.')
        client = Caller(self.owner, self.settings['call'], direct=False, clock=self.store.clock)
        if sending_only and not client._offers:
            return
        return exchange_local(self, client)

    def replay(self, stopping=None):
        failure = None
        host = self.settings['domain']
        if self.store.credential.domain == host:
            if self.network:
                self._pending(host, stopping)
                self.network.maintain()
            for serial, item in self.store.handoffs():
                if stopping is not None and stopping.is_set():
                    return
                try:
                    report = dict(id=item['id'], to=item['to'])
                    if 'receipt' in item:
                        report['receipt'] = item['receipt']
                    if item.get('unknown'):
                        report['unknown'] = item['unknown']
                    self.ask('POST', 'copies/relayed', dict(delivered=[report]))
                    with self.store._change() as db:
                        db.execute('delete from dispatch where serial=?', (serial,))
                except Exception as error:
                    failure = error
        if not self.network:
            self._pending(host, stopping)
        if failure:
            raise failure

    def _pending(self, host, stopping):
        failure = None
        for owner, record in self.store.pending(host):
            if stopping is not None and stopping.is_set():
                return
            try:
                if self.store.reserve(owner, record, 60):
                    try:
                        self._report(owner, record)
                    except RadioPostError as error:
                        if (self.network and self.use_carriers and unavailable(error)
                                and not owner.startswith('via/') and record.get('messages')):
                            with self.store._change() as db:
                                self.network.stage_local(db, record)
                        raise
                    finally:
                        self.store.release(self.store.work_id(owner, record))
            except Exception as error:
                failure = error
        if failure:
            raise failure

    def _report(self, owner, record):
        result, = self.ask('POST', 'reports', dict(sessions=[record]))['sessions']
        refused = {} if 'code' in result else verdict(record['messages'], result)
        codes = [number(result['code'])] if 'code' in result else refused.values()
        for code in codes:
            if code in (Code.BUSY, Code.POST_OFFICE_UNREACHABLE, Code.INTERNAL, Code.TIMEOUT):
                raise RadioPostError(code)
        code = next(iter(codes), None)
        if (self.owner and record['messages'] and owner == lowercase(self.store.credential.address)
                and self.owner.credential and owner == lowercase(self.owner.credential.address)
                and 'code' not in result):
            session = self.owner.begin_session('caller', self.settings['call'], record['started'])
            self.owner.keep_proof(session, mine=Proof(*(decode(record[key]) for key in Proof._fields)))
            for item in record['messages']:
                if item['id'] not in refused:
                    self.owner.delivered(id_bytes(item['id']), session)
        self.store.finish(owner, self.store.work_id(owner, record), code, record['messages'] if not code else ())


def verdict(messages, answer):
    results = answer['results']
    require(len(results) == len(messages), Code.INTERNAL)
    refused = {}
    for item, result in zip(messages, results):
        require(result['id'] == item['id'], Code.INTERNAL)
        if result['status'] == 'refused':
            refused[item['id']] = number(result['code'])
        else:
            require(result['status'] in ('accepted', 'duplicate'), Code.INTERNAL)
    return refused


class Maintenance:
    """Keep Internet requests away from the listener's poll and transmit paths."""

    def __init__(self, gateway, operator, say):
        self.gateway, self.operator, self.say = gateway, operator, say
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='RadioPost office', daemon=True)
        self.state = 'opening', []
        self.carried = None
        self.problems = {}

    def update(self, state, channels):
        if state != 'session' and self.state[0] == 'session':
            self.carried = self.gateway.store._now() // 3600 * 3600
        self.state = state, channels

    def _step(self, name, action, *args):
        try:
            result = action(*args)
        except Exception as error:
            reason = getattr(error, 'code', Code.INTERNAL)
            if self.problems.get(name) != reason:
                self.say(f'RadioPost {name} failed (code {int(reason)}). Retrying.')
                self.problems[name] = reason
            return
        if self.problems.pop(name, None) is not None:
            self.say(f'RadioPost {name} resumed.')
        return result

    def run(self):
        store = self.gateway.store
        previous = counts = None
        last = expiry = renewal = 0
        next_refresh = {}
        while not self.stop.is_set():
            now = store._now()
            state, channels = self.state
            if now >= expiry:
                self._step('queue expiry', store.expire)
                expiry = now + 300
            busy = False
            for host, office in self.gateway.offices.items():
                if self.stop.is_set():
                    break
                home = office is self.gateway
                prefix = '' if home else host + ' '
                due = store._get('refresh') if home else None
                if now >= max(next_refresh.get(host, 0), due or 0):
                    name = prefix + 'office key refresh'
                    self._step(name, office.refresh)
                    next_refresh[host] = now + (60 if name in self.problems else 0 if home else 21600)
                if home and now >= renewal:
                    self._step('operator credential renewal', office.renew_operator, self.operator)
                    renewal = now + 300
                self._step(prefix + 'report replay', office.replay, self.stop)
                poll = self._step(prefix + 'copy poll', office.poll, self.say)
                office.checked = True
                if poll is None:
                    store._set('up ' + host, 0)
                busy |= bool(poll)
            if state == 'listening' and channels:
                self._step('channel update', self.gateway.channels, self.operator, channels)
            report = dict(state=state, channels=[dict(c, up=state == 'listening') for c in channels])
            if self.carried is not None:
                report['carried'] = self.carried
            if self.gateway.settings['status'] and (
                    previous != report and now - last >= 10 or now - last >= 300):
                self._step('status update', self.gateway.ask, 'PUT', 'status', report)
                if 'status update' not in self.problems:
                    last, previous = now, report
            try:
                current = store.counts()
            except Exception:
                self.say('RadioPost cannot read the gateway queue.')
                self.stop.wait(5)
                continue
            if current != counts:
                self.say('RadioPost ' + ', '.join(f'{n} {name}' for name, n in current.items()))
                counts = current
            self.stop.wait(0.2 if busy else 5)
        try:
            if self.gateway.settings['status']:
                self.gateway.ask('PUT', 'status', dict(state='stopped'))
        except Exception:
            self.say('RadioPost office could not confirm the stop.')

    def close(self):
        self.stop.set()
        self.thread.join()
