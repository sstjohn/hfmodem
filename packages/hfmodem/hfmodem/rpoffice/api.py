# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-5 dispatch shared by the HTTP listener and in-process callers."""
import json
import time
from urllib.parse import parse_qsl, unquote

from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import GATEWAY
from . import accounts, forms, gateways, groups, held, mail, relay
from .common import BAD, MAX_EMAIL, jws, number, parse, problem, require, verify_jws

PUBLIC_LIMIT = 65536


def check_size(office, method, target, auth, size):
    if size <= PUBLIC_LIMIT:
        return
    require(size <= 2 * MAX_EMAIL, Code.TOO_LARGE)
    path = unquote(target.partition('?')[0])
    bulk = method == 'POST' and (path in ('/rp/v1/direct', '/rp/v1/reports', '/rp/v1/relayed')
                                 or path.startswith('/rp/v1/sessions/') and path.endswith('/messages'))
    require(bulk or method == 'PUT' and path.startswith('/rp/v1/forms/'), Code.TOO_LARGE)
    try:
        with office.transaction(preflight=True) as tx:
            if path == '/rp/v1/relayed' and auth.startswith('RadioPost-JWS '):
                trust = tx.trust()
                keys = [k.public for host, records in trust.keys.items() if host != tx.domain
                        for kid, k in records.items() if k.valid_at(tx.now)
                        and kid not in trust.revoked_kids.get(host, ())]
                data = verify_jws(auth.split(' ', 1)[1], keys)
                require(abs(number(data['time']) - tx.now) <= 600)
                require(len(bytes.fromhex(data['sha256'])) == 32)
            else:
                cred = accounts.authorize(tx, auth, False)
                gateway = bulk and path != '/rp/v1/direct'
                require(bool(cred.flags & GATEWAY) == gateway)
    except BAD:
        raise RadioPostError(Code.TOO_LARGE) from None


def dispatch(tx, method, path, query, body, auth, signer):
    match method, path:
        case 'POST', ['held-copies', 'fetch']:
            return held.fetch(tx, body)
        case 'POST', ['auth', 'challenge']:
            tx.lock()
            return accounts.challenge(tx)
        case 'POST', ['auth', 'token']:
            return accounts.login(tx, body)
        case 'POST', ['enroll']:
            return accounts.enroll(tx, body)
        case 'POST', ['applications']:
            return 202, accounts.apply(tx, body)
        case 'GET', ['applications', ident]:
            return accounts.application(tx, ident)
        case 'GET', ['forms', fingerprint]:
            return forms.template(tx, fingerprint)
        case 'GET', ['info' | 'revocations' | 'post-offices' | 'routes' | 'gateways'] | ['gateways', 'status']:
            return jws(tx.key(), gateways.public(tx, '/'.join(path)))

    if signer:
        mail.prepare(path, body)
        tx.lock()
        return relay.relayed(tx, body, signer=signer)
    renewing = method == 'POST' and path == ['credentials']
    cred = accounts.authorize(tx, auth, renewing)
    if method == 'POST':
        mail.prepare(path, body)
    tx.lock()
    if path[0] in ('sessions', 'reports', 'copies', 'status', 'radio-applications', 'relayed'):
        require(cred.flags & GATEWAY, Code.NOT_AUTHORIZED)
        match method, path:
            case 'POST', ['relayed']:
                return relay.relayed(tx, body, cred)
            case 'POST', ['copies', 'claim']:
                return relay.claim(tx, cred, body)
            case 'POST', ['copies', 'relayed']:
                return relay.complete(tx, cred, body)
            case 'POST', ['sessions']:
                return 201, mail.start(tx, cred, body)
            case _, ['sessions', ident, *rest]:
                result = mail.session(tx, cred, method, ident, rest, query, body)
                return (202, None) if rest == ['files'] else result
            case 'POST', ['reports']:
                return mail.reports(tx, cred.operator, body, mail.report)
            case 'POST', ['radio-applications']:
                return 202, accounts.apply(tx, body, cred.operator)
            case 'PUT' | 'DELETE', ['status']:
                return gateways.status(tx, cred, body if method == 'PUT' else None)
            case 'GET', ['copies']:
                return gateways.poll(tx, cred, query)
            case 'POST', ['copies', 'ack']:
                return gateways.ack(tx, cred, body)
        raise RadioPostError(Code.UNKNOWN_MESSAGE)

    if method == 'GET' and path == ['held-copies', 'held']:
        require(not cred.flags & GATEWAY, Code.NOT_AUTHORIZED)
        return held.read(tx, cred)
    require(tx.local(cred.address) and (renewing or not cred.flags & GATEWAY), Code.NOT_AUTHORIZED)
    addr = cred.address
    if path[0] == 'office':
        require(tx.config.get('administration', True), Code.UNKNOWN_MESSAGE)
        require(accounts.operator(tx, cred), Code.NOT_AUTHORIZED)
        if path[1:] == ['radio-links'] and method in ('GET', 'POST'):
            return relay.links(tx, body if method == 'POST' else None)
        if path[1:2] == ['lists']:
            return groups.lists(tx, None, method, path[2:], body)
        if method == 'PUT' and len(path) == 3 and path[1] == 'trustees':
            return groups.trustees(tx, path[2], body)
        if method == 'DELETE' and len(path) == 3 and path[1] == 'gateways':
            return gateways.withdraw(tx, path[2])
        return accounts.admin(tx, method, path[1:], body, cred)
    match method, path:
        case 'GET' | 'PUT', ['held-copies']:
            return held.choice(tx, addr, body if method == 'PUT' else None)
        case _, ['roles', *rest]:
            return groups.roles(tx, addr, method, rest, body)
        case _, ['lists', *rest]:
            return groups.lists(tx, addr, method, rest, body)
        case 'POST', ['credentials']:
            return dict(credential=tx.renew(cred))
        case 'GET', ['settings']:
            return json.loads(tx.account(addr)['settings'])
        case 'PUT', ['settings']:
            return accounts.settings(tx, addr, body)
        case 'POST' | 'GET', ['accept-list']:
            return accounts.accepts(tx, addr, body if method == 'POST' else {})
        case 'POST', ['gateways']:
            return 201, gateways.register(tx, cred, body)
        case 'PUT', ['gateways', name]:
            return gateways.register(tx, cred, body, name)
        case 'DELETE', ['gateways', name]:
            return gateways.withdraw(tx, name, cred)
        case 'PUT', ['forms', fingerprint]:
            return forms.template(tx, fingerprint, body)
        case 'POST', ['direct']:
            return mail.reports(tx, addr, body, mail.direct)
    raise RadioPostError(Code.UNKNOWN_MESSAGE)


def request(office, method, target, raw=b'', auth=''):
    try:
        route, _, params = target.partition('?')
        require(route.startswith('/rp/v1/'), Code.UNKNOWN_MESSAGE)
        path = [unquote(s) for s in route[7:].split('/')]
        query = dict(parse_qsl(params, max_num_fields=32))
        check_size(office, method, target, auth, len(raw))
        signed = method == 'POST' and path == ['relayed'] and auth.startswith('RadioPost-JWS ')
        wait = number(int(query.get('wait', 0))) if path == ['copies'] else 0
        require(wait <= 60)
        deadline = time.monotonic() + wait
        while True:
            with office.transaction(preflight=True) as tx:
                signer = relay.authenticate(tx, auth.split(' ', 1)[1], raw) if signed else None
                body = parse(raw) if raw else {}
                result = dispatch(tx, method, path, query, body, auth, signer)
            if not wait or method != 'GET' or result['items'] or not result['placing']:
                break
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(left, 1))
        if result is None:
            return 204, None
        return result if type(result) is tuple else (200, result)
    except BAD as error:
        if getattr(error, 'code', None) == Code.UNKNOWN_POST_OFFICE:
            with office.transaction() as tx:
                tx.meet(error.text)
        return problem(error)
