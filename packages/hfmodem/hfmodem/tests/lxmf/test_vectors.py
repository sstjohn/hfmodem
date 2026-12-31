# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fixed public test identities and wire examples."""
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

from hfmodem.lxmf import crypto as c, wire as w, mail
from hfmodem.lxmf.codec import pack, unpack
from hfmodem.lxmf.resource import Incoming, Outgoing

ROOT = Path(__file__).with_name('fixtures')
V = json.loads((ROOT/'vectors.json').read_text())
O = json.loads((ROOT/'open.json').read_text())
b = bytes.fromhex
private = x25519.X25519PrivateKey.from_private_bytes
ids = {k: c.Identity(b(v['private'])) for k, v in V['identity'].items()}
A, B, N = (ids[k] for k in 'ABN')


def same(actual, expected):
    if actual != b(expected):
        raise AssertionError('wire mismatch')


def test_basics():
    for k, identity in ids.items():
        same(identity.public, V['identity'][k]['public'])
        same(identity.hash, V['identity'][k]['hash'])
    for d in V['destination']:
        same(w.name_hash(d['name']), d['name_hash'])
        same(w.destination(d['name'], ids[d['identity']].public if d['identity'] else b''), d['hash'])
    for h in V['hkdf']:
        same(c.derive(b(h['ikm']), b(h['salt']) if h['salt'] else None, h['length']), h['out'])
    for t in V['token']:
        same(c.token(b(t['key']), b(t['plain']), b(t['iv'])), t['out'])
        same(c.decrypt(b(t['key']), b(t['out'])), t['plain'])
    for s in V['stamp_target']:
        assert c.target(s['cost']) == int(s['target'], 16)
    for a in V['ifac']:
        access = c.Access(a['network_name'], a['passphrase'], a['size'])
        same(access._key, a['key'])
        same(access.wrap(b(a['raw'])), a['wrapped'])
        same(access.unwrap(b(a['wrapped'])), a['raw'])


def test_announces_and_path():
    for a in V['announce']:
        who = ids[a['identity']]
        now = a['unix_time']
        app = (mail.node_app(b'Node N', now, True, 256, 10240, (22.5, 3., 23.2), program=b'example')
               if who is N else mail.delivery_app(b'Station A' if who is A else b'Station B', None if who is A else 13))
        same(app, a['app_data'])
        same(w.material(who.public, a['name']), a['stamp_material'])
        packet = w.announce(who, a['name'], b(a['stamp']), app, now, random=b(a['random']),
                            ratchet=b(a['ratchet_public'] or ''), answer=a['context'] == 11)
        same(packet.raw, a['packet'])
        peer = w.Peer.read(w.Packet.parse(packet.raw))
        assert peer.time == now and peer.cost == a['link_cost']
    r = V['path_request']
    path = w.path_request(b(r['destination']), b(r['requester']), tag=b(r['tag']), stamp=b(r['stamp']))
    same(path.raw, r['packet'])
    assert w.wanted_path(path) == (b(r['destination']), b(r['tag']))


def test_singles():
    r = V['ratchet']
    ratchet = private(b(r['private']))
    same(ratchet.public_key().public_bytes_raw(), r['public'])
    same(c.digest(b(r['public']))[:10], r['id'])
    same(w.OPEN, O['destination'])
    entries = []
    for i, s in enumerate(V['single_encryption']):
        x = private(b(s['ephemeral_private']))
        shared = c.exchange(x, b(s['recipient_x25519_public']))
        same(shared, s['shared'])
        key = c.derive(shared, B.hash)
        same(key, s['key'])
        same(key[:32], s['mac_half'])
        data, aes = c.seal(B.public, b(s['plain']), b(s['recipient_x25519_public']), ephemeral=x, iv=b(s['iv']))
        same(data, s['payload'])
        same(aes, s['aes_half'])
        packet = w.Packet(0, w.destination(w.DELIVERY, B.public), data)
        same(packet.raw, s['packet'])
        same(packet.hash, s['packet_hash'])
        same(B.open(data, (ratchet,))[0], s['plain'])
        same(c.listen(aes, data[32:]), s['plain'])
        for explicit, name in enumerate(('implicit', 'explicit')):
            proof = packet.proof(B.ed, explicit)
            same(proof.raw, s[name+'_proof_packet'])
            packet.check(proof, B.public)
        entries.append((packet.hash, aes))
        same(w.disclosure(entries[-1:]).raw, O['packets'][i]['packet'])
    entries.append((b(V['link']['link_id']), b(V['link']['aes_half'])))
    same(w.disclosure(entries).raw, O['packets'][3]['packet'])
    s = O['computable_one_time_key']
    packet = w.Packet.parse(b(s['packet']))
    x = private(b(s['ephemeral_private']))
    data, aes = c.seal(B.public, b(s['plain']), b(r['public']), ephemeral=x, iv=b(s['iv']))
    same(c.derive(c.exchange(x, b(r['public'])), B.hash), s['key'])
    same(w.Packet(0, packet.dest, data).raw, s['packet'])


def links():
    l = V['link']
    caller = w.Link.call(b(l['destination']), B.public, l['link_cost'],
                         private=private(b(l['initiator_x25519_private'])),
                         signer=ed25519.Ed25519PrivateKey.from_private_bytes(b(l['initiator_ed25519_private'])))
    same(caller.request.raw, l['request_packet'])
    same(caller.id, l['link_id'])
    receiver, proof = w.Link.answer(caller.request, B, private=private(b(l['responder_x25519_private'])))
    same(proof.raw, l['proof_packet'])
    caller.establish(proof)
    same(caller._key, l['key'])
    same(caller.disclose().raw, O['packets'][2]['packet'])
    return caller, receiver


def test_link():
    caller, receiver = links()
    l = V['link']
    same(caller.keepalive().raw, l['keepalive'])
    same(receiver.keepalive().raw, l['keepalive_answer'])
    for k, ctx in [('rtt', 254), ('identify_as_A', 251), ('data', 0), ('close', 252)]:
        plain = b(O['link_opens'][k])
        part = l[k]
        iv = b(part['iv'])
        if k == 'rtt':
            assert pack(part['value']) == plain
        pkt = caller.identify(A, iv) if ctx == 251 else caller.send(ctx, plain, iv)
        same(pkt.raw, part['packet'])
        same(c.listen(b(l['aes_half']), pkt.data), O['link_opens'][k])
        assert receiver.decrypt(pkt.data) == plain
        if not ctx:
            same(receiver.proof(pkt).raw, part['proof_by_responder'])
            same(caller.proof(pkt).raw, part['proof_if_receiver_were_initiator'])
            caller.check(pkt, receiver.proof(pkt))
    r = l['request']
    same(c.short(r['path'].encode()), r['path_hash'])
    request = caller.send(9, pack(unpack(b(r['plain']))), b(r['iv']))
    same(request.raw, r['packet'])
    same(request.hash[:16], r['request_id'])
    same(receiver.send(10, b(r['response_plain']), b(r['response_iv'])).raw, r['response_packet'])
    same(c.listen(b(l['aes_half']), request.data), O['link_opens']['request'])
    same(c.listen(b(l['aes_half']), b(r['response_packet'])[19:]), O['link_opens']['response'])


def test_resource():
    caller, receiver = links()
    r = V['resource']
    out = Outgoing(caller, b(r['data']), False, prefix=b(r['prefix']), salt=b(r['random_hash']), iv=b(r['iv']))
    same(out.hash, r['hash'])
    same(out.offer, r['advertisement_plain'])
    same(caller.send(2, out.offer, b(r['advertisement_iv'])).raw, r['advertisement_packet'])
    aes = b(V['link']['aes_half'])
    same(c.listen(aes, b(r['advertisement_packet'])[19:]), O['link_opens']['resource_offer'])
    rx = Incoming(out.offer)
    req = rx.request()
    same(req, r['request_plain'])
    same(receiver.send(3, req, b(r['request_iv'])).raw, r['request_packet'])
    for pkt, expected in zip(out.requested(caller, req), r['part_packets'], strict=True):
        same(pkt.raw, expected)
        rx.accept(pkt.data)
    same(rx.assemble(receiver.decrypt), r['data'])
    same(c.listen(aes, b''.join(out.parts.values())), O['link_opens']['resource_stream'])
    same(w.Packet(15, caller.id, out.proof, 5).raw, r['proof_packet'])


def test_mail():
    m = V['lxmf']
    for key in ('plain', 'stamped', 'with_ticket_field', 'ticket_stamp'):
        item = m[key]
        original = m['plain'] if key == 'ticket_stamp' else item
        raw = b(item['wire'])
        msg = mail.Message.read(raw, A.public, item.get('cost', 0), [b(item.get('ticket', ''))])
        assert msg.verified and msg.stamped
        same(msg.id, item['id'])
        if key != 'ticket_stamp':
            same(raw[32:96], item['signature'])
        if key == 'with_ticket_field':
            same(msg.ticket(msg.time)[1], item['ticket'])
        rebuilt = mail.message(A, w.destination(w.DELIVERY, B.public), original['timestamp'],
                               b(original['content']), b(original['title']), msg.fields,
                               stamp=b(item.get('stamp', '')), ticket=b(item['ticket']) if key == 'ticket_stamp' else None)
        same(rebuilt, item['wire'])
    same(b(m['plain']['wire'])[16:], m['opportunistic_plain'])
    p = m['propagated']
    raw, aes = mail.propagate(b(m['plain']['wire']), B.public, ephemeral=private(b(p['ephemeral_private'])), iv=b(p['iv']))
    same(raw, p['transient'])
    mid = c.digest(raw)
    same(mid, p['transient_id'])
    same(mid, O['propagated']['transient_id'])
    same(mid[:4]+aes, O['propagated']['entry'])
    same(c.listen(aes, raw[48:]), O['propagated']['opens_to'])
    assert c.valid(mid, b(p['node_stamp']), p['cost'])
    same(mail.upload(raw, m['plain']['timestamp'], p['cost'], b(p['node_stamp'])), p['upload'])
    peer = m['peering_key']
    assert c.valid(b(peer['material']), b(peer['key']), peer['cost'])


def test_published_key_packet():
    page = Path(__file__).resolve().parents[5] / 'docs/protocols/reticulum/OPEN.md'
    text = page.read_text()
    assert O['packets'][2]['packet'] in text and w.OPEN.hex() in text and O['name'] in text
    assert mail.WARNING in text
