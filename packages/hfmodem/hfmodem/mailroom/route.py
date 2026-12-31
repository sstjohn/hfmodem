# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Routes for one copy, given the station planner's channels in calling order."""
from dataclasses import dataclass, replace
from datetime import datetime

from ..radiopost.identity import SEND, lowercase
from ..radiopost.session import queue_state
from . import cross
from .address import NETWORKS, to_rp_wire
from .room import target


@dataclass(frozen=True)
class Step:
    kind: str
    station: str = ''
    dial_hz: int | None = None
    mode: str = ''
    protocol: str = ''
    when: datetime | None = None
    chance: float | None = None
    reason: str = ''
    needs: str = ''
    peer_id: str = ''
    width: int | None = None


def expects(room, box, held):
    if box.net != 'wl':
        return False
    if box.name in held or getattr(room, 'held_mail', None) and room.held_mail.serves(box):
        return True
    return bool(room._rows("""SELECT 1 FROM attempt a JOIN copy c ON c.id=a.copy
        WHERE (c.net,c.name,c.office)=(?,?,?) AND a.outcome IN ('taken','duplicate','collected')
        AND (c.route='hold' OR a.kind='hold' OR a.outcome='collected')
        LIMIT 1""", *box))


def queued_at(room, row, now=None):
    if row['form'] == 'rp' and len(row['native']) == 24:
        for call, at in room._rows('SELECT gateway, at FROM deferred WHERE id=?', bytes.fromhex(row['native'])):
            if queue_state(at, room._now() if now is None else now) == 'queued':
                return call


def gateway_block(room, row, now=None):
    """A signed RadioPost envelope cannot be narrowed for the remaining recipients."""
    if row['operator']:
        return
    if room._rows("""SELECT 1 FROM copy WHERE message=? AND box='out'
            AND state NOT IN ('taken','collected','delivered')
            AND (state NOT IN ('waiting','unconfirmed') OR route IN ('direct','hold')
                 OR why='paused' OR expires<=?) LIMIT 1""", row['id'], room._now() if now is None else now):
        return 'Only direct delivery can preserve the remaining recipients.'


def gateway_ids(room):
    rows = room.outbox(open_only=True)
    return {row['native'] for row in rows if row['form'] == 'rp'
            and not gateway_block(room, row)}


def plan(room, copy, *, now, channels=(), held=()):
    if copy['state'] not in ('waiting', 'unconfirmed'):
        return []
    box = target(copy)
    pin = copy['route']
    system = box.net if box.net != 'email' else ('chat' if copy['form'] == 'text' else copy['form'])
    hold = Step('hold', protocol=system, reason='Wait for the addressee to collect it.')
    if copy['why'] == 'paused' or copy['expires'] is not None and copy['expires'] <= now.timestamp():
        return [replace(hold, needs=copy['why'] or 'Expired.')]
    if system == 'lx':
        from .reticulum import mode, spell
        cfg = room.mail.lx
        if not cfg or not cfg.dial_hz:
            return [replace(hold, needs='Set name and dial_hz under [mail.lx].')]
        return [Step('node' if cfg.via else 'direct', cfg.via or 'lx:' + box.name, cfg.dial_hz,
                     'modem73', system, reason=spell(mode(cfg, box, bool(copy['operator']))),
                     needs=cross.blocked(room, copy, 'lx:' + box.name), width=2400)]
    if system == 'email':
        return [replace(hold, needs=copy['why'] or 'Set [mail] email_via to an available service.')]
    if system == 'internet':
        from .internet import blocked
        account = room.mail.internet
        if room._token is None and copy['operator'] == '' and copy['net'] == 'email' and not copy['name']:
            return [Step('submission', account.smtp_host, protocol=system, reason='Send and collect over TLS.')]
        return [Step('submission', account.smtp_host if account else '', protocol=system,
                     reason='Send and collect over TLS.', needs=blocked(room, copy))]
    if why := cross.blocked(room, copy, None):
        return [replace(hold, needs=why)]
    if pin == 'hold' or box.net == 'bbs':
        return [hold]
    gateway = queued_at(room, copy, now.timestamp())
    needs = ''
    account = room.credential if system == 'rp' else None
    if system == 'rp':
        if not account or not account.flags & SEND or account.expires <= now.timestamp():
            needs = 'A current RadioPost account with permission to send is required.'
        elif not copy['operator'] and copy['net'] == 'rp' and lowercase(account.address) != f"{copy['name']}@{copy['office']}":
            needs = 'Use the RadioPost account that wrote this message.'
    steps = [hold] if not pin and expects(room, box, held) else []
    routes = NETWORKS[system].routes
    blocked = gateway_block(room, copy, now.timestamp()) if system == 'rp' else ''
    for kind in routes:
        if kind == 'hold':
            continue
        if pin and pin != kind and not (pin == 'gateway' and kind == 'office' and box.net == 'email'):
            continue
        if kind == 'direct' and box.net == 'email':
            continue
        found = False
        for step in channels:
            if step.protocol != system or step.kind != kind:
                continue
            if kind == 'direct' and step.station != box.name.upper():
                if system != 'rp' or lowercase(to_rp_wire(box)) not in room.accounts(step.station):
                    continue
            found = True
            radio = None if kind == 'office' else step.station
            why = cross.blocked(room, copy, radio) or needs or (blocked if kind != 'direct' else '') or step.needs
            if gateway and kind in ('office', 'gateway') and room._get('offline ' + step.station):
                why = why or 'Last call was offline. Check for mail first.'
            steps.append(replace(step, needs=why, reason=step.reason))
        if not found and (kind in ('office', 'gateway', 'direct') or system == 'chat' and kind == 'relay'):
            missing = {'office': 'Set up a local RadioPost gateway for the sending office.',
                       'gateway': 'No listed or named gateway channel. Run hfmodem console peers refresh.',
                       'relay': 'No CHAT station is known to offer this service.',
                       'direct': 'No channel listed or heard for this mailbox. Check the address or wait for a call.'}
            steps.append(Step(kind, protocol=system, needs=needs or missing[kind]))
    if 'hold' in routes and not pin:
        steps.append(hold)
    if gateway:
        steps.append(replace(hold, station=gateway, reason=f'Queued at {gateway}. Awaiting confirmation.'))
    return sorted(steps, key=lambda step: bool(step.needs))
