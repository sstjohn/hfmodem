# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive provenance and action-time routing for the shared heard list."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

from .chat_names import current
from .chat_channels import MODES
from .chat_state import Observation


def validate(entry, *, observation_id=None, revision=None, protocol='vara',
             profile='vchat', channel=None, band=None, now, max_age):
    obs = entry.observation
    if observation_id is not None and (entry.observation_id, entry.revision) != (observation_id, revision):
        raise ValueError('heard observation changed; select it again')
    if now < entry.at or now - entry.at > max_age:
        raise ValueError('heard observation is stale; wait for a fresh observation')
    if entry.band not in (None, band):
        raise ValueError(f'{entry.call} was heard on {entry.band} m; /band {entry.band} first')
    if obs is not None:
        if obs.peer and obs.peer != entry.call or obs.bandwidth_hz is not None and obs.bandwidth_hz != entry.bw:
            raise ValueError('heard peer or bandwidth changed; select a fresh observation')
        if (obs.protocol, obs.profile) != (protocol, profile):
            raise ValueError('heard protocol/profile differs from the active attachment')
        if channel is not None and obs.channel != channel:
            raise ValueError('heard channel differs from the active attachment')
        if obs.tentative_slot is not None and (obs.protocol not in MODES or not MODES[obs.protocol].levels):
            raise ValueError(f'{entry.call} called CQ on slot {obs.tentative_slot}; '
                             'its PACTOR dial is unverified, so it is not answered')
        if not obs.actionable:
            raise ValueError('receive-only heard route')
    return entry


def mark(validation):
    """A row's validation as the operator reads it; an invalid or missing check is shown, not dropped."""
    return {'application check valid': 'check ✓', 'application check invalid': 'check ✗',
            'application check missing': 'check missing'}.get(validation, validation)


#: A P1 envelope off the dial's 1500 Hz centre by more than this is someone else's dial.
CENTRE_TOLERANCE_HZ = 100


def form_of(meta):
    """What a monitor record decoded, in plain words."""
    if meta.get('form'):
        return meta['form']
    return 'RUP beacon' if meta.get('event') == 'rup' else 'P1 unproto' if meta.get('source') == 'ptc' else 'P1 ARQ'


def listening_dial(record, listening_dial_hz):
    """The dial a monitor on `listening_dial_hz` heard this record on, or None when its RF centre is elsewhere."""
    from ..shrike.spec import CENTER_FREQ_HZ
    rf = record.get('rf_hz')
    if listening_dial_hz is None or rf is not None and abs(rf - listening_dial_hz - CENTER_FREQ_HZ) > CENTRE_TOLERANCE_HZ:
        return None
    return listening_dial_hz


def envelope_heard(message, at):
    """The heard row of a checked beacon or CQ envelope, or a broadcast envelope's message; else None."""
    from ..kestrel.broadcast import Broadcast
    from ..shrike.pchat_unproto import safe_text
    from .vchat import Heard, callsign
    if message.check_status != 'valid':
        return None
    sender = safe_text(message.sender)
    try:
        callsign(sender)
        if message.type == b'5' and message.fields[2] == b'ALL':
            from .mailgate import parse
            if notice := parse(sender, message.fields[3], plain=True):
                return Broadcast(1, sender, 'ALL', notice.text().encode())
            return None
        if message.type == b'3' and message.body is not None:
            return Broadcast(1, sender, safe_text(message.fields[2]), message.body)
        if message.type not in (b'1', b'2'):
            return None
        entry = Heard.parse(0, f'CQFRAME {sender} 500', None, at)
    except ValueError:
        return None
    entry.beacon = message.type == b'1'
    entry.grid = message.locator or ''
    entry.status = safe_text(message.fields[2])
    return entry


def fec_heard(payload, at, *, source='ardop'):
    """One checked beacon, CQ or broadcast in a calling frame."""
    from ..shrike.pchat_unproto import Envelope, Parser
    from .vchat import BEACON_TEXT, Heard, callsign
    try:
        text = payload.decode('ascii').strip()
        if BEACON_TEXT.fullmatch(text):
            entry = Heard.advanced(0, text, None, at)
        elif re.fullmatch(r'CQFRAME [A-Z0-9/-]+ (?:200|500|2300|2750)', text):
            entry = Heard.parse(0, text, None, at)
        else:
            messages = Parser().feed(payload, at, source=source)
            return (envelope_heard(messages[0], at)
                    if len(messages) == 1 and isinstance(messages[0], Envelope) else None)
        callsign(entry.call)
    except (UnicodeError, ValueError):
        return None
    return entry


class MonitorHeard:
    """Normalized shrike monitor events in the heard list.

    A PACTOR session answers what it heard on the dial it is tuned to or its calling
    dial; anything else, and every row seen without a dial, is receive-only.
    """

    def __init__(self):
        self.incomplete = set()

    def ingest(self, session, record, *, channel, band, dial_hz=None):
        from .vchat import Heard
        from ..shrike import rup, pchat_unproto as sc
        meta = record.get('monitor') or {}
        if not meta.get('unproto'):
            return None
        event = meta.get('event')
        source, epoch = meta.get('source', ''), meta.get('epoch', 0)
        scope = channel, source, epoch
        if event == 'gap':
            self.incomplete.add(scope)
            for entry in session.heard:
                obs = entry.observation
                if obs and (obs.channel, obs.source, obs.epoch) == scope and obs.coverage_complete:
                    entry.observation = replace(obs, revision=obs.revision + 1, coverage_complete=False)
                    entry.revision += 1
            return None
        if event not in ('envelope', 'rup'):
            return None
        raw = bytes.fromhex(meta['raw'])
        if event == 'envelope':
            message = sc.parse(raw, meta['first_heard'], meta['last_heard'], source=source, epoch=epoch)
            if message is None:
                raise ValueError('invalid CHAT envelope event')
            call, grid = sc.safe_text(message.sender), message.locator or ''
            kind = {b'1': 'beacon', b'2': 'cq', b'3': 'broadcast', b'4': 'broadcast', b'5': 'gateway'}.get(message.type, 'envelope')
            first, last = meta['first_heard'], meta['last_heard']
            slot = message.cq_slot[1] if message.cq_slot else None
            validation, sn, basis = f'application check {message.check_status}', None, ''
            offered = message.tag.services.replace(' ', ', ') if message.tag and message.tag.services != 'none' else ''
        else:
            from ..shrike.coding import crc16
            if len(raw) != 12 or crc16(raw[:10], 'ccitt-false') != int.from_bytes(raw[10:], 'big'):
                raise ValueError('invalid RUP CRC')
            fields = rup.decode_fields(raw)
            obs = rup.Observation(raw, fields, meta['first_sample'], meta['end_sample'],
                                  meta['frequency_offset'], meta['snr_db'], source, epoch)
            if obs.call is None:
                return None
            call, grid, kind = obs.call, obs.locator or '', 'rup-beacon'
            first, last = obs.first_sample / meta['fs'], obs.end_sample / meta['fs']
            slot, validation, sn, basis = None, 'CRC valid; X opaque', obs.snr_db, 'RUP receiver estimate'
            offered = ''
        evidence = json.dumps(dict(meta, rf_hz=record.get('rf_hz')), sort_keys=True, separators=(',', ':'))
        identity = hashlib.sha256(json.dumps((channel, source, epoch, event, first, last, raw.hex())).encode()).hexdigest()
        if any(e.observation_id == identity for e in session.heard):
            return None
        flow = getattr(session, 'flow', None)
        plan = flow.channel_plan if flow is not None else None
        profile = session.link.profile if plan is not None else None
        carrier = profile and MODES.get(profile.protocol)
        here = (carrier is not None and carrier.levels and profile.name == carrier.profile
                and dial_hz in (flow.calling_hz, flow.dial) and dial_hz is not None and band == plan.band)
        observation = Observation(identity, 1, 'pactor', plan.id if here else channel, 'pchat', dial_hz,
                                  'USB dial' if dial_hz is not None else 'RF centre' if record.get('rf_hz') is not None else 'unknown', source, epoch,
                                  first, last, kind, evidence, validation, here and kind in ('beacon', 'rup-beacon', 'cq'), slot,
                                  scope not in self.incomplete, basis, record.get('rf_hz'), call,
                                  channel_revision=plan.revision if here else 1,
                                  attachment_epoch=session.link.attachment if here else '',
                                  form=form_of(meta))
        entry = Heard(max((e.n for e in session.heard), default=0) + 1, call,
                      plan.listens(None, dial_hz)[0] if here else None,
                      session.bandwidth if here else 0, sn,
                      session.client.clock(), kind in ('beacon', 'rup-beacon'), grid,
                      via=source, band=band, observation=observation, observation_id=identity, offers=offered)
        session.heard.append(entry)
        session.say(session.listing(entry))
        return entry


class MonitorLog:
    """Bounded read-only tail of an existing monitor JSONL file."""

    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0

    def poll(self, session, limit=32):
        with self.path.open('rb') as stream:
            if self.path.stat().st_size < self.offset:
                raise ValueError('monitor log truncated; select a new source')
            stream.seek(self.offset)
            for _ in range(limit):
                line = stream.readline(65537)
                if len(line) > 65536:
                    raise ValueError('monitor record exceeds 64 KiB')
                if not line.endswith(b'\n'):
                    break
                self.offset = stream.tell()
                record = json.loads(line)
                meta = record.get('monitor') or {}
                session.ingest_monitor(record, channel=current(record.get('channel', 'monitor:' + meta.get('source', 'unknown'))),
                                       band=record.get('band_m'), dial_hz=record.get('dial_hz'), live=False)
