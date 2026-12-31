# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shared profile/channel service admission and persisted route lookup."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Readiness:
    allowed: bool
    reason: str = ''


def board_available(session):
    core = getattr(getattr(session, 'bbs', None), 'core', None)
    return core is not None and getattr(core, 'available', True)


def hosting(session):
    """Whether this station has a board or files of its own to offer."""
    catalog = getattr(getattr(session, 'bbs_host', None), 'catalog', None)
    return board_available(session) or catalog is not None and catalog.usable


def readiness(session, service, *, generation=None, advertisement=False, reply=False, settled=False,
              operator=False):
    c, link, channel = session.client, session.link, session.flow.channel_plan
    if generation is not None and generation != c.link_generation:
        return Readiness(False, 'service generation is stale')
    for blocked, reason in ((not link.valid(), 'attachment ownership is stale'),
                            (link.fenced, 'attachment admission is fenced'),
                            (link.retired, 'attachment is retired'),
                            (link.recovery_required, 'attachment requires recovery')):
        if blocked:
            return Readiness(False, reason)
    if c.closed or not advertisement and not c.connected:
        return Readiness(False, 'that needs a link')
    reasons = []
    if advertisement:
        ours = service == 'bbs' and hosting(session)
    else:
        ours = service in ('mail', 'bbs', 'directory', 'files')
    if not link.profile.permits(channel, service, operator=ours):
        reasons.append('this channel is not set up for that service')
    if not advertisement and service != 'bbs' and c.unmarked:
        reasons.append(f'{session.peer} has sent no CHAT records')
    if not (advertisement or reply) and session.on_calling_channel():
        reasons.append('still on the calling frequency')
    if settled and (session.flow.state != 'connected' or session._opening
                    or session.steps is not None or c.pending or c.ptt
                    or session.mail_ack.busy or session.files.active or session.bbs_host.active
                    or session.parking.active or session.email.waiting or session.bbs.owned
                    or session._bbs_waiting or session._data_status()[0] or c._messages.pending):
        reasons.append('another exchange is under way')
    return Readiness(operator or not reasons, '; '.join(reasons))


def require(session, service, **policy):
    from .vchat import HostError
    state = readiness(session, service, **policy)
    if not state.allowed:
        raise HostError(state.reason)
    if session.files.opaque or session.files.receiving or session.bbs_host.active:
        raise HostError('Application commands cannot share an active binary file stream')
    if state.reason:
        warn(session, state.reason)


def warn(session, reason):
    capture = getattr(session, '_policy_warning_capture', None)
    if capture is not None:
        capture.append(reason)
        return
    key = (session.client.link_generation, reason)
    warnings = getattr(session, '_policy_warnings', set())
    if key not in warnings:
        session.say(f'Warning: {reason}')
        session._policy_warnings = {item for item in warnings if item[0] == key[0]} | {key}


def route(session, notice):
    channel = session.flow.channel_plan
    from .chat_names import current
    active = session.link.profile
    protocol = notice.get('protocol', active.protocol)
    profile = current(notice.get('profile', active.name))
    if (protocol, profile) != (active.protocol, active.name):
        raise ValueError('mail route protocol/profile differs from active attachment')
    if current(notice.get('channel', channel.id)) != channel.id:
        raise ValueError('mail route requires explicit activation of its saved channel')
    return channel.slot_for(notice['dial_hz'])
