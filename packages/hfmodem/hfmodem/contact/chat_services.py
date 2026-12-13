# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shared profile/channel service admission and persisted route lookup."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Readiness:
    allowed: bool
    reason: str = ''


def readiness(session, service, *, generation=None, advertisement=False, reply=False, settled=False,
              operator=False):
    c, link, channel = session.client, session.link, session.flow.channel_plan
    if not link.profile.permits(channel, service, operator):
        return Readiness(False, 'application dialect is not verified for this channel/service')
    if generation is not None and generation != c.link_generation:
        return Readiness(False, 'service generation is stale')
    if not link.valid() or link.fenced or link.retired or link.recovery_required:
        return Readiness(False, 'attachment ownership or admission unavailable')
    if advertisement:
        return Readiness(True)
    if c.closed or not c.connected:
        return Readiness(False, 'service requires an established link')
    if reply:
        return Readiness(True)
    if channel.is_calling(session.flow.dial) and not (operator and service in link.profile.operator_services):
        return Readiness(False, 'service requires QSY off the calling frequency')
    if settled and (session._opening or session.steps is not None or c.pending or c.ptt
                    or session.mail_ack.busy or session.files.active or session.bbs_host.active
                    or session._data_status()[0] or c._messages.pending):
        return Readiness(False, 'service requires settled exchanges')
    return Readiness(True)


def require(session, service, **policy):
    from .vchat import HostError
    state = readiness(session, service, **policy)
    if not state.allowed:
        raise HostError(state.reason)


def route(session, notice):
    channel = session.flow.channel_plan
    from .chat_names import current
    protocol, profile = notice.get('protocol', 'vara'), current(notice.get('profile', 'vchat'))
    if (protocol, profile) != (channel.protocol, channel.profile):
        raise ValueError('mail route protocol/profile differs from active attachment')
    if current(notice.get('channel', channel.id)) != channel.id:
        raise ValueError('mail route requires explicit activation of its saved channel')
    if notice.get('channel_revision', channel.revision) != channel.revision:
        raise ValueError('mail route channel revision is stale')
    return channel.slot_for(notice['dial_hz'])
