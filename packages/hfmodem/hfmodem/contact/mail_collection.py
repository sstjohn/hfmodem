# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Parked-mail notices and operator-initiated chat collection.

A CHAT relay forwards mail when the destination connects; there is no
separate download request. Preserve notices until the
operator dismisses them: one received VMail does not prove the relay is empty.
"""
MAIL_WAIT_S = 90       # with nothing new from the peer this long, say that no mail came

class MailCollection:
    def __init__(self, session):
        self.session = session
        self._came = None, 0            # link generation, VMails received on it
        self._quiet = None              # link generation, bytes received, since when; None once told

    def _load(self):
        return self.session.mailbox.notices()

    def notice(self, message, *, dial):
        from .vchat import canonical_call, utc
        s = self.session
        if (message.command != 1
                or message.info not in (b'<SMP>', b'<SMU>')
                or getattr(message, 'control', 3) != 3
                or getattr(message, 'pid', 0xF0) != 0xF0
                or getattr(message, 'path', ())):
            return
        try:
            owner, source, destination = map(canonical_call,
                                             (s.client.mycall, message.source, message.destination))
        except ValueError:
            return
        if destination != owner or source == owner:
            return
        if not s.parking.store.available:
            s.say('the VMail queue is unavailable')
        try:
            notice = dict(source=source, destination=destination,
                          utc=utc(), dial_hz=dial, received=0, urgent=message.info == b'<SMU>',
                          protocol=s.link.profile.protocol, profile=s.link.profile.name,
                          channel=s.flow.channel_plan.id, channel_revision=s.flow.channel_plan.revision)
            s.mailbox.notice_arrived(notice)
        except (OSError, ValueError) as error:
            s.say(f'Parked-mail notice could not be saved: {error}')
            return
        s.say(f'{"Urgent mail" if notice["urgent"] else "Mail"} waiting at {message.source}; '
              f'/vmail collect {message.source} collects it')
        s.emit('vmail_notice', **notice)

    def arrived(self):
        generation = self.session.client.link_generation
        self._came = generation, self._received_here() + 1

    def _received_here(self):
        generation, n = self._came
        return n if generation == self.session.client.link_generation else 0

    @property
    def waiting(self):
        return (self._quiet is not None and self._quiet[0] == self.session.client.link_generation
                and not self._received_here())

    def tick(self):
        """Settled: say once when a station we collect from has brought nothing."""
        s, c = self.session, self.session.client
        if not self.waiting or s.on_calling_channel():
            return
        if self._quiet[1] != c.received:
            self._quiet = c.link_generation, c.received, c.clock()
        elif c.clock() - self._quiet[2] >= MAIL_WAIT_S:
            self._quiet = None
            s.say(f'No VMail from {s.peer} in {MAIL_WAIT_S} s; /bye ends the link')

    def _expect(self):
        c = self.session.client
        self._quiet = c.link_generation, None, None

    def received(self):
        from .vchat import canonical_call
        s = self.session
        self.arrived()
        try:
            owner, peer = map(canonical_call, (s.client.mycall, s.peer))
            if s.mailbox.received(owner, peer):
                s.semantic('mail_notices_changed')
        except (OSError, ValueError) as error:
            s.say(f'VMail saved, but relay notice could not be updated: {error}')

    def command(self, words):
        from .vchat import HostError, base_call, canonical_call
        from .chat_services import route, warn
        s = self.session
        if words == ['collect'] and s.client.connected:
            words = ['collect', s.peer]
        try:
            owner = canonical_call(s.client.mycall)
            try:
                rows = self._load()
            except (OSError, ValueError) as error:
                if len(words) != 2 or words[0] != 'collect':
                    raise
                warn(s, f'saved mail notices are unavailable: {error}')
                rows = []
            mine = [row for row in rows if row['destination'] == owner]
            if words == ['pending']:
                for row in mine:
                    s.say(f"{row['source']}: mail notice on {row['dial_hz'] / 1000:.3f} kHz, "
                          f"{row['utc']}; {'urgent; ' if row.get('urgent') else ''}"
                          f"{row.get('received', 0)} received since notice; "
                          f"/vmail collect {row['source']}")
                s.say('/vmail dismiss CALL drops a notice'
                      if mine else 'no mail notices')
                return
            if words == ['collect']:
                named = s.peer if s.client.connected else mine[-1]['source'] if mine else None
                if named is None:
                    raise ValueError('/vmail collect: no linked station and no saved notice; name the CALL')
                words = ['collect', named]
            if len(words) != 2 or words[0] not in ('collect', 'dismiss'):
                raise ValueError('usage: /vmail pending | /vmail collect [CALL] | /vmail dismiss CALL')
            peer = canonical_call(words[1])
            notice = next((row for row in mine if row['source'] == peer), None)
            if words[0] == 'dismiss':
                if notice is None:
                    raise ValueError(f'No parked-mail notice from {peer}')
                s.mailbox.dismiss(owner, peer)
                s.say(f'Parked-mail notice from {peer} dismissed')
                return
        except OSError as error:
            raise HostError(f'Cannot access parked-mail notices: {error}') from error

        if peer == owner:
            warn(s, f"{peer} is this station's own callsign; collecting")
        if s.client.closed:
            raise HostError('Host connection is closed')
        if s._closing:
            raise HostError('Mail collection cannot use a link that is closing')
        linked = s.client.connected and canonical_call(s.peer) == peer
        if linked and (n := self._received_here()) and not s.on_calling_channel():
            s.say(f'{n} VMail{"s" if n > 1 else ""} received; anything more from {peer} comes by itself')
            return
        if s.moving:
            if linked:
                s._mail_collection_generation = s.client.link_generation
            s.hold(f'/vmail collect {peer}',
                   f'Collecting mail from {peer} once the QSY has ended' if linked else None)
            return
        if notice is None:
            s.say(f'no saved notice from {peer}; asking')
        if linked:
            s.require_service('mail', operator=True)
            s.say(f'Collecting mail from {peer} on this link')
            s._mail_collection_generation = s.client.link_generation
            self._expect()
            s._run(self._linked_collect(), operation='vmail.collect')
            return
        # Reuse normal connection, QSY readiness and cancellation. A notice is
        # an RF claim, never permission to tune or transmit on its own.
        target = notice['dial_hz'] if notice else s.flow.dial
        try:
            slot = route(s, notice or dict(dial_hz=target, protocol=s.flow.channel_plan.protocol,
                                          profile=s.flow.channel_plan.profile))
        except ValueError as error:
            raise ValueError(f'{peer} notice is on {target / 1000:.3f} kHz; {error}') from error
        if s.line_state() is not False:
            raise HostError('Mail collection requires a verified-unkeyed session')
        known = next((entry for entry in reversed(s.heard)
                      if (entry.observation is None or entry.observation.protocol == s.link.profile.protocol)
                      and entry.call == base_call(peer) and entry.band in (None, s.flow.band)), None)
        if not s.broadcast.confirm_retune(f'/vmail collect {peer}'):
            return
        s._leave('call', slot, known.bw if known else s.bandwidth)
        s.peer = peer
        s.say(f'Collecting mail from {peer}; it comes once we are linked and off the calling frequency')
        s._run(self._connect(peer, slot, target))

    def _connect(self, peer, slot, target):
        s = self.session
        s._mail_collection_peer = peer
        s.semantic('attempt_started', peer=peer)
        # Normal /call without a slot uses the current dial. Collection instead
        # returns to the saved notice channel, including after passive following.
        if slot is None and s.flow.dial != target:
            yield from s.flow.tune_steps(target)
        try:
            return (yield from s._connecting(peer, slot))
        finally:
            s._mail_collection_peer = None
            if s.client.connected:
                self._expect()

    def _linked_collect(self):
        s = self.session
        if s.on_calling_channel():
            if s.flow.wire_profile.accept_before_move:
                # WHY: parked PACTOR mail uses the normal QSY; no download tag is evidenced.
                yield from s.flow.request_qsy_steps(1)
            elif s.flow.wire_profile.auto_qsy:
                yield from s.flow.request_qsy_steps(s.free_slot())
