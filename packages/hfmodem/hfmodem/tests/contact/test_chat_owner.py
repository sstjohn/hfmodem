# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from threading import Event
import time

import pytest

from hfmodem.contact.chat_owner import retune_owner
from hfmodem.contact.chat_link import LinkEvent
from hfmodem.tests.contact.test_vchat import Desk
from hfmodem.tests.contact.test_chat_link import advance


def wait(link, ident):
    end = time.monotonic() + 5
    while link.operation(ident) is None and time.monotonic() < end:
        advance(link)
        Event().wait(.001)
    assert link.operation(ident) is not None
    return link.operation(ident)


@pytest.mark.parametrize('cancel_at', ('queued', 'moving', None))
def test_owner_retune_runs_after_boundary_and_reports_actual_even_if_cancelled(cancel_at):
    desk = Desk()
    link, se = desk.session.link, desk.session
    boundary, released, moved = Event(), Event(), Event()
    dial = [se.flow.dial]
    def execute(callback, valid):
        boundary.set()
        assert released.wait(5)
        if not valid():
            raise ValueError('cancelled at owner boundary')
        callback()
    finish_move = Event()
    def tuner(target):
        dial[0] = target
        moved.set()
        assert finish_move.wait(5)
    link.bind_owner(se, retune=retune_owner(execute, se, tuner, lambda: dial[0]))
    target = replace(link.channel, dial_hz=14117500, revision=2)
    ident = link.retune(link.scope, target)
    advance(link)
    advance(link)
    advance(link)
    assert boundary.wait(5)
    assert not moved.is_set()
    if cancel_at == 'queued':
        link.cancel(ident)
        advance(link)
    released.set()
    if cancel_at != 'queued':
        assert moved.wait(5)
    if cancel_at == 'moving':
        link.cancel(ident)
        advance(link)
        assert link.operation(ident) is None
    finish_move.set()
    result = wait(link, ident)
    assert result.actual_dial == (14105000 if cancel_at == 'queued' else target.dial_hz)
    assert result.outcome == ('complete' if cancel_at is None else 'cancelled')
    assert link.fenced == (cancel_at is not None)


def test_a_band_change_fences_old_events_and_a_heard_station_waits_for_its_band():
    desk = Desk()
    se, link = desk.session, desk.session.link
    desk.hear('CQFRAME K7QB-2 500')
    entry = se.heard[0]
    scope = link.scope
    desk.do('/band 40')
    assert link.scope.channel_revision == scope.channel_revision + 1
    assert not link.accept(LinkEvent(scope, 'bytes', b'5 hello'))
    with pytest.raises(ValueError, match='band'):
        se.check_answer(entry.n, entry.observation_id, entry.revision)
    desk.do('/band 20')
    assert se.check_answer(entry.n, entry.observation_id, entry.revision) is entry


def test_mutable_row_cannot_redirect_peer_slot_or_bandwidth():
    desk = Desk()
    desk.hear('CQFRAME K7QB-2 500')
    se = desk.session
    entry = se.heard[0]
    for key, changed in (('call', 'N0XYZ'), ('slot', 3), ('bw', 2300)):
        old = getattr(entry, key)
        setattr(entry, key, changed)
        with pytest.raises(ValueError, match='changed'):
            se.check_answer(entry.n, entry.observation_id, entry.revision)
        setattr(entry, key, old)


@pytest.mark.parametrize('cancel', (False, True))
def test_real_retirement_worker_keeps_reservation_until_all_owners_finish(cancel):
    from hfmodem.contact.chat_owner import retire_owner
    desk = Desk()
    link, se = desk.session.link, desk.session
    entered, release, modem = Event(), Event(), Event()
    host = []
    def close_host(deadline):
        entered.set()
        assert release.wait(max(0, deadline - time.monotonic()))
        host.append('retired')
    link.bind_owner(se, retire=retire_owner(se.client, close_host, lambda: bool(host), modem.is_set))
    ident = link.retire(link.scope)
    advance(link)
    advance(link)
    advance(link)
    assert entered.wait(5) and se.client.closed
    if cancel:
        link.cancel(ident)
    advance(link)
    assert link.operation(ident) is None
    release.set()
    advance(link)
    assert link.operation(ident) is None
    modem.set()
    result = wait(link, ident)
    assert result.outcome == ('cancelled' if cancel else 'complete')
    assert link.retired is (not cancel)
    assert link.fenced
    assert result.unkeyed


def test_retirement_cancels_pending_application_before_owner_request():
    desk = Desk()
    se, link = desk.session, desk.session.link
    from hfmodem.tests.contact.test_chat_link import OwnerRequest
    closed = []
    def pending():
        try:
            yield
        finally:
            closed.append(True)
    se.steps = pending()
    next(se.steps)
    request = OwnerRequest(done=True)
    request.host_retired = request.writer_retired = request.modem_retired = True
    link.bind_owner(se, retire=lambda: request)
    ident = link.retire(link.scope)
    assert wait(link, ident).outcome == 'complete'
    assert closed == [True] and se.steps is None


def test_retirement_failure_never_releases_ownership():
    from hfmodem.contact.chat_owner import retire_owner
    desk = Desk()
    se, link = desk.session, desk.session.link
    def fail(deadline):
        raise RuntimeError('host worker stuck')
    link.bind_owner(se, retire=retire_owner(se.client, fail, lambda: False, lambda: False))
    ident = link.retire(link.scope)
    result = wait(link, ident)
    assert result.outcome == 'failed' and 'host worker stuck' in result.detail
    assert link.fenced and not link.retired
