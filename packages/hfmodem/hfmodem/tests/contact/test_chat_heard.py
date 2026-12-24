# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import json

import pytest

from hfmodem.contact import chat_state as s
from hfmodem.contact.chat_heard import MonitorLog
from hfmodem.tests.contact.test_chat_controller import adapter, execute
from hfmodem.tests.contact.test_vchat import Desk


def envelope(raw=b'<2|KJ5XF-12|||k>', at=1, epoch=0):
    return dict(monitor=dict(unproto=True, event='envelope', raw=raw.hex(),
                            first_heard=at, last_heard=at, source='saved-P1', epoch=epoch))


def ingest(session, record):
    return session.ingest_monitor(record, channel='pactor-20', band=20, dial_hz=14120000)


def test_monitor_rows_are_read_only_even_armed_and_survive_channel_changes():
    desk, port, _ = adapter()
    desk.session.arm(True)
    before = desk.sent, desk.texts, list(desk.tunes), list(desk.armed)
    row = ingest(desk.session, envelope())
    snap = port.project()
    assert s.decode(s.encode(snap)) == snap
    h = snap.receive.heard[0]
    assert h.observation.protocol == 'pactor'
    assert h.observation.tentative_slot == 12
    assert h.frequency_hz == 14120000
    action = s.ChatAnswer(h.n, observation_id=h.observation_id, observation_revision=h.revision)
    assert port.preflight(action).availability == 'blocked'
    assert execute(port, action)[1].state == 'refused'
    with pytest.raises(ValueError, match='protocol/profile'):
        desk.session.answer(row.n)
    desk.flow.band = 40
    assert port.project().receive.heard == snap.receive.heard
    assert (desk.sent, desk.texts, desk.tunes, desk.armed) == before


def test_repeats_out_of_order_blank_grids_and_gap_keep_evidence():
    desk = Desk()
    old = ingest(desk.session, envelope(b'<1|0Z0ZZ|0I|KM72JA|?>', 30))
    raw = '0b6399d18c786d1c8209d502'
    record = dict(monitor=dict(unproto=True, event='rup', raw=raw, first_sample=24000,
                              end_sample=188480, fs=12000, frequency_offset=0., snr_db=-3.,
                              source='saved-P1', epoch=0))
    rup = ingest(desk.session, record)
    assert rup.grid == '' and old.grid == 'KM72JA'
    assert rup.observation.last < old.observation.last
    assert rup.observation.snr_basis == 'RUP receiver estimate'
    assert json.loads(rup.observation.evidence)['raw'] == raw
    assert ingest(desk.session, record) is None
    repeat = ingest(desk.session, envelope(b'<1|0Z0ZZ|||?>', 40))
    assert repeat.observation_id != old.observation_id
    assert repeat.grid == ''
    ingest(desk.session, dict(monitor=dict(unproto=True, event='gap', source='saved-P1', epoch=0)))
    assert all(not e.observation.coverage_complete and e.revision == 2 for e in desk.session.heard)
    fresh = ingest(desk.session, envelope(at=1, epoch=1))
    assert fresh.observation.coverage_complete
    assert not desk.texts and not desk.tunes


def test_vara_answer_requires_identity_fresh_route_and_matching_channel():
    desk, port, _ = adapter()
    desk.hear('CQFRAME K7QB-2 500')
    e = desk.session.heard[0]
    action = s.ChatAnswer(e.n, observation_id=e.observation_id, observation_revision=e.revision)
    assert port.preflight(action).availability != 'blocked'
    assert port.preflight(replace(action, observation_id='obsolete')).availability == 'blocked'
    e.observation = replace(e.observation, tentative_slot=2)
    assert port.preflight(action).availability == 'blocked'
    e.observation = replace(e.observation, tentative_slot=None, channel='another-channel')
    assert port.preflight(action).availability == 'blocked'
    e.observation = replace(e.observation, channel=f'vara:20:{desk.session.calling_hz}')
    desk.host.now += 3600
    assert port.preflight(action).availability == 'blocked'
    assert not desk.texts


def test_number_does_not_rebind_after_reordering():
    desk = Desk()
    desk.hear('CQFRAME K7QB-2 500', 'CQFRAME WX2DX-4 500')
    first = desk.session.heard[0]
    desk.session.heard.reverse()
    assert desk.session.check_answer(first.n, first.observation_id, first.revision) is first


def test_monitor_log_partial_record_and_bounds(tmp_path):
    desk = Desk()
    path = tmp_path / 'monitor.jsonl'
    line = json.dumps(dict(envelope(), channel='pactor-20', band_m=20, dial_hz=14120000))
    path.write_text(line)
    feed = MonitorLog(path)
    feed.poll(desk.session)
    assert desk.session.heard == []
    path.write_text(line + '\n')
    feed.poll(desk.session)
    feed.poll(desk.session)
    assert len(desk.session.heard) == 1
    path.write_text('x' * 65537)
    feed.offset = 0
    with pytest.raises(ValueError, match='64 KiB'):
        feed.poll(desk.session)


def test_pchat_beacon_lists_the_services_it_offers():
    desk = Desk()
    row = ingest(desk.session, envelope(b'<1|NC3Z|1K|FM15QD|\'>'))
    assert 'services: VMail, email, BBS' in desk.session.listing(row)
    bare = ingest(desk.session, envelope(b'<1|N0CALL|0A|FM15QD|\'>', at=2))
    assert 'services: VMail' in desk.session.listing(bare)
