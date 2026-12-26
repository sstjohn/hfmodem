# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
import queue
import threading
from types import CellType, CodeType, FunctionType, SimpleNamespace

import pytest


def nested_writer(function, name, *, defaults=(), **bindings):
    # Bind the writer without starting its station or opening devices.
    code, = (code for code in function.__code__.co_consts
             if isinstance(code, CodeType) and code.co_name == name)
    return FunctionType(code, function.__globals__, argdefs=defaults, closure=tuple(
        CellType(bindings[key]) for key in code.co_freevars))


def test_runtime_event_keeps_record_utc_and_event_kind(tmp_path):
    from hfmodem.contact.runtime import Session
    session = SimpleNamespace(directory=tmp_path, sink_lock=threading.Lock())
    record = dict(utc='2026-12-18T07:22:02Z', kind='caller', text='mail')
    result = Session.event(session, 'vmail_notice', **record)
    assert (tmp_path / 'events.jsonl').read_text().splitlines() == [json.dumps(result)]
    assert result == {**record, 'kind': 'vmail_notice'}


def test_station_event_keeps_record_utc_and_event_kind(tmp_path):
    from hfmodem.station.chat import Attachment
    events = tmp_path / 'events.jsonl'
    record = dict(utc='2026-12-18T07:22:02Z', kind='caller')
    with events.open('w', encoding='utf-8') as stream:
        Attachment._emit(SimpleNamespace(_stream=stream, capture=None), 'vmail_notice', **record)
    assert [json.loads(line) for line in events.read_text().splitlines()] == [
        {**record, 'kind': 'vmail_notice'}]


@pytest.mark.parametrize('frontend', ['agwpe', 'link', 'sis', 'abort'])
def test_bbs_observer_accepts_record_keys(frontend):
    from hfmodem.bbs.frontends.agwpe import AgwpeEntrance
    from hfmodem.bbs.frontends.link import LinkEntrance
    from hfmodem.bbs.frontends.sis import SisEntrance
    rows = []
    owner = SimpleNamespace(observe=rows.append)
    parent = {'agwpe': AgwpeEntrance._serve, 'link': LinkEntrance._serve,
              'sis': SisEntrance._serve, 'abort': LinkEntrance._run}[frontend]
    writer = nested_writer(parent, '<lambda>' if frontend == 'abort' else 'note',
                           self=owner, epoch=12)
    record = dict(utc='2026-12-18T07:22:02Z', kind='caller', epoch=34, t=56)
    writer('notice', **record)
    assert rows == [{**record, 'kind': 'notice'}]


def test_diagnostic_publish_accepts_record_kind():
    from hfmodem.station.diagnostics import Diagnostics
    records = queue.Queue()
    records.put(dict(kind='caller', utc='2026-12-18T07:22:02Z'))
    rows = []
    Diagnostics().drain(arbiter=SimpleNamespace(records=records),
                        publish=lambda topic, row: rows.append((topic, row)))
    assert rows == [('tx', dict(kind='arbiter', authority=None, utc='2026-12-18T07:22:02Z'))]
