# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Publication omits unknown outcomes while retaining builder diagnostics."""
import copy
import gzip
import json
import re
from unittest.mock import patch

import build
import logbook_catalogue as catalogue
import logbook_pages as pages
import recorded_exchange as exchange


def test_public_outcomes_follow_facts_instead_of_editorial_labels():
    entry = dict(mode='PACTOR-3', activity='Winlink mail',
                 label='decoded · mail delivered · link closed', outcome={})
    assert catalogue.public_outcome(entry) == ''
    entry['outcome'] = dict(sent=1, received=0, delivered=0, close=False, partial=True)
    assert catalogue.public_outcome(entry) == '1 sent'
    entry['outcome'].update(received=2, delivered=1, close=True)
    assert catalogue.public_outcome(entry) == '1 sent · 2 received · destination receipt confirmed · link closed'
    chat = copy.deepcopy(next(e for e in catalogue.load()['entries'] if e['activity']=='VARA chat'))
    chat['chat_exchange']['tx'] = []
    chat['outcome'].update(close=False, sent=0, received=0, delivered=0)
    assert catalogue.public_outcome(chat) == 'VARA chat · text received'
    chat['outcome']['received'] = 1
    assert catalogue.public_outcome(chat) == 'VARA chat · text received · 1 message received'
    chat['chat_exchange']['rx'] = []
    assert catalogue.public_outcome(chat) == '1 message received'
    chat['outcome']['received'] = 0
    assert catalogue.public_outcome(chat) == ''


def test_published_logbook_omits_diagnostics_and_report_keeps_every_gap(tmp_path):
    with patch.dict('os.environ', LOGBOOK_AUDIO_BASE='https://audio.ssj.lol/'):
        build.build(tmp_path)
        rows = json.loads((tmp_path/'logbook.json').read_text())
        report = json.loads((tmp_path/'logbook-build.json').read_text())
        stylesheets = re.findall(r'<link rel="stylesheet" href="([^"]+)"',
                                 (tmp_path/'index.html').read_text())
        assert '/navigation.css' in stylesheets
        startup = ['index.html', 'favicon.svg', 'logbook.json', 'js/accessibility.mjs',
                   'js/logbook/home.mjs', 'js/logbook/sheet.mjs', 'js/logbook/filters.mjs',
                   'js/demo/public-qsos.mjs', 'js/logbook/reviewed.mjs', 'js/secret-desk.mjs',
                   *(href.lstrip('/') for href in stylesheets)]
        assert report['home_compressed_bytes'] == sum(
            len(gzip.compress((tmp_path/path).read_bytes(), mtime=0)) for path in startup)
        diagnostics = {e['id']: e for e in report['entries']}
        entries = {e['id']: e for e in catalogue.load()['entries'] if catalogue.admissible(e)}
        routes = {tmp_path/'index.html', *(tmp_path/'logbook').rglob('*.html'),
                  *(tmp_path/'examples/logbook').rglob('*.html')}
        routes.update(tmp_path/'examples'/e['replay']/'index.html' for e in entries.values() if e.get('replay'))
        for route in routes:
            text = route.read_text().lower()
            for marker in ('gaps', 'rendering gaps', 'unavailable', 'close?', 'text?'):
                assert marker not in text, (route.relative_to(tmp_path), marker)
        for row in rows:
            entry = entries[row['id']]
            manifest = pages.manifest_for(entry)
            assert 'renderGaps' not in row
            assert row['renderState'] in ('', 'decoded')
            assert row['outcome'] == catalogue.public_outcome(entry)
            assert diagnostics[row['id']]['renderGaps'] == exchange.gaps(entry, manifest)
            assert diagnostics[row['id']]['renderState'] == manifest.get('render_state', '')
            assert ' · 0 received' not in row['outcome']
        assert any(e['renderGaps'] for e in diagnostics.values())


def test_absent_audio_and_frame_panels_have_no_placeholder():
    entry = dict(id='no-recording', mode='PACTOR-1', activity='Winlink mail',
                 local='W9SSJ', peer='W1ABC', band='40 m', started_utc='2026-12-06T00:00:00Z',
                 assets=[], label='close unconfirmed', outcome={})
    manifest = exchange.empty_manifest(entry)
    with patch.object(exchange, 'staged', return_value=None):
        text = exchange.render(entry, manifest, replay_base='./')
    assert '<audio ' not in text and 'id="listen"' not in text
    assert 'id="evidence-tables"' not in text
    assert 'id="transcript"' not in text
    assert 'Rendering gaps' not in text and 'not yet published' not in text
    assert exchange.gaps(entry, manifest)
