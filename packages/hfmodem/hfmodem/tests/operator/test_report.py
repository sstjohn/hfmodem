# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A contact goes in one end of `hfmodem report` and comes out of `report open`."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import time
import wave
import zipfile

import numpy as np
import pytest

from hfmodem.contact import chat_channels
from hfmodem.contact.report_talk import ReportTalk
from hfmodem.core.contact_end import ended_badly, in_plain_words
from hfmodem.core.recording import ContactBoundaries, RecordingSession
from hfmodem.core.session_transcript import Said, SessionTranscript, logged
from hfmodem.operator.report import bundle, command, contacts, dialogue, forms, gather, known, machine, privacy, replay
from hfmodem.shrike import rxfront
from hfmodem.tests import hermetic

FIXTURES = Path(__file__).parents[1]
RATE = 48000
STARTED = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
SECRET = 'correct-horse-battery'
MESSAGE = 'Meet me by the old lighthouse'


@pytest.fixture(autouse=True)
def quiet_machine(monkeypatch):
    monkeypatch.setattr(machine, 'sound_cards', lambda: [{'name': 'Test Card'}])
    monkeypatch.setattr(machine, '_said', lambda *command, **options: '')


def tone(seconds):
    return (.25 * np.sin(2 * np.pi * 1000 * np.arange(round(seconds * RATE)) / RATE)).astype(np.float32)


def record(root, name, *, reason='peer silent', seconds=4, protocol='vara', peer='K1ABC', crash=False, audio=None):
    """One contact the recorder kept, in the folder an arm leaves, with its log and events."""
    run = root / 'captures' / name
    session = RecordingSession('everything', run, source='test', report=lambda text: None)
    rx = session.stream('rx', rate=RATE, clock='card', queue_s=60)
    tx = session.stream('submitted-tx', rate=RATE, clock='card', queue_s=60)
    pcm = tone(seconds) if audio is None else audio
    third = len(pcm) // 3

    def push(first, last):
        for lane in (rx, tx):
            for at in range(first, last, 4800):
                lane.push(at, pcm[at:min(at + 4800, last)])
    boundaries = ContactBoundaries(session, run=name)
    key = (name, protocol, 'endpoint', 'N0CALL', 'link', 1)
    push(0, third)
    boundaries.established(key, peer, {'card': third})
    push(third, 2 * third)
    if not crash:
        boundaries.ended(key, {'card': 2 * third}, reason)
    push(2 * third, len(pcm))
    session.close()
    for path in run.rglob('*.json'):
        kept = json.loads(path.read_text())
        if 'started_utc' in kept:
            kept['started_utc'] = STARTED.isoformat()
            path.write_text(json.dumps(kept))
    index = json.loads((run / 'recording.json').read_text())
    if crash:
        for row in index['contacts'].values():
            row.pop('end_positions', None)
            row.pop('reason', None)
            row['state'] = 'ongoing'
        (run / 'recording.json').write_text(json.dumps(index))
    arm = root / 'arms' / name
    arm.mkdir(parents=True)
    at = (STARTED + timedelta(seconds=2)).isoformat()
    (arm / 'arm.log').write_text(
        f'arm {name}\npassword={SECRET}\n[transcript {at}]\nPTT ON\n'
        f'[traffic] RX payload 29B hex=4d65657420 bytes={MESSAGE.encode()!r}\n'
        f'mail: peer said: ;PQ: 12345678\nto someone@example.org\n', encoding='utf-8')
    (arm / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in (
        dict(kind='rx', utc=at, text=MESSAGE), dict(kind='error', utc=at, text='no answer'))), encoding='utf-8')
    (arm / 'provenance.json').write_text(json.dumps(dict(
        arm=name, protocol=protocol, call=peer, centre_hz=7102500, started_utc=STARTED.isoformat(),
        capture_root=str(run), returncode=None if crash else 0, git={'head': 'a' * 40},
        adjustments={'speed_up': 'auto', 'password': SECRET}, env={'HFMODEM_RIG': 'testrig'})), encoding='utf-8')
    return run


def report(root, tmp_path, *answers, number=None):
    said = []
    talk = dialogue.Dialogue(said.append, root=root, number=number, output=tmp_path / 'report.zip')
    assert talk.start()
    try:
        for answer in answers:
            if not talk.answer(answer):
                break
    finally:
        talk.close()
    return talk, said


def contents(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_the_newest_failed_contact_is_offered_and_packed(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed')
    record(root, 'fine', reason='disconnect', peer='W2XYZ')
    talk, said = report(root, tmp_path, 'I expected an answer', '')
    assert talk.contact.station == 'K1ABC' and talk.contact.freq_hz == 7102500
    assert any('K1ABC' in line and '7102.5 kHz' in line and 'the other station went silent' in line for line in said)
    assert any(dialogue.ISSUES in line for line in said) and any('Nothing has been uploaded' in line for line in said)
    parts = contents(talk.saved)
    kind = 'flac' if gather.wav._flac_exe() else 'wav'
    assert set(parts) == {'manifest.json', 'report.txt', 'contact.json', 'settings.json', 'computer.json',
                          'timing.json', 'log.txt', 'events.jsonl', f'audio/received.{kind}', f'audio/sent.{kind}'}
    manifest, timing = json.loads(parts['manifest.json']), json.loads(parts['timing.json'])
    assert manifest['said'] == 'I expected an answer' and manifest['station'] == 'K1ABC'
    assert timing['audio']['received']['contact_starts_at'] == 64000
    assert timing['audio']['received']['contact_ends_at'] == 128000
    assert timing['audio']['received']['samples'] == 192000


def test_nothing_private_is_packed_unless_asked(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed')
    talk, _ = report(root, tmp_path, 'x', '')
    text = b''.join(data for name, data in contents(talk.saved).items() if not name.startswith('audio')).decode()
    for private in (SECRET, MESSAGE, 'someone@example.org', '12345678', '4d65657420', str(Path.home())):
        assert private not in text
    assert 'PTT ON' in text and '"text": "<text, 9 characters>"' in text

    talk.saved.unlink()
    talk, _ = report(root, tmp_path, 'x', 'text', '')
    text = b''.join(data for name, data in contents(talk.saved).items() if not name.startswith('audio')).decode()
    assert MESSAGE in text and 'someone@example.org' in text
    assert SECRET not in text and '12345678' not in text


def test_an_item_can_be_left_out_and_nothing_is_written_on_cancel(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed')
    talk, said = report(root, tmp_path, 'x', 'cancel')
    assert talk.saved is None and not (tmp_path / 'report.zip').exists() and said[-1] == 'Nothing was saved.'
    talk, _ = report(root, tmp_path, 'x', '1', '')
    parts = contents(talk.saved)
    assert not any(name.startswith('audio/received') for name in parts)
    assert json.loads(parts['manifest.json'])['left_out'] == [gather.TITLES['audio/received']]


def test_a_contact_the_program_did_not_survive_is_reported(tmp_path):
    root = tmp_path / 'data'
    record(root, 'crashed', crash=True)
    talk, said = report(root, tmp_path, 'it crashed', '')
    assert talk.contact.failed and any('the program stopped during the contact' in line for line in said)
    timing = json.loads(contents(talk.saved)['timing.json'])['audio']['received']
    assert timing['contact_ends_at'] is None and timing['samples'] == 192000


def test_a_call_that_was_never_recorded_says_so(tmp_path):
    arm = tmp_path / 'data/arms/unanswered'
    arm.mkdir(parents=True)
    (arm / 'provenance.json').write_text(json.dumps(dict(
        arm='ardop-1', call='K1ABC', dial_hz=7101000, started_utc=STARTED.isoformat(),
        ended_utc=(STARTED + timedelta(seconds=30)).isoformat(), returncode=1,
        verdict=dict(reached=['keyed'], line='no answer'))))
    talk, said = report(tmp_path / 'data', tmp_path, 'x', '')
    assert (talk.contact.mode, talk.contact.ending) == ('ardop', 'no answer')
    assert any(line.strip() == 'Recording of what your radio heard: not recorded' for line in said)
    assert any('none was kept' in line for line in said)


@pytest.mark.parametrize('reason, bad', [
    ('disconnect', False), ('link closed', False), ('host abort', False), ('peer silent', True),
    ('process exit: interpreter exit', True), ('max retries (3)', True), (None, True)])
def test_endings(reason, bad):
    assert ended_badly(reason) is bad
    assert in_plain_words(reason)


def others(path):
    """Everything in a report but its audio."""
    return b''.join(data for name, data in contents(path).items() if not name.startswith('audio')).decode()


def test_an_event_or_log_line_nobody_listed_gives_only_its_length():
    assert privacy.event(dict(kind='gossip', utc=STARTED.isoformat(), text=MESSAGE, level=3)) == dict(
        utc=STARTED.isoformat(), kind='<text, 6 characters>', left_out='<2 fields>')
    assert privacy.event(dict(kind='slot', slot=3, state='busy', mood=MESSAGE, station=MESSAGE)) == dict(
        kind='slot', slot=3, state='busy', station='<text, 29 characters>', left_out='<1 field>')
    assert MESSAGE not in json.dumps(privacy.event({'kind': MESSAGE, MESSAGE: 1}))
    assert privacy.line(f'gossip: {MESSAGE}') == '<line, 37 characters>'
    assert privacy.facts({'speed_up': 'auto', 'mood': MESSAGE, 'level': MESSAGE}) == {
        'speed_up': 'auto', 'level': '<text, 29 characters>', 'not listed': 1}


def example(source, pick):
    """A line of the form `source`, its varying parts chosen by `pick`."""
    parts = {'n': '7', 'big': '42', 'sample': '1889152', 'ratio': '0.31', 'factor': '1.9', 's': '14.25', 'moment': '14.250',
             'ms': '-41.3', 'hz': '+9.38', 'dial': '7102500', 'db': '-7.8', 'percent': '0.5', 'watts': '40', 'baud': '100', 'level': '8',
             'bytes': '36', 'call': 'K1ABC', 'utc': '2026-12-01T12:00:02+00:00', 'word': 'X27', 'hex': '0x52D56', 'octet': '0x43', 'bits': '01' * 10,
             'bool': 'True', 'state': 'ISS_DATA', 'mode': 'PACTOR-3', 'link': 'CONNECTED', 'cs': 'CS1', 'sl': 'SL2', 'role': 'iss',
             'who': 'gate', 'reason': 'CRC', 'phase': 'their turn', 'stage': 'exchange', 'form': 'long', 'fragment': 'lead-5, tail',
             'ardop': 'ConReq2000M', 'vara': 'session-turn-release', 'quote': 'b"QUOTED"', 'octets': '4d6565', 'label': 'connect->K1ABC',
             'facts': 'level=3 reason=our key; read_window=33.7ms', 'reader': 'read_window',
             'calls': 'callbacks(sample,frames,wall_ms,adc_ms)=[(4060416, 128, 0.0, 0.0), (4060544, 128, 0.009, 2.667)]'}
    while found := re.search(r'\{([^{}]*)\}', source):
        source = source[:found.start()] + pick(found[1].split('|')) + source[found.end():]
    return re.sub('<([a-z]+)>', lambda name: parts.get(name[1], name[0]), source)


def test_no_listed_line_takes_a_word_more():
    chance = random.Random(12)
    phrases = ['the gate is 4417', '4417', 'Sally', '608 555 1234', 'K1ABC says', '=', "b'x", '0x4417', 'at home']
    tried = 0
    for source in forms.LINES:
        for pick in (lambda found: found[0], lambda found: found[-1], chance.choice, chance.choice):
            good = example(source, pick)
            kept = privacy.line(good)
            assert not kept.startswith('<line') and 'QUOTED' not in kept and '4d6565' not in kept, good
            if good.startswith('[transcript') or not good:
                continue
            words = good.split(' ')
            for phrase in phrases:
                for bad in (f'{phrase} {good}', f'{good} {phrase}', good + phrase,
                            ' '.join([*words[:(at := chance.randrange(len(words)))], phrase, *words[at:]])):
                    # Digits after a line's own hexadecimal are taken for more of it, and given by length too.
                    assert (privacy.line(bad) == f'<line, {len(bad)} characters>'
                            or bad.endswith('4d65654417') and '4417' not in privacy.line(bad)), bad
                    tried += 1
    assert tried > 5000


def test_random_lines_give_only_their_length():
    chance = random.Random(3)
    starts = [re.split('[<{]', source)[0] for source in forms.LINES] + ['K1ABC: ', '       ', '[p4 link] ', '... x5: ']
    letters = 'abcdefghij KLMNOP 0123456789 =:;,.-()[]<>\'"\\\r\t\x1b\x85\u2028\u202e/@#|{}'
    for _ in range(4000):
        text = chance.choice(starts) + 'zq' + ''.join(chance.choices(letters, k=chance.randrange(60)))
        assert re.fullmatch(r'<line, \d+ characters>', privacy.line(text)), text
    for text in ('       BUSY ON: the gate is 4417, open it at 9', 'no answer to our call at 608 555 1234',
                 '[my secret note left out]', '[zed@example.org +00:00]', '[transcript zed]',
                 '[p4 cycle] after decision reason=CRC at my house', '[p4 cycle] after decision mood=4417',
                 '[p4 cycle] after decision seq=6085551234', 'dial 6085551234 verified', 'HOLD 4417441 RX (quiet)',
                 'connecting A1ILL -> K1ABC ...', '  File "/x/hfmodem/cli.py", line 3, in sally', 'SallyError: x'):
        assert privacy.line(text) == f'<line, {len(text)} characters>'
    assert privacy.line('HOLD 4 RX (quiet)') == 'HOLD 4 RX (quiet)'


def test_the_receivers_own_account_of_an_unread_window_is_kept():
    rng = np.random.default_rng(12)
    window = rng.normal(0, 0.01, rxfront.FS)
    windows = [window]
    for length_ms in (40, 120):
        t = np.arange(rxfront.FS * length_ms // 1000) / rxfront.FS
        windows.append(window.copy())
        windows[-1][rxfront.FS // 3:][:len(t)] += 0.2 * (np.sin(2 * np.pi * 1400 * t) + np.sin(2 * np.pi * 1600 * t))
    said = [f'    RX (nothing decoded) -- {rxfront.cs_evidence(seg)}' for seg in windows]
    assert said[0].endswith('nothing at the FSK tones above the band noise')
    assert said[1].endswith("energy at the FSK tones, not a control signal's length")
    assert said[2].endswith(' ms, 1 burst(s) of control-signal length -- CLOSE, keep this capture')
    older = said[1] + '; not attributed (a burst we could not read and interference read alike here)'
    for text in (*said, older):
        assert privacy.line(text) == text


@pytest.mark.parametrize('zero', ['\uff10', '\u0660', '\u0966'])
def test_only_ascii_digits_are_numbers(zero):
    other = str.maketrans('0123456789', ''.join(chr(ord(zero) + n) for n in range(10)))
    for text in ('HOLD 4 RX (quiet)', '[p4 cycle] after decision feed=3.5ms', 'connecting K1ABC -> W2XYZ ...',
                 '[transcript 2026-12-01T12:00:02+00:00]', '... x5: PTT ON'):
        assert privacy.line(text) == text
        assert privacy.line(text.translate(other)) == f'<line, {len(text)} characters>'
    assert privacy.value('4417'.translate(other), 'number') == privacy.value('EN53'.translate(other), 'locator') == (
        '<text, 4 characters>')
    for text in ('4417', 'PKTUSB 4000'):
        assert privacy.facts({'mode': text}) == {'mode': text}
        assert privacy.facts({'mode': text.translate(other)}) == {'mode': f'<text, {len(text)} characters>'}
    assert not forms.host('BUFFER 12'.translate(other))
    assert privacy.device('COM3'.translate(other)) == 'other device'


def test_what_a_line_quotes_is_given_by_its_length():
    assert privacy.line("[p4 link] Keyed long status=0x42 payload=b'Meet me' at 12.5 state=ISS_DATA") == (
        "[p4 link] Keyed long status=0x42 payload=<text, 10 characters> at 12.5 state=ISS_DATA")
    assert privacy.line('12.50 \u2190 long c0 0x40 CRC ok "he said "call me at 42" ok" (repeat \u00d72)') == (
        '12.50 \u2190 long c0 0x40 CRC ok <text, 28 characters> (repeat \u00d72)')
    assert privacy.line('  File "/x/y/hfmodem/operator/report/privacy.py", line 3, in line') == (
        '  File "hfmodem/operator/report/privacy.py", line 3, in line')


@pytest.mark.parametrize('name, listed', [
    ('USB AUDIO  CODEC', 'USB AUDIO  CODEC'), ('Microphone (2- USB Audio CODEC)', 'USB AUDIO  CODEC'),
    ('/dev/cu.usbserial-A50285BI', 'USB serial adapter'), ('COM3', 'serial port'),
    ('/dev/serial/by-id/usb-FTDI_FT232R_A50285BI-if00-port0', 'USB serial adapter'),
    ("Sally's AirPods", 'other device'), ('USB AUDIO  CODEC of Sally', 'other device')])
def test_only_known_devices_are_named(name, listed):
    assert privacy.device(name) == listed


@pytest.mark.parametrize('call, good', [('K1ABC', True), ('VE3KPG-7', True), ('2E0ABC/P', True), ('LA2T', True), ('GB13COL', True),
                                        ('MYPASSWORD', False), ('HUNTER2', False), ('A1ILL', False), ('K1ABC SALLY', False)])
def test_a_callsign_has_a_callsigns_form(call, good):
    assert forms.call(call) is good


def test_names_that_point_at_one_person_are_cut():
    assert privacy.event(dict(kind='heard', call='K1ABC', grid='EN53ab12'))['grid'] == 'EN53'
    full = privacy.Secrets([SECRET])
    assert full.line(f'open {Path.home()}/x /dev/cu.usbserial-A50285BI {SECRET}') == (
        'open ~/x /dev/cu.usbserial-<number> <secret removed>')
    assert 'two words' not in full.line('Password: two words')
    assert '99887766' not in full.line(r"b'\r;PQ: 99887766\r'")


def test_a_word_in_a_callsigns_place_is_not_named(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed', peer='MYPASSWORD')
    talk, _ = report(root, tmp_path, 'x', '')
    assert 'MYPASSWORD' not in others(talk.saved) and 'MYPASSWORD' not in talk.saved.name


def test_somebody_elses_words_stay_on_one_quoted_line():
    raw = 'Hi\nBUSY ON: the gate is 4417\r\n[transcript x]\rno\x85answer\u2028to'
    words = Said('K1ABC: ', raw, ' (end)')
    assert str(words).splitlines()[1] == '       BUSY ON: the gate is 4417'
    assert logged(words) == ('K1ABC: "Hi\\nBUSY ON: the gate is 4417\\r\\n[transcript x]\\rno\\x85answer\\u2028to" (end)')
    assert len(logged('two\nlines').splitlines()) == 1

    screen, saved = io.StringIO(), io.StringIO()
    with redirect_stdout(screen), SessionTranscript(saved).console('x'):
        sys.stdout.show(words)
    assert '\n       BUSY ON: the gate is 4417\n' in screen.getvalue()
    assert saved.getvalue().splitlines()[1:] == [logged(words)]


def test_overheard_and_earlier_traffic_stays_out(tmp_path):
    root = tmp_path / 'data'
    record(root, 'chat')
    arm = root / 'arms/chat'
    before, during = ((STARTED + timedelta(seconds=s)).isoformat() for s in (-3000, 2))
    (arm / 'arm.log').write_text(f'''K7OLD: EARLIER-A
[transcript {before}]
HOLD 77 RX (quiet)
K7OLD: EARLIER-B
[transcript {during}]
HOLD 78 RX (quiet)
slot 3 W9THR: OVERHEARD
mail: received ABCDEF123456: 'SUBJECT'
Attachment: ATTACHED.pdf
locator EN53ab12
''', encoding='utf-8')
    (arm / 'events.jsonl').write_text(json.dumps(dict(
        kind='slot', utc=during, slot=3, qso='message', station='W9THR', text='OVERHEARD')) + '\n')
    talk, _ = report(root, tmp_path, 'x', '')
    text = others(talk.saved)
    for private in ('EARLIER', 'OVERHEARD', 'SUBJECT', 'ATTACHED', 'EN53', 'HOLD 77'):
        assert private not in text
    assert 'HOLD 78 RX (quiet)' in text and 'W9THR' in text


def test_a_recording_that_is_gone_is_named_without_its_folder(tmp_path):
    root = tmp_path / 'data'
    run = record(root, 'failed')
    for path in [*run.rglob('*.wav'), *run.rglob('*.flac')]:
        path.unlink()
    talk, _ = report(root, tmp_path, 'x', '')
    text = others(talk.saved)
    assert str(tmp_path) not in text and str(Path.home()) not in text
    assert 'Recording of what your radio heard: ' in text


def test_the_operator_is_warned_about_the_recording_and_the_public_page(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed')
    _, said = report(root, tmp_path, 'x', '')
    contents_shown = said[:next(n for n, line in enumerate(said) if line.startswith('Saved:'))]
    assert 'A recording holds everything that was sent on the air, message texts included.' in contents_shown
    assert 'That page is public: anybody can read what you attach.' in said


def test_a_report_too_large_to_attach_has_a_smaller_one(tmp_path, monkeypatch):
    root = tmp_path / 'data'
    record(root, 'failed')
    monkeypatch.setattr(dialogue, 'ATTACHMENT', 1000)
    talk, said = report(root, tmp_path, 'x', '')
    assert any(line.startswith('A smaller report') and ' KB' in line for line in said)
    assert said[-1].endswith(dialogue.LARGE_REPORTS) and talk.offered is None

    written = dialogue.Dialogue._write

    def roomy(self, found, target, small):
        path = written(self, found, target, small)
        monkeypatch.setattr(dialogue, 'ATTACHMENT', path.stat().st_size - (not small))
        return path
    monkeypatch.setattr(dialogue.Dialogue, '_write', roomy)
    talk, _ = report(root, tmp_path, 'x', '', '')
    assert talk.saved.name == 'report-small.zip'
    parts = contents(talk.saved)
    assert not any(name.startswith('audio/sent') for name in parts)
    received = json.loads(parts['timing.json'])['audio']['received']
    assert (received['samples'], received['contact_starts_at'], received['contact_ends_at']) == (64000, 0, 64000)


# -- the receiving end ---------------------------------------------------------------


@pytest.fixture
def packed(tmp_path):
    folder = tmp_path / 'parts'
    folder.mkdir()
    (folder / 'report.txt').write_text('hello\n')
    (folder / 'contact.json').write_text('{}\n')
    return bundle.write(tmp_path / 'good.zip', folder, ['report.txt', 'contact.json'], dict(mode='vara'))


def rewrite(source, target, change):
    parts = contents(source)
    change(parts)
    with zipfile.ZipFile(target, 'w') as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    return target


def test_a_good_report_unpacks(packed, tmp_path):
    assert bundle.unpack(packed, tmp_path / 'out')[0]['mode'] == 'vara'
    assert (tmp_path / 'out/report.txt').read_text() == 'hello\n'


@pytest.mark.parametrize('name', ['../escape.txt', '/tmp/escape.txt', 'C:\\escape.txt', 'audio/../../escape.txt',
                                  '..\\escape.txt', 'log.txt/x', 'run.py', 'REPORT.TXT', 'audio/other.flac'])
def test_a_hostile_name_is_refused_and_nothing_is_written(packed, tmp_path, name):
    bad = rewrite(packed, tmp_path / 'bad.zip', lambda parts: parts.update({name: b'x'}))
    before = {path for path in tmp_path.rglob('*')}
    with pytest.raises(bundle.BadReport):
        bundle.unpack(bad, tmp_path / 'out')
    assert {path for path in tmp_path.rglob('*')} == before


def edit(**changes):
    def change(parts):
        parts['manifest.json'] = json.dumps(json.loads(parts['manifest.json']) | changes).encode()
    return change


@pytest.mark.parametrize('change', [
    lambda parts: parts.update({'report.txt': b'altered\n'}),
    lambda parts: parts.pop('contact.json'),
    lambda parts: parts.pop('manifest.json'),
    lambda parts: parts.update({'manifest.json': b'[' * 100000}),
    lambda parts: parts.update({'manifest.json': b'[]'}),
    lambda parts: parts.update({'log.txt': b'unlisted'}),
    edit(version=2), edit(format='else'), edit(parts=None), edit(parts=[1]), edit(parts=[{'name': ['x']}] * 2)])
def test_a_damaged_report_is_refused_and_leaves_nothing(packed, tmp_path, change):
    bad = rewrite(packed, tmp_path / 'bad.zip', change)
    with pytest.raises(bundle.BadReport):
        bundle.unpack(bad, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_a_truncated_file_is_refused(packed, tmp_path):
    (tmp_path / 'cut.zip').write_bytes(packed.read_bytes()[:-40])
    with pytest.raises(bundle.BadReport):
        bundle.unpack(tmp_path / 'cut.zip', tmp_path / 'out')


def test_an_oversize_part_stops_at_its_limit(tmp_path, monkeypatch):
    folder = tmp_path / 'parts'
    folder.mkdir()
    (folder / 'log.txt').write_bytes(bytes(3 << 20))
    big = bundle.write(tmp_path / 'big.zip', folder, ['log.txt'], {})
    monkeypatch.setitem(bundle.PARTS, 'log.txt', 1 << 20)
    with pytest.raises(bundle.BadReport, match='more than'):
        bundle.unpack(big, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def wav_header(rate, samples):
    return struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', 36 + 2 * samples, b'WAVE', b'fmt ', 16, 1, 1, rate, 2 * rate, 2, 16,
                       b'data', 2 * samples)


def flac_header(rate, samples):
    return b'fLaC\x80\0\0\x22' + bytes(10) + (rate << 44 | 15 << 36 | samples).to_bytes(8, 'big') + bytes(16)


@pytest.mark.parametrize('name, data, why', [
    ('received.wav', b'RIFF' + struct.pack('<I', 4) + b'junk', 'not a WAV'),
    ('received.wav', wav_header(8000, 7201 * 8000), 'longer than two hours'),
    ('received.wav', wav_header(48000, 7201 * 48000), 'longer than two hours'),
    ('received.wav', wav_header(8000, 7199 * 8000), 'cut short'),
    ('received.flac', b'fLaC' + bytes(60), 'one 16-bit channel'),
    ('received.flac', b'@/etc/passwd', 'not a FLAC'),
    ('received.flac', flac_header(8000, 7201 * 8000), 'longer than two hours')])
def test_bad_audio_is_refused_and_leaves_nothing(tmp_path, name, data, why):
    folder = tmp_path / 'parts/audio'
    folder.mkdir(parents=True)
    (folder / name).write_bytes(data)
    bad = bundle.write(tmp_path / 'bad.zip', tmp_path / 'parts', [f'audio/{name}'], {})
    before = set(tmp_path.rglob('*'))
    with pytest.raises(bundle.BadReport, match=why):
        bundle.unpack(bad, tmp_path / 'out')
    assert set(tmp_path.rglob('*')) == before


@pytest.mark.skipif(not gather.wav._flac_exe(), reason='needs flac')
def test_a_flac_whose_header_hides_its_length_is_refused_while_decoding(tmp_path, monkeypatch):
    folder = tmp_path / 'parts/audio'
    folder.mkdir(parents=True)
    with wave.open(str(folder / 'received.wav'), 'wb') as out:
        out.setparams((1, 2, 8000, 0, 'NONE', ''))
        out.writeframes(bytes(2 * 8000 * 5))
    gather.wav._flac('-o', folder / 'received.flac', folder / 'received.wav')
    data = bytearray((folder / 'received.flac').read_bytes())
    data[21:26] = bytes([data[21] & 0xf0, 0, 0, 0, 0])
    (folder / 'received.flac').write_bytes(data)
    long = bundle.write(tmp_path / 'long.zip', tmp_path / 'parts', ['audio/received.flac'], {})
    monkeypatch.setattr(bundle, 'LONGEST_S', 4)
    with pytest.raises(bundle.BadReport, match='longer than'):
        bundle.unpack(long, tmp_path / 'out')
    assert not list(tmp_path.glob('*out*'))


@pytest.mark.parametrize('method', [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_corrupt_archive_gets_one_plain_sentence(tmp_path, capsys, method):
    target = tmp_path / 'bad.zip'
    with zipfile.ZipFile(target, 'w', method) as archive:
        archive.writestr('manifest.json', json.dumps({'text': os.urandom(3000).hex()}))
    data = bytearray(target.read_bytes())
    data[60:400] = b'\xff' * 340
    target.write_bytes(data)
    assert command._open([str(target)]) == 1
    assert capsys.readouterr().err == f'This report cannot be opened: {bundle.DAMAGED}\n'


def test_the_command_gives_way_to_the_modem(monkeypatch):
    given = []
    monkeypatch.setattr(command, 'lower_priority', lambda: given.append(True))
    monkeypatch.setattr(command, '_pack', lambda argv: 0)
    assert command.main([]) == 0 and given


@pytest.mark.skipif(os.name == 'nt', reason='a POSIX priority')
def test_the_priority_is_the_lowest():
    run = subprocess.run([sys.executable, '-c', 'import os; from hfmodem.operator.report import command; '
                          'command.lower_priority(); print(os.getpriority(os.PRIO_PROCESS, 0))'], capture_output=True, text=True, timeout=30)
    assert run.stdout.strip() == str(max(19, os.getpriority(os.PRIO_PROCESS, 0))), run.stderr


def test_a_strangers_text_cannot_drive_the_terminal():
    assert '\x1b' not in replay.plain('\x1b]0;x\x07 ok') and '\u202e' not in replay.plain('\u202etxt')


def test_a_real_recording_replays_beside_the_log(tmp_path, capsys):
    with wave.open(str(FIXTURES / 'shrike/fixtures/slot-deadline-0910/e07-ws8eoc-entry.wav')) as source:
        assert source.getframerate() == RATE
        pcm = np.frombuffer(source.readframes(source.getnframes()), '<i2').astype(np.float32) / 32768
    hermetic.guard.admit(['git'], os.environ)
    root = tmp_path / 'data'
    record(root, 'pactor', protocol='pactor', audio=pcm[:12 * RATE])
    talk, _ = report(root, tmp_path, 'x', '')
    assert replay.open_report(talk.saved, tmp_path / 'open') == 0
    lines = (tmp_path / 'open/timeline.txt').read_text(encoding='utf-8').splitlines()
    assert any('PACTOR-3 HEADER confirmed' in line for line in lines)
    assert any(line.endswith('| PTT ON') for line in lines)
    said = capsys.readouterr().out
    assert 'PACTOR-3 HEADER confirmed' in said and 'contact from sample 192000 to 384000' in said


def test_the_chat_talks_to_a_process_of_its_own(tmp_path):
    root = tmp_path / 'data'
    record(root, 'failed')
    said = []
    talk = ReportTalk(said.append, command=['-c', 'print("ready", flush=True); print("got", input(), flush=True)'])

    def until(text):
        deadline = time.monotonic() + 20
        while text not in said:
            assert time.monotonic() < deadline, said
            talk.tick()
            time.sleep(.01)
    talk.line('')
    until('ready')
    talk.line('my answer')
    until('got my answer')


def test_the_command_reports_without_a_terminal(tmp_path):
    for tool in ('git', 'system_profiler', 'chronyc'):
        hermetic.guard.admit([tool], os.environ)
    record(tmp_path / 'data', 'failed')
    environment = {**os.environ, 'HFMODEM_DATA_DIR': str(tmp_path / 'data'),
                   'HFMODEM_STATION': str(tmp_path / 'none.toml')}
    run = subprocess.run([sys.executable, '-m', 'hfmodem', 'report', '--yes', '--what', 'it failed', '--drop', '2',
                          '--output', str(tmp_path / 'r.zip')], env=environment, capture_output=True, text=True,
                         encoding='utf-8', timeout=60)
    assert run.returncode == 0, run.stderr
    manifest = json.loads(contents(tmp_path / 'r.zip')['manifest.json'])
    assert manifest['said'] == 'it failed' and manifest['left_out'] == [gather.TITLES['audio/sent']]


def test_a_station_names_the_command_when_a_contact_ends_badly(tmp_path, capsys):
    from hfmodem.station.capture import StationCapture
    capture = StationCapture.__new__(StationCapture)

    class Log:
        records = {}

        def publish(self, selected):
            self.records[selected['id']] = selected
    capture.contact_log = Log()
    capture._publish({'id': 'a', 'reason': 'disconnect'})
    assert capsys.readouterr().out == ''
    capture._publish({'id': 'b', 'reason': 'peer silent'})
    capture._publish({'id': 'b', 'reason': 'peer silent'})
    assert capsys.readouterr().out.count('hfmodem report') == 1


def test_a_mode_without_connections_can_be_reported(tmp_path):
    root = tmp_path / 'data'
    arm = root / 'arms/rtty-1'
    session = RecordingSession('everything', arm / 'rx', source='test', report=lambda text: None)
    session.stream('rx', rate=RATE, clock='card', queue_s=60).push(0, tone(3))
    session.close()
    (arm / 'provenance.json').write_text(json.dumps(dict(
        arm='rtty-1', started_utc=STARTED.isoformat(), ended_utc=(STARTED + timedelta(seconds=3)).isoformat(),
        returncode=1)))
    talk, _ = report(root, tmp_path, 'x', '')
    assert (talk.contact.mode_name, talk.contact.ending) == ('RTTY', 'the program ended with an error')
    assert json.loads(contents(talk.saved)['timing.json'])['audio']['received']['samples'] == 3 * RATE


def test_a_report_names_every_mode_a_chat_runs():
    assert {mode: one.name for mode, one in chat_channels.MODES.items()}.items() <= contacts.MODES.items()
    assert {*chat_channels.MODES, *(profile for profile in chat_channels.PROFILES.values())} <= {*known._MODE}


def test_acknowledgement_counts_survive_the_report():
    for line in ('[ack] peer ack=444 bytes', 'mail received: 1222 1024 of 2048 bytes',
                 'rx DATA acknowledged ack=300/256 bytes', 'delivered 200 payload bytes to the host over=3',
                 '[p4 link] word X27 confirmed at 12.660 full match=0.990 coherence=0.990 cfo=+1.00Hz ack=112'):
        assert privacy.line(line) == line
        assert privacy.line(line + ' private').startswith('<line, ')
