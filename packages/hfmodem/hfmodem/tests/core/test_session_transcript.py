# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline transcript transport: partial writes, UTF-8 and live contact aliases."""
import io
import os
from datetime import datetime
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from hfmodem.core.contactlog import ContactLog
from hfmodem.core.capture_identity import _absolute
from hfmodem.core.session_transcript import ENVIRONMENT, SessionTranscript, copy_stream


def test_partial_output_and_stderr_are_flushed_before_display(tmp_path, monkeypatch):
    path = tmp_path / 'arm.log'
    monkeypatch.setenv(ENVIRONMENT, 'previous-session')
    shown = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', shown)
    monkeypatch.setattr(sys, 'stderr', shown)
    with path.open('w', encoding='utf-8') as output:
        transcript = SessionTranscript(output)
        with pytest.raises(RuntimeError), transcript.console(path):
            print('partial café', end='')
            assert path.read_text().endswith('partial café')
            print(' — finished')
            sys.stderr.writelines(['warning\n', 'close\n'])
            raise RuntimeError('fake crash')
        assert os.environ[ENVIRONMENT] == 'previous-session'
        assert sys.stdout is shown and sys.stderr is shown
    lines = path.read_text().splitlines()
    assert lines[1::2] == ['partial café — finished', 'warning', 'close']
    for line in lines[::2]:
        assert datetime.fromisoformat(line[len('[transcript '):-1]).utcoffset().total_seconds() == 0
    assert shown.getvalue() == 'partial café — finished\nwarning\nclose\n'


def test_launcher_tee_keeps_terminal_bytes_and_flushes_split_unicode(tmp_path):
    raw = 'connect café — mail\r\nclose\n'.encode()
    boundary = raw.index('—'.encode()) + 1
    chunks = iter([raw[:boundary], raw[boundary:], b''])
    path = tmp_path / 'arm.log'
    class Screen(io.BytesIO):
        def write(self, block):
            assert 'café' in path.read_text()
            return super().write(block)
    screen = Screen()
    class Source:
        def read1(self, count):
            return next(chunks)
    with path.open('w', encoding='utf-8', newline='') as output:
        copy_stream(Source(), output, screen)
    assert screen.getvalue() == raw
    saved = path.read_bytes().decode()
    assert 'connect café — mail\r\n' in saved
    assert saved.count('[transcript ') == 2


def test_split_crlf_stays_intact():
    output = io.StringIO()
    transcript = SessionTranscript(output)
    transcript.write('first\r')
    assert transcript.write('\n') == 1
    transcript.write('\nsecond\n')
    assert output.getvalue().count('[transcript ') == 3
    assert 'first\r\n' in output.getvalue()


@pytest.mark.parametrize('blocked', ['disk', 'screen'])
def test_shell_reader_drains_independently_of_blocked_output(blocked):
    drained, writing, release = (threading.Event() for _ in range(3))
    chunks = iter([b'first\n', b'tail\n', b''])
    class Source:
        def read1(self, count):
            chunk = next(chunks)
            if not chunk:
                drained.set()
            return chunk
    class Held(io.StringIO):
        def write(self, value):
            writing.set()
            assert release.wait(5)
            return super().write(value)
    class HeldScreen(io.BytesIO):
        def write(self, value):
            writing.set()
            assert release.wait(5)
            return super().write(value)
    output = Held() if blocked == 'disk' else io.StringIO()
    screen = HeldScreen() if blocked == 'screen' else io.BytesIO()
    errors = []
    def copy():
        try:
            copy_stream(Source(), output, screen)
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=copy)
    worker.start()
    try:
        assert writing.wait(5)
        assert drained.wait(1), 'transcript I/O backpressured the modem pipe'
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not errors
    assert 'first\n' in output.getvalue() and output.getvalue().endswith('tail\n')
    assert screen.getvalue() == b'first\ntail\n'


def test_closed_terminal_does_not_lose_remaining_transcript():
    class Closed:
        def write(self, block):
            raise BrokenPipeError('terminal closed')
    output = io.StringIO()
    copy_stream(io.BytesIO(b'first\ntail\n'), output, Closed())
    assert 'first\n' in output.getvalue() and output.getvalue().endswith('tail\n')


@pytest.mark.parametrize('closed_at', ['write', 'flush'])
def test_console_keeps_cleanup_after_the_stdout_consumer_exits(tmp_path, monkeypatch, closed_at):
    # PIPEEXIT: Dec8 d48d6960:190 through Dec15 5e2a9cc8:3612 report
    # EPIPE while displaying cleanup after CLAIM CLOSED and PTT-low.
    class Screen(io.StringIO):
        closed_pipe = False

        def write(self, text):
            if self.closed_pipe and closed_at == 'write':
                raise BrokenPipeError(32, 'Broken pipe')
            return super().write(text)

        def flush(self):
            if self.closed_pipe and closed_at == 'flush':
                raise BrokenPipeError(32, 'Broken pipe')

    screen, output = Screen(), io.StringIO()
    monkeypatch.setattr(sys, 'stdout', screen)
    monkeypatch.setattr(sys, 'stderr', screen)
    transcript = SessionTranscript(output)
    with transcript.console(tmp_path / 'arm.log'):
        print('CLAIM CLOSED')
        screen.closed_pipe = True
        print('PTT low', flush=True)
        sys.stdout.flush()
        print('session ended: no connect', file=sys.stderr, flush=True)
    assert output.getvalue().endswith('session ended: no connect\n')
    assert 'CLAIM CLOSED\n' in output.getvalue() and 'PTT low\n' in output.getvalue()


def test_console_still_reports_transcript_storage_failure(tmp_path, monkeypatch):
    class Failed(io.StringIO):
        def flush(self):
            raise OSError(28, 'No space left on device')
    monkeypatch.setattr(sys, 'stdout', io.StringIO())
    with pytest.raises(OSError, match='No space left'), SessionTranscript(Failed()).console(tmp_path / 'arm.log'):
        print('cleanup')


@pytest.mark.parametrize('protocol', ['pactor', 'vara', 'ardop', 'rpr'])
def test_parent_session_transcript_survives_repeat_publication(tmp_path, monkeypatch, protocol):
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    session = tmp_path / 'captures' / 'fake-launcher'
    session.mkdir(parents=True)
    source = session / 'arm.log'
    source.write_text('[transcript 2026-12-05T05:00:00+00:00]\nconnected\n')
    log = ContactLog(session, protocol=protocol, recording=SimpleNamespace(
        directory=session, lanes={}, policy='off'))
    selected = {'id': 'fake-contact', 'state': 'finalized'}
    log.publish(selected)
    record = log.records['fake-contact']
    target = Path(record['directory']) / 'arm.log'
    with source.open('a') as output:
        output.write('mail complete\n')
    log.publish(selected)
    assert target.samefile(source)
    assert target.read_text().endswith('mail complete\n')
    assert (target.parent / 'contact-events.log').read_text() == 'recording policy: off\n'
    source.unlink()
    assert target.read_text().endswith('mail complete\n')


def test_contact_publication_before_transcript_can_bind_later(tmp_path, monkeypatch):
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    session = tmp_path / 'captures' / 'fake-launcher'
    session.mkdir(parents=True)
    log = ContactLog(session, recording=SimpleNamespace(directory=session, lanes={}, policy='off'))
    selected = {'id': 'fake-link', 'state': 'finalized'}
    log.publish(selected)
    target = Path(log.records['fake-link']['directory']) / 'arm.log'
    assert not target.exists()
    source = session / 'arm.log'
    source.write_text('live launcher\n')
    log.publish(selected)
    assert target.samefile(source) and target.read_text() == 'live launcher\n'
    assert (target.parent / 'contact-events.log').read_text() == 'recording policy: off\n'


def test_contact_transcript_source_beyond_windows_max_path(tmp_path, monkeypatch):
    raw_source = tmp_path.joinpath(*(['transcript-' + 'd' * 48] * 5), 'arm.log')
    assert len(str(raw_source)) > 260
    source = _absolute(raw_source)
    source.parent.mkdir(parents=True)
    source.write_text('deep live transcript\n', encoding='utf-8')
    monkeypatch.setenv(ENVIRONMENT, str(raw_source))
    session = tmp_path / 'captures' / 'fake-launcher'
    session.mkdir(parents=True)
    log = ContactLog(session, recording=SimpleNamespace(directory=session, lanes={}, policy='off'))
    log.publish({'id': 'fake-link', 'state': 'finalized'})
    target = _absolute(Path(log.records['fake-link']['directory']) / 'arm.log')
    assert target.samefile(source)
    assert target.read_text(encoding='utf-8') == 'deep live transcript\n'


@pytest.mark.usefixtures('tools')
@pytest.mark.parametrize('entry', ['launcher', 'capture-launcher'])
def test_direct_python_launcher_binds_its_contacts_to_live_output(tmp_path, monkeypatch, entry):
    from consolelib import launch, launch_capture
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    sink = None
    if entry == 'launcher':
        context = launch.transcript('fake-launcher')
    else:
        evidence = launch_capture.Evidence.__new__(launch_capture.Evidence)
        path = tmp_path / 'capture-transcript.log'
        sink = evidence.sink = path.open('wb')
        evidence.artifact = SimpleNamespace(path=path)
        context = evidence.transcript()
    try:
        with context:
            session = tmp_path / 'captures' / 'fake-session'
            session.mkdir(parents=True)
            log = ContactLog(session, recording=SimpleNamespace(
                directory=session, lanes={}, policy='everything'))
            log.publish({'id': 'fake-link'})
            target = Path(log.records['fake-link']['directory']) / 'arm.log'
            print('fake launcher connected', flush=True)
            assert 'fake launcher connected' in target.read_text()
            print('fake launcher mail and close', file=sys.stderr, flush=True)
        assert 'fake launcher mail and close' in target.read_text()
        assert '[transcript ' in target.read_text()
        assert ENVIRONMENT not in os.environ
    finally:
        if sink is not None:
            sink.close()


@pytest.mark.usefixtures('tools')
def test_launcher_does_not_shadow_kestrel_transcript(tmp_path, monkeypatch, tools):
    import importlib
    from hfmodem.tests.kestrel import corpora

    helper_dir = tmp_path / 'oracle'
    helper_dir.mkdir()
    (helper_dir / 'transcript.py').write_text('class Transcript: pass\n')
    monkeypatch.setattr(corpora, 'ROOT', tmp_path)
    monkeypatch.setattr(corpora, 'TOOLS', tools)
    # Reproduce collection with tools already ahead of the private harness.
    for directory in (helper_dir, tmp_path, tools):
        monkeypatch.syspath_prepend(str(directory))
    for name in ('transcript', 'launcher_transcript'):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    helper = corpora.harness('transcript')
    launcher = importlib.import_module('launcher_transcript')
    assert Path(helper.__file__) == helper_dir / 'transcript.py'
    assert helper.Transcript.__module__ == 'transcript'
    assert launcher.copy_stream is copy_stream


@pytest.mark.usefixtures('tools')
def test_shell_transcript_entry_with_fake_streams(tmp_path, monkeypatch, tools):
    import importlib.util
    spec = importlib.util.spec_from_file_location('fake_transcript_entry', tools / 'launcher_transcript.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / 'arm.log'
    raw = b'connect\nmail\nclose\n'
    screen = io.BytesIO()
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(raw)))
    monkeypatch.setattr(sys, 'stdout', SimpleNamespace(buffer=screen))
    monkeypatch.setattr(sys, 'argv', ['launcher_transcript.py', str(path)])
    module.main()
    assert screen.getvalue() == raw
    assert path.read_text().count('[transcript ') == 3


@pytest.mark.usefixtures('tools')
def test_shell_transcript_ignores_interrupt_until_teardown_eof(tmp_path, monkeypatch, tools):
    import importlib.util
    import signal
    spec = importlib.util.spec_from_file_location('interrupt_transcript_entry', tools / 'launcher_transcript.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    initial = signal.getsignal(signal.SIGINT)
    def copy(source, output, screen):
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        signal.raise_signal(signal.SIGINT)
        output.write('launcher teardown after Ctrl-C\n')
    monkeypatch.setattr(module, 'copy_stream', copy)
    monkeypatch.setattr(sys, 'argv', ['launcher_transcript.py', str(tmp_path / 'arm.log')])
    module.main()
    assert signal.getsignal(signal.SIGINT) == initial
    assert (tmp_path / 'arm.log').read_text() == 'launcher teardown after Ctrl-C\n'
