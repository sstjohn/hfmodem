# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from pathlib import Path
import os
import sys
import time
from types import SimpleNamespace

import pytest

from hfmodem.bbs.games.door import InputProfile, ProcessAdapter
from hfmodem.bbs.games.lord import LordAdapter, LordContext, minutes, project_input
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.store import WorldLock
from .test_games import collect, guarded


def context(**kwargs):
    return replace(LordContext('a' * 32, 'ptc', time.monotonic()+900, False, Presentation(), True), **kwargs)


@pytest.mark.parametrize('remaining,expected', [(60,None),(83.99,None),(84,1),(144,2)])
def test_admission_minute_boundaries(remaining,expected):
    if expected is None:
        with pytest.raises(ValueError): minutes(remaining,1)
    else:
        assert minutes(remaining,1) == expected
        assert 60*expected+24 <= remaining


def test_dropfile_environment_and_fixed_single_node_argv(tmp_path):
    adapter = LordAdapter(tmp_path/'tree',tmp_path/'world',context())
    adapter.directory = tmp_path/'player'
    adapter.directory.mkdir()
    adapter._prepare()
    assert (adapter.directory/'door32.sys').read_bytes().split(b'\r\n') == [
        b'2',b'0',b'0',b'hfmodem BBS',b'1',b'a'*32,b'a'*32,b'10',b'28',b'1',b'1',b'']
    assert adapter.env['LORD_TIMEOUT'] == '840'
    assert adapter.env['LORD_CLEAN_MODE'] == 'false'
    assert adapter.env['LORD_NO_IGMS_ALLOWED'] == 'true'
    assert adapter.env['LORD_RUNTIME_DIR'] == str(tmp_path/'world')
    assert adapter.argv[1] == '--import' and adapter.argv[-2:] == ('--node','1')
    assert not {'checkpoint','restore'} & adapter.capabilities


def test_late_prepare_refuses_instead_of_rounding_up(tmp_path):
    adapter = LordAdapter(tmp_path/'tree',tmp_path/'world',context(deadline=time.monotonic()+60))
    adapter.directory = tmp_path
    with pytest.raises(ValueError): adapter._prepare()
    assert not (tmp_path/'door32.sys').exists()


class Door:
    """The adapter with its worker's part played by the test."""

    def __init__(self, tmp_path, monkeypatch, **kwargs):
        self.now = 1000.0
        monkeypatch.setattr('hfmodem.bbs.games.lord.time', SimpleNamespace(monotonic=lambda: self.now))
        self.adapter = LordAdapter(tmp_path/'tree',tmp_path/'world',context(**kwargs))
        self.shows('\x1b[!\x1b[6n')
        assert self.typed() == b'\r'
        self.shows('\r\nYour choice, warrior? [E]: ')

    def shows(self, text, wait=1.0):
        self.adapter.poll()
        self.adapter._output(text)
        self.settle(wait)

    def settle(self, wait=1.0):
        self.now += wait
        self.adapter._idle()

    def typed(self):
        data = self.adapter._commands.get_nowait()
        self.adapter._input_sent(data)
        return data

    @property
    def quiet(self):
        return self.adapter._commands.empty()

    def events(self):
        return [(event.kind, event.mode if event.kind=='prompt' else event.text) for event in self.adapter.poll()]


def test_title_pictures_are_passed_and_the_menu_is_the_first_prompt(tmp_path,monkeypatch):
    door = Door(tmp_path,monkeypatch)
    assert door.events() == [('text','Your choice, warrior? [E]:\n'),('prompt','key')]
    adapter = LordAdapter(tmp_path/'tree',tmp_path/'world',context())
    adapter._output('\u2588\u2588 Press a key')
    door.now += 1
    adapter._idle()
    assert adapter._commands.get_nowait() == b'\r' and adapter.poll() == []


@pytest.mark.parametrize('text,mode',[
    ('  Your choice?  [Y] : ','key'), ('You mean "Bravo"? [Y]  ','key'), ('Pick one.  (K,D,L) : ','key'),
    ('Your command, Alpha? [13:55] : ','key'), ('  <MORE>','pause'), ('  <MORE>\r\n','pause'),
    ('  Name: ','line'), (' >','line'), ('Deposit how much? ','line')])
def test_prompts_are_read_from_the_line_at_the_cursor(tmp_path,monkeypatch,text,mode):
    door = Door(tmp_path,monkeypatch)
    door.shows('\r\n\r\n'+text)
    assert door.events()[-1] == ('prompt',mode)


def test_a_pause_inside_a_scene_is_not_a_prompt(tmp_path,monkeypatch):
    door = Door(tmp_path,monkeypatch)
    door.shows('\r\nThe dragon stirs',wait=.6)
    assert door.events() == []
    door.shows('.\r\n  <MORE>',wait=.2)
    assert door.events()[-1] == ('prompt','pause')


def test_a_line_is_typed_after_its_first_character_is_only_echoed(tmp_path,monkeypatch):
    door = Door(tmp_path,monkeypatch)
    door.shows('\r\n  Name: ')
    assert door.adapter.submit('Alpha') and door.typed() == b'A'
    door.shows('\x1b[0mA')
    assert door.typed() == b'lpha'
    door.shows('lpha')
    assert door.typed() == b'\r'
    door.shows('\r\nAlpha? [Y] : ')
    assert ('prompt','key') in door.events()


def test_a_key_that_acts_at_once_is_not_followed_by_enter(tmp_path,monkeypatch):
    door = Door(tmp_path,monkeypatch)
    door.shows('\r\n  Attack or run? ')
    assert door.adapter.submit('attack') and door.typed() == b'a'
    door.shows('a\r\nYou swing.\r\n  Attack or run? ')
    events = door.events()
    assert door.quiet and ('notice','LORD took one key only: a') in events and events[-1] == ('prompt','line')


def test_a_line_the_door_ends_at_its_width_gets_no_enter(tmp_path,monkeypatch):
    door = Door(tmp_path,monkeypatch)
    door.shows('\r\n >')
    assert door.adapter.submit('x'*76) and door.typed() == b'x'
    door.shows('x')
    assert door.typed() == b'x'*75
    door.shows('x'*75+'\r\n >')
    assert door.quiet and door.events()[-1] == ('prompt','line')


def test_editor_projection_independent_of_output_and_atomic_limits(tmp_path,monkeypatch):
    assert project_input('café 😀 Straße') == 'cafe ? Strasse'
    for utf8 in (False,True):
        door = Door(tmp_path,monkeypatch,utf8=utf8)
        adapter = door.adapter
        assert not adapter.submit('hello')
        assert adapter.submit('') and door.typed() == b'\r'
        door.shows('\r\n >')
        assert not adapter.submit('a\rB')
        assert not adapter.submit('\x1b[A')
        assert not adapter.submit('ß'*256)
        assert door.quiet
        assert adapter.submit('café 😀 /literal','line') and door.typed() == b'cafe ? /literal'
        assert ('notice','LORD editor substitution: cafe ? /literal') in door.events()
        door.shows('cafe ? /literal')
        assert door.typed() == b'\r'
        door.shows('\r\n  <MORE>')
        assert not adapter.submit('x','pause')
        assert adapter.submit('') and door.typed() == b'\r'


def test_input_and_output_codecs_are_independent(tmp_path):
    script = tmp_path/'codec.py'
    script.write_text("import os\nos.write(1,'界'.encode())\nassert os.read(0,2)==b'\\xe9\\n'\n")
    adapter = ProcessAdapter([str(Path(sys.executable).resolve()),str(script)],
        profile=InputProfile(input_encoding='latin1',output_encoding='utf-8'),env=guarded())
    adapter.start('a',tmp_path/'player')
    try:
        first = collect(adapter,'prompt')
        assert adapter.submit('é')
        events = first + collect(adapter,'exited')
        assert '界' in ''.join(e.text for e in events)
        assert events[-1].outcome == 'eof'
    finally: adapter.close('test')


@pytest.mark.parametrize('behavior', ['eof','term','kill','flood'])
def test_deadline_and_eof_term_kill_with_shared_world_lock(tmp_path,behavior):
    script = tmp_path/'child.py'
    source = "import os,signal,time\n"
    if behavior in ('kill','flood'):
        source += 'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
    source += "os.write(1,b'ready')\n"
    source += {'eof':"while os.read(0,1): pass\n",'term':'time.sleep(60)\n',
               'kill':'time.sleep(60)\n','flood':"while True: os.write(1,b'x'*4096)\n"}[behavior]
    script.write_text(source)
    deadline = time.monotonic()+1.5
    adapter = ProcessAdapter([str(Path(sys.executable).resolve()),str(script)],
        profile=InputProfile(cleanup_seconds=.1),env=guarded(),world=tmp_path/'world',deadline=deadline)
    adapter.start('a',tmp_path/'player')
    collect(adapter,'prompt')
    if behavior=='eof': adapter.close('hangup')
    events = collect(adapter,'exited',3)
    assert events[-1].outcome != 'cleanup_uncertain'
    assert time.monotonic() < deadline+.1
    with WorldLock(tmp_path/'world/.world.lock'): pass
    assert not (tmp_path/'player/.world.lock').exists()


@pytest.mark.posix_only('LORD world-lock inheritance across owner death')
def test_shared_world_stays_fenced_after_adapter_owner_dies(tmp_path):
    import signal
    import subprocess
    from hfmodem.bbs.store import OwnershipError
    marker=tmp_path/'child.pid'
    world=tmp_path/'realm'
    owner=tmp_path/'owner.py'
    owner.write_text('''from pathlib import Path
import os,sys,time
from hfmodem.bbs.games.door import ProcessAdapter
env={key:os.environ[key] for key in ('PYTHONPATH','HERMETIC_WORK','HERMETIC_TAG')}
adapter=ProcessAdapter([sys.executable,'-c','import time;time.sleep(30)'],
    world=Path(sys.argv[1]),env=env)
adapter.start('a',Path(sys.argv[2]))
deadline=time.monotonic()+3
while adapter.pid is None:
    if not adapter.alive or time.monotonic()>=deadline:
        adapter.close('startup failed')
        raise RuntimeError('backend did not start: '+repr(adapter.poll()))
    time.sleep(.005)
Path(sys.argv[3]).write_text(str(adapter.pid))
os._exit(0)
''')
    try:
        subprocess.run([str(Path(sys.executable).resolve()),str(owner),str(world),str(tmp_path/'player'),str(marker)],check=True,timeout=5)
        pid=int(marker.read_text())
        assert os.getpgid(pid)==pid
        with pytest.raises(OwnershipError): WorldLock(world/'.world.lock')
    finally:
        if marker.exists():
            try: os.killpg(int(marker.read_text()),signal.SIGKILL)
            except ProcessLookupError: pass
    deadline=time.monotonic()+3
    while True:
        try:
            with WorldLock(world/'.world.lock'): break
        except OwnershipError:
            if time.monotonic()>=deadline: pytest.fail('child retained realm lock after KILL')
            time.sleep(.005)
