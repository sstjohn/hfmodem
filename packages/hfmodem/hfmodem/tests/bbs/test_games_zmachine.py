# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The unmodified interpreter's prompts, saves and restores, on a stand-in and on the real game."""
import os
from pathlib import Path
import sys
import time

import pytest

from hfmodem.bbs.games.zmachine import ZMachineAdapter
from hfmodem.bbs.install import digest
from hfmodem.tests import hermetic

from .test_games import DOOR, collect, guarded

INSTALL = os.environ.get("HFMODEM_BBS_ZORK_INSTALL")

GAME = "#!%s -u\n" + r'''import struct
import sys
import textwrap
from pathlib import Path


def quetzal(value):
    def chunk(name, data):
        return name + struct.pack('>I', len(data)) + data + b'\0' * (len(data) % 2)
    body = b'IFZS' + chunk(b'IFhd', bytes(13)) + chunk(b'Stks', b'') + chunk(b'CMem', value)
    return b'FORM' + struct.pack('>I', len(body)) + body


def ask(prompt):
    print(prompt, end='', flush=True)
    return sys.stdin.readline().rstrip('\n')


def question(text):
    width = int(sys.argv[sys.argv.index('-w') + 1])
    lines = [textwrap.fill(line, width) for line in text.splitlines()]
    prompt = '\n'.join(lines)
    if width - len(prompt.rsplit('\n', 1)[-1]) < 10:
        prompt += '\n'
    return ask(prompt)


def filename(default):
    return ask(f'Please enter a filename [{default}]: ')


PLACES = {b'house': 'West of House', b'field': 'North of House'}
here = b'house'
print(PLACES[here] + '\n')
while line := ask('>'):
    if line.lstrip().startswith('#'):
        sys.exit(1)
    if line == 'flood':
        print('x' * 65536, end='', flush=True)
        sys.stdin.readline()
    if line == 'question':
        ask('Which way? ')
    for word in line.replace('. ', '.').split('.'):
        if word == 'north':
            here = b'field'
        if word in ('save', 'legacy'):
            path = Path(filename('zork1.qzl'))
            if path.exists() and ask('Overwrite existing file? ') != 'y':
                print('Failed.\n')
                continue
            path.write_bytes(quetzal(here + (b'loop' if line in ('save.restore', 'legacy') else b'')))
            print('Ok.\n')
        elif word == 'restore':
            data = Path(filename('zork1.qzl')).read_bytes()
            if b'loop' in data:
                print('Ok.')
                if Path(filename('zork1.qzl')).read_bytes():
                    sys.exit(1)
                print('Failed.')
                continue
            here = next((place for place in PLACES if place in data), here)
            print('Ok.\n' if data else 'Failed.\n')
        elif word == 'script':
            try:
                Path(filename('zork1.scr')).open('w')
            except OSError:
                print('Cannot open file')
        elif word == 'quit':
            if question('Do you wish to leave the game? (Y is affirmative): >') == 'y':
                sys.exit()
        elif word == 'restart':
            if question('Do you wish to restart? (Y is affirmative): >') == 'y':
                here = b'house'
        elif word == 'end':
            if question('(Type RESTART, RESTORE, or QUIT):\n>') == 'quit':
                sys.exit()
        else:
            print(PLACES[here] + '\n')
'''


@pytest.fixture
def play(tmp_path):
    """Start the stand-in over one player's folder, as often as the test asks."""
    executable, story = tmp_path / "dfrotz", tmp_path / "zork1.z3"
    executable.write_text(GAME.replace("%s", sys.executable, 1))
    executable.chmod(0o755)
    story.write_bytes(b"story")
    adapters = []

    def start(width=80):
        adapter = ZMachineAdapter(executable, story, runtime_sha256=digest(executable), story_sha256=digest(story), width=width)
        hermetic.guard.admit(adapter.argv, {}, exact=True)
        adapter.env = guarded()
        adapter.start("player", tmp_path / "player")
        adapters.append(adapter)
        assert said(collect(adapter, "prompt")) == "West of House\n\n>"
        return adapter
    yield start
    for adapter in adapters:
        stop(adapter)


def stop(adapter):
    adapter.close("test")
    adapter._thread.join(5)
    assert not adapter.alive


def said(events):
    return "".join(event.text for event in events if event.kind == "text")


def turn(adapter, action, kind="prompt"):
    assert action() if callable(action) else adapter.submit(action)
    return collect(adapter, kind)


@DOOR
def test_a_save_is_published_and_a_new_process_restores_it(play, tmp_path):
    first = play()
    turn(first, "north")
    events = turn(first, first.checkpoint)
    assert [event.kind for event in events if event.kind != "text"] == ["saved", "prompt"]
    assert said(events) == "Ok.\n\n>"
    stop(first)
    second = play()
    events = turn(second, second.restore)
    assert [event.kind for event in events if event.kind != "text"] == ["restored", "prompt"]
    assert events[0].checkpoint_id == second.checkpoints.selected()[0]
    assert "North of House" in said(turn(second, "look"))


@DOOR
def test_a_players_own_save_and_restore_share_a_line_with_other_commands(play):
    adapter = play()
    events = turn(adapter, "north. save. look")
    assert any(event.kind == "saved" for event in events)
    assert said(events) == "North of House\n\nOk.\n\nNorth of House\n\n>"
    assert any(event.kind == "restored" for event in turn(adapter, "restore"))


@DOOR
def test_restoring_nothing_fails_as_an_error_only_when_the_board_asked(play):
    adapter = play()
    events = turn(adapter, "restore")
    assert "error" not in {event.kind for event in events}
    assert "No compatible saved checkpoint" in said(events)
    assert "error" in {event.kind for event in turn(adapter, adapter.restore)}


@DOOR
def test_a_transcript_is_refused_and_leaving_ends_the_game(play, tmp_path):
    adapter = play()
    turn(adapter, "script")
    assert {path.name for path in (tmp_path / "player").iterdir()} <= {".world.lock"}
    turn(adapter, "quit")
    assert turn(adapter, "y", "exited")[-1].outcome == "eof"


@DOOR
@pytest.mark.parametrize("width", range(16, 133))
def test_prompt_at_every_width(play, width):
    adapter = play(width)
    for command in ("quit", "restart"):
        events = turn(adapter, command)
        action = "leave the game" if command == "quit" else "restart"
        assert " ".join(said(events).split()) == f"Do you wish to {action}? (Y is affirmative): >"
        assert sum(event.kind == "prompt" for event in events) == 1
        turn(adapter, "n")
    for command, result in (("save", "saved"), ("restore", "restored")):
        assert [e.kind for e in turn(adapter, command) if e.kind != "text"] == [result, "prompt"]
    assert "QUIT" in said(turn(adapter, "end"))
    assert turn(adapter, "quit", "exited")[-1].outcome == "eof"


@DOOR
def test_interpreter_commands_stay_at_the_board(play):
    adapter = play()
    for command in ("#command", " #comm", "#rand", "#reco", "#unre"):
        assert "game command" in said(turn(adapter, command))
    assert "West of House" in said(turn(adapter, "look"))


@DOOR
def test_save_and_restore_need_separate_lines(play):
    adapter = play()
    turn(adapter, "north")
    for line in ("save.restore", "SAVE. RESTORE", "save then restore"):
        assert "separate lines" in said(turn(adapter, line))
    assert "North of House" in said(turn(adapter, "look"))


@DOOR
def test_checkpoint_containing_another_restore_returns_to_input(play):
    adapter = play()
    turn(adapter, "legacy")
    generation, _ = adapter.checkpoints.selected()
    events = turn(adapter, adapter.restore)
    assert [e.kind for e in events if e.kind != "text"] == ["restored", "prompt"]
    assert adapter.checkpoints.selected()[0] == generation
    assert "West of House" in said(turn(adapter, "look"))


@DOOR
def test_unterminated_output_is_bounded(play):
    adapter = play()
    assert adapter.submit("flood")
    assert collect(adapter, "exited")[-1].outcome == "output_limit"


@DOOR
def test_unknown_question_keeps_the_game_open(play):
    adapter = play()
    turn(adapter, "north")
    assert adapter.submit("question")
    deadline = time.monotonic() + 5
    while adapter._line != "Which way? " and time.monotonic() < deadline:
        time.sleep(.005)
    adapter.recover_prompt()
    assert "Which way?" in said(collect(adapter, "prompt"))
    assert "North of House" in said(turn(adapter, "east"))


@pytest.mark.parametrize("width", [24, 40, 60, 72, 80])
@pytest.mark.skipif(not INSTALL, reason="operator-installed pinned Zork/Frotz required")
def test_real_zork_native_save_reconnect_restore_and_file_mediation(tmp_path, width):
    installation = Path(INSTALL)
    executable, story = installation / "dfrotz", installation / "zork1.z3"
    assert digest(story) == "37084966477dff679282de42974b2077156b1bd68fad92a65d4ea94d8eb64d79"
    records = []
    def make():
        return ZMachineAdapter(executable, story, runtime_sha256=digest(executable), story_sha256=digest(story), width=width)
    def wait(adapter, kind="prompt"):
        start = len(records)
        limit = time.monotonic() + 5
        while time.monotonic() < limit:
            batch = adapter.poll()
            records.extend(batch)
            if any(event.kind == kind for event in batch):
                return records[start:]
            assert not any(event.kind == "exited" for event in batch), records
            time.sleep(.005)
        pytest.fail(f"real Zork failed waiting for {kind}")
    first = make()
    hermetic.guard.admit(first.argv, {}, exact=True)
    state = tmp_path / "stable-player"
    try:
        first.start("stable-player", state)
        wait(first)
        assert not first.submit("\\help")
        assert not first.submit("north\nsouth")
        assert first.submit("open mailbox")
        wait(first)
        assert first.submit("save")  # native opcode uses the same managed handler
        wait(first)
        assert any(event.kind == "saved" for event in records)
        assert first.submit("north")
        wait(first)
    finally:
        first.close("local-to-VARA chat switch")
        wait(first, "exited")
    second = make()
    try:
        second.start("stable-player", state)
        wait(second)
        assert second.restore()
        wait(second)
        assert any(event.kind == "restored" for event in records)
        assert second.submit("look")
        looked = wait(second)
        assert "The small mailbox contains" in " ".join(said(looked).split())
        assert second.submit("script")
        wait(second)
        assert second.submit("say save")
        wait(second)
        assert not list(state.glob("*.scr"))
        assert not list(state.glob("*.rec"))
        for command in ("quit", "restart"):
            assert "affirmative" in said(turn(second, command))
            turn(second, "n")
        assert "game command" in said(turn(second, "#command"))
        assert "separate lines" in said(turn(second, "save.restore"))
        assert second.submit("quit")
        wait(second)
        assert second.submit("yes")
        wait(second, "exited")
    finally:
        if second.alive:
            second.close("test cleanup")
            wait(second, "exited")
