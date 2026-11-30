# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Held-pause input fencing and pager aliases, runnable with stdlib unittest on macOS."""
from pathlib import Path
import tempfile
import time
import unittest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.frontends.stream import StreamPump
from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.recipes.lord_acceptance import StreamWriter
from hfmodem.bbs.service import Service


class Door:
    capabilities = frozenset({'structured_prompts', 'door_pauses', 'continuous_save'})

    def __init__(self):
        self.events, self.submissions = [], []

    def start(self, player, directory):
        self.events = [GameEvent('text', 'Name: '), GameEvent('prompt', mode='line')]

    def poll(self):
        events, self.events = self.events, []
        return events

    def submit(self, text, mode='default'):
        self.submissions.append((text, mode))
        return True

    def close(self, reason):
        self.events = [GameEvent('exited')]


class StreamInputFencingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.service = Service(BBSConfig(state_root=Path(self.temporary.name)), games={'lord': Door})
        self.addCleanup(self.service.close)
        self.writer = StreamWriter()
        self.pump = StreamPump(self.service.core, self.writer)
        self.pump.up('ptc', 1, 'K1ABC')
        self.settle()
        self.pump.receive(self.pump.token, b'PLAY lord\r')
        self.settle()
        self.door = self.service.core.session.adapter

    def settle(self):
        end = time.monotonic()+5
        while time.monotonic() < end:
            self.pump.tick()
            s = self.service.core.session
            if not self.service.core._jobs and not s.pending and not s.outstanding and not self.pump.lines and not self.pump.event:
                return
            time.sleep(.001)
        self.fail('stream did not settle')

    def boundary(self, mode):
        self.door.events = [GameEvent('text', 'Message: '), GameEvent('prompt', mode=mode)]
        self.settle()

    def held_pause(self):
        s = self.service.core.session
        s.ready, s.door_pause, s.input_mode = False, True, 'pause'

    def test_held_pause_more_then_key_is_never_replayed(self):
        self.held_pause()
        self.pump.receive(self.pump.token, b'MORE\rBBS KEY A\r')
        while not self.door.submissions:
            self.pump.tick()
        self.boundary('key')
        self.assertEqual(self.door.submissions, [('', 'pause')])
        self.assertIn(b'input discarded', self.writer.sent)
        self.pump.receive(self.pump.token, b'BBS KEY B\r')
        self.settle()
        self.assertEqual(self.door.submissions[-1], ('B', 'key'))

    def test_queued_and_fragmented_game_input_cannot_cross_requests(self):
        for fragmented in (False, True):
            with self.subTest(fragmented=fragmented):
                self.boundary('key')
                self.door.submissions.clear()
                self.pump.receive(self.pump.token, b'BBS KEY A\rBBS KEY B' + (b'' if fragmented else b'\r'))
                self.pump.tick()
                self.boundary('key')
                if fragmented:
                    self.pump.receive(self.pump.token, b'\r')
                    self.settle()
                self.assertEqual(self.door.submissions, [('A', 'key')])

    def test_pause_pager_and_status_controls_survive_resume(self):
        self.held_pause()
        self.pump.receive(self.pump.token, b'REPEAT\rMORE\rBBS STATUS\r')
        self.settle()
        self.assertEqual(self.door.submissions, [('', 'pause')])
        self.assertIn(b'Connection:', self.writer.sent)

    def test_game_input_received_before_launch_is_not_replayed(self):
        self.pump.receive(self.pump.token, b'BBS MENU\r')
        self.settle()
        self.assertEqual(self.service.core.session.state, 'lobby')
        self.pump.receive(self.pump.token, b'PLAY lord\rBBS LINE early\r')
        self.settle()
        self.assertEqual(self.service.core.session.state, 'playing')
        self.assertEqual(self.service.core.session.adapter.submissions, [])
        self.assertIn(b'input discarded', self.writer.sent)

    def test_queued_pager_aliases_cannot_become_game_keys_after_resume(self):
        self.held_pause()
        self.pump.receive(self.pump.token, b'MORE\rR\rQ\r')
        while not self.door.submissions:
            self.pump.tick()
        self.boundary('key')
        self.assertEqual(self.door.submissions, [('', 'pause')])

    def test_prompt_delivery_is_not_a_pager_context(self):
        for text, mode in (('MORE', 'line'), ('Q', 'key')):
            with self.subTest(text=text):
                self.door.submissions.clear()
                self.writer.limit = 0
                self.door.events = [GameEvent('text', 'Prompt: '), GameEvent('prompt', mode=mode)]
                self.pump.tick()
                self.pump.tick()
                self.assertIsNotNone(self.service.core.session.outstanding)
                self.pump.receive(self.pump.token, (text+'\r').encode())
                self.writer.limit = 4096
                self.settle()
                self.assertEqual(self.door.submissions, [(text, 'default')])

    def test_more_is_mail_line_and_character_name_text(self):
        for prompt, text in (('Message: ', 'MORE'), ('Name: ', 'MORE'), ('Name: ', 'MORENA')):
            with self.subTest(prompt=prompt, text=text):
                self.door.submissions.clear()
                self.door.events = [GameEvent('text', prompt), GameEvent('prompt', mode='line')]
                self.settle()
                self.pump.receive(self.pump.token, (text+'\r').encode())
                self.settle()
                self.assertEqual(self.door.submissions, [(text, 'default')])
        self.assertNotIn(b'No more pages', self.writer.sent)
