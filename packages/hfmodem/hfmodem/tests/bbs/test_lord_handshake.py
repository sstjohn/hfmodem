# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Handshake regressions runnable directly with Python's unittest runner."""
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.games.lord import LordAdapter, LordContext
from hfmodem.bbs.install import InstallError
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.recipes import lord_hook
from hfmodem.bbs.recipes.lord_smoke import Realm


class HandshakeTests(unittest.TestCase):
    def adapter(self):
        context = LordContext('a'*32, 'local', 60, time.monotonic()+900,
                              False, Presentation(), True)
        return LordAdapter(Path('/unused/install'), Path('/unused/world'), context)

    def test_skipped_intro_has_no_unconditional_continue_read(self):
        source = os.environ.get('HFMODEM_BBS_LORD_SOURCE')
        if not source:
            self.skipTest('requires operator HFMODEM_BBS_LORD_SOURCE (pinned source directory)')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'source'
            shutil.copytree(source, root, ignore=shutil.ignore_patterns('node_modules', '.git'))
            lord_hook.apply(root)
            game = (root/'src/core/Game.ts').read_text()
            self.assertIn('if (hfEnabled) return;', game)
            continuation = game.split('await this._showIntroArt();', 1)[1].split('if (this.rip)', 1)[0]
            # The only startup key read must belong to the unhooked art branch.
            self.assertEqual(continuation.count('await this.io.getkey();'), 1)
            self.assertRegex(continuation, r"if \(!hfEnabled\) \{\s*this\.io\.emitPrompt\('instructions_continue',[^\n]+\n\s*await this\.io\.getkey\(\);\s*\}")

    def test_startup_warning_does_not_create_a_prompt(self):
        adapter = self.adapter()
        adapter._capture_output('err', b'(node:1) Warning: startup\n')
        adapter._control('(node:1) Warning: startup')
        self.assertEqual(adapter.poll(), [])
        adapter._capture_output('out', b'Fixture prompt token? [E]: ')
        adapter._output('Fixture prompt token? [E]: ')
        adapter._capture_output('err', b'HF_BBS key\n')
        adapter._control('HF_BBS key')
        events = adapter.poll()
        self.assertEqual([event.kind for event in events], ['text', 'prompt'])
        self.assertIn('Fixture prompt token?', events[0].text)
        self.assertEqual(events[1].mode, 'key')

    def test_unexpected_empty_request_reports_raw_channels(self):
        adapter = self.adapter()

        def start(*args):
            adapter._capture_output('err', b'(node:1) Warning: startup\nHF_BBS key\n')
            adapter._capture_output('out', b'\x1b[2J\x1b[H')
            adapter._output('\x1b[2J\x1b[H')
            adapter._control('HF_BBS key')

        adapter.start = start
        realm = Realm(Path('/unused/install'), Path('/unused/state'))
        with patch('hfmodem.bbs.recipes.lord_smoke.LordAdapter', return_value=adapter):
            with self.assertRaises(InstallError) as caught:
                realm.enter('a'*32, 'SmokeAlpha')
        message = str(caught.exception)
        self.assertIn("unexpected LORD entry request: ''; mode=key", message)
        self.assertIn("stdout first bytes: b'\\x1b[2J\\x1b[H'", message)
        self.assertIn('stderr tail:', message)
        self.assertIn('Warning: startup', message)
        self.assertIn('HF_BBS key', message)

    def test_eof_before_marker_reports_loader_error(self):
        adapter = self.adapter()
        adapter._capture_output('err', b'Error: Cannot find module tsx\n')
        adapter._emit(GameEvent('exited', outcome='crash'))
        realm = Realm(Path('/unused/install'), Path('/unused/state'))
        realm.adapter = adapter
        with self.assertRaises(InstallError) as caught:
            realm.boundary()
        self.assertIn('exited before input boundary: crash', str(caught.exception))
        self.assertIn('Cannot find module tsx', str(caught.exception))
        self.assertIn("stdout first bytes: b''", str(caught.exception))

    def test_timeout_before_marker_reports_partial_output(self):
        adapter = self.adapter()
        adapter._capture_output('out', b'partial startup')
        adapter._capture_output('err', b'warning without newline')
        realm = Realm(Path('/unused/install'), Path('/unused/state'))
        realm.adapter = adapter
        with self.assertRaises(InstallError) as caught:
            realm.boundary(timeout=0)
        self.assertIn('input boundary timed out', str(caught.exception))
        self.assertIn('partial startup', str(caught.exception))
        self.assertIn('warning without newline', str(caught.exception))

    def test_diagnostics_keep_bounded_prefix_and_tail(self):
        adapter = self.adapter()
        adapter._capture_output('out', b'FIRST'+b'x'*2000)
        adapter._capture_output('out', b'LAST')
        adapter._capture_output('err', b'OLD'+b'y'*5000)
        adapter._capture_output('err', b'\n'+b'line\n'*50+b'FINAL')
        self.assertEqual(adapter._stdout_prefix, b'FIRST'+b'x'*1019)
        self.assertEqual(len(adapter._stderr_tail), 4096)
        self.assertNotIn('OLD', adapter.diagnostics)
        self.assertNotIn('LAST', adapter.diagnostics)
        self.assertNotIn('yyyy', adapter.diagnostics)
        self.assertEqual(adapter.diagnostics.count('line'), 39)
        self.assertIn('FINAL', adapter.diagnostics)


if __name__ == '__main__':
    unittest.main()
