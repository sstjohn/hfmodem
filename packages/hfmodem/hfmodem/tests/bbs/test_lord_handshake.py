# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Handshake regressions runnable directly with Python's unittest runner."""
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.games.lord import LordAdapter, LordContext
from hfmodem.bbs.install import InstallError
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.recipes.lord_smoke import Realm


class HandshakeTests(unittest.TestCase):
    def adapter(self):
        context = LordContext('a'*32, 'local', time.monotonic()+900,
                              False, Presentation(), True)
        return LordAdapter(Path('/unused/install'), Path('/unused/world'), context)

    def test_startup_warning_does_not_create_a_prompt(self):
        adapter = self.adapter()
        adapter._capture_output('err', b'(node:1) Warning: startup\n')
        adapter._control('(node:1) Warning: startup')
        self.assertEqual(adapter.poll(), [])
        adapter._output('Your choice, warrior? [E]: ')
        time.sleep(.2)
        adapter._idle()
        events = adapter.poll()
        self.assertEqual([event.kind for event in events], ['text', 'prompt'])
        self.assertIn('Your choice, warrior?', events[0].text)
        self.assertEqual(events[1].mode, 'key')

    def test_unexpected_empty_request_reports_raw_channels(self):
        adapter = self.adapter()

        def start(*args):
            adapter._capture_output('err', b'(node:1) Warning: startup\n')
            adapter._capture_output('out', b'\x1b[2J\x1b[H')
            adapter._output('\x1b[2J\x1b[H')
            adapter._prompt('key')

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

    def test_eof_before_prompt_reports_loader_error(self):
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

    def test_timeout_before_prompt_reports_partial_output(self):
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
