# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Acceptance harness regressions and guarded native runtime checks."""
from pathlib import Path
import os
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hfmodem.bbs.install import InstallError
from hfmodem.bbs.recipes.lord_acceptance import LordStream
from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.games.lord import LordAdapter as RuntimeLordAdapter, LordContext
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.recipes.lord_smoke import LordAdapter, Realm, SmokeLordFactory, random_fixture


class AcceptanceHarnessTests(unittest.TestCase):
    def test_intact_town_prompt_is_not_alias_confirmation(self):
        for confirm in (False, True):
            with self.subTest(confirm=confirm):
                game = LordStream.__new__(LordStream)
                game.pump = Mock()
                game.utf8 = False
                game.service = SimpleNamespace(core=SimpleNamespace(
                    session=SimpleNamespace(state='playing', input_mode='key')))
                game.settle = Mock()
                replies = ['Your choice, warrior?']
                if confirm:
                    replies.append('Bravo? [Y] :')
                replies.append('The Town Square\nTest command, Bravo? [14:0] :')
                game.send = Mock(side_effect=replies)
                game.enter('K2ABC', 'Bravo')
                self.assertEqual([call.args[0] for call in game.send.call_args_list],
                                 ['PLAY lord', 'E', *(['Y'] if confirm else [])])

    def test_random_fixture_is_confined_to_smoke_and_waveform_adapters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            context = LordContext('a'*32, 'local', 60, time.monotonic()+900,
                                  False, Presentation(), True)
            adapter = SmokeLordFactory(root/'install', root/'world').for_session(context)
            self.assertIsInstance(adapter, LordAdapter)
            adapter.directory = root
            adapter._prepare()
            fixture = root/'smoke-random.mjs'
            self.assertEqual(fixture.read_text(), random_fixture())
            self.assertEqual(adapter.argv[1:3], ('--import', fixture.as_uri()))
            runtime = RuntimeLordAdapter(root/'install', root/'world', context)
            self.assertNotIn(fixture.as_uri(), runtime.argv)
            self.assertEqual(adapter.argv[3:], runtime.argv[1:])

    def test_eof_retains_death_text_from_preceding_pause(self):
        realm = Realm(Path('/unused'), Path('/unused'))
        realm.transcript = ['Fixture terminal result: test opponent. \n']
        realm.adapter = Mock(diagnostics='session ended')
        realm.adapter.poll.return_value = [GameEvent('exited', outcome='eof')]
        with self.assertRaisesRegex(InstallError, 'terminal result: test opponent'):
            realm.boundary()

    def test_fight_keeps_looking_after_noncombat_event(self):
        realm = Realm(Path('/unused'), Path('/unused'))
        realm.send = Mock(side_effect=['The Forest', 'The Forest',
            'Hitpoints (A)ttack', 'You have killed: fixture!\nThe Forest', 'Town'])
        realm.fight()
        self.assertEqual([call.args[0] for call in realm.send.call_args_list],
                         ['F','L','L','A','R'])

    def test_prior_kill_does_not_satisfy_current_fight(self):
        realm = Realm(Path('/unused'), Path('/unused'))
        realm.transcript = ['You have killed: fixture!']
        realm.send = Mock(return_value='The Forest')
        with self.assertRaisesRegex(InstallError, 'fight did not finish'):
            realm.fight()
        self.assertNotIn('R', [call.args[0] for call in realm.send.call_args_list])

    def test_failed_launch_reports_start_failure_before_reading_menu_as_game(self):
        game = LordStream.__new__(LordStream)
        game.pump = Mock()
        game.utf8 = False
        game.service = SimpleNamespace(core=SimpleNamespace(session=SimpleNamespace(state='lobby')))
        game.settle = Mock()
        game.send = Mock(return_value='Doors: 1 LORD\r\nDoor: ? help; Q back')
        with self.assertRaisesRegex(AssertionError, 'LORD failed to start through stream: Doors:'):
            game.enter('K1ABC', 'Alpha')

    def test_armed_guard_skips_before_any_native_launch(self):
        import pytest
        from hfmodem.tests import hermetic
        from .lord_runtime_helpers import skip_native_lord_if_guarded
        with patch.object(hermetic, 'guard', SimpleNamespace(armed=True)):
            with self.assertRaises(pytest.skip.Exception) as raised:
                skip_native_lord_if_guarded()
        self.assertIn('armed hermetic guard refuses native Node/compiler', str(raised.exception))
        self.assertIn('outside pytest', str(raised.exception))

    def test_all_combat_runtime_checks_skip_before_reading_installation(self):
        import pytest
        from hfmodem.tests import hermetic
        for name in unittest.defaultTestLoader.getTestCaseNames(DeterministicCombatRuntimeTests):
            with self.subTest(name=name), \
                    patch.object(hermetic, 'guard', SimpleNamespace(armed=True)), \
                    patch.object(os.environ, 'get') as installation:
                case = DeterministicCombatRuntimeTests(name)
                with self.assertRaises(pytest.skip.Exception) as raised:
                    case.setUp()
                    getattr(case, name)()
                self.assertIn('REAL LORD PROOF NOT RUN', str(raised.exception))
                self.assertIn('outside pytest', str(raised.exception))
                installation.assert_not_called()


class DeterministicCombatRuntimeTests(unittest.TestCase):
    def test_stream_blackjack_ascii_and_utf8_ranks_hidden_card_and_redraw(self):
        installation = os.environ.get('HFMODEM_BBS_LORD_INSTALL')
        if not installation:
            self.skipTest('requires operator HFMODEM_BBS_LORD_INSTALL')
        from hfmodem.bbs.recipes.lord_acceptance import check_blackjack_ranks_hidden_card_and_redraw_through_stream
        for utf8 in (False, True):
            with self.subTest(utf8=utf8), tempfile.TemporaryDirectory() as temporary:
                check_blackjack_ranks_hidden_card_and_redraw_through_stream(Path(installation), Path(temporary), utf8=utf8)

    def setUp(self):
        from .lord_runtime_helpers import skip_native_lord_if_guarded
        skip_native_lord_if_guarded()

    def test_stream_mail_after_line_boundary_paging(self):
        installation = os.environ.get('HFMODEM_BBS_LORD_INSTALL')
        if not installation:
            self.skipTest('requires operator HFMODEM_BBS_LORD_INSTALL')
        from hfmodem.bbs.recipes.lord_acceptance import check_mail_hello_blank_and_projection_through_stream
        with tempfile.TemporaryDirectory() as temporary:
            check_mail_hello_blank_and_projection_through_stream(Path(installation), Path(temporary))

    def test_deterministic_combat_persistence_kill_and_healer(self):
        installation = os.environ.get('HFMODEM_BBS_LORD_INSTALL')
        if not installation:
            self.skipTest('requires operator HFMODEM_BBS_LORD_INSTALL')
        from hfmodem.bbs.recipes.lord_acceptance import (
            check_shared_realm_a_b_a_and_kill_a_enter_b,
            check_nonexpert_shop_progression_and_reentry,
        )
        with tempfile.TemporaryDirectory() as temporary:
            with Realm(Path(installation), Path(temporary)/'shared') as realm:
                check_shared_realm_a_b_a_and_kill_a_enter_b(realm)
                text = ''.join(realm.transcript)
                self.assertIn('You have killed', text)
                self.assertNotIn('You have been killed', text)
                alpha = next(record for record in realm._records() if record['name']=='Alpha')
                self.assertEqual((alpha['hp'], alpha['exp'], alpha['forest_fights']), (18, 3, 14))
            with Realm(Path(installation), Path(temporary)/'healer') as realm:
                check_nonexpert_shop_progression_and_reentry(realm, 'healer')
                text = ''.join(realm.transcript)
                self.assertIn('You have killed', text)
                self.assertNotIn('look fine', text)
