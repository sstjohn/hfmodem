# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""M1b review regressions, runnable with stdlib unittest and no native builds."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.install import InstallError, Installer, PinnedInput, Recipe, main
from hfmodem.bbs.recipes import lord, zork


class CompilerIdentityTests(unittest.TestCase):
    def test_recording_reports_both_compilers_without_accepting_or_installing(self):
        observed = ('Linux x86_64', 'cc fixture', 'c++ fixture', '/opt/node/bin/node',
                    'v24.99.1', '999', 'v12.99.1', '11.99.1')
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(lord, 'observe_toolchain', return_value=observed), \
             patch.object(Installer, 'install', side_effect=AssertionError('recording installed')):
            root = Path(temporary)/'absent-state'
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(['--root', str(root), 'install', 'lord', '--record-toolchain',
                    '--node', observed[3], '--node-version', observed[4]]), 0)
            recorded = json.loads(output.getvalue())
            self.assertEqual(recorded['allowlist_entry'], list(observed))
            self.assertEqual(recorded['observed']['compiler'], observed[1])
            self.assertEqual(recorded['observed']['cxx_compiler'], observed[2])
            self.assertEqual(recorded['observed']['cc'], lord.CC)
            self.assertEqual(recorded['observed']['cxx'], lord.CXX)
            self.assertFalse(recorded['allowlisted'])
            self.assertFalse(root.exists())

    def test_observation_records_the_pinned_cxx_on_both_platforms(self):
        for target, cc, cxx, node, version, abi, gyp, npm in (
            ('macOS arm64', lord.CLANG, lord.CLANG, str(lord.NODE),
             'v26.8.1', '147', 'v12.4.0', '11.19.0'),
            ('Linux x86_64', 'cc fixture', 'c++ fixture', '/opt/node/bin/node',
             'v24.99.1', '999', 'v12.99.1', '11.99.1'),
        ):
            with self.subTest(target=target):
                macros = ''.join(f'#define NODE_{part}_VERSION {number}\n'
                    for part, number in zip(('MAJOR', 'MINOR', 'PATCH'), version[1:].split('.')))
                def run(argv, **kwargs):
                    if argv == [lord.CXX, '--version']: return cxx+'\nTarget: fixture\n'
                    self.assertEqual(argv[0], node)
                    if argv[1] == '-p': return version+';'+abi
                    return gyp if 'node-gyp' in argv[1] else npm
                with patch.object(lord, 'observe_compiler', return_value=(target, cc)), \
                     patch.object(lord, 'run_offline', side_effect=run) as runner, \
                     patch.object(Path, 'is_file', return_value=True), \
                     patch.object(Path, 'read_text', return_value=macros):
                    self.assertEqual(lord.observe_toolchain(Path('.'), node=Path(node), node_version=version),
                                     (target, cc, cxx, node, version, abi, gyp, npm))
                    runner.assert_any_call([lord.CXX, '--version'], cwd=Path('.'))

    def test_mac_lord_admits_only_reviewed_c_and_cxx_but_zork_keeps_both(self):
        old = 'Apple clang version 21.0.0 (clang-2100.1.1.101)'
        profile = ('macOS arm64', lord.CLANG, lord.CLANG, str(lord.NODE),
                   'v26.8.1', '147', 'v12.4.0', '11.19.0')
        with patch.object(lord, 'observe_toolchain', return_value=profile):
            identity = lord.toolchain(Path('.'))
        self.assertIn(f'CC={lord.CC}: {lord.CLANG}', identity)
        self.assertIn(f'CXX={lord.CXX}: {lord.CLANG}', identity)
        for field in (1, 2):
            changed = list(profile)
            changed[field] = old
            with self.subTest(field=field), \
                 patch.object(lord, 'observe_toolchain', return_value=tuple(changed)):
                with self.assertRaisesRegex(InstallError, 'reviewed profile'):
                    lord.toolchain(Path('.'))
        for compiler in (old, lord.CLANG):
            self.assertIn(('macOS arm64', compiler), zork.TOOLCHAINS)

    def test_cxx_alone_changes_installation_key_and_receipt(self):
        profile = ('Linux x86_64', 'cc fixture', 'c++ fixture', '/opt/node/bin/node',
                   'v24.99.1', '999', 'v12.99.1', '11.99.1')
        changed = (*profile[:2], 'c++ changed', *profile[3:])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            source.write_bytes(b'fixture source')
            item = PinnedInput('source', hashlib.sha256(source.read_bytes()).hexdigest(),
                               'https://example.invalid/source', 'fixture', 'MIT')
            def build(output, inputs):
                (output/'game').write_bytes(inputs['source'].read_bytes())
                return {'cc': lord.CC, 'cxx': lord.CXX}
            definition = Recipe('fixture', '1', 'fixture', (item,), ('game',), build,
                                lambda *_: None, toolchain=lord.toolchain)
            installer = Installer(root/'state')
            with patch.object(lord, 'TOOLCHAINS', frozenset({profile, changed})):
                keys = []
                for observed in (profile, changed):
                    with patch.object(lord, 'observe_toolchain', return_value=observed):
                        key = installer.install(definition, {'source': source})
                    receipt = installer.verify('fixture', key)
                    self.assertIn(f'CXX={lord.CXX}: {observed[2]}', receipt['toolchain_profile'])
                    self.assertIn(f'CC={lord.CC}: {profile[1]}', receipt['toolchain_profile'])
                    self.assertEqual(receipt['toolchain'], {'cc': lord.CC, 'cxx': lord.CXX})
                    keys.append(key)
                self.assertNotEqual(*keys)


class ZorkRestartSmokeTests(unittest.TestCase):
    def run_smoke(self, *, restore_state=True, restore_event=True):
        instances, saved = [], {}
        test = self
        class Adapter:
            def __init__(self, *args, **kwargs):
                if instances: test.assertFalse(instances[-1].alive)
                instances.append(self)
                self.alive = False
                self.events = []
            def start(self, player, directory):
                self.player, self.directory = player, directory
                self.alive = True
                self.room = 'West of House'
                self.events = [GameEvent('text', self.room), GameEvent('prompt')]
            def poll(self):
                events, self.events = self.events, []
                return events
            def submit(self, command):
                if command == 'north': self.room = 'North of House'
                self.events = [GameEvent('text', self.room), GameEvent('prompt')]
                return True
            def checkpoint(self):
                saved[self.directory] = self.room
                self.events = [GameEvent('saved'), GameEvent('prompt')]
                return True
            def restore(self):
                test.assertEqual(len(instances), 2)
                test.assertIs(self, instances[1])
                test.assertFalse(instances[0].alive)
                test.assertEqual((self.player, self.directory),
                                 (instances[0].player, instances[0].directory))
                test.assertEqual(self.room, 'West of House')
                if restore_state: self.room = saved[self.directory]
                self.events = ([GameEvent('restored')] if restore_event else []) + [GameEvent('prompt')]
                return True
            def close(self, reason):
                self.alive = False
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(zork, 'ZMachineAdapter', Adapter), \
             patch.object(zork, 'digest', return_value='fixture digest'):
            try:
                zork.smoke(Path(temporary)/'output', Path(temporary)/'state')
            finally:
                self.assertTrue(instances)
                self.assertTrue(all(not adapter.alive for adapter in instances))
        self.assertEqual(len(instances), 2)
        self.assertEqual(instances[1].room, 'North of House')

    def test_restore_uses_new_process_and_persisted_room(self):
        self.run_smoke()

    def test_success_marker_without_restored_state_fails_and_cleans_up(self):
        with self.assertRaisesRegex(InstallError, 'restored-state smoke failed'):
            self.run_smoke(restore_state=False)

    def test_missing_restore_confirmation_fails_and_cleans_up(self):
        with self.assertRaisesRegex(InstallError, 'restore did not complete'):
            self.run_smoke(restore_event=False)


if __name__ == '__main__':
    unittest.main()
