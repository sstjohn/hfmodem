# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Regression coverage for staging npm's pinned offline tarballs."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from hfmodem.bbs.install import InstallError, digest
from hfmodem.bbs.recipes import lord


class OfflineTarballTests(unittest.TestCase):
    def test_rebuild_pins_both_compilers_and_selected_headers_on_both_platforms(self):
        for node, version in ((lord.NODE, 'v26.8.1'), (Path('/opt/node/bin/node'), 'v24.99.1')):
            with self.subTest(node=node), tempfile.TemporaryDirectory() as temporary:
                stage = Path(temporary).resolve()
                output = stage/'output'
                output.mkdir()
                lock = b'{"packages": {}}'
                archive = stage/'source.tar'
                with tarfile.open(archive, 'w') as handle:
                    for name, data in (('package-lock.json', lock), ('LICENSE', b'fixture license')):
                        entry = tarfile.TarInfo('LORD.ts-'+lord.REVISION+'/'+name)
                        entry.size = len(data)
                        handle.addfile(entry, io.BytesIO(data))
                npm, gyp = lord.node_tools(node)
                calls = []
                def run(argv, **kwargs):
                    calls.append(argv)
                    self.assertEqual(kwargs['path'], (node.parent,))
                    if argv[0] == '/usr/bin/env':
                        self.assertEqual(argv, ['/usr/bin/env', 'CC=/usr/bin/cc', 'CXX=/usr/bin/c++',
                            str(node), str(gyp), 'rebuild', '--release',
                            '--nodedir='+str(node.parent.parent), '-j1'])
                        self.assertEqual(kwargs['cwd'].name, 'better-sqlite3')
                        native = kwargs['cwd']/'build/Release/better_sqlite3.node'
                        native.parent.mkdir(parents=True)
                        native.write_bytes(b'fixture compiled module')
                    else:
                        self.assertEqual(argv[:4], [str(node), str(npm), 'ci', '--omit=dev'])
                        self.assertIn('--offline', argv)
                        self.assertIn('--ignore-scripts', argv)
                    return 'fixture offline build'
                with patch.object(lord, 'toolchain', return_value='reviewed fixture'), \
                     patch.object(lord, 'LOCK_SHA256', hashlib.sha256(lock).hexdigest()), \
                     patch.object(lord.lord_hook, 'apply'), \
                     patch.object(lord, 'run_offline', side_effect=run):
                    tools = lord.build(output, {'lord-source': archive}, node=node,
                                       node_version=version, dependencies=())
                self.assertEqual(len(calls), 2)
                self.assertEqual(tools['cc'], '/usr/bin/cc')
                self.assertEqual(tools['cxx'], '/usr/bin/c++')
                self.assertEqual(tools['nodedir'], str(node.parent.parent))
                lord.verify_tree(output)

    def test_cache_add_receives_verified_tarball_with_tgz_suffix(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            output = stage/'output'
            output.mkdir()
            data = b'fixture pinned tarball'
            dependency = stage/'npm-000'
            dependency.write_bytes(data)
            integrity = 'sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode()
            url = 'https://example.invalid/fixture.tgz'
            lock = json.dumps({'packages': {'node_modules/fixture': {
                'resolved': url, 'integrity': integrity}}}).encode()
            archive = stage/'lord-source'
            with tarfile.open(archive, 'w') as handle:
                entry = tarfile.TarInfo('LORD.ts-'+lord.REVISION+'/package-lock.json')
                entry.size = len(lock)
                handle.addfile(entry, io.BytesIO(lock))
            calls = []

            def run(argv, **kwargs):
                calls.append(argv)
                self.assertIn('--offline', argv)
                self.assertIn('--ignore-scripts', argv)
                if argv[2:4] == ['cache', 'add']:
                    tarball = Path(argv[4])
                    self.assertEqual(tarball.suffix, '.tgz')
                    self.assertEqual(tarball.read_bytes(), data)
                    self.assertEqual(dependency.read_bytes(), data)
                    return 'cached fixture'
                self.assertEqual(argv[2:4], ['ci', '--omit=dev'])
                raise InstallError('stop before dependency install')

            with patch.object(lord, 'toolchain', return_value='fixture'), \
                 patch.object(lord.lord_hook, 'apply'), \
                 patch.object(lord, 'LOCK_SHA256', hashlib.sha256(lock).hexdigest()), \
                 patch.object(lord, 'TARBALLS', (('node_modules/fixture', url,
                     digest(dependency), integrity, 'MIT'),)), \
                 patch.object(lord, 'run_offline', side_effect=run):
                with self.assertRaisesRegex(InstallError, 'stop before dependency install'):
                    lord.build(output, {'lord-source': archive, 'npm-000': dependency},
                               node=lord.NODE, node_version='v26.8.1')
            self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
