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
                    lord.build(output, {'lord-source': archive, 'npm-000': dependency})
            self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
