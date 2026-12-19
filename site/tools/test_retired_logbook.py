# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Retired contacts leave forwards, never selected audio or stale measurements."""
import json
from pathlib import Path
import tempfile
import unittest
import build
import logbook_catalogue as catalogue


class RetiredLogbookTests(unittest.TestCase):
    def test_fresh_and_reused_builds_retire_contacts_and_preserve_html_routes(self):
        routes = json.loads((build.ROOT/'site/tools/retired-logbook-paths.json').read_text())
        retired = [Path(route).parent.name for route in routes if route.startswith('examples/')]
        data = catalogue.load()
        self.assertIn('2026-09-08-160005-w0lon-vara', retired)
        self.assertFalse(set(retired) & {e['id'] for e in data['entries'] if catalogue.admissible(e)})
        self.assertFalse(any(e['mode']=='Voice' for e in data['entries']))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stale in (False, True):
                with self.subTest(stale=stale):
                    if stale:
                        for route in routes:
                            directory = (root/route).parent
                            directory.mkdir(parents=True, exist_ok=True)
                            (directory/'index.html').write_text('stale contact')
                            if route.startswith('examples/'):
                                (directory/'manifest.json').write_text('stale audio selection')
                                (directory/'events.json').write_text('stale evidence')
                    build.build(root)
                    for route in routes:
                        page = root/route
                        text = page.read_text()
                        if route.startswith('logbook/') and f'<link rel="canonical" href="{build.SITE}{route[:-len("index.html")]}">' in text:
                            continue  # A grown ledger reuses this browse route as a real page.
                        self.assertIn('<meta http-equiv="refresh" content="0; url=/">', text)
                        self.assertIn('location.replace("/")', text)
                        self.assertIn(f'<link rel="canonical" href="{build.SITE}">', text)
                        if route.startswith('examples/'):
                            self.assertEqual([p.name for p in page.parent.iterdir()], ['index.html'])
                    for name in ('logbook.json', 'logbook-build.json', 'sitemap.xml', 'index.html'):
                        text = (root/name).read_text()
                        self.assertFalse(any(item in text for item in retired), name)
                    self.assertNotIn('/logbook/mode/voice/', (root/'sitemap.xml').read_text())
                    self.assertTrue((root/'index.html').is_file())


if __name__ == '__main__':
    unittest.main()
