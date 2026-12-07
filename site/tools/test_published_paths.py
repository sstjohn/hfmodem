# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from pathlib import Path
import tempfile
import unittest
from urllib.error import URLError
import subprocess
import build
import published_paths


class PublishedPaths(unittest.TestCase):
    def test_current_published_sitemap_paths_and_content_types_survive(self):
        # Always try the current public sitemap. The pinned capture keeps this
        # regression meaningful offline, rather than silently skipping it.
        # The standalone run checks the live sitemap; pytest uses the captured
        # inventory because the repository's hermetic guard forbids network.
        live = published_paths.live_inventory() if __name__ == '__main__' else published_paths.baseline()
        paths = {r['path']: r for r in published_paths.baseline()}
        paths.update({r['path']:r for r in live})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);build.build(root)
            self.assertGreaterEqual(published_paths.check(root,list(paths.values())),25)
            for route in ('pactor','pactor-4','vara'):
                self.assertIn('/'+route+'/',paths)

    def test_removed_or_retyped_path_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,'disappeared'):
                published_paths.check(root,[{'path':'/pactor/','content_type':'text/html'}])
            (root/'pactor').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'content type changed'):
                published_paths.check(root,[{'path':'/pactor','content_type':'text/html'}])


if __name__ == "__main__":
    unittest.main()
