# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Refresh the home page, /about/ and named contact pages in an existing build."""
import argparse
import json
import shutil
from pathlib import Path

import build
import logbook_pages

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('contacts', nargs='*')
args = parser.parse_args()
site = build.ROOT / 'site'
for name in ('style.css', 'navigation.css', 'logbook.css', 'release-notice.css',
             'accessibility.css', 'examples/viewer.css'):
    shutil.copyfile(site / name, args.output / name)
shutil.copytree(site / 'js', args.output / 'js', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.*'))
rows = logbook_pages.public_rows()
logbook_pages.write_spectra(args.output)
(args.output / 'logbook.json').write_text(json.dumps(rows, separators=(',', ':')) + '\n')
colophon = build.COLOPHON.format(home='./').replace(
    'Saul St John', '<a href="https://ssj.lol/" rel="author">Saul St John</a>', 1)
home = logbook_pages.home((site / 'index.html').read_text(), rows)
build.write_page(args.output / 'index.html', home.replace(build.MARK, colophon), homepage=True)
build.write_page(args.output / 'about/index.html',
                 (site / 'about/index.html').read_text().replace(build.MARK, build.COLOPHON.format(home='../')), '../')
entries = {entry['id']: entry for entry in logbook_pages.catalogue.load()['entries']}
for name in args.contacts:
    entry = entries[name]
    manifest = logbook_pages.manifest_for(entry)
    target = args.output / 'examples/logbook' / name
    supplement = logbook_pages.content_html(entry, target) if entry.get('content') else ''
    text = logbook_pages.exchange.render(entry, manifest, banner=logbook_pages.banner(entry, manifest),
        replay_base=f"/examples/{entry['replay']}/" if entry.get('replay') else './', supplement=supplement)
    build.write_page(target / 'index.html', text, '../../../')
