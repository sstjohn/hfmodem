# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fail closed when a published address disappears or changes representation type."""
from concurrent.futures import ThreadPoolExecutor
import json
import mimetypes
import subprocess
from pathlib import Path
from urllib.error import URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

BASELINE = Path(__file__).with_name('published-paths.json')
SITEMAP = 'https://hfmodem.ssj.lol/sitemap.xml'


def urls(xml):
    result = [n.text for n in ET.fromstring(xml).iter('{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
    if not result or any(urlsplit(u).netloc != 'hfmodem.ssj.lol' for u in result):
        raise ValueError('Invalid published sitemap')
    return result


def live_inventory():
    published = urls(subprocess.run(['curl','-fsS','--max-time','15',SITEMAP],check=True,capture_output=True).stdout)
    def inspect(url):
        response = subprocess.run(['curl','-fsSI','--max-time','15',url],check=True,capture_output=True,text=True).stdout
        types = [line.split(':',1)[1].strip().split(';')[0] for line in response.splitlines() if line.lower().startswith('content-type:')]
        if not types:
            raise ValueError('Published response omitted its content type')
        return {'path': urlsplit(url).path, 'content_type': types[-1]}
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(inspect, published))


def check(output, inventory):
    for row in inventory:
        path = unquote(row['path'])
        candidate = (output / path.lstrip('/')).resolve()
        if not candidate.is_relative_to(output.resolve()):
            raise ValueError('Published path escapes output')
        if candidate.is_dir():
            candidate /= 'index.html'
        if not candidate.is_file():
            raise ValueError(f'Published path disappeared: {path}')
        content_type = mimetypes.guess_type(candidate.name)[0] or 'application/octet-stream'
        if content_type != row['content_type']:
            raise ValueError(f'Published content type changed: {path}: {content_type} != {row["content_type"]}')
        if content_type == 'text/html' and not '<html' in candidate.read_text().lower():
            raise ValueError(f'Published HTML became a placeholder: {path}')
    return len(inventory)


def baseline():
    return json.loads(BASELINE.read_text())['paths']
