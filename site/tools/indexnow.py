# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Submit only the deployed sitemap's own-host URLs to IndexNow."""
import argparse
import ast
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def payload(sitemap):
    # Read the literal without importing the renderer and its Pygments dependency.
    tree = ast.parse((ROOT / 'site/tools/build.py').read_text())
    key, = [ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'INDEXNOW_KEY'
                    for target in node.targets)]
    if not re.fullmatch(r'[0-9a-f]{32}', key):
        raise ValueError('Invalid IndexNow key')
    host = (ROOT / 'site/CNAME').read_text().strip()
    urls = [node.text for node in ET.parse(sitemap).findall(
        '{http://www.sitemaps.org/schemas/sitemap/0.9}url/'
        '{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
    if not urls:
        raise ValueError('Empty sitemap')
    for url in urls:
        parsed = urlsplit(url or '')
        if parsed.scheme != 'https' or parsed.netloc != host or parsed.fragment:
            raise ValueError('Sitemap URL must use the site HTTPS host')
    return {'host': host, 'key': key, 'keyLocation': f'https://{host}/{key}.txt',
            'urlList': urls}


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sitemap', type=Path)
    args = parser.parse_args()
    request = Request('https://api.indexnow.org/indexnow',
                      data=json.dumps(payload(args.sitemap)).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='POST')
    # No redirects or retries: exactly one POST, with no response body in logs.
    try:
        with build_opener(NoRedirects()).open(request, timeout=30) as response:
            print(f'IndexNow HTTP {response.status}')
    except HTTPError as error:
        print(f'IndexNow HTTP {error.code}')
        error.close()
        return 1
    except URLError:
        print('IndexNow request failed')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
