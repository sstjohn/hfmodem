# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Assemble static routes and render reviewed documentation and source references.

Reference inputs are an explicit public inventory. Markdown is escaped before
presentation, source files have line anchors, and compact C2 resources retain
their original bytes.
"""
from pathlib import Path
import argparse
import html
import re
import shutil
import json
import posixpath
from urllib.parse import quote, unquote, urljoin, urlsplit
import references
import accessibility
import logbook_pages
import published_paths

ROOT = Path(__file__).resolve().parents[2]
SITE = 'https://' + (ROOT / 'site/CNAME').read_text().strip() + '/'
# Public ownership token: IndexNow fetches the matching file from the site root.
INDEXNOW_KEY = '7603ce4f7a7cd83c99e9971c5c1536bc'
ROUTES = {'flock-compared.html': 'compared', 'pactor-explained.html': 'pactor',
          'vara-explained.html': 'vara', 'ardop-explained.html': 'ardop',
          'sabir-explained.html': 'sabir',
          'robust-packet-explained.html': 'robust-packet',
          'stanag-explained.html': 'stanag', 'rtty-explained.html': 'rtty',
          'pactor4-explained.html': 'pactor-4'}

PRIMARY_LINKS = (
    ('Logbook', '/'), ('About', '/about/'), ('Start', '/start/'),
    ('Guides', '/compared/'), ('Source', 'https://github.com/sstjohn/hfmodem'),
)
FORWARD = re.compile(r'http-equiv="refresh" content="0; url=([^"]+)"')


def primary_header(route):
    path = '/' + route.removesuffix('index.html')
    section = path.split('/')[1]
    current_section = None
    if section in {'logbook', 'examples'}:
        current_section = '/'
    elif section in ROUTES.values():
        current_section = '/compared/'

    links = []
    for label, href in PRIMARY_LINKS:
        current = ''
        if path == href:
            current = ' aria-current="page"'
        elif current_section == href:
            current = ' aria-current="location"'
        links.append(f'<a href="{href}"{current}>{label}</a>')
    return ('<header class="masthead">'
            '<a class="brand" href="/" aria-label="hfmodem home">hf<span>modem</span></a>'
            '<nav aria-label="Main navigation">' + ''.join(links) + '</nav></header>')


# The visible mode switcher is shared by every guide.
# Source guides retain these same links for offline use.
MODE_GUIDES = (
    ('flock-compared.html', 'Comparison'), ('pactor-explained.html', 'PACTOR'),
    ('pactor4-explained.html', 'PACTOR-4'),
    ('vara-explained.html', 'VARA'), ('ardop-explained.html', 'ARDOP'),
    ('sabir-explained.html', 'sabir'), ('robust-packet-explained.html', 'Robust Packet'),
    ('stanag-explained.html', 'STANAG'), ('rtty-explained.html', 'RTTY / SITOR / NAVTEX'),
)


def mode_navigation(current):
    links = []
    for filename, label in MODE_GUIDES:
        selected = ' aria-current="page"' if filename == current else ''
        links.append(f'<a href="{filename}" data-route="{ROUTES[filename]}"{selected}>{label}</a>')
    return '<nav class="site-nav" aria-label="Modes">' + ''.join(links) + '</nav>'

DOCUMENTS = [('STATUS.md', 'status', 'Status'),
             ('ACCESSIBILITY.md', 'accessibility', 'Accessibility'),
             ('README.md', 'docs', 'Documentation'),
             ('CONSOLE.md', 'console', 'Console and operator tools'),
             ('console-monitor.md', 'monitor', 'Passive monitoring'),
             ('console-hflink.md', 'hflink', 'ALE and selcall console'),
             ('YOUR-RADIO.md', 'your-radio', 'Use your own radio'),
             ('WMHI.md', 'wmhi', 'Winlink Modem Host Interface'),
             ('MAIL.md', 'station-mail', 'Read and send mail'),
             ('console-mail.md', 'mail', 'Winlink mail'),
             ('console-radiopost.md', 'radiopost', 'RadioPost mail'),
             ('CHAT-CHESS.md', 'chess', 'Chess in hfmodem chat'),
             ('CHAT-BATTLESHIP.md', 'battleship', 'Battleship in hfmodem chat'),
             ('BBS.md', 'bbs', 'Classic bulletin board'),
             ('VCHAT-BBS.md', 'bbs-files', 'Chat BBS files'),
             ('REPORT.md', 'report', 'Contact reports'),
             ('protocols/pactor/pactor-payload-cipher.md', 'pactor-cipher', 'PACTOR payload cipher interface'),
             ('protocols/sabir/UPGRADE.md', 'sabir-upgrade', 'Station recognition and modem changes'),
             ('protocols/sabir/STREAMING.md', 'sabir-streaming', 'Sabir PCM transport'),
             ('protocols/sabir/SOUNDING.md', 'sabir-sounding', 'Sabir channel probes'),
             ('protocols/sitor/README.md', 'sitor', 'RTTY, SITOR and NAVTEX references'),
             ('implementation/vara/31-backlog-overs.md', 'vara-backlog', 'VARA backlogged host writes'),
             ('implementation/vara/32-post-grant-ask-u1.md', 'vara-poll', 'VARA poll window after a turn grant')]

GOATCOUNTER = ('<script data-goatcounter="https://hfmodem.goatcounter.com/count" '
               'async src="//gc.zgo.at/count.js"></script>')


NOTICE = ('<aside class="release-notice" aria-label="Experimental prerelease warning">'
          '<p><strong>hfmodem is an experimental prerelease for developers only.</strong></p></aside>')

def reference_inventory(paths):
    """Only reviewed, existing repository files can become reference routes."""
    reviewed = set()
    for source in paths:
        path = Path(source)
        if (path.is_absolute() or '..' in path.parts or path.as_posix() != source
                or not (source.startswith(('docs/', 'packages/', 'tools/', 'evidence/'))
                        or source in {'examples/station.toml', 'README.md', 'ARCHITECTURE.md', 'SECURITY.md', 'RELATED-WORK.md'})
                or not (ROOT / path).resolve().is_relative_to(ROOT)
                or not (ROOT / path).is_file()):
            raise ValueError(f'Invalid public reference: {source}')
        reviewed.add(source)
    return reviewed


REFERENCE_FILES = reference_inventory(json.loads((ROOT / 'site/reference-files.json').read_text()))

# Released reference routes whose sources have since moved; each old route
# keeps a page that forwards to the new one.
MOVED = {f'docs/protocols/{name}': f'docs/implementation/{name}' for name in (
    'bateleur/ALE-HOST.md', 'bateleur/ALE.md', 'bateleur/HOST-API.md', 'bateleur/README.md',
    'bateleur/S5066.md', 'pactor/P3-ADAPTATION.md', 'pactor/console-traffic.md',
    'pactor/pactor2-mail.md', 'robust-packet/link.md', 'robust-packet/station.md',
    'sabir/ONAIR.md', 'sabir/RELEASE-NOTES.md', 'sitor/README.md',
    'vara/22-turnaround-capture.md', 'vara/24-lower-record-recovery.md',
    'vara/25-recovery-diagnostics.md', 'vara/27-nak-scan-deadline.md',
    'vara/28-short-final-nak-retry.md', 'vara/29-low-level-data-nacks.md')}
MOVED['docs/ORIGINAL-MODEMS.md'] = 'docs/implementation/data2g/MODEM.md'
MOVED['packages/hfmodem/hfmodem/shrike/safecomlink.py'] = 'packages/hfmodem/hfmodem/shrike/pchat_unproto.py'
MOVED['packages/hfmodem/hfmodem/kestrel/tx/bw500_pulse.py'] = 'packages/hfmodem/hfmodem/kestrel/tx/tone_pulse.py'


# Search titles and descriptions for the site's own pages, by output route.
METADATA = {
    'index.html': (
        'W9SSJ station logbook · hfmodem',
        'Recorded contacts from W9SSJ. Listen to an exchange and inspect what crossed the air.'
        ),
    'about/index.html': (
        'hfmodem: multimode software modem featuring PACTOR-4',
        'Open-source software modem for HF radio, featuring PACTOR-4: Winlink and RadioPost mail, chat and bulletin boards, with a computer connected to your radio.'),
    'pactor/index.html': (
        'PACTOR 1–4 in hfmodem: waveform, coding and ARQ',
        'How hfmodem’s shrike implements PACTOR-1, -2, -3 and -4: FSK and multicarrier '
        'waveforms, coding and the ARQ cycle.'),
    'pactor-4/index.html': (
        'PACTOR-4 in hfmodem: chirp, spread and QAM packet layouts',
        'Beta PACTOR-4 in hfmodem: chirp, spread and single-carrier PSK '
        'and QAM packets, channel coding, training and symbol layouts.'),
    'vara/index.html': (
        'VARA in hfmodem: MFSK handshake, OFDM data and ARQ',
        'How hfmodem’s kestrel carries VARA at 500, 2300 and 2750 Hz: MFSK link entry, '
        'OFDM payload, turbo coding and session control.'),
    'ardop/index.html': (
        'ARDOP in hfmodem: adaptive FSK, PSK and QAM carriers',
        'How hfmodem’s besra implements ARDOP: 4FSK to 16QAM carriers, protected byte '
        'blocks and acknowledgements, with figures generated from the implementation.'),
    'sabir/index.html': (
        'sabir: an experimental half-duplex HF data protocol',
        'sabir pairs coherent OFDM data with four-tone FSK control: session negotiation, '
        'selective retransmission, turn-taking and the host interface.'),
    'robust-packet/index.html': (
        'Robust Packet in hfmodem: eight-carrier AX.25 for HF',
        'How hfmodem’s brubru carries AX.25 over eight shaped carriers at 200 and 600 '
        'bit/s, with error correction, interleaving and a KISS host interface.'),
    'stanag/index.html': (
        'STANAG 4285, 4529, 4539 and MIL-STD-188-110 in hfmodem',
        'Alpha STANAG and MIL-STD HF waveforms in hfmodem’s bateleur: frame and '
        'constellation geometry, coding and interleavers.'),
    'rtty/index.html': (
        'RTTY, SITOR-B and NAVTEX in hfmodem: framing and decoding',
        'Illustrated guide to ITA2 RTTY framing, SITOR-B seven-unit time diversity and '
        'NAVTEX bulletin decoding in hfmodem.'),
    'compared/index.html': (
        'HF data modes compared: PACTOR, VARA, ARDOP, Mercury and more',
        'Which HF mail or chat mode suits a contact: PACTOR, VARA, ARDOP, Data2G, Mercury, '
        'Aether HF, Robust Packet and Sabir side by side, with widths and speeds.'),
    'examples/index.html': (
        'Recorded HF contacts: PACTOR-3, VARA and ARDOP replays',
        'Replays of real hfmodem contacts over PACTOR-3, VARA and ARDOP: listen to the '
        'audio and inspect each packet’s timing, signal and decoded bytes.'),
    'examples/logbook/index.html': (
        'Recorded Winlink mail logbook: PACTOR-3, VARA and ARDOP',
        'Selected Winlink mail exchanges with WS8EOC, VE1YZ, N5TW, NS0A, W6IDS and WW2MI, '
        'each linked to its recording and packet inspector.'),
    'examples/ardop-receive/index.html': (
        'ARDOP Winlink receive from W6IDS on 40 m: recorded replay',
        'Three Winlink messages received from W6IDS over ARDOP on 40 m, August 26, 2026. '
        'KiwiSDR witness audio with packet-by-packet inspection.'),
    'examples/ardop-send/index.html': (
        'ARDOP Winlink send to WW2MI on 40 m: recorded replay',
        'One Winlink message delivered to WW2MI over ARDOP on 40 m, August 23, 2026, '
        'confirmed by destination receipt. KiwiSDR witness audio and packets.'),
    'examples/pactor3-long/index.html': (
        'PACTOR-3 long-cycle Winlink mail with VE3KPG on 40 m: replay',
        'One Winlink message sent to VE3KPG and one received over PACTOR-3 on 40 m, November 16, '
        '2026, with mail data on long-cycle packets. Three recordings.'),
    'examples/pactor3-receive/index.html': (
        'PACTOR-3 Winlink receive from WS8EOC on 80 m: recorded replay',
        'A complete Winlink message received from WS8EOC over PACTOR-3 on 80 m, October 3, '
        '2026, reaching SL3. Station and remote witness audio, aligned.'),
    'examples/pactor3-send/index.html': (
        'PACTOR-3 Winlink mail with VE1YZ on 40 m: recorded replay',
        'One message sent to VE1YZ and two received over PACTOR-3 on 40 m, September 24, '
        '2026; local transmit reached SL6. Receiver, monitor and witness audio.'),
    'examples/vara-receive/index.html': (
        'VARA Winlink mail with N5TW on 20 m: recorded replay',
        'Two Winlink messages received from N5TW and one sent over VARA BW2300 on 20 m, '
        'September 23, 2026, at L4 both ways. Audio and packet inspection.'),
    'examples/vara-send/index.html': (
        'VARA Winlink send to NS0A on 40 m: recorded replay',
        'One Winlink message sent to NS0A over VARA BW2300 on 40 m, September 27, 2026, '
        'with destination receipt; the session reached L9 both ways.'),
    'console/index.html': (
        'hfmodem console: monitoring, mail, chat, ALE and logbook',
        'The hfmodem operator console: per-mode monitoring, Winlink and RadioPost mail, '
        'CHAT over VARA, voice and CW, ALE, selcall and a replay logbook.'),
    'monitor/index.html': (
        'Passive HF monitoring with the hfmodem console',
        'Decode one HF protocol at a time with hfmodem console monitor. It listens on the '
        'rig’s current dial and never calls, answers or transmits.'),
    'hflink/index.html': (
        '2G ALE and HF selcall with the hfmodem console',
        'Run a 2G ALE station that scans, answers, links and exchanges text, or a '
        'held-channel HF selcall station, from the hfmodem console.'),
    'your-radio/index.html': (
        'Use your own radio · hfmodem',
        'Set up radio control and sound, choose a profile and set the transmit drive in hfmodem.'),
    'wmhi/index.html': (
        'Winlink Modem Host Interface · hfmodem',
        'Enable the experimental WMHI interface between a Winlink mail program and hfmodem.'),
    'station-mail/index.html': (
        'Read and send mail · hfmodem',
        'Read board, CHAT, e-mail, RadioPost and Winlink messages, plan a call and check delivery for each recipient.'),
    'mail/index.html': (
        'Winlink mail · hfmodem',
        'Listen for peer mail, check the inbox and resume interrupted Winlink transfers from the console.'),
    'radiopost/index.html': (
        'RadioPost mail · hfmodem',
        'Set up a RadioPost account, exchange mail with a gateway and answer stations that call you.'),
    'chess/index.html': (
        'Chess in hfmodem chat · hfmodem',
        'Invite another CHAT station and play chess on the board or in a terminal.'),
    'battleship/index.html': (
        'Battleship in hfmodem chat · hfmodem',
        'Place ships and play Battleship with another CHAT station.'),
    'bbs/index.html': (
        'Classic bulletin board · hfmodem',
        'Connect to a station bulletin board, read messages and play text games over the radio.'),
    'bbs-files/index.html': (
        'Chat BBS files · hfmodem',
        'Download files or serve a directory over CHAT using VARA, PACTOR or ARDOP.'),
    'report/index.html': (
        'Contact reports · hfmodem',
        'Save a contact recording, log and settings in one file with hfmodem report.'),
    'pactor-cipher/index.html': (
        'PACTOR payload cipher interface · hfmodem',
        'Register a Python plug-in that supplies a PACTOR payload cipher for both stations.'),
    'sabir-upgrade/index.html': (
        'Station recognition and modem changes · hfmodem',
        'How two hfmodem stations recognize each other and choose a modem using channel probes.'),
    'sabir-streaming/index.html': (
        'Sabir PCM transport · hfmodem',
        'Exchange 48 kHz samples with the Sabir modem and collect received application bytes.'),
    'sabir-sounding/index.html': (
        'Sabir channel probes · hfmodem',
        'Measure a radio path and find out which modems the other station runs before calling.'),
    'sitor/index.html': (
        'RTTY, SITOR and NAVTEX references · hfmodem',
        'Find the SITOR-A protocol, character code tables and receiver limits for radiotelex and NAVTEX.'),
    'vara-backlog/index.html': (
        'VARA backlogged host writes · hfmodem',
        'How VARA queues host writes and combines data into full overs after rate selection.'),
    'vara-poll/index.html': (
        'VARA poll window after a turn grant · hfmodem',
        'How long a VARA responder waits for the caller’s poll before requesting the turn.'),
    'docs/index.html': (
        'hfmodem documentation: operator guides and protocol references',
        'Index of hfmodem operator guides, protocol references and recorded results, with '
        'each mode’s release status and implementation.'),
    'status/index.html': (
        'hfmodem status: where each mode stands',
        'Which hfmodem modes are beta, alpha or experimental, what each has been tested '
        'with on the air, on recordings and in simulation, and their limits.'),
    'accessibility/index.html': (
        'hfmodem website accessibility: WCAG 2.2 AA',
        'How the hfmodem website targets WCAG 2.2 Level AA for screen readers, speech '
        'input, keyboards and switches, with optional audio throughout.'),
}


# Explicit page descriptions take precedence over catalogue defaults.
METADATA = logbook_pages.metadata() | METADATA


def page_route(path, home):
    return path.resolve().relative_to((path.parent / home).resolve()).as_posix()


def page_url(route):
    return SITE + quote(route.removesuffix('index.html'))


def describe(text, route):
    if route not in METADATA:
        return text
    title, description = (html.escape(value, quote=True) for value in METADATA[route])
    text = re.sub(r'<meta name="description"[^>]*>\n?', '', text, count=1)
    return re.sub(r'<title>[\s\S]*?</title>', lambda _: f'<title>{title}</title>\n'
                  f'<meta name="description" content="{description}">', text, count=1)


def canonical(route, text):
    # A forwarding page names its destination; every other page names itself.
    url = page_url(route)
    if forward := FORWARD.search(text):
        url = urljoin(url, html.unescape(forward[1]))
    return '<link rel="canonical" href="' + html.escape(url, quote=True) + '">'


def write_page(path, text, home='./', *, homepage=False, secret_door=True, addressed=True):
    route = page_route(path, home) if addressed else path.name
    # The warning also reaches guides opened directly rather than via the home page.
    # Replace any older notice with the current warning.
    text = re.sub(r'<aside class="release-notice"[^>]*>[\s\S]*?</aside>', '', text)
    text = re.sub(r'<p class="release-demonstration">[\s\S]*?</p>', '', text)
    notice = NOTICE
    if homepage:
        notice = notice.replace('</strong>', ' Do not rely on it for any purpose, '
                                'especially emergency communications.</strong>')
    if not FORWARD.search(text):
        notice += primary_header(route)
        text = text.replace('</title>', '</title>\n<link rel="stylesheet" href="/navigation.css">', 1)
    if 'class="release-notice"' not in text:
        if re.search(r'<body\b[^>]*>', text):
            text = re.sub(r'(<body\b[^>]*>)', r'\1' + notice, text, count=1)
        elif '</head>' in text:
            text = text.replace('</head>', '</head><body>' + notice, 1)
        else:
            text = text.replace('<header', '<body>' + notice + '<header', 1)
    if 'href="release-notice.css"' not in text:
        text = text.replace('</title>', '</title>\n<link rel="stylesheet" href="' + home + 'release-notice.css">', 1)
    if secret_door:
        # Relative to this module, the hidden route works at any site mount path.
        script = '<script type="module" src="' + home + 'js/secret-desk.mjs"></script>'
        text = text.replace('</body>', script + '</body>') if '</body>' in text else text + script
    text = accessibility.enhance(text, home, shortcuts=secret_door)
    head = GOATCOUNTER
    if addressed:
        text = describe(text, route)
        head = canonical(route, text) + '\n' + head
    # Some guides omit the optional head/body tags; every page has a title.
    path.write_text(text.replace('</title>', '</title>\n' + head, 1))


# Shared attribution and license notice for the published pages.
MARK = '<!--colophon-->'
COLOPHON = ('<a class="brand" href="{home}">hf<span>modem</span></a>'
            '<p>© 2026 Saul St John (W9SSJ) · Code and software documentation: '
            'AGPL-3.0-only · Protocol descriptions and site: '
            '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>'
            '<nav aria-label="Project links">'
            '<a href="mailto:hfmodem@ssj.lol">hfmodem@ssj.lol</a> · '
            '<a href="{home}accessibility/">Accessibility</a> · '
            '<a href="https://github.com/sstjohn/hfmodem">Source ↗</a> · '
            '<a href="https://github.com/sstjohn/hfmodem/issues">Issues ↗</a> · '
            '<a href="https://github.com/sstjohn/hfmodem/blob/main/SECURITY.md">'
            'Security ↗</a></nav>')

MISSING = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Page not found — hfmodem</title>
<meta name="description" content="No page is published at this address on the hfmodem site.">
<meta name="robots" content="noindex">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="/style.css"></head><body>
<main class="wrap document">
<h1>Not found</h1>
<p>There’s nothing at this address. <a href="/">Back to hfmodem</a></p>
</main>
<footer class="wrap">{colophon}</footer></body></html>'''


DOWNLOADS = ('.z', '.png')


def reference_route(source):
    source = Path(source)
    for filename, route, _ in DOCUMENTS:
        if source == Path('docs') / filename:
            return Path(route) / 'index.html'
    if source.parent == Path('docs/viz') and source.name in ROUTES:
        return Path(ROUTES[source.name]) / 'index.html'
    return archive_route(source)


def archive_route(source):
    source = Path(source)
    if source.name == 'README.md':
        return Path('reference') / source.parent / 'index.html'
    if source.suffix in DOWNLOADS:
        return Path('reference') / source
    return Path('reference') / source.with_suffix(source.suffix + '.html' if source.suffix != '.md' else '.html')


# Public downloads linked by the evidence index. Keep the source audio single-copy.
EVIDENCE_DOWNLOADS = (
    'evidence/vara-mail-0918/provenance.json',
    'evidence/vara-mail-0918/audio/20260918T154839Z-W9SSJ-tap.wav',
    'evidence/pactor4-ve3kpg-0929/provenance.json',
    'evidence/pactor4-ve3kpg-0929/audio/receiver.flac',
)
RECORDING_FILES = ('audio/vara-ofdm-k5dat-0930.flac', 'vara-ofdm-k5dat-0930.json')


def link(target, source='docs/README.md', page='docs/index.html'):
    if urlsplit(target).scheme or target.startswith(('#', '//')):
        return target
    path, mark, fragment = target.partition('#')
    candidate = (ROOT / source).parent.joinpath(unquote(path)).resolve()
    if candidate.is_dir():
        candidate /= 'README.md'
    if not candidate.is_relative_to(ROOT):
        return None
    rel = candidate.relative_to(ROOT).as_posix()
    if rel in EVIDENCE_DOWNLOADS:
        return posixpath.relpath(rel, Path(page).parent.as_posix()) + (mark + fragment if mark else '')
    if (rel.startswith('site/examples/') or rel in {'site/recordings/' + name for name in RECORDING_FILES}) and candidate.is_file():
        dest = posixpath.relpath(Path(rel).relative_to('site').as_posix(), Path(page).parent.as_posix())
        return dest.removesuffix('index.html') + (mark + fragment if mark else '')
    if rel not in REFERENCE_FILES and not (candidate.parent == ROOT / 'docs/viz' and candidate.name in ROUTES):
        return None
    dest = reference_route(rel)
    result = posixpath.relpath(dest.as_posix(), Path(page).parent.as_posix())
    if dest.name == 'index.html':
        result = result.removesuffix('index.html')
    return result + (mark + fragment if mark else '')


def inline(text):
    # Tokenise before escaping so code and link contents are never parsed twice.
    parts = re.split(r'(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*)', text)
    out = []
    for part in parts:
        if part.startswith('`'):
            out.append('<code>' + html.escape(part[1:-1]) + '</code>')
        elif part.startswith('**'):
            out.append('<strong>' + html.escape(part[2:-2]) + '</strong>')
        elif m := re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)', part):
            target = link(m[2])
            out.append(f'<a href="{html.escape(target, quote=True)}">{html.escape(m[1])}</a>' if target else html.escape(m[1]))
        else:
            out.append(html.escape(part))
    return ''.join(out)


def public_markdown(text):
    """Drop comment lines, such as licence headers, outside fenced code."""
    out = []
    fenced = False
    for line in text.splitlines():
        if re.match(r'\s*(```|~~~)', line):
            fenced = not fenced
        if fenced or not re.fullmatch(r'\s*<!--.*-->\s*', line):
            out.append(line)
    return '\n'.join(out)


def markdown(text):
    out = []
    # Dropped comment lines can leave several blank lines between visible blocks.
    blocks = []
    for part in re.split(r'(?m)(^```[^\n]*\n[\s\S]*?^```[ \t]*$)', text.strip()):
        if part.startswith('```'):
            blocks.append(part)
        else:
            blocks.extend(block for block in re.split(r'\n(?:[ \t]*\n)+', part.strip()) if block)
    for block in blocks:
        lines = block.splitlines()
        if block.startswith('```'):
            assert len(lines) >= 2 and lines[-1].strip() == '```', 'Unclosed fenced code'
            language = lines[0][3:].strip()
            assert re.fullmatch(r'[\w+-]*', language), 'Invalid code language'
            label = f' class="language-{language}"' if language else ''
            out.append('<pre><code' + label + '>' + html.escape('\n'.join(lines[1:-1])) + '</code></pre>')
        elif m := re.fullmatch(r'(#{1,3}) (.+)', block):
            level, title = len(m[1]), m[2]
            slug = re.sub(r'[^\w -]', '', title.lower()).replace(' ', '-')
            out.append(f'<h{level} id="{slug}">{inline(title)}</h{level}>')
        elif lines[0].startswith('|'):
            rows = [[inline(cell.strip()) for cell in row.strip('|').split('|')] for row in lines]
            assert re.fullmatch(r'[| :\-]+', lines[1]), 'Table needs a separator'
            out.append('<div class="table-scroll"><table><thead><tr>' + ''.join('<th scope="col">'+c+'</th>' for c in rows[0]) + '</tr></thead><tbody>')
            out.extend('<tr>'+''.join('<td>'+c+'</td>' for c in row)+'</tr>' for row in rows[2:])
            out.append('</tbody></table></div>')
        elif all(line.lstrip().startswith(('- ', '* ')) for line in lines):
            items = [inline(line.lstrip()[2:].strip()) for line in lines]
            out.append('<ul>' + ''.join('<li>' + item + '</li>' for item in items) + '</ul>')
        else:
            assert not re.match(r'\s*(?:[-*>] |\d+\. |```)', block), 'Unsupported Markdown block'
            out.append('<p>'+inline(' '.join(lines))+'</p>')
    return '\n'.join(out)


def resolve(target, source, page, fragments):
    href = link(target, source, page)
    if href is None:
        raise ValueError(f'Unresolved link in {source} ({page}): {target}')
    url = urlsplit(href)
    if url.fragment and not (url.scheme or url.netloc):
        dest = Path(page).parent / url.path if url.path else Path(page)
        fragments.append((source, target, dest, unquote(url.fragment)))
    return href



def build(output):
    fragments = []
    output.mkdir(parents=True, exist_ok=True)
    for name in ('style.css', 'navigation.css', 'release-notice.css', 'favicon.svg', 'CNAME', 'accessibility.css'):
        shutil.copyfile(ROOT / 'site' / name, output / name)
    shutil.copytree(ROOT / 'site/js', output / 'js', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('.*', '__pycache__'))
    recordings = output / 'recordings'
    (recordings / 'audio').mkdir(parents=True, exist_ok=True)
    for name in RECORDING_FILES:
        shutil.copyfile(ROOT / 'site/recordings' / name, recordings / name)
    for source in EVIDENCE_DOWNLOADS:
        target = output / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    shutil.copyfile(ROOT / 'docs/viz/guide.css', output / 'guide.css')
    index = logbook_pages.home((ROOT / 'site/index.html').read_text(), logbook_pages.public_rows())
    colophon = COLOPHON.format(home='./').replace(
        'Saul St John', '<a href="https://ssj.lol/" rel="author">Saul St John</a>', 1)
    write_page(output / 'index.html', index.replace(MARK, colophon), homepage=True)
    for route in ('about','start'):
        target = output / route / 'index.html'
        target.parent.mkdir(exist_ok=True)
        write_page(target, (ROOT / 'site' / route / 'index.html').read_text().replace(MARK, COLOPHON.format(home='../')), '../')
    examples = output / 'examples' 
    shutil.copytree(ROOT / 'site/examples', examples, dirs_exist_ok=True)
    for page in examples.rglob('*.html'):
        if page.parent.parent==examples/'logbook':
            continue  # Catalogue entries are regenerated below from the same template.
        home = '../' * (len(page.relative_to(output).parts) - 1)
        text = page.read_text()
        if page.parent.parent==examples and (page.parent/'manifest.json').is_file() and 'id="workspace"' in text:
            logbook_pages.exchange.compact(page.parent)
            manifest = json.loads((page.parent/'manifest.json').read_text())
            entry = next((e for e in logbook_pages.catalogue.load()['entries'] if e.get('replay')==page.parent.name), None)
            if entry is not None:
                manifest = logbook_pages.manifest_for(entry)
            if entry is None:
                entry = dict(id=page.parent.name, peer=manifest['call'], mode=manifest['protocol'],
                             band=f"{manifest['session']['band_m']} m", started_utc=manifest['started_utc'],
                             replay=page.parent.name, label=manifest['comparison']['original_summary'])
            caption = re.search(r'<p class="example-caption">.*?</p>', text)
            text = logbook_pages.exchange.render(entry, manifest,
                replay_base=f'/examples/{page.parent.name}/', supplement=caption[0] if caption else '')
        write_page(page, text.replace(MARK, COLOPHON.format(home=home)), home)
    # Explicit reviewed public assets only; the moving frontend workspace
    # is never read by the site build.
    demo = output / 'demo'
    shutil.copytree(ROOT / 'site/demo', demo, dirs_exist_ok=True)
    for page in demo.rglob('*.html'):
        home = '../' * (len(page.relative_to(output).parts) - 1)
        write_page(page, page.read_text().replace(MARK, COLOPHON.format(home=home)),
                   home, secret_door=False)
    deep = COLOPHON.format(home='../')
    for filename, route in ROUTES.items():
        text = (ROOT / 'docs/viz' / filename).read_text()
        text = text.replace('</title>', '</title>\n<link rel="icon" href="../favicon.svg" type="image/svg+xml">', 1)
        text = text.replace('href="guide.css"', 'href="../guide.css"')
        # Keep the offline guide heading in its source and use the published
        # masthead as the banner above the mode links and contents disclosure.
        guide_start = '' if '</head>' in text else '</head>'
        text = re.sub(
            r'<header class="site-header">\s*<div class="site-header-inner">\s*'
            r'<div class="site-heading">.*?</div>(.*?)</header>',
            guide_start + r'<div class="site-header"><div class="site-header-inner">\1</div>',
            text, count=1, flags=re.S)
        text, nav_count = re.subn(r'<nav class="site-nav"[^>]*>.*?</nav>',
                                 lambda _: mode_navigation(filename), text, count=1, flags=re.S)
        if nav_count != 1:
            raise ValueError(f'Missing shared mode navigation in {filename}')
        for sibling, destination in ROUTES.items():
            text = text.replace(f'href="{sibling}"', f'href="../{destination}/"')
        text = text.replace('href="/"', 'href="../"')
        text = text.replace('href="../README.md">Documentation', 'href="../docs/">Documentation')
        text = text.replace('href="../STATUS.md', 'href="../status/')
        def guide_reference(match):
            target = resolve(match[1], 'docs/viz/'+filename, route+'/index.html', fragments)
            return 'href="'+html.escape(target, quote=True)+'"'
        text = re.sub(r'href="((?:\.\./protocols/[^"]+|(?:\.\./)+[^" ]+\.(?:py|md|json)(?:#[^" ]*)?))"', guide_reference, text)
        # Inside the page's own footer, and inside its wrapper where it has one,
        # so the colophon inherits that page's fine print and gutters.
        close = '</div></footer>' if '</div></footer>' in text else '</footer>'
        text = text.replace(close, f'<div>{deep}</div>{close}')
        (output / route).mkdir(exist_ok=True)
        write_page(output / route / 'index.html', text, '../')
    for filename, route, title in DOCUMENTS:
        body = references.markdown(public_markdown((ROOT / 'docs' / filename).read_text()),
                                   lambda target: resolve(target, 'docs/'+filename, route+'/index.html', fragments))
        text = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{title} — hfmodem</title>
<link rel="icon" href="../favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="../style.css"></head><body>
<a class="skip" href="#main">Skip to content</a>
<main id="main" class="wrap document">{body}</main>
<footer class="wrap">{deep}</footer></body></html>'''
        (output / route).mkdir(exist_ok=True)
        write_page(output / route / 'index.html', text, '../')
    # GitHub Pages serves this at every missing URL, at any depth, so its links
    # are root-absolute and it claims no address of its own.
    write_page(output / '404.html', MISSING.format(colophon=COLOPHON.format(home='/')),
               '/', addressed=False)
    primary = {('docs/'+name) for name, _, _ in DOCUMENTS} | {('docs/viz/'+name) for name in ROUTES}
    for source in sorted(REFERENCE_FILES - primary):
        page = reference_route(source)
        if Path(source).suffix in DOWNLOADS:
            (output / page).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, output / page)
            continue
        title = Path(source).name
        raw = (ROOT / source).read_text()
        if source.endswith('.md'):
            body = references.markdown(public_markdown(raw), lambda target: resolve(target, source, page.as_posix(), fragments))
        else:
            body = '<h1>'+html.escape(title)+'</h1>'+references.listing(title, raw)
        # Every reference source ships unchanged in the public repository, so
        # only the site's own pages are indexed.
        write_reference(output, page, source, body,
                        '<meta name="description" content="'+html.escape(source)
                        +' as published in the hfmodem source tree.">'
                        '<meta name="robots" content="noindex">')
    for old, new in MOVED.items():
        page = archive_route(old)
        target = html.escape(posixpath.relpath(reference_route(new).as_posix(), page.parent.as_posix())
                             .removesuffix('index.html'), quote=True)
        write_reference(output, page, new,
                        f'<p>This page moved to <a href="{target}">{html.escape(new)}</a>.</p>',
                        f'<meta http-equiv="refresh" content="0; url={target}">'
                        f'<script>location.replace({json.dumps(target)} + location.hash)</script>')
    shutil.copyfile(ROOT / "site/logbook.css", output / "logbook.css")
    (output/'js/logbook/recording.mjs').unlink(missing_ok=True)
    logbook_pages.build_entries(output, write_page)
    logbook_pages.write_spectra(output)
    logbook_pages.build_indexes(output, write_page, logbook_pages.public_rows())
    # Preserve retired HTML addresses with the site's existing forwarding format.
    for route in json.loads((ROOT / 'site/tools/retired-logbook-paths.json').read_text()):
        page = output / route
        if page.exists():
            continue  # A later catalogue may legitimately reuse a browse route.
        write_reference(output, Path(route), 'Station logbook',
                        '<p>This entry was retired. <a href="/">Station logbook</a>.</p>',
                        '<meta http-equiv="refresh" content="0; url=/">'
                        '<script>location.replace("/")</script>')
    for source, target, dest, fragment in fragments:
        path = output / dest
        if path.is_dir():
            path /= 'index.html'
        if not path.is_file() or f'id="{html.escape(fragment)}"' not in path.read_text():
            raise ValueError(f'Unresolved fragment in {source}: {target}')
    published_paths.check(output, published_paths.baseline())
    (output / 'llms.txt').write_text('# hfmodem documentation\n\n' + ''.join(
        f'- [{title}]({SITE}{route}/)\n' for _, route, title in DOCUMENTS))
    write_sitemap(output)
    (output / f'{INDEXNOW_KEY}.txt').write_text(INDEXNOW_KEY)
    logbook_pages.inventory(output)


def write_sitemap(output):
    """List each page that names itself canonical and allows indexing.

    No lastmod: release exports carry no per-page history, and a build time
    would claim every page changed on every deploy.
    """
    root = output.resolve()
    urls = []
    for page in sorted(root.rglob('*.html')):
        text = page.read_text()
        url = page_url(page.relative_to(root).as_posix())
        if (f'<link rel="canonical" href="{html.escape(url, quote=True)}">' in text
                and not re.search(r'<meta name="robots" content="[^"]*noindex', text)):
            urls.append(url)
    (output / 'sitemap.xml').write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + ''.join(f'<url><loc>{html.escape(url)}</loc></url>\n' for url in sorted(urls))
        + '</urlset>\n')
    (output / 'robots.txt').write_text(f'User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n')


def write_reference(output, page, title, body, head=''):
    home = '../' * (len(page.parts)-1)
    text = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>'+html.escape(title)+' · hfmodem</title>'+head+
            '<link rel="stylesheet" href="'+home+'style.css"></head><body>'
            '<main class="wrap document">'+body+'</main><footer class="wrap">'+
            COLOPHON.format(home=home)+'</footer></body></html>')
    (output / page).parent.mkdir(parents=True, exist_ok=True)
    write_page(output / page, text, home)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '_site')
    build(parser.parse_args().output)
