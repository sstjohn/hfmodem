# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The conversation that turns a contact into a report: a line in, lines out.

A terminal, a chat window and a script all drive the same one.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

from hfmodem import __version__
from . import bundle
from .contacts import recent, station_config
from .gather import gather, staging

ISSUES = 'https://github.com/sstjohn/hfmodem/issues'
#: The most the issue page takes as one attachment.
ATTACHMENT = 25 * bundle.MB
#: For a report too large to attach. docs/REPORT.md says the same.
LARGE_REPORTS = 'Open the issue without it, say its size, and ask how to share it.'
SHOWN = 12


def issues_page():
    from importlib.metadata import PackageNotFoundError, metadata
    try:
        urls = metadata('hfmodem').get_all('Project-URL') or []
    except PackageNotFoundError:
        return ISSUES
    return next((url.partition(',')[2].strip() for url in urls if url.startswith('Issues,')), ISSUES)


def size_text(size):
    return f'{size / bundle.MB:.1f} MB' if size >= bundle.MB else f'{max(1, round(size / 1024))} KB'


def setting_lines(value, name=''):
    """Settings as `name value`, leaving out what is unset."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from setting_lines(item, f'{name} {key}'.strip())
    elif value not in (None, '', [], {}):
        yield f'{name} {value}'.strip()


def default_folder():
    downloads = Path.home() / 'Downloads'
    return downloads if downloads.is_dir() else Path.home()


def show(path):
    """Hand a file to the desktop; False where there is none to hand it to."""
    try:
        if os.name == 'nt':
            os.startfile(path)
            return True
        if sys.platform != 'darwin' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            return False
        opener = 'open' if sys.platform == 'darwin' else 'xdg-open'
        return subprocess.run([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def listing(contacts, say):
    for number, contact in enumerate(contacts[:SHOWN], 1):
        say(f'{number:>3}  {contact.line}')


class Dialogue:
    """`say` receives each line; `answer` takes the operator's and returns False once finished."""

    HELP = ('Enter saves it.  A number leaves that item out, or puts it back.  '
            'open NUMBER shows an item.  settings lists them all.  text gives the log in full.  cancel stops.')

    def __init__(self, say, *, root=None, number=None, config=None, output=None, small=False):
        self.say, self.output, self.small = say, output, small
        self.config = station_config() if config is None else config
        self.contacts = recent(root, self.config)
        self.saved = self.gathered = self.said = self.offered = None
        self.number = number
        self._folder = None

    @property
    def prompt(self):
        if self.offered:
            return 'Save the smaller one too? Enter saves it, no stops. '
        return 'What did you expect, and what happened? ' if self.said is None else 'Save the report? '

    def start(self):
        if not self.contacts:
            self.say('No contacts are recorded on this computer.')
            return False
        if self.number is None:
            self.number = next((n for n, c in enumerate(self.contacts, 1) if c.failed),
                               next((n for n, c in enumerate(self.contacts, 1) if not c.running), 1))
        if not 1 <= self.number <= len(self.contacts):
            self.say(f'There is no contact {self.number}. `hfmodem report --list` shows them.')
            return False
        self.say('Recent contacts:')
        listing(self.contacts, self.say)
        self.say('')
        self.say(f'This report is about contact {self.number}: {self.contact.station or "no callsign"}, '
                 f'{self.contact.mode_name}, {self.contact.ending}.')
        self.say('For another one, answer with its number.')
        return True

    @property
    def contact(self):
        return self.contacts[self.number - 1]

    def answer(self, line):
        line = line.strip()
        if self.offered:
            if line.lower() in ('', 'yes', 'y', 'save', 'small'):
                self._take_smaller()
            return False
        if line.lower() in ('cancel', 'quit', 'q'):
            self.say('Nothing was saved.')
            return False
        if self.said is None:
            if line.isdecimal():
                if 1 <= int(line) <= len(self.contacts):
                    self.number = int(line)
                    self.say(f'Now contact {line}: {self.contact.line}')
                else:
                    self.say(f'There is no contact {line}.')
                return True
            self.said = line
            self.collect()
            return True
        return self._review(line)

    def collect(self, include_texts=False):
        self.close()
        dropped = {item.name for item in self.gathered.items if not item.kept} if self.gathered else set()
        self.say('Collecting the recording and records...')
        self._folder = staging()
        self.gathered = gather(self.contact, self._folder.name, include_texts=include_texts, config=self.config,
                               small=self.small)
        for item in self.gathered.items:
            item.kept = item.name not in dropped
        self.describe()

    def describe(self):
        say, found = self.say, self.gathered
        say('')
        say('The report will hold:')
        for number, item in enumerate(found.items, 1):
            note = f' ({item.note})' if item.note else ''
            say(f'{number:>3}  {size_text(item.size):>8}  {item.title}{note}'
                + ('' if item.kept else '   -- LEFT OUT'))
        say(f'     {size_text(self.size):>8}  in all, before packing')
        self._settings(full=False)
        if found.missing:
            say('')
            say('Not in it, because it was not recorded:')
            for line in found.missing:
                say('  ' + line)
        say('')
        say('A recording holds everything that was sent on the air, message texts included.')
        if found.include_texts:
            say('The log and events are in full: message texts, mail addresses, attachment names and your exact '
                'locator ARE in them. `text` takes them out.')
        else:
            say('The log and events hold listed facts only: callsigns of stations you heard, frequencies, times and '
                'measurements. Anything else is given by its length. `text` puts them in full.')
        say('Passwords, keys and adapter serial numbers are taken out either way.')
        say('What you type as an answer goes in as written.')
        say(self.HELP)

    def _settings(self, full):
        """The settings by group; the long groups, which list every reading of the radio, only on request."""
        self.say('')
        self.say('Settings in it:')
        for when, groups in self.gathered.settings.items():
            for name, value in groups.items():
                lines = list(setting_lines(value))
                if not lines:
                    continue
                shown = '; '.join(lines) if full or len(lines) <= 12 else f'{len(lines)} values; `settings` shows them'
                for line in textwrap.wrap(f'{name.replace("_", " ")} ({when}): {shown}', 96,
                                          initial_indent='  ', subsequent_indent='    '):
                    self.say(line)

    @property
    def size(self):
        return sum(item.size for item in self.gathered.items if item.kept)

    def _review(self, line):
        word, _, rest = line.lower().partition(' ')
        items = self.gathered.items
        if line == '' or word in ('save', 'yes', 'y'):
            return self.save()
        if word == 'text':
            self.collect(not self.gathered.include_texts)
        elif word == 'settings':
            self._settings(full=True)
        elif word.isdecimal() and 1 <= int(word) <= len(items):
            item = items[int(word) - 1]
            item.kept = not item.kept
            self.say(f'{item.title}: {"in the report" if item.kept else "left out"}. '
                     f'Now {size_text(self.size)}.')
        elif word == 'open' and rest.isdecimal() and 1 <= int(rest) <= len(items):
            path = Path(self._folder.name) / items[int(rest) - 1].name
            self.say('Opened.' if show(path) else f'Open this file to see it: {path}')
        else:
            self.say(self.HELP)
        return True

    def save(self):
        """Write the report; True when the operator has a smaller one to decide on."""
        contact = self.contact
        self.saved = self._write(self.gathered, self._target('-small' if self.small else ''), self.small)
        size = self.saved.stat().st_size
        self.say('')
        self.say(f'Saved: {self.saved}  ({size_text(size)})')
        self.say('It is an ordinary zip file; open it to see what is inside.')
        self.say(f'Nothing has been uploaded. To send it, open a new issue at {issues_page()} and attach the file.')
        self.say('That page is public: anybody can read what you attach.')
        if size <= ATTACHMENT:
            return False
        self.say(f'The page takes files up to {size_text(ATTACHMENT)}, so this one is too large to attach.')
        if self.small or not any(item.kept and item.name.startswith('audio/') for item in self.gathered.items):
            self.say(LARGE_REPORTS)
            return False
        self.say('Making a smaller one...')
        with staging() as folder:
            reduced = gather(contact, folder, include_texts=self.gathered.include_texts, config=self.config, small=True)
            dropped = {Path(item.name).stem for item in self.gathered.items if not item.kept}
            for item in reduced.items:
                item.kept = Path(item.name).stem not in dropped
            self.offered = self._write(reduced, Path(self._folder.name) / 'smaller.zip', True)
        size = self.offered.stat().st_size
        self.say(f'A smaller report, whose only recording is what your radio heard during the contact itself, '
                 f'is {size_text(size)}. It is compressed without loss.')
        if size > ATTACHMENT:
            self.say(f'That is too large to attach as well. {LARGE_REPORTS}')
            self.offered = None
            return False
        return True

    def _target(self, suffix=''):
        if self.output:
            return Path(self.output)
        contact = self.contact
        name = '-'.join(filter(None, (f'hfmodem-report-{contact.started:%Y%m%dT%H%M%SZ}', contact.public_mode,
                                      contact.public_station.replace('/', '-')))) + suffix
        target, tries = default_folder() / f'{name}.zip', 1
        while target.exists():
            tries += 1
            target = target.with_name(f'{name}-{tries}.zip')
        return target

    def _take_smaller(self):
        full = self.saved
        target = full.with_name(f'{full.stem}-small{full.suffix}') if self.output else self._target('-small')
        shutil.move(self.offered, target)
        self.saved, self.offered = target, None
        self.say(f'Saved: {target}  ({size_text(target.stat().st_size)})')
        self.say(f'Attach this one. The full report is still at {full}')

    def _write(self, found, target, small):
        contact, folder = self.contact, found.folder
        kept = [item for item in found.items if item.kept]
        left_out = [item.title for item in found.items if not item.kept]
        created = datetime.now(timezone.utc)
        about = [f'hfmodem {__version__} contact report, {created:%Y-%m-%d %H:%M} UTC', '', contact.public_line, '',
                 'What the operator expected, and what happened:', self.said or '(not said)', '', 'Contents:',
                 *(f'  {item.name}: {item.title}' + (f' ({item.note})' if item.note else '') for item in kept)]
        for title, lines in (('Left out by the operator:', left_out), ('Not recorded:', found.missing)):
            if lines:
                about += ['', title, *('  ' + line for line in lines)]
        if small:
            about += ['', 'This is the smaller report: it holds no recording of what was sent, or of the time '
                      'before and after the contact.']
        about += ['', 'The log and events are ' + ('given in full, with message texts and mail addresses.'
                  if found.include_texts else 'given by listed facts only. A length in <> stands for anything else.')]
        (folder / 'report.txt').write_text('\n'.join(about) + '\n', encoding='utf-8', newline='\n')
        return bundle.write(target, folder, ['report.txt', *(item.name for item in kept)], dict(
            created_utc=created.isoformat(timespec='seconds'), hfmodem=__version__, mode=contact.public_mode,
            station=contact.public_station, said=self.said, texts_included=found.include_texts, small=small,
            left_out=left_out, missing=found.missing))

    def close(self):
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None
