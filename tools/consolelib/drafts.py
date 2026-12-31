# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Unfinished mail, kept on the station: one file each, with its attachments.

A draft holds the text as it was typed. Each save makes a new revision and names
the one it changes, so two pages open on one draft cannot overwrite each other.
"""
import base64
import binascii
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import re

from hfmodem.core.contactlog import atomic_json
from hfmodem.winlink.message import Attachment, new_mid

from . import mail

TEXT = ('to', 'cc', 'subject', 'body')


class Changed(ValueError):
    """The draft was saved from somewhere else since it was read, or is gone."""


def directory(shared=False):
    from . import operator
    root = operator.data_root()
    return (root if shared else root / 'winlink') / 'drafts'


def path(name, *, shared=False):
    if not re.fullmatch(r'[A-Z0-9]{12}', name):
        raise ValueError(f'No draft {name!r}.')
    legacy = directory() / f'{name}.json'
    file = directory(True) / legacy.name
    return file if file.exists() or shared and not legacy.exists() else legacy


def find(name, *, both=False):
    try:
        draft = json.loads(path(name).read_text(encoding='utf-8'))
        if not both and draft.get('system', 'wl') != 'wl':
            raise ValueError('Choose a Winlink draft.')
        return draft
    except FileNotFoundError:
        raise ValueError(f'No draft {name!r}.') from None


def listing(*, both=False):
    """The drafts, last saved first."""
    rows = []
    for file in (*directory().glob('*.json'), *directory(True).glob('*.json')):
        try:
            draft = json.loads(file.read_text(encoding='utf-8'))
            if not isinstance(draft.get('saved'), str) or not isinstance(draft.get('attachments'), list):
                continue
            if both or draft.get('system', 'wl') == 'wl':
                rows.append(draft)
        except (OSError, ValueError, AttributeError):
            continue
    return sorted(rows, key=lambda row: row['saved'], reverse=True)


def attachments(draft):
    return [Attachment(name=row['name'], data=base64.b64decode(row['data'])) for row in draft['attachments']]


def attached(name, data):
    """One file to keep with a draft, under a name that is only a name."""
    try:
        base64.b64decode(data, validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise ValueError(f'{name!r} did not arrive whole.') from None
    return dict(key=new_mid(), name=mail.attachment_name(Attachment(name=name, data=b'')), data=data)


def save(fields, files, name=None, rev=0, by='', *, system=None, reply=None, explicit=True,
         recipients=None, held_files=()):
    """Save a draft and return it. `files` has `attached` rows, or the key of one the draft has already.

    `by` names one page's writing of it. A page that did not hear that its save was taken
    says an old revision again, which is still in order while the last save is its own.
    """
    name = name or new_mid()
    file = path(name, shared=system is not None)
    with _locked(file):
        held = _at(file, rev, by)
        have = {row['key']: row for row in held['attachments']}
        try:
            rows = [have[each] if isinstance(each, str) else each for each in files]
        except KeyError:
            raise Changed('An attachment of this draft is not on the station any more.') from None
        draft = dict(id=name, rev=held['rev'] + 1, by=by, saved=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                     **{key: fields[key] for key in TEXT}, attachments=rows)
        if system is not None:
            if held.get('reply') and system != held['system']:
                raise Changed('A reply stays with the system it came by.')
            draft.update(system=system, explicit=bool(system and explicit), reply=held.get('reply', reply))
        if system == 'room':
            draft.update(recipients=recipients, held=held.get('held', list(held_files)))
        atomic_json(file, draft)
    return draft


@contextmanager
def finishing(name, rev):
    """Hold a draft at this revision while its message is queued, and remove it after."""
    file = path(name)
    with _locked(file):
        if not file.exists():
            raise Changed('This draft was finished or deleted from another page.')
        yield _at(file, rev)
        os.unlink(file)


def delete(name, rev):
    with finishing(name, rev):
        pass


@contextmanager
def _locked(file):
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with mail._mail_lock(file.parent / '.lock'):
        yield


def _at(file, rev, by=''):
    held = json.loads(file.read_text(encoding='utf-8')) if file.exists() else dict(rev=0, attachments=[])
    if held['rev'] != rev and not (by and held.get('by') == by):
        raise Changed('This draft was changed or finished on another page.')
    return held
