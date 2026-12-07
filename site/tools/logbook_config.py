# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Configuration for externally published logbook audio."""
import os
from pathlib import Path
from urllib.parse import urlsplit

# Historical placeholder; it does not designate published audio.
DEFAULT_AUDIO_BASE = 'https://sstjohn.github.io/hfmodem-audio/'


def audio_directory():
    value = os.environ.get('LOGBOOK_AUDIO_DIR')
    return Path(value).expanduser().resolve() if value else None


def audio_url(path):
    """Return the published URL, or None until an audio base is configured."""
    if '..' in path.split('/') or path.startswith('/') or '\\' in path:
        raise ValueError('Invalid audio path')
    value = os.environ.get('LOGBOOK_AUDIO_BASE', '').strip()
    base = value.rstrip('/') + '/'
    if not value or base == DEFAULT_AUDIO_BASE:
        return None
    parsed = urlsplit(base)
    if parsed.scheme not in ('http', 'https') and not (base.startswith('/') and not base.startswith('//')):
        raise ValueError('Audio base must be an HTTP URL or a site-relative path')
    return base + path
