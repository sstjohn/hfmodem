# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Published whole-contact image pins, shared by the builder and publisher."""
from functools import lru_cache
import json
from pathlib import Path
import re

import logbook_config as config

INDEX = Path(__file__).with_name('logbook-spectra.json')
ROWS = 250
CONTENT_TYPES = {'webp': 'image/webp', 'png': 'image/png'}


def object_key(entry_id, image):
    if (not re.fullmatch(r'[a-z0-9][a-z0-9-]+', entry_id)
            or not re.fullmatch(r'[a-f0-9]{64}', image['sha256'])
            or image['format'] not in CONTENT_TYPES):
        raise ValueError('Invalid logbook spectrum object')
    return f"{entry_id}/spectrum-{image['sha256']}.{image['format']}"


def clock(manifest):
    recording = manifest['recording']
    result = dict(recording_sha256=recording.get('sha256'), duration_s=manifest['duration_s'])
    if recording.get('transmit_mix'):
        result['pcm_sha256'] = recording['transmit_mix']['pcm_sha256']
    return result


@lru_cache(maxsize=1)
def index():
    return json.loads(INDEX.read_text()) if INDEX.is_file() else {}


def spectrum_url(entry, manifest):
    image = index().get(entry['id'])
    if image and image['clock'] == clock(manifest):
        return config.audio_url(object_key(entry['id'], image))
    return None
