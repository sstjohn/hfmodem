# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Test vectors: known frames a description carries with their expected
readings, checked at load under the bank they describe.

A ``connect`` vector proves the control offset, carry and callsign keying; a
``header`` vector a header literal or base seed; a ``frame`` vector the tables a
level reads. One failing vector refuses the bank.
"""
from __future__ import annotations

import re

import numpy as np

from .. import banks
from .bank import BANDWIDTHS, HEADER_KINDS, layouts, top

KINDS = ('connect', 'header', 'frame')
FORMS = ('request', 'retry', 'response')
_KEYS = {'connect': ({'kind', 'bw', 'call', 'form', 'tones'}, {'level', 'audio'}),
         'header': ({'kind', 'header', 'tones'}, set()),
         'frame': ({'kind', 'bw', 'level', 'payload'}, {'bins', 'audio'})}
_CALL = re.compile(r'[A-Z0-9]{3,7}(?:-(?:[0-9]|1[0-5]))?')


def _ints(value, at):
    if not isinstance(value, list) or not value or not all(type(v) is int for v in value):
        raise ValueError(f'{at}: expected a list of integers')
    return value


def parse(entries, covered, readings, present, label):
    """The ``[[vector]]`` entries, refused unless each is complete for its kind
    and names only what the description covers and holds."""
    if not isinstance(entries, list):
        raise ValueError(f'{label} vector: expected [[vector]] tables')
    out = []
    for i, v in enumerate(entries):
        at = f'{label} vector {i + 1}'
        if not isinstance(v, dict) or not isinstance(v.get('kind'), str) or v['kind'] not in KINDS:
            raise ValueError(f'{at}: kind must be one of {KINDS}')
        required, optional = _KEYS[v['kind']]
        if missing := required - v.keys():
            raise ValueError(f'{at}: missing {sorted(missing)}')
        if extra := v.keys() - required - optional:
            raise ValueError(f'{at}: unknown or misplaced fields {sorted(extra)}')
        if 'bw' in v and (type(v['bw']) is not int or v['bw'] not in BANDWIDTHS):
            raise ValueError(f'{at}: bw must be one of {BANDWIDTHS}')
        if v['kind'] == 'connect':
            if not isinstance(v['call'], str) or not _CALL.fullmatch(v['call']):
                raise ValueError(f'{at}: call {v["call"]!r} is not a callsign')
            if not isinstance(v['form'], str) or v['form'] not in FORMS:
                raise ValueError(f'{at}: form must be one of {FORMS}')
            if (v['form'] == 'response') != ('level' in v):
                raise ValueError(f'{at}: a response names its setup level 1 to 4, and only a response does')
            if 'level' in v and (type(v['level']) is not int or v['level'] not in (1, 2, 3, 4)):
                raise ValueError(f'{at}: setup level must be 1 to 4')
            _ints(v['tones'], f'{at} tones')
        elif v['kind'] == 'header':
            if not isinstance(v['header'], str) or v['header'] not in HEADER_KINDS:
                raise ValueError(f'{at}: header must be one of {HEADER_KINDS}')
            _ints(v['tones'], f'{at} tones')
        else:
            bw, level = v['bw'], v['level']
            if type(level) is not int or not 1 <= level <= top(bw):
                raise ValueError(f'{at}: level must be 1 to {top(bw)} at BW{bw}')
            if level - 1 not in covered[bw]:
                raise ValueError(f'{at}: BW{bw} level {level} is outside the coverage')
            try:
                bytes.fromhex(v['payload'])
            except (TypeError, ValueError):
                raise ValueError(f'{at}: payload must be hex') from None
            if 'bins' not in v and 'audio' not in v:
                raise ValueError(f'{at}: a frame vector carries bins or audio')
            if 'bins' in v:
                if layouts()[bw][level - 1].kind != 'fsk':
                    raise ValueError(f'{at}: bins are for index levels only')
                _ints(v['bins'], f'{at} bins')
        if 'audio' in v and (not isinstance(v['audio'], str) or v['audio'] not in present):
            raise ValueError(f'{at}: audio {v["audio"]!r} is not a file under vectors/ listed in [digest]')
        out.append(v)
    return out


def check(bank, path):
    """Refuse ``bank`` unless every vector it carries reads as expected under it."""
    with banks.using(bank):
        for i, v in enumerate(bank.vectors):
            if failure := _failure(v, path):
                raise ValueError(f'{path}/bank.toml vector {i + 1} ({v["kind"]}): {failure}')


def _first_difference(got, expected):
    got, expected = list(got), list(expected)
    if len(got) != len(expected):
        return f'{len(got)} values, {len(expected)} expected'
    i = next(i for i, (a, b) in enumerate(zip(got, expected)) if a != b)
    return f'value {i} is {got[i]}, {expected[i]} expected'


def connect_kind(v):
    from ..vara import vara_frames as vf
    bw = str(v['bw'])
    return {'request': lambda: vf.connect_request(bw), 'retry': lambda: vf.connect_request_retry(bw),
            'response': lambda: vf.connect_response(bw, v['level'])}[v['form']]()


def _failure(v, path):
    from ..vara import vara_frames as vf
    if v['kind'] == 'header':
        if v['header'] not in banks.current().headers:
            return f'header {v["header"]} is not known under this bank'
        tones = banks.current().header(v['header']).tolist()
        return None if tones == list(v['tones']) else _first_difference(tones, v['tones'])
    if v['kind'] == 'connect':
        kind = connect_kind(v)
        tones = vf.handshake_tones(v['call'], kind)
        if tones != list(v['tones']):
            return _first_difference(tones, v['tones'])
        if not vf.recognize(v['tones'], v['call'], kind):
            return 'the tones are not recognised'
        if 'audio' in v:
            heard = _connect_audio(path / v['audio'], v, kind)
            if heard != tones:
                return f'audio: {_first_difference(heard, tones)}'
        return None
    payload = bytes.fromhex(v['payload'])
    if 'bins' in v:
        bins = column_bins(payload, v['bw'], v['level']).tolist()
        if bins != list(v['bins']):
            return f'bins: {_first_difference(bins, v["bins"])}'
        decoded = frame_from_bins(np.asarray(v['bins']), v['bw'], v['level'])
        if decoded != payload:
            return 'the bins do not decode to the payload'
    if 'audio' in v and payload not in _frame_audio(path / v['audio'], v['bw'], v['level']):
        return 'audio: no frame decodes to the payload'
    return None


# --------------------------------------------------------------------------- #
# Index levels as lit bins: what a frame keys, and what keyed bins read back as.
def column_bins(frame, bw, level):
    """The lit bin of each emission column of ``frame`` at index level ``level``."""
    from ..tx import varahf500_tx, varahf2300_tx
    if bw == 500:
        return varahf500_tx.l3_column_bins(frame, level)
    rec = level - 1 + (100 if bw == 2750 else 0)
    return varahf2300_tx.column_bins(varahf2300_tx.frame_to_onair(frame, rec), rec)


def frame_from_bins(bins, bw, level):
    """The CRC-clean frame lit bins ``bins`` carry at index level ``level``, else ``None``."""
    from ..rx import tablegen, varahf500, varahf2300
    if bw != 500:
        rec = level - 1 + (100 if bw == 2750 else 0)
        frame = varahf2300.onair_to_frame(varahf2300._onair_from_bins(bins, rec), rec)
        return frame if varahf2300.check_frame(frame, rec).crc_ok else None
    r = varahf500.INDEX_RECORDS[level]
    _, _, data, _, _, place, _ = varahf500._l3_tables(level)
    alloc = tablegen.bw500_alloc(r.rec)
    inverse = np.argsort(tablegen.gray_map(varahf500.L3_BPC))
    cols = np.asarray(data)
    gray = ((bins[cols] - alloc[cols]) % r.span) // r.stride
    v = inverse[gray]
    onair = ((v[:, None] >> np.arange(varahf500.L3_BPC - 1, -1, -1)) & 1).ravel()[:r.coded]
    llr = np.zeros(r.coded)
    llr[place] = np.where(onair == 0, varahf500._L3_LLR_CAP, -varahf500._L3_LLR_CAP)
    frame, ok = varahf500._l3_decode_llr(llr, level)
    return frame if ok else None


def _audio(path):
    from . import scan
    audio, rate = scan.read(path)
    return scan.to48k(audio, rate)


def _connect_audio(path, v, kind):
    from ..vara import vara_mfsk as mk
    audio, band = _audio(path), mk.band_for(str(v['bw']))
    onset = mk.lock_preamble(audio, kind, band=band)
    return [] if onset is None else mk.demod_burst(audio[onset:], kind, band)


def _frame_audio(path, bw, level):
    """Every CRC-clean frame the receive path reads at ``(bw, level)`` in the recording."""
    from ..rx import varahf500, varahf2300, varaofdm, varatone
    audio = _audio(path)
    kind = layouts()[bw][level - 1].kind
    if bw == 500 and (kind == 'fsk' or level == 4):
        return [f.frame_bytes for f in varahf500.decode_burst_frames(audio, 0, len(audio), level=level) if f.crc_ok]
    if kind == 'fsk':
        r = varahf2300.decode_over(audio, 0, len(audio), level=level - 1 + (100 if bw == 2750 else 0))
        return [r.frame_bytes] if r.crc_ok else []
    result = (varatone if (bw, level) in varatone.ROWS else varaofdm).decode_burst(audio, bw, level)
    return list(result.frames)
