# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Acknowledgement compatibility at receive-form boundaries."""

import json
from unittest.mock import patch

from hfmodem.shrike import p4turn
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike import test_p4_offered_turn_1128 as offered
from hfmodem.tests.shrike.test_p4turn import FS


def unread_decode(onset):
    observed = p4turn.P4Turn.observe
    suppressed = []

    def observe(turn, registration, *, now=None):
        packet = registration.observation
        if (packet.kind == Kind.LONG and packet.frame is not None
                and abs(packet.stream_sample / FS - onset) < .04):
            suppressed.append(registration)
            return None
        return observed(turn, registration, now=now)

    return observe, suppressed


def source_checked_replay(name, stop):
    turns, delivered = [], []
    initialize, callback = p4turn.P4Turn.__init__, P4Host._callback

    def created(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        turns.append(self)

    def received(self, operation, *args):
        journal = self._delivery_journal if self._transaction else None
        replay = journal is not None and self._effect_cursor < len(journal['done'])
        result = callback(self, operation, *args)
        if operation == 'deliver' and not replay:
            delivered.append(args[0])
        return result

    with patch.object(p4turn.P4Turn, '__init__', created), patch.object(P4Host, '_callback', received):
        probe = offered.replay(name, stop)
    turn, = turns
    return probe, turn, delivered


def test_ws8eoc_1128_0513_unread_normal_long_keys_the_register():
    # Nothing decoded keys the word keyed last (k0078b V27 x30, k0049 1650-1654).
    capture = 'onair-20261128T051302448833Z-6ddb9573-1501-4579-85be-731bd1cfbbdc'
    observe, suppressed = unread_decode(16.010)
    with (patch.dict(offered.CAPTURES, {'ws8eoc-0513': capture}),
          patch.object(p4turn.P4Turn, 'observe', observe)):
        probe = offered.replay('ws8eoc-0513', 19.7)
    assert suppressed
    keys = [key for key in tapes.keyed(probe, 19.3, 19.5)
            if key['kind'] == Kind.WORD]
    assert [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
            for key in keys] == [(19.410, 'V27', None)]


def test_k4msu_1128_1655_unread_form_changes_skip_c2():
    capture = 'onair-20261128T165528772831Z-26316668-2d11-40e8-ade0-a74ab50926b2'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    heard = [(round(h['onset_sample'] / FS, 3), h['form'],
              h['status'] & 3 if h.get('status') is not None else None)
             for h in recorded['heard'] if h['kind'] in ('normal', 'long')
             and h['outcome'] in ('confirmed', 'expired')
             and 33. < h['onset_sample'] / FS < 50.]
    assert heard == [
        (34.759, 'normal-long', None),
        (38.509, 'normal-long', None),
        (46.010, 'robust-long', None),
        (49.760, 'robust-long/SL4', 3),
    ]
    keys = [(round(k['at'] / FS, 3), k['word']) for k in recorded['link_events']
            if k.get('event') == 'Keyed' and k.get('kind') == 'word'
            and 38. < k['at'] / FS < 50.]
    assert keys == [(38.159, 'T27'), (41.909, 'T27'), (45.660, 'T27'),
                    (49.410, 'V27')]


def test_ws8eoc_1027_0634_long_form_is_unclassified_and_c2_is_lost():
    capture = 'onair-20261027T063407663476Z-3435ae7d-f8b1-4b34-b8ea-b1b8e916e6f1'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    keys = [(round(k['at'] / FS, 3), k['word']) for k in recorded['link_events']
            if k.get('event') == 'Keyed' and k.get('kind') == 'word'
            and 19. < k['at'] / FS < 36.]
    assert keys == [(19.433, 'V27'), (20.683, 'V27'), (24.412, 'V27'),
                    (28.163, 'V27'), (31.913, 'V27'), (35.663, 'V27')]
    heard = [(round(h['onset_sample'] / FS, 3), h['kind'], h.get('form'),
              h['status'] & 3 if h.get('status') is not None else None)
             for h in recorded['heard'] if h['kind'] in ('normal', 'long')
             and h.get('status') is not None and 18. < h['onset_sample'] / FS < 33.]
    assert heard == [(18.513, 'normal', None, 1),
                     (32.263, 'long', None, 3)]


def test_k4msu_1125_live_unread_c2_repeats():
    """K4MSU 11-25 15:05Z: live c2 repeats after T27."""
    capture = 'onair-20261125T150545547960Z-a6dbde1e-617e-4937-aee5-935e52dafd73'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    live = [key for key in recorded['link_events'] if key.get('event') == 'Keyed'
            and key.get('kind') == 'word' and 59. <= key['at'] / FS < 67.]
    assert [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
            for key in live] == [
        (59.428, 'X27', 1),
        (63.152, 'T27', None),
        (66.901, 'X27', 2),
    ]
    first = [h for h in recorded['heard'] if h.get('kind') == 'long'
             and h.get('outcome') == 'new' and 59.7 < h['onset_sample'] / FS < 59.8]
    repeated = [h for h in recorded['heard'] if h.get('kind') == 'long'
                and h.get('outcome') == 'confirmed'
                and 63.4 < h['onset_sample'] / FS < 63.6]
    assert len(first) == len(repeated) == 1
    assert first[0].get('status') is None and repeated[0]['status'] & 3 == 2


def test_ws8eoc_1128_unread_robust_long_requests_repeat():
    """WS8EOC 11-28 16:49Z: unread robust-long, a gap, then decoded c0."""
    probe, turn, delivered = source_checked_replay('ws8eoc-repeat-word', 49.5)
    keys = tapes.keyed(probe, 42., 49.5)
    # Class B, rows 1/6, rule 4 / N5TRS 12-16 22:00Z: WS8EOC
    # 11-28 16:49Z's c0 follows c1 without c2/c3. The old gap take had
    # no stock authority; only the intact 71-byte prefix reaches the host.
    # No stock source-failure wire tape; the prior U27 remains owed.
    assert [(round(key['at'] / FS, 3), key['kind'], key['word'], key.get('status'))
            for key in keys] == [
        # The complete field's own placement (42.257) now registers the copy.
        (45.657, Kind.WORD, 'U27', None),
        (49.408, Kind.WORD, 'U27', None),
    ]
    assert turn.application_failure == turn.adapter.failure == (
        'P4 receive gap: c2, c3 missing between c1 and c0; message incomplete')
    assert list(map(len, delivered)) == [31, 40]
    assert turn.close_context is None


def test_k4spb_1114_unread_robust_long_then_decoded_c3():
    """K4SPB 11-14 05:11Z: unread longs hold the last announcing word."""
    capture = 'onair-20261114T051147493217Z-5e953a6c-b9f9-4a64-b262-a275de796517'
    with patch.dict(offered.CAPTURES, {'k4spb-form': capture}):
        probe, turn, delivered = source_checked_replay('k4spb-form', 86.2)
    keys = tapes.keyed(probe, 51., 86.2)
    selected = [(round(key['at'] / FS, 3), key['word'], key.get('answers_counter'))
                for key in keys if key['kind'] == Kind.WORD
                and any(abs(key['at'] / FS - at) < .02 for at in (51.91, 55.66, 59.41, 85.66))]
    # Class B, rows 1/6, rule 4 / N5TRS 12-16 22:00Z: K4SPB
    # 11-14 05:11Z's c3 at 56.014 has no preceding c2. The old gap
    # acceptance was unbacked; its intact 228-byte prefix stays delivered.
    # Row 34 keeps U27; no stock source-failure wire tape supplies a new word.
    assert [(word, counter) for _, word, counter in selected] == [
        ('U27', None), ('U27', None), ('U27', None), ('U27', None)]
    assert turn.application_failure == turn.adapter.failure == (
        'P4 receive gap: c2 missing between c1 and c3; message incomplete')
    assert list(map(len, delivered)) == [31, 40, 40, 37, 40, 40]
    assert turn.close_context is None
    assert all(abs(actual - expected) < .015 for (actual, _, _), expected in zip(
        selected, (51.910, 55.660, 59.410, 85.660)))
