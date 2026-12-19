# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.kestrel.vara import vara_arq as VA
from .test_idle_poll import _station, _Clock, clock  # noqa: F401


def test_idle_answers_do_not_renew_an_unanswered_turn_request():
    hs, io = _station('500')
    hs.turn = VA._TURN_ASKED
    hs._asked = 1
    hs._since_progress = 2
    hs._txq.append(b'queued')
    progress = hs.progress
    for _ in range(6):
        _Clock.t += 5
        hs._took_idle_response()
    assert hs.progress == progress
    assert hs._since_progress == 2
    assert hs._asked == 1 and hs.turn == VA._TURN_ASKED
    assert hs._txq and not io.sent
