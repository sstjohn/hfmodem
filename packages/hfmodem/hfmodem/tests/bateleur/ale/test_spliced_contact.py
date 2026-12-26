# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ALE's three-way handshake on the station, the far end's frames rendered."""
import pytest

from hfmodem.bateleur.ale import fsk, words as W
from hfmodem.core.resample import for_card
from hfmodem.tests.bateleur.ale.test_station import _Client
from hfmodem.tests.splice import Leg, SplicedReplay, SplicedStation

pytestmark = [pytest.mark.slow, pytest.mark.realtime]


def frame(called, caller, terminator=W.TIS):
    return for_card(.3 * fsk.modulate(W.call(called, caller, terminator=terminator)), fsk.FS)


@pytest.fixture
def on_tape():
    made = []

    def make(tape):
        station = SplicedStation(tape, 'ale', mycall='W9SSJ', host='ale', port=0,
                                 addresses=('W9SSJ',), channels=(7_102_000,))
        made.append(station)
        station.own()
        made.append(_Client(*station.hosts['ale'].ports))
        return made[-1]
    yield make
    for each in reversed(made):
        each.close() if hasattr(each, 'close') else each.shutdown()


def test_a_call_is_answered_acknowledged_and_ended(on_tape):
    tape = SplicedReplay([Leg(frame('W9SSJ', 'SAM')), Leg(frame('W9SSJ', 'SAM', W.TWAS), 2.)],
                         noise=.01)      # anything quieter is taken for a muted receiver
    app = on_tape(tape)
    assert app.ask('CALL SAM').startswith('OK')
    app.wait(lambda line: line.startswith('LINKED SAM'))
    app.wait(lambda line: line.startswith('LINK ENDED SAM by the far end'))
    assert len(tape.transmitted) == 2 and not tape.legs


def test_a_called_station_answers_and_waits_for_the_acknowledgement(on_tape):
    tape = SplicedReplay([Leg(frame('W9SSJ', 'SAM'))], first=frame('W9SSJ', 'SAM'))
    app = on_tape(tape)
    app.wait(lambda line: line.startswith('LINKED SAM'))
    states = [line for line in app.seen if line.startswith('STATE')]
    assert states == ['STATE AWAIT-ACK', 'STATE LINKED']
    assert len(tape.transmitted) == 1 and not tape.legs
