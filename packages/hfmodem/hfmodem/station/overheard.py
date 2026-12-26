# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The chat CQs and beacons a standing station decodes, as reports of who is on the air."""
import time

from hfmodem.contact.vchat import Heard
from hfmodem.core.band import centre_hz
from hfmodem.shrike.pchat_unproto import Envelope, Parser

from .pskreporter import Dialled, Spot

KINDS = {b'1': 'beacon', b'2': 'cq'}


def spot(call, dial_hz, at, source, mode):
    if dial_hz is None:
        return None
    try:
        return Spot(call, centre_hz(dial_hz), int(at), source, mode)
    except ValueError:
        return None


def pactor_spot(envelope, dial_hz, at):
    """A PACTOR chat beacon or CQ whose check agrees, as a report, or None."""
    if envelope.type not in KINDS or envelope.check_status != 'valid':
        return None
    sender, _ = envelope.cq_slot or (envelope.sender, None)
    return spot(sender.decode('ascii', 'replace').upper(), dial_hz, at, KINDS[envelope.type], 'SAFECOM')


class Overheard(Dialled):
    """Fed by the lanes that decode; `read` is given the station's own readings of its dial."""
    #: The longest a beacon or a CQ takes to send and be decoded, repeats included.
    SENT_WITHIN_S = 30
    #: What has waited this long for a reading of the dial is let go.
    WAITS_S = 900
    #: A dial read this soon after a signal is taken as the one it came in on.
    SOON_S = 20

    def __init__(self, offer, *, clock=time.time):
        super().__init__(lambda spot_on, dial: (told := spot_on(dial)) is not None and offer(told), clock=clock)
        self.clock, self.parser = clock, Parser()

    def read(self, at, hz):
        # The station repeats its last reading until it has another.
        if at - self.readings[-1][0] > .5:
            while self.held and self.held[0][2] < at - self.WAITS_S:
                self.held.popleft()
            super().read(at, hz)

    def _hold(self, spot_on):
        now = self.clock()
        self.hold(lambda dial: spot_on(dial, now), now - self.SENT_WITHIN_S, now)

    def vara(self, result):
        """A decoded VARA CQ frame or beacon; other unconnected frames name no chat station."""
        try:
            heard = (Heard.advanced(0, result.text, result.sn, 0) if hasattr(result, 'text')
                     else Heard.parse(0, f'CQFRAME {result.call} {result.bandwidth}', result.sn, 0))
        except (AttributeError, ValueError):
            return
        if heard.beacon or heard.slot is not None:
            self._hold(lambda dial, at: spot(heard.call, dial, at, 'beacon' if heard.beacon else 'cq', 'VARAC'))

    def pactor(self, data):
        for message in self.parser.feed(data, self.clock()):
            if isinstance(message, Envelope):
                self._hold(lambda dial, at, message=message: pactor_spot(message, dial, at))
