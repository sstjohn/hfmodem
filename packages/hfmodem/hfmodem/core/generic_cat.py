# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generic CAT PTT using the existing supervised receipt and OFF scheduler.

The daemon is operator managed. This driver neither opens a serial port nor
starts, adopts or stops that daemon. Ownership remains an operator declaration.
"""
import re

from .cat import RigctldCat
from .rig import RigError
from .x6100_pc import X6100PcCat


class GenericCat(X6100PcCat):
    external_daemon = True

    def __init__(self, host, port, **kwargs):
        super().__init__(f"{host}:{port}", **kwargs)
        self.host, self.port = host, port

    def _helper_config(self):
        return dict(external=True, host=self.host, port=self.port,
                    endpoint=self.endpoint, maximum=max(self.limits))

    def sole_ptt_owner(self, notes):
        if not self._ready.is_set() or self.failure or self._closing:
            notes.append('CAT helper ownership unavailable')
            return False
        reply = self.get_conf('ptt_type', _arming=True)
        values = re.findall(r'(?m)^ptt_type=([^\r\n]*)$', reply)
        if len(values) != 1 or values[0].strip().upper() not in ('RIG', 'RIG_MICDATA'):
            raise RigError('Generic CAT PTT requires rigctld ptt_type=RIG or RIG_MICDATA')
        notes.append('Operator-managed rigctld reserved for this station; exclusive ownership and RF state unverified')
        return True

    def _recover(self, deadline):
        # The parent reaches this only after its helper has exited. Never use
        # the X6100 raw CI-V recovery on an arbitrary Hamlib radio.
        cat = RigctldCat(self.host, self.port)
        try:
            with cat._connect(deadline) as sock:
                cat._wire(sock, 'T 0', deadline)
        except (OSError, UnicodeError) as exc:
            raise RigError(f'OFF unavailable: {exc}') from exc
        return 'daemon accepted recovery OFF; RF unknown'
