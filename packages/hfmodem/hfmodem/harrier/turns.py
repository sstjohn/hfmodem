# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which bands a sounding goes to, as the answer changes while it runs."""
from __future__ import annotations


class Turns:
    """What a sounding asks before each band and during it, answered by whoever runs it. This one always goes on.

    `halt` is given by the sounding once it can be cut off the air from another thread."""
    halt = None

    def next(self, band_m: int) -> bool:
        """Whether to go to this band. One refused is left as if it had not been named."""
        return True

    def left(self, band_m: int) -> str:
        """Why to leave the band under way now, or nothing. It is also asked just before each key-up."""
        return ""

    def keep(self, soundings) -> None:
        """What is known of each band before the radio is put back and anybody is asked for reports."""

    def hands_on(self, found) -> bool:
        """Whether the run goes on to a contact, which takes the radio as the sounding leaves it.
        `found` is what to put back if no contact comes of it."""
        return False

    def over(self) -> None:
        """The last band is done and the radio is free; only the reports are waited for."""
