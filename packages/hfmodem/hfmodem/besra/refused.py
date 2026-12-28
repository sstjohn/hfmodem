# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A burst the station would not key."""


class TransmitRefused(OSError):
    """The station declined to key this burst; the modem and the rig are well."""
