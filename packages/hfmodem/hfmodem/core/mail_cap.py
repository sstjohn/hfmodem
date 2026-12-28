# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The longest one mail call may take."""

#: Whatever bounds a call from outside allows this much and the connect and close
#: around it. At the 40 bit/s of the slowest levels an hour carries about 18 kB.
MAIL_CAP_S = 3600
