# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Winlink mail above the link: the B2 forwarding protocol, once, for every modem.

Three transports in this package — PACTOR, VARA, ARDOP — carry the same mail
session, so the mail layer lives here and not three times. A modem hands the
decoded link bytes to a :class:`B2FSession` and transmits what comes back;
nothing in here knows what a waveform is.

The protocol is open and published: the FBB forwarding protocol (f6fbb.org
documentation) with the Winlink B2F extensions (winlink.org/B2F). `lzhuf` is
the compression both use, `message` the message structure a transfer carries,
`session` the exchange.
"""
from .client import (MailClient, MailExchange, load_outbound,
                     progress_to_stdout, say_written, summarize, write_inbox)
from .limit import (HELP as MAIL_LIMIT_HELP, MAIL_CAP_S, MAIL_LIMIT_S, MailLimit,
                    seconds as mail_seconds)
from .lzhuf import LzhufError, compress, decompress
from .message import Attachment, Message, MessageError, compose
from .progress import MailMeter
from .screen import MailScreen
from .session import (CLIENT_SID, B2FSession, secure_login_response,
                      sid_line)
from .store import InboxStore

__all__ = [
    "Attachment", "B2FSession", "CLIENT_SID", "LzhufError", "MAIL_CAP_S", "MAIL_LIMIT_HELP", "MAIL_LIMIT_S",
    "MailClient", "MailExchange", "MailLimit", "MailMeter", "MailScreen", "InboxStore", "Message", "MessageError",
    "compose", "compress", "decompress", "load_outbound", "mail_seconds", "progress_to_stdout",
    "secure_login_response", "say_written", "sid_line", "summarize", "write_inbox",
]
