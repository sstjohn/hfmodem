# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from itertools import islice

MAIL_VALUES = {'--mail-receive', '--mail-send', '--mail-to', '--mail-subject', '--mail-sid', '--mail-out',
               '--mail-timeout', '--mail-scan', '--mail-password', '--mail-password-file'}


def mail_words(words):
    iterator = iter(words)
    for word in iterator:
        group = [word]
        if word in MAIL_VALUES:
            group.extend(islice(iterator, 1))
        yield group
