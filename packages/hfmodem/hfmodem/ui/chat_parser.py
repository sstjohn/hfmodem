# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free argument construction for the chat launcher."""
import argparse


def build_parser():
    from ..contact.chat_fake import SCENARIOS
    parser = argparse.ArgumentParser(description='Kestrel chat offline prototype; no radio attachment')
    parser.add_argument('--scenario', choices=tuple(SCENARIOS), default='idle-monitoring')
    parser.add_argument('--list', action='store_true', help='list the fake scenarios and exit')
    return parser
