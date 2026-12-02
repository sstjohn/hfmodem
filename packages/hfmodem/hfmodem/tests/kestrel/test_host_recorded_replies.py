# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Idle command-port exchanges as a reference implementation gave them.
A command can draw multiple replies. A line is matched as sent: case, spacing and argument
count are part of the command."""
import pytest

from .test_varac_answer_1020 import host

RECORDED = [
    ('DRIVELEVEL -5', ['OK']), ('DRIVELEVEL -7', ['OK']),
    ('RETRIES 0', ['OK']), ('RETRIES 5', ['OK']), ('RETRIES 300', ['OK']),
    ('RETRIES -1', ['OK']), ('RETRIES abc', ['OK']),
    ('TUNE -6', ['OK']), ('TUNE OFF', ['OK']),
    ('IGNOREKISSDCD ON', ['OK']), ('IGNOREKISSDCD OFF', ['OK']),
    ('GATEWAY ON', ['OK']), ('GATEWAY OFF', ['OK']), ('GATEWAY', ['WRONG']),
    ('version', ['WRONG']), ('VERSION ', ['WRONG']), ('listen on', ['WRONG']),
    ('LISTEN  ON', ['WRONG']), ('BW2300 ', ['WRONG']), ('BW 500', ['WRONG']),
    ('CHAT ON ', ['WRONG']), ('COMPRESSION', ['WRONG']),
    ('CONNECT N0CALL N1CALL X', ['WRONG']), ('CONNECT N0CALL', ['WRONG']),
    ('ENCRYPTION ON', ['WRONG']), ('ENCRYPTION OFF', ['WRONG']), ('KISS ON', ['WRONG']),
    ('BUFFER', ['WRONG']), ('BITRATE', ['WRONG']), ('SN', ['WRONG']),
    ('MYCALL', ['WRONG']), ('MYCALL N0CALL', ['OK']), ('MYCALL N0CALL-01', ['OK']),
    ('MYCALL N0CALL-X', ['OK']), ('MYCALL n0call N0CALL-T N0CALL-19 N0CALL-L N0CALL1R', ['OK']),
    ('MYCALL N0CALL-0', ['WRONG', 'OK']), ('MYCALL N0CALL-20', ['WRONG', 'OK']),
    ('MYCALL N0/CALL', ['WRONG', 'OK']), ('MYCALL N0CALLXYZ', ['WRONG', 'OK']),
    ('MYCALL A B C D E F', ['WRONG', 'OK']), ('MYCALL  N0CALL', ['WRONG', 'OK']),
    ('BW500', ['OK']), ('LISTEN CQ', ['OK']), ('COMPRESSION FILES', ['OK']),
    ('WINLINK SESSION', ['OK']), ('P2P SESSION', ['OK']), ('PUBLIC ON', ['OK']),
]


def replies(*lines):
    session, modem, cmd, _ = host()
    cmd.data.clear()
    for line in lines:
        session._dispatch(line)
        modem.poll()
    return [r for r in cmd.data.decode().split('\r') if r and not r.startswith(('BUSY', 'PTT'))]


@pytest.mark.parametrize('line,want', RECORDED, ids=[repr(line) for line, _ in RECORDED])
def test_the_recorded_reply(line, want):
    assert replies(line) == want


def test_tune_reports_its_level():
    assert replies('TUNE ?') == ['TUNE -5']
    assert replies('TUNE -6', 'TUNE ?') == ['OK', 'TUNE -6']


@pytest.mark.parametrize('line', [line for line, want in RECORDED
                                 if want == ['WRONG', 'OK']])
def test_mycall_finishes_before_the_next_command(line):
    assert replies(line, 'COMPRESSION', 'BW500') == ['WRONG', 'OK', 'WRONG', 'OK']


def test_a_rejected_call_leaves_the_valid_ones():
    session, modem, cmd, _ = host()
    session._dispatch('MYCALL W1AW N0/CALL W1AW-01')
    assert session.mycall == ['W1AW', 'W1AW-01']


def test_a_line_with_only_invalid_calls_keeps_the_last_mycall():
    session, modem, cmd, _ = host()
    session._dispatch('MYCALL W1AW')
    session._dispatch('MYCALL N0/CALL')
    assert session.mycall == ['W1AW']


def test_a_crlf_client_still_reads_as_one_line_each():
    """A client ending lines in CR LF leaves the LF at the head of the next."""
    assert replies('BW500', '\nLISTEN ON') == ['OK', 'OK']
