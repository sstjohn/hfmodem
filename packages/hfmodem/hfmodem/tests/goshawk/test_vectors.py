# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The numbers given in the Data2G 1.0 specification."""
import numpy as np
import pytest

from hfmodem.goshawk.codec import checksum, crc, encode, scramble
from hfmodem.goshawk.framing import Header, address
from hfmodem.goshawk.messages import Call, Control, control_mask, mask, pack, short_answers
from hfmodem.goshawk.modes import CONTROL, MODES, bits, points

CALL = Call('W1AW', 'K2XYZ-7', 0x42af, abilities=3)
KEY = 0x9369


def hexed(symbols):
    return ''.join(f'{int(s):x}' for s in symbols)


def test_checks():
    text = b'Data2G 1.0'
    assert [checksum(text, n) for n in (16, 24, 32)] == [0x9d1b, 0x64fe29, 0x313cb996]
    assert crc(bits(0x155, 10), 6, 3, 16) == 0x3a
    assert Header(MODES[4], 3, True).value & 255 == 0xbe


def test_names():
    assert [pack(c) for c in ('W1AW', 'K2XYZ-7')] == [6213070848000000, 3077675721856000]
    assert [pack(c, 64) for c in ('W1AW', 'K2XYZ-7')] == [0x05dc057000000000, 0x02dd6196a6880000]
    assert [address('K2XYZ-7', n) for n in (6, 5, 3)] == [41, 9, 1]
    assert CALL.key == KEY


def test_messages():
    payload = CALL.burst(MODES[9]).blocks[0].payload
    assert payload.hex() == '1584b0523700000aef213822940042af8a000300'
    assert Call.parse(payload) == CALL
    core = Control.parse(bytes.fromhex('06888156'))
    assert core.payload(1).hex() == '06888156'
    assert control_mask(KEY, 0, 0) == 0x240fe2d9
    assert mask(KEY, 0, 5) == 0xb9dd9576
    assert mask(KEY, 1, 5, 3, True) == 0x3e4589b9


def test_headings():
    header = Header(MODES[9], 4)
    order = {complex(p): i for i, p in enumerate(points(2))}
    raw = bits([order[complex(c)] for c in header.symbols().ravel()], 2)
    assert np.packbits(raw).tobytes().hex() == '7e60ee424a6a21a4ed66508664ebf349d2bd9927844d90de'
    assert hexed(Header(MODES[4], 3, True).symbols()) == 'c5e24aa081ef84067d3a2154'


def test_scrambler():
    assert np.packbits(scramble(0)[:32]).tobytes().hex() == '08c272ac'
    assert np.packbits(scramble(3)[:32]).tobytes().hex() == 'e8b1d659'


@pytest.mark.parametrize('mode,check,payload,first,second', [
    (MODES[48], 0x240fe2d9, '0d32577c',
     '292572061c59e81e8c7766a0f41c059ee56fa81913d31b3652e4346fbc1d829ce7122192b7d6e676a615feaf'
     'f57e33931fdf984db71c6eabd6efc55acfd823b086df72b8a8c461ef0b6866fd93cb2bffa2bb7fe4d2f354a7'
     'cbe4e7a52390a46eb38f2fcfd11daad9912560c35551c57c7d027f94984e5b3f',
     '29dd5e263a6487518631c4af7b67d774d7cbe311b8d040eebb3bc8cc6c3a3cc762de1a43255edafd179bcdb4'
     '91b8bb698449f13a8a22dd3411f6a7e8430b549c50422dc7afefc641ae03625d7bf11510ae598762c9a68c32'
     'e48fc87ef611deffe91e1ceab4811dca2f5f51206178ec7beaeccecfa74da24f'),
    (MODES[9], 0xb9dd9576, '0d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698e',
     '3efea2fc855179395289c926d8843999bcdf1f8dad546907c04e46b95b24ce5ef4e6fd627c6f8fe7bb3e37b7'
     '2de09367d67b129748c8ee5ed48c3873d3c10b80419f7590f8e6990b5a6f76a4d740de671a0ce65d637d0bf0'
     'ed58b5888900608718bb15438581a5521c09d9fc928239a5dc6c6e0f087d607266377cee0f9c69a005a80fcf'
     '6f5e2cfb462f65c62bbd4f9f571bd9364f20a767dbf7a332d535709ca1b0ef87b46b6e5c6ce44caf40486d81'
     '8f7468bc1c74bd8dc83d2d9cc9604b1507245a671a096c5b6c1ec53a5f75d2067d251e49eab18fa1ad774b0a'
     '884845f01b7873b88c0632656dc5045060c976d3',
     '683f224392bc13f95e917a2003138948dc8970c212f54aa94cfbf4b52556f8060313e38513fb416013457350'
     'a26432cc4d79b1707741898c1e2d89fb55a29264f88f670a5729ded129e847a8ef504e20cc7491cff4d6d9a3'
     '4aae8a244254ad3ff8635876dcfd20252ab6633a8e819d39a348c0caf63940e689d0f3936fa777764c5eb094'
     '2a9c3be0436e30071db779b34ba647e5f6d5fc3c04791efd53e4de5c51789a1e723ebd805b3152cc784597fe'
     '1551fcf5df8f89eadd113ae5e0ae328cef197904c9f63fd0ad7a9da03194e9ed3f21564cd9c95db69ded715b'
     '6b542b09e7992263b065d50617f1617a68f9e6a4'),
    (CONTROL, 0x240fe2d9, '0d32577ca1c6eb10355a7fa4c9ee13385d82a7cc',
     '185ea903faf716420ab444ffbbeb54983cff1d0e254a0c95a051d1b5c17d82721730782df90944d3aecd034b'
     'cc',
     'ab50d4a7c6978e6dfa96ddc1d1340073e49c162ccf0a7f8f0f51e956091e675df59d2010929173e0fa267f84'
     '26'),
    (MODES[2], 0xb9dd9576, '0d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c4166',
     'cda9c6ef1995395596fbd8aa43fa7af55789a8a63310b9578836cf3e7ef4ffb9d0f2b85d2603ba623f317546'
     '3823946966bc972431f000253dc70f17698553c603da9f0cfa934f92844c61a95228aeb44c4c29ad18e19960'
     'd2f1d561395d33200dbfb50398df82a34810450038658f1fd233be171628e329',
     'a2996ca0e64aca01d933f610651464029acdb3de10f91a758bb2866d20c44c3ed8e7a8b287d4f1a2a4ab30b0'
     '874a3f8a9c5c27ddf694161209e02a4b760f0b4328de6c8cf1b77c27bb7e1e3b4f1b1e366b4dd857c74c8552'
     'a54c64779fe51bea1eea0f4226d3b6ce135557a16aa97e79b873734686509f44'),
], ids=['ack-4f', 'qpsk-r1/5', 'fsk16r25-ctl', 'fsk16r25-r1/3'])
def test_codewords(mode, check, payload, first, second):
    for i, expected in enumerate((first, second)):
        assert np.packbits(encode(mode, bytes.fromhex(payload), check, i, i)).tobytes().hex() == expected


def test_short_answers():
    words = short_answers(KEY, 1, 3, 2)
    assert hexed(words[0]) == '3dd2da655e1f0ff1e83621e40fe517e7616cf400405e020c14aac70c9b47347a'
    assert hexed(words[7]) == '41d3ecbf03f68fa8e3f86b8167ce32cf13cd2fdb0a8befbbc31d75f10bd317aa'
