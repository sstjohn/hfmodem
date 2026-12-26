# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hashlib import sha256

import numpy as np
import pytest

from hfmodem.goshawk.binary import shifts
from hfmodem.goshawk.codec import code, checksum, decode, encode, scramble
from hfmodem.goshawk.modes import MODES, CONTROL, labels


def digest(x):
    return sha256(x).hexdigest()[:16]


def numbers(x):
    return digest(np.asarray(x, '<i4').tobytes())


def test_checks():
    assert [checksum(b'123456789', w) for w in (16, 24, 32)] == [0x29b1, 0x4f9fd0, 0xcbf43926]
    assert [np.packbits(scramble(i)[:64]).tobytes().hex() for i in (0,1,2,5,63)] == [
        '08c272ac37a6e450','0846139561bd3722','108c272ac37a6e45','d1e7cd8a91c6d5c4','f6496fc9a9980c65']


@pytest.mark.parametrize('graph,z,reference', [
    (1, 36, '9ce1d837084cb255'),     (1, 72, '7f316b567cc2911c'),     (1, 104, 'ffcba74b1179e8f7'),
    (1, 144, '14ee917067239df4'),     (1, 160, 'ae8311e1eea5e7a0'),     (2, 26, '4c89e16e4801e49a'),
    (2, 32, '7d8adc91503a9f28'),     (2, 40, '979ab0caded81d63'),     (2, 44, '1fa8a904d35e3ba4'),
    (2, 48, 'a1d4a39d03985c52'),     (2, 60, 'f1b8d1a5c8149a91'),     (2, 64, '88de3398614d39e1'),
    (2, 72, '3c2ec0c7fdf93348'),     (2, 96, 'fda7756b28992a90'),     (2, 104, 'a88e4fb4317ced79'),
    (2, 128, '92b5cd8ce806359a'),     (2, 144, '5ced90fa0527fd37'),     (2, 176, '6ecd1733857746fb'),
    (2, 192, '389014a026d0d3c3'),     (2, 240, '3ca90f9230068fc2'),     (2, 256, '8aff08ced53b2c45'),
])
def test_shifts(graph, z, reference):
    assert numbers(shifts(graph, z)) == reference


@pytest.mark.parametrize('p,k,reference,first,extra', [
    (3, 320, '750d8f4d830101d3', '161·7 285·2 36·5 94·1', '99·5 301·3 320·1'),
    (3, 480, '8324a38a77fdf50e', '181·3 214·4 6·3 53·2 72·5', '99·5 301·3 320·1'),
    (4, 320, '00afcfe17885f105', '124·8 158·13 239·1 37·1', '106·9 38·9 240·4'),
    (4, 480, 'ef99dd0315c53e67', '135·11 142·8 229·11 12·14 42·3', '74·11 226·6 240·3'),
    (5, 320, '2c686456853e7777', '111·1 144·30 15·26', '59·22 181·12 192·5'),
    (5, 480, 'a69380500f643482', '96·2 122·14 1·6 21·24 53·6 55·20', '59·22 181·12 192·5'),
    (5, 640, '8b1fbbf40b65ce54', '100·27 142·12 158·30 182·28 8·1 26·4 39·4 60·21 75·12', '59·22 181·12 192·5'),
])
def test_positions(p, k, reference, first, extra):
    c = code(next(m for m in MODES.values() if m.code == 'tone' and m.q == p and m.k == k))
    for i, expected in [(0, first), (c.base, extra)]:
        assert ' '.join(f'{col}·{a}' for col, a in zip(*c.rows[i])) == expected
    assert numbers(c.info) == reference


@pytest.mark.parametrize('rec,reference', [
    (48, '37306931b160fd57 89fff468daef1c8f b3d80bab87a36f61'),
    (45, 'bb3b04da7354c738 9fcd75c409d3e747 21fe974aa3b82dd8'),
    (46, 'c81e1d4412b79454 175379d33e931180 a6c7a9b9d746dae3'),
    (47, 'd5d2e75fc2b4c32b 858fa4ff8154b12d 9e5a9c336fff7615'),
    (49, 'e548e55600be7e41 c9537e4e1d0c9687 61b5425a3850c157'),
    (51, '6dbda44d582d1293 5752ed1749c112ae 5c03ec2231a42639'),
    (52, 'be9defb72e5229f0 b72035ad01e0ec59 ef6ec8b70e0e4b69'),
    (50, '7f5f1ab41c960282 943275064c6e3712 3006909c1499d48d'),
    (-1, '3542f82c7168575a 0beb5494180aefa0 a80d6b8133e7dc38'),
    (9, '7e37afee429eb0fd 2b71a7cab9592e5b b0172fb21f1ee0d1 a9cae771b561705b 145938cd12d2bfb5'),
    (10, '8c6d8c0c430211ad fb4dd6d060c00944 0550076c366c72ce 34b563fa94da22a2 9ed0fdf5fbeda1cb'),
    (12, 'ca9938f6b51da26a 4a9f77cfac3b7775 4b66bb54cb4f49e8 9c3c8026ec212a7c 9b3d13dd38f01523'),
    (14, '09c784a87aee2da5 59440f2dcc45f60f 081e9ea50720aa12 337d4d5831cc6a1d 74bba2b63ba96456'),
    (16, '3c4ce8c8b6faaaff 5ce9d08669b138bf a1b9021972ba23de cd33616499f37308 3b9f8add42eeb51a'),
    (18, 'f11e59fa48cde82a 3a4832c2e624a64e d9cf21c079f90ae6 b8e850fa997107cc a099c4ca543f3e16'),
    (40, '3632407a9184cc0a 72132f203a152eca a5ae0ada55e5cde4 2f693772140ae6fe 4724e03221c80874'),
    (41, '89a70ced98a04e90 0a9155c2d23c474d 6ed4f4fdb2974b9c 0a9155c2d23c474d 6ed4f4fdb2974b9c'),
    (42, 'e30fd640106596d0 9c72fbc1d5af5706 907aaa69035a47cd cd3f3bab3046c5f6 9c72fbc1d5af5706'),
    (43, '8726920aaa0ac165 3204aa7cd4a4316e a4ffb564ae145a85 a143b16ef59a2735 359cf78a908c5500'),
    (44, '09c784a87aee2da5 59440f2dcc45f60f 081e9ea50720aa12 337d4d5831cc6a1d 74bba2b63ba96456'),
    (30, '194c481d660f9468 48646ad93aedd324 b94e74975729f7ae 83d328ca21b91014 4b5630ba3e9a9c0e'),
    (31, 'c1b8ab2188fcdbd3 1cbf779c8adaf437 d4978130b64eea3e 88bb2d3c4eaadef6 5bdb831d132f286f'),
    (32, '9bb43e912a284005 7006187df605d9be 83eead0cd6008542 77dec737cc1976c3 d9ca9cdd97148b70'),
    (33, '21ee06423130547c 0ab299178d24f6d3 b388d095caabcf85 5e1b407c7c557848 2817b9cf15a2edbb'),
    (34, 'aeccfe71e72e337a 7bfc23ef30eadac5 85e7c459c2905d46 bd01cdd1f8516a98 42bb7b711622685c'),
    (35, '71a1940869d95f2d ea193cf96622c33d 0fe070a27ac80abe 77c5d397e45556a2 6873d8f56b27a039'),
    (36, '183b79a1c702d05a 3f9c94112ea1f896 dcf7c922b7e33c33 630f1258227d8b7b 8d7080c0cf102e1b'),
    (37, 'ede92489d284d16f 9d27ece8d6c650bd d97953eaa837c853 b1e782aa0445edee 8e5eeb4af7645dcc'),
    (38, '8b7fcd7c05c37000 613b655c381a8978 9223ab077a07032a ec4f35e6b9ae61cd b1c55c5fff1238c8'),
    (39, 'b0c42f653c76d28e 81e0cb646a249c9a f7a44daf77d5c8b0 af4064af8ec5ebd8 0ea95c7440d5692e'),
    (11, '8f3faaabed09b458 c48ed9221bd53666 6b562aea9a2fb2df 5e0ce73721536a42 c9b9bf793af94e61'),
    (13, '8fe1428972f06c6b dde382823c68f977 9f9ac0e0eac641f7 4f1446fc0d0ad955 7c022df41a37c63f'),
    (15, '53c4e81b632064ff eb7aea60b01baa75 880810f60688c13e 5e5ebffbf7a28a49 7573c65072d403e8'),
    (19, 'cbfe6c3d81a305a4 9ba262bb803ee57c 83d11ea6c5ffc1d1 fed61279b69acc20 0a1492b4ad1a1b2b'),
    (17, 'a4febaf06bd28f5a 211b225cbd91478d c56ebeda43c60123 f239b1b7b09d1a13 a5e5cf1e3618f0a8'),
    (20, '15916b256cf0a446 0483d080db5dbee2 a6f2a81148f7909b 90d5841bae767aa2 38df63c0c7f033b9'),
    (21, '933981895f926171 a6f214dd165d5262 58fc4ae7c7bf5f02 d8622d2e1cca1e35 3290fa4a9c0183f2'),
    (22, '81573df9e017bd80 1432f03c1a7c79af f85182ef13087fab 1a9465fab027a879 1ae097f3e9a10c35'),
    (23, '061704ee40587e42 4f1aa7e3902361a7 e94dbf2a0fd2c518 e95d052701a93eb1 f7069b1881ea874b'),
    (24, 'd82ad653239d6b2f f0eb065f7358a915 32dbf0c7c15776ae 7b2469f05c2f101a fb1c390fb450df19'),
    (26, '4d12e22e6cc8171b b9a5d0203be7c94a eaa63c3ce2273ee9 7956dc543623230e 028155b7a7ad5824'),
    (25, 'c5810e389ff22aee 222bdc92770bc590 f7d9de2712dfecf7 6046e37491311b3a 152f548abdf8b8c4'),
    (27, '18467d9e174a96a0 16933e8ceeaf0bdb da5d34c8d03a3502 f34bd749677b2ab2 c3b4aa61a865efaf'),
    (28, '6abdf131eca1bd39 5220f4f4f19f3726 326f1c5436655c37 0423f2c749b04936 a8d0d13eb9ce40bf'),
    (29, 'd8172383d87691d5 33cc762996c65757 9f77b8e1cb0cf4b6 31186b56017e1d59 f6b03272483d2262'),
    (2, '7d5a8a3d8dc60c0f 6d79c6e83f5cc0c6 013a1d41bfc2e733 6d79c6e83f5cc0c6 013a1d41bfc2e733'),
    (3, '2952b5cc8e3b8c89 c765ca7826e824cd e86f90f8cd3a8dcb 717d4067502e1925 c765ca7826e824cd'),
    (4, '5752ed1749c112ae 68c10ffedfbc89b4 606a3490b6860f52 68c10ffedfbc89b4 606a3490b6860f52'),
    (5, 'aab62910f2c18b6b 31dbc097f089c340 5c09564d3e4836a7 c7561e737b7ede25 31dbc097f089c340'),
    (6, 'e9fc32c697b77336 571401a855735dce 963e8c5b5616d5ea 571401a855735dce 963e8c5b5616d5ea'),
    (7, 'cb60f51a0ea425b3 b2d2ffb71c88233f 2b91456b5435769c d123f6471f81cc2b b2d2ffb71c88233f'),
    (8, 'dc862b8da5463b03 35170888fd98a787 9d4dcc57139cde73 7d754cd97a6dd431 759202842613a38a'),
])
def test_versions(rec, reference):
    mode = CONTROL if rec < 0 else MODES[rec]
    payload = bytes(i % 256 for i in range(mode.size))
    c = code(mode)
    refs = reference.split()
    if mode.code == 'polar':
        assert numbers(np.sort(c.info)) == refs.pop(0)
    assert numbers(c.order) == refs.pop(0)
    for v, ref in enumerate(refs):
        sent = encode(mode, payload, version=v)
        assert digest(np.packbits(sent)) == ref
    sent = encode(mode, payload, 1234, 2)
    soft = (np.eye(1 << mode.q)[labels(sent, mode.q)]*10 if mode.code == 'tone' else 8.-16.*sent)
    assert decode(mode, c.observe(soft, 0), 2) == (payload, 1234)
