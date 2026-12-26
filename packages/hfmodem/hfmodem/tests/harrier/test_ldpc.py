# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.harrier.ldpc import FT8, JS8


def words(rng, count, code=FT8):
    return np.array([code.encode(rng.integers(0, 2, code.k)) for _ in range(count)])


def test_the_code_has_the_published_shape():
    assert FT8.bit_checks.shape == (174, 3)
    per_check = np.bincount(FT8.bit_checks.ravel())
    assert len(per_check) == 83 and set(per_check) == {6, 7}


def test_the_generator_is_the_published_one():
    # First and last rows of generator.dat.
    first = "10000011001010011100111000010001101111110011000111101010111101010000100111110010" \
            "01111111110"
    last = "01100000100011001100100001010111010110010100101111111011101101010101110101101001" \
           "01100000000"
    for row, text in ((0, first), (-1, last)):
        np.testing.assert_array_equal(FT8.generator[row], [int(c) for c in text])


#: Frames as JS8 stations sent them at the normal speed, parity first.
JS8_FRAMES = (
    0x068aded7db9d3c526a730715afb647b1dc71f770185c,
    0x2a09885452ea2b8659184ba5af9ff6040431fa682ae4,
    0x068aded7db9d3c526a730715afb647b1dc71f770185c,
    0x2a09885452ea2b8659184ba5af9ff6040431fa682ae4,
    0x15f1c5e5ee8fc83bf8440beaa53dc8ad37cf257f9714,
    0x2ca465246be3090e7e1d01f1bc120f2b83b1e37f89e2,
    0x37ed255893eb706a412df977627fffffffffffffacbe,
)


def test_the_js8_encoder_gives_the_parity_of_recorded_frames():
    for frame in JS8_FRAMES:
        sent = np.array([int(c) for c in f"{frame:0174b}"], dtype=np.uint8)
        word = np.roll(sent, 87)
        assert JS8.valid(word[None]).all()
        np.testing.assert_array_equal(JS8.encode(word[:87]), word)


def test_js8_reads_noisy_words_whose_last_message_bit_is_zero():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, (40, 87))
    bits[:, 86] = 0
    sent = np.array([JS8.encode(b) for b in bits])
    soft = 4 * (2.0 * sent - 1 + rng.normal(scale=0.7, size=sent.shape))
    got, done = JS8.propagate(soft)
    assert done.sum() >= 36
    np.testing.assert_array_equal(got[done], sent[done])
    assert (JS8.ordered(soft[0])[0] == sent[0]).all()


def test_js8_refuses_a_last_message_bit_of_one():
    bits = np.zeros(87, dtype=np.uint8)
    bits[86] = 1
    with pytest.raises(ValueError):
        JS8.encode(bits)
    word = JS8.encode(np.zeros(87, dtype=np.uint8))
    word[86] = 1
    assert not JS8.valid(word[None]).any()


def test_every_encoded_word_meets_every_check():
    sent = words(np.random.default_rng(1), 20)
    assert FT8.valid(sent).all()
    sent[:, 40] ^= 1
    assert not FT8.valid(sent).any()


def test_belief_propagation_corrects_a_noisy_word():
    rng = np.random.default_rng(2)
    sent = words(rng, 40)
    got, done = FT8.propagate(4 * (2.0 * sent - 1 + rng.normal(scale=0.7, size=sent.shape)))
    assert done.sum() >= 36
    np.testing.assert_array_equal(got[done], sent[done])


def test_ordered_statistics_reads_words_that_propagation_does_not():
    rng = np.random.default_rng(3)
    sent = words(rng, 60)
    soft = 3 * (2.0 * sent - 1 + rng.normal(scale=0.85, size=sent.shape))
    got, done = FT8.propagate(soft)
    by_propagation = (done & (got == sent).all(axis=1)).sum()
    by_order = sum((FT8.ordered(llr, 10)[0] == word).all() for llr, word in zip(soft, sent))
    assert by_order >= by_propagation + 5


def test_ordered_statistics_answers_with_a_codeword_and_its_distance():
    rng = np.random.default_rng(4)
    word, distance = FT8.ordered(rng.normal(size=174))
    assert FT8.valid(word[None]).all() and 0 < distance < 0.5
    sent = words(rng, 1)[0]
    exact, distance = FT8.ordered(2.0 * sent - 1)
    np.testing.assert_array_equal(exact, sent)
    assert abs(distance) < 1e-6
