# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.core.downloads import flat, is_flat, save_file


@pytest.mark.parametrize('name,kept', [
    ('notes.txt', 'notes.txt'),
    ('net 12:30.txt', 'net 12_30.txt'),
    ('../../etc/passwd', 'passwd'),
    ('C:\\logs\\a|b.adi', 'a_b.adi'),
    ('tab\there\udc80.txt', 'tab_here_.txt'),
    ('..', 'file'), ('', 'file'), ('folder/', 'file'), ('trailing. ', 'trailing'),
    ('é' * 200 + '.jpeg', 'é' * 125 + '.jpeg'),
])
def test_a_name_from_the_air_becomes_one_plain_file_name(tmp_path, name, kept):
    assert flat(name) == kept and is_flat(kept)
    path = save_file(tmp_path, flat(name), b'data')
    assert path.read_bytes() == b'data' and path.parent.parent == tmp_path


@pytest.mark.parametrize('name', ['', '..', 'a/b', 'a:b', ' a', 'a.', 'a\n', 'é' * 128])
def test_only_a_plain_name_is_saved_as_given(tmp_path, name):
    with pytest.raises(ValueError):
        save_file(tmp_path, name, b'data')
    assert not list(tmp_path.iterdir())
