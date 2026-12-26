# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np

from hfmodem.goshawk.draw import Draw


def test_draws():
    assert Draw(5).integers(2, 16).tolist() == [1,1,0,1,0,1,1,0,1,0,0,0,1,0,0,0]
    assert Draw(5).permutation(12).tolist() == [9,11,1,3,2,4,6,7,0,10,5,8]
    rng = Draw(5)
    np.testing.assert_allclose([rng.random() for _ in range(3)], [.8050029237,.8079407897,.5153255610])
    rng = Draw(5)
    np.testing.assert_allclose([rng.normal() for _ in range(3)], [-.8019314253,-1.3243589956,-.2483616221])
