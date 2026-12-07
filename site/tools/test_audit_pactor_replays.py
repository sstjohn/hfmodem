# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest
from audit_pactor_replays import counts,compare


def test_peer_observations_do_not_imply_decoded_frames():
    result=counts([dict(direction='rx',status='signal candidate'),
                   dict(direction='rx',status='CRC pass',identity_provenance='replay'),
                   dict(direction='rx',status='decoded control',identity_provenance='live log',recording_aligned=False),
                   dict(direction='tx',status='logged PTT interval')])
    assert result['peer_events']==3 and result['identified_peer_frames']==2
    assert result['live_peer_frames']==1 and result['recording_aligned_live']==0
    assert result['replay_peer_frames']==1


def test_comparison_requires_the_same_contacts_and_flags_sparse_originals():
    with pytest.raises(ValueError):compare({'a':[]},{})
    assert compare({'a':[]},{'a':[]})['contacts']['a']['few_peer_before']
