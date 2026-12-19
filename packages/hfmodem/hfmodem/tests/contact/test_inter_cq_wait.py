# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.tests.contact.test_vchat import Desk


@pytest.mark.parametrize('flag', ['pending', 'ptt'])
@pytest.mark.parametrize('exit', ['stop', 'timeout', 'command'])
def test_inter_cq_wait_can_end_while_the_host_stays_pending(flag, exit):
    desk = Desk()
    s = desk.session
    s.repeat = True
    wait = s._between()
    next(wait)
    s.steps = wait
    setattr(desk.host.client, flag, True)
    if exit == 'stop':
        s.command('/stop')
    elif exit == 'timeout':
        desk.host.now += s.wait_seconds
    else:
        began = desk.host.now
        s._settle_outgoing()
        assert s.steps is None and not s.repeat
        assert desk.host.now - began < 1
        assert not desk.ids
        return
    with pytest.raises(StopIteration) as ended:
        next(wait)
    assert ended.value.value is False
    assert not desk.ids
