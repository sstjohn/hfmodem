# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.contact import vchat as v
from hfmodem.contact.wire_profile import ArdopWireProfile
from hfmodem.tests.contact.test_pchat_qsy import linked, receive, move, CF


@pytest.mark.parametrize('proposer', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_ardop_grammar_qsy_keeps_link_and_recovers_to_cf(tmp_path, proposer, failure):
    d = linked(tmp_path)
    profile = ArdopWireProfile()
    d.host.client.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
    d.host.client._messages = profile.parser()
    generation = d.host.client.link_generation
    if proposer:
        receive(d, profile.frame('<Q>'))
        d.session.command('/qsy 1')
        d.tick()
        assert d.host.data.sent[-1] == profile.frame('<Q:-250>')
        receive(d, profile.frame('<QSYR>'))
    else:
        receive(d, profile.frame('<QSYD>'))
        assert d.host.data.sent[-1] == profile.frame('<QSYR>')
    move(d)
    assert d.tunes == [CF - 2500]
    if failure:
        d.host.now += 25
        d.tick()
    else:
        receive(d, profile.frame('<TL>'))
    d.drive()
    assert d.flow.dial == (CF if failure else CF - 2500)
    assert d.tunes == ([CF - 2500, CF] if failure else [CF - 2500])
    assert d.host.client.link_generation == generation
    assert not any(x in d.sent for x in ('DISCONNECT', 'ABORT', 'CONNECT'))


@pytest.mark.parametrize('width,spacing,step', [(200, 750, 750), (500, 750, 750),
                                              (1000, 750, 1500), (2000, 750, 2500),
                                              (500, 2500, 2500)])
def test_ardop_step_fits_bandwidth_and_channel(tmp_path, width, spacing, step):
    d = linked(tmp_path)
    d.flow.wire_profile = ArdopWireProfile()
    d.host.client.bandwidth = width
    d.flow._channel = replace(d.flow.channel_plan, spacing_hz=spacing)
    assert d.flow.qsy_step_hz == step
    assert d.flow.received_qsy_target('<QSYD>', CF) == CF - step


@pytest.mark.parametrize('failure', [False, True])
def test_ardop_follows_bare_step_on_a_narrow_calling_channel(tmp_path, failure):
    from hfmodem.contact.chat_channels import vara_channel
    d = linked(tmp_path)
    profile = ArdopWireProfile()
    d.host.client.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
    d.host.client._messages = profile.parser()
    d.flow._channel = vara_channel(20)
    origin = d.flow.dial = d.flow.calling_hz
    receive(d, profile.frame('<QSYD>'))
    move(d)
    assert d.tunes == [origin - 750]
    if failure:
        d.host.now += 25
        d.tick()
    else:
        receive(d, profile.frame('<TL>'))
    d.drive()
    assert d.flow.dial == (origin if failure else origin - 750)


@pytest.mark.parametrize('record', [b'3 BBS', b'5 BBS~#'])
def test_ardop_reads_counted_chat_with_or_without_a_terminator(tmp_path, record):
    d = linked(tmp_path)
    profile = ArdopWireProfile()
    d.host.client.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
    d.host.client._messages = profile.parser()
    receive(d, record)
    assert d.host.client.messages[-1][1] == 'BBS'
    assert d.host.client.peer_grammar


def test_ardop_records_count_the_bytes_their_parser_reads():
    profile = ArdopWireProfile()
    text = 'é <NAME:José> »'
    framed = profile.frame(text)
    assert framed == b'%d ' % len(text.encode('utf-8')) + text.encode('utf-8')
    assert profile.parser().feed(framed) == [text.encode('utf-8')]
