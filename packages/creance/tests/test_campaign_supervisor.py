# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Campaign repeat/retry exercises real supervisor/session ownership, no radio."""
import sys

from creance.campaign import Run, run_campaign
from creance.config import Config, InitiatorConfig, ModemConfig, ResponderConfig, SiteConfig
from creance import initiator
from hfhost import supervisor
from hfhost.client import ModemError


def test_campaign_repeat_and_retry_reuse_supervisor(tmp_path, monkeypatch):
    config = Config(site=SiteConfig(name='fixture', mycall='N0CAL'),
                    responder=ResponderConfig(), initiator=InitiatorConfig(max_session_s=.5),
                    modems=(ModemConfig(name='m', cmd_port=1, data_port=0,
                            spawn=(sys.executable, '-c', 'import time; time.sleep(60)')),))
    attempts, children = [], []
    spawn, terminate = supervisor.spawn_child, supervisor._terminate
    def tracked(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child
    def open_link(*args, **kwargs):
        attempts.append(True)
        raise ModemError('fixture session failure')
    monkeypatch.setattr(supervisor, 'spawn_child', tracked)
    monkeypatch.setattr(supervisor, '_terminate', lambda p, grace: terminate(p, .02))
    monkeypatch.setattr(supervisor, 'probe', lambda *args: False)
    monkeypatch.setattr(initiator, 'open_link', open_link)
    metrics, _ = run_campaign(config, [Run(modem='m', dst='N0CAL', scenario='connect',
                                          repeat=2, retries=1)], results_root=tmp_path)
    assert len(metrics) == 2
    assert len(attempts) == len(children) == 4
    assert all(child.retired and child.proc.poll() is not None for child in children)
