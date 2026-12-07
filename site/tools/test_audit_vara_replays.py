# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest
from audit_vara_replays import compare,counts


def test_renaming_unknown_does_not_count_as_a_decode():
    before=[dict(kind='unknown',status='classified burst')]
    after=[dict(kind='Not decoded: no verified frame identity',status='not decoded',identity_verified=False)]
    report=compare({'contact':before},{'contact':after})
    assert report['before']['unknown']==1 and report['after']['unknown']==0
    assert report['before']['unverified']==report['after']['unverified']==1
    assert report['after']['crc_pass']==0


def test_control_pattern_is_separate_from_crc():
    row=dict(kind='Control · acknowledgement',status='control pattern matched · no CRC',identity_verified=True)
    assert counts([row])['matched_controls']==1 and counts([row])['crc_pass']==0


def test_incomplete_artifact_set_is_refused():
    with pytest.raises(ValueError,match='Contact sets differ'):
        compare({'one':[]},{})


def test_lost_checked_bytes_are_visible():
    frame=dict(kind='Tone L5',status='CRC pass',payloads=[dict(hex='0102abcd')])
    body=dict(kind='Base data L4',status='CRC pass',payloads=[dict(hex='0102')])
    assert compare({'one':[frame]},{'one':[body]})['contacts']['one']['missing_previous_crc_bodies']==[]
    assert compare({'one':[frame]},{'one':[]})['contacts']['one']['missing_previous_crc_bodies']==['0102']


def test_report_regeneration_requires_explicit_overwrite(tmp_path,monkeypatch):
    import audit_vara_replays as audit
    before=tmp_path/'before.json';before.write_text('{"one":[]}')
    after=tmp_path/'after.json';after.write_text('{"one":[]}')
    report=tmp_path/'report.json';report.write_text('keep')
    argv=['audit','--before',str(before),'--after',str(after),'--output',str(report)]
    monkeypatch.setattr('sys.argv',argv)
    with pytest.raises(FileExistsError):audit.main()
    assert report.read_text()=='keep'
    monkeypatch.setattr('sys.argv',argv+['--overwrite'])
    audit.main()
    assert '"contacts"' in report.read_text()


def test_live_identity_is_distinct_from_replay_and_retains_replay_bytes():
    before=dict(kind='Base data L4',status='CRC pass',payloads=[dict(hex='0102')])
    live=dict(before,kind='Data L4',status='live tx frame · CRC not reported',
              identity_provenance='live log',replay_evidence=dict(kind=before['kind'],status=before['status']))
    report=compare({'one':[before]},{'one':[live]})
    assert report['before']['identified_replay']==1
    assert report['after']['identified_live']==1
    assert report['after']['identified_replay']==report['after']['not_identified']==0
    assert report['contacts']['one']['missing_previous_crc_bodies']==[]


def test_legacy_named_transmit_record_is_already_live_evidence():
    event=dict(kind='tx session-confirm',origin='original session timing',status='logged PTT interval')
    assert counts([event])['identified_live']==1
