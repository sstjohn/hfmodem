# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Actual private-pipe framing, including fragmented IPC writes."""
import struct
import subprocess
import sys
import time

import numpy as np


def transcript(fragment):
    process = subprocess.Popen([sys.executable, '-m', 'hfmodem.kestrel.host.staged_pipe',
        '500', 'W9SSJ', 'W1AW', 'true', 'OFF'], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    events, pcm = [], []

    def exact(n):
        out = bytearray()
        while len(out) < n:
            part = process.stdout.read(n-len(out))
            assert part, process.stderr.read().decode()
            out.extend(part)
        return bytes(out)

    def request(line, samples=0, output=0):
        packet = (line+'\n').encode() + bytes(samples*8)
        for start in range(0, len(packet), fragment):
            process.stdin.write(packet[start:start+fragment])
            process.stdin.flush()
        if fragment < 64:
            time.sleep(.001)
        n, = struct.unpack('<I', exact(4))
        events.append(exact(n).decode())
        if output:
            pcm.append(np.frombuffer(exact(output*8), '<f8'))

    try:
        for stage in ('COMPLETE', 'TX-COMPLETE', 'RX', 'HOST', 'TIMERS'):
            request(f'STAGE 0 {stage} 0')
        request('BARRIER 0')
        request('TX 0 137', output=137)
        for stage in ('COMPLETE', 'TX-COMPLETE', 'RX'):
            request(f'STAGE 137 {stage} {137 if stage == "RX" else 0}',
                    samples=137 if stage == 'RX' else 0)
        request('HOST 137 0 CONNECT')
        request('STAGE 137 TIMERS 0')
        request('BARRIER 137')
        request('TX 137 480', output=480)
        request('STAGE 617 COMPLETE 0')
        at, count = 617, 480
        while True:
            for stage in ('TX-COMPLETE', 'RX', 'HOST', 'TIMERS'):
                request(f'STAGE {at} {stage} {count if stage == "RX" else 0}',
                        samples=count if stage == 'RX' else 0)
            request(f'BARRIER {at}')
            if at == 84137:
                break
            count = min(480, 84137-at)
            request(f'TX {at} {count}', output=count)
            at += count
            request(f'STAGE {at} COMPLETE 0')
        process.stdin.close()
        assert process.wait(timeout=20) == 0, process.stderr.read().decode()
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=20)
        process.stdout.close()
        process.stderr.close()
    return events, pcm


def test_ipc_fragmentation_does_not_change_native_pcm_or_event_order():
    events_a, pcm_a = transcript(4096)
    events_b, pcm_b = transcript(7)
    assert events_a == events_b
    assert events_a[10].endswith('HOST-ACK 137 0\n')
    assert 'PTT ON' in events_a[10]
    unkey = [event for event in events_a if 'PTT OFF' in event]
    assert len(unkey) == 1
    assert unkey[0].endswith('STAGE-ACK 84137 TX-COMPLETE\n')
    assert events_a[12] == 'BARRIER-ACK 137 84137\n'
    assert len(pcm_a) == len(pcm_b)
    assert sum(map(len, pcm_a)) == sum(map(len, pcm_b)) == 84137
    for a, b in zip(pcm_a, pcm_b):
        assert len(a) == len(b)
        # IPC fragmentation must preserve the live waveform exactly; there is
        # no stored sample hash or platform-specific reference here.
        np.testing.assert_array_equal(a, b)


def test_pipe_admits_the_sweep_bulk_payload():
    packet = b'HOST 0 0 SEND ' + (bytes(range(256))*256).hex().encode() + b'\n'
    result = subprocess.run([sys.executable, '-m', 'hfmodem.kestrel.host.staged_pipe',
        '500', 'W9SSJ', 'W1AW', 'true', 'OFF'], input=packet,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    assert result.returncode == 0, result.stderr.decode()
    count, = struct.unpack('<I', result.stdout[:4])
    assert len(result.stdout) == count + 4
    assert result.stdout[4:].endswith(b'HOST-ACK 0 0\n')
