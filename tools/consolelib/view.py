# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""THE LIVE VIEW: a contact on the terminal, the telemetry in the transcript.

An arm writes one stream and two things read it. The transcripts -- the `tee`
inside `tools/onair.sh --log`, and the `arm.log` `arm.fly` writes beside the tap
-- are what every sweep, `tools/rehear` and the milestone reader are written
against, and they keep every line. The terminal is a person watching a contact
at 1.25 s a cycle, and six lines of arithmetic per depression of the PTT is what
buries it.

So this filters a terminal and never a file. Both writers keep the whole stream
and run `View` only over the copy going to a screen, which is why the rule lives
here rather than at the several hundred places that print. The launcher's own
stage asks `-t 1` first, because the console runs it down a pipe and writes that
pipe to the `arm.log` every analysis reads.

THE SCREEN IS THE CONTACT, ONE LINE FOR EACH EVENT. `hfmodem.contact.overs` turns
a modem's log into what was sent and what was heard; `P4Link`, here, does it for a
PACTOR-4 link. Beside those stand three more kinds of line:

    the work      the message on the way and how much of it the far end has
    problems      a slot missed, samples lost, a transmitter that will not unkey,
                  an identification still owed
    the frame     what the arm is, the power, the channel and level checks, how
                  it ended

Everything else is for the transcript: rig menus and readbacks, claims, the keying
line, callback tables, sample positions, the arithmetic behind a key, the witness
receiver's comings and goings. `LOG_ONLY` names it, and a line that reports a
problem is shown whatever else it matches. A line nobody has named is shown.

A repeated explanation is stated once and then counted on a widening ladder.

`ONAIR_VIEW=full` shows every line.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata

from hfmodem.contact.air import P4_WORDS
from hfmodem.contact.overs import ACK, ARRIVING, LADDER, Overs, PROGRESS, STATION, STREAM, is_text, readable, word
from hfmodem.core.progress import burst_seconds, transmitting
from hfmodem.core import console, goodbye
from hfmodem.shrike.p4turn import LADDER_MEANING, sender_reaction

STAMP = r"^\s*(?:!! )?(?:\d{4}-\d\d-\d\d[ T][\d:,.]+Z? (?:INFO )?)?"
#: What the transcript keeps and the screen leaves out.
LOG_ONLY = re.compile(STAMP + r"(?:" + r"|".join((
    # the rig, the codec and the claim, before and after
    r"codec (?:input|in |out )", r"tap gain ", r"rig (?:reads|meters:|identified|dial|FTDX)", r"other functions on:",
    r"receive and transmit are on the dial", r"VFO \d", r"menu:", r"RFPOWER reads", r"dial [\d.]+(?:,| verified)",
    r"(?:VFO-A|AGC \S+|IPO|\S+-U|width \d+|roofing filter \d+|IF shift \S+ Hz) verified", r"the launcher loads ",
    r"TX witness:", r"CAT_PORT=", r"Recording: ", r"tree: ", r"CLAIM (?:ACQUIRED|INHERITED|PENDING|ADMITTED|CLOSED|RELEASED|MUTEX)",
    r"CAT (?:/dev|COM|ok|note:)", r"rigctld?[ :]", r"delegated rigctld", r"before the gate:", r"judging ", r"argv:",
    r"resolved args:", r"power set to", r"tuned ", r"TX drive ", r"besra on ", r"recording (?:everything|receive audio)",
    r"recorded \d+s of", r"captures:", r"session stream:", r"witness: ", r"pid \d+ -- SIG", r"occupancy (?:check|decision)",
    r"caller ready;", r"PTT is the keying line", r"PTT not keyed at arm", r"PTT line ownership verified",
    r"keying line (?:reads LOW|reads low|handed back . reads LOW)", r"PTT (?:ON|OFF)(?: -> |$)", r"PTT off\.$", r"PTT LINE (?:low|none|vox)$",
    r"force unkey \(", r"CLEANUP COMPLETE", r"confirmed down", r"receiver rms .* -> LIVE", r"receiver readback:",
    r"Winlink password: from", r"\S+ ended \d+ ?\w+.* ago", r"NO TAP:", r"channel is free -- one more", r"\d+s +[-+][\d.]+ dB ",
    r"burst [\d.]+/[\d.]+, shape ", r"the window this rests on", r"native: ", r"cycle budget:", r"P1 control signals sent",
    r"P3 (?:reply clock:|control profile:|adaptation:|changeover:|ENTRY DELAY|readers warmed)", r"P1 DRIVE ", r"MAIL ARM:", r"P3 (?:MAIL|close|bounded)[: ]", r"P3 MAIL ",
    r"SHORT CYCLE PREFERRED", r"NO ENTRY PACKET WILL", r"PACTOR-2 maximum:", r"capture ring:", r"master grid:", r"\*\* P3 ENTRY",
    r"P4 identification: closing (?:CW|unproto) ID present", r"captures written", r"session recording everything", r"-- session summary --",
    r"keyed \d+ of \d+ cycles", r"PTT lead:", r"connect candidates:", r"control signals decoded", r"[\d.]+  \S+(?:  \(PACTOR.*)?$",
    r"packet counters sent:", r"transmit cadence:",
    r"input overflow", r"Announcement:", r"RETRY BUDGETS:", r"--no-p3-fallback:", r"QRM GUARD(?! OFF)", r"EXPERIMENTAL P4",
    r"\[(?:machine|p4 decode budget|robust \w+)\]", r"clocks:", r"caller grid:", r"rpr: mail in process", r"cycle \d+: state",
    # measurement
    r"\[(?:p\d(?: \w+)?|ack|grid|predict|clear|entry|timing|status|speed|traffic|host|capture loss detail)\]",
    r"tx_event ", r"timing event=", r"post-TX level threshold", r"TX METERS", r"host: \d+ s since boot", r"capture clock: (?!.*(?:shortfall|SPLICED)).* 0 xruns, 0 TX underruns",
    r"RX funnel", r"rate ", r"QUEUE BREAK", r"CALLING \S+ ENDED",
    r"ARQ CONNECTION ESTABLISHED", r"\[(?:IDLE|DISC|IRStoISS|ISStoIRS|FECSend|QUIET)\]", r"RX candidate",
    r"!! KEYED INTO ITS BOUNDARY", r"SLOT \d+ IS KEPT",
    # a VARA over in more words than its own line
    r"(?:queued|delivered) \d+ (?:payload )?bytes", r"answered the last over", r"turn released to", r"bracketed burst is not",
    r"continue tail measured", r"resending the link-setup at once", r"\S+ continued at frame", r"\S+'s (?:answer|close|carriers) ",
    r"input live from \+", r"port settled after", r"no rigctld was running", r"daemon keys nothing",
    r"re-acknowledging over", r"a block of that window went unread",
    r"intermediate query \d+/", r"NAK recovery repacketized", r"answering again for over", r"saved positive answer identified",
    r"\S+'s over due at level \d+ was not read", r"link-recovery (?:received|requested)",
    r"capture delivery: .* 0 missing samples", r"no answer . resending", r"closing the session \(", r"close keyed to ",
    r"disconnecting from", r"our quit was answered", r"INITIATING ARQ DISCONNECT", r"BURST-(?:SELECTION|STREAM) ",
    r"\S+ (?:is still keying|has been keying for) ", r"session-responder-idle named inside", r"originating: ",
    r"-- channel \S+ .*no stations identified", r"\[ *[\d.]+\] ",
    # the mail session, which the lines of the contact and the progress line say
    r"mail: (?:stage|banner|remote SID|peer (?:said|sent)|we (?:said|queued)|announcing as|--mail-wait|received |nothing moved|session over|handshake|remote closed)",
    r"mail: (?:prepared |sent )", r"mail: \S+ -> \S+ (?:. connecting|over the held)", r"\[buffered during link\]",
    # the witness receiver
    r"WITNESS(?: \w+)*:", r"(?:[Rr]ecording )?witness unavailable here", r"above stands on its own", r"stands on its own, and",
    r"the whole lag table is:", r"\S+python\S* \S+witness_align",
)) + r")")

#: What the other station answered about one of our messages, or that it now has it.
OUR_MAIL = re.compile(STAMP + r"(mail: [A-Z0-9]{12}: .*)")
#: A problem. It is shown whatever else its line says.
PROBLEM = re.compile(
    r"\*\*\* |NOT CONFIRMED|NOT ADMITTED|REFUSED|\bwarning:|\bWARNING|unverified \(|still (?:keyed|HIGH)|reads HIGH|"
    r"stuck|CAPTURE LOSS: the input lost [1-9]|THE STREAM IS SPLICED|delivery shortfall.*missing|failed to |SLOT \d+ IS GONE|OFF THE AIR|LATE TO THE KEY|TOO QUIET|CLIPPING|DEAF\b.*Raise|"
    r"peer said: (?:[Ll]ogin failed|[Ii]nvalid login)|max retries|the goodbye went unanswered|no decodable traffic|unsupported ->|budget exhausted|closed locally|"
    r"(?:PTT|CAT) .*(?:fail|error|refus|did not)")
#: The other station's words, in a line that only the log needs: the contact's own line quotes them.
PEER_TEXT = re.compile(STAMP + r"(?:\[traffic\] .*\bhex=|\[host\] [rt]x data |mail: (?:banner|peer said): .*\*\*\* \S+ Connected to )")
#: Said by the arm with `!!`, and not a problem: the reply went out where it was due.
SETTLED = re.compile(r"KEYED INTO ITS BOUNDARY|P3 REPLY CLOCK|CHANGEOVER ON THE HELD GRID|P3 ACK GUARD|!! ANSWER SLOT|GRID MOVED BACK|lost 0 samples|"
                     r"P2 call packet never taken|was decided [\d.]+ ms past")

#: A reason, or a condition marked with `!!`, stated once per wording and then counted.
RECURRING = re.compile(r"^\s*(?:\[\w[\w ]*\]|!!|\*\*\* )|CAPTURE LOSS")

#: What is wrong inside a line whose other half is measurement.
FAILURES = re.compile(r"SLOT \d+ IS GONE")

_NUMBER = re.compile(r"\d+")


def problem(line: str):
    return None if PEER_TEXT.match(line) else PROBLEM.search(line)


def diagnostic(line: str) -> str:
    fault = FAILURES.search(line)
    return (line[fault.start():] if fault else line).strip()


def wording(line: str) -> str:
    """Group repeated diagnostics without their changing numbers."""
    return _NUMBER.sub("#", diagnostic(line))


P4_BEGINS = re.compile(r"\[p4 (?:probe|link|experiment)\]|^\s*TX\[\d+\] P4 ")
def ladder_meaning(short):
    value = re.match(r"v(\d+)", short or '')
    return value and LADDER_MEANING.get(int(value.group(1)), 'meaning unknown')


P4_OBS = re.compile(
    r"\[p4 link\] (\w+) (\S+) (new|enriched|duplicate|confirmed|contradicted|expired|extended) "
    r"at ([\d.]+) (provisional|full) .*cfo=([-+]?[\d.]+)Hz(?: status=0x([0-9a-f]{2}) CRC=valid)?")
P4_FRAME = re.compile(r"\[p4 frame\] (\w+) at ([\d.]+) status=0x([0-9a-f]{2}) data=([0-9a-f]*)")
P4_RECEIVED = re.compile(r"\[p4 received\]")
P4_DECISION = re.compile(
    r"\[p4 decision\] (\w+) peer=([\d.]+) expect=(\w+) key=(\S+) reason=(.+?); margin=([-\d.]+)ms")
P4_OVER = re.compile(r"\[p4 over\] at [\d.]+ (.*)")
P4_SILENT = re.compile(r"\[p4 link\] no live packet at ([\d.]+); silent (\d+/(?:\d+|-))")
P4_UNREAD = re.compile(r"\[p4 link\] BREAKIN_UNREAD (\d+) ")
P4_DETAIL = re.compile(r"\[p4 detail\] (.+?) at ([\d.]+)(.*)")
P4_TX = re.compile(r"^\s*TX\[\d+\] P4 (?:LINK )?(.+?)\s+\([\d.]+s\)\s+--")
P4_KEYED = re.compile(r"\[p4 link\] Keyed (\w+) status=0x([0-9a-f]{2}) payload=(b(['\"]).*\4) at ([\d.]+)")
P4_REFUSED = re.compile(r"\[p4 link\] Refused (.+?): (\w+) at ([\d.]+)")
P4_DOWN = re.compile(r"\[p4 link\] LINK DOWN: (.*)")
P4_LOSS = re.compile(r"CAPTURE LOSS: the input lost (\d+) samples \((\d+) ms\) by ([\d.]+) in the P4 link")
P4_LISTENED = re.compile(r"\[p4 probe\] listened to ([\d.]+); (entry ceiling .*)")
#: A cycle's lines, flushed together after its key. Its `[p4 over]` closes it.
P4_CYCLE = re.compile(r"\[p4 (?:link\] (?:\w+ \S+ \w+ at |no live packet|BREAKIN_UNREAD)"
                      r"|frame\]|decision\]|read\]|detail\]|cycle\])")
#: Timing and accounting the transcript keeps and the over already says.
P4_QUIET = re.compile(r"\[p4 (?:query|key\] at |probe\] query schedule|probe\] (?:robust|chirp|reply) \d)"
                      r"|\[p4 link\] .* responds to key |^P4 link: ")
MAIL = re.compile(r"^(?:\S+ \S+Z )?mail: |^\s*\[mail\] ")
COMPOSED = re.compile(r"^mail: we (?:said|queued): (.*)")
#: A carrier that moves this far off the one the link was tracking gets a line.
CARRIER_JUMP_HZ = 6.0


def brief(line: str) -> str:
    """A long explanation's first sentence; the transcript has the rest. What is wrong is
    never in the part left out."""
    cut = re.match(r"(.{40,150}?)(?:\. | \(|; | -- |, so ).{40,}", line)
    if not cut or PROBLEM.search(line) and not PROBLEM.search(cut[1]):
        return line
    return OnScreen(cut[1] + ("\n" if line.endswith("\n") else ""))


#: What a PACTOR-4 link is doing in each state.
P4_STATES = dict(ISS_LADDER='link setup', ISS_HOLD='our turn, nothing to send', ISS_HANDBACK='we give the turn',
                 ISS_GRANT='we take the turn', IRS_BREAKIN='we ask for the turn',
                 ISS_DATA_ACK='answer too weak to trust; sending it again')


def p4_state(state):
    return P4_STATES.get(state) or ('closing' if state.endswith('CLOSE') else 'we send' if state.startswith('ISS')
                                    else 'they send' if state.startswith('IRS') else state)


class OnScreen(str):
    """A line made for the screen from lines the transcript already has."""


class Status(OnScreen):
    """The state of the work, kept on the last row of a terminal."""


class TransferStatus(Status):
    """An answer from the other station, kept even in a plain log."""


class Timing(OnScreen):
    """An invisible key or unkey for a live row."""

    def __new__(cls, seconds):
        row = super().__new__(cls)
        row.seconds = seconds
        return row


def _fields(text: str) -> dict:
    return dict(re.findall(r"(\w+)=(\S+)", text))


class P4Link:
    """A P4 link, over by over. `feed` returns the screen's lines for a line, and
    whether the line itself is still left to the ordinary rules."""

    def __init__(self):
        self.active = self.ended = False
        self.cycle = self._fresh()
        self.ours = None
        self.held = []
        self.state = self.carrier = None
        self.run = (None, 0, '')
        self.our_run = (None, 0)
        self.answered = False
        self.decoded = self.keys = self.greeting = 0
        self.keyed_text = ''
        self.frames = {}
        self.failure = None
        self.unmeasured_controls = {}
        self.echoed = []
        self.words = {}             # each way's last word, for what the next one means
        self.packets = [(0., None)] # our last packets, and the one the peer's last word answered
        self.answered_packet = None
        self.mail = None
        self.data_in = False
        self.carried = lambda data, way: f'"{readable(data)}"'

    @staticmethod
    def _fresh():
        return dict(heard=[], decision=None, over=None, silent=None, unread=None, details=[])

    def feed(self, line: str):
        if not self.active:
            if not P4_BEGINS.search(line):
                return [], True
            self.active = True
        if self.ended:
            return self._after(line)
        if P4_RECEIVED.search(line):
            return self._echo_received(), False
        refused = P4_REFUSED.search(line)
        if refused:
            if self.ours is not None and 'refused' not in self.ours:
                self.keys -= 1
            self.ours = dict(refused=refused.group(1), label=refused.group(2),
                             at=float(refused.group(3)))
            return [], False
        if P4_CYCLE.search(line):
            shown = self._render() if self._next_cycle(line) else []
            self._collect(line)
            return shown, False
        over = P4_OVER.search(line)
        if over:
            self.cycle['over'] = _fields(over.group(1))
            return self._render(), False
        if P4_QUIET.search(line):
            return [], False
        if line.startswith('tx_event '):
            event = json.loads(line[len('tx_event '):])
            # A refused key's record carries no audio: nothing reached the DAC.
            if self.ours is not None and event.get('audio_start_sample') is not None:
                self.ours['at'] = event['audio_start_sample'] / event['sample_rate']
            return [], False
        loss = P4_LOSS.search(line)
        if loss:
            return [f"{float(loss.group(3)):8.2f} !! stream lost {loss.group(1)} samples "
                    f"({loss.group(2)} ms)\n"], False
        listened = P4_LISTENED.search(line)
        if listened:
            return [f"{float(listened.group(1)):8.2f} ← nothing "
                    f"(listening; {listened.group(2)})\n"], False
        shown = self._render() if self._open() else []
        tx = P4_TX.search(line)
        if tx:
            if self.ours is not None:
                shown += self._render(force=True)
            self.ours = dict(label=tx.group(1).strip())
            self.keys += 1
            return shown, False
        keyed = P4_KEYED.search(line)
        if keyed and self.ours is not None:
            payload = ast.literal_eval(keyed.group(3))
            self.ours.update(status=int(keyed.group(2), 16), payload=payload)
            self.ours.setdefault('at', float(keyed.group(5)))
            self.keyed_text += payload.decode('latin-1')
            self.packets = [*self.packets[-2:], (self.ours['at'], (self.ours['status'], payload))]
            return shown, False
        if MAIL.search(line):
            failure = re.search(r'\[mail\] failed: (.+)', line)
            if failure:
                self.failure = failure.group(1)
                return shown + [line], False
            if 'banner:' in line or 'remote SID' in line:
                self.greeting += 1
            self.held.append(line)
            return shown, False
        down = P4_DOWN.search(line)
        if down:
            shown += self._render(force=True)
            self.ended = True
            stuck = (f"; stuck at {self.run[2]} ×{self.run[1]}" if self.run[1] > 1 else
                     f"; stuck at our {self.our_run[0]} ×{self.our_run[1]}"
                     if self.our_run[1] > 1 and not re.match(r"[A-Z]\d\d$", self.our_run[0]) else '')
            shown.append(f"         == LINK DOWN: {down.group(1)} -- {self.decoded} frames decoded, "
                         f"{self.keys} keys sent, greeting lines read: {self.greeting}{stuck}\n")
            return shown, False
        return shown, True

    def close(self):
        """What an arm stopped mid-link still owes the screen."""
        if not self.active or self.ended:
            return []
        shown = self._render(force=True) if self._open() or self.ours else []
        shown, self.held = shown + self.held, []
        return shown

    def forget(self):
        """Drop the over that waits for the rest of its facts, and keep the link."""
        self.cycle, self.ours = self._fresh(), None

    def _after(self, line):
        if P4_QUIET.search(line) or P4_CYCLE.search(line) or P4_RECEIVED.search(line):
            return [], False
        composed = COMPOSED.match(line)
        if composed:
            text = composed.group(1)
            sent = re.compile(r'\S+'.join(map(re.escape, text.split('########'))))
            if not sent.search(self.keyed_text):
                return [f"mail: composed, not sent: {text}\n"], False
        return [], True

    def _next_cycle(self, line):
        """A transcript without `[p4 over]` runs one cycle into the next."""
        decision = self.cycle['decision']
        if decision is None:
            return False
        if P4_DECISION.search(line):
            return True
        at = re.search(r"\[p4 (?:link|frame)\] .*?\bat ([\d.]+)", line)
        return bool(at) and float(at.group(1)) > decision['peer'] + 1.

    def _open(self):
        return any(value for key, value in self.cycle.items() if key != 'heard') or any(
            not self._early(heard) for heard in self.cycle['heard'])

    @staticmethod
    def _early(heard):
        """A first reading, which the end of the burst confirms or not."""
        return not (heard.get('word') or heard.get('short') or heard.get('frame'))

    def _collect(self, line):
        cycle = self.cycle
        obs = P4_OBS.search(line)
        if obs:
            kind, name, outcome, at, extent, cfo, status = obs.groups()
            heard = self._heard_at(float(at))
            heard['kinds'].add(kind)
            if extent == 'provisional' and outcome not in ('expired', 'contradicted'):
                heard['maybe'] = name if kind == 'word' else kind
            if outcome in ('expired', 'contradicted'):
                heard['expired'] = True
            elif extent == 'full':
                heard['cfo'] = float(cfo)
                if kind == 'word':
                    heard['word'] = name
                    if self.mail and ACK.search(line) and '_receipt' not in heard:
                        heard['_receipt'] = self.mail.receipt('rx', line)
                elif kind == 'short':
                    heard['short'] = name
            if status:
                heard['frame'] = kind
                heard['status'] = int(status, 16)
            return
        frame = P4_FRAME.search(line)
        if frame:
            heard = self._heard_at(float(frame.group(2)))
            heard['data'] = bytes.fromhex(frame.group(4))
            self.data_in = bool(heard['data'])
            return
        decision = P4_DECISION.search(line)
        if decision:
            state, peer, expect, key, reason, margin = decision.groups()
            cycle['decision'] = dict(state=state, peer=float(peer), expect=expect, key=key,
                                     reason=reason, margin=float(margin),
                                     missed_slots=int(_fields(line).get('missed_slots', '0').rstrip(';')))
            return
        silent = P4_SILENT.search(line)
        if silent:
            cycle['silent'] = (float(silent.group(1)), silent.group(2))
            return
        unread = P4_UNREAD.search(line)
        if unread:
            cycle['unread'] = unread.group(1)
            return
        detail = P4_DETAIL.search(line)
        if detail:
            event, at, rest = detail.groups()
            row = dict(_fields(rest), event=event, at=float(at))
            cycle['details'].append(row)
            if event == 'normal-header':
                self._heard_at(row['at'])['hdr'] = row['header']
            elif event in ('normal-decode', 'long-decode', 'long decode', 'sf8-long'):
                heard = self._heard_at(row['at'])
                kind = 'normal' if event == 'normal-decode' else 'long'
                if row.get('crc_valid') == 'False':
                    # An unsuccessful search alone does not place a packet.
                    if kind in heard['kinds']:
                        heard['crc_bad'] = True
                else:
                    heard['kinds'].add(kind)
                if row.get('crc_valid') == 'True' and row.get('timely') == 'False':
                    heard['late_crc'] = True
            elif event == 'answer-deferred':
                heard = self._heard_at(row['at'])
                heard['deferred'] = float(row['due']) / 48000
                heard.pop('deferred_cancelled', None)
            elif event == 'deferred-answer-cancelled':
                heard = self._heard_at(row['at'])
                heard.pop('deferred', None)
                reason = re.search(r'\breason=(.*)', rest)
                heard['deferred_cancelled'] = reason.group(1).strip() if reason else ''
            elif event == 'source-unclassified':
                reason = re.search(r'\breason=(.*)', rest)
                self._heard_at(row['at'])['source_reason'] = (
                    reason.group(1).strip() if reason else 'source continuity unknown')
            elif event == 'unmeasured-peer-ack':
                self.unmeasured_controls[row['at']] = row
            elif event == 'peer-control-no-progress':
                limit = f"/{row['limit']}" if 'limit' in row else ''
                self._heard_at(row['at'])['progress'] = f"no progress {row['copies']}{limit}"
            elif event == 'IssAck' and row.get('verdict') == 'heard-repeat-opening':
                self._heard_at(row['at'])['progress'] = 'heard; repeating opening short'

    def _heard_at(self, at):
        for heard in self.cycle['heard']:
            if abs(heard['at'] - at) < .1:
                return heard
        # Registration can refine the same onset after an over has closed.
        # Retain the link's onset identities, not a second repeat/frame count.
        heard = next((h for h in reversed(self.echoed) if abs(h['at'] - at) < .1), None)
        if heard is None:
            heard = dict(at=at, kinds=set())
        self.cycle['heard'].append(heard)
        return heard

    @staticmethod
    def _changed(heard, line):
        if not line:
            return None
        # A word is said once and the packet behind it once; a fault is said when it is found.
        part = 'fault' if heard.get('source_reason') else 'packet' if heard.get('status') is not None else 'word'
        said = heard.setdefault('_said', set())
        if part in said:
            return None
        said.add(part)
        heard['_shown'] = line
        return line

    def _echo_received(self):
        """Release confirmed reads in decode order, without closing the over.

        On-air timestamps stay unchanged. Waiting to sort against a future
        TX summary would put the long-cycle delay back into the receive path.
        Later details render at the summary only when the line gains information.
        """
        out = []
        for heard in self.cycle['heard']:
            if heard.get('_shown') or not (heard.get('word') or heard.get('short')
                                          or heard.get('frame') and 'data' in heard):
                continue
            line = self._changed(heard, self._peer(heard))
            if line:
                out.append(line + '\n')
                self.echoed.append(heard)
        return out

    def _render(self, force=False):
        cycle, ours = self.cycle, self.ours
        if not (force or self._open()):
            return []
        waiting = [] if force or cycle['over'] or cycle['decision'] else list(filter(self._early, cycle['heard']))
        silent = cycle['silent']
        beside = next((h for h in cycle['heard'] if silent and h['kinds'] and abs(h['at'] - silent[0]) < .1
                       and h.get('status') is None), None)
        if beside:
            beside['silent'], silent = silent[1], None
        heard = [(h['at'], self._peer(h), h) for h in sorted(cycle['heard'], key=lambda h: h['at'])
                 if h not in waiting]
        decision, over = cycle['decision'], cycle['over'] or {}
        onset = decision['peer'] if decision else None
        at_onset = next((h for h in cycle['heard'] if onset is not None and abs(h['at'] - onset) < .1
                         and (h.get('word') or h.get('short') or h.get('frame')
                              or h['kinds'] - {'word', 'short'})), None)
        tail = self._counters(over, keyed=ours is not None and 'refused' not in ours)
        if silent and not (at_onset and at_onset.get('status') is not None):
            at, silent = silent
            expect = f"expected {decision['expect']}, " if decision else ''
            heard.append((at, f"{at:8.2f} ← no decoded reply ({expect}silent {silent})", None))
        answered = ours is not None and not (decision and ours.get('at') is not None
                                             and ours['at'] < decision['peer'])
        if ours is not None:
            heard.append((ours.get('at') or float('inf'),
                          self._ours(ours, at_onset if answered else None, decision, cycle['details'],
                                     over.get('purpose'), over), None))
        if not answered and decision and decision['key'] == 'none' and at_onset and decision['state'] != 'DOWN':
            heard.append((at_onset['at'] + .001, f"{'':8} → (no answer: {self._why(decision, cycle)})", None))
        rendered = [(said, h) for _, said, h in sorted(heard, key=lambda h: h[0]) if said]
        if rendered and tail:
            line, h = rendered[-1]
            rendered[-1] = (line[:-1] + f", {tail})" if line.endswith(')')
                            else line + f" ({tail})", h)
        lines = [said for line, h in rendered
                 if (said := self._changed(h, line) if h is not None else line)]
        if decision and decision['missed_slots']:
            n = decision['missed_slots']
            lines.append(f"         !! reply schedule skipped {n} {'slot' if n == 1 else 'slots'}")
        state = over.get('state') or (decision and decision['state'])
        if state and state != 'DOWN' and (does := p4_state(state)) != self.state:
            if (self.state, does) != (P4_STATES['ISS_DATA_ACK'], 'we send'):
                lines.append(f"         == {does}")
            self.state = does
        out = [line + '\n' for line in lines]
        if cycle['heard'] or decision:
            out, self.held = out + self.held, []
        self.cycle, self.ours = self._fresh(), None
        self.cycle['heard'] = waiting
        return out

    def _peer(self, heard):
        at = f"{heard['at']:8.2f} ← "
        lines = []
        cfo = heard.get('cfo')
        if not heard.get('_carrier_seen') and cfo is not None and (
                self.carrier is None or abs(cfo - self.carrier) > CARRIER_JUMP_HZ):
            was = f"{self.carrier:+.1f} → " if self.carrier is not None else ''
            lines.append(f"{'':8} ~ peer carrier {was}{cfo:+.1f} Hz\n")
            self.carrier = cfo
        heard['_carrier_seen'] = True
        status = heard.get('status')
        if status is not None:
            word = f"{heard['word']} + " if heard.get('word') and heard.get('_said') != {'word'} else ''
            hdr = f" hdr {heard['hdr']}" if heard.get('hdr') else ''
            head = f"{word}{heard['frame']} c{status & 3} 0x{status:02x}{hdr} CRC ok"
            data = heard.get('data')
            identity = (heard['frame'], status, data) if data is not None else None
            text = f' {self._text(data, "in")}' if data else ''
            said = self._peer_repeat(heard, identity, f"{heard['frame']} c{status & 3}")
            if said:
                prefix = readable(data)
                text = f' "{prefix[:24]}…"' if len(prefix) > 24 and is_text(data) else text
                said = f" ({said}, identical)"
            line = at + head + text + said
            self.frames[heard['at']] = status
            self.words.pop('in', None)
        elif heard.get('word') or heard.get('short'):
            name = heard.get('word') or f"short {heard['short']}"
            said = self._peer_repeat(heard, ('word', name.split('/')[0]), name.split('/')[0])
            extra = [s for s in (ladder_meaning(heard.get('short')), said, heard.get('progress')) if s]
            if heard.get('word'):
                if '_word' not in heard:
                    heard['_word'] = self._answer(name, heard['at'])
                name += heard['_word'] + heard.get('_receipt', '')
            line = at + name + (f" ({', '.join(extra)})" if extra else '')
        elif heard['kinds'] - {'word', 'short'}:
            kind = sorted(heard['kinds'] - {'word', 'short'})[0]
            hdr = f" hdr {heard['hdr']}" if heard.get('hdr') else ''
            line = at + f"{kind}{hdr} ({'CRC failed' if heard.get('crc_bad') else 'detected; no CRC-valid body'})"
        elif heard.get('maybe'):
            line = at + f"{heard['maybe']}? (unconfirmed)"
        else:
            return None
        if heard.get('late_crc') and status is None:
            # A valid SF8 result can miss admission and therefore never produce
            # a frame registration. Do not present that as a demodulation miss.
            line = at + 'long (CRC ok; decoded too late for admission)'
        decision = self.cycle['decision']
        if 'deferred_cancelled' in heard:
            reason = heard['deferred_cancelled']
            line += ' (deferred answer cancelled' + (f': {reason})' if reason else ')')
        elif (heard.get('deferred') is not None
                and not (decision and decision['reason'] == 'answer deferred')):
            line += f" (decoded after reply decision; answer deferred to {heard['deferred']:.2f})"
        if heard.get('source_reason'):
            line += f" (source continuity warning: {heard['source_reason']})"
        if heard.get('silent'):
            line = (line[:-1] + f", silent {heard['silent']})" if line.endswith(')')
                    else line + f" (silent {heard['silent']})")
        if not heard.get('_counted') and (status is not None or heard.get('word') or heard.get('short')):
            heard['_counted'] = True
            self.decoded += 1
            if not self.answered:
                self.answered = True
                lines.append("         == probe answered\n")
        return ''.join(lines) + line

    def _answer(self, name, at):
        """The peer's word. The same word to a second copy of a packet is the same answer."""
        packet = next((said for keyed, said in reversed(self.packets) if keyed < at), None)
        again = packet is not None and packet == self.answered_packet and name == self.words.get('in')
        self.answered_packet = packet
        return ' acknowledged' if again and name in ('X27', 'V27') else self._word('in', name)

    def _word(self, way, name):
        """What a word does, given the word before it."""
        if not re.fullmatch('[T-Z]27', name):
            return ' asks for the turn' if name == 'BREAKIN' else ''
        last, self.words[way] = self.words.get(way), name
        return ' ' + word(last, name)

    def _text(self, data, way):
        return self.carried(data, way) or '(idle)'

    def _peer_repeat(self, heard, identity, label):
        if '_repeat' not in heard:
            heard['_run_before'] = self.run
        if heard.get('_identity') != identity or '_repeat' not in heard:
            # A Y27 head later enriched with its body is still the same copy.
            # Re-evaluate against the predecessor, without consuming a repeat
            # or rewriting the run if a newer frame has since been displayed.
            current = self.run
            latest = '_run_after' not in heard or current == heard['_run_after']
            self.run = heard['_run_before']
            heard['_repeat'] = self._repeat(identity, label)
            heard['_identity'], heard['_run_after'] = identity, self.run
            if not latest:
                self.run = current
        return heard['_repeat']

    def _repeat(self, identity, label):
        """Counted only while nothing else came from the peer between copies."""
        if identity is not None and identity == self.run[0]:
            self.run = (identity, self.run[1] + 1, label)
            return f"repeat ×{self.run[1]}"
        self.run = (identity, 1, label)
        return ''

    def _ours(self, ours, at_onset, decision, details, purpose=None, over=None):
        at = f"{ours['at']:8.2f} → " if ours.get('at') is not None else (
            f"{float(decision['key']):8.2f} → " if decision and decision['key'] != 'none'
            else f"{'':8} → ")
        if 'refused' in ours:
            return at.replace('→', '→ (no answer: refused,') + f" {ours['refused']})"
        label = ours['label']
        if 'status' in ours:
            status, payload = ours['status'], ours['payload']
            text = f' {self._text(payload, "out")}' if payload else ' (empty)'
            return at + f"{label.split()[0]} c{status & 3} 0x{status:02x}{text}"
        spoken = label.startswith('word ')
        label = (label[5:] if spoken else
                 re.sub(r"^short (\d+)$", r"short v\1",
                        re.sub(r"v=(\d+) hdr=(\w)", r"v\1/\2",
                               label.replace('PROBE ROBUST', 'probe robust')
                               .replace('PROBE CHIRP', 'probe chirp'))))
        self.our_run = (label, self.our_run[1] + 1 if self.our_run[0] == label else 1)
        target_at = (float(over['held_at']) if over and over.get('slot_accepted') == 'false'
                     and over.get('held_at') is not None else
                     at_onset['at'] if at_onset else None)
        unmeasured = next((row for at, row in self.unmeasured_controls.items()
                           if target_at is not None and abs(at-target_at) < .1
                           and row['word'] == label), None)
        if spoken and unmeasured:
            control = f"v{unmeasured['value']}/{unmeasured['header']}"
            held = f"; held from {target_at:.2f}" if over and over.get('slot_accepted') == 'false' else ''
            return at + label + f" (no recorded stock answer for {control}; guessing{held})"
        if not spoken:
            meaning = ladder_meaning(label.removeprefix('short ')) if label.startswith('short ') else None
            return at + label + (f' {meaning}' if meaning else '')
        # An answer to a packet acknowledges it, again when the packet came again.
        does = P4_WORDS[sender_reaction(None, label)] if re.fullmatch('[T-Z]27', label) else ''
        target = ''
        if purpose == 'repeat-request':
            does = 'asks for a repeat'
        elif over and over.get('slot_accepted') == 'false':
            if over.get('held_status') is not None:
                target = f"c{int(over['held_status']) & 3}"
            elif over.get('held_control') is not None:
                target = f"v{over['held_control']}"
            target = (f"held {target} of {float(over['held_at']):.2f}; current slot unread"
                      if target else 'bootstrap seed; current slot unread')
        elif at_onset:
            target = (f"c{at_onset['status'] & 3}" if at_onset.get('status') is not None
                      else at_onset.get('word') or at_onset.get('short') or '')
        else:
            earlier = next((d['at'] for d in details if d['event'] in ('acked-repeat', 'normal-answer')), None)
            status = next((s for t, s in self.frames.items()
                           if earlier is not None and abs(t - earlier) < .1), None)
            if status is not None:
                target = f"c{status & 3} of {earlier:.2f}"
        if self.mail and self.data_in and does and over and 'ack' in over:
            does += self.mail.count('tx', int(over['ack']))
        return at + label + (f' {does}' if does else '') + (f' ({target})' if target else '')

    @staticmethod
    def _counters(over, keyed):
        tail = []
        if keyed and 'try' in over:
            tail.append(f"try {over['try']}")
        for name in ('grants', 'breakins', 'hold'):
            if name in over:
                tail.append(f"{name} {over[name]}")
        if over.get('unread', '0') != '0':
            tail.append(f"unread total {over['unread']}")
        # Without a fixed ceiling the link ends on the stock no-decode count
        # instead, and its field names that rule rather than a budget.
        if '/' in over.get('link', ''):
            spent, ceiling = map(float, over['link'].rstrip('s').split('/'))
            if spent >= ceiling / 2:
                tail.append(f"link {spent:.0f}/{ceiling:g} s")
        return ', '.join(tail)

    def _why(self, decision, cycle):
        reason = decision['reason']
        if self.failure:
            return f'session failed: {self.failure}'
        # This is the decision's scheduling margin, not the CRC completion time.
        late = f"decision {-decision['margin']:.0f} ms overdue, " if decision['margin'] < 0 else ''
        if reason == 'answer deferred':
            cancelled = next((d for d in reversed(cycle['details'])
                              if d['event'] in ('answer-deferred', 'deferred-answer-cancelled')
                              and abs(d['at'] - decision['peer']) < .1), None)
            if cancelled and cancelled['event'] == 'deferred-answer-cancelled':
                return late + 'deferred answer cancelled'
            due = next((float(d['due']) / 48000 for d in cycle['details']
                        if d['event'] == 'answer-deferred'), None)
            return late + (f"deferred to {due:.2f}" if due is not None else 'deferred')
        if reason == 'body unread at decision':
            return late + 'body unread' + (f", unread total {cycle['unread']}" if cycle['unread'] else '')
        if reason == 'packet observed; no response selected':
            return 'no response selected'
        return reason


_UNSAFE = re.compile(
    r"NOT CONFIRMED|(?:PTT|unkey|CAT|keying line).*unconfirmed|may (?:still )?be (?:keyed|transmitting)|"
    r"still (?:keyed|HIGH)|reads HIGH|PTT LINE (?:high|held)|transmitter may be stuck|unkey it|"
    r"cannot prove PTT|RF (?:state )?unknown|CAT failed|PTT OFF (?:failed|NOT ACCEPTED)", re.I)
_CAT_RECEIPT = re.compile(STAMP + r'PTT (?:ON|OFF) -> CAT.*; RF unknown\)?$')
_OPEN = re.compile(r"stream open failed|error opening .*stream|cannot bind '|no '.+' input|"
                   r"invalid sample rate|device unavailable|error querying device|"
                   r"windows refused the|windows reports .* shared endpoint|endpoint busy", re.I)
_TIMING = re.compile(r"(?:WASAPI transmit timing is nominal: offset|transmit timing is nominal: ADC->DAC)")
_KEYED = re.compile(STAMP + r'(?:PTT ON(?: -> |$)|mail: (?:remote SID |peer sent: FS ))')
_EXCEPTION = re.compile(r'[\w.]+(?:Error|Exception):')
_DAEMON_FAILURE = ('rigctld refused get_conf', 'rigctld did not confirm ptt_type=',
                   'rigctld did not recognize a startup command')


class Operation:
    """One command's launcher output, after the claim reader and transcript."""

    def __init__(self):
        from .capability import WARNING
        self.notice = WARNING
        self.detail = self.quiet = self.failure = ''
        self.keyed = self.admitted = self.unsafe = self.refused = False
        self.unknown_command = False
        self.trace = self.unkeyed = self.launched = False
        self.full = os.environ.get('ONAIR_VIEW') == 'full'

    def keep(self, line):
        text = line.strip()
        if text == self.notice:
            return False
        if text == 'CLAIM ADMITTED':
            self.admitted = True
        if text in ('CLEANUP COMPLETE', 'keying line handed back — reads LOW (PTT down)'):
            self.unkeyed = True
        if not self.admitted and text == "Command '' not found!":
            self.unknown_command = True
            return self.full
        if _KEYED.match(line):
            self.keyed = True
            self.unkeyed = False
        if _UNSAFE.search(text) and not _CAT_RECEIPT.match(line):
            self.unsafe = True
            if text.startswith('CAT helper lost:'):
                self.detail = self.detail or text
            return True
        if text.startswith(('result: ', 'mail: ', 'transfer: ')):
            return True
        if _TIMING.search(text):
            return self.full
        if text.startswith('receiver rms ') and ' -> QUIET:' in text:
            self.quiet = text.partition(':')[0]
            return self.full
        if text.startswith('Traceback (most recent call last):'):
            self.trace = True
            return self.full
        if self.trace:
            if line.startswith(' '):
                return self.full
            self.trace = False
        reason = text.removeprefix('!! ').strip()
        if reason.startswith(_DAEMON_FAILURE):
            self.detail = reason
            return self.full
        if self.unknown_command and reason.startswith('CCLAIM NOT ADMITTED'):
            reason = reason[1:]
        if reason.startswith('CLAIM NOT ADMITTED'):
            self.refused = True
            if reason.startswith('CLAIM NOT ADMITTED: ') and not reason.startswith('CLAIM NOT ADMITTED: launcher exited'):
                self.detail = self.detail or reason.partition(': ')[2]
            return self.full
        if (reason.startswith(('bench stopped: ', 'REFUSED: ', 'CLAIM REFUSED', 'channel in use',
                               'TUNE DID NOT TAKE', 'no audio from ', 'the receive level cannot carry'))
                or _OPEN.search(reason) or _EXCEPTION.match(reason)):
            self.detail = self.detail or reason.removeprefix('bench stopped: ').removeprefix('REFUSED: ')
            return self.full
        return self.full or not text.startswith(('transcript: ', 'PTT is CAT on ', 'CAT none / PTT ', 'codec gain reads '))

    def bench_line(self, line):
        if not self.keep(line):
            return False
        if self.full or problem(line) or self.unsafe and _UNSAFE.search(line):
            return True
        return line.strip() and not LOG_ONLY.match(line) and not line.startswith('\033[1m== ')

    def stopped(self, what, code):
        detail = self.detail or self.quiet or f'Exit code {code}'
        if _OPEN.search(detail):
            why = 'could not open the sound card'
            step = ('Run hfmodem console setup to check it again.' if detail.startswith('Windows re')
                    else 'Close the other programs that use it and try again.' if 'endpoint busy' in detail
                    else 'Set the input and output to 48 kHz and try again.' if '-9997' in detail
                    else 'Check the selected input and output and close other audio programs.')
        elif detail.startswith('channel in use') or not self.keyed and code in (3, 4) and what == 'Mail call':
            why, step = 'found the channel busy', 'Wait for a clear channel and try again.'
        elif self.keyed and ('time limit' in detail or 'cut short' in detail):
            why, step = 'stopped during transmission', 'Check the keying connection before trying again.'
        elif detail.startswith(_DAEMON_FAILURE) or (
                self.unknown_command and not self.admitted and not self.detail):
            why, step = 'could not verify radio control', 'Check rigctld --version. Use Hamlib 4.6 or later.'
            detail = self.detail.partition('. Check rigctld')[0] or 'Hamlib did not recognize a startup command.'
        elif self.refused and not self.admitted and not self.detail:
            why, step = 'could not start', 'Check the session log and the radio connection.'
            detail = f'The launcher exited without confirming startup (exit code {code}).'
        elif self.quiet and not self.detail:
            from hfmodem.core.levels import QUIET_RECEIVER
            why, step = 'could not verify receive audio', QUIET_RECEIVER
        else:
            why, step = 'stopped', 'Check the session log before trying again.'
        if self.unsafe or not self.unkeyed and (self.admitted or self.keyed):
            sent = 'The radio keyed.' if self.keyed else 'Transmission status unknown.'
            step = 'Check the radio now and unkey it if needed.'
        elif self.keyed:
            sent = ('The radio is now unkeyed.' if why == 'stopped during transmission'
                    else 'The radio keyed and is now unkeyed.')
        elif self.unkeyed:
            sent = 'Nothing was transmitted. The radio is unkeyed.'
        else:
            sent = 'This command did not key the radio. Nothing was transmitted.'
        return f'{what} {why}. {sent} {step}\n  {detail[:120]}'


class View:
    """One arm's terminal. `feed` a line, take the lines to print; `close` at EOF."""

    def __init__(self, clock=time.time, *, results=None, operation=None):
        self.operation = operation
        self.results = results
        self.said = Counter()
        self.latest = {}
        self.told = set()
        self.p4 = P4Link()
        self.overs = Overs(clock)
        self.seconds = None
        self.keyed = False
        self.p4.mail = self.overs.mail
        self.p4.carried = self.overs.mail.carried
        self.p4_said = None
        self.late = False           # a key was missed, and its reason has been said

    def _guard(self, render, *lines):
        try:
            return render(*lines)
        except Exception:
            # The launcher's log must go on being read, whatever one line of it holds. What
            # waits for more facts goes: it may be what failed, and would fail again.
            self.p4.forget()
            self.overs.forget()
            return lines

    def feed(self, line: str):
        return self._guard(self._feed, line)

    def _feed(self, line):
        if self.operation and not self.operation.keep(line):
            return ()
        if os.environ.get("ONAIR_VIEW") == "full":
            return (line,)
        if line.startswith((goodbye.CLOSING, goodbye.STOPPING, goodbye.STILL, 'Ctrl-G', 'Ctrl-C')):
            return (line,)
        if self.operation and self.operation.unsafe and _UNSAFE.search(line):
            return (line,)
        if self.operation and line.strip() == 'RIT/XIT/split did not read':
            return (OnScreen('Could not check the frequency offsets or split operation.\n'),)
        if (station := STATION.match(line)) and station[1] == 'tx':
            self.seconds = burst_seconds(station[2])
        if line.strip() == 'PTT ON' and self.seconds:
            self.keyed = True
            seconds, self.seconds = self.seconds, None
            return (Timing(seconds),)
        if line.strip() == 'PTT OFF' and self.keyed:
            self.keyed = False
            return (Timing(None),)
        if line.startswith('  transfer: '):
            return (TransferStatus('  ' + line.removeprefix('  transfer: ')),)
        if progress := PROGRESS.match(line):
            return (Status(f"  {progress[1]}\n" if progress[1] else ''),)
        if line.startswith('  result: '):
            clear = (*map(OnScreen, self.overs.flush()), Status())
            if self.results is None:
                return (*clear, line)
            self.results.append(line)
            return clear
        if STREAM.match(line) or ARRIVING.match(line):
            return tuple(map(OnScreen, self.overs.feed(line)))
        was = self.p4.active
        shown, leave = self.p4.feed(line)
        before = list(map(OnScreen, self.overs.flush())) if self.p4.active and not was else []
        shown = [*before, *self._settled(shown)]
        if leave:
            overs = None if self.p4.active and not self.p4.ended else self.overs.feed(line)
            if overs is None:
                overs = self._line(line)
                if overs and line.startswith('mail: ') and not self.p4.active:
                    shown += map(OnScreen, self.overs.flush())
            else:
                overs = map(OnScreen, overs)
            shown += overs
        return tuple(shown)

    def _settled(self, shown):
        out = []
        for line in shown:
            if line != self.p4_said and not (LOG_ONLY.match(line) and not problem(line)):
                out.append(line)
            self.p4_said = line
        return out

    def _line(self, line: str):
        if not line.strip():
            return ()
        if line.lstrip().startswith('!! uncertain timestamp loss estimate:') and not problem(line):
            notice = '  Audio timestamps suggest a gap. Capture loss is unconfirmed. Estimates are in the session log.\n'
            if notice in self.told:
                return ()
            self.told.add(notice)
            return (OnScreen(notice),)
        if ours := OUR_MAIL.match(line):
            return (OnScreen(f"         == {ours[1]}\n"),)
        wrong = problem(line)
        if not wrong and (LOG_ONLY.match(line) or SETTLED.search(line)):
            return ()
        if not (wrong or RECURRING.search(line)):
            if line in self.told:
                return ()
            self.told.add(line)
            return (brief(line) if re.match(r"\s*(?:session ended|verdict|\*\* LINK DOWN|link-recovery)", line) else line,)
        line = line.replace('!!!!', '!!')
        if "LATE TO THE KEY" in line:
            self.late = True
        elif FAILURES.search(line) and self.late:
            self.late = False
            return ()
        reason = wording(line)
        self.latest[reason] = brief(diagnostic(line))
        said = self.said[reason] = self.said[reason] + 1
        if said == 1:
            return (brief(line),)
        return (f"    ... x{said}: {self.latest[reason]}\n",) if said in LADDER else ()

    def close(self):
        return self._guard(self._pending) + self._guard(self._summary)

    def _pending(self):
        return (*self._settled(self.p4.close()), *map(OnScreen, self.overs.flush()))

    def _summary(self):
        again = sorted(((n, w) for w, n in self.said.items() if n > 1), reverse=True)
        if not again:
            return ()
        return ("  said once above; latest values below; the transcript holds every copy:\n",
                *(f"    x{n:<5} {self.latest[w]}\n" for n, w in again))


#: A file or pipe has no last row: there the state is a line of its own when the step
#: changes, when this much more of a message has gone, or after this long.
STATUS_PERCENT, STATUS_S = 10, 30.


class Terminal:
    """A terminal on which lines scroll above a last row that is kept up to date.

    A thread of its own writes. Whoever prints goes on at once, so a terminal that has
    stopped (Ctrl-S, a full pipe) holds up neither the log nor the arm; when it runs
    again it gets every line, and of the states only the newest.
    """

    def __init__(self, out, writer=None, *, mail=False):
        self._mail = mail
        self.out = out
        self._writer = writer or console.Console()
        self._stream = console.ConsoleStream(self._writer, out)
        try:
            self._live = out.isatty()
        except (AttributeError, ValueError):
            self._live = False
        self._part, self._lock = '', threading.Lock()
        self._state = self._painted = ''
        self._due = False
        self._last = (None, 0, 0.)
        self._key = self._ticker = None
        self._stop = threading.Event()

    def write(self, text):
        if isinstance(text, Timing):
            self._timing(text.seconds)
        elif isinstance(text, Status):
            self._keep(text)
        else:
            with self._lock:
                self._part += text
                whole, end, self._part = self._part.rpartition('\n')
                if end:
                    if (self._mail and '\n' not in whole and not _UNSAFE.search(whole)
                            and whole.strip().startswith(('Winlink password: ', 'TX witness: ', 'NO TAP: '))):
                        return len(text)
                    self._writer.put(self._stream, lambda: self._above(whole + end))
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        """A prompt has no line end."""
        with self._lock:
            if part := self._part:
                self._part = ''
                self._writer.put(self._stream, lambda: self._above(part))

    def _timing(self, seconds):
        if self._live:
            self._key = (time.monotonic(), seconds) if seconds else None
            self._keep(self._state)
            if seconds and self._ticker is None:
                self._ticker = threading.Thread(target=self._tick, daemon=True)
                self._ticker.start()
        elif os.environ.get('HFMODEM_RUN_HEADLESS'):
            self._writer.put(self._stream, f'  tx clock: {time.time()} {seconds or 0}\n')

    def _tick(self):
        while not self._stop.wait(.25):
            if self._key and self._writer.idle:
                self._writer.put(self._stream, self._refresh)

    def _refresh(self):
        return self._repaint() if self._painted != self._current() else ''

    def _keep(self, state):
        if not self._live:
            if not state:
                return
            step, percent = re.sub(r'\d+(?:/| of \d+ s\b).*', '', state), int((re.search(r'(\d+)%', state) or [0, 0])[1])
            before, had, at = self._last
            now = time.monotonic()
            if (not isinstance(state, TransferStatus) and step == before and abs(percent - had) < STATUS_PERCENT
                    and now - at < STATUS_S):
                return
            self._last = step, percent, now
            self._writer.put(self._stream, str(state))
            return
        self._state = state.strip()
        if not self._due:
            self._due = True
            self._writer.put(self._stream, self._repaint)

    # -- on the writer's thread

    def _erase(self):
        painted, self._painted = self._painted, ''
        return '\r' + ' ' * columns(painted) + '\r' if painted else ''

    def _above(self, text):
        gone = self._erase()
        return gone + text + (self._row() if gone and text.endswith('\n') else '')

    def _current(self):
        text = self._state
        if key := self._key:
            elapsed = transmitting(time.monotonic() - key[0], key[1])
            text = f'TX {elapsed}' + (f' | {text}' if text else '')
        return fitted(text, shutil.get_terminal_size().columns - 1)

    def _row(self):
        self._painted = self._current()
        return self._painted

    def _repaint(self):
        self._due = False
        return self._erase() + self._row()

    def close(self):
        self._stop.set()
        self._key = None
        self.flush()
        if self._painted or self._due:
            self._writer.put(self._stream, lambda: self._erase() + (self._row() and self._painted + '\n'))
        self._writer.close((), console.DRAIN_S)

    def __getattr__(self, name):
        return getattr(self.out, name)


def columns(text):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)


def fitted(state, width):
    """The state on one row, a long message name giving way first."""
    def cut(text, room):
        if columns(text) <= room:
            return text
        while text and columns(text) >= room:
            text = text[:-1]
        return text + '…'
    if (over := columns(state) - width) > 0 and (name := re.search(r'"(.+)"', state)):
        state = state[:name.start(1)] + cut(name[1], max(8, columns(name[1]) - over)) + state[name.end(1):]
    return cut(state, width)


@contextmanager
def terminal(*, mail=False):
    """Give what is printed inside to a `Terminal`."""
    saved = sys.stdout, sys.stderr
    writer = console.Console()
    out, err = Terminal(saved[0], writer, mail=mail), Terminal(saved[1], writer)
    sys.stdout, sys.stderr = out, err
    try:
        yield out
    finally:
        sys.stdout, sys.stderr = saved
        err.flush()
        out.close()


def main() -> int:
    """Filter a stream for the terminal. `tools/onair.sh` runs this after its tee.

    surrogateescape both ways, because the arm colours its banner and a decode
    may carry anything: the bytes that go out are the bytes that came in.
    """
    sys.stdin.reconfigure(errors="surrogateescape")
    sys.stdout.reconfigure(errors="surrogateescape")
    # A stopped or closed terminal stops the writing and not the reading: `tee` is
    # upstream, and it loses the arm the moment this end stops draining it.
    view = View()
    with terminal() as out:
        for line in sys.stdin:
            out.writelines(view.feed(line))
        out.writelines(view.close())
    return 0


if __name__ == "__main__":
    sys.exit(main())
