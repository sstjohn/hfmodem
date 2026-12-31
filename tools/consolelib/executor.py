# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Run a plan file, one step at a time, until its goal, its time or its end.

A call goes through `campaign.fly_one`, so the lease, the channel sense, the
identification, the recording and the cleanup are the ones every campaign has.
What came of it is written beside its step before the next one starts, and the
file is all the state there is: running it again goes on from there. A step that
was under way when the process ended is settled from the arm it left behind.

Every step ends in one of five states, decided in `decide` and nowhere else: the
goal is met, it is partly met, the operator stopped it, the step failed, or the
record cannot say. A stop ends the whole run. What the record cannot say never
counts toward the goal. Mail that may have arrived is offered again with the same
message ID and the same bytes, twice at most in one plan. A message with no ID on
record is not sent again.

Time counts only while steps run, so a plan stopped in the evening still has
the rest of its minutes in the morning. The limit starts nothing new; a call
already under way is left to finish.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import _thread
import signal
import threading
import time

from . import campaign, claim, logbook, mail, mailsystem, modes, operator, outcomes, planner, rfgain, roster, sounding

#: A busy channel uses up none of its tries, but is not visited for ever.
VISITS_PER_TRY = 3
INTERRUPTED = 130
#: How often a paused run, and one with a step under way, looks for what it was asked.
PAUSE_S, ASKED_S = 1.0, 0.3
SKIPPED = 'skipped by the operator'
#: A band already sounded, whose reports come with those of the others.
REPORTS = 'waiting for reports'
#: Between two looks the wall clock and the steady one go on alike. A time server's small correction is less than
#: this; more is a clock that was set, or on most systems a sleep, which the steady clock does not count.
JUMP_S = 5
#: Windows counts a sleep on both clocks. Looks are never this far apart otherwise.
SLEPT_S = 120
FACTS = ('tried', 'answered', 'connected', 'sent', 'received')

MET, PARTLY, STOPPED, FAILED, UNKNOWN = (
    'goal met', 'partly met', 'stopped by the operator', 'failed', 'unknown')


def utc_now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Standing:
    """How a plan stands: whether its goal is met, what is left of it, and whether a call can still help."""
    met: bool
    remains: tuple
    open: bool


def results(plan):
    return [result for step in plan['steps'] for result in step['results']]


def ours(plan):
    """The IDs of our messages a far end has, and of those that may have arrived."""
    taken, doubtful = ({mid for result in results(plan) for mid in result.get(kind, ())}
                       for kind in ('taken', 'doubtful'))
    if plan.get('again'):
        doubtful -= {mid for result in results(plan) for mid in result.get('refused', ())}
    return taken, doubtful - taken


def composed(plan):
    """The test messages of this plan that may have gone, by ID."""
    return {result['delivery']['mid']: result['delivery'] for result in results(plan) if result.get('delivery')}


def reoffered(plan, result):
    """The messages this result offered when an earlier one had left them in doubt."""
    before = {mid for other in results(plan) if other['at'] < result['at'] for mid in other.get('doubtful', ())}
    return sorted(before.intersection(result.get('offered', ())))


def given_up(plan):
    """The messages in doubt that this plan does not offer again: the operator decides."""
    offers = Counter(mid for result in results(plan) for mid in reoffered(plan, result))
    limit = min(plan['limits']['reoffers'], planner.REOFFERS)
    return {mid for mid in ours(plan)[1] if mid == outcomes.UNNAMED or offers[mid] >= limit}


def post_states(sending):
    states = defaultdict(set)
    with closing(mail.room()) as room:
        for row in room.outbox(offer=[mid[3:] for mid in sending]):
            if row['form'] == 'rp':
                states['rp:' + row['native']].add(row['state'])
    return states


def post_queue():
    from hfmodem.mailroom.route import gateway_ids
    with closing(mail.room()) as room:
        return ['rp:' + mid for mid in sorted(gateway_ids(room))]


def standing(plan, queue, held=()):
    """How the goal stands on every result so far. `queue` is the IDs of the messages waiting in files,
    and `held` those left out because a gateway has them."""
    every, goal = results(plan), plan['goal']
    if goal == 'chat':
        met = any(result.get('connected') for result in every)
        return Standing(met, () if met else ('a chat contact',), not met)
    if goal == 'sound':
        waiting = [step for step in plan['steps'] if step['state'] == 'waiting' or not any(
            'heard_us' in result and not result.get('so_far') for result in step['results'])]
        return Standing(not waiting, tuple(f'{step["signal"]} on {step["band_m"]} m' for step in waiting), True)
    if goal == 'reach':
        return Standing(False, (), True)
    remains, still = [], False
    if goal in ('send', 'both'):
        taken, doubtful = ours(plan)
        left = {*queue, *(doubtful & composed(plan).keys())} - taken - given_up(plan)
        if not (queue or taken or doubtful) and (any(
                word.partition(':')[0] in mail.COMPOSED for word in planner.sends(plan))
                or planner.sends(plan, 'rp') - {mail.OUTBOX, mail.AGAIN}):
            left = {outcomes.UNNAMED}       # composed by the call that carries it
        if left:
            remains.append(f'{len(left)} message(s) to send')
            still = True
        if again := sorted(doubtful & left):
            remains.append(f'{", ".join(again)} may have been sent, and is offered again with the same ID: '
                           'the recipient may get more than one copy')
        if lost := sorted(doubtful - left):
            remains.append(f'{", ".join(lost)} may have been sent, and is not offered again: '
                           'check whether it arrived')
        if goal == 'send' and not taken | left | doubtful:
            remains.append(planner.held_note(held) if held else 'no message is waiting to be sent')
    if goal in ('receive', 'both') and not any(result.get('clear') for result in every):
        arrived = {mid for result in every for mid in result.get('arrived', ())}
        owed = sorted({mid for result in every for mid in result.get('owed', ())} - arrived)
        remains.append(f'{", ".join(owed)} offered to us and not received' if owed else
                       'more mail may be waiting' if arrived else 'mail to receive')
        still = True
    return Standing(not remains, tuple(remains), still)


def decide(plan, result, now):
    """The one state a step ends in, from its own evidence and how the plan then stands."""
    if result.get('by_hand'):
        return STOPPED
    if now.met:
        return MET
    if result.get('unsaid') or result.get('doubtful'):
        return UNKNOWN
    helped = {'reach': result.get('answered'), 'chat': result.get('connected')}.get(
        plan['goal'], result.get('taken') or result.get('arrived') or result.get('clear'))
    return PARTLY if helped or 'heard_us' in result else FAILED


def sounded(heard):
    """A band's sounding in words, and as a result keeps it."""
    return (f'heard by {len(heard.heard_us)}, heard {len(heard.we_heard)}' + (f' ({heard.note})' if heard.note else ''),
            dict(heard_us=[spell_reception(r) for r in heard.heard_us],
                 we_heard=[spell_reception(r) for r in heard.we_heard], listeners=heard.listeners))


def filed(soundings, command, now):
    """Keep what `command` heard as a sounding, so that plans and the station page have it. Where to, or None."""
    if not soundings:
        return None
    plan = planner.build('sound', [one.band_m for one in soundings], {}, sound=[soundings[0].signal], report=False,
                         now=now, calls=[])
    by_band = {one.band_m: one for one in soundings}
    for step in plan['steps']:
        said, facts = sounded(by_band[step['band_m']])
        step['results'].append(dict(at=now.isoformat(), said=said, state=PARTLY, **facts))
        step['state'] = 'done'
    plan['progress']['stopped_because'] = f'Written by `{command}`.'
    path = operator.data_root() / 'plans' / f'{now:%Y%m%dT%H%M%SZ}-{soundings[0].signal}.json'
    planner.save(plan, path)
    return path


@dataclass
class Pending:
    turns: Turns
    sounder: sounding.Asker
    asked: sounding.HeardUs
    began: float
    finish: Callable
    so_far: Callable

    def results(self, first, found):
        self.asked.listening, self.asked.error = first.asked.listening, first.asked.error
        self.sounder.barred = first.sounder.barred
        return self.finish(None if found is None else [r for r in found if r.at.timestamp() >= self.began])


class Turns(sounding.Turns):
    """The bands of one sounding, each a step that can be skipped, and before which the run can be paused."""

    def __init__(self, run, steps):
        self.run, self.steps = run, steps
        #: The steps never begun, and why each of the others was left.
        self.refused, self.leaving = set(), {}
        #: The results written before the radio was put back, which the final ones replace.
        self.kept = []

    def next(self, band_m):
        run, step = self.run, self.steps[band_m]
        run.awake()
        with run.lock:
            self.done()
            asked = planner.asked_of(run.me)
            if asked['pause'] or asked['stop'] or step['id'] in asked['skip']:
                self.refused.add(step['id'])
                return False
            run.under_way = step['id']
            step.update(state='running', started_utc=run.clock().isoformat())
            run.save()
        return True

    def left(self, band_m):
        self.run.awake()
        return self.leaving.get(self.steps[band_m]['id'], '')

    def leave(self, step, why):
        """Called with the run's lock held, so the band is still the one under way. Whether it is news."""
        new = step not in self.leaving
        self.leaving.setdefault(step, why)
        return new

    def state(self, step):
        return SKIPPED if self.leaving[step] == SKIPPED else 'waiting'

    def keep(self, soundings):
        with self.run.lock:
            for heard in soundings:
                step = self.steps[heard.band_m]
                said, facts = sounded(heard)
                result = dict(at=self.run.clock().isoformat(), said=said, state=REPORTS, so_far=True, **facts)
                step['results'].append(result)
                self.kept.append((step, result))
            self.run.save()

    def defer(self, sounder, asked, began, finish, so_far):
        # Bands without a dial also get their result when the reports arrive.
        for step in self.steps.values():
            if step['id'] not in self.refused and step['state'] == 'waiting':
                step['state'] = REPORTS
        self.run.pending.append(Pending(self, sounder, asked, began, finish, so_far))

    def replaced(self):
        while self.kept:
            step, result = self.kept.pop()
            step['results'].remove(result)

    def hands_on(self, found):
        run, asked = self.run, planner.asked_of(self.run.me)
        waiting = {step['do'] for step in run.plan['steps']
                   if step['state'] == 'waiting' and step['id'] not in {own['id'] for own in self.steps.values()}}
        # Another sounding borrows the radio for itself.
        if run.stops or asked['pause'] or asked['stop'] or not waiting or 'sound' in waiting:
            return False
        # What an earlier sounding found is what the radio was on before the run.
        run.found = run.found or found
        return True

    def over(self):
        with self.run.lock:
            self.done()
            self.run.save()

    def done(self):
        self.run.under_way = None
        for step in self.steps.values():
            if step['state'] == 'running':
                step['state'] = REPORTS


class Executor:
    """One plan being run. The collaborators that touch the station are named here once."""

    def __init__(self, plan, path, *, as_written=False, fly=campaign.fly_one, open_chat=None,
                 sounders=None, gain=None, clock=utc_now, elapsed=time.monotonic, sleep=time.sleep,
                 wall=time.time, steady=time.monotonic, calls=None, grid=None, give_back=sounding.give_back):
        self.plan, self.path = plan, Path(path)
        if mail.AGAIN in planner.sends(plan) and 'again' not in plan:
            plan['again'] = mail.unfinished()
        self.reorder = plan['replan'] and not as_written
        self.fly = fly
        self.open_chat = open_chat or partial(chat_session, report=plan.get('report'),
                                              rf_gain=plan.get('rf_gain'))
        self.sounders = sounding.SOUNDERS if sounders is None else sounders
        #: `clock` dates things; `elapsed` measures them, so a clock set back cannot stretch the limit.
        self.clock, self.elapsed, self.sleep = clock, elapsed, sleep
        self.gain = gain or (rfgain.RfGain() if plan.get('rf_gain') else None)
        self.known = planner.evidence(outcomes.read() if calls is None else calls, grid)
        self.rescue = campaign.Rescue()
        self.code = 0
        for step in plan['steps']:
            for result in step['results']:
                self.known.reports += planner.reports_of(step, result)
        self.known.reports += planner.recent_reports(self.clock(), self.path)
        self.wall, self.steady, self.looked = wall, steady, None
        self.lock = threading.Lock()
        #: What a sounding found the radio on, until a contact takes it or it is given back.
        self.found, self.give_back = None, give_back
        #: Signals waiting for the same answer from PSKReporter.
        self.pending = []
        #: The bands of the sounding under way.
        self.turns = None
        #: The step being taken, and the one cut short because the operator skipped it.
        self.under_way = self.cut = None

    def save(self):
        planner.save(self.plan, self.path)

    def run(self):
        with claim.noting_stops() as self.stops, planner.announced(self.path) as self.me:
            ended, self.looked = threading.Event(), (self.wall(), self.steady())
            threading.Thread(target=self.watch, args=(ended,), name='plan-asks', daemon=True).start()
            try:
                self.steps()
                while self.skipped():
                    self.stops.clear()
                    self.code, self.cut = 0, None
                    self.steps()
            finally:
                ended.set()
        return self.code

    def watch(self, ended):
        """End the step under way once the operator skips it, and notice when the computer has slept."""
        while not ended.wait(ASKED_S):
            gone = self.awake()
            with self.lock:
                step, turns = self.under_way, self.turns
                halt = turns.halt if turns is not None else None
                if step is not None and self.cut is None and step in planner.asked_of(self.me)['skip']:
                    if halt is not None:
                        gone |= turns.leave(step, SKIPPED)
                    else:
                        self.cut = step
                        if hasattr(signal, 'pthread_kill'):
                            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
                        else:
                            _thread.interrupt_main()
            # Outside the lock, which the thread that keys takes for its last look.
            if gone and halt is not None:
                halt()

    def awake(self):
        """Whether the computer slept or its clock was moved since the last look. The run is then paused, and a band
        under way is left: what was agreed to was agreed to for then."""
        with self.lock:
            before, self.looked = self.looked, (self.wall(), self.steady())
            wall, steady = (now - then for now, then in zip(self.looked, before))
            moved = wall - steady
            if abs(moved) < JUMP_S and steady < SLEPT_S:
                return False
            why = (f'The computer\'s clock was moved back by {span(-moved)}' if moved <= -JUMP_S else
                   f'The computer slept, or its clock was moved ahead by {span(moved)}' if moved >= JUMP_S else
                   f'The computer slept for {span(steady)}')
            if self.turns is not None and self.under_way is not None:
                self.turns.leave(self.under_way, why[0].lower() + why[1:])
            planner.ask(self.me, pause=True, why=f'{why}. The run was paused.')
        print(f'  {why}. The run is paused: go on from the station page, or stop it and run the plan again.', flush=True)
        return True

    def skipped(self):
        """Whether the run ended only because the step under way was skipped. A stop counts for more."""
        return self.cut is not None and len(self.stops) <= 1 and not planner.asked_of(self.me)['stop']

    def heed_asks(self):
        """Leave out what the operator skipped, and wait for as long as they pause the run."""
        progress = self.plan['progress']
        while True:
            self.awake()
            asked = planner.asked_of(self.me)
            for step in self.plan['steps']:
                if step['id'] in asked['skip'] and step['state'] == 'waiting':
                    step['state'] = SKIPPED
            if bool(progress.get('paused')) != asked['pause']:
                progress['paused'] = asked['pause']
                if asked['pause']:
                    self.let_go()
                print('  Paused; the radio is free.' if asked['pause'] else '  Going on.', flush=True)
                self.save()
            if not asked['pause']:
                return
            self.sleep(PAUSE_S)
            self.heed()

    def heed(self):
        """End the run on a stop that came while a call was being taken down."""
        if self.stops:
            raise KeyboardInterrupt

    def steps(self):
        progress = self.plan['progress']
        progress['stopped_because'] = self.under_way = None
        progress['paused'] = False
        stop = None
        try:
            self.settle_unfinished()
            while (stop := self.finished()) is None:
                self.heed_asks()
                step = self.next_step()
                if self.pending and (step is None or step['do'] != 'sound'):
                    self.gather()
                    continue
                if step is None:
                    stop = 'No step is left.'
                    break
                stop = self.take(step)
                self.under_way = None
                if stop:
                    break
            if self.pending:
                self.gather()
        except KeyboardInterrupt:
            stop = self.stopped()
        finally:
            with claim.uninterrupted():
                while self.pending:
                    pending = self.pending.pop(0)
                    self.finish_sound(pending.turns, pending.so_far(sounding.UNASKED), '', stopped=True)
                now = self.stands()
                progress['paused'] = False
                progress['stopped_because'] = ' '.join(
                    [stop or 'The run ended on an error; its last line says which.',
                     *([f'Still open: {"; ".join(now.remains)}.'] if now.remains else [])])
                self.save()
                print(f'\n{progress["stopped_because"]}\nPlan and results: {self.path}', flush=True)
                self.let_go()
                if self.gain:
                    self.gain.restore()

    def stands(self):
        """How the plan stands now, written into it."""
        planner.settle(self.plan)
        waiting, held = planner.files(planner.sends(self.plan), self.plan.get('again'))
        queue = [mid for mid, _ in waiting]
        post = planner.sends(self.plan, 'rp')
        if any(step.get('mail') == 'rp' for step in self.plan['steps']):
            if not post or mail.OUTBOX in post:
                queue += post_queue()
            if batch := self.plan.get('post_retry'):
                queue += [r['mid'] for r in mailsystem.post_again(batch)]
        now = standing(self.plan, queue, held)
        self.plan['progress'].update(state=MET if now.met else PARTLY if any(
            result.get('state') == PARTLY for result in results(self.plan)) else None, remains=list(now.remains))
        return now

    def finished(self):
        plan, now = self.plan, self.stands()
        if now.met:
            return f'Goal met: {planner.GOALS[plan["goal"]]}.'
        if not now.open:
            return 'No further call can help.'
        if plan['progress']['spent_s'] >= plan['limits']['minutes'] * 60:
            return f'The {plan["limits"]["minutes"]:g} minutes are used.'
        return None

    def to_send(self, name, *, carry=False):
        """What the next call carries, in `--send` terms: nothing a far end has, and nothing
        new in place of a message that may have gone."""
        named, (taken, doubtful) = planner.send_word(name, self.plan['words'][name]), ours(self.plan)
        if not named and carry:
            named = mail.OUTBOX
        if not named:
            return None
        done = taken | given_up(self.plan)
        if named.partition(':')[0] not in mail.COMPOSED:
            return [path for mid, path in planner.files({named}, self.plan.get('again'))[0] if mid not in done] or None
        if not taken | doubtful:
            return named
        return [mail.offer_again(record) for mid, record in composed(self.plan).items()
                if mid in doubtful - done and 'native' not in record] or None

    def next_step(self):
        waiting = [step for step in self.plan['steps'] if step['state'] == 'waiting']
        if waiting and self.reorder and self.plan['goal'] != 'chat':
            first = waiting[0]['id']
            if planner.replan(self.plan, self.known, self.clock()):
                waiting = [step for step in self.plan['steps'] if step['state'] == 'waiting']
                if waiting[0]['id'] != first:
                    print(f'  The results so far put step {waiting[0]["id"]} first.', flush=True)
            self.save()
        elif not self.reorder:
            # Repeats wait until every other station has had its turn.
            visits = planner.called(self.plan)
            waiting.sort(key=lambda step: visits[step.get('call')])
        return waiting[0] if waiting else None

    def take(self, step):
        """One step from start to saved result. Returns why the run should end, or None."""
        began = self.elapsed()
        with self.lock:
            self.under_way = step['id']
        step.update(state='running', started_utc=self.clock().isoformat())
        if step['do'] == 'call':
            # Which arm this run leaves is told by name, whatever the clock does.
            step['arms_before'] = [record['arm'] for record in self.arms(step)]
        self.save()
        print(f'\n=== step {step["id"]}: {step["why"]} ===', flush=True)
        try:
            stop = {'call': self.call, 'sound': self.sound, 'chat': self.chat}[step['do']](step)
            self.heed()
            if step['state'] == 'running':
                step['state'] = 'waiting'
        finally:
            # A step left `running` is settled from its arm when the plan is next run.
            self.plan['progress']['spent_s'] += self.elapsed() - began
            self.save()
        if stop == campaign.STOPPED_BY_HAND or step['results'] and step['results'][-1]['state'] == STOPPED:
            return self.stopped()
        return stop

    def let_go(self):
        """Give the radio back as a sounding found it, if no contact has taken it since."""
        found, self.found = self.found, None
        if found is not None:
            self.give_back(found)

    def stopped(self):
        self.code = INTERRUPTED
        return 'Stopped by the operator.'

    def call(self, step):
        mode, args = planner.mode_args(self.plan, step['mode'])
        args.console_argv = ['plan', 'run', str(self.path)]
        if mode.name == 'pactor':
            args.path_km = self.known.path_km(step['call'])
        peer = next((p for p in roster.peers(mode) if p['id'] == step['peer_id']), None)
        if peer is None:
            step['state'] = 'done'
            return self.note(step, f'{step["peer_id"]} is no longer in the {mode.name} station list')
        from . import gateways
        args.mail = step.get('mail', 'wl')
        if args.mail == 'rp':
            if ('rp' not in gateways.systems(peer) or peer.get('inactive_since')
                    or peer['call'].upper() != step['call'] or peer['dial_hz'] != step['dial_hz']):
                step['state'] = 'done'
                return self.note(step, 'RadioPost gateway listing changed')
        if step['hours'] and not roster.hours_open(step['hours'], self.clock().hour)[0]:
            print(f'  !! {step["call"]} lists its hours as {step["hours"]} UTC, which is not now.', flush=True)
        retry = self.plan.get('again') if args.send == mail.AGAIN and args.mail == 'wl' else None
        if retry and retry['p2p'] and retry['p2p'] != peer['call'].upper():
            raise ValueError(f'This message is for {retry["p2p"]}.')
        args.rf_gain = bool(self.gain)
        args.rf_gain_owner = self.gain
        while True:
            receive_only = getattr(args, 'direction', '') == 'rx'
            carry = not receive_only and (not mode.mails or mode.mails(args))
            args.send = None
            if args.mail == 'rp':
                named = planner.send_word(mode.name, self.plan['words'][mode.name], 'rp')
                taken, doubtful = ours(self.plan)
                excluded = given_up(self.plan) | taken
                allowed = []
                if carry and named in (None, mail.OUTBOX):
                    allowed = [mid for mid in post_queue() if mid not in excluded]
                elif carry and named:
                    batch = self.plan.get('post_retry') if named == mail.AGAIN else mailsystem.post_batch(
                        [row for mid, row in composed(self.plan).items() if mid in doubtful and 'native' in row])
                    if batch:
                        args.post_retry = {k: v for k, v in batch.items() if 'rp:' + k not in excluded}
                        allowed = [r['mid'] for r in mailsystem.post_again(args.post_retry)]
                        if allowed:
                            args.send = mail.AGAIN
                    elif not taken and not doubtful:
                        args.send = named
                step['sending'] = allowed
                args.post_receive = dict(offer=[mid[3:] for mid in allowed])
            else:
                if carry:
                    args.send = self.to_send(mode.name, carry='wl' in gateways.systems(peer))
                args.retry = retry if args.send else None
                if isinstance(args.send, list) and not retry:
                    args.repeat_delivery = next((row for row in composed(self.plan).values()
                                                 if Path(row['path']) in args.send), None)
                if not args.send and getattr(args, 'direction', None) == 'tx':
                    args.direction = 'rx'       # transmitting with nothing named would compose a test message
                step['sending'] = ([mid for path in args.send if (mid := planner.message_id(path))] or True
                                   if isinstance(args.send, list) else bool(args.send))
            self.save()
            ways = modes.arms_at(mode, args, peer)
            way, asks = next((w for w in ways if getattr(w[0], 'bw', None) == peer.get('bw_hz')), ways[0])
            call = campaign.Call(mode, way, peer, key=peer['id'], why=step['why'], asks=asks)
            self.heed()
            entry, stop = self.fly(call)
            if entry['outcome'] != modes.NOT_ATTEMPTED:
                self.found = None
            with claim.uninterrupted():
                self.record(step, entry, stop, mode)
            self.heed()
            if step['results'][-1]['state'] == STOPPED:
                return campaign.STOPPED_BY_HAND
            if not entry.get('interrupted'):
                break
            if stop := self.rescue.run(call, entry):
                return stop
        self.code = entry.get('refusal_exit_code', 2) if stop else 0
        return stop

    def record(self, step, entry, stop, mode):
        """Write one arm's result beside its step, and learn from it."""
        written = Path(entry.get('directory') or '') / 'provenance.json'
        read = roster.read_json(written) if entry.get('directory') and written.is_file() else None
        facts, call = self.judged(step, read, mode, step['sending'])
        said = outcomes.spell(call) if call and call.tried else entry.get('outcome') or 'nothing on record'
        if stop == campaign.STOPPED_BY_HAND:
            facts['by_hand'] = True
        self.note(step, said + (f' ({entry["note"]})' if entry.get('note') else ''), **facts)
        self.settle(step, call)

    def judged(self, step, read, mode, sending):
        """One arm's evidence as a result keeps it, and its outcome for the ranking."""
        if not read or not read.get('started_utc'):
            return dict(tried=False), None
        text = outcomes.transcript(read, operator.data_root())
        facts = outcomes.read_text(read, outcomes.written(read)[0], text, mode.name, ())
        call = outcomes.Outcome(
            arm=read['arm'], mode=mode.name, call=step['call'].upper(), band_m=step['band_m'],
            centre_hz=step['centre_hz'], started=logbook.moment(read['started_utc']),
            ended=logbook.moment(read['ended_utc']) if read.get('ended_utc') else None, **facts)
        if call.key not in {known.key for known in self.known.outcomes}:
            self.known.learn([call])
        if step.get('mail') == 'rp':
            rows = mailsystem.post_rows(read)
            if rows:
                sending = [row['mid'] for row in rows]
            states = post_states(sending)
            taken = [mid for mid in sending if states.get(mid) and states[mid] <= {'taken', 'collected', 'delivered'}]
            doubtful = [mid for mid in sending if 'unconfirmed' in states.get(mid, ())]
            moved = outcomes.Mail(taken=taken, doubtful=doubtful, offered=sending,
                                  clear='session ended: the exchange finished' in (text or ''))
            facts['sent'] = True if taken else None
        else:
            moved = outcomes.mail_moved(read, text, facts, sending)
        test = read.get('delivery') or next((r for r in read.get('post', ()) if 'source' in r), None)
        return dict(arm=call.arm, delivery=test if test and test['mid'] in moved.doubtful else None,
                    sending=sending, by_hand=outcomes.by_hand(read, text),
                    unsaid=call.tried is not False and call.answered is None,
                    **{fact: facts[fact] for fact in FACTS}, **asdict(moved)), call

    def settle(self, step, call):
        """Whether this step has had its turn, and what it makes of the station's others."""
        calls = [other for other in self.plan['steps'] if other.get('call') == step['call']]
        tries, tried = self.plan['limits']['tries'], sum(
            bool(result.get('tried')) for other in calls for result in other['results'])
        reached = self.plan['goal'] == 'reach' and call is not None and call.answered
        done = reached or tried >= tries or len(step['results']) >= tries * VISITS_PER_TRY
        step['state'] = 'done' if done else 'waiting'
        for other in calls:
            if other['state'] == 'waiting' and (reached or tried >= tries):
                other['state'] = (f'not needed: step {step["id"]} reached it' if reached else
                                  f'not called: {tries} tries at {step["call"]} are used')

    def sound(self, step):
        """This signal on every band still waiting for it, whose reports come together."""
        sounder = self.sounders.get(step['signal'])
        steps = {other['band_m']: other for other in self.plan['steps'] if other is step or (
            other['do'] == 'sound' and other['signal'] == step['signal'] and other['state'] == 'waiting')}
        said = f'no {step["signal"]} sounder is installed here'
        options = ({'to_wsprnet': self.plan['wsprnet']}
                   if 'wsprnet' in self.plan and step['signal'] in sounding.FOR_WSPRNET else {})
        mode = step['signal'].removeprefix('hear-')
        if mode in ('radev2', 'pacev1') and mode in step:
            options['previewed'] = {band: s[mode].get('dial_hz') for band, s in steps.items()}
        soundings, stopped, turns = [], None, Turns(self, steps)
        if sounder is not None:
            with self.lock:
                self.turns = turns
            try:
                soundings = sounder.sound(list(steps), power_w=self.plan['limits']['power_w'],
                                          report=self.plan.get('report'), turns=turns, **options)
            except sounding.Stopped as stop:
                soundings, stopped = stop.soundings, stop
            except (claim.station_client.ClientError, ValueError, RuntimeError, OSError) as error:
                # The calls that follow do not depend on it.
                said = f'the sounding did not run: {error}'
            finally:
                turns.over()
                with self.lock:
                    self.turns = None
        if not self.pending or self.pending[-1].turns is not turns:
            self.finish_sound(turns, soundings, said, stopped)
        if stopped:
            raise KeyboardInterrupt

    def gather(self):
        """One upload wait and one question for all the signals before a call."""
        began = self.elapsed()
        try:
            first = min(self.pending, key=lambda p: p.began)
            found = first.sounder.ask(first.asked, first.began)
            while self.pending:
                pending = self.pending[0]
                results = pending.results(first, found)
                with claim.uninterrupted():
                    self.finish_sound(pending.turns, results, 'nothing was sent')
                    self.pending.pop(0)
                    self.save()
        finally:
            self.plan['progress']['spent_s'] += self.elapsed() - began

    def finish_sound(self, turns, soundings, said, stopped=False):
        steps = turns.steps
        with claim.uninterrupted():
            turns.replaced()
            for heard in soundings:
                other = steps.pop(heard.band_m)
                other['state'] = turns.state(other['id']) if other['id'] in turns.leaving else 'done'
                self.sounded(other, heard)
            for other in steps.values():
                if stopped or other['id'] in turns.refused:
                    other['state'] = 'waiting'
            if stopped:
                return
            for other in steps.values():
                if other['id'] in turns.refused:
                    continue
                if other['id'] in turns.leaving:
                    other['state'] = turns.state(other['id'])
                    continue
                other['state'] = 'done'
                self.note(other, said)

    def sounded(self, step, heard):
        said, facts = sounded(heard)
        self.note(step, said, **facts)
        self.known.reports += heard.reports()

    def chat(self, step):
        """Hand the station to the chat console, and read what it logged once it closes."""
        mode = modes.resolve(step['mode'])

        def met():
            return {record['arm']: record.get('call') for record in logbook.records(mode) if record.get('application')}
        before = met()
        step['state'] = 'done'
        code = self.open_chat(step['mode'], step['band_m'])
        if not code or code in outcomes.SIGNALLED:
            self.found = None
        new = {arm: call for arm, call in met().items() if arm not in before}
        self.note(step, 'chatted with ' + ', '.join(sorted({call for call in new.values() if call})) if new else
                  f'the chat console ended with exit code {code}' if code else 'no chat contact',
                  connected=bool(new), by_hand=code in outcomes.SIGNALLED)
        if code and code not in outcomes.SIGNALLED:
            self.code = code
            return f'The chat console ended with exit code {code}.'
        return None

    def note(self, step, said, **facts):
        """Add a result to a step, in the state `decide` gives it."""
        result = dict(at=self.clock().isoformat(), said=said, **facts)
        step['results'].append(result)
        result['said'] += self.copies(result)
        result['state'] = decide(self.plan, result, self.stands())
        print(f'  step {step["id"]}: {result["state"]}: {result["said"]}', flush=True)

    def copies(self, result):
        """What a result says about mail it offered again."""
        again = [mid for mid in reoffered(self.plan, result) if mid not in result['held']]
        return (f'; {", ".join(again)} was offered again with the same ID, and the recipient may get '
                'more than one copy') if again else ''

    def settle_unfinished(self):
        """Finish the book-keeping of a step whose run ended without it, and look again at what was not known."""
        for step in self.plan['steps']:
            for result in step['results']:
                if step['do'] == 'call' and result['state'] == UNKNOWN and result.get('arm'):
                    self.look_again(step, result)
            if step['state'] not in ('running', REPORTS):
                continue
            step['state'] = 'waiting'
            if step['results'] and (kept := step['results'][-1])['state'] == REPORTS:
                kept['state'] = decide(self.plan, kept, self.stands())
                continue
            if step['do'] == 'call' and 'arms_before' not in step:
                # Nothing tells its arm from an older one, so what it sent may have gone.
                sent = step.get('sending') or ()
                sent = tuple(sent) if isinstance(sent, (list, tuple)) else (outcomes.UNNAMED,)
                self.note(step, 'the last run ended during this step, and its call cannot be told from older ones',
                          unsaid=True, **asdict(outcomes.Mail(offered=sent, doubtful=sent)))
                continue
            if step['do'] == 'call':
                mode = modes.resolve(step['mode'])
                before = {*step['arms_before'], *(result.get('arm') for result in results(self.plan))}
                left = [record for record in self.arms(step) if record['arm'] not in before]
                if left:
                    facts, call = self.judged(step, left[0], mode, step.get('sending', False))
                    self.note(step, f'{outcomes.spell(call)} (settled from the arm the last run left)', **facts)
                    self.settle(step, call)
                    continue
            self.note(step, 'the last run ended during this step; nothing was recorded')

    @staticmethod
    def arms(step):
        """The arms on record at a step's channel, newest first."""
        return [record for record in logbook.records(modes.resolve(step['mode']), call=step['call'])
                if record.get('centre_hz') == step['centre_hz']]

    def look_again(self, step, result):
        """An arm still running when it was read may have ended since."""
        mode = modes.resolve(step['mode'])
        read = next((record for record in logbook.records(mode, call=step['call'])
                     if record['arm'] == result['arm']), None)
        if read is None:
            return
        facts, call = self.judged(step, read, mode, result['sending'])
        facts['by_hand'] = result['by_hand'] or facts['by_hand']
        if facts != {name: result.get(name) for name in facts}:
            result.update(facts, said=f'{outcomes.spell(call)} (read again)')
            result['said'] += self.copies(result)
            result['state'] = decide(self.plan, result, self.stands())


def spell_reception(heard):
    return dict(asdict(heard), at=heard.at.isoformat())


def span(seconds):
    return f'{seconds:.0f} s' if seconds < 120 else f'{seconds / 60:.0f} min'


def chat_session(name, band_m, *, report=None, rf_gain=None):
    from . import chat
    words = ['--band', str(band_m)]
    if rf_gain is not None:
        words.append('--rf-gain' if rf_gain else '--no-rf-gain')
    if report is not None:
        words.append('--pskreporter' if report else '--no-pskreporter')
    return chat.run(words, protocol='pactor') if name == 'pactor' else chat.run(words)


@claim.release_confirmation()
def run(plan, path, *, as_written=False, **collaborators):
    return Executor(plan, path, as_written=as_written, **collaborators).run()
