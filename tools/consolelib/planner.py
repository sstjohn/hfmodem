# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A plan: who to call next for a goal, in what order, why, and when to stop.

The planner reads past calls, the station lists and any recent reports, and
writes a JSON file. It opens no port, radio or audio device. The file is the
whole agreement: `executor` calls only the stations in it, and the operator may
reorder, delete or edit its steps before running it or between runs.

    goal      send, receive or both for station mail, chat, reach or sound
    limits    minutes, tries at each station over all bands and modes, the power every step uses, and
              how often mail that may have gone is offered again
    words     each mode's own `console MODE campaign` words, used for every call
    replan    whether results may reorder the steps still waiting
    report    whether PSKReporter is told whom a sounding hears
    wsprnet   whether WSPRnet is told whom a WSPR sounding hears; without it the station file decides
    steps     what to do, in order, each with its reason and, later, its results
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import statistics

from hfmodem.core import rfgain
from hfmodem.core.config import spell_power
from hfmodem.station import pskreporter, wsprnet

from . import mail, modes, odds, operator, outcomes, roster, sounding

SCHEMA = 'hfmodem-plan-1'
GOALS = {
    'send': 'the queued mail has been taken',
    'receive': 'a gateway has sent all the mail it offered and said it has no more',
    'both': 'the queued mail has been taken, and a gateway has sent all it offered and said it has no more',
    'chat': 'a chat station has connected',
    'reach': 'every station here has been called',
    'sound': 'every band here has been sounded',
}
#: How long a sounding is weighed by plans made after it.
RECENT = timedelta(hours=3)
#: How many times one plan may offer a message again that may have gone.
REOFFERS = 2
CHAT_MODES = ('vara', 'pactor')
CHAT_MINUTES = 15.0
#: Minutes a call takes when this station's log is too short to say: silent, answered.
CALL_MINUTES = (3.0, 8.0)
STALE_DAYS = 30


def positive(text):
    value = float(text)
    if not value > 0 or not math.isfinite(value):
        raise argparse.ArgumentTypeError('Expected a number above 0.')
    return value


def parser():
    top = argparse.ArgumentParser(
        prog='console plan', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Words this command does not know go to every mode\'s campaign (--skip, --only, --pounce, '
               '--send, --max-distance-km ...); the words after --with MODE go to that mode alone, and '
               'name the modes the plan may use. Channels are sensed before each call unless '
               '--pounce or --force says otherwise.')
    make = top.add_subparsers(dest='action', required=True)
    new = make.add_parser('new', help='write a plan and show it', allow_abbrev=False)
    new.add_argument('--goal', choices=tuple(GOALS), required=True,
                     help='what the plan is for: send or receive mail or both, chat, reach every station, '
                          'or sound the bands')
    new.add_argument('--band', type=int, nargs='+', required=True, help='the bands it may use')
    new.add_argument('--minutes', type=positive, default=60.0,
                     help='start nothing new after this much running time (default %(default)g)')
    new.add_argument('--power', type=positive, metavar='W', help='RF power for every step')
    new.add_argument('--tries', type=int, default=2, choices=range(1, 10), metavar='N',
                     help='call each station at most this many times, over all bands and modes '
                          '(default %(default)s)')
    new.add_argument('--limit', type=int, default=20, metavar='N',
                     help='plan at most this many calls (default %(default)s)')
    new.add_argument('--reoffers', type=int, default=REOFFERS, choices=range(REOFFERS + 1),
                     help='offer mail that may have gone again at most this many times, with the same message '
                          'ID; the recipient may get more than one copy, and 0 turns it off (default %(default)s)')
    new.add_argument('--sound', nargs='+', type=operator.waveform_name, choices=tuple(sounding.SIGNALS), default=[],
                     help="sound each band before calling. Try wspr or ohfd for a beacon, radev2 or pacev1 for digital voice, "
                          'or hear- names to listen only. FT8, CW and RTTY call CQ for reports and make no contacts')
    rfgain.add_choice(new)
    pskreporter.add_choice(new)
    wsprnet.add_choice(new)
    new.add_argument('--out', type=Path, help='where to write the plan')
    new.add_argument('--go', action='store_true', help='run the plan as soon as it is written')
    for name, text in (('show', 'print a plan and its results; opens nothing'),
                       ('run', 'run a plan, or go on with one that was stopped')):
        one = make.add_parser(name, help=text)
        one.add_argument('plan', type=Path, help='the plan file')
        if name == 'run':
            one.add_argument('--as-written', action='store_true',
                             help='keep the order in the file whatever the results say')
            rfgain.add_choice(one)
            pskreporter.add_choice(one)
            wsprnet.add_choice(one)
    return top


def places(names=modes.KNOWN):
    """Where each listed station is, from the rosters and the saved gateway lists."""
    import csv
    from hfcapture import grid_to_latlon
    found = {}

    def add(call, grid):
        if call and isinstance(grid, str) and roster.GRID.fullmatch(grid.strip()):
            found.setdefault(call.strip().upper(), grid_to_latlon(grid))

    for name in names:
        for peer in roster.peers(modes.resolve(name)):
            add(peer['call'], peer.get('grid'))
    for path in sorted((operator.data_root() / 'cache').glob('winlink-*-gateways.csv')):
        with path.open(encoding='utf-8-sig', newline='') as rows:
            for row in csv.DictReader(rows):
                add(row.get('Callsign') or '', row.get('GridSquare') or '')
    return found


def home_grid(grid=None):
    from hfmodem.core import config
    if not grid:
        path = operator.station_file()
        grid = config.load(path).station.grid if path.is_file() else ''
    return grid if grid and roster.GRID.fullmatch(grid) else ''


def evidence(calls, grid=None, reports=()):
    from hfcapture import grid_to_latlon
    where, home = places(), home_grid(grid)
    for call in calls:
        if roster.GRID.fullmatch(call.grid):
            where.setdefault(call.call, grid_to_latlon(call.grid))
    return odds.Evidence(calls, where, grid_to_latlon(home) if home else None, reports)


def mode_args(plan, name):
    """The campaign arguments a mode reads out of the plan, exactly as its own command would."""
    import console
    mode = modes.resolve(name)
    bands = [str(band) for band in plan['limits']['bands_m'] if band in mode.bands]
    words = ['campaign', '--band', *bands, *plan['words'][name]]
    if plan['limits']['power_w']:
        words += ['--power', f'{plan["limits"]["power_w"]:g}']
    args = console.parser_for(mode).parse_args(words + ['--execute'])
    return mode, args


def post_words(words):
    return '--mail=rp' in words or any(a == '--mail' and b == 'rp' for a, b in zip(words, words[1:]))


def default_words(name, goal, given):
    """The words a mode cannot do without, unless the operator gave their own."""
    words = list(given)
    named = {word.split('=', 1)[0] for word in words}
    if not named & {'--sense', '--pounce', '--force'}:
        words.append('--sense')
    if goal in ('send', 'both') and '--send' not in named and not post_words(words):
        words += ['--send', 'outbox']
    if name == 'vara' and '--bw' not in named:
        from .vara import BANDWIDTHS
        words += ['--bw', *map(str, BANDWIDTHS)]
    return words


def durations(calls):
    """Median minutes of a silent and of an answered call, per mode."""
    spent = defaultdict(list)
    for call in calls:
        if call.tried and call.ended and not call.interrupted and call.answered is not None:
            spent[call.mode, call.answered].append((call.ended - call.started) / timedelta(minutes=1))
    return {name: tuple(statistics.median(spent[name, said]) if len(spent[name, said]) >= 5 else default
                        for said, default in zip((False, True), CALL_MINUTES)) for name in modes.KNOWN}


def in_ten(chance):
    tenths = round(chance * 10)
    return ('less than 1 in 10' if tenths < 1 else 'better than 9 in 10' if tenths > 9 else
            f'about {tenths} in 10')


def reason(step, seen, length_km, now):
    """One step's reason, in words a person can check against the log."""
    name, band = step['mode'].upper(), f'{step["band_m"]} m'
    said = []
    if seen.reports:
        said.append(f'fresh reports from {seen.reports} station{"s" * (seen.reports != 1)} near it on {band}')
    if math.isfinite(length_km):
        said.append(f'{length_km / 1.609344:.0f} miles')
    if seen.tried:
        said.append(f'answered {seen.answered} of {seen.tried} {name} calls on {band}'
                    + (f', last {ago(now - seen.last_answer)} ago' if seen.last_answer else ''))
    if seen.elsewhere[0]:
        said.append(('answered ' if not seen.tried else '')
                    + f'{seen.elsewhere[1]} of {seen.elsewhere[0]} calls in other modes or bands')
    if seen.silent:
        said.append(f'nobody listening on {band} reported our last sounding there')
    return '; '.join(said) or 'on the current station list'


def ago(span):
    hours = span / timedelta(hours=1)
    return f'{hours * 60:.0f} min' if hours < 2 else f'{hours:.0f} h' if hours < 48 else f'{hours / 24:.0f} days'


def channel_for(peers, calls):
    """Which of a station's channels in one band to use: the last that answered, else the first listed."""
    listed = {peer['centre_hz']: peer for peer in reversed(peers)}
    return next((listed[call.centre_hz] for call in reversed(calls)
                 if call.answered and call.centre_hz in listed), peers[0])


def call_steps(plan, known, now, *, auto_outbox=()):
    """Every open station the limits allow, unranked, and what the rosters had to say about it."""
    from . import gateways, mailsystem
    found, notes = [], []
    saved = mailsystem.setting()
    tried = defaultdict(list)
    for call in known.outcomes:
        tried[call.mode, call.call, call.band_m].append(call)
    for name in plan['words']:
        if not set(plan['limits']['bands_m']) & set(modes.resolve(name).bands):
            notes.append(f'{name} does not use these bands.')
            continue
        mode, args = mode_args(plan, name)
        if name in auto_outbox:
            args.send = None
        open_now, said = roster.channels(mode, args.band, now, skip=args.skip, args=args)
        notes += [f'{name}: {note}' for note in said]
        if not open_now:
            notes.append(f'{name}: no listed station is open on these bands; '
                         f'`console peers refresh {name}` loads the current list.')
        compiled = roster.compiled_utc(mode)
        if compiled and (age := (now - parse(compiled)).days) > STALE_DAYS:
            notes.append(f'{name}: the station list is {age} days old; `console peers refresh {name}` updates it.')
        stations = defaultdict(list)
        for peer in open_now:
            services = gateways.systems(peer)
            system = args.mail or (services[0] if len(services) == 1 else saved)
            if not system or system == 'rp' and 'rp' not in services:
                notes.append(f"{peer['id']} needs a listed or chosen mail service.")
                continue
            if system == 'rp':
                mailsystem.choose(mode, peer, args)
            stations[peer['call'].upper(), peer['band_m'], system].append(peer)
        for (call, band, system), peers in stations.items():
            peer = channel_for(peers, tried[name, call, band])
            found.append(dict(do='call', mode=name, call=call, mail=system, band_m=band, peer_id=peer['id'],
                              centre_hz=peer['centre_hz'], dial_hz=peer['dial_hz'],
                              hours=peer.get('hours') or '', state='waiting', results=[]))
    return found, notes


def parse(text):
    when = datetime.fromisoformat(text)
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def called(plan):
    """How many times each station has been visited in this plan, over all its steps."""
    return Counter(step['call'] for step in plan['steps'] if step['do'] == 'call' for _ in step['results'])


def plans():
    """Every plan file kept here, the newest first."""
    return sorted((operator.data_root() / 'plans').glob('*-*.json'), reverse=True)


def reports_of(step, result):
    """A saved sounding's reports, as they were weighed when it ran."""
    if step['do'] != 'sound' or 'heard_us' not in result:
        return []
    back = [[sounding.Reception(**dict(r, at=parse(r['at']))) for r in result[key]]
            for key in ('heard_us', 'we_heard')]
    return sounding.Sounding(step['band_m'], step['signal'], parse(result['at']), *back,
                             listeners=result['listeners']).reports()


def recent_reports(now, besides=None):
    """What the soundings of the last hours said, from every plan but the one at `besides`."""
    found = []
    for path in plans():
        try:
            if (path == besides or now.timestamp() - path.stat().st_mtime > RECENT.total_seconds()):
                continue
            for step in load(path)['steps']:
                for result in step['results']:
                    if timedelta(0) <= now - parse(result['at']) < RECENT:
                        found += reports_of(step, result)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return found


def asks_file():
    return operator.data_root() / 'plans' / 'asked.json'


def running_file():
    return operator.data_root() / 'plans' / 'running.json'


def running():
    """The run under way, started from a terminal or a page: its `pid`, `started` and `plan`, or None."""
    from hfmodem.core import claim
    try:
        found = json.loads(running_file().read_text(encoding='utf-8'))
        alive = claim.process_matches(found['pid'], found['started'])
    except (OSError, ValueError, KeyError, TypeError, claim.ClaimError):
        return None
    return found if alive else None


def ask(run, **asked):
    """Leave word for the run under way: `pause` and `why`, the IDs of steps to `skip`, or that it was told to `stop`."""
    now = asked_of(run)
    if 'pause' in asked:
        now['why'] = asked.get('why', '')
    save(dict(run=run['nonce'], pause=asked.get('pause', now['pause']),
              stop=asked.get('stop', now['stop']), why=now['why'], skip=sorted({*now['skip'], *asked.get('skip', ())})), asks_file())


def asked_of(run):
    """What the run has been asked. Words left for another run are not for this one."""
    try:
        found = json.loads(asks_file().read_text(encoding='utf-8'))
        if found['run'] == run['nonce']:
            return found
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return dict(pause=False, stop=False, skip=[], why='')


@contextmanager
def announced(path):
    """Say that this process runs the plan at `path`. One plan runs at a time: they share one radio."""
    from hfmodem.core import claim
    if (other := running()) is not None:
        raise ValueError(f'A plan is already running, {other["plan"]} (pid {other["pid"]}). '
                         'Stop it, or wait until it ends.')
    mine = dict(pid=os.getpid(), started=claim.process_started(os.getpid()), plan=str(Path(path).resolve()),
                nonce=os.urandom(8).hex())
    save(mine, running_file())
    try:
        yield mine
    finally:
        try:
            if json.loads(running_file().read_text(encoding='utf-8'))['nonce'] == mine['nonce']:
                running_file().unlink()
        except (OSError, ValueError, KeyError, TypeError):
            pass


def score(plan, steps, known, now):
    """Give each call step its chance and reason as things stand now."""
    weights, visits = known.weights(now), called(plan)
    for step in steps:
        seen = known.odds(step['mode'], step['call'], step['band_m'], now, weights)
        length = known.path_km(step['call'])
        step['chance'] = round(seen.chance, 3)
        step['why'] = reason(step, seen, length, now)
        step['open'] = roster.hours_open(step['hours'], now.hour)[0] if step['hours'] else True
        step['visits'] = visits[step['call']]
        step['km'] = None if math.isnan(length) else round(length)


def turn(step):
    """The calling order: soundings, then the station called least so far, the likeliest, the nearest."""
    return (step['do'] != 'sound', not step.get('open', True), step.get('visits', 0),
            -step.get('chance', step.get('contacts', 0)), step.get('km') is None, step.get('km'))


def chat_steps(plan, calls, now):
    """The chat calling frequencies the limits allow, the ones with most contacts at this hour first.

    Only chats that connected are on record, so this is a count and not a chance.
    """
    found = []
    for name in plan['words']:
        for band in plan['limits']['bands_m']:
            near = [c for c in calls if c.application and c.mode == name and c.band_m == band
                    and abs((c.started.hour - now.hour + 12) % 24 - 12) <= odds.HOUR_SPREAD]
            latest = f', last {ago(now - max(c.started for c in near))} ago' if near else ''
            found.append(dict(do='chat', mode=name, band_m=band, state='waiting', results=[],
                              contacts=len(near), why=f'{len(near)} past {name.upper()} chat contact(s) on '
                                                      f'{band} m near this hour{latest}'))
    return found


def send_word(name, words, system='wl'):
    """What one mode's words name to send, or None."""
    given = {}
    for word, value in zip(words, [*words[1:], '']):
        option, joined, own = word.partition('=')
        given[option] = own if joined else value
    return given.get('--send') or (mail.DELIVERY if system == 'wl' and name == 'vara' and given.get('--direction') == 'tx' else None)


def sends(plan, system='wl', steps=None):
    calls = [s for s in (plan['steps'] if steps is None else steps) if s['do'] == 'call']
    names = {s['mode'] for s in calls if s.get('mail', 'wl') == system}
    return {named for name, words in plan['words'].items()
            if (name in names if calls else post_words(words) == (system == 'rp'))
            and (named := send_word(name, words, system))}


def message_id(path):
    """The ID in a message file, or None for one that does not read."""
    from hfmodem.winlink.message import Message, MessageError
    try:
        return Message.parse(path.read_bytes()).mid
    except (OSError, MessageError):
        return None


def files(named, retry=None):
    """(message ID, file) for each file these `--send` words name, and the IDs of the settled ones left out."""
    done = settled()
    paths = [path for word in sorted(named - {mail.AGAIN}) if word.partition(':')[0] not in mail.COMPOSED
             for path in (mail.queued() if word == mail.OUTBOX else [Path(word).expanduser().resolve()])]
    # One that does not read goes under its name: the call itself will say what is wrong with it.
    found = [(message_id(path) or path.name, path) for path in paths]
    waiting = [(mid, path) for mid, path in found if mid not in done]
    if mail.AGAIN in named and (batch := mail.unfinished(retry)):
        waiting += [(row['mid'], path) for row, path in zip(batch['rows'], mail.retry_paths(batch))]
    return waiting, sorted({mid for mid, _ in found} & done.keys())


def settled_file():
    return operator.data_root() / 'plans' / 'settled.json'


def settled():
    """The messages a gateway has said it already has, by ID. No later plan offers them, wherever its file is."""
    path = settled_file()
    try:
        return json.loads(path.read_text(encoding='utf-8'))['messages']
    except FileNotFoundError:
        return {}
    except (ValueError, KeyError, TypeError):
        raise ValueError(f'{path} does not read as the settled messages. Move it away to go on; '
                         'messages in it may then be offered again.') from None


def settle(plan):
    """Keep what the gateways of this plan said they already have."""
    held = {mid: dict(call=step['call'], at=result['at'])
            for step in plan['steps'] for result in step['results'] for mid in result.get('held', ())}
    if plan.get('again', {}).get('p2p'):
        return
    if held and held.keys() - (known := settled()).keys():
        save(dict(messages=held | known), settled_file())


def held_note(done):
    return f'{", ".join(done)} is not offered: a gateway said it already has it'


def send_notes(plan, steps):
    from . import mailsystem
    said = []
    named = sends(plan, steps=steps)
    if mail.AGAIN in sends(plan, 'rp', steps):
        rows = mailsystem.post_again()
        plan['post_retry'] = mailsystem.post_batch(rows)
        said.extend(mailsystem.post_lines(dict(post=rows)))
    if mail.AGAIN in named:
        batch = plan['again'] = mail.unfinished()
        said += mail.retry_notes(batch, mail.retry_paths(batch))
    if plan['goal'] not in ('send', 'both'):
        return said
    done = files(named - {mail.AGAIN})[1]
    if done:
        said.append(held_note(done) + '.')
    if mail.OUTBOX in named and not files({mail.OUTBOX})[0]:
        said.append(f'no message is waiting in {mail.outbox_directory()}, so there is nothing to send yet; '
                    'write one with `console wl mail new`, or name one with --send.')
    return said


def build(goal, bands, given, *, minutes=60.0, power_w=None, tries=2, limit=20, sound=(), reoffers=REOFFERS,
          rf_gain=False, report=None, now, calls, grid=None, sounders=None, reports=()):
    """The plan as a dictionary. `given` is each allowed mode's own words, and `report`
    whether to publish who is heard, None leaving it to the station file."""
    sounders = sounding.SOUNDERS if sounders is None else sounders
    if goal == 'chat':
        given = {name: words for name, words in given.items() if name in CHAT_MODES}
    elif goal == 'sound':
        given = {}
        if not sound:
            raise ValueError('Name what to sound with, such as --sound ft8.')
    plan = dict(schema=SCHEMA, created_utc=now.isoformat(), goal=goal,
                stop=f'Stop when {GOALS[goal]}, after {minutes:g} minutes of running, or when no step is left.',
                limits=dict(bands_m=list(bands), modes=list(given), power_w=power_w, minutes=minutes, tries=tries,
                            reoffers=reoffers),
                words={name: (list(words) if goal == 'chat' else default_words(name, goal, words))
                       for name, words in given.items()},
                replan=True, rf_gain=rf_gain, report=report, notes=[], steps=[],
                progress=dict(spent_s=0.0, state=None, remains=[], stopped_because=None))
    known = evidence(calls, grid, reports)
    if known.home is None and goal != 'sound':
        plan['notes'].append('set grid under [station] in the station file to count distance in a plan.')
    if goal == 'chat':
        waiting = chat_steps(plan, calls, now)
    elif goal == 'sound':
        waiting = []
    else:
        auto_outbox = [name for name, words in given.items() if goal in ('send', 'both')
                       and not post_words(words) and not any(w.split('=')[0] == '--send' for w in words)]
        waiting, said = call_steps(plan, known, now, auto_outbox=auto_outbox)
        for name in auto_outbox:
            if any(s['mode'] == name for s in waiting) and all(
                    s['mail'] == 'rp' for s in waiting if s['mode'] == name):
                plan['words'][name] = default_words(name, goal, [*given[name], '--mail', 'rp'])
        plan['notes'] += said + send_notes(plan, waiting)
        if peer := plan.get('again', {}).get('p2p'):
            waiting = [step for step in waiting if step['call'] == peer]
            if not waiting:
                raise ValueError(f'This message is for {peer}.')
        score(plan, waiting, known, now)
    waiting.sort(key=turn)
    found, chosen = len(waiting), Counter()
    if goal != 'chat':
        # A station has only so many tries, so only its likeliest channels are planned.
        for step in list(waiting):
            chosen[step['call']] += 1
            if chosen[step['call']] > tries:
                waiting.remove(step)
    first, upload = [], None
    for signal in sound:
        if signal not in sounders:
            plan['notes'].append(f'no {signal} sounder is installed; the plan goes on without it.')
            continue
        for band in dict.fromkeys(bands if goal == 'sound' else (step['band_m'] for step in waiting)):
            first.append(dict(do='sound', signal=signal, band_m=band, state='waiting', results=[],
                              minutes=sounders[signal].minutes,
                              why=f'{sounding.SIGNALS[signal]}, to show whether {band} m is open and where to'))
        if first and first[-1]['signal'] == signal:
            sounder = sounders[signal]
            if isinstance(sounder, sounding.Asker) and sounder.asking:
                upload = first[-1]
            else:
                first[-1]['minutes'] = round(first[-1]['minutes'] + sounder.asking, 1)
    if upload:
        upload['minutes'] = round(upload['minutes'] + sounding.Asker.UPLOAD_S / 60, 1)
    cost, spent = durations(calls), sum(step['minutes'] for step in first)
    for step in waiting:
        if spent >= minutes or len(plan['steps']) >= limit:
            break
        if goal == 'chat':
            step['minutes'] = CHAT_MINUTES
        else:
            silent, replied = cost[step['mode']]
            step['minutes'] = round(silent + step['chance'] * (replied - silent), 1)
        spent += step['minutes']
        plan['steps'].append(step)
    if (dropped := found - len(plan['steps'])) > 0:
        plan['notes'].append(f'the likeliest channels within the time and call limits are here; {dropped} more are on the lists.')
    plan['steps'] = first + plan['steps']
    for number, step in enumerate(plan['steps'], 1):
        step['id'] = number
        if step.get('mail') == 'rp':
            name = step['mode']
            if send_word(name, plan['words'][name], 'rp') not in (None, mail.AGAIN):
                from . import arm, campaign, mailsystem
                mode, args = mode_args(plan, name)
                peer = next(p for p in roster.peers(mode) if p['id'] == step['peer_id'])
                way, _ = modes.arms_at(mode, args, peer)[0]
                preview = arm.plan(mode, campaign.step_args(way, peer), now)
                step['messages'] = list(mailsystem.post_lines(preview))
    return plan


def replan(plan, known, now):
    """Rank what is left again. Nothing is added: the steps, bands, modes and power stay as agreed."""
    waiting = [step for step in plan['steps'] if step['state'] == 'waiting']
    before = [step['id'] for step in waiting]
    score(plan, [step for step in waiting if step['do'] == 'call'], known, now)
    waiting.sort(key=turn)
    plan['steps'] = [step for step in plan['steps'] if step['state'] != 'waiting'] + waiting
    return [step['id'] for step in waiting] != before


def load(path):
    plan = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(plan, dict) or plan.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a plan this console wrote.')
    for step in plan['steps']:
        if step['do'] != 'sound':
            continue
        signal = operator.waveform_name(step['signal'])
        if signal == step['signal']:
            continue
        step['signal'] = signal
        if 'freedv' in step:
            step['radev2'] = step.pop('freedv')
        for result in step['results']:
            for key in ('heard_us', 'we_heard'):
                for row in result.get(key, ()):
                    if row.get('mode'):
                        row['mode'] = operator.report_mode(row['mode'])
    return plan


def save(plan, path):
    from hfmodem.core.contactlog import atomic_json
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, plan)


def spell(plan):
    limits, progress = plan['limits'], plan['progress']
    yield (f'Goal: {plan["goal"]}. Bands {", ".join(f"{b} m" for b in limits["bands_m"])}; '
           + (f'modes {", ".join(limits["modes"])}; ' if limits['modes'] else '')
           + (spell_power(limits["power_w"]) if limits['power_w'] else 'power as each mode is set')
           + (f'; at most {limits["tries"]} call(s) at each station.' if limits['modes'] else '.'))
    yield plan['stop']
    if plan.get('report') and any(step['do'] == 'sound' for step in plan['steps']):
        yield 'PSKReporter is told whom the soundings hear.'
    if plan.get('wsprnet') and any(step.get('signal') in sounding.FOR_WSPRNET for step in plan['steps']):
        yield 'WSPRnet is told whom the WSPR soundings hear.'
    if (sends(plan) or sends(plan, 'rp')) and plan['goal'] in ('send', 'both'):
        yield (f'Mail that may have gone is offered again at most {limits["reoffers"]} time(s), with the same '
               'message ID; its recipient may then get more than one copy.' if limits['reoffers'] else
               'Mail that may have gone is not offered again.')
    for note in plan['notes']:
        yield f'  NOTE: {note}'
    if any('chance' in step for step in plan['steps']):
        yield 'Each chance is that the station answers.'
    for step in plan['steps']:
        what = (f'{step["mode"]:6} {step["call"]:9} {step["band_m"]:>3} m  dial {step["dial_hz"] / 1e6:.4f}'
                if step['do'] == 'call' else
                f'sound {step["signal"]:11} {step["band_m"]:>3} m' if step['do'] == 'sound' else
                f'{step["mode"]:6} chat      {step["band_m"]:>3} m')
        if step.get('mail'):
            what += '  ' + step['mail'].upper()
        chance = f'  {in_ten(step["chance"])}' if 'chance' in step else ''
        yield f'{step["id"]:>3}  {what}{chance}' + ('' if step['state'] == 'waiting' else f'  [{step["state"]}]')
        yield f'       {step["why"]}'
        for line in step.get('messages', ()):
            yield f'       {line}'
        for result in step['results']:
            yield f'       {result["at"][:16]}Z  {result["said"]}'
    waiting = sum(step.get('minutes', 0) for step in plan['steps'] if step['state'] == 'waiting')
    yield (f'{len(plan["steps"])} step(s); {progress["spent_s"] / 60:.0f} min run, '
           f'about {waiting:.0f} min if every waiting step is needed once.')
    if 'rf_gain_was' in progress:
        yield (f'The RF gain read {progress["rf_gain_was"]:g} before this plan changed it and has not been put '
               'back. Check the setting before calling.')
    if progress['stopped_because']:
        yield f'Stopped: {progress["stopped_because"]}'


def station_config():
    from hfmodem.core import config
    path = operator.station_file()
    return config.load(path) if path.is_file() else None


def voice_dials(plan, cfg):
    """Keep the choices shown when the plan was made, across saves and restarts."""
    from . import radev2_sound as voice
    for mode in ('radev2', 'pacev1'):
        steps = [s for s in plan['steps'] if s.get('signal') in (mode, 'hear-' + mode)]
        if steps:
            watts = sounding.stated_power(cfg, plan['limits']['power_w'])
            with voice.viewer(cfg, mode) as client:
                for step in steps:
                    step[mode] = voice.choose(client, step['band_m'], cfg, watts, step['signal'] == mode, mode)


def sends_of(plan, cfg):
    """What the soundings still waiting would send, band by band."""
    bands = defaultdict(list)
    choices = defaultdict(dict)
    for step in plan['steps']:
        if step['do'] == 'sound' and step['state'] == 'waiting':
            bands[step['signal']].append(step['band_m'])
            mode = step['signal'].removeprefix('hear-')
            if mode in ('radev2', 'pacev1') and mode in step:
                choices[step['signal']][step['band_m']] = step[mode]
    return [row for signal, listed in bands.items()
            for row in sounding.preview(signal, listed, plan['limits']['power_w'], cfg,
                                        **({'choices': choices[signal]} if signal in choices else {}))]


def spell_sends(rows):
    for row in rows:
        where = f'  {row["signal"]} on {row["band_m"]} m: '
        if row['why_not']:
            yield where + f'not sent: {row["why_not"]}'
        elif 'dial_reason' in row and 'times' not in row:
            yield where + f'{row["dial_reason"]}. Listens on USB and sends nothing'
        elif 'times' not in row:
            yield where + f'listens on dial {row["dial_hz"] / 1e6:.4f} MHz and sends nothing'
        else:
            yield (where + f'sends "{row["text"]}" {row["times"]} time(s), {row["seconds"]:.0f} s each, between '
                   f'{row["low_hz"] / 1e6:.4f} and {row["high_hz"] / 1e6:.4f} MHz'
                   + (f', dial {row["dial_hz"] / 1e6:.4f} MHz USB' if row['signal'] == 'ohfd' else '')
                   + (f', USB dial {row["dial_reason"]}' if 'dial_reason' in row else '')
                   + (f', at {spell_power(row["power_w"])}' if row['power_w'] else ''))


def given_words(rest):
    """The words left for the modes: everything before the first --with, then each mode's own."""
    import console
    shared, named = console.sections(rest)
    return {name: shared + own for name, own in named if name != 'rpr' or '--with' in rest}


def run(argv):
    args, rest = parser().parse_known_args(argv)
    if args.action != 'new':
        if rest:
            raise ValueError(f'Unknown words: {" ".join(rest)}')
        plan = load(args.plan)
        if args.action == 'show':
            print('\n'.join(spell(plan)))
            return 0
        from . import executor
        if args.rf_gain is not None:
            plan['rf_gain'] = args.rf_gain
        if args.pskreporter is not None:
            plan['report'] = args.pskreporter
        if args.wsprnet is not None:
            plan['wsprnet'] = args.wsprnet
        return executor.run(plan, args.plan, as_written=args.as_written)
    now = datetime.now(timezone.utc)
    cfg = station_config()
    skipped = []
    calls = outcomes.read(skipped=skipped)
    plan = build(args.goal, args.band, given_words(rest), minutes=args.minutes, power_w=args.power,
                 tries=args.tries, limit=args.limit, sound=args.sound, reoffers=args.reoffers,
                 rf_gain=rfgain.enabled(cfg, args.rf_gain),
                 report=sounding.reporting(cfg) if args.pskreporter is None else args.pskreporter,
                 now=now, calls=calls, reports=recent_reports(now))
    plan['wsprnet'] = wsprnet.wanted(cfg, args.wsprnet)
    if skipped:
        plan['notes'].append(f'{len(skipped)} past call(s) could not be read and were left out.')
    path = args.out or operator.data_root() / 'plans' / f'{now:%Y%m%dT%H%M%SZ}-{args.goal}.json'
    if cfg is not None:
        voice_dials(plan, cfg)
    save(plan, path)
    print('\n'.join(spell(plan)))
    if cfg is not None:
        print('\n'.join(spell_sends(sends_of(plan, cfg))))
    print(f'Plan: {path}')
    if not plan['steps']:
        print('There is nothing to call within these limits.')
        return 1
    if args.go:
        from . import executor
        return executor.run(plan, path)
    print(f'Nothing was transmitted. To start it: console plan run {path}')
    return 0


def mail_channels(room, rows, cfg, now):
    """Score the saved channels once. Each copy supplies its own visit counts."""
    from hfmodem.bateleur.ale.gateway import destination
    from hfmodem.bateleur.ale.history import History
    from hfmodem.contact.mailgate import Book
    from hfmodem.mailroom.route import Step
    from . import directory, gateways, mailgate

    known = evidence(outcomes.read(), reports=recent_reports(now))
    wanted = {r['target_name'].upper() for r in rows if r['target_net'] in ('wl', 'rp', 'chat')}
    named = set()
    if cfg and (ale := cfg.protocols.get('ale')):
        named.update(ale.options.get('gateways', ()))
    if any(r['target_net'] == 'rp' for r in rows):
        wanted.update(room.waiting_calls())
    book = Book(operator.data_root(), room.mycall, clock=now.timestamp)
    heard = {}
    if book.path and book.path.exists():
        for item in History(book.path, now.timestamp).recent():
            heard.setdefault((item.via, item.dial), item.quality)
    channels = {}

    def add(kind, system, call, dial, mode, width, *, peer_id='', reason='', needs='', hours=''):
        band = gateways.band_for(dial + gateways.DIAL_OFFSET_HZ)
        if not band or call == room.mycall:
            return
        if not cfg or not room.mycall:
            needs = 'Set up the station file and callsign.'
        elif not cfg.station.transmit:
            needs = 'Station transmit is disabled. Check transmit under [station] in the station file.'
        if hours and not roster.hours_open(hours, now.hour)[0]:
            needs = f'Outside listed hours {hours} UTC.'
        quality = heard.get((gateways.base(call), dial))
        if quality is not None:
            reason += f' ALE quality {quality}/100.'
        step = Step(kind, call, dial, mode, system, now, reason=reason, needs=needs, peer_id=peer_id, width=width)
        key = kind, system, call, mode, dial, width
        if key not in channels or channels[key]['route'].needs:
            channels[key] = dict(do='call', call=call, mode=mode, band_m=band, hours=hours, route=step)

    def fixed(system, call, dial, pairs, reason, *, hours='', needs='', gateway=False):
        kind = 'gateway' if gateway else 'direct'
        try:
            visit = mailgate.fixed_plan(operator.station_file(), system, call, dial, pairs, cfg=cfg)
        except (ValueError, OSError) as exc:
            mode, width = pairs[0].lower().split('/')
            add(kind, system, call, dial, mode, int(width), reason=reason, needs=needs or str(exc), hours=hours)
        else:
            move = visit.once
            add(kind, system, call, dial, move.mode, move.width, reason=reason, needs=needs, hours=hours)

    listed = set(named)
    for name in modes.KNOWN:
        mode = modes.resolve(name)
        permitted = roster.licensed(name, cfg)
        for p in roster.peers(mode):
            if p.get('inactive_since') or p.get('service_code') or p.get('kind') in ('chat', 'talked'):
                continue
            call, dial, width = p['call'].upper(), p['dial_hz'], p.get('bw_hz')
            hours = p.get('hours') or ''
            systems = gateways.systems(p)
            if 'rp' in systems:
                listed.add(call)
            for system in systems:
                add('gateway', system, call, dial, name, width, peer_id=p['id'], hours=hours,
                    needs='' if permitted(p) else 'Outside the station profile.')
            if call in wanted or call in named and 'rp' not in systems:
                pairs = [f'{name.upper()}/{width or 2500}']
                if call in wanted and (not systems or 'wl' in systems):
                    fixed('wl', call, dial, pairs, 'Listed station.', hours=hours)
                if call in wanted and (not systems or 'rp' in systems):
                    fixed('rp', call, dial, pairs, 'Requires a signed answer.', hours=hours)
                if call in named and 'rp' not in systems:
                    fixed('rp', call, dial, pairs, 'Named RadioPost gateway.', hours=hours, gateway=True)
    for item in book.recent():
        n = item.notice
        open_now = n.hours == '24' or any(int(s[:2]) <= now.minute < int(s[3:]) for s in n.hours.split(','))
        for service in n.services:
            call, system = destination(n.call, service), service[:2].lower()
            gateway = system == 'rp' and call in listed
            for dial in n.dials:
                fixed(system, call, dial, n.pairs, 'Heard an unsigned announcement.',
                      needs='' if open_now else f'Listens at minutes {n.hours} UTC.', gateway=gateway)
    for call in reversed(known.outcomes):
        if call.answered and call.call in wanted and call.mode in modes.KNOWN:
            dial = call.centre_hz - gateways.DIAL_OFFSET_HZ
            pairs = [f'{call.mode.upper()}/{w}' for w in operator.WIDTHS.get(call.mode, (2500,))]
            fixed('wl', call.call, dial, pairs, 'Answered before.')
            if call.call not in listed:
                fixed('rp', call.call, dial, pairs, 'Requires a signed answer.')
    if any(r['target_net'] == 'chat' for r in rows):
        for p in directory.stations(now=now):
            if p['kind'] in ('chat', 'talked') and p['call'] in wanted:
                needs = ' '.join(p['warnings'])
                if not directory.MODES[p['mode']].records().takes_mail:
                    needs = 'This CHAT mode cannot send VMail.'
                add('direct', 'chat', p['call'], p['dial_hz'], p['mode'], p['bw_hz'],
                    reason='CHAT station.', needs=needs)
    score({'steps': []}, channels.values(), known, now)
    return list(channels.values())


def mail_routes(room, rows, now):
    from dataclasses import replace
    from hfmodem.mailroom.route import plan
    from . import radiopost
    cfg = station_config()
    channels = mail_channels(room, rows, cfg, now) if any(r['form'] not in ('internet', 'lx') for r in rows) else []
    local = radiopost.office_routes(room, now) if any(r['form'] == 'rp' for r in rows) else []
    for row in rows:
        visits = dict(room._rows('SELECT station,count(*) FROM attempt WHERE copy=? GROUP BY station', row['copy_id']))
        ranked = []
        for item in sorted(channels, key=lambda c: turn(dict(c, visits=visits.get(c['call'], 0)))):
            step = item['route']
            why = item['why'] if not step.reason or item['why'] != 'on the current station list' else ''
            if tries := visits.get(step.station):
                why += f' ({tries} previous attempts)'
            ranked.append(replace(step, chance=item['chance'], reason=(step.reason + ' ' + why).strip()))
        yield row, plan(room, row, now=now, channels=local + ranked, held=cfg.held_mail.named if cfg else ())
