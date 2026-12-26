# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The page's own script against a real session on a simulated clock."""
import heapq
import json
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from hfmodem.lanner import page
from hfmodem.tests.lanner.test_qso import bench as bench, run

NODE = shutil.which('node')
PAGE = '''
import {createInterface} from 'node:readline';
const {Over} = await import(process.argv[1]);
let over = null;
const acts = {start: ({text}) => { over = new Over('overnumber1', text); }, edit: ({text, cursor}) => over.edit(text, cursor),
  follow: ({seen}) => over.follow(seen), say: ({clock, end}) => { over.ending = end; return over.say(clock); },
};
for await (const line of createInterface({input: process.stdin})) {
  const asked = JSON.parse(line), answer = acts[asked.act](asked) ?? null;
  over = Over.from(JSON.parse(JSON.stringify(over)));
  console.log(JSON.stringify({answer, box: over.text, missed: over.missed}));
}
'''
STEP_S = .12


@pytest.fixture(scope='module')
def script():
    if NODE is None:
        pytest.skip('node is not installed')
    process = subprocess.Popen([NODE, '--input-type=module', '-e', PAGE, Path(__file__).with_name('live.mjs').as_uri()],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(act, **said):
        process.stdin.write(json.dumps(dict(said, act=act)) + '\n')
        process.stdin.flush()
        return json.loads(process.stdout.readline())
    yield ask
    process.stdin.close()
    process.wait(10)


def an_over(bench, script, monkeypatch, ending, moment, stop):
    """HELLO, its end, and more typed `moment` steps into that. What was sent, and the box afterwards."""
    monkeypatch.setattr(page, 'HOLD_S', 1000)
    monkeypatch.setattr(page, 'IDLE_S', .3)
    loop, keyer, session, _ = bench(12)
    if ending == 'recent id':
        session.id_at = 0
    served = page.Page(session)
    served.answer(dict(do='start', over='overnumber1', text='HELLO', stops=0, clock=loop.t))
    script('start', text='HELLO')
    boxes, typed, closing = [], 'HELLO', None

    def say(end=False):
        try:
            served.answer(script('say', clock=loop.t, end=end)['answer'])
        except page.Refused:
            pass
    for n in range(90):
        run(loop, session, STEP_S)
        served.tick()
        if served.over is None:
            break
        state = served.state()
        boxes.append((state['state'], script('follow', seen=state['over'])['box']))
        if ending == 'end over' and n == 2:
            say(end=True)
        if closing is None and session.state == 'turnover':
            closing = n
        if closing is not None and n == closing + moment:
            typed += ' THERE'
            script('edit', text=boxes[-1][1] + ' THERE')
        if closing is not None and n == closing + moment + 1 and stop:
            served.stop()
        if n % 3 == 0:
            say(end=ending == 'end over' and n > 2)
    assert served.over is None and not keyer.up
    left = script('follow', seen=served.records[-1])['box']
    return typed, shown_letters(served), left, boxes


def shown_letters(served):
    return ''.join(r['text'] for r in served.records if r['kind'] == 'tx')


@pytest.mark.parametrize('stop', [False, True])
@pytest.mark.parametrize('ending', ['no id', 'recent id', 'end over'])
@pytest.mark.parametrize('moment', range(0, 18, 1))
def test_text_typed_as_an_over_ends_is_sent_or_in_the_box_once(bench, script, monkeypatch, ending, moment, stop):
    typed, sent, left, _ = an_over(bench, script, monkeypatch, ending, moment, stop)
    assert 'HELLO\n'.startswith(sent), (sent, left)
    assert sent.removesuffix('\n') + left == typed, (sent, left)


def test_the_box_empties_as_the_letters_go_out_after_end_over(bench, script, monkeypatch):
    boxes = [box for state, box in an_over(bench, script, monkeypatch, 'end over', 99, False)[3] if state == 'turnover']
    lengths = [len(box) for box in boxes]
    assert lengths == sorted(lengths, reverse=True) and lengths[-1] == 0 and len(set(lengths)) > 2


LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
LATE_S = .4


@pytest.mark.parametrize('ending', ['stop', 'end over', 'countdown', 'no id'])
@pytest.mark.parametrize('seed', range(40))
def test_every_letter_is_on_the_air_or_in_the_box_whatever_the_network_does(bench, script, monkeypatch, ending, seed):
    """Edits anywhere in the box, each letter used once, with messages late, lost, repeated and out of order."""
    chance = random.Random(f'{ending} {seed}')
    monkeypatch.setattr(page, 'HOLD_S', 1000)
    monkeypatch.setattr(page, 'IDLE_S', .5)
    loop, keyer, session, _ = bench(60)
    if ending != 'no id':
        session.id_at = 0
    served = page.Page(session)
    spare = list(LETTERS)
    chance.shuffle(spare)
    take = lambda most: ''.join(spare.pop() for _ in range(min(most, len(spare))))
    text = take(8)
    # Where each letter belongs, the letters in the box behind it when it was typed, and those taken out again.
    order, behind, removed = list(text), {}, set()
    box, on_the_way, count, ended = text, [], 0, None
    last_edit, over_at = loop.t + chance.uniform(1, 4), loop.t + chance.uniform(.5, 5)

    def post(what, content):
        nonlocal count
        for _ in range(chance.choice((0, 1, 1, 1, 2))):
            count += 1
            heapq.heappush(on_the_way, (loop.t + chance.uniform(0, LATE_S), count, what, content))

    def edit():
        nonlocal box
        first = chance.choice((len(box), chance.randint(0, len(box))))
        last = min(len(box), first + chance.choice((0, 0, 0, 1, 2)))
        fresh = take(chance.choice((0, 1, 1, 2)))
        removed.update(box[first:last])
        at = order.index(box[first - 1]) + 1 if first else order.index(box[0]) if box else len(order)
        order[at:at] = fresh
        behind.update((letter, set(box[last:])) for letter in fresh)
        box = script('edit', text=box[:first] + fresh + box[last:], cursor=first + len(fresh))['box']

    served.answer(dict(do='start', over='overnumber1', text=text, stops=0, clock=loop.t))
    script('start', text=text)
    pressed = False
    for n in range(2000):
        run(loop, session, .04)
        served.tick()
        if served.over is None:
            ended = ended or loop.t
            if loop.t > ended + LATE_S:
                break
        elif n % 3 == 0:
            post('state', served.state()['over'])
        if loop.t < last_edit or ended or session.state == 'turnover':
            if chance.random() < .3:
                edit()
                post('say', script('say', clock=loop.t, end=pressed and ending == 'end over')['answer'])
        if ending in ('stop', 'end over') and not pressed and loop.t > over_at:
            pressed = True
            if ending == 'stop':
                served.stop()
        if n % 6 == 0:
            post('say', script('say', clock=loop.t, end=pressed and ending == 'end over')['answer'])
        while on_the_way and on_the_way[0][0] <= loop.t:
            _, _, what, content = heapq.heappop(on_the_way)
            if what == 'state':
                box = script('follow', seen=content)['box']
            else:
                try:
                    served.answer(dict(content))
                except page.Refused as error:
                    assert str(error) == 'that over has ended'
    assert served.over is None and not keyer.up
    last = script('follow', seen=served.records[-1])
    box, missed = last['box'], last['missed']
    assert [on for on, _ in keyer.events if on] == [True]

    sent = shown_letters(served).removesuffix('\n')
    assert '\n' not in sent
    assert len(set(sent + box)) == len(sent + box), (sent, box)
    assert not removed & set(box)
    kept = [letter for letter in sent + box if letter not in removed]
    assert kept == [letter for letter in order if letter in kept], (sent, box)
    assert sorted(missed) == sorted(set(order) - set(sent + box) - removed), 'the page names what is not sent'
    for letter in missed:
        assert behind[letter] & set(sent), f'{letter} is gone, and nothing behind it was sent'


def test_repeated_letters_typed_fast_are_sent_or_kept(bench, script, monkeypatch):
    monkeypatch.setattr(page, 'HOLD_S', 1000)
    loop, _, session, _ = bench(30)
    served = page.Page(session)
    served.answer(dict(do='start', over='overnumber1', text='EE', stops=0, clock=loop.t))
    script('start', text='EE')
    typed, late = 'EE', []
    for n in range(40):
        run(loop, session, .08)
        served.tick()
        box = script('follow', seen=served.state()['over'])['box']
        typed += 'E'
        script('edit', text=box + 'E')
        late.append(script('say', clock=loop.t, end=False)['answer'])
        if len(late) > 3:
            served.answer(late.pop(0))
    served.stop()
    served.tick()
    assert shown_letters(served) + script('follow', seen=served.records[-1])['box'] == typed
