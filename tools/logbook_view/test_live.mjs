// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {Changed, Over, Paper, after, calls, headline, sendable, textBox} from './live.mjs';

const CALLSIGN = String.raw`\b(?:[A-Z]{1,2}|\d[A-Z]|[A-Z]\d)\d[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?\b`;
const rx = (text, second = 0, dim = false) => ({kind: 'rx', text, dim, utc: `2026-12-22T01:00:${String(second).padStart(2, '0')}+00:00`});

test('a text goes on past the last of its characters that is gone', () => {
  for (const [ids, gone, at] of [[[0, 1, 2], [], 0], [[0, 1, 2], [0], 1], [[0, 7, 1, 2], [0, 1], 3], [[7, 2], [0, 1], 0], [[], [0], 0]])
    assert.equal(after(ids, new Set(gone)), at, ids.join());
});

test('the box loses what has gone out of the version named, and keeps what was typed since', () => {
  const over = new Over('one', 'HELLO');
  over.edit('HELLO THERE');
  assert.deepEqual(over.say(5), {do: 'say', over: 'one', version: 1, text: 'HELLO THERE',
    ids: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], clock: 5, typed: 1, end: false});
  over.follow({version: 0, sent: 3, passed: []});
  assert.equal(over.text, 'LO THERE');
  over.edit('LOW THERE');
  over.follow({version: 1, sent: 6, passed: []});
  assert.deepEqual([over.say(6).version, over.say(6).text], [2, 'LOW THERE'], 'a version stays as it was made');
  assert.equal(over.text, 'THERE');
  over.follow({version: 0, sent: 5, passed: []});
  over.follow({version: 1, sent: 2, passed: []});
  assert.equal(over.text, 'THERE', 'an older answer changes nothing');
  const again = Over.from(JSON.parse(JSON.stringify(over)));
  again.follow({version: 2, sent: 9, passed: []});
  assert.equal(again.text, '', 'also on a page loaded again');
});

test('what was typed in front of letters that had gone out is named', () => {
  const over = new Over('one', 'HELLO');
  over.edit('HEXLLO');
  over.follow({version: 1, sent: 4, passed: [5]});
  over.edit('YLO');
  over.follow({version: 1, sent: 5, passed: [5]});
  assert.deepEqual([over.text, over.missed], ['O', 'XY']);
});

test('the cursor tells what was typed from an equal letter beside it', () => {
  const named = (before, text, cursor, sent) => {
    const over = new Over('one', before);
    over.edit(text, cursor);
    over.follow({version: 1, sent, passed: over.ids.slice(0, sent).filter(id => id >= before.length)});
    return over.missed;
  };
  assert.equal(named('NOW', 'N0T NOW', 4, 5), 'N0T ');
  assert.equal(named('AAB', 'AAAB', 1, 2), 'A');
  assert.equal(named('NOW', 'NOWN', 4, 3), '');
});

test('what was changed for one contact does not go into the next', () => {
  const changed = new Changed();
  changed.add('sent');
  assert.equal(changed.follow('a'), false);
  assert.ok(changed.has('sent') && !changed.follow('a') && changed.follow('b') && !changed.has('sent'));
  changed.add('sent');
  assert.ok(changed.follow() && !changed.size);
});

test('the browser corrects nothing in the text to send', t => {
  globalThis.document = {createElement: () => ({append() {}, setAttribute(name, value) { this[name] = value; }})};
  t.after(() => { delete globalThis.document; });
  const {spellcheck, autocapitalize, autocorrect} = textBox(4000);
  assert.deepEqual({spellcheck, autocapitalize, autocorrect}, {spellcheck: false, autocapitalize: 'off', autocorrect: 'off'});
});

test('what the mode has no code for is left out and named', () => {
  assert.deepEqual(sendable('Hé @home', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ \n'), {text: 'H HOME', left: ['É', '@']});
});

test('received text is cut at its call signs, and markup in it stays text', () => {
  assert.deepEqual(calls('CQ DE N1AAA N1AAA/P', CALLSIGN, 'N0TST'),
    [['CQ DE ', false], ['N1AAA', true], [' ', false], ['N1AAA/P', true]]);
  assert.deepEqual(calls('<IMG SRC=X ONERROR=ALERT(1)>N0TST', CALLSIGN, 'N0TST'), [['<IMG SRC=X ONERROR=ALERT(1)>N0TST', false]]);
});

test('text that comes in pieces is one line until it ends, pauses or the other station sends', () => {
  const p = new Paper();
  for (const r of [rx('CQ CQ DE N1'), rx('AAA K', 2), rx('\nQRZ', 3), {...rx('N1AAA DE N0TST', 5), kind: 'tx'}, rx('R R', 8), rx('TU', 40),
    {kind: 'ended', why: 'stopped by the operator', unsent: '73', utc: rx('', 41).utc}]) p.apply(r);
  assert.deepEqual(p.blocks.map(b => [b.type, b.text]), [['rx', 'CQ CQ DE N1AAA K'], ['rx', 'QRZ'], ['tx', 'N1AAA DE N0TST'],
    ['rx', 'R R'], ['rx', 'TU'], ['note', 'The over ended: stopped by the operator. Not sent: 73']]);
  p.apply(rx('DE N2BBB', 42));
  assert.deepEqual(p.latest(CALLSIGN, 'N0TST'), ['N2BBB', 'N1AAA']);
});

test('the state bar says who sends and what is not certain', () => {
  const state = {state: 'rx', dial_hz: 14_080_000, centre_hz: 2210, shift: 170, warnings: [], recording: '', identified: 30};
  assert.deepEqual(headline(state, null, false), ['Receiving', ['mark 14082.295 kHz', 'dial 14080.000 kHz', 'identified 30 s ago']]);
  assert.equal(headline({...state, state: 'tx', over: {seconds: 4}}, null, false)[0], 'Sending, from another page');
  assert.equal(headline({...state, unconfirmed: true}, null, false)[0], 'TRANSMITTER NOT CONFIRMED OFF');
  assert.deepEqual(headline(state, {}, true), ['The station console does not answer', ['the over ends by itself']]);
});

test('the open CW over distinguishes listening from sending', () => {
  const state = {mode: 'cw', state: 'tx', dial_hz: 7054300, mark_hz: 7055000, warnings: [],
    settings: {wpm: 20, tone: 700}, read_wpm: 18, drive: .5, squelch: .8, over: {seconds: 3}};
  const [sending, facts] = headline(state, true, false);
  assert.equal(sending, 'Sending');
  assert.equal(headline({...state, paused: true}, true, false)[0], 'Listening with over open');
  assert.match(facts.join(' '), /signal 7055(\.000)? kHz dial 7054.300 kHz 20 WPM at 700 Hz reading 18 WPM/);
});
