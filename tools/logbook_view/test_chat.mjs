// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {Outbox, Sender, Talk, airLine, headline, latestHeard} from './chat.mjs';

const talk = (...records) => { const t = new Talk(); records.forEach(r => t.apply(r)); return t; };
const chat = {kind: 'chat', session: 'one', mycall: 'N0TST'};
const linked = {kind: 'link', event: 'connected', peer: 'N1TEST', mode: 'pactor'};
const shown = t => t.entries.map(e => [e.type, e.text, e.fate].filter(Boolean));

test('text from the browser and from the terminal is followed to its delivery', () => {
  const t = talk(chat, linked, {kind: 'taken', id: 'a', line: 'hello'}, {kind: 'tx', n: 1, text: 'hello\r\n'},
    {kind: 'typed', line: 'more'}, {kind: 'tx', n: 2, text: 'more'}, {kind: 'delivered', through: 1});
  assert.deepEqual(shown(t), [['me', 'hello', 'delivered'], ['me', 'more', 'sent']]);
  t.apply({kind: 'unconfirmed', through: 2});
  assert.equal(t.entries[1].fate, 'unconfirmed');
  t.apply({kind: 'taken', id: 'a', line: 'hello'});
  assert.equal(t.entries.length, 2);
});

test('tags the programs exchange are not messages, and automatic text is', () => {
  assert.deepEqual(shown(talk(chat, {kind: 'tx', n: 1, text: '<Q>'}, {kind: 'tx', n: 2, text: '<QSYF>000007104250</QSYF> <S:M>'},
    {kind: 'tx', n: 3, text: 'Away until noon'})), [['me', 'Away until noon', 'sent']]);
});

test('lines are read as the terminal shows them', () => {
  assert.deepEqual(shown(talk(chat, linked, {kind: 'line', text: 'N1TEST: hi there'},
    {kind: 'line', text: 'Operation: link established'}, {kind: 'line', text: 'error: no'},
    {kind: 'taken', id: 'b', line: '/status'})),
  [['them', 'N1TEST: hi there'], ['notice', 'Operation: link established'], ['error', 'error: no'], ['command', '/status']]);
});

test('the status line counts its seconds between one update and the next', () => {
  const status = {text: ['N1TEST on 7104.250', 'our turn'], air: 'quiet', heard_at: 100, heard_db: 24, heard_unread: '',
    until: 130, until_what: 'giving up in', behind: null};
  const t = talk(chat, linked, {kind: 'air', status});
  assert.equal(airLine(t.air, 104), 'N1TEST on 7104.250 | our turn | quiet | last heard 4 s ago +24 dB');
  const sending = {text: ['N1TEST', '120 of 500 bytes confirmed, 24%'], air: 'transmitting', transmission: [100, 24.6]};
  assert.equal(airLine(sending, 106), 'N1TEST | transmitting 6 of 24.6 s | 120 of 500 bytes confirmed, 24%');
  assert.match(airLine(sending, 113), /13 of 24.6 s/);
  assert.equal(airLine(t.air, 120), 'N1TEST on 7104.250 | our turn | quiet | nothing heard for 20 s | giving up in 10 s');
  assert.equal(airLine({...status, heard_unread: 'answer not read', behind: 7}, 104),
    'N1TEST on 7104.250 | our turn | quiet | last heard 4 s ago +24 dB, answer not read | 7 s behind');
  assert.equal(t.entries.length, 0);
  t.apply({kind: 'gone'});
  assert.equal(airLine(t.air, 104), '');
});

test('a turn of Battleship is one line', () => {
  const t = talk(chat, linked, {kind: 'taken', id: 'a', line: '/battleship b5'}, {kind: 'line', text: 'You b5: hit.'},
    {kind: 'line', text: 'N1TEST f9: miss. Your turn.'}, {kind: 'line', text: 'N1TEST f10: hit. Your turn.'},
    {kind: 'taken', id: 'b', line: '/battleship place random'}, {kind: 'line', text: '    your fleet             your shots\n    a b'},
    {kind: 'line', text: 'c1 goes out with your next answer'}, {kind: 'line', text: 'You a1: sunk, a ship of 5.'});
  assert.deepEqual(t.entries.map(e => e.text), ['You b5: hit. N1TEST f9: miss. Your turn.', 'N1TEST f10: hit. Your turn.', 'You a1: sunk, a ship of 5.']);
});

test('the chat says which contact this is and how often it was stopped', () => {
  const t = talk({...chat, contact: 3, stops: 1}, {...linked, contact: 4}, {kind: 'stopped', stops: 2});
  assert.deepEqual([t.peer, t.contact, t.stops], ['N1TEST', 4, 2]);
});

test('a second chat numbers its text from one again', () => {
  const t = talk(chat, {kind: 'taken', id: 'a', line: 'old'}, {kind: 'tx', n: 1, text: 'old'}, {kind: 'gone'},
    {...chat, session: 'two'}, {kind: 'taken', id: 'b', line: 'new'}, {kind: 'tx', n: 1, text: 'new'}, {kind: 'delivered', through: 1});
  assert.deepEqual(t.entries.filter(e => e.type === 'me').map(e => e.fate), ['unconfirmed', 'delivered']);
});

const memory = () => { const kept = new Map(); return {getItem: k => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v)}; };
const now = {session: 'one', peer: null, contact: 0, stops: 0};
const line = (id, text = id, at = {}) => ({id, line: text, ...now, ...at});
/** A page's sender, with every request held until the test answers it. */
const page = (store = memory()) => {
  const p = {sent: [], told: [], back: [], waiting: [], outbox: new Outbox(store)};
  p.sender = new Sender(p.outbox, item => { p.sent.push(item.line); return new Promise((ok, no) => p.waiting.push({ok, no})); },
    {tell: text => p.told.push(text), unsent: item => p.back.push(item.line)});
  p.halt = () => { p.sent.push('/stop'); return new Promise((ok, no) => p.waiting.push({ok, no})); };
  p.sender.now(now);
  p.answer = async (how = 'ok', value) => { p.waiting.shift()[how](value); await new Promise(setImmediate); };
  p.sender.again(p.outbox.commands());
  return p;
};

test('pasted lines go one at a time and in order, and /stop goes ahead of them', async () => {
  const p = page();
  for (const id of ['a', 'b', 'c', 'd']) p.sender.add(line(id));
  assert.deepEqual(p.sent, ['a']);
  await p.answer();
  assert.deepEqual(p.sent, ['a', 'b']);
  p.sender.stop(p.halt);
  assert.deepEqual(p.sent, ['a', 'b', '/stop']);
  assert.deepEqual(p.back, ['c', 'd']);
  await p.answer();
  assert.deepEqual(p.sent, ['a', 'b', '/stop']);
});

test('a line written after /stop waits for it and is not taken for an older one', async () => {
  const p = page();
  p.sender.add(line('c', '/cq'));
  p.sender.stop(p.halt);
  p.sender.add({id: 'x', line: 'after', ...p.sender.to});
  assert.deepEqual([p.sent, p.sender.to.stops], [['/cq', '/stop'], 1]);
  await p.answer();
  await p.answer('ok', {state: 'done'});
  assert.deepEqual(p.sent, ['/cq', '/stop', 'after']);
  p.sender.now({...now, stops: 1});
  assert.equal(p.sender.to.stops, 1);
});

test('a STOP says at once that it is on its way, and then how it ended', async () => {
  for (const [how, value, said] of [['ok', {state: 'done', detail: ''}, 'Stopped'], ['ok', {state: 'done', detail: 'the chat took it'}, 'Stopped: the chat took it'],
    ['ok', {state: 'failed', detail: 'console mail (pid 7) has the radio'}, 'STOP not confirmed: console mail (pid 7) has the radio'],
    ['no', new Error('network'), 'STOP not confirmed: the station console did not answer (network). Stop the radio by hand.']]) {
    const p = page();
    p.sender.stop(p.halt);
    assert.deepEqual(p.told, ['Stopping…']);
    await p.answer(how, value);
    assert.deepEqual(p.told, ['Stopping…', said]);
  }
});

test('text that was not sent stays with the contact it was written in', () => {
  for (const change of [{peer: 'N2TEST'}, {contact: 2}, {stops: 1}, {session: 'two'}]) {
    const store = memory(), at = {...now, peer: 'N1TEST', contact: 1};
    new Outbox(store).add(line('a', 'hello', at));
    const p = page(store);
    p.sender.now({...at, ...change});
    p.sender.run();
    assert.deepEqual([p.sent, p.outbox.items.length], [[], 1]);
    p.sender.now(at);
    p.sender.run();
    assert.deepEqual(p.sent, ['hello']);
  }
});

test('only so many lines go ahead of the chat', async () => {
  const p = page();
  for (let n = 0; n < 40; n++) p.sender.add(line(String(n)));
  for (let n = 0; n < 32; n++) await p.answer();
  assert.equal(p.sent.length, 32);
  p.sender.answered('0'); p.sender.run();
  assert.deepEqual(p.sent.slice(32), ['32']);
});

test('text is repeated after a lost connection, in order, and a command never is', async t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const store = memory(), p = page(store);
  for (const [id, text] of [['a'], ['b'], ['c', '/cq'], ['d', '/beacon now']]) p.sender.add(line(id, text));
  await p.answer('no', new Error('network'));
  assert.deepEqual(p.sent, ['a']);
  p.sender.add(line('e', '/cq'));
  assert.match(p.told.at(-1), /^Not sent: \/cq/);
  assert.deepEqual(p.told.slice(0, 2).map(t => t.split(',')[0]), ['No answer to /cq', 'No answer to /beacon now']);
  p.outbox.add(line('f', '/bye'));
  const later = page(store);
  assert.deepEqual(later.told.map(t => t.split(',')[0]), ['No answer to /bye']);
  for (let n = 0; n < 4 && later.waiting.length; n++) await later.answer();
  assert.deepEqual(later.sent, ['a', 'b']);
});

test('a command whose request failed is dropped with a notice', async t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const p = page();
  p.sender.add(line('c', '/cq'));
  await p.answer('no', new Error('no chat is running'));
  assert.match(p.told[0], /^No answer to \/cq, and it is not repeated/);
  t.mock.timers.tick(3000);
  assert.deepEqual([p.sent, p.outbox.items], [['/cq'], []]);
});

test('the state bar names the contact, its mode and speed', () => {
  const t = talk(chat, {kind: 'state', linked: true, peer: 'N1TEST', mode: 'pactor', speed: 'P3', dial_hz: 14117500, band: 20,
    snr: null, pending: true, modes: ['vara', 'pactor', 'ardop']});
  assert.deepEqual(headline(t, true), ['Connected to N1TEST', ['PACTOR', 'P3', '14117.500 kHz', '20 m', 'text waiting']]);
  assert.match(headline(t, false)[0], /^Reconnecting/);
  t.apply({kind: 'gone'});
  assert.equal(headline(t, true)[0], 'No chat is running');
});

test('the heard list has one row for each station and mode, the latest first', () => {
  const rows = latestHeard([{n: 1, call: 'A', mode: 'vara'}, {n: 2, call: 'B', mode: 'vara'}, {n: 3, call: 'A', mode: 'vara'}]);
  assert.deepEqual(rows.map(r => r.n), [3, 2]);
});
