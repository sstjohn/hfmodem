// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
process.env.TZ = 'UTC';
import assert from 'node:assert/strict';
import test from 'node:test';
import {recipients, related, fate, local, matching, size, spellContact, Unsaved, Writing} from './mail.mjs';
import {standing, watch} from './run.mjs';

const answers = (...queue) => {
  const sent = [];
  const send = async (path, body) => {
    sent.push(structuredClone(body));
    const next = queue.shift();
    if (next instanceof Error) throw next;
    return {id: 'DRAFT0000001', rev: body.rev + 1, files: body.files.map(f => ({key: f.key ?? f.name ?? f, name: f.name ?? 'kept', size: 1})), ...next};
  };
  return {sent, send};
};
const error = (message, status) => Object.assign(new Error(message), {status});

test('what became of a message is said in words', () => {
  const last = {call: 'N1GATE', at: '2026-12-22T10:11:12+00:00'};
  assert.equal(fate(null), 'Waiting to be sent');
  assert.equal(fate({...last, fate: 'unconfirmed'}), 'May have arrived at N1GATE on 2026-12-22 10:11');
  assert.match(fate({...last, fate: 'unknown'}), /^May have been sent to N1GATE on/);
  assert.match(fate({...last, fate: 'held'}), /^Already held by/);
  assert.match(fate({...last, fate: 'refused'}), /^Not taken by/);
  process.env.TZ = 'America/Chicago';
  assert.equal(local('2026/12/22 04:12'), '2026-12-21 22:12');
  assert.equal(local('no date'), 'no date');
  process.env.TZ = 'UTC';
  assert.equal(size(999), '999 bytes');
  assert.equal(size(1234), '1.2 kB');
});

test('a contact is one word and what it means', () => {
  assert.equal(spellContact('open', {open: 'Anyone listening can read both sides.'}), 'Open. Anyone listening can read both sides.');
});

test('a search finds every word in any order', () => {
  const rows = [{sender: 'N1TEST', subject: 'Net on Tuesday'}, {sender: 'friend@example.net', subject: 'Tuesday'}];
  assert.deepEqual(matching(rows, 'tuesday n1'), [rows[0]]);
  assert.equal(matching(rows, ' ').length, 2);
});

test('older drafts keep a saved system but leave a blank choice open', () => {
  assert.equal(new Writing({system: 'wl'}).fields.explicit, true);
  assert.equal(new Writing({system: '', explicit: true}).fields.explicit, false);
});

test('typing during a save is saved after it, on the revision that save made', async () => {
  const {sent, send} = answers({}, {});
  const w = new Writing(null, send);
  w.set('body', 'one');
  const first = w.save();
  await null; await null;
  w.set('body', 'one two');
  const second = w.save();
  assert.deepEqual([await first, await second], [true, true]);
  assert.deepEqual(sent.map(s => [s.id, s.rev, s.body]), [[w.id, 0, 'one'], [w.id, 1, 'one two']]);
  assert.equal(w.changed, false);
});

test('a file travels once, and then by its key', async () => {
  const {sent, send} = answers();
  const w = new Writing({id: 'DRAFT0000001', rev: 3, files: [{key: 'a', name: 'a', size: 1}, {key: 'b', name: 'b', size: 1}]}, send);
  w.detach(w.files[0]);
  w.attach('c', 'Yw==', 1);
  await w.save();
  w.set('subject', 'x');
  await w.save();
  assert.deepEqual(sent.map(s => s.files), [['b', {name: 'c', data: 'Yw=='}], ['b', 'c']]);
});

test('an unanswered save is kept and tried again; a changed draft is not overwritten', async () => {
  const {sent, send} = answers(error('no answer'), {}, error('changed on another page', 409), {});
  const w = new Writing(null, send);
  w.set('body', 'mine');
  assert.equal(await w.save(), false);
  assert.ok(w.changed && !w.stale);
  assert.equal(await w.save(), true);
  w.set('body', 'mine still');
  assert.equal(await w.save(), false);
  assert.equal(await w.save(), false);
  assert.ok(w.stale);
  assert.equal(sent.length, 3);
  assert.deepEqual(w.fork(), []);
  assert.equal(await w.save(), true);
  assert.deepEqual([sent[3].id, sent[3].rev, sent[3].body], [w.id, 0, 'mine still']);
});

test('a file attached while a save runs goes with the next one', async () => {
  const {sent, send} = answers();
  const w = new Writing(null, send);
  w.set('body', 'x');
  const saving = w.save();
  await null; await null;
  w.attach('map', 'YQ==', 1);
  assert.equal(await saving, true);
  assert.equal(await w.save(), true);
  assert.deepEqual(sent.map(s => s.files.length), [0, 1]);
  assert.deepEqual(w.files.map(f => [f.key, f.data]), [['map', undefined]]);
});

test('a draft that was closed while the station was away is saved when it is back', async () => {
  const {sent, send} = answers(error('no answer'), error('no answer'), {});
  const said = [];
  const unsaved = new Unsaved((w, ok) => said.push(ok), 5);
  const w = new Writing(null, send);
  w.set('body', 'typed during a restart');
  unsaved.soon(w, 0);
  assert.ok(unsaved.has(w));
  while (unsaved.size) await new Promise(next => setTimeout(next, 5));
  assert.deepEqual(said, [false, false, true]);
  assert.equal(sent[2].body, 'typed during a restart');
  w.set('body', 'more');
  unsaved.soon(w, 5);
  unsaved.drop(w);
  unsaved.soon(w, 0);
  await new Promise(next => setTimeout(next, 20));
  assert.equal(sent.length, 3);
});

test('a page takes only the lines it has not had, and a new run from its start', () => {
  watch.take({id: 'a', first: 0, seq: 2, lines: ['1', '2'], ended: null});
  watch.take({id: 'a', first: 2, seq: 3, lines: ['3'], ended: null});
  watch.take({id: 'a', first: 1, seq: 4, lines: ['2', '3', '4'], ended: null});
  assert.deepEqual(watch.lines, ['1', '2', '3', '4']);
  assert.equal(standing({...watch.run, stopping: true}), 'stopping');
  watch.take({id: 'b', first: 0, seq: 1, lines: ['x'], ended: 5, code: 130});
  assert.deepEqual(watch.lines, ['x']);
  assert.equal(standing(watch.run), 'stopped');
});

test('old drafts retain an explicit network but domains never select a service', () => {
  const read = (to, system, explicit = false) => recipients({to, system, explicit, cc: ''})[0].net;
  assert.equal(read('N1CALL', 'wl'), '');
  assert.equal(read('N1CALL', 'wl', true), 'wl');
  for (const host of ['winlink.org', 'radiopost.org', 'club.example', 'example.net'])
    assert.equal(read('a@' + host, 'rp', true), 'email');
  assert.equal(read('', ''), '');
  const rows = [{system: 'rp', subject: 'Walk'}, {system: 'wl', subject: 'Walk'}];
  assert.deepEqual(matching(rows, 'RadioPost Walk'), [rows[0]]);
  assert.deepEqual(matching(rows, 'winlink'), [rows[1]]);
});

test('Internet threads join personal copies across the inbox and outbox', () => {
  const sent = {copy: 1, thread: 1, personal: true, form: 'internet'};
  const reply = {...sent, copy: 2};
  const box = {inbox: [reply, {...reply, copy: 3, thread: 3}], queue: [sent, {...sent, copy: 4, personal: false}]};
  assert.deepEqual(related(box, reply), [sent]);
  assert.deepEqual(related(box, sent), [reply]);
  assert.deepEqual(matching(box.inbox, 'internet'), box.inbox);
});
