// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';
import test from 'node:test';
import {moves, numbered, order, side, square, standing} from './chess.mjs';
import {choices} from './games.mjs';

test('the board reads from the side that sits below', () => {
  assert.deepEqual(order(false).slice(0, 2).map(square), ['a8', 'b8']);
  assert.equal(square(order(false)[63]), 'h1');
  assert.deepEqual([square(order(true)[0]), square(order(true)[63])], ['h1', 'a8']);
  assert.deepEqual(['P', 'k', '.'].map(side), ['w', 'b', null]);
});

test('a square offers where its piece may go, and each promotion', () => {
  const found = moves({a7a8q: 'a8=Q', a7a8n: 'a8=N', a7b8q: 'axb8=Q', h1h2: 'Kh2'}, 'a7');
  assert.deepEqual([...found], [['a8', ['a7a8q', 'a7a8n']], ['b8', ['a7b8q']]]);
});

test('moves are numbered in pairs, also when Black starts', () => {
  assert.deepEqual(numbered({moves: ['e4', 'e5', 'Nf3'], start: 'w', number: 1}), [[1, 'e4', 'e5'], [2, 'Nf3', undefined]]);
  assert.deepEqual(numbered({moves: ['Kd7', 'Ke2'], start: 'b', number: 9}), [[9, null, 'Kd7'], [10, 'Ke2', undefined]]);
});

test('the standing says whose move it is and what to do next', () => {
  const game = {turn: 'w', check: false, result: '*', station: null, moves: ['e4']};
  const station = {call: 'N0CALL', side: 'black', status: 'playing', question: '', unread: ''};
  const at = (more, peer = 'N0CALL') => standing({...game, station: {...station, ...more}}, peer);
  assert.deepEqual(standing(game), ['White to move', 'On this station']);
  assert.deepEqual(at({}), ["Waiting for N0CALL's move", '']);
  assert.deepEqual(standing({...game, turn: 'b', check: true, station}, 'N0CALL'), ['Your move, in check', '']);
  assert.deepEqual(at({side: 'white'}, null), ['Your move', 'Connect to N0CALL to play on.']);
  assert.deepEqual(standing({...game, turn: 'b', station}, 'N0CALL', true), ['Your move', 'It also tells them where the board stands.']);
  assert.deepEqual(at({question: 'They differ'}), ['Compare the boards', 'They differ']);
  assert.deepEqual(at({unread: '52-36'}), ['N0CALL sent 52-36', 'Play it on the board to go on.']);
  assert.equal(at({status: 'invited'})[0], 'Waiting for N0CALL to accept');
  assert.deepEqual(standing({...game, result: '0-1', station}), ['Black won.', '']);
});

test('an invitation whose game is unknown is accepted by naming the one on the page', () => {
  assert.deepEqual(choices({status: 'offered', game: ''}, 'chess')[0], ['Accept as Chess', '/game accept chess']);
  assert.deepEqual(choices({status: 'offered', game: 'chess'}).map(c => c[1]), ['/game accept chess', '/game decline chess']);
  assert.deepEqual(choices({status: 'playing', game: 'chess', resumes: false}), [['End the game', '/game end chess']]);
  assert.deepEqual(choices({status: 'playing', game: 'chess', resumes: true})[0], ['Resume', '/game resume chess']);
  assert.deepEqual(choices({status: 'declined', game: 'chess', next: '/game invite chess 3'}), [['Invite again', '/game invite chess 3']]);
  assert.deepEqual(choices({status: 'playing', game: 'chess', next: '/game invite battleship 4'})[0], ['End it and invite again', '/game invite battleship 4']);
  assert.deepEqual(choices({status: 'playing', game: 'chess', choice: {text: '<PM:e4>', games: ['battleship', 'chess']}}),
    [['It is Battleship', '/game is battleship'], ['It is Chess', '/game is chess']]);
  assert.deepEqual(choices(undefined), []);
});
