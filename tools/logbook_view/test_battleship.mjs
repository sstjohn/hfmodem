// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {afloat, answers, cells, lastShot, step} from './battleship.mjs';

test('a ship lies on the board or nowhere', () => {
  assert.deepEqual(cells('h10', 3, false), ['h10', 'i10', 'j10']);
  assert.deepEqual(cells('a9', 2, true), ['a9', 'a10']);
  assert.equal(cells('i10', 3, false), null);
  assert.equal(cells('a9', 3, true), null);
});

test('arrow keys walk the squares and stop at the edge', () => {
  assert.deepEqual(['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'Enter'].map(key => step('a10', key)),
    ['b10', 'a10', 'a10', 'a9', null]);
});

test('the latest shot is told in words', () => {
  assert.equal(lastShot({last: {ours: true, square: 'g8', answer: 'S5'}}, 'N1TEST'), 'Last: you shot at g8, sunk, a ship of 5.');
  assert.equal(lastShot({last: {ours: false, square: 'a1', answer: null}}, 'N1TEST'), 'Last: N1TEST shot at a1, no answer yet.');
  assert.equal(lastShot({last: null}), '');
});

test('a lost answer can be entered once they shoot on', () => {
  const last = {ours: true, square: 'b3', answer: null};
  assert.equal(answers({step: 'answer', kept: [], last}), false);
  assert.equal(answers({step: 'answer', kept: ['c4'], last}), true);
  assert.equal(answers({step: 'question', kept: [], last}), true);
  assert.equal(answers({step: 'fire', kept: [], last: {...last, answer: 'M'}}), false);
});

test('of two ships of one length, sinking one leaves the other', () => {
  assert.equal(afloat([3, 5]), 'Afloat: 4, 3, 2');
  assert.equal(afloat([5, 4, 3, 3, 2]), 'All sunk');
});
