// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {el} from './run.mjs';

export const COLUMNS = [...'abcdefghij'], ROWS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const SAYS = {ship: 'your ship', open: 'shot, no answer yet', aim: 'your next shot', miss: 'miss', hit: 'hit', sunk: 'sunk'};
const FLEET = [5, 4, 3, 3, 2];

/** The squares of a ship laid from `start`, or null where it would leave the board. */
export function cells(start, length, down) {
  const column = COLUMNS.indexOf(start[0]), row = +start.slice(1);
  if ((down ? row - 1 : column) + length > 10) return null;
  return Array.from({length}, (_, i) => down ? start[0] + (row + i) : COLUMNS[column + i] + row);
}

/** The square an arrow key leads to, or null for another key. The edge holds. */
export function step(square, key) {
  const move = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[key];
  if (!move) return null;
  const within = n => Math.min(9, Math.max(0, n));
  return COLUMNS[within(COLUMNS.indexOf(square[0]) + move[0])] + (within(+square.slice(1) - 1 + move[1]) + 1);
}

const meaning = answer => ({M: 'miss', H: 'hit'})[answer] ?? `sunk, a ship of ${answer.slice(1)}`;

/** The latest shot and what came of it. */
export function lastShot({last}, peer) {
  if (!last) return '';
  return `Last: ${last.ours ? 'you' : peer} shot at ${last.square}, ${last.answer ? meaning(last.answer) : 'no answer yet'}.`;
}

/** Whether the operator may enter the answer to our shot: one is in doubt, or they have shot on without it. */
export function answers({step, kept, last}) {
  return Boolean(last?.ours && !last.answer && (step === 'question' || step === 'answer' && kept.length));
}

/** Ships of a fleet that are still afloat, for the line under a board. */
export function afloat(sunk) {
  const left = [...FLEET];
  for (const length of sunk) { const at = left.indexOf(length); if (at >= 0) left.splice(at, 1); }
  return left.length ? `Afloat: ${left.join(', ')}` : 'All sunk';
}

function board(name, press, point = () => {}) {
  const squares = new Map(), table = el('table', {role: 'grid', ariaLabel: name});
  table.append(el('tr', {}, el('td'), ...COLUMNS.map(c => el('th', {scope: 'col', textContent: c}))));
  for (const row of ROWS) {
    const line = el('tr', {}, el('th', {scope: 'row', textContent: row}));
    for (const column of COLUMNS) {
      const square = column + row, b = el('button', {type: 'button', tabIndex: square === 'a1' ? 0 : -1});
      b.dataset.square = square;
      squares.set(square, b);
      line.append(el('td', {role: 'gridcell'}, b));
    }
    table.append(line);
  }
  const at = e => e.target.closest?.('button')?.dataset.square;
  table.addEventListener('click', e => { const square = at(e); if (square && squares.get(square).ariaDisabled !== 'true') press(square); });
  table.addEventListener('keydown', e => {
    const next = at(e) && step(at(e), e.key);
    if (next) { e.preventDefault(); squares.get(next).focus(); }
  });
  table.addEventListener('focusin', e => {
    for (const [square, b] of squares) b.tabIndex = square === at(e) ? 0 : -1;
    point(at(e));
  });
  table.addEventListener('mouseover', e => point(at(e)));
  table.addEventListener('mouseleave', () => point(null));
  return {table, squares, mark(grid, usable) {
    for (const [square, b] of squares) {
      b.className = grid[square] ?? '';
      b.ariaLabel = `${square}${grid[square] ? `, ${SAYS[grid[square]]}` : ''}`;
      b.ariaDisabled = String(!usable(square));
    }
  }};
}

/** The game's two boards. `send` takes a line as typed in the chat. */
export function battleship(send) {
  let game = null, down = false, aimed = null;
  const placing = () => game?.view.step === 'place';
  const says = el('p', {className: 'says', role: 'status'}), last = el('p', {className: 'last'}), question = el('p', {className: 'question'});
  const preview = square => {
    const ship = placing() && square && cells(square, game.view.missing[0], down);
    for (const [at, b] of fleet.squares) b.classList.toggle('preview', Boolean(ship && ship.includes(at)));
  };
  const fleet = board('Your fleet', square => {
    if (placing()) send(`/battleship place ${square} ${game.view.missing[0]} ${down ? 'down' : 'across'}`);
  }, preview);
  const shots = board('Your shots', square => {
    if (aimed) return;
    aimed = square;
    send(`/battleship ${square}`);
    draw();
    // A shot that was refused leaves the board as it was; the chat says why.
    setTimeout(() => { if (aimed === square) { aimed = null; draw(); } }, 5000);
  });
  const button = (text, act) => { const b = el('button', {type: 'button', textContent: text}); b.addEventListener('click', act); return b; };
  const turn = button('', () => { down = !down; draw(); });
  const tools = el('div', {className: 'row'}, turn, button('Place at random', () => send('/battleship place random')),
    button('Clear', () => send('/battleship place clear')));
  const again = button('Send again', () => send('/battleship again'));
  const ignore = button('Play on without it', () => send('/battleship ignore'));
  const reads = [['It was a miss', 'M'], ['It was a hit', 'H'], ...[5, 4, 3, 2].map(n => [`It sank a ${n}`, `S${n}`])].map(([text, answer]) => button(text, () => send(`/battleship read ${answer}`)));
  const ours = el('small'), theirs = el('small');
  const aims = el('figure', {}, el('figcaption', {textContent: 'Your shots'}), shots.table, theirs);
  const playing = el('div', {hidden: true}, says, last, question, tools,
    el('div', {className: 'row'}, again, ...reads, ignore),
    el('div', {className: 'boards'}, aims,
      el('figure', {className: 'fleet'}, el('figcaption', {textContent: 'Your fleet'}), fleet.table, ours)),
    el('p', {className: 'key'}, ...['ship', 'miss', 'hit', 'sunk'].map(state => el('span', {}, el('i', {className: state}), ` ${state}`))));
  document.head.append(el('link', {rel: 'stylesheet', href: 'battleship.css'}));
  const node = el('section', {className: 'battleship', ariaLabel: 'Battleship'}, playing);
  function draw() {
    const v = game.view;
    says.textContent = v.says[0].toUpperCase() + v.says.slice(1);
    says.classList.toggle('mine', v.step === 'fire');
    last.textContent = lastShot(v, game.peer);
    question.textContent = game.question; question.hidden = !game.question;
    tools.hidden = v.begun && !placing() || !['place', 'fire', 'theirs'].includes(v.step);
    aims.hidden = placing() && !v.begun;
    turn.textContent = `Turn the ship (${v.missing[0] ?? ''}, ${down ? 'down' : 'across'})`; turn.hidden = !v.missing.length;
    again.hidden = v.step !== 'again'; ignore.hidden = v.step !== 'question';
    for (const read of reads) read.hidden = !answers(v);
    const next = aimed ?? v.aim;
    shots.mark(next ? {...v.shots, [next]: v.step === 'fire' ? 'open' : 'aim'} : v.shots, square => ['fire', 'answer', 'theirs'].includes(v.step) && !aimed && !v.shots[square]);
    fleet.mark(v.fleet, square => placing() && !v.fleet[square]);
    theirs.textContent = afloat(v.sunk.us); ours.textContent = afloat(v.sunk.them);
  }
  return {node, update(record) { game = record; aimed = null; playing.hidden = record.status === 'declined'; draw(); }};
}
