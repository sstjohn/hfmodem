// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {ask, el} from './run.mjs';

const NAMES = {k: 'king', q: 'queen', r: 'rook', b: 'bishop', n: 'knight', p: 'pawn'};
const BASE = 'M10 35h20v-2q0-3-3-3H13q-3 0-3 3z';
const DRAWN = {
  p: `${BASE}M20 8a5 5 0 0 1 3 9l2 1-1 2q1 6 3 10H13q2-4 3-10l-1-2 2-1a5 5 0 0 1 3-9z`,
  r: `${BASE}M11 7h4v3h3V7h4v3h3V7h4v7l-3 3v9l2 4H12l2-4v-9l-3-3zM14 17h12M14 26h12`,
  n: `${BASE}M13 30q0-7 7-12-4 0-7 3l-4-3 4-8 5-3 1-4 3 4q10 5 7 23zM17 11h.5`,
  b: `${BASE}M20 4a2 2 0 0 1 1 4q7 6 6 11-1 4-4 5l2 6H15l2-6q-3-1-4-5-1-5 6-11a2 2 0 0 1 1-4zM20 13v7M17 16h6M16 25h8`,
  q: `${BASE}M12 30 7 12l7 7 1-12 5 11 5-11 1 12 7-7-5 18zM13 26h14`,
  k: `${BASE}M19 3h2v3h3v2h-3v5h-2V8h-3V6h3zM20 14q8-6 11 1 1 6-5 11l1 4H13l1-4q-6-5-5-11 3-7 11-1zM20 14v11M14 26h12`,
};
const SVG = 'http://www.w3.org/2000/svg';
const FILES = 'abcdefgh';

/** `P` and `k` as the game files write them; upper case is White. */
export const side = piece => piece === '.' ? null : piece === piece.toUpperCase() ? 'w' : 'b';
export const square = i => FILES[i % 8] + (Math.floor(i / 8) + 1);

/** The squares in reading order, from the side that sits below. */
export function order(black) {
  const cells = [...Array(64).keys()].sort((a, b) => Math.floor(b / 8) - Math.floor(a / 8) || a - b);
  return black ? cells.reverse() : cells;
}

/** The legal moves from a square, by where they end; a promotion has one for each piece. */
export function moves(legal, from) {
  const found = new Map();
  for (const move of Object.keys(legal)) if (move.startsWith(from)) {
    const to = move.slice(2, 4);
    found.set(to, [...found.get(to) ?? [], move]);
  }
  return found;
}

/** Numbered pairs, also when the game starts from a position where Black moves. */
export function numbered({moves, start, number}) {
  const rows = [], all = start === 'b' ? [null, ...moves] : moves;
  for (let i = 0; i < all.length; i += 2) rows.push([number + i / 2, all[i], all[i + 1]]);
  return rows;
}

const RESULT = {'1-0': 'White won', '0-1': 'Black won', '1/2-1/2': 'Drawn'};

/** Whether the next move is ours to send. */
export const ours = game => !!game?.station && game.turn === game.station.side[0];

/** The state of the game, then what to do next. `peer` is the station the chat is connected to, and `resumes` whether
    the next move is the first on this link. */
export function standing(game, peer, resumes = false) {
  const them = game.station, mover = game.turn === 'w' ? 'White' : 'Black', check = game.check ? ', in check' : '';
  if (game.result !== '*') return [`${RESULT[game.result]}.`, ''];
  if (!them) return [`${mover} to move${check}`, 'On this station'];
  if (them.status === 'invited') return [`Waiting for ${them.call} to accept`, ''];
  if (them.status === 'offered') return [`${them.call} invites you`, 'Accept to play.'];
  if (them.status !== 'playing') return ['The game has ended.', ''];
  if (them.question) return ['Compare the boards', them.question];
  if (them.unread) return [`${them.call} sent ${them.unread}`, 'Play it on the board to go on.'];
  if (!ours(game)) return [`Waiting for ${them.call}'s move${check}`, game.moves.length ? '' : 'Or move first, and take White.'];
  return [`Your move${check}`, peer === them.call ? resumes ? 'It also tells them where the board stands.' : '' : `Connect to ${them.call} to play on.`];
}

function drawing(piece) {
  const svg = document.createElementNS(SVG, 'svg'), path = document.createElementNS(SVG, 'path');
  svg.setAttribute('viewBox', '0 0 40 40'); svg.setAttribute('aria-hidden', 'true');
  svg.classList.add(side(piece) === 'w' ? 'white' : 'black');
  path.setAttribute('d', DRAWN[piece.toLowerCase()]);
  svg.append(path);
  return svg;
}

/** The chess board: `send` takes a chat line, and `linked` gives the call sign of the station in the chat, or null. */
export function chess(send, linked = () => null) {
  let game = null, rows = [], from = null, at = 'e2', turned = false, wanted = null, focus = false, sending = null, resumes = false;
  const seen = new Set();
  const said = el('p', {className: 'bad', role: 'alert'});
  const button = (text, act, props) => {
    const b = el('button', {type: 'button', textContent: text, ...props});
    b.addEventListener('click', act);
    return b;
  };
  const form = (act, ...children) => {
    const f = el('form', {}, ...children);
    f.addEventListener('submit', e => { e.preventDefault(); act(); });
    return f;
  };
  const input = (label, props) => el('input', {ariaLabel: label, placeholder: label, autocomplete: 'off', ...props});

  const picker = el('select', {ariaLabel: 'Game'});
  picker.addEventListener('change', () => { if (picker.value) open(picker.value); else { game = null; draw(); } });
  const board = el('div', {className: 'squares', role: 'grid', ariaLabel: 'Chess board'});
  const head = el('b'), rest = el('span'), promote = el('div', {className: 'row promote', role: 'group', ariaLabel: 'Promote to'});
  const list = el('ol', {className: 'moves', ariaLabel: 'Moves', tabIndex: 0});
  const white = input('White', {size: 9}), black = input('Black', {size: 9});
  const pgn = el('textarea', {ariaLabel: 'PGN', rows: 5, spellcheck: false, placeholder: 'PGN of a game to load'});

  const post = async (path, body = {}) => {
    said.textContent = '';
    try {
      game = await ask(`chess/${path}`, {id: game?.id, ply: game?.moves.length, ...body});
      from = null;
    } catch (error) {
      if (game) game = await ask(`chess/game?id=${game.id}`).catch(() => game);
      said.textContent = error.message;
    }
    draw(); names();
  };
  /** A move in a game with a station goes out through the chat, whose answer brings the board up to date. */
  const play = move => {
    const them = game.station;
    if (!them || !ours(game) && game.moves.length) return post('move', {move});
    if (linked() !== them.call) { said.textContent = `Connect to ${them.call} to play on.`; return; }
    if (sending) return;
    said.textContent = ''; from = null;
    const san = game.legal[move], line = `/chess move ${move}`;
    sending = {san, timer: setTimeout(() => { sending = null; said.textContent = `${san} has not gone out yet. The chat says why.`; draw(); }, 8000)};
    send(line);
    draw();
  };
  const settled = () => { if (sending) { clearTimeout(sending.timer); sending = null; } };
  const choose = at => {
    if (!game || sending) return;
    const ends = from && moves(game.legal, from).get(at);
    if (ends?.length === 1) return void play(ends[0]);
    if (ends) { wanted = ends; draw(); promote.querySelector('button').focus(); return; }
    from = at !== from && moves(game.legal, at).size ? at : null;
    draw();
  };
  board.addEventListener('click', e => {
    const cell = e.target.closest('[data-at]');
    if (cell) { at = cell.dataset.at; focus = true; choose(at); }
  });
  board.addEventListener('keydown', e => {
    const step = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key];
    if (e.key === 'Escape') { from = wanted = null; return draw(); }
    if (!step) return;
    e.preventDefault();
    const cells = order(turned).map(square), i = cells.indexOf(e.target.dataset.at);
    const x = Math.min(7, Math.max(0, i % 8 + step[0])), y = Math.min(7, Math.max(0, Math.floor(i / 8) + step[1]));
    at = cells[y * 8 + x]; focus = true; draw();
  });

  const settle = button('The boards match', () => post('settle'));
  const undo = button('Take back', () => post('undo'));
  const claim = button('Claim a draw', () => post('claim'));
  const over = (text, act) => button(text, () => { if (confirm(`${text}?`)) act(); });
  const mine = () => game.station.side, theirs = () => mine() === 'white' ? 'black' : 'white';
  const resign = over('Resign and end the game', () => { if (linked() === game.station.call && game.station.status === 'playing') send(`/chess resign`); else post('resign', {side: mine()}); });
  const won = over('They resigned', () => post('resign', {side: theirs()}));
  const alone = [over('White resigns', () => post('resign', {side: 'white'})), over('Black resigns', () => post('resign', {side: 'black'}))];
  const ending = el('div', {className: 'row'}, claim, ...alone, resign, won, over('Draw agreed', () => post('agree')));
  const copy = button('Copy', async () => {
    pgn.value = (await ask(`chess/pgn?id=${game.id}`)).pgn;
    pgn.select();
    // A page on the home network has no clipboard of its own, and the old way still works there.
    try { await navigator.clipboard.writeText(pgn.value); } catch { document.execCommand('copy'); }
    copy.textContent = 'Copied';
    setTimeout(() => { copy.textContent = 'Copy'; }, 2000);
  });
  const files = el('details', {}, el('summary', {textContent: 'PGN'}), pgn,
    el('div', {className: 'row'}, copy, button('Load', () => { if (pgn.value.trim()) post('load', {pgn: pgn.value}); })));
  const start = el('details', {}, el('summary', {textContent: 'New game'}),
    form(() => post('new', {white: white.value, black: black.value}), white, black, el('button', {textContent: 'On this station'})),
    el('p', {textContent: 'To play a station, connect to it in the chat and press Invite.'}));
  const playing = el('div', {className: 'playing'}, el('div', {className: 'standing', role: 'status'}, head, ' ', rest),
    el('div', {className: 'row'}, settle), board, promote);
  const record = el('div', {className: 'record'}, list,
    el('div', {className: 'row'}, undo, button('Turn the board', () => { turned = !turned; draw(); })), ending);
  const node = el('div', {className: 'chess'}, el('div', {className: 'row'}, picker), said, playing, record, start, files);

  function draw() {
    playing.hidden = record.hidden = copy.hidden = !game;
    if (!game) { start.open = true; return; }
    const [first, after] = sending ? [`Sending ${sending.san}…`, ''] : standing(game, linked(), resumes), them = game.station;
    head.textContent = first; rest.textContent = after;
    const ends = from ? moves(game.legal, from) : new Map();
    const cells = order(turned).map((i, n) => {
      const name = square(i), piece = game.cells[i];
      const cell = el('button', {type: 'button', tabIndex: name === at ? 0 : -1, ariaLabel: [name,
        piece !== '.' && `${side(piece) === 'w' ? 'White' : 'Black'} ${NAMES[piece.toLowerCase()]}`,
        name === from && 'chosen', ends.has(name) && 'can go here'].filter(Boolean).join(', ')});
      cell.setAttribute('role', 'gridcell');
      cell.dataset.at = name;
      cell.className = [(i + Math.floor(i / 8)) % 2 ? 'light' : 'dark', name === from && 'chosen', ends.has(name) && 'end',
        game.last?.slice(0, 4).match(/../g).includes(name) && 'last',
        game.check && piece === (game.turn === 'w' ? 'K' : 'k') && 'check'].filter(Boolean).join(' ');
      if (n % 8 === 0) cell.append(el('i', {className: 'rank', textContent: name[1]}));
      if (n > 55) cell.append(el('i', {className: 'file', textContent: name[0]}));
      if (piece !== '.') cell.append(drawing(piece));
      return cell;
    });
    board.replaceChildren(...Array.from({length: 8}, (_, y) => {
      const row = el('div', {}, ...cells.slice(y * 8, y * 8 + 8));
      row.setAttribute('role', 'row');
      return row;
    }));
    if (focus) { board.querySelector(`[data-at=${at}]`).focus(); focus = false; }
    if (wanted && !(from && wanted[0].startsWith(from))) wanted = null;
    promote.hidden = !wanted;
    promote.replaceChildren(...(wanted ?? []).map(move => button(NAMES[move[4]], () => { wanted = null; play(move); })));
    list.replaceChildren(...numbered(game).map(([n, one, two]) => el('li', {}, el('span', {textContent: `${n}.`}),
      el('span', {textContent: one ?? '…'}), el('span', {textContent: two ?? ''}))));
    list.hidden = !game.moves.length;
    list.scrollTop = list.scrollHeight;
    settle.hidden = !them?.question;
    undo.hidden = !game.undo;
    ending.hidden = game.result !== '*';
    alone.forEach(b => { b.hidden = !!them; });
    resign.hidden = won.hidden = !them;
    claim.hidden = !game.claim;
  }

  /** The standing alone: the chat has connected or let go. */
  function reached() {
    if (!game || sending) return;
    const [first, after] = standing(game, linked(), resumes);
    head.textContent = first; rest.textContent = after;
  }

  const names = async () => {
    try { rows = (await ask('chess/games')).games; } catch (error) { said.textContent = error.message; return; }
    picker.replaceChildren(el('option', {value: '', textContent: rows.length ? 'Choose a game' : 'No games yet'}),
      ...rows.map(g => el('option', {value: g.id, textContent: `${g.white} – ${g.black}, ${g.moves ? `${Math.ceil(g.moves / 2)} moves` : 'not begun'}, ${
        g.result === '*' ? g.call ? `with ${g.call}` : 'only here' : RESULT[g.result]}`})));
    picker.value = game?.id ?? '';
  };
  const open = async id => {
    said.textContent = '';
    try {
      const next = await ask(`chess/game?id=${id}`);
      if (next.id !== game?.id) {
        turned = next.station?.side === 'black'; from = wanted = null; at = turned ? 'e7' : 'e2';
        start.open = false;
      }
      game = next;
    } catch (error) { said.textContent = error.message; }
    draw();
  };

  return {
    node, reached,
    /** The panel is shown: what the chat's own commands changed is read again. */
    async show() {
      await names();
      const next = game?.id ?? rows.find(g => g.result === '*')?.id;
      if (next) await open(next); else draw();
      names();
    },
    /** A game record from the chat: `view.record` names its board, once it has one. */
    async update(record) {
      await names();
      const board = record.view.record;
      if (board && (board === game?.id || !seen.has(board))) {
        if (board === game?.id) settled();
        seen.add(board);
        resumes = record.resumes;
        await open(board);
      }
      picker.value = game?.id ?? '';
    },
  };
}
