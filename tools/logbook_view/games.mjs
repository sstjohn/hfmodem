// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {battleship} from './battleship.mjs';
import {chess} from './chess.mjs';
import {el} from './run.mjs';

/** Each game's own part of the panel: `(send, linked) => ({node, update(record), show?(), reached?()})`.
    `send` takes a chat line, and `reached` runs as the chat changes. */
export const GAMES = {chess, battleship};
const TITLES = {chess: 'Chess', battleship: 'Battleship'};

/** What may be done about the match with the station in the chat, as [button, chat line]. `here` is the game on the page. */
export function choices(match, here) {
  if (match?.choice) return match.choice.games.map(game => [`It is ${TITLES[game]}`, `/game is ${game}`]);
  const again = match?.next ? [[match.status === 'declined' ? 'Invite again' : 'End it and invite again', match.next]] : [];
  const resume = match?.resumes ? [['Resume', `/game resume ${match.game}`]] : [];
  switch (match?.status) {
    case 'offered': return [match.game ? ['Accept', `/game accept ${match.game}`] : [`Accept as ${TITLES[here]}`, `/game accept ${here}`], ['Decline', `/game decline ${match.game}`.trim()]];
    case 'invited': return [['Withdraw', `/game end ${match.game}`], ...again];
    case 'playing': return [...resume, ...again, ['End the game', `/game end ${match.game}`]];
    case 'ended': return [...resume, ['Rematch', '/game rematch']];
    default: return again;
  }
}

const SAID = {offered: m => `${m.peer} invites you`, invited: m => `Waiting for ${m.peer} to answer`,
  playing: m => `Playing with ${m.peer}`,
  declined: m => `Declined: ${m.peer}`, ended: m => `Finished with ${m.peer}`};

/** The games beside the chat. `linked` gives the call sign the chat is connected to, or null. */
export function mountGames(send, linked) {
  document.head.append(el('link', {rel: 'stylesheet', href: 'games.css'}));
  const parts = Object.fromEntries(Object.entries(GAMES).map(([name, make]) => [name, make(send, linked)]));
  const matches = new Map();
  let shown = Object.keys(parts)[0];
  const button = (text, act, props) => {
    const b = el('button', {type: 'button', textContent: text, ...props});
    b.addEventListener('click', act);
    return b;
  };
  const tabs = el('div', {className: 'row tabs'}, ...Object.keys(parts).map(name => button(TITLES[name], () => pick(name))));
  const match = el('div', {className: 'match'});
  const invite = button('', () => send(`/game invite ${shown}`), {className: 'primary'});
  const greeting = el('p');
  const node = el('section', {className: 'games', ariaLabel: 'Games', hidden: true}, tabs, greeting, match, el('div', {className: 'row'}, invite),
    ...Object.values(parts).map(part => part.node));
  tabs.hidden = Object.keys(parts).length < 2;

  function pick(name) { shown = name; parts[name].show?.(); draw(); }

  function draw() {
    const peer = linked();
    Object.entries(parts).forEach(([name, part], i) => {
      part.node.hidden = name !== shown;
      tabs.children[i].setAttribute('aria-pressed', String(name === shown));
    });
    // The station in the chat, and this game or one that has not shown yet which it is.
    const theirs = [...matches.values()].filter(m => m.peer === peer);
    const now = theirs.findLast(m => m.choice) ?? theirs.findLast(m => (['', shown].includes(m.game) || m.next?.includes(` ${shown} `)));
    const going = now && !['declined', 'ended'].includes(now.status);
    match.hidden = !now;
    match.replaceChildren(...now ? [el('b', {textContent: now.choice ? `${peer} sent ${now.choice.text}. Which game is it?` : now.asked ? `${peer} would go on with the game` : SAID[now.status](now)}),
      !now.choice && !now.game && going && el('span', {textContent: 'Which game is it?'}),
      ...choices(now, shown).map(([text, line]) => button(text, () => send(line), {className: text === 'Resume' ? 'primary' : ''})),
      !now.choice && !now.game && going && now.status !== 'offered' && button(`It is ${TITLES[shown]}`, () => send(`/game is ${shown}`))].filter(Boolean) : []);
    invite.hidden = !peer || !!going || !!now?.next;
    invite.textContent = `Invite ${peer} to ${TITLES[shown]}`;
    greeting.hidden = !!going;
    greeting.textContent = `Play ${TITLES[shown]} with stations running hfmodem or VarAC.`;
    parts[shown].reached?.();
  }

  return {
    node, draw,
    show(on) { node.hidden = !on; if (on) pick(shown); },
    clear() { matches.clear(); draw(); },
    update(record) {
      matches.delete(record.id); matches.set(record.id, record);
      parts[record.game]?.update(record);
      draw();
    },
  };
}
