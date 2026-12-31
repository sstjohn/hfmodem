// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import {mountGames} from './games.mjs';

const TAGS = /^(\s*(<(\w+)>[^<]*<\/\3>|<[^<>]*>))+\s*$/;
export const MODES = {
  vara: 'VARA', pactor: 'PACTOR', ardop: 'ARDOP', mercury: 'Mercury', data2g: 'Data2G',
  aether: 'Aether HF', ion: 'Ion HF', ohf2800: 'OHF 2800', modem73: 'MODEM73', sabir: 'Sabir',
  js8: 'JS8', rpr: 'Robust Packet', packet: 'HF packet', sitor: 'SITOR-A'};
/** One side's shot at Battleship. The board shows the rest, so placing ships and shots on their way are not repeated here. */
const SHOT = /^(\S+) [a-j]\d+: (miss|hit|sunk)/, ON_BOARD = /^\/battleship ([a-j]\d+|place .*)$|^ +your fleet +your shots\n|^Battleship: (place your ships|your turn)|^[a-j]\d+ goes out with your next answer$/;
const FATE = {sent: 'sent, not acknowledged yet', delivered: 'delivered', unconfirmed: 'not confirmed'};

/** The conversation, from the records the chat sends. Each entry is one thing to show. */
export class Talk {
  constructor() { this.clear(); }

  clear() { this.entries = []; this.running = false; this.starting = false; this.session = null; this.state = this.air = null; this.peer = null; this.contact = this.stops = 0; this.taken = new Set(); }

  add(type, text, utc, extra) { this.entries.push({type, text, utc, ...extra}); }

  /** Nothing more will be heard about what this chat still had to send. */
  lose() {
    for (const e of this.entries) { if (e.fate === 'sent') e.fate = 'unconfirmed'; delete e.n; }
  }

  apply(r) {
    // The chat's own counts, which a line carries back to show when it was written.
    if ('contact' in r) this.contact = r.contact;
    if ('stops' in r) this.stops = r.stops;
    switch (r.kind) {
      case 'reset': this.clear(); break;
      case 'starting': this.starting = true; this.add('notice', 'Starting the chat; the radio is checked first.'); break;
      case 'chat':
        if (r.session !== this.session) this.lose();
        this.running = true; this.starting = false; this.session = r.session; break;
      case 'ended': this.lose();  // falls through
      case 'gone':
        if (this.running) this.add('notice', 'The chat has ended.', r.utc);
        this.running = this.starting = false; this.state = this.air = this.peer = null; break;
      case 'state': this.state = r; this.peer = r.linked ? r.peer : null; break;
      case 'air': this.air = r.status; break;
      case 'link': this.peer = r.event === 'connected' ? r.peer : null; break;
      case 'line': {
        const shot = SHOT.exec(r.text), last = this.entries.at(-1);
        if (ON_BOARD.test(r.text)) break;
        if (shot) {
          if (shot[1] !== 'You' && last?.type === 'turn' && SHOT.exec(last.text)[1] === 'You') { last.type = 'turn whole'; last.text += ` ${r.text}`; }
          else this.add('turn', r.text, r.utc);
          break;
        }
        const type = /^(Operation|Data|Status): /.test(r.text) ? 'notice' : /^(error:|!!)/.test(r.text) ? 'error'
          : this.peer && r.text.startsWith(this.peer + ': ') ? 'them' : 'line';
        this.add(type, r.text, r.utc); break;
      }
      case 'taken':
        if (this.taken.has(r.id)) break;
        this.taken.add(r.id);  // falls through: a browser's line and the terminal's read the same
      case 'typed':
        if (r.line.trim() && !ON_BOARD.test(r.line.trim())) this.add(r.line.trim().startsWith('/') ? 'command' : 'me', r.line.trim(), r.utc); break;
      case 'refused': this.add('error', `Not sent: ${r.line} (${r.why})`, r.utc); break;
      case 'tx': {
        const text = r.text.trim();
        const typed = this.entries.findLast(e => e.type === 'me' && e.n === undefined && e.text === text);
        if (typed) Object.assign(typed, {n: r.n, fate: 'sent'});
        else if (!TAGS.test(text)) this.add('me', text, r.utc, {n: r.n, fate: 'sent'});
        break;
      }
      case 'delivered': case 'unconfirmed':
        for (const e of this.entries) if (e.fate === 'sent' && e.n <= r.through) e.fate = r.kind;
    }
  }
}

const command = item => item.line.startsWith('/');

/** Lines this tab wrote that the chat has not answered. They outlive a reload, and never reach another contact. */
export class Outbox {
  constructor(store) {
    this.store = store;
    try { this.items = JSON.parse(store.getItem('chat.outbox')) ?? []; } catch { this.items = []; }
  }
  save() { try { this.store.setItem('chat.outbox', JSON.stringify(this.items)); } catch {} }
  add(item) { this.items.push(item); this.save(); }
  take(id) {
    const item = this.items.find(i => i.id === id);
    this.items = this.items.filter(i => i !== item);
    this.save();
    return item;
  }
  /** Commands never repeat by themselves: one that calls or beacons would key long after it was meant. */
  commands() { return this.items.filter(command); }
}

/** Posts the outbox in order, one request at a time and a few lines ahead of the chat's answers.
    `held` until the page has heard everything the chat said, and after a request that failed;
    `to` is the chat, contact and STOP count of now. */
export class Sender {
  constructor(outbox, post, {tell, unsent}) {
    Object.assign(this, {outbox, post, tell, unsent, posted: new Set(), fresh: new Set(), busy: false, held: true, stopping: 0, stops: 0, to: {}});
  }

  /** What a line written now belongs to. A STOP pressed here counts before the chat has said so. */
  now({session, peer, contact, stops}) {
    if (session !== this.to.session) this.stops = 0;
    this.to = {session, peer, contact, stops: Math.max(stops, this.stops)};
  }

  add(item) {
    if (this.held && command(item)) return this.tell(`Not sent: ${item.line} (the chat cannot be reached at the moment)`);
    this.outbox.add(item); this.fresh.add(item.id);
    return this.run();
  }

  /** Whether an item goes, or is on its way, without the operator doing anything. */
  going(item) {
    return ['session', 'peer', 'contact', 'stops'].every(k => item[k] === this.to[k])
      && (!command(item) || this.fresh.has(item.id) || this.posted.has(item.id));
  }

  async run() {
    if (this.busy) return;
    this.busy = true;
    try {
      for (;;) {
        const item = !this.held && !this.stopping && this.posted.size < 32 && this.outbox.items.find(i => this.going(i) && !this.posted.has(i.id));
        if (!item) return;
        this.posted.add(item.id); this.fresh.delete(item.id);
        try { await this.post(item); }
        catch (error) {
          if (error.status === 400 || error.status === 413) { this.answered(item.id); this.unsent(item, error.message); continue; }
          // Later lines wait with this one, or they would arrive before it.
          this.held = true;
          this.forget([item, ...this.outbox.items.filter(i => this.fresh.has(i.id))], error.message);
          setTimeout(() => this.again([]), 3000);
          return;
        }
      }
    } finally { this.busy = false; }
  }

  answered(id) { this.posted.delete(id); this.fresh.delete(id); return this.outbox.take(id); }

  forget(items, why) {
    for (const {id, line} of items.filter(command)) if (this.answered(id)) this.tell(`No answer to ${line}, and it is not repeated. ${why}`);
  }

  /** The chat is there again: text it never answered goes once more, `old` commands do not. */
  again(old) {
    this.held = false;
    this.forget(old, 'Send it again if it is still wanted.');
    this.posted = new Set([...this.posted].filter(id => this.outbox.commands().some(i => i.id === id)));
    return this.run();
  }

  /** Ahead of everything, whatever is waiting; what waited here goes back to the operator.
      `halt` asks the station, which also deals with a chat that does not answer. */
  stop(halt) {
    for (const i of this.outbox.items.filter(i => this.going(i) && !this.posted.has(i.id))) {
      this.answered(i.id); this.unsent(i);
    }
    this.stops = this.to.stops + 1;
    this.now(this.to);
    this.stopping++;
    this.tell('Stopping…', 'notice');
    return halt().then(({state, detail}) => state === 'done'
      ? this.tell(`Stopped${detail ? `: ${detail}` : ''}`, 'notice') : this.tell(`STOP not confirmed: ${detail}`),
    error => this.tell(`STOP not confirmed: the station console did not answer (${error.message}). Stop the radio by hand.`))
      .finally(() => { this.stopping--; return this.run(); });
  }
}

export const kHz = hz => hz ? `${(hz / 1000).toFixed(3)} kHz` : 'frequency not read';

/** The chat's status line as of `now`, in seconds; the same words as the terminal's. */
export function airLine(air, now) {
  if (!air?.text) return '';
  const parts = [...air.text];
  if (air.transmission) {
    const [start, seconds] = air.transmission;
    const elapsed = Math.floor(Math.min(seconds, Math.max(0, now - start)));
    parts.splice(1, 0, `${air.air} ${elapsed} of ${seconds.toFixed(1)} s`);
  } else parts.push(air.air);
  const ago = air.heard_at == null ? null : Math.max(0, Math.round(now - air.heard_at));
  if (ago != null) {
    const level = air.heard_db == null ? '' : ` ${air.heard_db < 0 ? '' : '+'}${air.heard_db} dB`;
    parts.push(ago >= 15 ? `nothing heard for ${ago} s` : `last heard ${ago} s ago${level}${air.heard_unread ? `, ${air.heard_unread}` : ''}`);
  }
  const left = air.until == null ? 0 : Math.round(air.until - now);
  if (left > 0 && (ago == null || ago >= 15 || air.until_what === 'follows within')) parts.push(`${air.until_what} ${left} s`);
  if (air.behind != null) parts.push(`${air.behind} s behind`);
  return parts.join(' | ');
}

/** The state bar: what it says first, and the details after it. */
export function headline(talk, connected) {
  const s = talk.state;
  if (!connected) return ['Reconnecting to the station console', []];
  if (talk.starting) return ['Starting the chat', []];
  if (!talk.running) return ['No chat is running', []];
  if (!s || s.error) return ['Chat running', s ? [s.error] : []];
  const place = [kHz(s.dial_hz), s.band ? `${s.band} m` : ''];
  if (s.linked) return [`Connected to ${s.peer}`, [MODES[s.mode], s.speed, ...place,
    s.snr == null ? '' : `${s.snr} dB`, s.transmitting ? 'transmitting' : s.pending ? 'text waiting' : ''].filter(Boolean)];
  return [s.peer ? `Calling ${s.peer}` : s.paused ? 'Paused' : 'Listening',
    [...place, s.modes.map(m => MODES[m]).join(' '), s.paused, s.transmitting ? 'transmitting' : '', s.away ? 'away' : ''].filter(Boolean)];
}

/** One row for each station and mode, the latest first. */
export function latestHeard(heard) {
  const rows = new Map();
  for (const h of heard) { const key = `${h.call} ${h.mode}`; rows.delete(key); rows.set(key, h); }
  return [...rows.values()].reverse();
}

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(c => c != null));
  return node;
};
const clock = utc => utc ? el('time', {textContent: utc.slice(11, 16), title: utc}) : null;
const newId = () => [...crypto.getRandomValues(new Uint8Array(12))].map(b => b.toString(16).padStart(2, '0')).join('');
const choice = (label, options) => {
  const select = el('select', {ariaLabel: label});
  for (const [value, text] of options) select.append(el('option', {value, textContent: text}));
  return select;
};

export function mountChat(panel, setup) {
  const talk = new Talk(), outbox = new Outbox(sessionStorage), nodes = new Map();
  let events = null, connected = false, drawing = false, chosen = null;

  const post = async (path, body) => {
    const r = await fetch(`messages/${path}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const answer = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(answer.error ?? `error ${r.status}`), {status: r.status});
    return answer;
  };
  const tell = (text, type = 'error') => { talk.add(type, text); draw(); };
  const edit = item => { box.value = [box.value, item.line].filter(Boolean).join('\n'); keep(); };
  const sender = new Sender(outbox, item => post('send', item), {tell, unsent: (item, why) => {
    if (why) tell(`Not sent: ${item.line} (${why})`);
    edit(item);
  }});
  const send = line => {
    if (line === '/stop') sender.stop(() => post('stop', {})); else sender.add({id: newId(), line, ...sender.to});
    draw();
  };

  // -- parts
  const title = el('b'), facts = el('span'), air = el('div', {className: 'air', hidden: true}), log = el('div', {className: 'talk', role: 'log', tabIndex: 0});
  const waiting = el('div', {className: 'row'});
  const box = el('textarea', {ariaLabel: 'Message or command', placeholder: 'Message or /help', maxLength: 4000});
  try { box.value = sessionStorage.getItem('chat.draft') ?? ''; } catch {}
  const keep = () => { try { sessionStorage.setItem('chat.draft', box.value); } catch {} };
  const say = () => {
    const lines = box.value.split('\n').map(l => l.trim()).filter(Boolean);
    if (!lines.length || !talk.running && lines.some(l => l !== '/stop')) return;
    box.value = ''; keep();
    lines.forEach(send);
  };
  box.addEventListener('input', keep);
  box.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); say(); } });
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
  const modes = Object.entries(MODES);
  const bands = Object.entries(setup.bands).flatMap(([mode, list]) => list.map(b => [`${b} ${mode}`, `${b} m ${MODES[mode]}`]));
  const call = el('input', {placeholder: 'Call sign', ariaLabel: 'Call sign', size: 9, autocapitalize: 'characters', autocomplete: 'off'});
  const mode = choice('Mode', modes);
  const band = choice('Calling channel', bands);
  band.value = '20 vara';
  const dial = el('input', {placeholder: 'or kHz', ariaLabel: 'Dial frequency in kHz', size: 9, inputMode: 'decimal', autocomplete: 'off'});
  const hertz = input => Math.round(parseFloat(input.value) * 1000);
  const away = button('Away', () => send(talk.state?.away ? '/back' : '/away'));
  const calling = form(() => { if (call.value.trim()) send(`/call ${call.value.trim().toUpperCase()} ${mode.value}`); }, call, mode, el('button', {textContent: 'Call'}));
  const moving = form(() => { send(hertz(dial) ? `/home ${hertz(dial)}` : `/band ${band.value}`); dial.value = ''; }, band, dial, el('button', {textContent: 'Tune'}));
  const sending = el('button', {textContent: 'Send'});
  const composer = el('div', {className: 'say'}, waiting,
    form(say, box, sending, button('Stop', () => send('/stop'), {className: 'stop'})));
  const tools = el('div', {className: 'tools'},
    el('div', {className: 'row'}, calling, moving),
    el('div', {className: 'row'}, button('CQ', () => send('/cq')), button('Beacon now', () => send('/beacon now')), away,
      button('Hang up', () => send('/bye')),
      button('End chat', () => { if (confirm('End the chat and let go of the radio?')) send('/quit'); })));

  const first = choice('Calling channel', bands);
  first.value = '20 vara';
  const at = el('input', {placeholder: 'or kHz', ariaLabel: 'Dial frequency in kHz', size: 9, inputMode: 'decimal', autocomplete: 'off'});
  const prepared = el('div', {hidden: true});
  const starter = el('div', {className: 'start'}, prepared,
    el('div', {textContent: 'VARA, PACTOR and ARDOP all listen at once. Choose where to start.'}),
    form(() => {
      const [b, m] = first.value.split(' ');
      post('start', {band: +b, mode: m, dial_hz: hertz(at) || null}).catch(e => tell(e.message));
    }, first, at, el('button', {textContent: 'Start chat'})));

  const heard = el('ul', {className: 'heard'}), past = el('ul', {className: 'past'});
  const side = el('aside', {}, el('section', {}, el('h2', {textContent: 'Heard'}), heard),
    el('section', {}, el('h2', {textContent: 'Past conversations'}), past));
  if (setup.link && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname))
    side.append(el('section', {}, el('h2', {textContent: 'On a phone at home'}), el('a', {href: setup.link, textContent: setup.link.split('#')[0]})));
  // A phone keeps the conversation and the message box in view and folds the rest behind this.
  const unfold = open => {
    const end = atEnd();
    more.classList.toggle('open', open); fold.setAttribute('aria-expanded', String(open));
    if (end) log.scrollTop = log.scrollHeight;
  };
  const fold = button('Call, tune, heard, past', () => unfold(!more.classList.contains('open')), {className: 'fold', ariaExpanded: 'false'});
  const more = el('div', {className: 'more'}, tools, side);
  const games = mountGames(send, () => talk.state?.linked ? talk.state.peer : null);
  const play = button('Games', () => {
    panel.classList.toggle('gaming', games.node.hidden);
    games.show(games.node.hidden);
    play.textContent = games.node.hidden ? 'Games' : 'Close games';
    draw();
  }, {className: 'play'});
  panel.replaceChildren(el('div', {className: 'state'}, title, facts, play), air, log, games.node, starter, composer, fold, more);

  // -- drawing
  const draw = () => { if (!drawing) { drawing = true; requestAnimationFrame(paint); } };
  const fill = (node, e) => {
    node.className = e.type;
    node.replaceChildren(...[clock(e.utc), e.type === 'command' ? `> ${e.text}` : e.text,
      e.fate && el('small', {textContent: FATE[e.fate]})].filter(Boolean));
    node.fate = e.fate; node.said = e.text;
  };
  const atEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  const tick = () => {
    air.textContent = connected ? airLine(talk.air, Date.now() / 1000) : '';
    air.hidden = !air.textContent;
  };
  setInterval(tick, 1000);
  function paint() {
    drawing = false;
    tick();
    const [head, details] = headline(talk, connected);
    title.textContent = head;
    title.className = talk.state?.linked ? 'linked' : '';
    facts.textContent = details.join(' · ');
    const entries = chosen ? chosen.text.map(t => ({type: t.ours ? 'me' : 'them', text: t.text, utc: t.utc})) : talk.entries;
    log.hidden = !entries.length;
    const follow = atEnd();
    starter.hidden = talk.running || talk.starting;
    if (talk.running) prepared.hidden = true;
    // Stop stays: it is the station's, and what the page knows of the chat can be wrong.
    box.hidden = sending.hidden = tools.hidden = fold.hidden = !talk.running;
    more.classList.toggle('only', !talk.running);
    if (chosen) {
      log.replaceChildren(el('div', {className: 'notice'}, button('Back to now', () => { chosen = null; draw(); }),
        ` ${chosen.peer}, ${chosen.started.slice(0, 16).replace('T', ' ')} UTC`),
        ...entries.map(e => { const n = el('div'); fill(n, e); return n; }));
      nodes.clear();
    } else {
      if (nodes.size === 0 || !nodes.has(entries[0])) { log.replaceChildren(); nodes.clear(); }
      for (const e of entries) {
        let node = nodes.get(e);
        if (!node) { nodes.set(e, node = el('div')); fill(node, e); log.append(node); }
        else if (node.fate !== e.fate || node.said !== e.text) fill(node, e);
      }
      if (follow) log.scrollTop = log.scrollHeight;
    }
    games.draw();
    away.textContent = talk.state?.away ? 'Back' : 'Away';
    const due = new Set(connected && talk.running ? outbox.items.filter(i => sender.going(i)) : []);
    waiting.replaceChildren(...outbox.items.map(i => el('small', {}, due.has(i) ? `Sending: ${i.line} ` : `Not sent: ${i.line} `,
      due.has(i) ? null : button('Edit', () => { edit(sender.answered(i.id) ?? i); box.focus(); draw(); }))));
    heard.replaceChildren(...latestHeard(talk.state?.heard ?? []).map(h => el('li', {},
      button(h.call, () => { call.value = h.call; mode.value = h.mode; call.focus(); }, {className: 'station', title: 'Fill in the call', disabled: !talk.running}),
      el('span', {textContent: [MODES[h.mode], h.band && `${h.band} m`, h.snr != null && `${h.snr} dB`, new Date(h.at * 1000).toISOString().slice(11, 16)].filter(Boolean).join(' ')}),
      button('Answer', () => send(`/answer ${h.n}`)))));
    if (!heard.childElementCount) heard.append(el('li', {}, el('span', {textContent: talk.running ? 'Nobody yet.' : 'Start a chat to listen.'})));
  }

  const loadPast = () => fetch('messages/past').then(r => r.json()).then(list => {
    past.replaceChildren(...list.map(t => button([t.started.slice(0, 16).replace('T', ' '), t.peer, MODES[t.mode], `${t.lines} lines`].filter(Boolean).join('  '),
      () => fetch(`messages/past?id=${encodeURIComponent(t.id)}`).then(r => r.json()).then(c => { chosen = c; unfold(false); draw(); })))
      .map(b => el('li', {}, b)));
    if (!list.length) past.append(el('li', {textContent: 'None recorded.'}));
  }).catch(() => {});

  function open() {
    if (events) return;
    draw(); loadPast();
    events = new EventSource('messages/live');
    events.onopen = () => { connected = true; draw(); };
    events.onerror = () => {
      connected = false; sender.held = true; draw();
      // The browser gives up after an answer that is not a stream.
      if (events.readyState === EventSource.CLOSED) { events = null; setTimeout(open, 3000); }
    };
    events.onmessage = e => {
      const r = JSON.parse(e.data);
      talk.apply(r);
      if (r.kind === 'air') return tick();
      if (r.kind === 'reset') { nodes.clear(); sender.held = true; games.clear(); }
      if (r.kind === 'game') games.update(r);
      sender.now(talk);
      if (r.kind === 'taken') sender.answered(r.id);
      if (r.kind === 'refused') { const item = sender.answered(r.id); if (item) edit(item); }
      if (r.kind === 'now') sender.again(outbox.commands());
      else if (r.kind === 'chat') { const old = outbox.commands(); setTimeout(() => sender.again(old), 1000); }
      else sender.run();
      if (r.kind === 'link' && r.event !== 'connected') loadPast();
      draw();
    };
  }
  function prepare(station, protocol) {
    call.value = station;
    mode.value = protocol;
    prepared.hidden = false;
    prepared.textContent = `Call prepared for ${station} on ${MODES[protocol]}.`;
    unfold(true);
    call.focus();
  }
  return {open, prepare};
}
