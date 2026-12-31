// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import {ask, el, runPanel, watch} from './run.mjs';
import {strip} from './listen.mjs';
import {Waterfall} from './waterfall.mjs';

const WIDE = [300, 3000], CLOSE = 300, LINE = 400, NARROW = '(max-width:760px)', BLOCKS = 600, QUIET_S = 15, LAST_S = 15;

/** Where a text goes on: past the last of its characters that is among `gone`. The session does the same. */
export const after = (ids, gone) => ids.findLastIndex(id => gone.has(id)) + 1;

/** Text as the mode can send it, and the characters it has no code for. */
export function sendable(text, letters) {
  const left = new Set();
  const kept = [...text.toUpperCase()].filter(c => letters.includes(c) || !left.add(c)).join('');
  return {text: kept, left: [...left]};
}

/** Text cut at the call signs in it: [text, whether it is one]. */
export function calls(text, callsign, own) {
  const parts = [], find = new RegExp(callsign, 'g');
  let from = 0;
  for (const m of text.matchAll(find)) {
    if (m[0] === own) continue;
    if (m.index > from) parts.push([text.slice(from, m.index), false]);
    parts.push([m[0], true]);
    from = m.index + m[0].length;
  }
  if (from < text.length) parts.push([text.slice(from), false]);
  return parts;
}

/** What was heard and sent on the frequency, as blocks with a time each. */
export class Paper {
  constructor() { this.clear(); }
  clear() { this.blocks = []; this.heard = new Set(); }

  add(type, text, utc, at = Date.parse(utc) / 1000) {
    const block = {type, text, utc, at};
    this.blocks.push(block);
    this.blocks.splice(0, this.blocks.length - BLOCKS);
    return block;
  }

  apply(r) {
    if (r.kind === 'ended') {
      const said = [r.why === 'turned over' || this.blocks.at(-1)?.type === 'alarm' ? '' : `The over ended: ${r.why}.`,
        r.unsent.trim() && `Not sent: ${r.unsent.trim()}`].filter(Boolean).join(' ');
      if (said) this.add('note', said, r.utc);
      return;
    }
    if (r.kind !== 'rx' && r.kind !== 'tx') return this.add(r.kind, r.text, r.utc);
    const at = Date.parse(r.utc) / 1000;
    for (const [n, line] of r.text.split('\n').entries()) {
      let last = this.blocks.at(-1);
      const goes = last?.type === r.kind && !last.done && last.dim === r.dim
        && at - last.at < QUIET_S && last.text.length < LINE;
      if (n && goes) last.done = true;
      if (!line) continue;
      if (goes && !last.done) { last.text += line; last.at = at; }
      else Object.assign(this.add(r.kind, line, r.utc, at), {dim: r.dim});
    }
  }

  /** The call signs in what was received, the latest first. */
  latest(callsign, own, most = 12) {
    const found = new Set();
    for (const b of this.blocks.toReversed()) {
      if (b.type !== 'rx') continue;
      for (const [text, call] of calls(b.text, callsign, own).toReversed()) if (call) found.add(text);
      if (found.size >= most) break;
    }
    return [...found].slice(0, most);
  }
}

/** The over this page holds. Every character has a number and so has every version of the text. The session
    says how much of which version has gone out; that is taken out of the text, whatever was typed since. */
export class Over {
  constructor(id, text) {
    const ids = [...text].map((_, i) => i);
    Object.assign(this, {id, text, whole: text, ids, next: ids.length, version: 0, had: [[0, ids]], typed: 0, ending: false, missed: ''});
  }
  static from(kept) { return Object.assign(new Over(kept.id, ''), kept); }
  /** What is behind the cursor was there before; the rest is compared. */
  edit(text, cursor = text.length) {
    const {text: before, ids} = this, most = Math.min(before.length, text.length);
    if (text === before) return;
    let first = 0, same = 0;
    const alike = until => { while (same < until && before.at(-1 - same) === text.at(-1 - same)) same++; };
    alike(Math.min(most, text.length - cursor));
    while (first < most - same && before[first] === text[first]) first++;
    alike(most - first);
    const fresh = Array.from({length: text.length - same - first}, () => this.next++);
    this.text = this.whole = text;
    this.ids = [...ids.slice(0, first), ...fresh, ...ids.slice(ids.length - same)];
    this.had.push([++this.version, this.ids]);
    this.typed++;
  }
  /** `missed` gathers what was typed in front of letters that had gone out, and is not sent. */
  follow({version, sent, passed}) {
    const known = this.had.findIndex(([n]) => n === version);
    if (known < 0) return;
    this.had.splice(0, known);
    const gone = new Set(this.had[0][1].slice(0, sent)), at = after(this.ids, gone);
    for (const id of passed) gone.delete(id);
    this.missed += [...this.text.slice(0, at)].filter((_, i) => !gone.has(this.ids[i])).join('');
    this.text = this.text.slice(at);
    this.ids = this.ids.slice(at);
  }
  /** The request that carries what is so now. A version stays as it was made, whatever has gone out since. */
  say(clock) {
    const {id, version, whole, typed, ending} = this;
    return {do: 'say', over: id, version, text: whole, ids: this.had.at(-1)[1], clock, typed, end: ending};
  }
}

/** What was changed by hand in the details of a contact, which is for that contact alone. */
export class Changed extends Set {
  /** The contact in progress. Returns whether the one before it is over. */
  follow(id = null) {
    const over = this.id != null && id !== this.id;
    this.id = id;
    if (over) this.clear();
    return over;
  }
}

export const kHz = hz => (hz / 1000).toFixed(3);
const ago = s => s < 90 ? `${s} s ago` : `${Math.round(s / 60)} min ago`;

/** The state bar: what it says first, and the details after it. */
export function headline(state, mine, lost) {
  if (lost) return ['The station console does not answer', mine ? ['the over ends by itself'] : []];
  const s = state, facts = [];
  if (s.mode === 'cw') {
    if (s.dial_hz) facts.push(`signal ${kHz(s.mark_hz)} kHz`, `dial ${kHz(s.dial_hz)} kHz`);
    facts.push(`${s.settings.wpm} WPM at ${s.settings.tone} Hz`, `reading ${s.read_wpm} WPM`,
      `drive ${s.drive.toFixed(3)}`, `squelch ${Math.round(s.squelch * 100)}%`);
  } else if (s.dial_hz) facts.push(`mark ${kHz(s.dial_hz + s.centre_hz + s.shift / 2)} kHz`, `dial ${kHz(s.dial_hz)} kHz`);
  else facts.push('dial not read');
  if (s.reverse) facts.push('reading reverse');
  facts.push(s.identified == null ? 'not identified yet' : `identified ${ago(s.identified)}`);
  if (s.contest) facts.push(`${s.contest} serial ${String(s.serial).padStart(3, '0')}`);
  const left = s.over && (s.state === 'turnover' ? `finishing, ${s.over.left} characters left` : `${s.over.seconds} s`);
  return [s.unconfirmed ? 'TRANSMITTER NOT CONFIRMED OFF' : s.state === 'rx' ? 'Receiving'
    : s.paused ? 'Listening with over open' : mine ? 'Sending' : 'Sending, from another page', [left, ...facts, ...s.warnings, s.recording].filter(Boolean)];
}

/** `ask`, but a network that went away without a word is an answer too. */
const reach = (path, body, ms = 5000) => ask(path, body, ms).catch(error => {
  throw error.status ? error : new Error('the station console does not answer');
});
const newId = () => [...crypto.getRandomValues(new Uint8Array(12))].map(b => b.toString(16).padStart(2, '0')).join('');
const button = (text, act, props) => {
  const b = el('button', {type: 'button', textContent: text, ...props});
  b.addEventListener('click', act);
  return b;
};
const field = (label, input) => el('label', {}, `${label} `, input);
const text = (props) => el('input', {type: 'text', autocomplete: 'off', spellcheck: false, ...props});
const stamp = iso => iso.slice(0, 19).replace('T', ' ');

/** The box for the text to send. The browser changes nothing in it, since it may be on its way out already. */
export function textBox(longest) {
  const box = el('textarea', {ariaLabel: 'Text to send', placeholder: 'Type here. Nothing is sent until you press Start sending.',
    maxLength: longest, spellcheck: false, autocapitalize: 'off', autocomplete: 'off', rows: 3});
  box.setAttribute('autocorrect', 'off');
  return box;
}

export function mountLive(root, setup) {
  let [mode] = setup.modes;
  const paper = new Paper(), nodes = new Map();
  let state = null, log = null, after = 0, clock = null, over = null, shown = false, turning = false;
  let lost = false, starting = false, buttons = mode.buttons, chain = Promise.resolve(), told = null;

  const tell = (said, type = 'error') => { told = said ? {said, type} : null; draw(); };
  // One at a time and in the order they were asked for.
  const act = (body, then) => chain = chain.then(async () => {
    try {
      const answer = await reach('live/do', typeof body === 'function' ? body() : body);
      tell(''); then?.(answer);
    } catch (error) { tell(error.message); }
  }).then(look);

  // -- the over
  const box = textBox(setup.longest);
  // The over that this page held before it was loaded again: what it sent since is taken out of the box.
  let past = null;
  const draft = () => mode.mode === 'rtty' ? 'live.draft' : `live.draft.${mode.mode}`;
  const keep = () => {
    try { sessionStorage.setItem(draft(), JSON.stringify({text: box.value, over: over ?? past})); } catch {}
  };
  function restore() {
    box.value = ''; past = null;
    try {
      const {text, over: kept} = JSON.parse(sessionStorage.getItem(draft())) ?? {};
      box.value = text ?? '';
      if (kept) { past = Over.from(kept); past.edit(box.value); }
    } catch {}
  }
  const put = value => {
    if (value === box.value) return;
    // The text goes away in front of the cursor, which stays where it is in what is left.
    const back = [box.value.length - box.selectionStart, box.value.length - box.selectionEnd];
    box.value = value;
    if (document.activeElement === box) box.setSelectionRange(...back.map(n => Math.max(0, value.length - n)));
    keep();
  };
  // What was typed in front of letters already sent stays named here until the next over.
  const missing = el('div', {className: 'missed', role: 'status'});
  const miss = ({missed}) => { missing.textContent = missed.trim() && `Not sent: ${missed.trim()}`; };
  const typed = () => {
    const {text, left} = sendable(box.value, mode.letters);
    put(text);
    if (left.length) tell(`${mode.name} has no ${left.join(' ')}`);
    (over ?? past)?.edit(box.value, box.selectionEnd); keep();
    if (over) say();
  };
  // A phone's keyboard composes each word. Until it is whole the box and the over are left as they are,
  // and what the transmitter takes meanwhile is accounted for afterwards.
  let composing = false;
  box.addEventListener('compositionstart', () => { composing = true; });
  box.addEventListener('compositionend', () => { composing = false; typed(); });
  box.addEventListener('input', () => { if (!composing) typed(); });
  // Any key keeps the over up, also one that changes nothing in the box.
  box.addEventListener('keydown', e => { if (over && !e.ctrlKey && !e.metaKey && e.key !== 'Escape') { over.typed++; say(); } });

  const start = button('Start sending', async () => {
    if (over || past || state?.state !== 'rx' || lost) return;
    over = new Over(newId(), box.value); keep(); miss(over);
    box.focus(); tell('');
    try {
      await reach('live/do', {do: 'start', over: over.id, text: over.text, stops: state.stops, clock});
    } catch (error) {
      // An answer that says no ends it here. With none, the session says next whether it began.
      if (error.status) over = null; else if (over) over.unsure = 0;
      tell(`Not started: ${error.message}`);
    }
    look();
  }, {className: 'go'});
  // Enter types a line and never transmits, whatever has the focus.
  start.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.ctrlKey && !e.metaKey) e.preventDefault(); });
  const end = button('End over', () => { if (over) { over.ending = true; say(); draw(); } });
  const halt = () => {
    tell('Stopping…', 'note');
    reach('live/stop', {}, 8000).then(
      a => tell(a.done ? `Stopped: ${a.detail}` : `STOP not confirmed: ${a.detail}`, a.done ? 'note' : 'error'),
      e => tell(`STOP not confirmed: ${e.message}. Turn the transmitter off by hand.`)).then(look);
  };
  const stop = button('Stop', halt, {className: 'stop'});

  // The countdown takes the hint's place, so that no button moves as it appears.
  const ending = el('span', {className: 'ending'});
  // One request at a time: each carries all there is to say.
  let saying = false, again = false;
  async function say() {
    if (saying) { again = true; return; }
    saying = true;
    try {
      do {
        again = false;
        await fetch('live/do', {method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(over.say(clock)), signal: AbortSignal.timeout(1500)});
      } while (again && over);
    } catch {} finally { saying = false; }
  }
  setInterval(() => { if (over) say(); }, 1000);

  // -- the other station
  const call = text({ariaLabel: "Other station's call", size: 10, placeholder: 'Call', autocapitalize: 'characters'});
  const known = el('datalist', {id: 'live-calls'});
  call.setAttribute('list', known.id);
  const take = value => { call.value = value; return act({do: 'call', call: value}); };
  call.addEventListener('change', () => take(call.value));
  call.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); take(call.value); } });
  const began = text({size: 20}), on = text({size: 11, inputMode: 'decimal'}), sent = text({size: 5}),
    received = text({size: 5}), srx = text({size: 5});
  const edited = new Changed(), details = [began, on, sent, received, srx];
  for (const input of details) input.addEventListener('input', () => edited.add(input));
  const save = button('Log contact', () => act(() => {
    if (!state.qso) throw new Error("Fill in the other station's call first.");
    return {do: 'log', qso: state.qso.id, call: call.value, started: `${began.value.trim().replace(' ', 'T')}+00:00`,
      freq_hz: parseFloat(on.value) * 1000, sent: sent.value.trim(), received: received.value.trim(), srx: srx.value.trim()};
  }, () => { edited.clear(); srx.value = ''; }));
  const theirs = field('Their serial', srx);
  const modeName = el('span');
  const contact = el('div', {className: 'row'}, field('Other station', call), known, save,
    el('details', {}, el('summary', {textContent: 'Time, frequency, reports'}), el('div', {className: 'row'},
      field('UTC', began), field('kHz', on), modeName,
      field('Sent', sent), field('Received', received), theirs)));

  // -- the usual exchanges
  const exchanges = el('div', {className: 'row exchanges'});
  const editor = el('textarea', {rows: 8, spellcheck: false, ariaLabel: 'Buttons, one on a line: name = text'});
  const saveButtons = list => reach('live/buttons', {mode: mode.mode, buttons: list}).then(
    a => { mode.buttons = buttons = a.buttons; paintButtons(); editing.open = false; tell(''); }, e => tell(e.message));
  const editing = el('details', {className: 'editing'}, el('summary', {textContent: 'Edit the buttons'}),
    el('small', {textContent: 'One on a line: name = text. {CALL} is the other station, {MYCALL} and {GRID} are ours, {RST} the report, {SERIAL} the contest serial.'}),
    editor, el('div', {className: 'row'},
      button('Save', () => saveButtons(editor.value.split('\n').filter(l => l.trim()).map(l => {
        const [name, ...said] = l.split('=');
        return [name.trim(), said.join('=').trim()];
      }))), button('Bring back the usual ones', () => saveButtons([]))));
  editing.addEventListener('toggle', () => { if (editing.open) editor.value = buttons.map(b => b.join(' = ')).join('\n'); });
  const paintButtons = () => exchanges.replaceChildren(...buttons
    .filter(([, said]) => state?.contest || !said.includes('{SERIAL}'))
    .map(([name, said]) => button(name, () => act({do: 'fill', text: said}, a => {
      put(`${box.value}${box.value && !box.value.endsWith('\n') ? '\n' : ''}${a.text}\n`);
      box.setSelectionRange(box.value.length, box.value.length);
      typed(); box.focus();
    }), {title: said})));

  // -- receiving
  const title = el('b'), facts = el('span');
  const close = button('Close', () => {
    if (state?.state === 'rx' || confirm('This stops the over at once. Close it?')) act({do: 'leave'});
  });
  const centre = el('input', {type: 'number', step: 10, min: setup.audio_hz[0], max: setup.audio_hz[1]});
  const tune = (hz, snap = false) => act({do: 'tune', hz, snap});
  centre.addEventListener('change', () => { if (centre.value) tune(+centre.value); });
  const controls = el('div', {className: 'row'}), summary = el('summary');
  let settings;
  function setting({name, label, options, minimum, maximum}) {
    if (!options) {
      const select = el('input', {type: 'number', min: minimum, max: maximum});
      select.addEventListener('change', () => act({do: 'set', name, value: +select.value}));
      return {name, select, node: field(label, select)};
    }
    const select = el('select', {}, ...options.map(([value, said]) => el('option', {value, textContent: said})));
    select.addEventListener('change', () => act({do: 'set', name, value: options[select.selectedIndex][0]}));
    return {name, select, options, node: field(label, select)};
  }
  const where = el('small');
  const scope = new Waterfall({span: WIDE, height: matchMedia(NARROW).matches ? 48 : 90, onTune: (hz, {step}) => tune(hz, !step)});
  let near = false, marked = '';
  const zoom = button('Zoom in', () => {
    near = !near;
    zoom.textContent = near ? 'Whole passband' : 'Zoom in';
    marked = ''; draw();
  });
  const listening = el('span', {className: 'row'});
  const tuning = el('div', {className: 'tuning'}, scope.root, el('div', {className: 'row'}, zoom, listening), where);
  const watching = on => { if (on) scope.open(); else scope.close(); strip.lend(on ? listening : null); };
  const paperNode = el('div', {className: 'paper', role: 'log', tabIndex: 0, ariaLabel: 'Received and sent text'});
  paperNode.addEventListener('click', e => { if (e.target.dataset.call) take(e.target.dataset.call); });
  const said = el('div', {className: 'told', role: 'status'});

  // -- starting
  const dial = text({size: 10, inputMode: 'decimal', placeholder: 'as it is'});
  const contest = text({size: 16, placeholder: 'none'});
  const choice = el('select', {}, ...setup.modes.map(m => el('option', {value: m.mode, textContent: m.name})));
  const open = el('button'), frequency = el('span');
  function selectMode(next) {
    mode = next; choice.value = mode.mode; buttons = mode.buttons;
    const cw = mode.mode === 'cw';
    restore();
    dial.value = '';
    frequency.textContent = cw ? 'Signal, kHz ' : 'Dial, kHz ';
    open.textContent = `Open ${mode.name}`;
    modeName.textContent = `Mode ${mode.name}`;
    summary.textContent = cw ? 'Speed, tone, transmit, drive and squelch' : 'Speed, shift, reverse, transmit';
    settings = mode.settings.map(setting);
    controls.replaceChildren(...settings.map(s => s.node));
    if (cw) for (const name of ['drive', 'squelch']) for (const value of [-1, 1])
      controls.append(button(`${name} ${value > 0 ? '+' : '−'}`, () => act({do: 'set', name, value})));
    marked = '';
    paintButtons();
  }
  selectMode(mode);
  choice.addEventListener('change', () => selectMode(setup.modes[choice.selectedIndex]));
  const starter = el('form', {className: 'start'},
    el('div', {textContent: 'Opening a frequency starts reception. Start sending when you are ready.'}),
    el('div', {className: 'row'}, field('Mode', choice), el('label', {}, frequency, dial), field('Contest id', contest), open));
  starter.addEventListener('submit', e => {
    e.preventDefault();
    const at = parseFloat(dial.value);
    reach('live/start', {mode: mode.mode, khz: Number.isFinite(at) ? at : null, contest: contest.value.trim() || null})
      .then(() => { starting = true; tell(''); }, error => tell(error.message)).then(() => { watch.look(); look(); });
  });
  const command = runPanel({stopText: 'Stop and close'});

  const session = el('div', {className: 'session'},
    el('div', {className: 'state'}, title, facts, close),
    tuning, paperNode,
    exchanges, el('div', {className: 'say'}, box, missing, el('div', {className: 'row'}, start, end, stop,
      el('small', {className: 'hint'}, ending, el('span', {className: 'keys', textContent: 'Ctrl+Enter starts and ends an over; Esc stops. '}),
        el('span', {textContent: `If this page closes, its over stops within ${setup.hold_s} s.`})))),
    el('div', {className: 'more'}, contact, el('details', {}, summary, controls,
      el('div', {className: 'row'},
        field('Receive centre, Hz of audio', centre), button('Find signal here', () => tune(+centre.value, true)))), editing));
  root.replaceChildren(said, starter, command.root, session);
  document.addEventListener('keydown', e => {
    if (!shown) return;
    if (e.key === 'Escape' && (over || state && (state.state !== 'rx' || state.unconfirmed))) { e.preventDefault(); halt(); }
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.repeat && !session.hidden) {
      e.preventDefault();
      (over ? end : start).click();
    }
  });

  // What a phone's keyboard covers at the bottom, and what it pushes off at the top.
  const seen = globalThis.visualViewport;
  const fit = () => {
    const {top, bottom} = root.getBoundingClientRect();
    root.style.setProperty('--covered', `${Math.max(0, Math.round(bottom - seen.offsetTop - seen.height))}px`);
    // Beside a keyboard there is room for the text or the tuning display, not both.
    root.classList.toggle('typing', seen.height < .6 * screen.height);
    root.style.setProperty('--pushed', `${Math.max(0, Math.round(seen.offsetTop - top))}px`);
  };
  for (const event of ['resize', 'scroll']) seen?.addEventListener(event, fit);

  // -- following the session
  let timer = null, looking = null;
  async function look() {
    clearTimeout(timer);
    const turn = looking = {};
    try {
      const seen = await reach(`live/look?log=${log ?? ''}&after=${after}`, undefined, 2500);
      if (turn !== looking) return;
      lost = false;
      if (seen.log === null) {
        starting = seen.starting;
        if (state) { state = null; over = null; watch.look(); }
      } else take_in(seen);
    } catch (error) { if (turn !== looking) return; lost = true; }
    draw();
    if (shown || over) timer = setTimeout(look, state ? 250 : 1000);
  }

  function take_in(seen) {
    if (seen.log !== log) { paper.clear(); nodes.clear(); paperNode.replaceChildren(); over = null; log = seen.log; after = 0; }
    starting = false;
    const before = state;
    state = seen.state; clock = seen.clock;
    if (state.mode && state.mode !== mode.mode) selectMode(setup.modes.find(m => m.mode === state.mode));
    const mine = over ?? past;
    if (mine && state.over?.id === mine.id) {
      delete mine.unsure;
      if (!composing) { mine.follow(state.over); put(mine.text); keep(); miss(mine); }
    }
    for (const r of seen.records) {
      after = r.n;
      paper.apply(r);
      if (r.kind === 'ended' && r.over === mine?.id) {
        // A word that a phone's keyboard still composes counts as typed.
        mine.edit(sendable(box.value, mode.letters).text);
        mine.follow(r);
        over = past = null; put(mine.text); keep(); miss(mine);
      }
    }
    if (past && state.over?.id !== past.id) { past = null; keep(); }
    if (edited.follow(state.qso?.id)) { srx.value = ''; fields(true); }
    if (over && !state.over && ++over.unsure > 8) over = null;
    if (before?.contest !== state.contest) paintButtons();
  }

  const draw = () => { if (!turning) { turning = true; requestAnimationFrame(paint); } };
  function fill(node, block) {
    const parts = block.type === 'rx' ? calls(block.text, mode.callsign, state?.mycall) : [[block.text, false]];
    if (!node.parts) {
      node.className = block.type + (block.dim ? ' dim' : '');
      node.append(el('time', {textContent: block.utc.slice(11, 19), title: block.utc}));
      if (block.type === 'tx') node.append(el('small', {textContent: 'sent'}));
      node.parts = [];
    }
    // Only what changed is drawn again, so that a call sign stays under the pointer that presses it.
    for (const [n, [said, isCall]] of parts.entries()) {
      const now = node.parts[n];
      if (now?.said === said && now.isCall === isCall) continue;
      const part = isCall ? el('button', {type: 'button', className: 'call', textContent: said, tabIndex: -1,
        title: 'Take this as the other station'}) : el('span', {textContent: said});
      if (isCall) part.dataset.call = said;
      if (now) now.part.replaceWith(part); else node.append(part);
      node.parts[n] = {said, isCall, part};
    }
    for (const {part} of node.parts.splice(parts.length)) part.remove();
    node.text = block.text;
  }
  const show = (input, value, anyway) => { if (anyway || document.activeElement !== input && !edited.has(input)) input.value = value; };
  function fields(anyway) {
    show(began, stamp(state.qso?.started ?? new Date().toISOString()), anyway);
    show(on, state.mark_hz ? kHz(state.mark_hz) : '', anyway); show(sent, mode.report, anyway); show(received, mode.report, anyway);
  }

  function paint() {
    turning = false;
    said.textContent = told?.said ?? ''; said.className = `told ${told?.type ?? ''}`;
    session.hidden = !state;
    watching(shown && !!state);
    const other = watch.running && !watch.run.live;
    starter.hidden = !!state || starting || other;
    command.root.classList.toggle('away', !!state || !(starting || other || watch.run?.live && watch.run.code));
    if (!state) return;
    const [head, details] = headline(state, over, lost);
    title.textContent = head; title.className = state.state === 'rx' && !state.unconfirmed ? '' : 'sending';
    facts.textContent = details.join(' · ');
    const idle = state.state === 'rx' && !over && !past;
    start.disabled = !idle || lost; end.disabled = !over || over.ending;
    stop.disabled = idle && !state.unconfirmed;
    box.readOnly = !!over?.ending;
    const idle_left = state.over?.idle_left;
    ending.textContent = idle_left != null && idle_left <= LAST_S ? `The over ends in ${idle_left} s unless you type.` : '';

    const follow = paperNode.scrollHeight - paperNode.scrollTop - paperNode.clientHeight < 60;
    for (const block of paper.blocks) {
      let node = nodes.get(block);
      if (!node) { nodes.set(block, node = el('div')); paperNode.append(node); }
      if (node.text !== block.text) fill(node, block);
    }
    const kept = new Set(paper.blocks);
    for (const [block, node] of nodes) { if (kept.has(block)) break; node.remove(); nodes.delete(block); }
    if (follow) paperNode.scrollTop = paperNode.scrollHeight;

    show(centre, Math.round(state.centre_hz));
    const cw = state.mode === 'cw';
    const half = cw ? 0 : state.shift / 2, marks = [state.centre_hz, state.next_hz, state.shift].join();
    if (marks !== marked) {
      marked = marks;
      scope.hz = state.centre_hz;
      const middle = Math.min(Math.max(state.centre_hz, WIDE[0] + CLOSE), WIDE[1] - CLOSE);
      const span = near ? [middle - CLOSE, middle + CLOSE] : WIDE;
      if (span.join() !== scope.span.join()) scope.span = span;
      const apart = Math.abs(state.next_hz - state.centre_hz) > 5;
      scope.tones = cw ? [...apart ? [{hz: state.next_hz, label: 't', faint: true}] : [],
        {hz: state.centre_hz, label: 'R'}] : [...apart ? [{hz: state.next_hz + half, label: 'm', faint: true}, {hz: state.next_hz - half, label: 's', faint: true}] : [],
        {hz: state.centre_hz + half, label: 'M'}, {hz: state.centre_hz - half, label: 'S'}];
    }
    const next = state.next_hz + half;
    where.textContent = cw ? `Receive ${state.centre_hz} Hz. Transmit ${next} Hz. Prosigns: ( KN, ! AR, * SK, = BT.`
      : [`Receive mark ${Math.round(state.centre_hz + state.shift / 2)}, space ${Math.round(state.centre_hz - state.shift / 2)} Hz.`,
      state.follows ? 'Transmit follows receive:' : 'Transmit does not follow receive:',
      `the next over has its mark on ${state.dial_hz ? `${kHz(state.dial_hz + next)} kHz` : `${Math.round(next)} Hz`}.`,
      state.reverse ? 'Reverse changes how we read; we always send mark high.' : ''].join(' ');
    for (const {name, select, options} of settings) if (document.activeElement !== select) {
      if (options) select.selectedIndex = options.findIndex(([value]) => value === state.settings[name]);
      else select.value = state.settings[name];
    }
    show(call, state.qso?.call ?? '');
    fields();
    theirs.hidden = !state.contest;
    save.disabled = !state.qso; save.title = `Writes to ${state.log}`;
    const recent = paper.latest(mode.callsign, state.mycall);
    if (recent.join() !== known.heard) { known.heard = recent.join(); known.replaceChildren(...recent.map(value => el('option', {value}))); }
  }

  watch.addEventListener('change', draw);

  let leave = null;
  return {
    open() { if (shown) return; shown = true; leave = command.follow(); look(); },
    /** Nobody looks at it now: an over of this page ends after what was typed. */
    close() {
      if (!shown) return;
      shown = false; leave(); watching(false);
      if (over) { over.ending = true; say(); }
    },
  };
}

/** The Chat page with its two sides: the linked chat it had, and live text beside it. */
export function beside(chat, openChat) {
  const root = el('section', {id: 'chatPage', ariaLabel: 'Chat'}), live = el('section', {id: 'liveText', ariaLabel: 'Live text', hidden: true});
  const link = el('link', {rel: 'stylesheet', href: 'live.css'});
  const linked = button('Linked chat', () => choose('linked')), text = button('Live text', () => choose('live'));
  const sides = el('div', {className: 'sides', role: 'group', ariaLabel: 'Kind of chat', hidden: true}, linked, text);
  let view = null, side = 'linked';
  chat.replaceWith(root);
  root.append(sides, chat, live);
  document.head.append(link);
  chat.hidden = false;
  function choose(name) {
    try { sessionStorage.setItem('chat.side', name); } catch {}
    show(name);
  }
  function show(name) {
    side = name;
    chat.hidden = name !== 'linked'; live.hidden = name !== 'live';
    linked.setAttribute('aria-pressed', name === 'linked'); text.setAttribute('aria-pressed', name === 'live');
    if (name === 'live') view.open(); else { view?.close(); openChat(); }
  }
  ask('live').then(setup => {
    view = mountLive(live, setup);
    sides.hidden = false;
    // Another part of the page can be opened over this one.
    new MutationObserver(() => { if (root.hidden) view.close(); }).observe(root, {attributeFilter: ['hidden']});
    let last;
    try { last = sessionStorage.getItem('chat.side'); } catch {}
    side = last === 'live' ? 'live' : 'linked';
    if (!root.hidden) show(side);
  }, () => {});
  return {root, open: () => show(side === 'live' && view ? 'live' : 'linked')};
}
