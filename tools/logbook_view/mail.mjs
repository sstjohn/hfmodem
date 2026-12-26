// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import {ask, el, runPanel, standing, watch} from './run.mjs';

export const size = n => n < 1000 ? `${n} bytes` : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)} kB`;
export const count = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;

/** A UTC time in the reader's own zone, in the logbook's form. */
export function local(utc) {
  const at = new Date(utc.replace(/^(\d+)\/(\d+)\/(\d+) (\d+:\d+)$/, '$1-$2-$3T$4Z'));
  if (isNaN(at)) return utc;
  const two = n => String(n).padStart(2, '0');
  return `${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())} ${two(at.getHours())}:${two(at.getMinutes())}`;
}

/** Whether a gateway may have a message that nobody has confirmed. */
const doubtful = last => ['unconfirmed', 'unknown'].includes(last?.fate);

/** What became of a message in the outbox, for the person who wrote it. */
export function fate(last) {
  if (!last) return 'Waiting to be sent';
  const by = `${last.call} on ${local(last.at)}`;
  return {
    unconfirmed: `Sent, but not confirmed by ${by}`,
    unknown: `May have been sent to ${by}`,
    held: `Already held by ${by}`,
    sent: `Taken by ${by}`,
  }[last.fate] ?? `Not taken by ${by}`;
}

export const matching = (rows, words) => {
  const wanted = words.toLowerCase().split(/\s+/).filter(Boolean);
  return rows.filter(r => {
    const text = [r.sender, r.to, r.cc, r.subject, r.date, r.recipient].join(' ').toLowerCase();
    return wanted.every(w => text.includes(w));
  });
};

const NAMES = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
const newName = () => Array.from(crypto.getRandomValues(new Uint8Array(12)), n => NAMES[n % NAMES.length]).join('');

/** One draft being written: its changes go to the station one save at a time, the newest last. */
export class Writing {
  constructor(draft, send) {
    Object.assign(this, {id: draft?.id ?? newName(), rev: draft?.rev ?? 0, by: newName(), files: [...draft?.files ?? []]});
    this.fields = Object.fromEntries(['to', 'cc', 'subject', 'body'].map(k => [k, draft?.[k] ?? '']));
    this.saved = draft ?? null; this.send = send; this.changed = this.stale = false; this.failed = ''; this.line = Promise.resolve();
  }

  set(name, value) { this.fields[name] = value; this.changed = true; }
  attach(name, data, bytes) { this.files = [...this.files, {name, data, size: bytes}]; this.changed = true; }
  detach(file) { this.files = this.files.filter(f => f !== file); this.changed = true; }

  /** Save until nothing is unsaved. False when the station did not take it; `failed` says why. */
  save() { return this.line = this.line.then(() => this.#save()); }

  async #save() {
    while (this.changed && !this.stale) {
      const {files} = this;
      this.changed = false;
      try {
        const saved = await this.send('mail/save', {id: this.id, rev: this.rev, by: this.by, ...this.fields,
          files: files.map(f => f.key ?? {name: f.name, data: f.data})});
        files.forEach((f, at) => { Object.assign(f, saved.files[at]); delete f.data; });
        Object.assign(this, {rev: saved.rev, saved, failed: ''});
      } catch (error) {
        Object.assign(this, {changed: true, failed: error.message, stale: error.status === 409});
        return false;
      }
    }
    return !this.changed;
  }

  /** Keep what is written here beside the draft that was changed elsewhere. Its stored files stay there; their names are returned. */
  fork() {
    const gone = this.files.filter(f => !f.data).map(f => f.name);
    Object.assign(this, {id: newName(), rev: 0, saved: null, stale: false, failed: '', changed: true,
      files: this.files.filter(f => f.data)});
    return gone;
  }
}

/** What the station has not taken yet. Each draft stays here, open or not, and is saved until it has. */
export class Unsaved extends Set {
  constructor(said, again = 5000) { super(); this.said = said; this.again = again; }

  /** Save this draft in a moment, after what is still being typed. */
  soon(w, ms = 1200) {
    if (w.dropped) return;
    this.add(w);
    clearTimeout(w.timer);
    w.timer = setTimeout(() => this.persist(w), ms);
  }

  async persist(w) {
    clearTimeout(w.timer);
    const ok = await w.save();
    if (w.dropped) return ok;
    if (ok) this.delete(w);
    else if (!w.stale) this.soon(w, this.again);
    this.said(w, ok);
    return ok;
  }

  /** Forget a draft that was sent, deleted or replaced. */
  drop(w) { w.dropped = true; clearTimeout(w.timer); this.delete(w); }
}

const base64 = file => new Promise((done, failed) => {
  const reader = new FileReader();
  reader.onload = () => done(reader.result.slice(reader.result.indexOf(',') + 1));
  reader.onerror = () => failed(reader.error);
  reader.readAsDataURL(file);
});

const button = (text, act, props) => {
  const node = el('button', {type: 'button', textContent: text, ...props});
  node.addEventListener('click', act);
  return node;
};
const field = (label, input) => el('label', {className: 'field'}, el('span', {textContent: label}), input);

export function mountMail(panel, setup) {
  document.head.append(el('link', {rel: 'stylesheet', href: 'mail.css'}));
  let box = null, folder = 'inbox', chosen = null, writing = null, view = null, lastRun, timer = 0, turn = 0;
  const unsaved = new Unsaved((w, ok) => { w.draw?.(); if (ok) look(); else drawList(); });
  const FOLDERS = {inbox: 'Inbox', drafts: 'Drafts', queue: 'Outbox', sent: 'Sent', older: 'Older', held: 'Held for others'};
  const EMPTY = {inbox: 'No mail received yet.', drafts: 'No drafts.', queue: 'Nothing is waiting to be sent.',
    sent: 'Nothing sent yet.', older: '', held: 'Nothing is held for others.'};

  const say = el('p', {className: 'said', role: 'status'});
  const tabs = el('div', {className: 'folders', role: 'group', ariaLabel: 'Folder'});
  const search = el('input', {type: 'search', placeholder: 'Search', ariaLabel: 'Search this folder'});
  const list = el('ul', {className: 'list'});
  const strip = el('div', {className: 'strip', hidden: true});
  const main = el('div', {className: 'open', tabIndex: -1});
  const run = runPanel({stopText: 'Stop the call'});
  panel.append(strip, el('div', {className: 'side'},
    el('div', {className: 'row'}, button('Write', () => write()), button('Call a gateway', () => call(), {className: 'primary'}),
      button('Refresh', () => look(true))), tabs, search, say, list), main);

  search.addEventListener('input', drawList);
  list.addEventListener('keydown', e => {
    const step = {ArrowDown: 1, ArrowUp: -1}[e.key];
    if (!step) return;
    const rows = [...list.querySelectorAll('button.item')], next = rows[rows.indexOf(document.activeElement) + step];
    if (next) { e.preventDefault(); next.focus(); }
  });
  panel.addEventListener('keydown', e => { if (e.key === 'Escape' && view) { e.preventDefault(); close(); } });

  const tell = (text, bad = false) => { say.textContent = text; say.classList.toggle('bad', bad); };
  /** Do one thing the station has to answer, and say so when it does not. */
  const doing = async (what, then) => {
    try { return await then(); } catch (e) { tell(`${what}: ${e.message}`, true); }
  };

  async function look(all = false) {
    clearTimeout(timer);
    const mine = ++turn;
    if (all || !box) tell(all ? 'Looking through every folder.' : 'Reading the mail.');
    const got = await doing('The mail was not read', () => ask('mail/box' + (all ? '?all=1' : '')));
    if (mine !== turn) return;
    if (got) { if (all || !box) tell(''); box = got; drawList(); if (view === 'call') drawBusy(); }
    if (!panel.hidden) timer = setTimeout(look, 60000);
  }

  // The list

  function drawList() {
    if (!box) return;
    if (folder === 'held' && !box.held || folder === 'older' && !box.older.length) folder = 'inbox';
    const left = [...unsaved].filter(w => w !== writing);
    const drafts = [...left.map(w => ({...w.fields, id: w.id, files: w.files, left: w})),
      ...box.drafts.filter(d => !left.some(w => w.id === d.id))];
    const unread = box.inbox.filter(r => r.unread).length;
    const badge = {inbox: unread && `${unread} new`, drafts: drafts.length, older: box.older.length, queue: box.queue.length, held: box.held?.rows.length};
    tabs.replaceChildren(...Object.entries(FOLDERS).filter(([name]) => name === 'held' ? box.held : name !== 'older' || box.older.length).map(([name, text]) =>
      button(badge[name] ? `${text} (${badge[name]})` : text, () => { folder = name; tell(''); drawList(); },
        {ariaPressed: String(name === folder)})));
    const focused = document.activeElement?.dataset?.key;
    const all = folder === 'held' ? box.held.rows : folder === 'drafts' ? drafts : box[folder], rows = matching(all, search.value);
    list.replaceChildren(...rows.map(item));
    if (folder === 'held') list.prepend(el('li', {className: 'none', textContent: box.held.status}));
    if (folder === 'older') list.prepend(el('li', {className: 'none', textContent: 'These are in a folder that no call sends from. Some may have been sent already.'}));
    if (!rows.length) list.append(el('li', {className: 'none', textContent: all.length ? 'Nothing matches.' : EMPTY[folder]}));
    if (focused) [...list.querySelectorAll('button.item')].find(b => b.dataset.key === focused)?.focus();
  }

  function item(r) {
    const key = `${folder}/${r.mid ?? r.id}${folder === 'held' ? r.recipient : ''}`;
    const who = folder === 'inbox' ? r.sender : folder === 'held' ? `For ${r.recipient}` : r.to || 'Nobody yet';
    const files = r.files?.length ?? r.files;
    const lines = [
      el('span', {className: 'who', textContent: who}),
      el('span', {className: 'when', textContent: r.left ? '' : r.date ?? r.saved ? local(r.date ?? r.saved) : size(r.size)}),
      el('span', {className: 'subject', textContent: r.subject || 'No subject'}),
      el('span', {className: 'note', textContent: folder === 'queue' ? r.broken ? '' : fate(r.last)
        : r.left ? `Not saved on the station yet. ${r.left.failed}`
        : folder === 'held' ? `From ${r.sender}, ${r.state}` : files ? count(files, 'attachment') : ''})];
    if (folder === 'held') return el('li', {className: 'item'}, ...lines);
    const node = button('', () => folder === 'drafts' ? r.left ? (leave(), compose(r.left)) : edit(r.id) : read(folder, r), {className: 'item'});
    node.append(...lines);
    node.dataset.key = key;
    node.classList.toggle('unread', !!r.unread);
    node.classList.toggle('doubt', doubtful(r.last) || !!r.left);
    if (r.unread) node.prepend(el('span', {className: 'new', textContent: 'New'}));
    if (key === chosen) node.setAttribute('aria-current', 'true');
    return el('li', {}, node);
  }

  // The open message, draft or call

  function show(name, ...children) {
    view = name;
    panel.classList.toggle('reading', !!name);
    main.replaceChildren(...[name ? button('Back to the list', close, {className: 'back'}) : null, ...children].filter(Boolean));
    if (name) main.focus({preventScroll: true});
    main.scrollTop = 0;
    drawStrip();
  }

  function close() {
    leave();
    chosen = null;
    show(null, el('p', {className: 'none', textContent: 'Choose a message, write one, or call a gateway.'}));
    drawList();
    list.querySelector('button.item')?.focus({preventScroll: true});
  }

  /** Close the draft that is open. What the station does not have yet goes on being saved. */
  function leave() {
    const left = writing;
    writing = null;
    if (left) left.draw = null;
    if (left && unsaved.has(left)) unsaved.persist(left);
  }

  async function read(from, row) {
    leave();
    const m = await doing('It cannot be opened', () => ask(`mail/message?box=${from}&mid=${encodeURIComponent(row.mid)}`));
    if (!m) return;
    chosen = `${from}/${row.mid}`;
    tell('');
    const head = (name, text) => text ? [el('dt', {textContent: name}), el('dd', {textContent: text})] : [];
    const act = el('div', {className: 'row'});
    if (from === 'inbox') act.append(button('Reply', () => respond(m.mid, false), {className: 'primary'}),
      button('Forward', () => respond(m.mid, true)));
    if (from === 'queue') {
      const {last} = row;
      act.append(button(doubtful(last) ? 'Send it again' : 'Send it',
        () => call({send: row.mid, mode: last?.mode, peer: last?.peer}), {className: 'primary'}));
      if (row.free) act.append(button('Change it', () => doing('It was not changed', async () => {
        const draft = await ask('mail/back', {mid: row.mid});
        look(); compose(draft);
      })));
    }
    show('message', el('h2', {textContent: m.subject || 'No subject'}),
      el('dl', {}, ...head('From', m.sender), ...head('To', m.to), ...head('Cc', m.cc), ...head('Date', m.date && local(m.date))),
      from === 'queue' ? el('p', {className: 'fate', textContent: fate(row.last) + '. '
        + (doubtful(row.last) ? setup.unconfirmed : '')}) : null, act,
      el('pre', {className: 'body', textContent: m.body}), files(m, from));
    drawList();
    if (row.unread) await doing('It was not marked as read', async () => { await ask('mail/read', {mid: m.mid}); row.unread = false; drawList(); });
  }

  const files = (m, from) => m.files.length ? el('ul', {className: 'files'}, ...m.files.map((f, n) => el('li', {},
    el('a', {href: `mail/file?box=${from}&mid=${encodeURIComponent(m.mid)}&n=${n}`, download: f.name,
      textContent: `Save ${f.name}`}), ` ${size(f.size)}`))) : null;

  // Writing

  const respond = (mid, forward) => doing('It was not started', async () => {
    const draft = await ask('mail/respond', {mid, forward});
    look(); compose(draft);
  });
  const write = () => { leave(); compose(null); };
  async function edit(id) {
    leave();
    const draft = await doing('It cannot be opened', () => ask(`mail/draft?id=${encodeURIComponent(id)}`));
    if (draft) compose(draft);
  }

  function compose(draft) {
    const mine = writing = draft instanceof Writing ? draft : new Writing(draft, ask);
    chosen = `drafts/${mine.id}`;
    const note = el('p', {className: 'said', role: 'status'}), cost = el('p', {className: 'cost'}), held = el('ul', {className: 'files'});
    const inputs = {to: el('input', {autocapitalize: 'off', autocomplete: 'off', spellcheck: false, placeholder: 'Callsign or email address; commas between'}),
      cc: el('input', {autocapitalize: 'off', autocomplete: 'off', spellcheck: false}), subject: el('input', {}),
      body: el('textarea', {rows: 12, ariaLabel: 'Message'})};
    const later = () => { unsaved.soon(mine); draw(); };
    let reading = Promise.resolve();
    for (const [name, input] of Object.entries(inputs)) {
      input.value = mine.fields[name];
      input.addEventListener('input', () => { mine.set(name, input.value); later(); });
    }
    const picker = el('input', {type: 'file', multiple: true, hidden: true});
    picker.addEventListener('change', () => {
      const chosenFiles = [...picker.files];
      picker.value = '';
      reading = reading.then(async () => {
        for (const file of chosenFiles) {
          try { mine.attach(file.name, await base64(file), file.size); later(); } catch { tell(`${file.name} cannot be read.`, true); }
        }
      });
    });
    const choices = el('div', {className: 'row'});

    function draw() {
      held.replaceChildren(...mine.files.map(f => el('li', {}, f.name, ` ${size(f.size)} `,
        button('Remove', () => { mine.detach(f); later(); }, {ariaLabel: `Remove ${f.name}`}))));
      const s = mine.saved;
      cost.textContent = s?.csize ? `${size(s.csize)} to send over the air (${size(s.size)} before it is compressed).`
        + (s.size > s.limit ? ` Winlink usually takes at most ${size(s.limit)} in one message.` : '')
        + (s.lost ? ` These characters will arrive as question marks: ${s.lost}` : '') : '';
      note.textContent = mine.stale ? mine.failed : mine.failed ? `Not saved yet: ${mine.failed}. It is kept on this page and tried again.` : mine.changed ? 'Saving…'
        : s ? 'Saved on the station.' : '';
      note.classList.toggle('bad', !!mine.failed);
      choices.replaceChildren(...mine.stale ? [
        button('Open the saved one', () => { unsaved.drop(mine); edit(mine.id); }),
        button('Keep this as a new draft', () => {
          const gone = mine.fork();
          unsaved.persist(mine);
          if (gone.length) tell(`Attach these again: ${gone.join(', ')}`, true);
        })]
        : mine.failed ? [button('Save it now', () => unsaved.persist(mine))] : []);
    }

    const queue = async thenCall => {
      if (!mine.saved && !mine.changed) { note.textContent = 'There is nothing in this message yet.'; return; }
      // Nothing more can be written into it from here until the station has answered.
      form.disabled = true;
      try {
        await reading;
        if (!await unsaved.persist(mine)) return;
        const {mid} = await ask('mail/queue', {id: mine.id, rev: mine.rev});
        unsaved.drop(mine);
        if (writing !== mine) { look(); return; }
        writing = null; folder = 'queue';
        await look();
        if (thenCall) return call({send: mid});
        close();
        tell('It is in the outbox. It goes out with the next call that sends mail.');
      } catch (e) { note.textContent = e.message; note.classList.add('bad'); } finally { form.disabled = false; }
    };
    let sure = false;
    const discard = button('Delete this draft', async () => {
      if (!sure) { sure = true; discard.textContent = 'Delete it for good'; return; }
      unsaved.drop(mine);
      await mine.line;
      if (mine.rev && !await doing('It was not deleted', () => ask('mail/discard', {id: mine.id, rev: mine.rev}).then(() => true))) {
        mine.dropped = false;
        if (mine.changed) later();
        return;
      }
      close(); look();
    });
    const form = el('fieldset', {},
      el('div', {className: 'form'}, field('To', inputs.to), field('Cc', inputs.cc), field('Subject', inputs.subject), inputs.body),
      held, el('div', {className: 'row'}, button('Attach a file', () => picker.click()), picker), cost, note, choices,
      el('div', {className: 'row'}, button('Put it in the outbox', () => queue(false), {className: 'primary'}),
        button('Put it in the outbox and call', () => queue(true)), discard));
    mine.draw = draw;
    show('write', el('h2', {textContent: 'Write'}), form);
    draw();
    drawList();
    (mine.fields.to ? inputs.body : inputs.to).focus();
    if (mine.fields.to) { inputs.body.setSelectionRange(0, 0); inputs.body.scrollTop = 0; }
  }

  // Calling

  let drawBusy = () => {}, reread = () => {};
  async function call({send, mode, peer} = {}) {
    leave();
    if (!box) await look();
    chosen = null;
    let bands = [], planned = 0;
    const modes = el('select', {}, ...setup.modes.map(m => el('option', {value: m.id, textContent: m.name})));
    const band = el('select', {}), what = el('select', {}), gateways = el('div', {className: 'gateways', role: 'radiogroup', ariaLabel: 'Gateway'});
    const password = el('input', {type: 'password', autocomplete: 'off', ariaDescription: 'Used for this call only and not saved.'}),
      secret = el('div', {}, field('Winlink password', password), el('small', {textContent: 'Used for this call only and not saved.'}));
    const plan = el('div', {className: 'plan', ariaLive: 'polite'}), note = el('p', {className: 'said', role: 'status'}), age = el('p', {className: 'row age'}), does = el('p'), busy = el('p', {className: 'fate'});
    const go = button('Choose a gateway', start, {className: 'primary', disabled: true});
    if (mode) modes.value = mode;
    const waiting = box?.queue.filter(r => !r.broken) ?? [];
    what.append(...waiting.length ? [el('option', {value: 'outbox', textContent: waiting.length > 1 ? `Send all ${waiting.length} waiting messages and receive` : 'Send the waiting message and receive'})] : [],
      ...(waiting.length > 1 ? waiting : []).map(r => el('option', {value: r.mid, textContent: `Send "${r.subject}" and receive`})),
      el('option', {value: '', textContent: 'Receive only'}));
    if (send && waiting.length > 1) what.value = send;
    let known = [], every = false;
    const picked = () => known.find(s => s.id === peer);
    drawBusy = () => {
      busy.textContent = watch.running ? `${watch.run.what} is running. Another call can start when it has ended.` : box?.busy ?? '';
      busy.hidden = !busy.textContent;
    };

    async function stations() {
      gateways.replaceChildren(el('p', {className: 'none', textContent: 'Looking through the station list.'}));
      secret.hidden = !setup.modes.find(m => m.id === modes.value).password;
      const asked = modes.value + band.value;
      const got = await ask(`mail/stations?mode=${modes.value}${band.value ? `&band=${band.value}` : ''}`).catch(e => ({error: e.message}));
      if (asked !== modes.value + band.value) return;
      if (got.error) return gateways.replaceChildren(el('p', {className: 'bad', textContent: `The station list was not read: ${got.error}`}));
      if (String(bands) !== String(got.bands)) {
        bands = got.bands;
        const was = band.value;
        band.replaceChildren(el('option', {value: '', textContent: 'Any band'}), ...bands.map(b => el('option', {value: b, textContent: `${b} m`})));
        band.value = bands.includes(+was) ? was : '';
      }
      known = got.stations;
      if (!picked()) peer = known[0]?.id;
      age.replaceChildren(...!got.listed || got.age > 14 ? [
        got.listed ? `This station list is ${got.age} days old.` : 'There is no station list for this mode yet.',
        button(got.listed ? 'Update it' : 'Get the list', update)] : []);
      choose();
    }

    async function update() {
      try {
        await ask('mail/refresh', {mode: modes.value});
        await watch.look();
      } catch (e) { warn(e.message); }
    }
    reread = () => {
      warn(watch.run.code ? `The list was not updated: ${watch.lines.at(-1) ?? 'no reason was given'}` : '');
      stations();
    };
    const warn = text => { note.textContent = text; note.classList.toggle('bad', !!text); };

    function choose() {
      const fresh = known.length > 0 && known.every(s => !s.called);
      const at = known.findIndex(s => s.id === peer), shown = every ? known : known.slice(0, Math.max(8, at + 1));
      gateways.replaceChildren(...fresh ? [el('p', {className: 'none', textContent:
        'The likeliest to answer are first, then the nearest.'})] : [], ...shown.map((s, i) => {
        const radio = el('input', {type: 'radio', name: 'gateway', value: s.id, checked: s.id === peer});
        radio.addEventListener('change', () => { peer = s.id; preview(); });
        return el('label', {className: 'gateway'}, radio, el('b', {textContent: s.call}),
          el('span', {textContent: `${s.band_m} m, ${(s.dial_hz / 1000).toFixed(1)} kHz${s.qth ? `, ${s.qth}` : ''}`}),
          el('small', {textContent: fresh ? s.why
            : `${i ? '' : 'Best chance now. '}Chance of an answer: ${s.chance} (${s.why}).`}));
      }), known.length > shown.length ? button(`Show all ${known.length}`, () => { every = true; choose(); }) : '');
      if (!known.length) gateways.append(el('p', {className: 'none', textContent: 'No listed gateway fits this band, your licence and the hour.'}));
      preview();
    }

    async function preview() {
      const mine = ++planned, s = picked();
      go.disabled = true;
      go.textContent = s ? `Call ${s.call} on ${s.band_m} m` : 'Choose a gateway';
      plan.replaceChildren();
      does.textContent = '';
      if (!s) return;
      plan.append(el('p', {className: 'none', textContent: 'Making the plan. Nothing is sent.'}));
      const got = await ask('mail/plan', {mode: modes.value, peer, send: what.value}).catch(e => ({error: e.message}));
      if (mine !== planned) return;
      plan.replaceChildren(...got.error ? [el('p', {className: 'bad', textContent: `There is no plan: ${got.error}`})] : [
        ...got.said.slice(1).map(text => el('p', {textContent: text})),
        got.ready ? '' : el('p', {className: 'bad', textContent: 'The plan reports a problem. Read it before you call.'}),
        el('details', {open: !got.ready}, el('summary', {textContent: 'The whole plan'}), el('pre', {textContent: got.detail}))]);
      does.textContent = got.said?.[0] ?? '';
      go.disabled = false;
    }

    async function start() {
      go.disabled = true;
      warn('');
      note.textContent = 'Starting the call.';
      try {
        await ask('mail/call', {mode: modes.value, peer, send: what.value, password: password.value});
        note.textContent = '';
        password.value = '';
        await watch.look();
        progress();
      } catch (e) { warn(e.message); go.disabled = false; }
    }

    modes.addEventListener('change', stations);
    band.addEventListener('change', stations);
    what.addEventListener('change', preview);
    const receive = setup.transmit ? null : el('p', {className: 'fate', textContent: setup.receive_only});
    show('call', el('h2', {textContent: 'Call a gateway'}), busy, receive,
      el('div', {className: 'form'}, field('What to do', what), field('Mode', modes), field('Band', band), secret),
      age, gateways, plan, el('div', {className: 'go'}, does, note, go));
    drawBusy();
    drawList();
    stations();
  }

  const progress = () => { leave(); chosen = null; show('run', run.root); drawList(); };

  function drawStrip() {
    const r = watch.run;
    strip.hidden = !watch.running || view === 'run';
    if (strip.hidden) return;
    strip.replaceChildren(el('b', {textContent: `${r.what}: ${standing(r)}`}), button('Show it', progress),
      button(r.stopping ? 'End it now' : 'Stop', () => { progress(); run.stop(); }, {className: 'stop'}));
  }

  run.follow();
  watch.addEventListener('change', () => {
    drawStrip();
    drawBusy();
    const key = watch.run && `${watch.run.id} ${watch.run.ended}`;
    if (lastRun !== undefined && key !== lastRun && watch.run?.ended != null) {
      look();
      if (view === 'call' && watch.run.kind === 'peers') reread();
    }
    lastRun = key;
  });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !panel.hidden) look(); });
  addEventListener('beforeunload', e => { if (unsaved.size) { [...unsaved].forEach(w => unsaved.persist(w)); e.preventDefault(); } });
  show(null, el('p', {className: 'none', textContent: 'Choose a message, write one, or call a gateway.'}));
  return {open: () => look()};
}
