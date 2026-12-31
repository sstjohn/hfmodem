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

/** What became of a message in the outbox, for the person who wrote it. */
export function fate(last) {
  if (!last) return 'Waiting to be sent';
  const by = `${last.call} on ${local(last.at)}`;
  return {
    unconfirmed: `May have arrived at ${by}`,
    unknown: `May have been sent to ${by}`,
    held: `Already held by ${by}`,
    sent: `Taken by ${by}`,
  }[last.fate] ?? `Not taken by ${by}`;
}

const systems = {rp: 'RadioPost', wl: 'Winlink'};

/** One word for who can read a Reticulum contact, then what it means. */
export const spellContact = (word, help) => word[0].toUpperCase() + word.slice(1) + '. ' + help[word];

const service = row => row.form === 'internet' ? 'Internet' : systems[row.system];

export function related(box, current) {
  if (current.form !== 'internet' || !current.thread) return [];
  return [...box.inbox, ...box.queue].filter(r =>
    r.thread === current.thread && r.copy !== current.copy && r.personal && r.form === 'internet')
    .sort((a, b) => a.copy - b.copy);
}

export function recipients(draft) {
  const rows = ['to', 'cc'].flatMap(role => draft[role].split(',').map(s => s.trim()).filter(Boolean).map(value => {
    if (draft.reply && draft.system === 'rp') {
      const [name, office] = value.split('@');
      return {role, net: 'rp', value: name, office};
    }
    const net = value.includes('@') ? 'email' : draft.explicit ? draft.system : '';
    return {role, value, net, office: ''};
  }));
  return rows.length ? rows : [{role: 'to', value: '', net: '', office: ''}];
}

export const matching = (rows, words) => {
  const wanted = words.toLowerCase().split(/\s+/).filter(Boolean);
  return rows.filter(r => {
    const text = [service(r), r.sender, r.to, r.cc, r.subject, r.date, r.state, r.station].join(' ').toLowerCase();
    return wanted.every(w => text.includes(w));
  });
};

const NAMES = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
const newName = () => Array.from(crypto.getRandomValues(new Uint8Array(12)), n => NAMES[n % NAMES.length]).join('');

/** One draft being written: its changes go to the station one save at a time, the newest last. */
export class Writing {
  constructor(draft, send) {
    Object.assign(this, {id: draft?.id ?? newName(), rev: draft?.rev ?? 0, by: newName(), files: [...draft?.files ?? []]});
    this.fields = Object.fromEntries(['to', 'cc', 'subject', 'body', 'system'].map(k => [k, draft?.[k] ?? '']));
    if (draft?.recipients) this.fields.recipients = structuredClone(draft.recipients);
    if (draft?.reply) this.fields.reply = draft.reply;
    this.fields.explicit = !!draft?.system && draft.explicit !== false;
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
  const FOLDERS = {inbox: 'Inbox', queue: 'Outbox', held: 'Held', drafts: 'Drafts', older: 'Older'};
  const EMPTY = {inbox: 'No mail received yet.', drafts: 'No drafts.', queue: 'Nothing is waiting to be sent.',
    older: '', held: 'Nothing is held for others.'};

  const say = el('p', {className: 'said', role: 'status'});
  const notices = el('p', {className: 'said', role: 'status'});
  const accounts = () => box?.systems ?? setup.systems;
  const selector = value => {
    const available = accounts();
    const select = el('select', {}, el('option', {value: '', textContent: available.length ? 'Choose a system' : 'No account set up'}),
      ...available.map(id => el('option', {value: id, textContent: systems[id]})));
    select.value = value || (available.length === 1 ? available[0] : '');
    return select;
  };
  const reticulum = button('Reticulum', reticulumMail, {hidden: true});
  const internet = button('Internet mail', internetMail, {hidden: true});
  const tabs = el('div', {className: 'folders', role: 'group', ariaLabel: 'Folder'});
  const search = el('input', {type: 'search', placeholder: 'Search by network, name or subject', ariaLabel: 'Search this folder'});
  const list = el('ul', {className: 'list'});
  const strip = el('div', {className: 'strip', hidden: true});
  const main = el('div', {className: 'open', tabIndex: -1});
  const run = runPanel({stopText: 'Stop the call'});
  panel.append(strip, el('div', {className: 'side'},
    el('div', {className: 'row'}, button('Write', () => write()), button('Plan a call', () => routes(), {className: 'primary'}),
      internet, reticulum, button('Refresh', () => look(true))), tabs, search, notices, say, list), main);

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
    const got = await doing('The mail was not read', () => ask('mail/room'));
    if (mine !== turn) return;
    if (got) { if (all || !box) tell(''); box = got; Object.assign(systems, box.networks); drawList(); if (view === 'call') drawBusy(); }
    if (!panel.hidden) timer = setTimeout(look, 60000);
  }

  // The list

  function drawList() {
    if (!box) return;
    internet.hidden = !box.internet;
    reticulum.hidden = !box.lx;
    notices.textContent = (box.notes ?? []).join(' ');
    if (folder === 'older' && !box.older.length) folder = 'inbox';
    const left = [...unsaved].filter(w => w !== writing);
    const drafts = [...left.map(w => ({...w.fields, id: w.id, files: w.files, left: w})),
      ...box.drafts.filter(d => !left.some(w => w.id === d.id))];
    const unread = box.inbox.filter(r => r.unread).length;
    const queue = box.queue_incomplete ? 'some mail cannot be shown' : box.queue.length;
    const badge = {inbox: unread && `${unread} new`, drafts: drafts.length, older: box.older.length, queue, held: box.held.length};
    const focusedFolder = tabs.contains(document.activeElement) && document.activeElement.value;
    tabs.replaceChildren(...Object.entries(FOLDERS).filter(([name]) => name !== 'older' || box.older.length).map(([name, text]) =>
      button(badge[name] ? `${text} (${badge[name]})` : text, () => { folder = name; tell(''); drawList(); },
        {ariaPressed: String(name === folder), value: name})));
    if (focusedFolder) tabs.querySelector(`[value="${focusedFolder}"]`)?.focus();
    const focused = document.activeElement?.dataset?.key;
    const all = folder === 'drafts' ? drafts : box[folder], rows = matching(all, search.value);
    list.replaceChildren(...rows.map(item));
    if (folder === 'held' && box.held_status) list.prepend(el('li', {className: 'none', textContent: box.held_status}));
    if (folder === 'older') list.prepend(el('li', {className: 'none', textContent: 'These are in a folder that no call sends from. Some may have been sent already.'}));
    if (!rows.length && !(folder === 'queue' && box.queue_incomplete && !all.length))
      list.append(el('li', {className: 'none', textContent: all.length ? 'Nothing matches.' : EMPTY[folder]}));
    if (focused) [...list.querySelectorAll('button.item')].find(b => b.dataset.key === focused)?.focus();
  }

  const keyOf = (r, from = folder) => from + '/' + (r.copy ?? r.mid ?? r.id);

  function item(r) {
    const key = keyOf(r);
    const who = folder === 'inbox' ? r.sender : r.to || 'Nobody yet';
    const files = r.files?.length ?? r.files;
    const detail = r.out ? ['#' + r.copy, r.state, r.contact, r.delivery, r.station, r.state === 'Delivered' && r.why, 'Sent as ' + (r.sent_as || r.sender)].filter(Boolean).join(' · ')
      : r.left ? 'Not saved on the station yet. ' + r.left.failed
      : [service(r), r.contact, r.proof, files ? count(files, 'attachment') : ''].filter(Boolean).join(' · ');
    const lines = [
      el('span', {className: 'who', textContent: who}),
      el('span', {className: 'when', textContent: r.left ? '' : r.date ?? r.saved ? local(r.date ?? r.saved) : ''}),
      el('span', {className: 'subject', textContent: r.subject || 'No subject'}),
      el('span', {className: 'note', textContent: detail})];
    const node = button('', () => folder === 'drafts' ? r.left ? (leave(), compose(r.left)) : edit(r.id) : read(folder, r), {className: 'item'});
    node.append(...lines);
    node.dataset.key = key;
    node.classList.toggle('unread', !!r.unread);
    node.classList.toggle('doubt', r.state === 'May have arrived' || r.state === 'May have been sent' || !!r.left);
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
    const back = chosen;
    leave();
    chosen = null;
    show(null, el('p', {className: 'none', textContent: 'Choose a message, write one, or plan a call.'}));
    drawList();
    const items = [...list.querySelectorAll('button.item')];
    (items.find(n => n.dataset.key === back) ?? items[0] ?? tabs.querySelector('[aria-pressed=true]')).focus();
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
    const ref = row.copy ? 'copy=' + row.copy : 'box=older&system=wl&mid=' + encodeURIComponent(row.mid);
    const m = await doing('It cannot be opened', () => ask('mail/message?' + ref));
    if (!m) return;
    chosen = keyOf(row, from);
    tell('');
    const head = (name, text) => text ? [el('dt', {textContent: name}), el('dd', {textContent: text})] : [];
    const act = el('div', {className: 'row'}), note = el('p', {role: 'alert', className: 'said bad'});
    if (from === 'inbox') act.append(button('Reply', () => respond(m, false), {className: 'primary'}),
      button('Forward', () => respond(m, true)));
    if (m.pending) act.append(button('Show the plan', () => routes(m.copy), {className: 'primary'}));
    for (const action of [m.retry && 'Retry', !m.queued && (m.pending || m.retry) && 'Withdraw'].filter(Boolean)) {
      const change = button(action, async () => {
        const warning = m.form === 'rp' ? ' Other waiting recipients get a new message and may receive a second copy.' : '';
        if (action === 'Withdraw' && !confirm('Stop offering this copy? A copy already received cannot be recalled.' + warning)) return;
        change.disabled = true;
        try {
          const result = await ask('mail/change', {copy: m.copy, action: action.toLowerCase()});
          if (act.isConnected) close();
          await look();
          tell('Copy ' + m.copy + (action === 'Retry' ? ' queued again.' : ' withdrawn.') + (result?.note ? ' ' + result.note : ''));
        } catch (e) { change.disabled = false; note.textContent = e.message; }
      });
      act.append(change);
    }
    const attempts = (m.attempts ?? []).map(a => el('li', {textContent: [
      local(a.at), a.station, a.mode?.toUpperCase(), a.hz && a.hz + ' Hz', a.outcome, a.delivery, a.sent_as, size(a.bytes), a.detail
    ].filter(Boolean).join(' · ')}));
    const thread = related(box, m);
    const signed = m.signature?.startsWith('Signed by ');
    show('message', el('h2', {textContent: m.subject || 'No subject'}),
      el('dl', {}, ...head('From', service(m) + ' · ' + m.sender), ...head(m.out && m.role === 'cc' ? 'Cc' : 'To', m.to),
        ...head('Cc', m.cc), ...head('Sent as', m.sent_as), ...head('Contact', m.contact && m.contact + '. ' + m.contact_help), ...head('Delivery', m.delivery), ...head('Date', local(m.date)), ...head('Sender', signed ? '' : m.proof),
        ...head('Signature', m.signature)),
      m.out ? el('p', {className: 'fate', textContent: ['Copy ' + m.copy, m.state, m.station, m.why].filter(Boolean).join(' · ')}) : null,
      act, note,
      thread.length ? el('details', {}, el('summary', {textContent: 'In this thread (' + thread.length + ')'}),
        ...thread.map(r => button(local(r.date) + ' · ' + (r.out ? 'To ' + r.to : r.sender) + ' · ' + r.subject,
          () => read(r.out ? 'queue' : 'inbox', r)))) : null,
      m.out ? el('section', {}, el('h3', {textContent: 'Attempts'}),
        attempts.length ? el('ol', {className: 'attempts'}, ...attempts) : el('p', {className: 'none', textContent: 'No attempts recorded.'})) : null,
      m.personal === false ? null : el('pre', {className: 'body', textContent: m.body}),
      m.files?.length ? el('ul', {className: 'files'}, ...m.files.map((f, n) => el('li', {},
        el('a', {href: 'mail/file?' + ref + '&n=' + n, download: f.name, textContent: 'Save ' + f.name}), ' ' + size(f.size)))) : null,
      ...(m.held ?? []).map(f => el('p', {textContent: 'Held at the post office · ' + f.name + ' (' + size(f.size) + ')'})));
    drawList();
    if (signed) row.proof = 'Signed';
    if (m.unread) await doing('It was not marked as read', async () => {
      await ask('mail/read', {copy: m.copy}); row.unread = false; drawList();
    });
  }

  function reticulumMail() {
    leave();
    const {address, name, dial, via, node, held, heard, answers, help} = box.lx;
    const contact = spellContact(answers, help);
    const result = el('p', {role: 'status'});
    const action = (label, operation) => button(label, async () => {
      const warning = operation === 'backup' ? 'Save a private copy on this station?'
        : label + ' at ' + dial + ' Hz USB?' + (operation === 'kiss' ? ' A local client can transmit.' : ' ' + contact)
          + (operation === 'collect' && answers === 'open' ? ' Collected mail stays private. Its writers have not been told.' : '');
      if (!confirm(warning)) return;
      try {
        const answer = await ask('mail/lx', {action: operation, address, dial, via, confirmed: true});
        if (answer.path) result.textContent = 'Private backup saved at ' + answer.path;
        else { await watch.look(); progress(); }
      } catch (e) { result.textContent = e.message; }
    });
    const entries = heard.map(r => {
      const field = el('input', {value: r.name, ariaLabel: 'Address book name'});
      const add = button('Add to book', async () => {
        try {
          await ask('mail/lx', {action: 'add', address: r.address, name: field.value});
          add.disabled = true;
          result.textContent = 'Saved ' + r.address;
          await look();
        } catch (e) { result.textContent = e.message; }
      });
      return el('li', {}, r.address, r.open ? ' Open' : '', r.node ? ' Post office ' + r.name : el('div', {className: 'row'}, field, add));
    });
    show('reticulum', el('h2', {textContent: 'Reticulum'}), el('p', {}, name + ' · ' + address), el('p', {}, contact),
      action('Back up identity', 'backup'), node ? el('p', {}, 'Post office ' + node) : null,
      ...held.map(r => el('p', {}, r.address + ' · ' + count(r.count, 'sealed copy', 'sealed copies'))),
      dial ? el('p', {}, 'MODEM73 O17 · ' + dial + ' Hz USB') : el('p', {}, 'Set dial_hz under [mail.lx] to call.'),
      dial ? el('div', {className: 'row'}, action('Announce', 'announce'), action('Listen', 'listen'),
        via ? action('Collect from ' + via, 'collect') : null, action('Open local KISS port 8001', 'kiss')) : null,
      result, el('h3', {}, 'Heard'), el('ul', {}, ...entries));
  }

  function internetMail() {
    leave();
    const account = box.internet;
    const error = el('p', {role: 'alert', className: 'said bad'});
    const action = (label, name) => button(label, async () => {
      if (!confirm(account + '\n\n' + label + '?')) return;
      try {
        await ask('mail/internet', {account, action: name, confirmed: true});
        await watch.look(); progress();
      } catch (e) { error.textContent = e.message; }
    });
    show('internet', el('h2', {textContent: 'Internet mail'}), el('pre', {textContent: account}),
      el('div', {className: 'row'}, action('Check logins', 'check'), action('Send and collect', 'exchange'),
        action('Send and collect including older mail', 'older')), error);
  }

  async function routes(copy) {
    leave();
    const plans = el('div', {className: 'plans'}), status = el('p', {role: 'status', textContent: 'Checking routes…'});
    show('plan', el('h2', {textContent: 'Mail plan'}), status, plans,
      el('div', {className: 'row'}, button('Call a gateway', () => call())));
    try {
      const got = await ask('mail/routes', {copy});
      status.textContent = got.plans.length ? 'One call can exchange all waiting mail on that service.' : 'No mail waiting.';
      for (const p of got.plans) {
        const [first, ...rest] = p.steps, key = p.key;
        const error = el('p', {role: 'alert', className: 'said bad'});
        const password = p.password ? el('input', {type: 'password', autocomplete: 'off'}) : null;
        const go = button(p.internet ? 'Send and collect' : 'Call ' + p.station, async () => {
          if (!confirm(first + '\n\nExchange waiting mail on this service?')) return;
          go.disabled = true;
          try {
            await ask('mail/exchange', {copy: p.copy, key, confirmed: true, password: password?.value});
            if (password) password.value = '';
            await watch.look(); progress();
          } catch (e) { error.textContent = e.message; go.disabled = false; }
        }, {className: 'primary'});
        const receive = key && !p.office && !p.internet && !setup.transmit;
        plans.append(el('section', {className: 'plan'},
          el('h3', {textContent: 'Copy ' + p.copy + ' · ' + p.to + ' · ' + p.state}),
          el('p', {textContent: p.subject}), el('p', {className: 'fate', textContent: first || 'No route available.'}),
          rest.length ? el('details', {}, el('summary', {textContent: 'Other routes (' + rest.length + ')'}),
            ...rest.map(textContent => el('p', {textContent}))) : null,
          !receive && password ? field('Winlink password', password) : null,
          receive ? el('p', {textContent: setup.receive_only}) : key ? el('div', {className: 'row'}, go) : null, error));
      }
    } catch (e) { status.textContent = e.message; }
  }

  // Writing

  const respond = ({copy}, forward) => doing('It was not started', async () => {
    const draft = await ask('mail/respond', {copy, forward});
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
    const rows = mine.fields.recipients ??= recipients(mine.fields);
    if (!rows.length) rows.push({role: 'to', value: '', net: '', office: ''});
    const legacy = mine.fields.system !== 'room' && mine.saved?.reply;
    const locked = !!mine.saved?.reply;
    if (!legacy) mine.fields.system = 'room';
    const addresses = el('div', {className: 'addresses'});
    const offices = el('datalist', {id: 'knownOffices'}, ...(box?.offices ?? []).map(value => el('option', {value})));
    function address(row) {
      const via = el('select', {disabled: locked},
        el('option', {value: '', textContent: 'Choose a network'}),
        ...Object.entries(box?.networks ?? systems).map(([value, textContent]) => el('option', {value, textContent})));
      via.value = row.net;
      const place = el('div', {className: 'form'});
      const remove = button('Remove ' + (row.role === 'to' ? 'To' : 'Cc'), () => {
        rows.splice(rows.indexOf(row), 1); group.remove(); later(); addresses.querySelector('select').focus();
      });
      const group = el('div', {className: 'recipient'}, field('Network', via), place,
        rows.indexOf(row) > 0 && !locked ? remove : null);
      const input = (name, key) => {
        const control = el('input', {value: row[key], disabled: locked, spellcheck: false, autocomplete: 'off', autocapitalize: 'off'});
        if (key === 'office') control.setAttribute('list', offices.id);
        control.addEventListener('input', () => { row[key] = control.value; later(); });
        return field(name, control);
      };
      function fields() {
        place.replaceChildren();
        if (!row.net) return;
        const label = row.role === 'to' ? 'To' : 'Cc';
        if (row.net === 'rp') place.append(input('Office', 'office'));
        if (row.net === 'lx' && !locked && box?.lx?.cards.length) {
          const select = el('select', {}, el('option', {value: '', textContent: 'Choose a saved mailbox'}),
            ...box.lx.cards.map(c => el('option', {value: c.address.slice(3), textContent: c.name + ' · ' + c.address})));
          select.addEventListener('change', () => { row.value = select.value; fields(); later(); });
          place.append(field('Address book', select));
        }
        const name = row.net === 'rp' ? 'name' : row.net === 'email' ? 'address' : row.net === 'lx' ? '32 hex digits' : 'callsign';
        place.append(input(label + ' ' + name, 'value'));
        if (row.net === 'lx' && box?.lx) {
          const crossing = el('small', {ariaLive: 'polite'});
          const spell = () => {
            const {contacts, contact, help} = box.lx;
            crossing.textContent = spellContact(contacts['lx:' + row.value.trim().toLowerCase()] ?? contact, help);
          };
          place.oninput = spell;
          spell();
          place.append(crossing);
        }
        if (row.net === 'email' && !locked) place.append(el('small', {textContent: box?.via
          ? 'Via ' + (box.via === 'internet' ? 'Internet' : systems[box.via]) : 'Set email_via under [mail] in the station file.'}));
      }
      via.addEventListener('change', () => { row.net = via.value; fields(); later(); });
      fields();
      addresses.append(group);
      return via;
    }
    rows.forEach(address);
    function add(role) {
      const row = {role, net: '', value: '', office: ''};
      rows.push(row); address(row).focus(); later();
    }
    const note = el('p', {className: 'said', role: 'status'}), cost = el('p', {className: 'cost'}), held = el('ul', {className: 'files'});
    const inputs = {subject: el('input', {}),
      body: el('textarea', {rows: 12, ariaLabel: 'Message'})};
    const later = () => { mine.changed = true; missing.textContent = ''; unsaved.soon(mine); draw(); };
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
    const missing = el('p', {className: 'said bad', role: 'alert'});

    function draw() {
      held.replaceChildren(...mine.files.map(f => el('li', {}, f.name, ` ${size(f.size)} `,
        button('Remove', () => { mine.detach(f); later(); }, {ariaLabel: `Remove ${f.name}`}))));
      const s = mine.saved;
      chosen = keyOf(mine, 'drafts');
      const textOnly = rows.some(r => (box?.text_only ?? []).includes(r.net === 'email' ? box?.via : r.net));
      cost.textContent = [textOnly && mine.files.length ? 'Text-only copies list omitted files in the message.' : '',
        ...(s?.held ?? [])].filter(Boolean).join(' ');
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
      const empty = rows.findIndex(row => !row.net);
      if (empty !== -1) {
        missing.textContent = 'Choose a network for each recipient.';
        addresses.querySelectorAll('select')[empty].focus();
        return;
      }
      if (!mine.saved && !mine.changed) { note.textContent = 'There is nothing in this message yet.'; return; }
      // Nothing more can be written into it from here until the station has answered.
      form.disabled = true;
      try {
        await reading;
        if (mine.saved && mine.saved.system !== mine.fields.system) mine.changed = true;
        if (!await unsaved.persist(mine)) return;
        const {notes} = await ask('mail/queue', {id: mine.id, rev: mine.rev});
        unsaved.drop(mine);
        if (writing !== mine) { look(); return; }
        writing = null; folder = 'queue';
        await look();
        if (thenCall) return routes();
        close();
        tell(['In the outbox.', ...notes ?? []].join(' '));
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
    const form = el('fieldset', {className: 'letter'},
      addresses, offices, locked ? null : el('div', {className: 'row'}, button('Add To', () => add('to')), button('Add Cc', () => add('cc'))),
      el('div', {className: 'form'}, field('Subject', inputs.subject), inputs.body),
      held, el('div', {className: 'row'}, button('Attach a file', () => picker.click()), picker), cost, note, choices,
      el('div', {className: 'row'}, missing, button('Put it in the outbox', () => queue(false), {className: 'primary'}),
        button('Queue and show the plan', () => queue(true)), discard));
    mine.draw = draw;
    show('write', el('h2', {textContent: 'Write'}), form);
    draw();
    drawList();
    (locked ? inputs.body : addresses.querySelector('select')).focus();
    inputs.body.setSelectionRange(0, 0);
  }

  // Calling

  let drawBusy = () => {}, reread = () => {};
  function postOptions(what) {
    const receive = el('select', {}, el('option', {value: '', textContent: 'Receive waiting mail'}),
      el('option', {value: 'check', textContent: 'List waiting mail'}),
      el('option', {value: 'fetch', textContent: 'Fetch by ID'}));
    const size = el('input', {value: '4k', maxLength: 6});
    const ids = el('input', {placeholder: 'IDs separated by spaces'});
    const bytes = field('Noise size (bytes or k)', size), fetch = field('RadioPost IDs', ids);
    const update = () => {
      bytes.hidden = what.value !== 'noise';
      fetch.hidden = receive.value !== 'fetch';
    };
    const append = () => {
      for (const [value, textContent] of [['again', 'Retry unfinished mail'], ['delivery', 'Delivery test'],
        ['long', 'Long test'], ['noise', 'Noise test']]) what.append(el('option', {value, textContent}));
      const files = new Map(box.queue.filter(r => r.form === 'wl' && r.pending && r.personal).map(r => [r.mid, r]));
      for (const [mid, row] of files) what.append(el('option', {value: mid,
        textContent: `Send a copy of "${row.subject}" and keep the Winlink original queued`}));
      update();
    };
    what.addEventListener('change', update);
    receive.addEventListener('change', update);
    return {append, update, fields: [bytes, field('Receive', receive), fetch], inputs: [size, receive, ids],
      options: () => ({send: what.value === 'noise' ? 'noise:' + size.value : what.value,
        check: receive.value === 'check', fetch: receive.value === 'fetch' ? ids.value.trim() : undefined})};
  }

  function directCall() {
    const what = el('select', {}, el('option', {value: 'outbox', textContent: 'Send waiting mail'}));
    const options = postOptions(what);
    options.append();
    const mode = el('select', {}, ...setup.direct.map(id => el('option', {value: id, textContent: id.toUpperCase()})));
    const direct = el('input', {autocomplete: 'off', spellcheck: false, maxLength: 20});
    const kind = el('select', {}, el('option', {value: 'auto', textContent: 'Personal and office mail'}),
      el('option', {value: 'station', textContent: 'Signed direct answer only'}));
    const note = el('p', {className: 'said', role: 'status'});
    const plan = el('div', {className: 'plan'});
    let ready;
    const reset = () => { ready = null; plan.replaceChildren(); note.textContent = ''; go.textContent = 'Show the plan'; };
    const go = button('Show the plan', async () => {
      go.disabled = true;
      try {
        if (ready) {
          if (!confirm('Exchange waiting mail with ' + ready.direct + '?')) return;
          await ask('mail/call', ready);
          await watch.look();
          progress();
          return;
        }
        const request = {system: 'rp', mode: mode.value, direct: direct.value.trim(), ...options.options()};
        if (kind.value === 'station') request.gateway = false;
        form.disabled = true;
        const got = await ask('mail/plan', request);
        plan.replaceChildren(el('p', {textContent: got.said[0]}), el('pre', {textContent: got.detail}));
        if (got.ready && setup.transmit) {
          ready = request;
          go.textContent = `Call ${request.direct}`;
        }
      } catch (e) { note.textContent = e.message; }
      finally { go.disabled = form.disabled = false; }
    }, {className: 'primary'});
    const form = el('fieldset', {className: 'form'}, field('Mode', mode), field('Callsign', direct), field('Call', kind),
      field('What to send', what), ...options.fields);
    form.addEventListener('input', reset);
    show('call', el('h2', {textContent: 'RadioPost on the current frequency'}),
      el('p', {textContent: setup.transmit ? 'Use a running modem on this station.' : setup.receive_only}),
      form, plan, note, el('div', {className: 'row'}, go, button('Listed gateways', () => call({system: 'rp'}))));
    direct.focus();
  }

  async function call({system, send, mode, peer} = {}) {
    leave();
    if (!box) await look();
    chosen = null;
    const via = selector(system);
    if (!via.value) {
      show('call', el('h2', {textContent: 'Call a gateway'}), field('System', via),
        accounts().length ? null : el('p', {textContent: setup.start}));
      via.addEventListener('change', () => { if (via.value) call({system: via.value}); });
      via.focus();
      return;
    }
    system = via.value;
    const post = system === 'rp';
    via.addEventListener('change', () => call({system: via.value}));
    let bands = [], planned = 0;
    const modes = el('select', {}, ...setup.modes.map(m => el('option', {value: m.id, textContent: m.name})));
    const band = el('select', {}), what = el('select', {}), gateways = el('div', {className: 'gateways', role: 'radiogroup', ariaLabel: 'Gateway'});
    const password = el('input', {type: 'password', autocomplete: 'off', ariaDescription: 'Used for this call only and not saved.'}),
      secret = el('div', {}, field('Winlink password', password), el('small', {textContent: 'Used for this call only and not saved.'}));
    const plan = el('div', {className: 'plan', ariaLive: 'polite'}), note = el('p', {className: 'said', role: 'status'}), age = el('p', {className: 'row age'}), does = el('p'), busy = el('p', {className: 'fate'});
    const go = button('Choose a gateway', start, {className: 'primary', disabled: true});
    if (mode) modes.value = mode;
    const waiting = [...new Map(box.queue.filter(r => r.form === system && r.pending && r.personal)
      .map(r => [r.mid, r])).values()];
    if (!post) what.append(...waiting.length ? [el('option', {value: 'outbox', textContent: waiting.length > 1 ? `Send all ${waiting.length} waiting messages and receive` : 'Send the waiting message and receive'})] : [],
      ...(waiting.length > 1 ? waiting : []).map(r => el('option', {value: r.mid, textContent: `Send "${r.subject}" and receive`})),
      el('option', {value: '', textContent: 'Receive only'}));
    if (send && waiting.length > 1) what.value = send;
    const options = post ? postOptions(what) : null;
    const request = () => ({system, mode: modes.value, peer, ...(options?.options() ?? {send: what.value})});
    let known = [], every = false;
    const picked = () => known.find(s => s.id === peer);
    drawBusy = () => {
      busy.textContent = watch.running ? `${watch.run.what} is running. Another call can start when it has ended.` : box?.busy ?? '';
      busy.hidden = !busy.textContent;
    };

    async function stations() {
      gateways.replaceChildren(el('p', {className: 'none', textContent: 'Looking through the station list.'}));
      go.disabled = true;
      planned++;
      if (post) {
        const before = what.value;
        what.replaceChildren(el('option', {value: 'outbox', textContent: 'Send the RadioPost outbox and receive'}));
        if (modes.value === 'vara') {
          what.append(el('option', {value: '', textContent: 'Receive only'}));
          if (before === '' && !waiting.length && !send) what.value = '';
        }
        options.append();
        if (before) what.value = before;
        options.update();
      }
      secret.hidden = post || !setup.modes.find(m => m.id === modes.value).password;
      const asked = modes.value + band.value;
      const got = await ask(`mail/stations?system=${system}&mode=${modes.value}${band.value ? `&band=${band.value}` : ''}`).catch(e => ({error: e.message}));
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
      const got = await ask('mail/plan', request()).catch(e => ({error: e.message}));
      if (mine !== planned) return;
      plan.replaceChildren(...got.error ? [el('p', {className: 'bad', textContent: `There is no plan: ${got.error}`})] : [
        ...got.said.slice(1).map(text => el('p', {textContent: text})),
        got.ready ? '' : el('p', {className: 'bad', textContent: 'The plan reports a problem. Read it before you call.'}),
        el('details', {open: !got.ready}, el('summary', {textContent: 'The whole plan'}), el('pre', {textContent: got.detail}))]);
      does.textContent = got.said?.[0] ?? '';
      go.disabled = !got.ready || !setup.transmit;
    }

    async function start() {
      if (!confirm(does.textContent + '\n\nStart this call?')) return;
      go.disabled = true;
      warn('');
      note.textContent = 'Starting the call.';
      try {
        await ask('mail/call', {...request(), ...(post ? {} : {password: password.value})});
        note.textContent = '';
        password.value = '';
        await watch.look();
        progress();
      } catch (e) { warn(e.message); go.disabled = false; }
    }

    modes.addEventListener('change', stations);
    band.addEventListener('change', stations);
    what.addEventListener('change', preview);
    for (const input of options?.inputs ?? []) input.addEventListener('input', preview);
    const receive = setup.transmit ? null : el('p', {className: 'fate', textContent: setup.receive_only});
    show('call', el('h2', {textContent: 'Call a gateway'}), busy, receive,
      el('div', {className: 'form'}, field('System', via), field('What to do', what), ...(options?.fields ?? []), field('Mode', modes), field('Band', band), secret),
      post && setup.direct?.length ? button('Call on the current frequency', directCall) : null,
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
  show(null, el('p', {className: 'none', textContent: 'Choose a message, write one, or plan a call.'}));
  return {open: () => look()};
}
