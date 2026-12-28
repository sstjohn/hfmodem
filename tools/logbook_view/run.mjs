// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

export const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(c => c != null));
  return node;
};

/** Ask the station console; an answer that is not good is thrown with its own words. */
export async function ask(path, body, ms) {
  const signal = ms && AbortSignal.timeout(ms);
  const r = await fetch(path, body === undefined ? {signal} : {
    signal, method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const answer = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(answer.error ?? `error ${r.status}`), {status: r.status});
  return answer;
}

/** The command the station is running for a page, kept up to date while anybody watches. */
class Watch extends EventTarget {
  constructor() { super(); this.run = null; this.lines = []; this.lost = false; this.known = false; this.watchers = 0; this.timer = 0; }

  get running() { return !!this.run && this.run.ended == null; }

  take(run) {
    if (run && run.id === this.run?.id && run.first <= this.run.seq) {
      this.lines.push(...run.lines.slice(Math.max(0, this.run.seq - run.first)));
      this.lines.splice(0, this.lines.length - 2000);
    } else this.lines = run ? run.lines : [];
    this.run = run;
  }

  async look() {
    clearTimeout(this.timer);
    const turn = this.turn = {};
    try {
      const {run} = await ask(`run?id=${this.run?.id ?? ''}&after=${this.run?.seq ?? 0}`);
      if (turn !== this.turn) return;
      this.take(run); this.lost = false; this.known = true;
    } catch { if (turn !== this.turn) return; this.lost = true; }
    if (this.watchers) this.timer = setTimeout(() => this.look(), this.running || this.lost ? 1000 : 5000);
    this.dispatchEvent(new Event('change'));
  }

  /** `draw` runs at each change until the function this returns is called. */
  follow(draw) {
    this.addEventListener('change', draw);
    if (!this.watchers++) this.look(); else draw();
    return () => { this.removeEventListener('change', draw); if (!--this.watchers) clearTimeout(this.timer); };
  }
}
export const watch = new Watch();

/** What a run came to, in one word for its title. */
export const standing = run => run.ended == null ? run.stopping ? 'stopping' : 'running'
  : run.code === 0 ? 'finished' : run.code === 130 ? 'stopped' : 'ended';

/** The run as every page shows it: its name, its output, and Stop. */
export function runPanel({stopText = 'Stop'} = {}) {
  const STOPPING = 'Stopping. Press again to end it now.';
  const title = el('b'), said = el('div', {className: 'said', role: 'status'});
  const output = el('pre', {tabIndex: 0, ariaLabel: 'Output'});
  const stop = el('button', {type: 'button', className: 'stop', textContent: stopText});
  const note = el('small', {textContent: 'This goes on if you close the page or the station console restarts. Open the page again to watch or stop it.'});
  const root = el('section', {className: 'run', hidden: true}, el('div', {className: 'row'}, title, stop), said, output, note);
  let shown = null, told = '';
  const press = () => {
    told = STOPPING;
    draw();
    ask('run/stop', {}).then(a => { told = a.state === 'done' ? a.detail : `STOP not confirmed: ${a.detail}`; },
      e => { told = `STOP not confirmed: ${e.message}. Stop the radio by hand.`; }).finally(() => watch.look());
  };
  stop.addEventListener('click', press);
  function draw() {
    const {run, lines} = watch;
    root.hidden = !run;
    if (!run) return;
    if (run.id !== shown) { shown = run.id; if (told !== STOPPING) told = ''; }
    title.textContent = [`${run.what}: ${standing(run)}`, run.clock].filter(Boolean).join(' | ');
    said.textContent = watch.lost ? 'The station console does not answer; what is below may be old.' : told || (run.stopping ? STOPPING : '');
    stop.hidden = note.hidden = !watch.running;
    stop.textContent = run.stopping || told === STOPPING ? 'End it now' : stopText;
    const text = lines.join('\n');
    if (output.textContent !== text) {
      const end = output.scrollHeight - output.scrollTop - output.clientHeight < 40;
      output.textContent = text;
      if (end) output.scrollTop = output.scrollHeight;
    }
  }
  return {root, stop: press, follow: () => watch.follow(draw)};
}
