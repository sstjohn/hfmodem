// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

export const RATE = 8000, BINS = 768, BIN_HZ = RATE / 2048;
/** A row's flags: we were transmitting, and what we sent is not known here. */
export const OURS = 1, UNSEEN = 2;
const QUIET_MS = 12000;

/** What the station sends of its receive audio, while anything on the page wants it.

    `want` takes 'rows' or 'sound' and returns the function that ends the want. The events are
    'state', and 'row' and 'sound' with {source, flags, index, data}. Rows stop while the page is hidden. */
export class Receive extends EventTarget {
  constructor() {
    super();
    this.state = null; this.wants = {rows: 0, sound: 0}; this.socket = null; this.retry = this.quiet = 0;
    this.lost = false;
  }

  want(part) {
    this.wants[part]++;
    this.update();
    let ended = false;
    return () => { if (!ended) { ended = true; this.wants[part]--; this.update(); } };
  }

  get asked() {
    const request = {rows: this.wants.rows > 0 && !document.hidden, sound: this.wants.sound > 0};
    if (this.mode != null) request.am = this.mode === 'am';
    if (this.mode === 'clean') request.clean = true;
    return request;
  }

  choose(mode) { this.mode = mode; this.update(); }

  update() {
    const asked = this.asked;
    if (!asked.rows && !asked.sound) {
      clearTimeout(this.retry); clearTimeout(this.quiet);
      const socket = this.socket;
      this.socket = null;
      socket?.close();
    } else if (!this.socket) this.open();
    else if (this.socket.readyState === 1) this.socket.send(JSON.stringify(asked));
  }

  open() {
    clearTimeout(this.retry);
    const at = new URL('receive', location.href);
    at.protocol = at.protocol.replace('http', 'ws');
    const socket = this.socket = new WebSocket(at);
    socket.binaryType = 'arraybuffer';
    const again = () => {
      if (socket !== this.socket) return;
      clearTimeout(this.quiet);
      this.socket = null;
      if (this.state?.state !== 'full') this.lost = true;
      this.dispatchEvent(new Event('state'));
      this.retry = setTimeout(() => this.update(), 3000);
    };
    // A network that went away says nothing; the station speaks at least every five seconds.
    const alive = () => { clearTimeout(this.quiet); this.quiet = setTimeout(() => { socket.close(); again(); }, QUIET_MS); };
    alive();
    socket.onopen = () => this.update();
    socket.onclose = again;
    socket.onmessage = ({data}) => {
      if (socket !== this.socket) return;
      alive();
      if (typeof data === 'string') {
        this.state = JSON.parse(data); this.lost = false;
        this.dispatchEvent(new Event('state'));
        return;
      }
      const head = new DataView(data), event = new Event(head.getUint8(0) === 87 ? 'row' : 'sound');
      this.dispatchEvent(Object.assign(event, {
        source: head.getUint8(1), flags: head.getUint8(2), index: head.getFloat64(4, true), data: new Uint8Array(data, 12)}));
    };
  }

  /** Why there is nothing to hear or see, or '' while there is. */
  get missing() {
    if (this.lost) return 'The station console does not answer. Trying again.';
    const {state, who, most} = this.state ?? {};
    return state === 'full' ? `${most} pages are listening already, which is the most the station serves. Close one of them.`
      : state === 'off' ? 'No program is using the radio, so there is nothing to hear.'
        : state === 'silent' ? `The radio is in use (${who}), but no audio is coming from it.`
          : state === 'on' ? '' : 'Waiting for the station.';
  }
}
export const receive = new Receive();
if (globalThis.document) document.addEventListener('visibilitychange', () => receive.update());
