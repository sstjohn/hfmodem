// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

const nav = document.getElementById('views'), panels = new Map();
const button = name => nav.querySelector(`[data-view=${name}]`);

/** Give a button of the navigation row its panel. The row shows the ones that have one, and `open`
    runs each time the panel is shown. A reload returns to the panel that was open. */
export function addView(name, panel, open = () => {}) {
  panels.set(name, {panel, open});
  panel.hidden = !button(name).hasAttribute('aria-current');
  button(name).hidden = false;
  button(name).addEventListener('click', () => show(name));
  nav.hidden = panels.size < 2;
  let last;
  try { last = sessionStorage.getItem('station.view'); } catch {}
  if (last === name) show(name);
}

export function show(name) {
  for (const [other, {panel}] of panels) {
    panel.hidden = other !== name;
    if (other === name) button(other).setAttribute('aria-current', 'page'); else button(other).removeAttribute('aria-current');
  }
  document.body.classList.toggle('app', name !== 'logbook');
  try { sessionStorage.setItem('station.view', name); } catch {}
  panels.get(name).open();
}
