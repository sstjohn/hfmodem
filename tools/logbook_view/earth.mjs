// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

const {sin, cos, atan2, hypot, sqrt, PI} = Math;
export const rad = PI / 180;
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const wrap = x => x - 360 * Math.floor((x + 180) / 360);

export function place(grid) {
  const g = String(grid).trim().toUpperCase();
  if (!/^[A-R]{2}\d{2}([A-X]{2}(\d{2})?)?$/.test(g)) return null;
  function axis(i) {
    let x = (g.charCodeAt(i) - 65) * 10 + Number(g[i + 2]), width = 1;
    if (g.length >= 6) x += (g.charCodeAt(i + 4) - 65) * (width /= 24);
    if (g.length === 8) x += Number(g[i + 6]) * (width /= 10);
    return x + width / 2 - 90;
  }
  return [axis(1), axis(0) * 2];
}

export function vector([lat, lon]) {
  const c = cos(lat * rad);
  return [c * cos(lon * rad), c * sin(lon * rad), sin(lat * rad)];
}
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = v => v.map(x => x / hypot(...v));

export function frame(centre) {
  const z = vector(centre), x = vector([0, centre[1] + 90]), y = cross(z, x);
  return v => [dot(x, v), dot(y, v), dot(z, v)];
}

export function course(a, b) {
  const [x, y, z] = frame(a)(vector(b));
  return {miles: 3958.76 * atan2(hypot(x, y), z), bearing: (atan2(x, y) / rad + 360) % 360};
}

export function project([x, y, z], flat) {
  if (!flat) return z >= -1e-10 ? [x, -y] : null;
  const d = hypot(x, y);
  if (d < 1e-10) return z < 0 ? null : [0, 0];
  const k = atan2(d, z) / (PI * d);
  return [x*k, -y*k];
}

function sweep(start, tangent, angle, steps) {
  return Array.from({length: steps + 1}, (_, i) => {
    const t = i * angle / steps;
    return start.map((x, j) => x * cos(t) + tangent[j] * sin(t));
  });
}

export function arc(a, b) {
  const start = vector(a), end = vector(b), normal = cross(start, end);
  const angle = atan2(hypot(...normal), dot(start, end));
  const along = angle > PI - 1e-10 ? vector([0, a[1]+90]) : unit(cross(normal, start));
  return angle < 1e-10 ? [start, end] : sweep(start, along, angle, Math.max(12, Math.ceil(angle / rad)));
}

// Apparent solar longitude and right ascension, relative to Greenwich sidereal time.
export function sun(at) {
  const days = at / 86400 - 10957.5;
  const m = (357.529 + .98560028 * days) * rad;
  const l = (280.459 + .98564736 * days + 1.915*sin(m) + .020*sin(2*m)) * rad;
  const tilt = (23.439 - .00000036 * days) * rad;
  return [Math.asin(sin(tilt) * sin(l)) / rad,
          wrap(atan2(cos(tilt)*sin(l), cos(l)) / rad - 280.46061837 - 360.98564736629 * days)];
}

export function greyLine(home, solar) {
  const start = vector(home), tangent = cross(start, vector(solar));
  return hypot(...tangent) < 1e-9 ? [] : sweep(start, unit(tangent), 2 * PI, 360);
}

// Rasterise Natural Earth once. Inverse projection keeps coastlines closed at
// the limb, at the date line and around the antipode on the flat map.
export function texture(world) {
  const map = document.createElement('canvas');
  map.width = 4096;
  map.height = 2048;
  const ctx = map.getContext('2d');
  ctx.setTransform(map.width / 36000, 0, 0, -map.height / 18000, map.width / 2, map.height / 2);
  for (const group of ['land', 'borders']) {
    ctx.beginPath();
    for (const steps of world[group]) {
      let x = 0, y = 0;
      for (let i = 0; i < steps.length; i += 2) {
        x += steps[i]; y += steps[i+1];
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
    }
    if (group === 'land') {
      ctx.fillStyle = '#ff0000';
      ctx.fill('evenodd');
    }
    ctx.strokeStyle = group === 'land' ? '#00ff00' : '#0000ff';
    ctx.lineWidth = group === 'land' ? 46 : 34;
    ctx.stroke();
  }
  return ctx.getImageData(0, 0, map.width, map.height).data;
}

// Day and night colours for ocean, land, coast and national boundaries.
const colours = [
  [[193,220,226], [226,228,197], [113,147,133], [172,179,148],
   [55,81,101], [95,116,116], [119,150,149], [82,102,105]],
  [[68,118,141], [156,177,141], [89,136,120], [117,148,121],
   [17,35,51], [42,65,72], [73,106,112], [54,81,85]]
];

export function paint(canvas, mask, centre, flat, solar, radius, dark, dx=0, dy=0) {
  const {width, height} = canvas, ctx = canvas.getContext('2d');
  const out = ctx.createImageData(width, height), data = out.data;
  const [sx, sy, sz] = frame(centre)(vector(solar));
  const c = cos(centre[0]*rad), s = sin(centre[0]*rad), palette = colours[+dark];
  for (let row = 0; row < height; row++) {
    const v = (height/2 + dy - row - .5) / radius;
    for (let col = 0; col < width; col++) {
      const u = (col + .5 - width/2 - dx) / radius, rr = u*u + v*v;
      if (rr > 1) continue;
      const r = sqrt(rr), k = flat && r ? sin(PI*r) / r : 1;
      const x = u*k, y = v*k, z = flat ? cos(PI*r) : sqrt(1-rr);
      const lat = Math.asin(clamp(c*y+s*z, -1, 1)) / rad;
      const lon = wrap(centre[1] + atan2(x, c*z-s*y) / rad);
      const index = 4 * (Math.min(2047, Math.floor((90-lat)*2048/180))*4096 + Math.floor((lon+180)*4096/360));
      const land = mask[index+1] > 60 ? 2 : mask[index+2] > 70 ? 3 : mask[index] > 96 ? 1 : 0;
      const elevation = x*sx + y*sy + z*sz;
      const day = clamp(1 + elevation / sin(12*rad), 0, 1);
      const glow = 4 * day * (1-day), shade = flat ? 1 : .80 + .20 * sqrt(z);
      const i = 4 * (row*width + col);
      for (let j = 0; j < 3; j++) {
        const base = palette[land][j] * day + palette[land+4][j] * (1-day);
        data[i+j] = base*shade + glow*(j === 0 ? 39 : j === 1 ? 13 : 0);
      }
      data[i+3] = 255 * Math.min(1, (1-r)*radius);
    }
  }
  ctx.putImageData(out, 0, 0);
}
