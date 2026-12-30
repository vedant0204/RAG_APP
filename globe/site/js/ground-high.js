// Ground heights: reads height pictures (Terrarium: red * 256 + green + blue / 256 - 32768 metres) and answers "how high is the ground here".
import { RAD, clamp, smooth } from "./geo.js";
export const EARTH = 6371000; // metres in one Earth radius
/** Web Mercator, 0..1 from the west and from the north. */
export const mercX = (lon) => (lon + 180) / 360;
export const mercY = (lat) => { const s = Math.sin(clamp(lat, -85.05, 85.05) * RAD); return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI); };
export const latOf = (y) => Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) / RAD;
// Land below the sea. Everywhere else a height under zero is sea floor, and the sea is drawn flat. [south, north, west, east]
const LOW = [[30.4, 33.2, 35.2, 35.8], [36.2, 49.5, 46, 55.2], [51.2, 53.7, 3.2, 9], [11.4, 15.2, 40, 42.6], [28.4, 31, 25.8, 29.8], [42.2, 43.4, 87.8, 91], [32.3, 37, -117.4, -115], [33.2, 34.9, 5.8, 9.2], [-29.8, -27.2, 136, 139]];
const deep = (lat, lon) => LOW.some((b) => lat > b[0] && lat < b[1] && lon > b[2] && lon < b[3]);
const S = 256; let pen = null;

/** Turns a height picture into metres. `floor(px, py)` says whether a pixel may lie below the sea. */
export function read(bitmap, below) {
  if (!pen) { const c = document.createElement("canvas"); pen = c.getContext("2d", { willReadFrequently: true }); } const w = bitmap.width, h = bitmap.height; pen.canvas.width = w; pen.canvas.height = h; pen.drawImage(bitmap, 0, 0); const d = pen.getImageData(0, 0, w, h).data, out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) { let m = d[j] * 256 + d[j + 1] + d[j + 2] / 256 - 32768; if (m < 0 && !(below && below(i % w, (i / w) | 0))) m = 0; out[i] = m > 8900 ? 8900 : m; } return out;
}
const pick = (d, w, h, x, y) => { x = clamp(x - 0.5, 0, w - 1); y = clamp(y - 0.5, 0, h - 1); const i = Math.min(w - 2, x | 0), j = Math.min(h - 2, y | 0), u = x - i, v = y - j, k = j * w + i; return (d[k] * (1 - u) + d[k + 1] * u) * (1 - v) + (d[k + w] * (1 - u) + d[k + w + 1] * u) * v; };

export class Heights {
  constructor(max) { this.max = max; this.map = new Map(); this.has = new Uint16Array(16); this.version = 0; this.own = []; }
  key(z, x, y) { return z * 268435456 + x * 16384 + y; }
  /** The record of one height tile; made on first use, filled later. */
  rec(z, x, y) { const k = this.key(z, x, y); let r = this.map.get(k); if (!r) this.map.set(k, (r = { k, z, x, y, data: null, state: 0, seen: 0, tries: 0, wait: 0 })); return r; }
  put(r, bitmap) {
    const n = 2 ** r.z, lat = (py) => latOf((r.y + (py + 0.5) / S) / n), lon = (px) => ((r.x + (px + 0.5) / S) / n) * 360 - 180, N = lat(0), Z = lat(S), W = lon(0), E = lon(S), near = LOW.some((b) => Z < b[1] && N > b[0] && W < b[3] && E > b[2]);
    r.data = read(bitmap, near ? (px, py) => deep(lat(py), lon(px)) : null); r.state = 2; this.has[r.z]++; this.version++;
  }
  drop(r) { if (r.data) { this.has[r.z]--; this.version++; } this.map.delete(r.k); }
  /** The sharpest loaded tile that covers tile (z, x, y), or null. */
  best(z, x, y) { for (; z >= 0; z--, x >>= 1, y >>= 1) if (z <= this.max && this.has[z]) { const r = this.map.get(this.key(z, x, y)); if (r?.data) return r; } return null; }
  /** Heights from a close-up's own file. Around it the ground runs down to sea level over one and a half box widths, so no cliff shows. */
  #own(X, Y) { let best = 0, h = 0; for (const o of this.own) { const w = o.X1 - o.X0, dx = Math.max(o.X0 - X, 0, X - o.X1), dy = Math.max(o.Y0 - Y, 0, Y - o.Y1), f = 1 - smooth(0, 1.5, Math.hypot(dx, dy) / w); if (f > best) { best = f; h = pick(o.data, o.w, o.h, ((X - o.X0) / w) * o.w, ((Y - o.Y0) / (o.Y1 - o.Y0)) * o.h) * f; } } return h; }
  /** Metres above the sea at a point given in Mercator 0..1. */
  xy(X, Y) {
    X -= Math.floor(X); Y = clamp(Y, 0, 0.9999999); if (this.own.length) return this.#own(X, Y);
    for (let z = this.max; z >= 0; z--) if (this.has[z]) { const n = 2 ** z, x = X * n, y = Y * n, r = this.map.get(this.key(z, x | 0, y | 0)); if (r?.data) return pick(r.data, S, S, (x - r.x) * S, (y - r.y) * S); } return 0;
  }
  at(lat, lon) { return this.xy(mercX(lon), mercY(lat)); }
  /** Heights, in Earth radii, for the (n + 1)^2 corners of a picture tile. `r` is the height tile to read. */
  grid(out, n, z, x, y, r) {
    if (this.own.length) { const s = 2 ** z; for (let j = 0, k = 0; j <= n; j++) for (let i = 0; i <= n; i++) out[k++] = this.#own((x + i / n) / s, (y + j / n) / s) / EARTH; return; }
    if (!r) { out.fill(0, 0, (n + 1) ** 2); return; } const s = 2 ** (z - r.z), px = (x / s - r.x) * S, py = (y / s - r.y) * S, d = S / s / n;
    for (let j = 0, k = 0; j <= n; j++) for (let i = 0; i <= n; i++) out[k++] = pick(r.data, S, S, px + i * d, py + j * d) / EARTH;
  }
}
