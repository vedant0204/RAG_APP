// Everything of a scene that is drawn on the flat sheet above the globe: routes, strikes, areas, lines, marks, waves and all words.
import { RAD, clamp, mix, smooth, vec, place, km as dist } from "./geo.js";
import { draw } from "./shapes.js";
const KM = 6371, FONT = 'Mukta, "Noto Sans", system-ui, sans-serif', EDGE = "rgba(0,7,13,.82)", TAN = Math.tan(16 * RAD);
export const RED = "#ff4a34", PALE = "#e9f1f5", WARM = "#ffd68c", SEA = "#8ccbe4";
const flies = new Set(["plane", "jet", "bomber", "prop", "helicopter", "missile", "rocket", "drone", "shell", "airliner", "quad"]), FORM = { plane: "airliner", ship: "container", army: "army", foot: "foot" };

/** What the camera sees now: turns places into dots of the screen, and knows what the Earth hides. */
export class View {
  update(G) { const e = (this.e = G.eye); this.m = G.vp; this.w = G.w; this.h = G.h; this.e2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2]; this.L = Math.sqrt(this.e2); this.near = (G.cam?.near || 0.001) * 0.6; this.kpp = (Math.max(G.at.alt, 1e-6) * KM * 2 * TAN) / G.h; this.x = this.y = this.q = 0; }
  /** Sets x, y (dots), q (depth) and returns true when the place is in front of the camera and not behind the Earth. */
  at(x, y, z) { const m = this.m, q = (this.q = m[3] * x + m[7] * y + m[11] * z + m[15]); if (q < this.near) return false; this.x = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / q + 1) * 0.5 * this.w; this.y = (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / q) * 0.5 * this.h; return !this.hid(x, y, z); }
  hid(x, y, z) { const e = this.e, dx = x - e[0], dy = y - e[1], dz = z - e[2], L2 = dx * dx + dy * dy + dz * dz, b = -(e[0] * dx + e[1] * dy + e[2] * dz); return b > 0 && b < L2 && this.e2 - (b * b) / L2 < 0.99999; }
  /** 1 = seen from above, 0 = at the edge of the Earth or behind it. */
  face(x, y, z) { const e = this.e, dx = e[0] - x, dy = e[1] - y, dz = e[2] - z; return smooth(0, 0.14, (dx * x + dy * y + dz * z) / Math.sqrt((dx * dx + dy * dy + dz * dz) * (x * x + y * y + z * z))); }
}

/** A line over the ball: many small steps along the shortest way, each with its distance and its height above the ground. */
class Way {
  constructor(path, { rise = 0, climb = false, most = 170 } = {}) {
    const pts = path.filter((p, i) => !i || dist(path[i - 1], p) > 1e-4), at = [0]; for (let i = 1; i < pts.length; i++) at.push(at[i - 1] + dist(pts[i - 1], pts[i])); this.km = at[at.length - 1]; const cell = Math.max(this.km / most, 0.01), out = [], s = [];
    for (let i = 0; i < pts.length; i++) { if (!i) { out.push(...vec(...pts[0])); s.push(0); continue; } const a = vec(...pts[i - 1]), b = vec(...pts[i]), leg = at[i] - at[i - 1], w = leg / KM, n = Math.max(1, Math.ceil(leg / cell)), sw = Math.sin(w); for (let j = 1; j <= n; j++) { const t = j / n, u = w < 1e-5 ? 1 - t : Math.sin((1 - t) * w) / sw, v = w < 1e-5 ? t : Math.sin(t * w) / sw; out.push(a[0] * u + b[0] * v, a[1] * u + b[1] * v, a[2] * u + b[2] * v); s.push(at[i - 1] + leg * t); } }
    this.n = s.length; this.p = Float64Array.from(out); this.s = Float64Array.from(s); this.r = new Float64Array(this.n).fill(1); this.ground = new Float64Array(this.n); this.rise = rise; this.climb = climb; this.lift(); this.c = new Float64Array(this.n * 4); this.o = [0, 0, 0]; this.d = [0, 0, 0];
  }
  high(u) { return this.rise * (this.climb ? 1 - (1 - u) ** 2.4 : 4 * u * (1 - u)); }
  lift(ground) { for (let i = 0; i < this.n; i++) { if (ground) this.ground[i] = ground(this.p[3 * i], this.p[3 * i + 1], this.p[3 * i + 2]); this.r[i] = 1 + (this.ground[i] + 0.002 + this.high(this.km ? this.s[i] / this.km : 0)) / KM; } }
  /** Projects all points once for this picture. flat = the same line lying on the ground. */
  project(V, flat) { const { p, r, c, n } = this, m = V.m; for (let i = 0; i < n; i++) { const k = flat ? 1 + (this.ground[i] + 0.002) / KM : r[i], x = p[3 * i] * k, y = p[3 * i + 1] * k, z = p[3 * i + 2] * k, o = 4 * i; c[o] = m[0] * x + m[4] * y + m[8] * z + m[12]; c[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13]; c[o + 2] = m[3] * x + m[7] * y + m[11] * z + m[15]; c[o + 3] = V.hid(x, y, z) ? 0 : 1; } }
  seg(at) { const s = this.s; let a = 0, b = this.n - 1; while (b - a > 1) { const m = (a + b) >> 1; if (s[m] <= at) a = m; else b = m; } return a; }
  /** The point at a distance along the line, in this.o; the way it goes there, in this.d. */
  point(at) { const i = this.seg(at), { p, s, r, o, d } = this, f = clamp((at - s[i]) / (s[i + 1] - s[i] || 1), 0, 1), a = 3 * i, b = a + 3, R = mix(r[i], r[i + 1], f); for (let k = 0; k < 3; k++) { const v = mix(p[a + k], p[b + k], f); o[k] = v * R; d[k] = p[b + k] * r[i + 1] - p[a + k] * r[i]; } const L = Math.hypot(d[0], d[1], d[2]) || 1; d[0] /= L; d[1] /= L; d[2] /= L; return o; }
  /** Adds the part from a to b (km) to the open path of the sheet. */
  trace(x, V, a, b) {
    if (b <= a) return; const { c, s } = this, W = V.w / 2, H = V.h / 2, near = V.near; let i = this.seg(a), pen = false, at = a;
    let px, py, pq, pv; const take = (t) => { const k = 4 * i, f = clamp((t - s[i]) / (s[i + 1] - s[i] || 1), 0, 1); px = c[k] + (c[k + 4] - c[k]) * f; py = c[k + 1] + (c[k + 5] - c[k + 1]) * f; pq = c[k + 2] + (c[k + 6] - c[k + 2]) * f; pv = f < 0.5 ? c[k + 3] : c[k + 7]; };
    take(a); while (true) {
      const x0 = px, y0 = py, q0 = pq, v0 = pv; const to = Math.min(b, s[i + 1]); take(to); const x1 = px, y1 = py, q1 = pq;
      if ((v0 || pv) && (q0 > near || q1 > near)) { let ax = x0, ay = y0, aq = q0, bx = x1, by = y1, bq = q1; if (aq < near) { const f = (near - aq) / (bq - aq); ax += (bx - ax) * f; ay += (by - ay) * f; aq = near; pen = false; } let cut = false; if (bq < near) { const f = (near - aq) / (bq - aq); bx = ax + (bx - ax) * f; by = ay + (by - ay) * f; bq = near; cut = true; } if (!pen) x.moveTo((ax / aq + 1) * W, (1 - ay / aq) * H); x.lineTo((bx / bq + 1) * W, (1 - by / bq) * H); pen = !cut; } else pen = false;
      if (to >= b || i >= this.n - 2) return; at = to; i++; px = x1; py = y1; pq = q1;
    }
  }
  /** The same with gaps. The dashes are fixed to the ground, so they do not crawl when the camera moves. */
  dashes(x, V, a, b, on = 0.56) {
    const P = 2 ** Math.round(Math.log2(13 * V.kpp)), { c, s } = this; let left = 700;
    for (let i = this.seg(a); i < this.n - 1 && s[i] < b; i++) { const k = 4 * i; if (!c[k + 3] && !c[k + 7]) continue; if (c[k + 2] < V.near && c[k + 6] < V.near) continue; if (off(c, k, k + 4)) continue; const s0 = Math.max(a, s[i]), s1 = Math.min(b, s[i + 1]); if (s1 - s0 < P * 0.1) { if ((s0 / P) % 1 < on) this.trace(x, V, s0, s1); continue; } for (let j = Math.floor(s0 / P); j * P < s1 && left > 0; j++) { const u = Math.max(s0, j * P), v = Math.min(s1, (j + on) * P); if (v > u) { this.trace(x, V, u, v); left--; } } }
  }
}
const off = (c, a, b) => { for (let k = 0; k < 2; k++) { if (c[a + k] > c[a + 2] * 1.02 && c[b + k] > c[b + 2] * 1.02 && c[a + 2] > 0 && c[b + 2] > 0) return true; if (c[a + k] < -c[a + 2] * 1.02 && c[b + k] < -c[b + 2] * 1.02 && c[a + 2] > 0 && c[b + 2] > 0) return true; } return false; };

const glows = new Map(); /** A soft round light, made once for each colour. */
function glow(ink) { let g = glows.get(ink); if (!g) { g = document.createElement("canvas"); g.width = g.height = 96; const c = g.getContext("2d"), r = c.createRadialGradient(48, 48, 0, 48, 48, 48); for (const [t, a] of [[0, 1], [0.12, 0.62], [0.3, 0.26], [0.6, 0.07], [1, 0]]) { c.globalAlpha = 1; r.addColorStop(t, ink + Math.round(a * 255).toString(16).padStart(2, "0")); } c.fillStyle = r; c.fillRect(0, 0, 96, 96); glows.set(ink, g); } return g; }
const light = (c, ink, x, y, r, a) => { if (a < 0.004) return; c.globalAlpha = Math.min(1, a); c.drawImage(glow(ink), x - r, y - r, 2 * r, 2 * r); };
const hex = (ink, or) => (/^#[0-9a-f]{6}$/i.test(ink || "") ? ink : or);
/** Three strokes of one path: a dark bed so that it can be read on bright ground, a soft light, a fine line. */
function shine(c, ink, a, w, soft = 1) { c.lineCap = c.lineJoin = "round"; c.strokeStyle = "#00070d"; c.globalAlpha = a * 0.34; c.lineWidth = w + 2.4; c.stroke(); c.strokeStyle = ink; if (soft) { c.globalAlpha = a * 0.1 * soft; c.lineWidth = w + 8; c.stroke(); c.globalAlpha = a * 0.2 * soft; c.lineWidth = w + 3.4; c.stroke(); } c.globalAlpha = a; c.lineWidth = w; c.stroke(); }

/** One set of words with a fixed idea of where it may stand. */
export class Word {
  constructor(text, { prio = 0, size = 14.5, weight = 500, ink = PALE, of = null, gap = 9 } = {}) { this.text = String(text); this.prio = prio; this.size = size; this.font = `${weight} ${size}px ${FONT}`; this.ink = ink; this.of = of; this.gap = gap; this.a = 0; this.spot = -1; this.want = false; this.x = this.y = this.ox = this.oy = 0; this.lines = null; this.strength = 1; this.places = null; this.key = 0; }
  measure(c) { c.font = this.font; const words = this.text.split(" "), lines = []; let line = ""; const max = this.size * 15; for (const w of words) { const t = line ? line + " " + w : w; if (line && c.measureText(t).width > max && lines.length < 2) { lines.push(line); line = w; } else line = t; } lines.push(line); this.lines = lines; this.w = Math.max(...lines.map((l) => c.measureText(l).width)); this.lh = Math.round(this.size * 1.22); this.hh = (this.lh * lines.length) / 2; }
  /** Asks for a place next to x, y in this picture. r = empty space around that point. */
  ask(x, y, r, strength = 1) { this.want = true; this.x = x; this.y = y; this.gap = r; this.strength = strength; }
}
const SPOTS = [[1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0], [1, -0.8, 0], [-1, -0.8, 0], [1, 0.8, 0], [-1, 0.8, 0], [1, 0, 9], [-1, 0, 9], [0, -1, 9], [0, 1, 9], [1, -1.6, 9], [-1, -1.6, 9], [1, 1.6, 9], [-1, 1.6, 9]]; // to the side, above, below; the last number = a little farther away
/** Puts words where nothing else is, the important ones first. A word keeps its place as long as that is free. */
export class Words {
  constructor() { this.list = []; this.box = new Float64Array(4 * 160); this.n = 0; this.busy = false; }
  add(...a) { const w = new Word(...a); this.list.push(w); return w; }
  begin(covers) { this.n = 0; if (covers) for (const b of covers) this.block(b[0], b[1], b[2], b[3]); for (const w of this.list) w.want = false; }
  block(x0, y0, x1, y1) { if (this.n >= 159) return; const o = 4 * this.n++, b = this.box; b[o] = x0; b[o + 1] = y0; b[o + 2] = x1; b[o + 3] = y1; }
  free(x0, y0, x1, y1, W, H) { if (x0 < 6 || y0 < 6 || x1 > W - 6 || y1 > H - 6) return false; const b = this.box; for (let i = 0, o = 0; i < this.n; i++, o += 4) if (x0 < b[o + 2] && x1 > b[o] && y0 < b[o + 3] && y1 > b[o + 1]) return false; return true; }
  end(c, V, dt, still, alpha) {
    const list = this.list; for (const w of list) if (w.want && !w.lines) w.measure(c); for (let i = 1; i < list.length; i++) { const w = list[i]; let j = i - 1; while (j >= 0 && list[j].prio + list[j].key < w.prio + w.key) { list[j + 1] = list[j]; j--; } list[j + 1] = w; }
    this.busy = false; for (const w of list) {
      let ok = false; if (w.want) { const n = w.places ? w.places.length / 3 : SPOTS.length; for (let k = w.spot >= 0 && w.spot < n ? -1 : 0; k < n; k++) { const i = k < 0 ? w.spot : k; let x = w.x, y = w.y, sx, sy, gap = w.gap; if (w.places) { const p = w.places; if (!p[3 * i + 2]) continue; x = p[3 * i]; y = p[3 * i + 1]; sx = Math.sign(p[3 * i + 2]) * (Math.abs(p[3 * i + 2]) === 2 ? 0 : 1); sy = Math.abs(p[3 * i + 2]) === 2 ? Math.sign(p[3 * i + 2]) : 0; } else { sx = SPOTS[i][0]; sy = SPOTS[i][1]; gap += SPOTS[i][2]; } const cx = x + sx * (gap + w.w / 2), cy = y + sy * (gap * (sx ? 0.8 : 1) + w.hh * (sx ? 0.6 : 1)); if (this.free(cx - w.w / 2 - 3, cy - w.hh - 1, cx + w.w / 2 + 3, cy + w.hh + 1, V.w, V.h)) { this.block(cx - w.w / 2 - 3, cy - w.hh - 1, cx + w.w / 2 + 3, cy + w.hh + 1); const ox = cx - w.x, oy = cy - w.y; if (w.a < 0.05 || still) { w.ox = ox; w.oy = oy; } else { const f = 1 - Math.exp(-9 * dt); if (Math.abs(ox - w.ox) + Math.abs(oy - w.oy) > 0.5) this.busy = true; w.ox = w.places ? ox : mix(w.ox, ox, f); w.oy = w.places ? oy : mix(w.oy, oy, f); } w.spot = i; ok = true; break; } } }
      const to = ok ? w.strength : 0; w.a = still ? to : to > w.a ? Math.min(to, w.a + dt * 3.4) : Math.max(to, w.a - dt * 5); if (Math.abs(w.a - to) > 0.01) this.busy = true; if (w.a < 0.01) { w.on = false; if (!w.want) w.spot = -1; continue; } w.on = true;
      const X = (w.bx = w.x + w.ox), Y = (w.by = w.y + w.oy); c.font = w.font; c.textAlign = "center"; c.textBaseline = "middle"; c.lineJoin = "round"; for (let i = 0; i < w.lines.length; i++) { const y = Y + (i - (w.lines.length - 1) / 2) * w.lh + 1; c.globalAlpha = w.a * alpha * 0.72; c.strokeStyle = "#00060b"; c.lineWidth = 3.6; c.strokeText(w.lines[i], X, y); c.globalAlpha = w.a * alpha; c.fillStyle = w.ink; c.fillText(w.lines[i], X, y); }
    }
    c.globalAlpha = 1;
  }
}

/** Common to all things: how visible it is, and a round spot that answers to the pointer. */
class Thing {
  constructor(x, P) { this.x = x; this.P = P; this.a = 0; this.hx = 0; this.hy = 0; this.hr = 0; this.side = P.scene.sides?.[x.side]; this.ink = hex(this.side?.ink, null); this.first = x.s?.[0] ?? 0; this.last = x.s?.[1] ?? 1e9; this.label = x.label || ""; }
  word(text, o) { return this.P.words.add(text, { of: this, ...o }); }
  get note() { const s = this.side?.name; return [this.x.note, s && !this.label.includes(s) ? s : ""].filter(Boolean).join(" · "); }
  ground() {} draw() {} late() {}
}
/** Draws a shape as if it lay on the ground at the head of a way, pointing along it. */
function lay(c, V, name, way, size, ink, a, G) {
  const o = way.o, d = way.d, L = Math.hypot(o[0], o[1], o[2]), u0 = o[0] / L, u1 = o[1] / L, u2 = o[2] / L; if (!V.at(o[0], o[1], o[2])) return false; const x = V.x, y = V.y, k = (size * 0.4 * V.q * 2 * TAN) / V.h; // about half the shape, in Earth radii at this depth
  V.at(o[0] + d[0] * k, o[1] + d[1] * k, o[2] + d[2] * k); let ax = V.x - x, ay = V.y - y; const r0 = d[1] * u2 - d[2] * u1, r1 = d[2] * u0 - d[0] * u2, r2 = d[0] * u1 - d[1] * u0; V.at(o[0] + r0 * k, o[1] + r1 * k, o[2] + r2 * k); let bx = V.x - x, by = V.y - y;
  const la = Math.hypot(ax, ay), lb = Math.hypot(bx, by), top = Math.max(la, lb, 1e-6); ax /= top; ay /= top; bx /= top; by /= top; const n = Math.max(la, 1e-6) / top, fx = ax / n, fy = ay / n, q = clamp(1.15 - (Math.min(la, lb) / top) * 1.15, 0, 0.72); ax = mix(ax, fx, q); ay = mix(ay, fy, q); bx = mix(bx, -fy, q); by = mix(by, fx, q); // never so flat that it cannot be recognised
  const p = G.dpr; c.save(); c.transform(bx, by, -ax, -ay, x, y); c.globalAlpha = a; draw(c, name, 0, 0, size, 0, { ink, edge: EDGE, glow: ink }); c.restore(); V.x = x; V.y = y; return true;
}

class Route extends Thing {
  constructor(x, P) {
    super(x, P); const by = x.by || "plane", air = flies.has(by); let km = 0; for (let i = 1; i < x.path.length; i++) km += dist(x.path[i - 1], x.path[i]); const share = { missile: 0.16, rocket: 0, shell: 0.12, drone: 0.03, helicopter: 0.02 }[by] ?? 0.055;
    this.way = new Way(x.path, { rise: x.top ?? (by === "rocket" ? clamp(km * 0.3, 30, 190) : air ? Math.min(km * share, 420) : 0), climb: by === "rocket", most: Math.max(170, x.path.length) }); this.air = air && this.way.rise > 0; this.by = by; this.form = FORM[by] || by; this.ink ||= air ? WARM : by === "ship" || by === "warship" || by === "sail" ? SEA : PALE; this.solid = x.real === true; this.go = x.t || [0.03, 0.88]; this.w = this.word(this.label || "", { prio: 60, ink: this.ink }); this.stays = !air && by !== "train";
  }
  get note() { return [this.x.note, this.side && this.side.name !== this.label ? this.side.name : "", this.solid ? "" : "Drawn between known places. The exact path is not recorded."].filter(Boolean).join(" · "); }
  ground(f) { this.way.lift(f); }
  draw(c, V, now) {
    const { way, ink, a } = this, t = this.t, u = this.still || this.done ? 1 : smooth3(clamp((t - this.go[0]) / (this.go[1] - this.go[0] || 1), 0, 1)), end = way.km * u, live = !this.done; this.u = u; if (u <= 0 && live && t < this.go[0]) { /* waits at its start */ }
    if (this.air && V.kpp > way.rise / 4000) { way.project(V, true); c.beginPath(); way.trace(c, V, 0, end); c.globalAlpha = a * 0.26; c.strokeStyle = "#000409"; c.lineWidth = 2.6; c.lineCap = "round"; c.stroke(); } // its shadow line on the ground
    way.project(V); c.beginPath(); if (this.solid) way.trace(c, V, 0, end); else way.dashes(c, V, 0, end); const dim = live ? 0.78 : 0.5; shine(c, ink, a * dim, live ? 1.5 : 1.25, live ? 1 : 0.6);
    if (live && u > 0 && !this.still) { const tail = Math.min(end, Math.max(way.km * 0.16, 90 * V.kpp)), n = 12, fade = 1 - smooth(0.9, 1, t); c.lineCap = "butt"; c.strokeStyle = ink; for (let i = 0; i < n; i++) { const k = 1 - i / n, s1 = end - (tail * i) / n, s0 = end - (tail * (i + 1.08)) / n; c.beginPath(); way.trace(c, V, Math.max(0, s0), s1); c.globalAlpha = a * fade * 0.5 * k * k; c.lineWidth = 1.5 + 3.4 * k; c.stroke(); } }
    c.globalAlpha = 1;
  }
  late(c, V, now, words) {
    const { way, a } = this; let at = way.km * this.u, seen = a; if (this.done && this.x.loop && !this.still) { const T = 9000; at = way.km * ((this.age * 1000) % T) / T; seen *= smooth(0, 0.05, at / way.km) * (1 - smooth(0.95, 1, at / way.km)); } else if (this.done && !this.stays) seen *= 1 - smooth(0, 0.7, this.after);
    if (this.by === "rocket" && !this.done) seen *= 1; way.point(at); const size = (this.x.size || 29) * (this.P.G.small ? 0.83 : 1); let ok = false; if (seen > 0.01) { if (this.by === "shell") { if ((ok = V.at(...way.o))) { light(c, this.ink, V.x, V.y, 12, seen); c.globalAlpha = seen; c.fillStyle = "#fff"; c.beginPath(); c.arc(V.x, V.y, 1.8, 0, 7); c.fill(); } } else ok = lay(c, V, this.form, way, size, this.ink, seen * (this.done && this.stays ? 0.9 : 1), this.P.G); }
    if (ok) { this.hx = V.x; this.hy = V.y; this.hr = 16; words.block(V.x - 11, V.y - 11, V.x + 11, V.y + 11); if (this.label) { this.w.key = this.done ? 0 : 40; this.w.ask(V.x, V.y, size * 0.55 + 3, a); } }
    else { this.hr = 0; if (this.label) { const m = this.middle(V); if (m) { this.w.key = -20; this.w.ask(V.x, V.y, 8, a * 0.85); this.hx = V.x; this.hy = V.y; this.hr = 10; } } } c.globalAlpha = 1;
  }
  /** Some point of the line that is on the screen, near its middle. */
  middle(V) { const { way } = this; for (const f of [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.9, 0.1]) { const o = way.point(way.km * f); if (V.at(o[0], o[1], o[2]) && V.x > 60 && V.x < V.w - 60 && V.y > 40 && V.y < V.h - 40) return true; } return false; }
}
const smooth3 = (t) => t * t * (3 - 2 * t) * 0.55 + t * 0.45; // starts and stops softly, even speed in between

class Spot extends Thing {
  constructor(x, P) { super(x, P); this.p = vec(...x.at); this.g = 0; } ground(f) { this.g = f(this.p[0], this.p[1], this.p[2]); }
  see(V) { const r = 1 + (this.g + 0.002) / KM, p = this.p; const ok = V.at(p[0] * r, p[1] * r, p[2] * r); this.near = ok ? V.face(p[0] * r, p[1] * r, p[2] * r) : 0; return this.near > 0.02 && V.x > -60 && V.x < V.w + 60 && V.y > -60 && V.y < V.h + 60; }
}
class Mark extends Spot {
  constructor(x, P) { super(x, P); this.ink ||= PALE; this.w = this.word(this.label, { prio: 70 }); }
  late(c, V, now, words) {
    if (!this.see(V)) { this.hr = 0; return; } const { x, y } = V, a = this.a * this.near, k = this.still || this.done ? 1 : smooth(0, 0.09, this.t); this.hx = x; this.hy = y; this.hr = 13; words.block(x - 7, y - 7, x + 7, y + 7);
    light(c, this.ink, x, y, 15, a * 0.32); c.globalAlpha = a; c.fillStyle = "rgba(2,9,15,.72)"; c.beginPath(); c.arc(x, y, 5.6 + (1 - k) * 9, 0, 7); c.fill(); c.strokeStyle = this.ink; c.lineWidth = 1.5; c.stroke(); c.fillStyle = "#fff"; c.beginPath(); c.arc(x, y, 1.9, 0, 7); c.fill(); if (this.label) { this.w.key = this.done ? 0 : 30; this.w.ask(x, y, 11, a); }
  }
}
class Strike extends Spot {
  constructor(x, P) { super(x, P); this.ink ||= WARM; this.w = this.word(this.label, { prio: 75 }); this.by = x.by || "missile"; if (x.from) { const km = dist(x.from, x.at); this.way = new Way([x.from, x.at], { rise: this.by === "drone" || this.by === "jet" ? km * 0.05 : Math.min(km * 0.16, 400), most: 60 }); } this.hit = 0.3; this.calm = false; }
  ground(f) { super.ground(f); this.way?.lift(f); }
  draw(c, V) {
    const t = this.still || this.done ? 1 : this.t; if (!this.way) return; const fly = this.way.km ? 0.26 : 0, u = clamp((t - this.hit + fly) / fly, 0, 1); this.u = u; if (u <= 0) return; const way = this.way, gone = this.still || this.done ? 1 : smooth(this.hit, Math.min(1, this.hit + 0.35), t), end = way.km * u * u * (1.6 - 0.6 * u); this.end = end; way.project(V); c.beginPath(); way.trace(c, V, 0, end); shine(c, this.ink, this.a * mix(0.75, 0.3, gone), 1.3, 1 - gone * 0.7);
    if (u < 1) { const tail = Math.min(end, Math.max(way.km * 0.14, 70 * V.kpp)); c.lineCap = "butt"; c.strokeStyle = this.ink; for (let i = 0; i < 8; i++) { const k = 1 - i / 8; c.beginPath(); way.trace(c, V, end - (tail * (i + 1.1)) / 8, end - (tail * i) / 8); c.globalAlpha = this.a * 0.6 * k * k; c.lineWidth = 1.4 + 3 * k; c.stroke(); } } c.globalAlpha = 1;
  }
  late(c, V, now, words) {
    if (this.way && this.u > 0 && this.u < 1 && !this.still && !this.done) { this.way.point(this.end); if (this.by === "shell") { if (V.at(...this.way.o)) light(c, "#ffffff", V.x, V.y, 9, this.a); } else lay(c, V, FORM[this.by] || this.by, this.way, 23, this.ink, this.a, this.P.G); }
    const t = this.still || this.done ? 1 : this.t; if (t < this.hit || !this.see(V)) { this.hr = 0; return; } const { x, y } = V, a = this.a * this.near, s = this.still || this.done ? 9 : (t - this.hit) * this.sec, tilt = this.P.flat; // s = seconds since the hit
    if (s < 1.6) { const f = (this.calm ? 0.45 : 1) * Math.exp(-s * 5), k = 1 - (1 - s / 1.6) ** 3; light(c, "#ffffff", x, y, 20 + 26 * f, a * f * 1.2); light(c, "#ffb066", x, y, 34, a * Math.exp(-s * 2.4) * 0.8); c.globalAlpha = a * (1 - s / 1.6) * 0.8; c.strokeStyle = "#ffd2a4"; c.lineWidth = 1.6; c.beginPath(); c.ellipse(x, y, 5 + 34 * k, (5 + 34 * k) * tilt, 0, 0, 7); c.stroke(); }
    const k = smooth(0.05, 0.5, s); this.hx = x; this.hy = y; this.hr = 13; words.block(x - 8, y - 8, x + 8, y + 8); light(c, RED, x, y, 17, a * k * 0.42); c.globalAlpha = a * k; c.fillStyle = "rgba(18,4,3,.72)"; c.strokeStyle = RED; c.lineWidth = 1.6; c.beginPath(); c.arc(x, y, 5, 0, 7); c.fill(); c.stroke(); c.fillStyle = "#ffd9cf"; c.beginPath(); c.arc(x, y, 1.8, 0, 7); c.fill(); c.globalAlpha = 1; if (this.label) { this.w.key = this.done ? 0 : 25; this.w.ask(x, y, 12, a * k); }
  }
}
class Line extends Thing {
  constructor(x, P) { super(x, P); this.way = new Way(x.path); this.ink ||= "#ffe2ae"; this.w = this.word(this.label, { prio: 45, ink: this.ink, weight: 500, size: 14 }); }
  ground(f) { this.way.lift(f); }
  draw(c, V, now, words) {
    const { way } = this, u = this.still || this.done ? 1 : smooth(0, 0.34, this.t); way.project(V); c.beginPath(); if (this.x.real === false) way.dashes(c, V, 0, way.km * u, 0.62); else way.trace(c, V, 0, way.km * u); shine(c, this.ink, this.a * 0.8, 1.4, 0.8); c.globalAlpha = 1; this.hr = 0;
    if (this.label && u > 0.5 && Route.prototype.middle.call(this, V)) { this.w.ask(V.x, V.y, 8, this.a * 0.95); this.hx = V.x; this.hy = V.y; this.hr = 10; }
  }
}
const pt = (c, V, x, y, q) => c.lineTo((x / q + 1) * 0.5 * V.w, (1 - y / q) * 0.5 * V.h);
class Area extends Thing {
  constructor(x, P) {
    super(x, P); let poly = x.poly; const same = poly.length > 1 && Math.abs(poly[0][0] - poly[poly.length - 1][0]) + Math.abs(poly[0][1] - poly[poly.length - 1][1]) < 1e-9; if (!same) poly = [...poly, poly[0]]; this.way = new Way(poly, { most: Math.max(140, poly.length) }); this.ink ||= "#c9d8e0";
    // the best place for the name: the inside point that is farthest from the edge
    const m = [0, 0, 0], p = this.way.p; for (let i = 0; i < this.way.n; i++) for (let k = 0; k < 3; k++) m[k] += p[3 * i + k]; const L = Math.hypot(...m) || 1, [la, lo] = place(m.map((v) => v / L)), c = Math.cos(la * RAD), xy = poly.map(([a, b]) => [((((b - lo + 540) % 360) + 360) % 360 - 180) * c, a - la]), X = xy.map((q) => q[0]), Y = xy.map((q) => q[1]), x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y); let best = -1, at = [0, 0];
    for (let i = 1; i < 18; i++) for (let j = 1; j < 18; j++) { const u = mix(x0, x1, i / 18), v = mix(y0, y1, j / 18); let inside = false, d = 1e9; for (let k = 0, l = xy.length - 1; k < xy.length; l = k++) { const [ax, ay] = xy[k], [bx, by] = xy[l]; if (ay > v !== by > v && u < ((bx - ax) * (v - ay)) / (by - ay) + ax) inside = !inside; const f = clamp(((u - ax) * (bx - ax) + (v - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1), 0, 1); d = Math.min(d, Math.hypot(ax + (bx - ax) * f - u, ay + (by - ay) * f - v)); } if (inside && d > best) { best = d; at = [u, v]; } }
    this.mid = vec(la + at[1], lo + at[0] / Math.max(0.1, c)); this.deg = best; this.w = this.word(this.label, { prio: 50, ink: this.ink, weight: 600, size: 16 }); this.w.places = new Float32Array(9);
  }
  ground(f) { this.way.lift(f); }
  draw(c, V) {
    const { way } = this, { p, r, n } = way, e = V.e, L = V.L, hor = 1 / L, sh = Math.sqrt(1 - hor * hor), a = this.a * (this.still || this.done ? 1 : smooth(0, 0.16, this.t)); let any = false, x0 = 0, y0 = 0, q0 = 1; this.hr = 0;
    c.beginPath(); for (let i = 0; i < n; i++) { let x = p[3 * i] * r[i], y = p[3 * i + 1] * r[i], z = p[3 * i + 2] * r[i]; const d = (x * e[0] + y * e[1] + z * e[2]) / L; if (d < hor) { let ox = x - (d * e[0]) / L, oy = y - (d * e[1]) / L, oz = z - (d * e[2]) / L; const k = sh / (Math.hypot(ox, oy, oz) || 1); x = (e[0] / L) * hor + ox * k; y = (e[1] / L) * hor + oy * k; z = (e[2] / L) * hor + oz * k; } else any = true; const m = V.m, Q = m[3] * x + m[7] * y + m[11] * z + m[15], X = m[0] * x + m[4] * y + m[8] * z + m[12], Y = m[1] * x + m[5] * y + m[9] * z + m[13]; if (i && Q > V.near !== q0 > V.near) { const f = (V.near - q0) / (Q - q0); pt(c, V, x0 + (X - x0) * f, y0 + (Y - y0) * f, V.near); } if (Q > V.near) pt(c, V, X, Y, Q); x0 = X; y0 = Y; q0 = Q; } // what lies behind the Earth is laid along its edge
    if (!any) return; c.closePath(); c.fillStyle = this.ink; c.globalAlpha = a * 0.15; c.fill(); c.save(); c.clip(); c.strokeStyle = this.ink; c.lineJoin = "round"; c.globalAlpha = a * 0.026; for (let w = 46; w > 2; w -= 4) { c.lineWidth = w; c.stroke(); } c.restore(); way.project(V); c.beginPath(); way.trace(c, V, 0, way.km); shine(c, this.ink, a * 0.72, 1.2, 0.6); c.globalAlpha = 1;
    if (this.label) { const m = this.mid; if (V.at(m[0], m[1], m[2]) && V.face(m[0], m[1], m[2]) > 0.3) { this.hx = V.x; this.hy = V.y; this.hr = clamp((this.deg * 111) / V.kpp, 12, 90); this.w.ask(V.x, V.y, 0, a); const P = this.w.places, H = this.w.hh || 10; P[0] = V.x; P[1] = V.y - H; P[2] = 2; P[3] = V.x; P[4] = V.y + H * 0.6; P[5] = 2; P[6] = V.x; P[7] = V.y - H * 0.6; P[8] = -2; } }
  }
}
/** Rings that run out over the sea at their real speed, with time pressed together. They stop where land begins. */
class Wave extends Spot {
  constructor(x, P) {
    super(x, P); const n = (this.n = 300), G = P.G, land = x.kmh > 900 || !G.map, most = Math.min(x.kmh * x.hours, 19900); this.ink ||= "#bfe6f5"; this.far = new Float32Array(n + 1).fill(most); this.dir = new Float64Array(n * 2); for (let i = 0; i < n; i++) { this.dir[2 * i] = Math.cos((i / n) * 2 * Math.PI); this.dir[2 * i + 1] = Math.sin((i / n) * 2 * Math.PI); }
    const [la, lo] = x.at, U = this.p, E = vec(0, lo + 90), N = [E[1] * -U[2] + E[2] * U[1], E[2] * -U[0] + E[0] * U[2], E[0] * -U[1] + E[1] * U[0]]; this.E = E; this.N = N; const q = [0, 0, 0];
    if (!land) for (let i = 0; i < n; i++) { let on = 0, sea = false; for (let d = 15; d < most; d += 15) { this.to(i, d, q); const [a, b] = place(q); if (G.countryAt(a, b) >= 0) { if (sea) on += 15; if (on > 75) { this.far[i] = d - on; break; } } else { on = 0; sea = true; } } } // small islands do not stop it
    this.hours = []; for (let h = 1; h <= x.hours; h += x.hours > 9 ? 3 : x.hours > 4 ? 2 : 1) this.hours.push({ h, w: this.word(`${h} ${h === 1 ? "hour" : "hours"}`, { prio: 30 - h, size: 13, ink: "#cfe9f4" }) }); this.w = this.word(this.label || "", { prio: 68 }); this.total = 0; this.q = q;
  }
  to(i, d, out) { const a = d / KM, s = Math.sin(a), c = Math.cos(a), x = this.dir[2 * i], y = this.dir[2 * i + 1], { p, E, N } = this; for (let k = 0; k < 3; k++) out[k] = p[k] * c + (N[k] * x + E[k] * y) * s; }
  ring(c, V, d) { const { n, q } = this; let pen = false, k = 0; c.beginPath(); for (let j = 0; j <= n; j++) { const i = j % n; if (this.far[i] < d) { pen = false; continue; } this.to(i, d, q); if (!V.at(q[0] * 1.00005, q[1] * 1.00005, q[2] * 1.00005)) { pen = false; continue; } if (pen) c.lineTo(V.x, V.y); else c.moveTo(V.x, V.y); pen = true; k++; } return k; }
  draw(c, V, now) {
    const x = this.x, h = this.still ? x.hours : x.hours * clamp(this.age / (this.total || 1), 0, 1), d = h * x.kmh, a = this.a; c.lineCap = "round"; for (const o of this.hours) { if (o.h > h + 1e-6) continue; if (!this.ring(c, V, o.h * x.kmh)) continue; c.strokeStyle = this.ink; const f = a * (this.still ? 1 : smooth(0, 0.35, h - o.h)); c.globalAlpha = f * 0.42; c.lineWidth = 1; c.stroke(); this.tag(o, o.h * x.kmh, V, f * 0.85); }
    if (d > 4 && !(this.still || h >= x.hours)) { const fade = (1 - smooth(0.93, 1, h / x.hours)) * mix(1, 0.62, d / (x.hours * x.kmh)); for (const [back, w, s] of [[80, 30, 0.05], [52, 20, 0.07], [28, 13, 0.1], [10, 7, 0.16], [0, 2, 0.95]]) { const r = d - back * Math.min(1, d / 300) - (back ? V.kpp * back * 0.12 : 0); if (r <= 2 || !this.ring(c, V, r)) continue; c.strokeStyle = this.ink; c.globalAlpha = a * fade * s; c.lineWidth = w; c.stroke(); } } c.globalAlpha = 1;
  }
  tag(o, d, V, a) { const n = this.n, w = o.w, P = (w.places ||= new Float32Array(3 * 8)); let any = false; for (let k = 0; k < 8; k++) { const i = Math.round(((k * 5 + 1) % 16) / 16 * n) % n; P[3 * k + 2] = 0; if (this.far[i] < d) continue; this.to(i, d, this.q); if (V.at(...this.q)) { P[3 * k] = V.x; P[3 * k + 1] = V.y - (w.hh || 8); P[3 * k + 2] = 2; any = true; } } if (any) w.ask(P[0], P[1], 0, a); }
  late(c, V, now, words) { if (!this.see(V)) { this.hr = 0; return; } const { x, y } = V, a = this.a * this.near; this.hx = x; this.hy = y; this.hr = 13; light(c, this.ink, x, y, 16, a * 0.5); c.globalAlpha = a; c.strokeStyle = this.ink; c.lineWidth = 1.5; c.fillStyle = "rgba(2,9,15,.72)"; c.beginPath(); c.arc(x, y, 5, 0, 7); c.fill(); c.stroke(); c.globalAlpha = 1; words.block(x - 7, y - 7, x + 7, y + 7); if (this.label) this.w.ask(x, y, 10, a); }
}
/** The flat part of a blast: words of the rings, and what is seen of it from very far away. The rest is in scene-fx.js. */
class Boom extends Spot {
  constructor(x, P) { super({ ...x, rings: (x.rings || []).filter((r) => r.km > 0).sort((a, b) => a.km - b.km) }, P); const p = this.p, E = vec(0, x.at[1] + 90); this.E = E; this.N = [E[2] * p[1] - E[1] * p[2], E[0] * p[2] - E[2] * p[0], E[1] * p[0] - E[0] * p[1]]; this.tags = this.x.rings.map((r, i) => { const far = r.km >= 10 ? Math.round(r.km).toLocaleString("en-IN") : r.km, w = this.word(/\d\s*(km|kilomet|m\b)/.test(r.label || "") ? r.label : r.label ? `${r.label}, ${far} km` : `${far} km`, { prio: 66 - i, size: 14, ink: ["#ffc4b6", "#ffd2b0", "#ffe6bd", "#eef2f4"][Math.min(i, 3)] }); w.places = new Float32Array(24); w.ring = r; return w; }); this.w = this.word(this.label || "", { prio: 72 }); this.fx = null; }
  late(c, V, now, words) {
    const ok = this.see(V), { x, y } = V, a = this.a * this.near; this.hr = 0; if (this.near < 0.02) return; const s = this.still ? 9 : this.age, px = this.fx?.px ?? 99, tilt = this.P.flat;
    if (ok && px < 34 && s > 0) { const f = 1 - smooth(16, 34, px), big = this.x.power !== "volcano"; if (big && !this.still && s < 5) { const hot = Math.exp(-s / 0.9); light(c, "#ffffff", x, y, 26 + 60 * hot, a * f * hot); light(c, "#ffb066", x, y, 50, a * f * Math.exp(-s / 2) * 0.8); const k = 1 - Math.exp(-s / 1.6); c.globalAlpha = a * f * (1 - smooth(2, 5, s)) * 0.6; c.strokeStyle = "#ffe0bd"; c.lineWidth = 1.5; c.beginPath(); c.ellipse(x, y, 8 + 70 * k, (8 + 70 * k) * tilt, 0, 0, 7); c.stroke(); } const m = f * smooth(0.4, 1.6, s); light(c, RED, x, y, 20, a * m * 0.5); c.globalAlpha = a * m; c.strokeStyle = RED; c.fillStyle = "rgba(18,4,3,.72)"; c.lineWidth = 1.6; c.beginPath(); c.arc(x, y, 6, 0, 7); c.fill(); c.stroke(); c.fillStyle = "#ffd9cf"; c.beginPath(); c.arc(x, y, 2, 0, 7); c.fill(); words.block(x - 8, y - 8, x + 8, y + 8); c.globalAlpha = 1; }
    if (ok) { this.hx = x; this.hy = y; this.hr = 15; if (this.label && s > 0.8) this.w.ask(x, y, 12, a); }
    const head = (this.P.G.at.head || 0) * RAD, p = this.p; if (this.fx) for (let i = 0; i < this.tags.length; i++) { const w = this.tags[i], m = this.fx.marks[i], r = w.ring.km; w.off = 0; if (m.a < 0.05 || r / V.kpp < 14 || r / V.kpp > V.w * 1.6) continue; const A = r / KM, sa = Math.sin(A), ca = Math.cos(A), g = 1 + this.g / KM, P = w.places; let any = false; for (let k = 0; k < 8; k++) { const t = head + [100, 125, 75, 255, 235, 285, 180, 0][k] * RAD, u = Math.cos(t) * sa, v = Math.sin(t) * sa; P[3 * k + 2] = 0; if (V.at((p[0] * ca + this.N[0] * u + this.E[0] * v) * g, (p[1] * ca + this.N[1] * u + this.E[1] * v) * g, (p[2] * ca + this.N[2] * u + this.E[2] * v) * g)) { P[3 * k] = V.x; P[3 * k + 1] = V.y; P[3 * k + 2] = k < 3 ? 1 : k < 6 ? -1 : k === 6 ? 2 : -2; any = true; } } if (any) { w.ask(P[0], P[1], 7, a * m.a * (this.done || this.still ? 1 : smooth(0.5, 0.64, this.t))); w.key = 10; } }
  }
}
export const KINDS = { area: Area, line: Line, wave: Wave, blast: Boom, route: Route, strike: Strike, mark: Mark }; // also the order in which they are painted
