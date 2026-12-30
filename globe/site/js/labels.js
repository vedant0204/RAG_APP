// Names, city dots, sea routes and events, drawn on a flat sheet above the globe. Keeps words from covering each other.
import { RAD, clamp, vec, mix } from "./geo.js";
const FONT = 'Mukta, "Noto Sans", system-ui, sans-serif';
const MAJOR = new Set(["Strait of Hormuz", "Suez Canal", "Bab el-Mandeb Strait", "Malacca Strait", "Panama Canal", "Cape of Good Hope"]);
export const shown = (n) => ({ "Bab el-Mandeb Strait": "Bab el-Mandeb", "Oresund Strait": "Danish straits", "Malacca Strait": "Strait of Malacca", "Dover Strait": "Strait of Dover", "Gibraltar Strait": "Strait of Gibraltar", "Magellan Strait": "Strait of Magellan" })[n] || n;
export const the = (n) => (n.startsWith("Bab") ? "" : "the ") + shown(n);

export class Labels {
  constructor(canvas, globe, { countries, cities, seas, gates }) {
    Object.assign(this, { canvas, globe, countries, cities, seas, gates }); this.ctx = canvas.getContext("2d"); this.live = new Map(); this.hits = []; this.pins = []; this.showPins = true; this.closed = []; this.width = new Map(); this.picked = -1;
    const n = cities.name.length; this.p = new Float32Array(n * 3); this.cells = new Map(); for (let i = 0; i < n; i++) { const la = cities.lat[i] / 1e3, lo = cities.lon[i] / 1e3; this.p.set(vec(la, lo, 1.0005), 3 * i); const k = Math.floor((la + 90) / 10) * 36 + Math.floor((lo + 180) / 10); let c = this.cells.get(k); if (!c) this.cells.set(k, (c = { mid: vec(Math.floor(la / 10) * 10 + 5, Math.floor(lo / 10) * 10 + 5), list: [] })); c.list.push(i); }
    this.cp = countries.map((c) => vec(...c.at)); this.sp = seas.map((s) => vec(s[1], s[2])); this.gp = gates.map((g) => vec(g.lat, g.lon, 1.0015));
  }
  resize() { const d = Math.min(devicePixelRatio || 1, 2), { w, h } = this.globe; this.canvas.width = w * d; this.canvas.height = h * d; this.d = d; this.dirty = true; }
  /** Zoom as map makers count it: 3 is the whole Earth, 9 is a city region. */
  get zoom() { const g = this.globe; return Math.log2((2 * Math.PI * ((0.5 * g.h) / Math.tan((g.cam.fov * RAD) / 2) / (g.at.alt + (g.at.alt > 1 ? 1 : g.at.alt)))) / 256); }
  measure(t, f) { const k = f + t; let w = this.width.get(k); if (w === undefined) { this.ctx.font = f; w = this.ctx.measureText(t).width; this.width.set(k, w); } return w; }
  draw(now) {
    const g = this.globe, c = this.ctx; if (!g.vp) return; const busy = g.moved || this.dirty || this.fading || (this.showPins && this.pins.length); if (!busy || (!g.moved && !this.dirty && now - (this.last || 0) < 60)) return; const dt = Math.min(0.1, (now - (this.last || now)) / 1000); this.last = now; this.dirty = false; g.moved = false;
    c.setTransform(this.d, 0, 0, this.d, 0, 0); c.clearRect(0, 0, g.w, g.h); this.hits = []; const z = this.zoom, R = (0.5 * g.h) / Math.tan((g.cam.fov * RAD) / 2) / g.at.alt, boxes = [], want = [], night = g.dark;
    const add = (key, p, text, o) => { const s = g.spot(p); if (!s || s[0] < -80 || s[0] > g.w + 80 || s[1] < -20 || s[1] > g.h + 20) return false; const e = g.eye, x = e[0] - p[0], y = e[1] - p[1], q = e[2] - p[2], face = (p[0] * x + p[1] * y + p[2] * q) / Math.hypot(x, y, q); if (face < 0.2) return false; want.push({ key, p, text, s, ...o, alpha: (o.alpha ?? 1) * clamp((face - 0.2) / 0.25, 0.25, 1) }); return true; };
    // the search box, the card and the buttons cover part of the sheet: no words under them; and none under an event mark
    for (const r of this.covers || []) boxes.push(r); if (this.showPins) for (const m of this.#gather(z)) boxes.push([m.x - m.r - 2, m.y - m.r - 1, m.x + m.r + 2, m.y + m.r + 1]);
    // sea routes
    this.gates.forEach((r, i) => { const big = MAJOR.has(r.name), shut = this.closed.includes(r.name); if (z < (shut ? 0 : big ? 2.6 : 4.4)) return; add("g" + i, this.gp[i], shown(r.name), { kind: "gate", prio: shut ? 200 : 90 + (big ? 5 : 0), font: `500 ${big ? 13.5 : 13}px ${FONT}`, ink: shut ? "255,110,88" : "165,222,240", go: { type: "gate", name: r.name }, mark: "gate", shut }); });
    // countries
    if (z < 6.8) this.countries.forEach((r, i) => { if (!r.pop && r.rank > 4) return; const need = r.rank + (this.quiet ? 0.75 : 0.1); if (z < need) return; const size = clamp(11.5 + (z - need) * 1.7, 12, 18); add("c" + i, this.cp[i], r.short.length > 14 && r.name.length > r.short.length ? r.short : r.name, { kind: "country", prio: 70 - r.rank * 4, font: `600 ${Math.round(size)}px ${FONT}`, ink: i === this.picked ? "255,255,255" : "228,236,241", alpha: i === this.picked ? 1 : 0.86 * (1 - clamp((z - 5.9) / 0.9, 0, 1)), go: { type: "country", id: i } }); });
    // seas
    this.seas.forEach((r, i) => { const px = r[4] * R * RAD, w = this.measure(r[0], `400 14px ${FONT}`); if (px < w * 1.25 || px > w * 26) return; add("s" + i, this.sp[i], r[0], { kind: "sea", prio: 30, font: `400 14px ${FONT}`, ink: "128,176,206", alpha: 0.75, go: { type: "sea", id: i } }); });
    // cities
    const least = Math.pow(10, 7 - (z - 3.15) * 0.66) / 1e3, e = g.eye, L = Math.hypot(...e); let left = 420;
    const mine = this.city; if (mine >= 0) add("t" + mine, [this.p[3 * mine], this.p[3 * mine + 1], this.p[3 * mine + 2]], this.cities.name[mine], { kind: "city", prio: 999, font: `600 16px ${FONT}`, ink: "255,255,255", alpha: 1, go: { type: "city", id: mine }, mark: "city", big: 9999 }); // the open city always keeps its name
    for (const cell of this.cells.values()) { const m = cell.mid, dot = (m[0] * e[0] + m[1] * e[1] + m[2] * e[2]) / L; if (dot < 1 / L - 0.12) continue; const s = g.spot(m); if (g.at.alt < 0.9 && s) { const far = 11 * RAD * R * 1.6; if (s[0] < -far || s[0] > g.w + far || s[1] < -far || s[1] > g.h + far) continue; } for (const i of cell.list) { if (this.cities.pop[i] < least || left < 0) break; if (i === mine) continue; const v = this.cities.pop[i]; if (add("t" + i, [this.p[3 * i], this.p[3 * i + 1], this.p[3 * i + 2]], this.cities.name[i], { kind: "city", prio: 40 + Math.log10(v + 1) * 5, font: `500 ${v > 3000 ? 14 : 13}px ${FONT}`, ink: "240,244,247", alpha: 0.94, go: { type: "city", id: i }, mark: "city", big: v })) left--; } }
    want.sort((a, b) => b.prio - a.prio); const keep = new Set();
    const free = (x0, y0, x1, y1) => { for (const b of boxes) if (x0 < b[2] && x1 > b[0] && y0 < b[3] && y1 > b[1]) return false; return true; };
    for (const r of want) { const w = this.measure(r.text, r.font), h = 9; let ox = 0, ok = false; const [x, y] = r.s; const spots = r.mark ? [[8, 0, "left"], [-8, 0, "right"], [0, -14, "center"]] : r.kind === "country" ? [[0, 0, "center"], [0, 19, "center"], [0, -19, "center"]] : [[0, 0, "center"]]; const old = this.live.get(r.key); if (old?.spot && r.mark) spots.unshift(old.spot); for (const q of spots) { const x0 = q[2] === "left" ? x + q[0] : q[2] === "right" ? x + q[0] - w : x + q[0] - w / 2; if (free(x0 - 5, y + q[1] - h, x0 + w + 5, y + q[1] + h)) { boxes.push([x0 - 5, y + q[1] - h, x0 + w + 5, y + q[1] + h], ...(r.mark ? [[x - 5, y - 5, x + 5, y + 5]] : [])); r.spot = q; r.x0 = x0; r.w = w; ok = true; break; } } if (!ok) continue; keep.add(r.key); const o = this.live.get(r.key); this.live.set(r.key, { ...r, a: o ? o.a : 0 }); if (r.go) this.hits.push({ x0: r.x0 - 4, y0: y + r.spot[1] - 11, x1: r.x0 + w + 4, y1: y + r.spot[1] + 11, go: r.go, z: 1 }, ...(r.mark ? [{ x0: x - 9, y0: y - 9, x1: x + 9, y1: y + 9, go: r.go, z: 1 }] : [])); if (boxes.length > 260) break; }
    this.fading = false; c.lineJoin = "round"; c.textBaseline = "middle";
    for (const [k, r] of this.live) {
      const on = keep.has(k), to = on ? 1 : 0; r.a = g.still ? to : clamp(r.a + (on ? dt : -dt) * 5, 0, 1); if (r.a !== to) this.fading = true; if (!on && r.a <= 0) { this.live.delete(k); continue; } const s = on ? r.s : g.spot(r.p); if (!s) { this.live.delete(k); continue; } const a = r.a * (r.alpha ?? 1), [x, y] = s, q = r.spot;
      if (r.mark === "city") { c.beginPath(); c.arc(x, y, r.big > 3000 ? 2.6 : 2, 0, 7); c.fillStyle = `rgba(255,255,255,${a})`; c.fill(); c.lineWidth = 1; c.strokeStyle = `rgba(0,0,0,${a * 0.6})`; c.stroke(); }
      if (r.mark === "gate") { const m = r.shut ? 6.5 : 4.5; c.beginPath(); c.moveTo(x, y - m); c.lineTo(x + m, y); c.lineTo(x, y + m); c.lineTo(x - m, y); c.closePath(); c.fillStyle = r.shut ? `rgba(255,74,52,${a})` : `rgba(4,14,20,${a * 0.7})`; c.fill(); c.lineWidth = 1.4; c.strokeStyle = `rgba(${r.ink},${a})`; c.stroke(); }
      c.font = r.font; c.textAlign = q[2]; c.lineWidth = 3.2; c.strokeStyle = `rgba(0,4,8,${a * 0.6})`; c.strokeText(r.text, x + q[0], y + q[1] + 1); c.fillStyle = `rgba(${r.ink},${a})`; c.fillText(r.text, x + q[0], y + q[1] + 1);
    }
    if (this.showPins) this.#pins(now, z);
  }
  /** Events that sit close together on the screen become one mark. */
  #gather(z) {
    const g = this.globe, groups = (this.groups = []), step = z < 3.8 ? 30 : 22;
    for (const p of this.pins) { if ((p.min && z < p.min) || (this.quiet && p.sure === 0 && z < 3.7)) continue; const s = g.spot((p.p ||= vec(p.at[0], p.at[1], 1.001))); if (!s || s[0] < -20 || s[0] > g.w + 20 || s[1] < -20 || s[1] > g.h + 20) continue; if ((this.covers || []).some((r) => s[0] > r[0] - 6 && s[0] < r[2] + 6 && s[1] > r[1] - 6 && s[1] < r[3] + 6)) continue; const m = groups.find((o) => Math.abs(o.x - s[0]) < step && Math.abs(o.y - s[1]) < step && o.shape === p.shape); if (m) m.list.push(p); else groups.push({ x: s[0], y: s[1], shape: p.shape, list: [p] }); }
    for (const m of groups) { const n = m.list.length; m.r = m.shape === "news" ? (n > 1 ? 8 + Math.min(3, Math.log2(n) * 0.8) : 4.2) : m.shape === "quake" ? 2.2 + (Math.max(...m.list.map((q) => q.mag)) - 4.6) * 3 : 7; } return groups;
  }
  #pins(now, z) {
    const g = this.globe, c = this.ctx, groups = this.groups;
    for (const p of this.pins) if (p.trail) { c.beginPath(); let pen = false; for (const t of p.trail) { const q = g.spot((t.p ||= vec(t[0], t[1], 1.001))); if (!q) { pen = false; continue; } if (pen) c.lineTo(...q); else c.moveTo(...q); pen = true; } c.strokeStyle = "rgba(150,226,214,.75)"; c.lineWidth = 1.6; c.stroke(); }
    for (const m of groups) {
      const { x, y } = m, p = m.list[0], n = m.list.length, hot = m.list.some((q) => q.id === this.hot) || this.over === m.list[0].id, news = m.shape === "news", ink = news ? "255,240,214" : m.shape === "quake" ? "196,176,255" : "150,226,214";
      if (news) { const r = m.r; if (p.fresh && !g.still) { const t = (now / 2600 + (p.id % 7) / 7) % 1; c.beginPath(); c.arc(x, y, r + t * 15, 0, 7); c.strokeStyle = `rgba(${ink},${(1 - t) * 0.5})`; c.lineWidth = 1.3; c.stroke(); } c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = hot ? "#fff" : n > 1 ? "rgba(255,240,214,.93)" : "rgba(12,14,16,.72)"; c.fill(); c.lineWidth = 1.8; c.strokeStyle = `rgba(${ink},1)`; c.stroke(); if (n > 1) { c.font = `600 11.5px ${FONT}`; c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "#17120a"; c.fillText(n > 99 ? "99" : n, x, y + 1); } else { c.beginPath(); c.arc(x, y, 1.6, 0, 7); c.fillStyle = hot ? "#17120a" : `rgba(${ink},1)`; c.fill(); } this.hits.push({ x0: x - r - 5, y0: y - r - 5, x1: x + r + 5, y1: y + r + 5, go: { type: "events", list: m.list }, z: 2 }); }
      else if (m.shape === "quake") { const r = m.r; for (const k of [1, 1.7]) { c.beginPath(); c.arc(x, y, r * k, 0, 7); c.strokeStyle = `rgba(${ink},${k === 1 ? 0.95 : 0.4})`; c.lineWidth = hot ? 2.2 : 1.3; c.stroke(); } this.hits.push({ x0: x - r - 6, y0: y - r - 6, x1: x + r + 6, y1: y + r + 6, go: { type: "events", list: m.list }, z: 2 }); }
      else { const r = 6; c.beginPath(); if (m.shape === "storm") { c.arc(x, y, 3, 0, 7); c.moveTo(x + 8, y); c.arc(x, y, 8, 0, 2.2); c.moveTo(x - 8, y); c.arc(x, y, 8, Math.PI, Math.PI + 2.2); } else { c.moveTo(x, y - r); c.lineTo(x + r, y + r * 0.8); c.lineTo(x - r, y + r * 0.8); c.closePath(); } c.fillStyle = "rgba(6,16,18,.6)"; if (m.shape !== "storm") c.fill(); c.strokeStyle = `rgba(${ink},1)`; c.lineWidth = hot ? 2.4 : 1.7; c.stroke(); this.hits.push({ x0: x - 11, y0: y - 11, x1: x + 11, y1: y + 11, go: { type: "events", list: m.list }, z: 2 }); }
    }
  }
  hit(x, y, slack = 0) { let best = null; for (const h of this.hits) if (x >= h.x0 - slack && x <= h.x1 + slack && y >= h.y0 - slack && y <= h.y1 + slack && (!best || h.z >= best.z)) best = h; return best?.go || null; }
}
