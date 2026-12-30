// Plays a scene (data/scenes/<id>.json) on the globe like a film: flies from step to step and draws what happens there.
// Emits "step" (a new step begins), "state" (playing or not), "end". The words of a step and the buttons are made elsewhere.
import { RAD, clamp, mix, smooth, wrap, vec, place, km as dist, sunAt } from "./geo.js";
import { KINDS, View, Words, RED } from "./scene-draw.js";
import { Blast } from "./scene-fx.js";
const KM = 6371, DAY = 864e5;

/** "1945-08-06T08:15+09:00", "1945-08-06", "1945" or "-0331-10-01" -> milliseconds. Without a time it is noon by the sun at that longitude. */
export function moment(iso, lon = 0) {
  const m = /^([-+]?\d{1,6})(?:-(\d\d))?(?:-(\d\d))?(?:T(\d\d):?(\d\d)?(?::?(\d\d)(?:\.\d+)?)?)?\s*(Z|[+-]\d\d:?\d\d)?$/.exec(String(iso ?? "").trim()); if (!m) return null;
  const d = new Date(0); d.setUTCFullYear(+m[1], (m[2] || 7) - 1, +(m[3] || 1)); let t = d.getTime(); if (m[4] === undefined) return t + DAY / 2 - (wrap(lon) / 360) * DAY; t += (+m[4] * 60 + +(m[5] || 0)) * 6e4 + +(m[6] || 0) * 1e3; const z = m[7]; if (z && z !== "Z") t -= (z[0] === "-" ? -1 : 1) * (+z.slice(1, 3) * 60 + +z.slice(-2)) * 6e4; return z ? t : t - (wrap(lon) / 360) * DAY;
}
/** Milliseconds -> year with decimals; BC is negative. */
export function yearOf(ms) { const d = new Date(ms), y = d.getUTCFullYear(), a = new Date(0), b = new Date(0); a.setUTCFullYear(y, 0, 1); b.setUTCFullYear(y + 1, 0, 1); return y + (ms - a) / (b - a); }

export class ScenePlayer extends EventTarget {
  constructor(G, { canvas }) { super(); this.G = G; this.canvas = canvas; this.c = canvas.getContext("2d"); this.V = new View(); this.scene = null; this.step = 0; this.t = 0; this.playing = false; this.covers = []; this.boxes = []; this.words = new Words(); this.things = []; this.problems = []; this.flat = 1; this.turn = 0; this.veil = 0; this.lastFlash = -1e9; this.light = { sun: null, eye: null, w: 0, h: 0, dpr: 1, vis: 1, still: false }; }
  /** Loads a scene by its id (or takes the scene itself) and starts the flight to its first step. Resolves when it is ready to play. */
  async open(what) {
    const turn = ++this.turn; let s = what; if (typeof what === "string") { const r = await fetch(new URL(`../data/scenes/${encodeURIComponent(what)}.json`, import.meta.url)); if (!r.ok) throw new Error(`No scene called ${what}`); s = await r.json(); } if (turn !== this.turn) return null; this.#clear(); if (!s?.steps?.length) throw new Error("This scene has no steps"); this.scene = s; this.problems = [];
    // step times: when each begins, and in which year
    const lon = (x) => x.view?.lon ?? s.at?.[1] ?? 0; this.times = s.steps.map((x) => moment(x.iso, lon(x))); this.years = s.steps.map((x, i) => (typeof x.year === "number" ? x.year : this.times[i] !== null ? yearOf(this.times[i]) : null)); for (let i = 0; i < this.years.length; i++) if (this.years[i] === null) this.years[i] = i ? this.years[i - 1] : s.year ?? 0;
    this.ms = s.steps.map((x) => clamp(+x.ms || 8000, 1500, 60000)); const kinds = Object.keys(KINDS);
    (s.things || []).forEach((x, i) => { try { if (!KINDS[x.type]) throw new Error(`unknown type "${x.type}"`); const t = new KINDS[x.type](x, this); if (t.first < 0 || t.first >= s.steps.length) throw new Error(`"s" begins at step ${t.first}, there are ${s.steps.length} steps`); t.order = kinds.indexOf(x.type); if (x.type === "blast") { t.fx = new Blast(this.G, t.x); t.label = x.label || ""; } this.things.push(t); } catch (e) { this.problems.push(`thing ${i} (${x?.type}): ${e.message}`); } }); if (this.problems.length) console.warn("Scene", s.id, this.problems.join("; "));
    this.things.sort((a, b) => a.order - b.order); this.#pace(); this.lifted = -1e9; this.go(0, true); return s;
  }
  close() { this.turn++; if (!this.scene) return; this.pause(); this.#clear(); this.scene = null; this.G.moved = true; const c = this.c; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, this.canvas.width, this.canvas.height); }
  play() { if (!this.scene || this.playing) return; if (this.step >= this.scene.steps.length - 1 && this.t >= 1) this.go(0); this.playing = true; this.dispatchEvent(new Event("state")); }
  pause() { if (!this.playing) return; this.playing = false; this.dispatchEvent(new Event("state")); }
  next() { if (this.scene && this.step < this.scene.steps.length - 1) this.go(this.step + 1); }
  back() { if (this.scene) this.go(this.t > 0.35 || this.step === 0 ? this.step : this.step - 1); }
  /** Flies to a step and starts it from its beginning. */
  go(i, first) {
    if (!this.scene) return; const G = this.G, n = (this.step = clamp(Math.round(i), 0, this.scene.steps.length - 1)), was = this.when; this.t = 0; this.since = 0; this.whenFrom = was; const v = (this.view = this.#view(n)), a = G.at; this.hold = false; this.dirty = true;
    const far = dist([a.lat, a.lon], [v.lat, v.lon]) / KM, zoom = Math.abs(Math.log(Math.max(a.alt, 1e-5) / v.alt)), spin = Math.abs(wrap(v.head - (a.head || 0))) / 90; this.flight = G.still ? 0 : clamp(700 + far * 1000 + zoom * 430 + spin * 420, 900, 5200); if (!G.still && far < 0.002 && zoom < 0.05 && spin < 0.05) this.flight = 500;
    G.idle = false; G.fly(v.lat, v.lon, v.alt, Math.max(1, this.flight), { head: v.head, pitch: v.pitch ?? undefined }); this.flew = 0; this.arrived = G.still; this.base = null; if (first) for (const t of this.things) t.a = 0; this.dispatchEvent(new Event("step"));
  }
  /** Jumps to a moment inside a step without flying (used for tests and for dragging along the film). */
  seek(i, t = 0) { if (!this.scene) return; const still = this.G.still; this.G.still = true; this.go(i); this.G.still = still; this.arrived = true; this.t = clamp(t, 0, 1); this.flew = 1e9; this.jump = true; }
  /** The moment shown, in milliseconds: moves with the step, but not so far that day and night would flicker. */
  get when() {
    if (!this.scene) return null; const i = this.step, a = this.times[i]; if (a === null) return null; const b = this.times[i + 1], span = clamp(b === null || b === undefined ? 3e5 : b - a, 0, 54e5); let t = a + span * this.t;
    if (!this.arrived && this.whenFrom !== null && this.whenFrom !== undefined && this.flight) { const k = smooth(0, 1, this.flew / this.flight); let d = (((this.whenFrom - t) % DAY) + DAY) % DAY; if (d > DAY / 2) d -= DAY; t += d * (1 - k); } return t; // during the flight the light turns to the new time of day
  }
  /** True when this step asks for the light of its own hour. */
  get sun() { return !!this.scene?.steps[this.step]?.sun && this.times[this.step] !== null; }
  get year() { if (!this.scene) return null; const a = this.years[this.step], b = this.years[this.step + 1]; return b === undefined || b < a ? a : mix(a, b, this.arrived ? this.t * 0.98 : 0); }
  /** The thing under a point of the screen. */
  hit(x, y) {
    if (!this.scene) return null; let best = null, d = 1e9; for (const t of this.things) { if (t.a < 0.3) continue; if (t.hr) { const e = Math.hypot(x - t.hx, y - t.hy); if (e < t.hr + 4 && e - (t.order || 0) * 3 < d) { d = e - (t.order || 0) * 3; best = { label: t.label || (t.x.type === "strike" ? "Strike" : ""), note: t.note || "", type: t.x.type }; } } }
    if (!best || !best.label) for (const w of this.words.list) if (w.on && w.a > 0.3 && Math.abs(x - w.bx) < w.w / 2 + 5 && Math.abs(y - w.by) < w.hh + 4) { best = { label: w.text, note: w.of?.note || "", type: w.of?.x.type }; break; } return best && (best.label || best.note) ? best : null;
  }
  // ---- inside ----
  #clear() { for (const t of this.things) t.fx?.gone(); this.things = []; this.words.list = []; this.veil = 0; this.boxes.length = 0; }
  /** Things that begin in the same step follow each other, so that no two flashes fall together. */
  #pace() {
    const s = this.scene, by = new Map(); for (const t of this.things) { t.sec = this.ms[t.first] / 1000; if (t.x.type === "strike") (by.get(t.first) || by.set(t.first, []).get(t.first)).push(t); if (t.x.type === "wave") { t.total = 0; for (let k = t.first; k <= Math.min(t.last, s.steps.length - 1); k++) t.total += this.ms[k] / 1000; } }
    for (const [step, list] of by) { list.sort((a, b) => this.scene.things.indexOf(a.x) - this.scene.things.indexOf(b.x)); const gap = Math.min(0.13, 0.52 / Math.max(1, list.length - 1)), first = list.some((t) => t.x.from) ? 0.3 : 0.12; list.forEach((t, i) => { t.hit = t.x.t ?? first + i * gap; t.calm = (gap * this.ms[step]) / 1000 < 0.36; }); }
  }
  /** The camera of a step: from the file, a little farther away when a cloud has to fit in. */
  #view(n) {
    const s = this.scene; let v = null; for (let k = n; k >= 0 && !v; k--) v = s.steps[k].view; v ||= { lat: s.at?.[0] ?? 0, lon: s.at?.[1] ?? 0, km: 3000 }; const out = { lat: v.lat, lon: v.lon, alt: clamp(v.km || 3000, 0.4, 21000) / KM, head: v.head || 0, pitch: v.pitch ?? null, to: 0, ahead: 0 };
    for (const t of this.things) if (t.fx && t.first <= n && t.last >= n && t.fx.kind !== "bomb" && this.#cloud(t, n)[0] > 0.5 && dist(t.x.at, [v.lat, v.lon]) < Math.max(4, v.km * 0.4) && v.km > t.fx.top * 0.25) {
      const deg = clamp(v.pitch ?? 40, 0, 74), p = deg * RAD; if (deg < 24) continue; const H = Math.cos(p) / Math.tan((90 - deg + 7.5) * RAD), need = t.fx.top / Math.max(0.05, Math.cos(p) - H * Math.tan((90 - deg - 12.5) * RAD)); // foot of the cloud 7.5 degrees below the middle, its top 12.5 above
      if (need <= v.km) continue; out.to = Math.max(out.to, need / KM); if (t.first < n) out.alt = out.to * 0.97; out.ahead = Math.max(out.ahead, need * (Math.sin(p) - H)); }
    return out;
  }
  /** How much of a cloud is left in step n: [cap and column, low smoke]. It clears with real time, and when a step looks down on the ground. */
  #cloud(t, n) {
    if (n <= t.first || t.fx.kind === "volcano") return [1, 1, false]; const a = this.times[t.first], b = this.times[n], gone = a === null || b === null ? (n - t.first > 2 ? 1e9 : 0) : (b - a) / 6e4, k = this.scene.steps[n].view?.pitch ?? 40, up = 1 - smooth(20, 50, gone); return [up * smooth(30, 42, k), (1 - smooth(600, 1500, gone)) * mix(0.35, 1, smooth(20, 42, k)), gone > 30 && gone < 1500];
  }
  /** A slow turn or drift while a step plays. Stops for good (until the next step) when a person moves the globe. */
  #drift() {
    const G = this.G, a = G.at, v = this.view; if (G.still || this.hold || G.rider) return; if (G.goal || (G.zoomTo ?? null) !== null) { if (this.base) this.hold = true; return; }
    if (!this.base) { this.base = { lat: a.lat, lon: a.lon, alt: a.alt, head: a.head ?? 0 }; this.set = null; if (dist([a.lat, a.lon], [v.lat, v.lon]) > Math.max(1, v.alt * KM * 0.2)) { this.hold = true; return; } } // the flight was broken off by hand
    const l = this.set; if (l && (Math.abs(a.lat - l.lat) > 1e-9 || Math.abs(a.lon - l.lon) > 1e-9 || Math.abs(a.alt - l.alt) > 1e-10 || Math.abs(wrap((a.head ?? 0) - l.head)) > 1e-6)) { this.hold = true; return; } if (!this.playing && !this.jump) return;
    const t = this.t, k = ((t * t) / (t + 0.1)) * 1.1, b = this.base, way = this.step % 2 ? -1 : 1, near = v.alt * KM < 1600 && (v.pitch ?? 0) > 12 && "head" in a; if (near) a.head = wrap(b.head + 7 * k * way); else a.lon = wrap(b.lon + 2.4 * k * Math.min(1, v.alt * 1.4) * way); const push = this.view.to, u = smooth(0.02, 0.92, t); a.alt = push > b.alt ? Math.exp(mix(Math.log(b.alt), Math.log(push), u)) : b.alt * (1 - 0.045 * k); if (this.view.ahead) { const d = (this.view.ahead / KM / RAD) * (push > b.alt * 1.1 ? (a.alt - b.alt) / (push - b.alt) : u), h = a.head * RAD || 0; a.lat = clamp(b.lat + d * Math.cos(h), -84, 84); a.lon = wrap(b.lon + (d * Math.sin(h)) / Math.max(0.1, Math.cos(b.lat * RAD))); } this.set = { lat: a.lat, lon: a.lon, alt: a.alt, head: a.head ?? 0 }; G.moved = true;
  }
  #ground(now) { // hills may arrive later than the scene
    const G = this.G, alt = G.at.alt; if (!G.heightAt || alt > 0.12 || now - this.lifted < 900) return; this.lifted = now; const high = (la, lo) => { const m = G.heightAt(la, lo); return Number.isFinite(m) ? Math.max(0, m) / 1000 : 0; }, f = (x, y, z) => { const q = place([x, y, z]); return high(q[0], q[1]); }; const here = vec(G.at.lat, G.at.lon), reach = Math.cos(Math.min(1.2, alt * 6 + 0.01)); for (const t of this.things) { if (t.a < 0.01) continue; t.ground((x, y, z) => (x * here[0] + y * here[1] + z * here[2] > reach ? f(x, y, z) : 0)); t.fx?.drape(high); } this.dirty = true;
  }
  frame(now, dt) {
    const s = this.scene, G = this.G; if (!s || !G.vp) return; const real = Math.min(0.3, Math.max(0, (now - (this.last ?? now)) / 1000)); this.last = now; const c = this.c, V = this.V, still = !!G.still; V.update(G);
    // time
    if (!this.arrived) { this.flew += real * 1000; if (this.flew >= this.flight * 0.92 || (!G.goal && this.flew > 120)) this.arrived = true; }
    const ms = this.ms[this.step]; if (this.playing && this.arrived) { this.t = Math.min(1, this.t + (real * 1000) / ms); if (this.t >= 1) { if (this.step < s.steps.length - 1) this.go(this.step + 1); else { this.pause(); this.dispatchEvent(new Event("end")); } } } if (this.arrived) this.#drift(); this.#ground(now);
    // skip the work when nothing on the picture can have changed
    const a = G.at, m = G.vp, key = m[0] * 3 + m[1] * 5 + m[4] * 7 + m[6] * 9 + m[12] * 11 + m[13] * 13 + m[14] * 17 + m[15] * 19 + G.w + G.h * 2; const busy = this.playing || !this.arrived || this.dirty || this.words.busy || this.fading || key !== this.key; this.key = key; if (!busy) return; this.dirty = false;
    const d = G.dpr || 1, W = Math.round(G.w * d), H = Math.round(G.h * d); if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; } c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, G.w, G.h);
    { const e = G.eye, p = vec(a.lat, a.lon), x = e[0] - p[0], y = e[1] - p[1], z = e[2] - p[2]; this.flat = clamp((x * p[0] + y * p[1] + z * p[2]) / Math.hypot(x, y, z), 0.25, 1); } // how round a circle on the ground looks
    const L = this.light, su = G.u?.sun?.value; L.sun = su ? (this.sunv ||= [0, 0, 0]) : vec(...sunAt(this.when ?? now)); if (su) { L.sun[0] = su.x; L.sun[1] = su.y; L.sun[2] = su.z; } L.eye = G.eye; L.w = G.w; L.h = G.h; L.dpr = d; L.still = still; let white = 0; this.fading = false; const words = this.words; words.begin(this.covers);
    for (const t of this.things) {
      const on = this.step >= t.first && this.step <= t.last, to = on ? 1 : 0; t.a = still || this.jump ? to : clamp(t.a + (on ? real * 2.6 : -real * 1.7), 0, 1); if (t.a !== to) this.fading = true; if (t.a <= 0) { t.hr = 0; if (t.fx) t.fx.group.visible = false; continue; }
      if (on || !t.live) { t.live = true; const first = this.step === t.first; t.still = still; t.done = this.step > t.first; t.t = still ? 1 : this.t; let age = this.t * ms, after = t.done ? this.t * ms : 0; for (let k = t.first; k < this.step; k++) { age += this.ms[k]; if (k > t.first) after += this.ms[k]; } if (!this.arrived && t.done) after += this.flew * 0.7; t.age = age / 1000; t.after = after / 1000; if (first && !this.arrived) t.t = 0; }
      if (t.fx) { const p = t.p, r = 1 + (t.g + t.fx.top * 0.4) / KM; V.at(p[0] * r, p[1] * r, p[2] * r); L.vis = V.hid(p[0] * r, p[1] * r, p[2] * r) ? 0 : V.face(p[0], p[1], p[2]) || 0; const age = t.done || still ? t.age + (still ? 14 : 0) : t.age - Math.min(0.5, t.sec * 0.06); t.age = Math.max(0, age); if (on) { const [up, low] = (t.left = t.leftAt === this.step ? t.left : ((t.leftAt = this.step), this.#cloud(t, this.step))), f = still || this.jump ? 1 : 1 - Math.exp(-1.7 * real); t.fx.up = mix(t.fx.up, up, f); t.fx.low = mix(t.fx.low, low, f); t.fx.smoke = t.left[2]; if (Math.abs(t.fx.up - up) + Math.abs(t.fx.low - low) > 0.01) this.fading = true; } t.fx.group.updateMatrixWorld(); t.fx.frame(age, t.a, L); if (!still && on) white = Math.max(white, t.fx.flash(age) * L.vis * smooth(60, 300, t.fx.px ?? 0) * (age < 4 ? 1 : 0)); }
      t.draw(c, V, now, words);
    }
    for (const t of this.things) if (t.a > 0) t.late(c, V, now, words); words.end(c, V, Math.min(real, 0.1), still || this.jump, 1); this.jump = false;
    this.boxes.length = 0; for (const w of words.list) if (w.on) this.boxes.push((w.box ||= [0, 0, 0, 0])) && ((w.box[0] = w.bx - w.w / 2 - 4), (w.box[1] = w.by - w.hh - 2), (w.box[2] = w.bx + w.w / 2 + 4), (w.box[3] = w.by + w.hh + 2));
    // the flash lights the whole picture once; never twice within three seconds
    if (white > 0.02) { if (!this.white && now - this.lastFlash < 3000) this.mild = true; else if (!this.white) this.mild = false; this.white = true; this.lastFlash = now; c.globalAlpha = Math.min(0.94, white ** 0.75) * (this.mild ? 0.15 : 1); c.fillStyle = "#fffaf0"; c.fillRect(0, 0, G.w, G.h); c.globalAlpha = 1; } else this.white = false;
  }
}
