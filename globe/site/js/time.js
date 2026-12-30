// The time line at the foot of the page: 540 million years on one ruler, with more room for the years people ask about.
import { clamp, mix } from "./geo.js";

// Where a year sits on the ruler (0 = left end, 1 = now). Straight lines between these points.
const AT = [[-540e6, 0], [-252e6, 0.062], [-66e6, 0.124], [-2.6e6, 0.17], [-12e4, 0.19], [-21e3, 0.207], [-1e4, 0.222], [-3000, 0.27], [0, 0.372], [1000, 0.455], [1500, 0.548], [1800, 0.65], [1900, 0.735], [1950, 0.862], [2027, 1]];
const TICKS = [[-500e6, "500 million years ago", "500M"], [-250e6, "250M", ""], [-66e6, "66M", ""], [-1e4, "10,000 BC", ""], [-3000, "3000 BC", ""], [-1000, "", ""], [1, "AD 1", ""], [500, "", ""], [1000, "1000", ""], [1500, "1500", ""], [1700, "", ""], [1800, "1800", ""], [1900, "1900", "1900"], [1925, "1925", ""], [1950, "1950", "1950"], [1975, "1975", ""], [2000, "2000", "2000"]];

export const place01 = (y) => { if (y <= AT[0][0]) return 0; for (let i = 1; i < AT.length; i++) if (y <= AT[i][0]) return mix(AT[i - 1][1], AT[i][1], (y - AT[i - 1][0]) / (AT[i][0] - AT[i - 1][0])); return 1; };
export const yearAt = (x) => { x = clamp(x, 0, 1); for (let i = 1; i < AT.length; i++) if (x <= AT[i][1]) return mix(AT[i - 1][0], AT[i][0], (x - AT[i - 1][1]) / (AT[i][1] - AT[i - 1][1])); return AT.at(-1)[0]; };

/** A year the way people say it. */
export function sayYear(y) {
  if (y === null) return "Now"; const a = Math.abs(y);
  if (y < -1e6) { const m = a / 1e6; return `${m >= 20 ? Math.round(m) : m.toFixed(1).replace(".0", "")} million years ago`; }
  if (y < -10500) return `${(Math.round(a / 1000) * 1000).toLocaleString("en-GB")} years ago`;
  if (y < 0) return `${Math.max(1, Math.floor(a)).toLocaleString("en-GB").replace(/^(\d),(\d{3})$/, "$1$2")} BC`; const n = Math.max(1, Math.floor(y)); return n < 1000 ? `AD ${n}` : String(n);
}
/** Any later than this is simply now. */
export const NOW = 2026.99;

export class TimeLine extends EventTarget {
  /** root holds: canvas.rule, output#year. `year` null means now. */
  constructor(root, { still = false } = {}) {
    super(); this.root = root; this.cv = root.querySelector("canvas"); this.ctx = this.cv.getContext("2d"); this.year = null; this.x = 1; this.marks = []; this.busy = null; this.still = still; this.playing = false; this.over = null; this.#listen();
  }
  /** Films shown as small lights on the ruler, and how much happened when. */
  fill(marks, years) {
    this.marks = marks.map((m) => ({ ...m, x: place01(m.year) })).sort((a, b) => a.x - b.x); const n = 260, h = new Float32Array(n); for (const y of years) h[Math.min(n - 1, Math.floor(place01(y) * n))]++; const top = [...h].sort((a, b) => b - a)[6] || 1; this.busy = h.map((v) => Math.min(1, Math.pow(v / top, 0.6))); this.draw();
  }
  resize() { const r = this.cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2); if (!r.width) return; this.w = r.width; this.h = r.height; this.cv.width = r.width * d; this.cv.height = r.height * d; this.d = d; this.draw(); }
  /** Puts the hand on a year without telling anyone. */
  put(year) { this.year = year; this.x = year === null ? 1 : place01(year); this.cv.setAttribute("aria-valuenow", String(Math.round(this.x * 1000))); this.cv.setAttribute("aria-valuetext", sayYear(year)); this.draw(); }
  go(year, why = "drag") { this.put(year); this.dispatchEvent(new CustomEvent("year", { detail: { year, why } })); }
  play(on) { if (on === this.playing) return; this.playing = on; this.seen = 0; if (on && (this.year === null || this.x > 0.985)) this.go(-540e6, "play"); this.dispatchEvent(new CustomEvent("play", { detail: on })); }
  /** All of history in about 80 seconds, moving evenly along the ruler. */
  frame(now) {
    if (!this.playing) return; const dt = Math.min(0.12, (now - (this.seen || now)) / 1000); this.seen = now; const x = this.x + dt / 80; if (x >= 0.9985) { this.play(false); return this.go(null, "play"); } this.go(yearAt(x), "play");
  }
  #from(e) { const r = this.cv.getBoundingClientRect(); return clamp((e.clientX - r.left - 10) / (r.width - 20), 0, 1); }
  #near(x, slack = 7) { let best = null, d = slack / (this.w - 20); for (const m of this.marks) if (Math.abs(m.x - x) < d) { d = Math.abs(m.x - x); best = m; } return best; }
  #listen() {
    const c = this.cv; let down = false, at = 0, moved = false; c.tabIndex = 0; c.setAttribute("role", "slider"); c.setAttribute("aria-label", "Year"); c.setAttribute("aria-valuemin", "0"); c.setAttribute("aria-valuemax", "1000");
    const set = (x) => this.go(x > 0.996 ? null : yearAt(x));
    c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); down = true; moved = false; at = e.clientX; this.play(false); });
    c.addEventListener("pointermove", (e) => { const x = this.#from(e); if (down) { if (Math.abs(e.clientX - at) > 3) moved = true; if (moved) set(x); return; } const m = e.pointerType === "mouse" ? this.#near(x) : null; if (m !== this.over || m === null) { this.over = m; this.dispatchEvent(new CustomEvent("peek", { detail: { mark: m, year: x > 0.996 ? null : yearAt(x), x: e.clientX } })); this.draw(); } });
    c.addEventListener("pointerup", (e) => { if (!down) return; down = false; if (moved) return; const x = this.#from(e), m = this.#near(x, e.pointerType === "touch" ? 12 : 7); if (m) this.dispatchEvent(new CustomEvent("mark", { detail: m })); else set(x); }); c.addEventListener("pointercancel", () => (down = false));
    c.addEventListener("pointerleave", () => { this.over = null; this.dispatchEvent(new CustomEvent("peek", { detail: null })); this.draw(); });
    c.addEventListener("wheel", (e) => { e.preventDefault(); const y = this.year ?? NOW, s = this.#step(y); this.play(false); this.#move(y + Math.sign(e.deltaY || e.deltaX) * s); }, { passive: false });
    c.addEventListener("keydown", (e) => { const y = this.year ?? NOW, s = this.#step(y) * (e.shiftKey ? 10 : 1), m = { ArrowLeft: -s, ArrowDown: -s, ArrowRight: s, ArrowUp: s, PageDown: -s * 10, PageUp: s * 10 }[e.key]; if (m) { e.preventDefault(); this.play(false); this.#move(y + m); } else if (e.key === "Home") this.go(-540e6); else if (e.key === "End") this.go(null); });
  }
  #step(y) { return y < -3e6 ? 5e6 : y < -1e5 ? 2e5 : y < -10500 ? 2000 : y < 0 ? 50 : y < 1500 ? 10 : 1; }
  #move(y) { this.go(y >= NOW ? null : Math.max(-540e6, y)); }
  draw() {
    const c = this.ctx, { w, h, d } = this; if (!w) return; c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); const L = 10, W = w - 20, X = (x) => L + x * W, base = h - 20, small = w < 520;
    if (this.busy) { const n = this.busy.length; for (let i = 0; i < n; i++) { const v = this.busy[i]; if (!v) continue; const past = i / n <= this.x; c.fillStyle = past ? `rgba(255,214,140,${0.16 + v * 0.42})` : `rgba(170,200,216,${0.08 + v * 0.22})`; const t = 2 + v * (base - 12); c.fillRect(X(i / n), base - t, Math.max(1, W / n - 0.7), t); } }
    c.fillStyle = "rgba(220,236,246,.28)"; c.fillRect(L, base, W, 1); c.fillStyle = "rgba(255,214,140,.95)"; c.fillRect(L, base, this.x * W, 1.5);
    c.font = '400 12.5px Mukta, "Noto Sans", sans-serif'; c.textBaseline = "alphabetic"; let end = -99;
    for (const [y, t, s] of TICKS) { const x = X(place01(y)), text = small ? s : t; c.fillStyle = "rgba(220,236,246,.38)"; c.fillRect(x, base, 1, text ? 5 : 3); if (!text) continue; const tw = c.measureText(text).width, a = clamp(x - tw / 2, 0, w - tw); if (a < end + 8 || a + tw > w - 34) continue; c.fillStyle = "rgba(180,193,202,.92)"; c.fillText(text, a, h - 4); end = a + tw; }
    c.fillStyle = this.year === null ? "#fff" : "rgba(180,193,202,.95)"; c.textAlign = "right"; c.fillText("Now", w - 1, h - 4); c.textAlign = "left";
    for (const m of this.marks) { const x = X(m.x), on = m === this.over; c.beginPath(); c.arc(x, base, on ? 5 : 3, 0, 7); c.fillStyle = on ? "#fff" : m.x <= this.x + 0.001 ? "rgb(255,214,140)" : "rgb(154,217,238)"; c.fill(); c.lineWidth = 1.5; c.strokeStyle = "rgba(4,8,11,.9)"; c.stroke(); }
    const x = X(this.x); c.fillStyle = "#fff"; c.fillRect(x - 1, 3, 2, base - 3); c.beginPath(); c.arc(x, base, 7, 0, 7); c.fill(); c.lineWidth = 3; c.strokeStyle = "rgba(4,8,11,.85)"; c.stroke();
  }
}
