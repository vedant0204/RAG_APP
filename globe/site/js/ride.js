// The panel of a flight: where you are, how high, how fast and how far still to go.
import { PLAY } from "./film.js";
const $ = (s, el = document) => el.querySelector(s), esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]), num = (n) => Math.round(n).toLocaleString("en-IN");
const span = (m) => { const h = Math.floor(m / 60), r = Math.round(m % 60); return h ? `${h} h ${r} min` : `${r} min`; };

export class Ride extends EventTarget {
  constructor(journey, el) { super(); this.j = journey; this.el = el; this.pace = 1; journey.addEventListener("state", () => this.#state()); journey.addEventListener("end", () => this.#end()); this.#wire(); }
  get on() { return !this.el.hidden; }
  async start(trip) {
    this.trip = trip; this.pace = 1; const a = trip.from, b = trip.to, km = trip.legs.reduce((s, l) => s + l.km, 0), mins = trip.legs.reduce((s, l) => s + l.minutes, 0), who = [...new Set(trip.legs.flatMap((l) => l.airlines || []))].slice(0, 3);
    this.el.innerHTML = `<div class="cap"><p class="date">${esc(a.city || a.name)} to ${esc(b.city || b.name)}</p><h2 id="rp" aria-live="polite">Ready for take-off</h2><p class="say" id="rs">${num(km)} km, about ${span(mins)} in the air${who.length ? `. Flown by ${esc(who.join(", "))}` : ""}${trip.note ? `. ${esc(trip.note)}` : ""}</p></div>
<dl class="dials"><div><dt>Height</dt><dd id="rh">0 m</dd></div><div><dt>Speed</dt><dd id="rv">0 km/h</dd></div><div><dt>Still to go</dt><dd id="rk">${num(km)} km</dd></div></dl>
<div class="reel"><button type="button" class="play" data-r="play" aria-label="Pause">${PLAY}</button><b>${esc(a.iata)}</b><input id="rt" type="range" min="0" max="1000" value="0" aria-label="How far along the flight"><b>${esc(b.iata)}</b><button type="button" class="word" data-r="fast" aria-label="Speed">1×</button><button type="button" data-r="close" aria-label="Leave the flight"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17"/></svg></button></div>`;
    this.el.hidden = false; document.body.classList.add("ride"); this.dispatchEvent(new Event("open")); await this.j.start(trip); this.#state();
  }
  close() { if (!this.on) return; this.j.close(); this.el.hidden = true; this.el.innerHTML = ""; document.body.classList.remove("ride"); this.dispatchEvent(new Event("close")); }
  toggle() { const j = this.j; j.playing ? j.pause() : j.now?.t >= 1 ? j.seek(0) || j.play() : j.play(); this.#state(); }
  frame(now) {
    if (!this.on || now - (this.last || 0) < 120) return; this.last = now; const n = this.j.now; if (!n) return; const set = (q, t) => { const e = $(q, this.el); if (e && e.textContent !== t) e.textContent = t; };
    set("#rp", n.over && !/take-off|landing|landed|gate|runway/i.test(n.phase) ? `${n.phase} over ${n.over}` : n.phase); set("#rh", n.m > 1500 ? `${num(Math.round(n.m / 100) * 100)} m` : `${num(Math.round(n.m / 10) * 10)} m`); set("#rv", `${num(Math.round(n.kmh / 5) * 5)} km/h`); set("#rk", n.left > 20 ? `${num(n.left)} km, ${span(n.minutesLeft)}` : `${Math.max(0, n.left).toFixed(0)} km`); const r = $("#rt", this.el); if (r && document.activeElement !== r) r.value = n.t * 1000;
  }
  #state() { const b = $("[data-r=play]", this.el); if (b) { b.classList.toggle("off", !this.j.playing); b.setAttribute("aria-label", this.j.playing ? "Pause" : "Play"); } }
  #end() { this.#state(); this.dispatchEvent(new Event("end")); }
  #wire() {
    this.el.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const r = b.dataset.r; if (r === "play") this.toggle(); else if (r === "close") this.close(); else if (r === "fast") { this.pace = this.pace >= 4 ? 1 : this.pace * 2; this.j.speed(this.pace); b.textContent = this.pace + "×"; } });
    this.el.addEventListener("input", (e) => { if (e.target.id === "rt") this.j.seek(e.target.value / 1000); });
  }
}
