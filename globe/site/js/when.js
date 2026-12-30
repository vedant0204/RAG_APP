// Travel in time and place: the time line, the films, the flights, planes and ships, and one search box for all of it.
import { clamp, km, wrap } from "./geo.js";
import { TimeLine, sayYear, NOW } from "./time.js";
import { flat } from "./find.js";

const $ = (s, el = document) => el.querySelector(s), DEEP = -10500;
/** How much of today's city light to keep: the picture is of 2016, electric light spread from the 1880s. */
const LAMPS = (y) => (y < 1885 ? 0 : clamp(Math.pow((y - 1885) / 130, 1.7), 0, 1));
/** Days on which a film knows better than this file which light to use are handled by the player. */
const spread = (y) => (y >= 1900 ? [Math.floor(y), Math.floor(y) + 1] : y >= 1500 ? [y - 3, y + 3] : y >= 0 ? [y - 15, y + 15] : [y - 60, y + 60]);
const near = (a, b) => { const n = a.length, m = b.length; if (Math.abs(n - m) > 2) return 9; let p = Array.from({ length: m + 1 }, (_, i) => i); for (let i = 1; i <= n; i++) { const q = [i]; for (let j = 1; j <= m; j++) q[j] = Math.min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); p = q; } return p[m]; };

/** Other words people use for the same place. */
const EXTRA = { "loud-park": ["rolling", "loud", "festival", "kharghar"], bom: ["chhatrapati", "shivaji", "csmia"], del: ["indira", "gandhi", "igi"], burj: ["dubai", "downtown"], bernabeu: ["real", "madrid", "bernabéu"], "camp-nou": ["barca", "nou"], giza: ["cairo", "egypt", "pyramid"], "stade-de-france": ["olympics"], liberty: ["york"], wankhede: ["cricket"], "b-ahmedabad": ["narendra", "modi", "cricket", "stadium"], dypatil: ["dy", "nerul"], "b-rome": ["colosseum"], "b-shibuya": ["crossing"], "b-barcelona": ["sagrada", "familia"], "b-london": ["parliament", "ben", "eye"], "b-delhi": ["gate", "india"], "b-south-mumbai": ["marine", "drive", "fort"] };
const NOISE = new Set(["the", "of", "in", "on", "a", "an", "from", "above", "show", "me", "see", "look", "at", "view", "how", "looks", "like"]);
export class When {
  constructor(app) { Object.assign(this, app); this.year = null; this.light = { h: null }; this.films = []; this.base = new URL("../", import.meta.url); }
  async load() {
    const { G, L, still } = this, get = (f) => fetch(new URL("data/" + f, this.base)).then((r) => (r.ok ? r.json() : null)).catch(() => null), part = (f) => import(f).catch((e) => { console.warn(f, e.message); return null; });
    this.line = new TimeLine($("#time"), { still }); this.#clockwork(); this.films = (await get("scenes.json")) || [];
    const T = {}, start = (name, file, make) => (T[name] = part(file).then((m) => m && make(m)).catch((e) => console.warn(name, e.message))); this.parts = T;
    start("film", "./film.js", (m) => { this.film = new m.Film(G, $("#film"), $("#stage")); this.#films(); });
    start("past", "./past.js", async (m) => { const x = new m.Past(G); await x.load(); this.past = x; G.extras.push(x); if (this.year !== null) this.set(this.year, "late"); });
    start("then", "./then.js", async (m) => { const x = new m.Then(); await x.load(); this.then = x; this.#marks(); if (this.year !== null) this.#labels(); });
    start("traffic", "./traffic.js", async (m) => { const x = new m.Traffic(G); await x.load(); this.traffic = x; G.extras.push(x); x.show({ planes: true, ships: true }); if (this.year !== null) x.fade(0); });
    start("trip", "./journey.js", async (m) => { const x = new m.Journey(G); await x.load(); this.journey = x; const r = await part("./ride.js"); this.ride = new r.Ride(x, $("#ride")); this.ride.addEventListener("close", () => { this.hash(""); this.centre(); }); });
    start("build", "./build.js", async (m) => { const x = new m.Build(G); await x.load(); this.build = x; G.extras.push(x); x.on = this.year === null || this.year > 2015; this.#places(await get("close.json")); });
    start("festival", "./festival.js", (m) => { this.festival = new m.Festival(G); G.extras.push(this.festival); });
    this.#marks(); this.#wire();
  }
  #marks() { this.line.fill(this.films.map((f) => ({ id: f.id, title: f.title, year: f.year })), this.then?.years?.() || []); }
  // ---- the hand on the clock ----
  set(year, why) {
    const { G, L } = this, was = this.year, deep = year !== null && year < DEEP; if (year !== null && year >= NOW) year = null; this.year = year; this.line.put(year); const then = year !== null; document.body.classList.toggle("then", then); document.body.classList.toggle("deep", deep);
    this.past?.set(year !== null && year < 2025 ? year : null); this.build && (this.build.on = !then || year > 2015); this.traffic?.fade(then ? 0 : 1); if (G.boats && !this.traffic) G.boats.visible = !then; G.webTo = then ? 0 : 0.42; G.lamps = year === null ? 1 : LAMPS(year); L.showPins = !then; G.ground?.setTime?.(year);
    if (was === null && then) { L.city = -1; if (why !== "film" && !this.card.hidden) this.hide(); }
    this.#labels(why === "play"); const d = then ? this.past?.describe(year) : null; $("#year b").textContent = sayYear(year); this.sub = then ? d?.sub || "" : null; this.#sub(); L.dirty = true;
  }
  #sub() { const e = $("#year small"), t = this.sub === null ? new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" }).format() + " your time, real sunlight" : this.sub; if (e.textContent !== t) e.textContent = t; }
  #labels(quick) {
    const { L } = this, y = this.year; if (y === null) { L.era = null; return; } const deep = y < DEEP, modern = y >= 2024; const n = performance.now(); if (quick && L.era && n - (this.named || 0) < 160) return; this.named = n;
    const marks = [], film = this.film?.on; if (!deep && this.then && !film) { const [a, b] = spread(y); for (const [i, e] of (this.then.around(a, b, { limit: 60 }) || []).entries()) { marks.push({ ...e, min: i < 9 ? 0 : i < 24 ? 3.4 : 4.6, p: null });  } }
    if (!film) for (const f of this.films) { const w = deep ? Math.abs(y) * 0.06 : y >= 1900 ? 1 : y >= 1500 ? 6 : 25; if (Math.abs(f.year - y) <= w) marks.push({ id: "f:" + f.id, title: f.title, at: f.at, score: 90, film: true }); }
    L.era = { names: this.past?.names() || [], cities: deep ? [] : this.past?.cities?.() || [], marks, deep, modern, pick: this.picked ?? null };
  }
  /** Turns the light so that the side you look at has day, or follows the film or the flight. */
  #clockwork() {
    const G = this.G, day = Date.UTC(2026, 2, 21), self = this; let off = null;
    G.extras.push({ frame(now, dt) { self.line.frame(now); self.film?.frame(); self.ride?.frame(now); if (now - (self.said || 0) > 5000) { self.said = now; self.#sub(); } const want = self.film?.on && self.film.player.scene?.steps[self.film.player.step]?.sun ? self.film.player.when : self.ride?.on ? self.journey.when ?? null : self.year !== null || self.film?.on ? self.#noon(day) : null; if (want === null || want === undefined) { off = off === null ? null : Math.abs(off) < 3e4 ? null : off * Math.exp(-4 * dt); } else { const H = 864e5; let gap = (want - Date.now()) - (off ?? 0); if (off === null || G.still) off = want - Date.now(); else { const turnBy = ((gap % H) + 1.5 * H) % H - 0.5 * H; off += turnBy * (1 - Math.exp(-4 * dt)); if (Math.abs(turnBy) < 6e4) off = want - Date.now(); } } self.off = off; } });
    G.time = () => Date.now() + (this.off ?? 0);
  }
  #noon(day) { return day + (12 - wrap(this.G.at.lon + 24) / 15) * 36e5; }
  // ---- opening things ----
  async openFilm(id) { await this.parts.film; this.stop("film"); const f = this.films.find((x) => x.id === id); if (!f || !this.film) return; this.hash("story-" + id); this.set(f.year, "film"); this.hide(true); this.L.film = this.film.player; this.centre(); await this.film.open(id); this.#labels(); }
  async openTrip(trip) { this.stop("ride"); this.set(null); this.hide(true); this.hash(`fly-${trip.from.iata}-${trip.to.iata}`.toLowerCase()); await this.ride.start(trip); }
  /** Ends whatever else is running. */
  stop(but) { this.leave(true); if (but !== "film") this.film?.close(); if (but !== "ride") this.ride?.close(); this.line.play(false); if (this.festival && but !== "film") this.festival.on = 0; }
  filmOf(title, year) { const t = flat(title); return this.films.find((f) => Math.abs(f.year - year) < Math.max(1.3, Math.abs(year) * 0.004) && (flat(f.title).includes(t) || t.includes(flat(f.title)) || f.words.some((w) => w.length > 4 && t.includes(flat(w))))); }
  async event(id, fly = true) {
    if (String(id).startsWith("f:")) return this.openFilm(id.slice(2)); const e = this.then.get(id); if (!e) return; const { esc, show } = this, film = this.filmOf(e.title, e.year); this.stop(); this.set(e.year + (e.year >= 1900 ? 0 : 0.01)); if (fly && e.at) this.G.fly(e.at[0], e.at[1], this.view(e.rough ? 0.9 : 0.34));
    const kids = this.then.children(id) || [], [a, b] = spread(e.year), also = (this.then.around(a, b, { limit: 9 }) || []).filter((x) => x.id !== id).slice(0, 6), row = (x) => `<li><button type="button" data-then="${x.id}"><b>${esc(x.title)}</b><span>${esc(x.when)}</span></button></li>`;
    show(`<h2>${esc(e.title)}</h2><p>${esc(e.when)}${e.kind ? `, ${esc(e.kind)}` : ""}</p><p class="big" id="tale"></p>${film ? `<div class="act"><button type="button" data-film="${film.id}">Watch it on the globe</button></div>` : ""}${e.rough ? "<p>The exact place is not known, so the mark is approximate.</p>" : ""}${kids.length ? `<h3>What happened in it</h3><ul class="rows">${kids.slice(0, 14).map(row).join("")}</ul>` : ""}${also.length ? `<h3>Around the same time</h3><ul class="rows">${also.map(row).join("")}</ul>` : ""}<p id="more"></p>`); this.hash("event-" + id);
    const t = await this.then.text(id).catch(() => null), el = $("#tale"); if (!el || !t) return; el.textContent = t.say || ""; if (t.url) $("#more").innerHTML = `Text from <a href="${esc(t.url)}" target="_blank" rel="noopener noreferrer">Wikipedia</a>, CC BY-SA 4.0`;
  }
  polity(at) {
    const p = this.past?.at(...at); if (!p) return false; const { esc, show, num } = this, [a, b] = spread(this.year), here = (this.then?.around(Math.max(p.from, a - 40), Math.min(p.to, b + 40), { limit: 400 }) || []).filter((e) => { const q = this.past.at(...e.at); return q && q.id === p.id; }).slice(0, 7); this.picked = p.id; this.past.pick(p.id); this.#labels(); this.L.dirty = true;
    show(`<h2>${esc(p.name)}</h2><p>${esc(sayYear(p.from))} to ${p.to >= 2023 ? "today" : esc(sayYear(p.to))}</p>${p.km2 ? `<p class="big">${num(p.km2)} square km in ${esc(sayYear(this.year))}</p>` : ""}${here.length ? `<h3>What happened here</h3><ul class="rows">${here.map((x) => `<li><button type="button" data-then="${x.id}"><b>${esc(x.title)}</b><span>${esc(x.when)}</span></button></li>`).join("")}</ul>` : ""}${p.wiki ? `<p><a href="https://en.wikipedia.org/wiki/${encodeURIComponent(p.wiki.replace(/ /g, "_"))}" target="_blank" rel="noopener noreferrer">Read about it on Wikipedia</a></p>` : ""}<p>Borders of the past are drawn from research and are often disputed or fuzzy.</p>`); return true;
  }
  forget() { if (this.picked !== undefined && this.picked !== null) { this.picked = null; this.past?.pick(null); this.#labels(); } this.traffic?.pick?.(null); }
  // ---- places to look at from above ----
  #places(close) {
    const list = (close || []).filter((c) => !c.hidden).map((c) => ({ id: c.id, name: c.name, at: [c.lat, c.lon], kind: c.kind, about: c.about, when: c.when, date: c.date, km: Math.min(...c.layers.map((l) => (l.box[2] - l.box[0]) * 111 * Math.cos((c.lat * Math.PI) / 180))) }));
    for (const b of this.build?.places || []) if (!list.some((c) => !c.when && km(c.at, b.at) < 1.2)) list.push({ id: "b-" + b.id, name: b.name, at: b.at, kind: "city", about: "", km: 2.4 }); this.spots = list; for (const s of list) { s.town = (this.build?.places || []).find((b) => km(b.at, s.at) * 1000 < b.r * 0.8); s.keys = flat(s.name).split(/[^\p{L}\p{N}]+/u).concat(EXTRA[s.id] || []); }
  }
  spot(id) {
    const s = this.spots?.find((x) => x.id === id); if (!s) return; const { esc, show, G } = this; this.stop(); if (s.when) this.set(Math.round(s.when[1])); else if (this.year !== null) this.set(null); this.hash("place-" + id); const wide = clamp(s.km * (s.kind === "stadium" ? 0.9 : s.kind === "airport" ? 0.75 : 0.8), 0.55, 9) / 6371; G.fly(s.at[0], s.at[1], s.kind === "stadium" ? Math.min(wide, 0.85 / 6371) : wide, undefined, { head: 0, pitch: 52 }).then((ok) => ok && G.orbit(3));
    const film = this.films.find((f) => km(f.at, s.at) < 6); show(`<h2>${esc(s.name)}</h2><p>${esc({ stadium: "Stadium", airport: "Airport", festival: "Festival ground", wonder: "Landmark", history: "Place of history", city: "City centre" }[s.kind] || "Place")}</p>${s.about ? `<p class="big">${esc(s.about)}</p>` : ""}<div class="act">${film ? `<button type="button" data-film="${film.id}">Watch: ${esc(film.title)}</button>` : ""}${s.kind === "airport" ? `<button type="button" data-say="${esc(s.name.match(/\(([A-Z]{3})\)/)?.[1] || "")} to ">Fly from here</button>` : ""}</div>${s.town ? `<p>${this.num(s.town.buildings)} buildings stand up here in 3D. Their outlines are real, ${s.town.estimated / s.town.buildings > 0.5 ? "most heights are estimates" : "most heights are measured"}. Windows and street lights are drawn.</p>` : ""}<p>Drag to move, scroll to come closer, hold Shift and drag to tilt.</p>`);
  }
  // ---- the search box ----
  look(raw) {
    const out = [], q = flat(raw), qs = q.split(/[^\p{L}\p{N}]+/u).filter((w) => w.length > 1 && !NOISE.has(w)); if (qs.length) for (const s of this.spots || []) { if (s.when) continue; let hit = 0; for (const w of qs) hit += s.keys.some((k) => k === w) ? 1 : s.keys.some((k) => w.length > 2 && k.startsWith(w)) ? 0.85 : w.length > 4 && s.keys.some((k) => k.length > 4 && near(k, w) <= 1) ? 0.7 : 0; hit /= qs.length; if (hit > 0.8) out.push({ go: { type: "spot", id: s.id }, label: s.name, sub: "Look at it from close above", kind: { stadium: "Stadium", airport: "Airport", festival: "Festival" }[s.kind] || "Place", s: 130 + 50 * hit + (qs.length > 1 ? 25 : 0) - (s.kind === "history" ? 12 : 0) }); }
    const trip = this.journey?.parse(raw); if (trip) { const n = trip.legs.length, via = n > 1 ? `with a stop in ${trip.legs[0].to.city || trip.legs[0].to.name}` : trip.legs[0].airlines?.length ? "direct" : "straight line"; out.push({ go: { type: "trip", trip }, label: `Fly from ${trip.from.city || trip.from.name} to ${trip.to.city || trip.to.name}`, sub: `${trip.from.iata} to ${trip.to.iata}, ${via}`, kind: "Flight", s: 400 }); }
    const ask = this.then?.ask(raw) || {}, words = q.split(/[^\p{L}\p{N}/]+/u).filter((w) => w.length > 1 && !/^(the|of|in|on|and|to|at|vs|a|an|when|during|war|show|me|what|happened|was|were|event|bomb|attack)$/.test(w) && !/^\d+$/.test(w)); let anyFilm = false;
    if (words.length && !trip) for (const f of this.films) { const keys = [flat(f.title), ...f.words.map(flat)], all = keys.join(" ").split(/[^\p{L}\p{N}/]+/u); let hit = 0, exact = keys.includes(q) ? 30 : 0; for (const w of words) hit += all.some((k) => k === w) ? 1 : all.some((k) => w.length > 2 && k.startsWith(w)) ? 0.9 : w.length > 4 && all.some((k) => k.length > 4 && near(k, w) <= (w.length > 6 ? 2 : 1)) ? 0.8 : 0; if (hit / words.length > 0.65) { anyFilm = true; out.push({ go: { type: "film", id: f.id }, label: f.title, sub: f.sum, kind: "Story", film: true, s: 205 + exact + 22 * (hit / words.length) - Math.min(9, f.words.length / 3) }); } }
    if (ask.year !== undefined && ask.year !== null) out.push({ go: { type: "year", year: ask.year }, label: `Go to ${ask.to && ask.to - ask.year > 1.5 ? `${sayYear(ask.year)} to ${sayYear(ask.to)}` : sayYear(ask.year)}`, sub: "Turn the whole globe back to then", kind: "Time", s: /^\D*\d[\d,. ]*\D*$/.test(q) && !words.length ? 320 : 150 });
    if (this.then && q.length > 2 && !trip) for (const [i, e] of this.then.search(raw, 6).entries()) out.push({ go: { type: "then", id: e.id }, label: e.title, sub: e.note || e.kind, kind: e.when, s: (e.strong ? 172 : 104) - i * 3 });
    return out;
  }
  open(go) { if (go.type === "film") this.openFilm(go.id); else if (go.type === "trip") this.openTrip(go.trip); else if (go.type === "year") { this.stop(); this.set(go.year); this.hash("year-" + Math.round(go.year)); this.G.fly(clamp(this.G.at.lat, -30, 34), this.G.at.lon, this.G.home); } else if (go.type === "then") this.event(go.id); else if (go.type === "spot") this.spot(go.id); else if (go.type === "polity") this.polity(go.at); else if (go.type === "oldcity") { this.G.fly(go.at[0], go.at[1], this.view(0.4)); } else return false; return true; }
  async fromHash(h) {
    if (/^fly-/.test(h)) await this.parts.trip; if (/^event-/.test(h)) await this.parts.then; if (/^place-/.test(h)) await this.parts.build;
    let m; if ((m = h.match(/^story-(.+)/)) && this.films.some((f) => f.id === m[1])) this.openFilm(m[1]); else if ((m = h.match(/^fly-([a-z]{3})-([a-z]{3})$/)) && this.journey) { const t = this.journey.parse(`${m[1].toUpperCase()} to ${m[2].toUpperCase()}`); if (t) this.openTrip(t); } else if ((m = h.match(/^year-(-?\d+)$/))) { this.set(+m[1]); this.G.fly(this.G.at.lat, this.G.at.lon, this.G.home); } else if ((m = h.match(/^event-(.+)$/)) && this.then?.get(m[1])) this.event(m[1]); else if ((m = h.match(/^place-(.+)$/)) && this.spots?.some((x) => x.id === m[1])) this.spot(m[1]); else return false; return true;
  }
  #wire() {
    const T = this.line; T.addEventListener("year", ({ detail: { year, why } }) => { if (why !== "play") { this.film?.close(); this.ride?.close(); this.leave(true); } this.set(year, why); this.hash(year === null ? "" : "year-" + Math.round(year)); });
    T.addEventListener("mark", ({ detail }) => this.openFilm(detail.id)); const b = $("#run"); b.addEventListener("click", () => { this.film?.close(); this.ride?.close(); this.leave(true); if (!T.playing) { this.hide(); this.G.fly(clamp(this.G.at.lat, -25, 30), this.G.at.lon, this.G.home).then(() => T.playing && (this.G.idle = true)); } T.play(!T.playing); }); T.addEventListener("play", ({ detail }) => { b.classList.toggle("off", !detail); b.setAttribute("aria-label", detail ? "Pause" : "Play all of history"); if (!detail) { this.G.idle = false; this.#labels(); } });
    T.addEventListener("peek", ({ detail }) => { const tip = $("#tip"); tip.hidden = !detail; if (!detail) return; tip.textContent = detail.mark ? `${detail.mark.title}, ${sayYear(detail.mark.year)}` : sayYear(detail.year); tip.style.left = clamp(detail.x - tip.offsetWidth / 2, 8, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = $("#time").getBoundingClientRect().top - tip.offsetHeight - 2 + "px"; });
  }
  #films() {
    this.film.addEventListener("step", ({ detail }) => { if (Number.isFinite(detail.year)) this.set(detail.year, "film"); if (this.festival) this.festival.on = this.film.scene.id === "rolling-loud" && [5, 7].includes(detail.step) ? 1 : 0; this.cover(); setTimeout(() => this.cover(), 60); }); this.film.addEventListener("about", () => this.sources());
    this.film.addEventListener("close", () => { this.L.film = null; this.#labels(); this.hash(""); this.hide(); this.centre(); this.G.fly(this.G.at.lat, this.G.at.lon, Math.max(this.G.at.alt, 0.5), 0, { head: 0, pitch: null }); });
  }
  sources() { const s = this.film.scene, { esc } = this; if (!s) return; this.film.player.pause(); this.show(`<h2>${esc(s.title)}</h2><p class="big">${esc(s.sum)}</p>${s.dispute ? `<h3>Where accounts differ</h3><p>${esc(s.dispute)}</p>` : ""}<h3>Sources</h3><ul class="rows">${s.sources.map((x) => `<li><div><a href="${esc(/^https:/.test(x.u) ? x.u : "#")}" target="_blank" rel="noopener noreferrer">${esc(x.t)}</a></div></li>`).join("")}</ul><p>Solid lines are documented routes. Dashed lines join known places and are not the exact way.</p>`); }
}
