// Everything that happened: search in it, ask it for a year, and take from it what belongs on the globe at one moment.
const flat = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[’'`]/g, "");
const MONTHS = "January February March April May June July August September October November December".split(" ");
const STOP = new Set("the of in on at and to a an vs v versus between with by for from is was were when did what happened during about show me where how become becomes".split(" "));
// words that mean the same, on both sides of the search
const SAME = { indo: "india", indian: "india", pakistani: "pakistan", chinese: "china", sino: "china", japanese: "japan", russian: "russia", russo: "russia", german: "germany", american: "america", french: "france", british: "britain", israeli: "israel", iranian: "iran", iraqi: "iraq", turkish: "turkey", korean: "korea", vietnamese: "vietnam", ukrainian: "ukraine", afghan: "afghanistan", quake: "earthquake", conflict: "war", bombing: "bomb", attack: "attack", sinking: "sink", sank: "sink", sunk: "sink", killing: "kill", first: "1st", independent: "independence", bombay: "mumbai", calcutta: "kolkata", madras: "chennai", stalingrad: "stalingrad" };
const stem = (w) => { let s = w.length > 4 && w.endsWith("s") && !/(ss|us|is)$/.test(w) ? w.slice(0, -1) : w; return Object.hasOwn(SAME, s) ? SAME[s] : s; };
const cut = (s) => flat(s).split(/[^\p{L}\p{N}]+/u).filter(Boolean);
/** Spellings that sound alike end up the same: sindhur, sindoor. */
const sound = (w) => w.replace(/ph/g, "f").replace(/([bcdgjkpst])h/g, "$1").replace(/oo|ou/g, "u").replace(/ee|ea|ie/g, "i").replace(/w/g, "v").replace(/z/g, "s").replace(/c(?=[aou])|q/g, "k").replace(/y/g, "i").replace(/(.)\1+/g, "$1");
const mask = (w) => { let m = 0; for (let i = 0; i < w.length; i++) m |= 1 << (w.charCodeAt(i) % 31); return m; };
const bits = (n) => { n -= (n >>> 1) & 0x55555555; n = (n & 0x33333333) + ((n >>> 2) & 0x33333333); return (((n + (n >>> 4)) & 0xf0f0f0f) * 0x1010101) >>> 24; };
/** Number of slips between two words (wrong, missing, extra or swapped letter), or 9 when more than max. */
function slips(a, b, max) {
  const n = a.length, m = b.length; if (Math.abs(n - m) > max) return 9; let p2 = null, p = Array.from({ length: m + 1 }, (_, i) => i);
  for (let i = 1; i <= n; i++) { const q = [i]; let low = i; for (let j = 1; j <= m; j++) { let v = Math.min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); if (p2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, p2[j - 2] + 1); q[j] = v; if (v < low) low = v; } if (low > max) return 9; p2 = p; p = q; } return p[m];
}
const PHRASES = [[/\b(?:ww ?(?:2|ii)|wwii|(?:2nd|second|2) world war|world war (?:2|two|too|to|ii)|worldwar ?2)\b/g, "world war ii"], [/\b(?:ww ?(?:1|i)|(?:1st|first) world war|great war|world war (?:1|one|won|i)|worldwar ?1)\b/g, "world war i"], [/\b(?:9\/11|911|nine eleven)\b/g, "september 11 attacks"], [/\b26\/11\b/g, "2008 mumbai attacks"], [/\b7\/7\b/g, "7 july 2005 london bombings"], [/\bd[ -]?day\b/g, "normandy landings"], [/\bmoon landing\b/g, "apollo 11"], [/\bpearl harbour\b/g, "pearl harbor"]];
const said = (c) => { const n = Math.abs(c), y = Math.floor(n / 1e4), m = Math.floor(n / 100) % 100; return { y: c < 0 ? -y : y, m: m > 12 ? 0 : m, d: n % 100, how: m > 12 ? ["decade", "century", "about"][m - 13] : m ? (n % 100 ? "day" : "month") : "year" }; };
/** A date as one number. During 44 BC it lies between -45 and -44, so time only ever runs forward. */
const number = ({ y, m, d, how }) => { const f = m ? (m - 1 + Math.max(0, d - 1) / 31) / 12 : 0; return y > 0 ? y + f : how === "day" || how === "month" ? y - 1 + Math.max(0.001, f) : y - 0.5; };
const nth = (n) => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"), era = (y) => (y < 0 ? `${-y} BC` : y < 500 ? `AD ${y}` : String(y));
const words = (x) => (x.how === "century" ? `${nth(Math.ceil(Math.abs(x.y) / 100))} century${x.y < 0 ? " BC" : ""}` : x.how === "decade" ? (x.y > 0 ? `${x.y}s` : era(x.y)) : x.how === "about" ? `about ${era(x.y)}` : `${x.d ? x.d + " " : ""}${x.m ? MONTHS[x.m - 1] + " " : ""}${era(x.y)}`);
function when(a, b) {
  if (!b) return words(a); if (a.how === "century" || a.how === "decade" || a.how === "about") return `${words(a)} to ${words(b)}`; if (a.y !== b.y) return `${era(a.y)} to ${era(b.y)}`; if (!a.m || !b.m) return words(a.m ? a : b);
  return `${a.d && b.d ? a.d : ""}${a.m === b.m && a.d && b.d ? "" : (a.d && b.d ? " " : "") + (a.m === b.m ? "" : MONTHS[a.m - 1])}${a.m === b.m && !(a.d && b.d) ? "" : " to "}${words(a.d && b.d ? b : { ...b, d: 0 })}`;
}
const WARLIKE = new Set(["war", "conflict", "campaign", "rebellion"]);

export class Then {
  /** read(name) -> the parsed file; only needed outside a browser. */
  constructor({ read } = {}) { this.read = read || ((f) => fetch(new URL(`../data/past/events/${f}`, import.meta.url)).then((r) => { if (!r.ok) throw new Error(f); return r.json(); })); this.files = new Map(); this.known = new Map(); }
  async load() {
    const I = (this.I = await this.read("index.json")), n = (this.n = I.t.length); this.a = new Float64Array(n); this.b = new Float64Array(n); this.ids = new Map(); this.kids = new Map(); this.gain = new Float32Array(n); this.full = new Float32Array(n); const lists = new Map();
    const put = (w, i, f) => { let l = lists.get(w); if (!l) lists.set(w, (l = [])); const last = l.length - 1; if (last < 0 || l[last] >> 2 !== i) l.push(i * 4 + f); }; this.len = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const a = said(I.d[i]), b = I.e[i] ? said(I.e[i]) : null; this.a[i] = number(a); this.b[i] = b ? Math.max(this.a[i], number(b) + (b.how === "year" ? 0.99 : 0)) : a.how === "century" ? a.y + 99 : this.a[i]; this.ids.set(this.id(i), i); const p = I.p[i]; if (p !== undefined) { if (!this.kids.has(p)) this.kids.set(p, []); this.kids.get(p).push(i); }
      const t = cut(I.t[i]).map(stem), k = I.kinds[I.k.charCodeAt(i) - 48]; this.len[i] = Math.min(255, t.filter((w) => !STOP.has(w) && !/^\d{4}$/.test(w)).length); for (const w of t) put(w, i, 0); for (const w of cut(I.w[i])) put(stem(w), i, 1); if (I.c[i] >= 0) for (const w of cut(I.lands[I.c[i]])) put(stem(w), i, 1); for (const w of cut(k)) put(stem(w), i, 2); if (WARLIKE.has(k)) put("war", i, 2); if (p !== undefined) for (const w of cut(I.t[p])) put(stem(w), i, 3);
    }
    this.vocab = [...lists.keys()].sort(); this.lists = this.vocab.map((w) => Int32Array.from(lists.get(w))); this.at = new Map(this.vocab.map((w, i) => [w, i])); this.mask = Int32Array.from(this.vocab, mask); this.sounds = new Map(); this.vocab.forEach((w, i) => { if (w.length > 3) { const s = sound(w); if (!this.sounds.has(s)) this.sounds.set(s, []); this.sounds.get(s).push(i); } }); return this;
  }
  id(i) { const q = this.I.q[i]; return typeof q === "number" ? "Q" + q : q; }
  #make(i, more) { const I = this.I, a = said(I.d[i]), b = I.e[i] ? said(I.e[i]) : null; return { id: this.id(i), title: I.t[i], year: this.a[i], to: this.b[i], when: +I.r[i] & 2 ? `from ${words({ ...a, d: 0, m: 0, how: "year" })}` : when(a, b), at: [I.a[i] / 1e3, I.o[i] / 1e3], kind: I.kinds[I.k.charCodeAt(i) - 48], country: I.lands[I.c[i]] || "", rough: (+I.r[i] & 1) === 1, score: I.s[i], ...more }; }
  get(id) { const i = this.ids.get(String(id)); return i === undefined ? null : this.#make(i); }
  years() { return Array.from(this.a); }
  /** Events between two years, the most important first. Things that went on for very long count only where they begin. */
  around(from, to, { box, limit = 40 } = {}) {
    const { a, b, n, I } = this, out = []; for (let i = 0; i < n && out.length < limit; i++) { if (a[i] > to || b[i] < from || (a[i] < from && b[i] - a[i] > 12)) continue; if (box) { const y = I.a[i] / 1e3, x = I.o[i] / 1e3; if (y < box[1] || y > box[3] || (box[0] <= box[2] ? x < box[0] || x > box[2] : x < box[0] && x > box[2])) continue; } out.push(this.#make(i)); } return out;
  }
  /** What belongs to a war, in order of date: the best known `limit` of them. */
  children(id, { limit = 14 } = {}) { const top = this.ids.get(String(id)), all = new Set(), go = (i) => { for (const k of this.kids.get(i) || []) if (!all.has(k) && k !== top) { all.add(k); go(k); } }; if (top === undefined) return []; go(top); return [...all].sort((x, y) => x - y).slice(0, limit).sort((x, y) => this.a[x] - this.a[y]).map((i) => this.#make(i)); }
  async text(id) {
    const i = this.ids.get(String(id)); if (i === undefined) return null; const y = said(this.I.d[i]).y, f = this.I.f; let n = f.length - 1; while (n > 0 && f[n] > y) n--; if (!this.files.has(n)) this.files.set(n, this.read(n + ".json").catch((e) => { this.files.delete(n); throw e; }));
    const [say, wiki = this.I.t[i]] = (await this.files.get(n))[i] || [""]; return { say, wiki, url: "https://en.wikipedia.org/wiki/" + encodeURIComponent(wiki.replace(/ /g, "_")) };
  }
  /** Finds a time in the words: 1945, 6 august 1945, 1920s, 18th century, 500 bc, 66 million years ago, 1939 to 1945. */
  #time(q) {
    let m; const cutOut = (x) => q.replace(x, " ").replace(/\s+/g, " ").trim(), sign = (y, e) => (/^b/.test(e || "") ? -Math.abs(y) : y);
    if ((m = q.match(/\b([\d.,]+) ?(million|billion|thousand|mya|ma)? ?(?:years? ago|yrs? ago|mya|ma)\b/)) || (m = q.match(/\b([\d.,]+) ?(mya)\b/))) { const k = m[2] === "billion" ? 1e9 : m[2] === "thousand" ? 1e3 : m[2] || /mya|ma$/.test(m[0]) ? 1e6 : 1, v = parseFloat(m[1].replace(/,/g, "")) * k; return { year: v > 12000 ? -v : 2026 - v, to: v > 12000 ? -v : 2026 - v, rest: cutOut(m[0]) }; }
    if ((m = q.match(/\b(\d{1,2})(?:st|nd|rd|th) century ?(bce?|ad|ce)?\b/))) { const n = +m[1]; return /^b/.test(m[2] || "") ? { year: -n * 100 - 0.5, to: -(n - 1) * 100 - 1.01, rest: cutOut(m[0]) } : { year: (n - 1) * 100 + 1, to: n * 100 + 0.99, rest: cutOut(m[0]) }; }
    if ((m = q.match(/\b(\d{3,4}) ?s\b/)) && +m[1] % 10 === 0) return { year: +m[1], to: +m[1] + (+m[1] % 100 ? 9.99 : 99.99), rest: cutOut(m[0]) };
    if ((m = q.match(/\b(\d{1,4}) ?(?:-|–|to|till|until|and) ?(\d{2,4}) ?(bce?|ad|ce)?\b/)) && (m[2].length >= 3 || (m[1].length === 4 && /[-–]/.test(m[0])))) { let a = +m[1], b = m[2].length < m[1].length ? +(m[1].slice(0, -m[2].length) + m[2]) : +m[2]; if (/^b/.test(m[3] || "")) return { year: -Math.max(a, b) - 0.5, to: -Math.min(a, b) - 0.01, rest: cutOut(m[0]) }; if (b > a && b <= 2100 && a > 99) return { year: a, to: b + 0.99, rest: cutOut(m[0]) }; }
    if ((m = q.match(/\b(\d{1,5}) ?(bce?|ad|ce)\b/)) || (m = q.match(/\b(ad) (\d{1,4})\b/))) { const bc = /^b/.test(m[2]), y = m[1] === "ad" ? +m[2] : +m[1]; return { year: bc ? -y - 0.5 : y, to: bc ? -y - 0.01 : y + 0.99, rest: cutOut(m[0]) }; }
    const mon = MONTHS.map((x) => x.toLowerCase()), M = "(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)";
    if ((m = q.match(new RegExp(`\\b(?:(\\d{1,2})(?:st|nd|rd|th)? )?${M},? (?:(\\d{1,2})(?:st|nd|rd|th)?,? )?(\\d{3,4})\\b`)))) { const k = mon.findIndex((x) => x.startsWith(m[2].slice(0, 3))), d = +(m[1] || m[3] || 0), y = +m[4]; if (y <= 2100) { const s = number({ y, m: k + 1, d, how: "day" }); return { year: s, to: d ? s + 0.003 : y + (k + 1) / 12, rest: cutOut(m[0]) }; } }
    if ((m = q.match(/\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b/)) && +m[2] <= 12) { const s = number({ y: +m[3], m: +m[2], d: +m[1], how: "day" }); return { year: s, to: s + 0.003, rest: cutOut(m[0]) }; }
    if ((m = q.match(/(?:^|\s)(1\d{3}|20\d{2}|[5-9]\d{2})(?=\s|$)/))) return { year: sign(+m[1]), to: +m[1] + 0.99, rest: cutOut(m[1]) }; return null;
  }
  #tidy(raw) { let q = flat(raw).replace(/[?!,"“”()]/g, " ").replace(/\s+/g, " ").trim(); for (const [a, b] of PHRASES) q = q.replace(a, b); return q; }
  /** Words of the store that one typed word can mean, with how sure that is. */
  #mean(w, last) {
    const key = w + (last ? "*" : ""); let r = this.known.get(key); if (r) return r; r = new Map(); const { vocab, at } = this, s = stem(w), n = vocab.length, add = (i, v) => { if (v > (r.get(i) || 0)) r.set(i, v); }; if (at.has(s)) add(at.get(s), 1); if (at.has(w)) add(at.get(w), 1); let seen = 0;
    if (w.length > 1 && !/^\d+$/.test(w)) { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (vocab[m] < w) lo = m + 1; else hi = m; } for (let i = lo; i < n && vocab[i].startsWith(w) && seen < 300; i++) { seen++; add(i, (last ? 0.93 : 0.8) - Math.min(0.25, (vocab[i].length - w.length) * 0.025)); } }
    if (w.length > 3 && !/\d/.test(w) && !(r.size && at.has(s) && this.lists[at.get(s)].length > 2)) { for (const i of this.sounds.get(sound(w)) || []) add(i, 0.86); if (!seen || w.length > 5) { const max = w.length > 6 ? 2 : 1, mk = mask(w); for (let i = 0; i < n; i++) { const v = vocab[i]; if (Math.abs(v.length - w.length) > max || v.length < 4 || bits(mk ^ this.mask[i]) > 2 * max) continue; const d = slips(w, v, max); if (d < 9) add(i, (v[0] === w[0] ? 0.82 : 0.68) - d * 0.09); } } }
    r = [...r]; if (this.known.size > 4000) this.known.clear(); this.known.set(key, r); return r;
  }
  search(raw, limit = 8) {
    if (!this.I) return []; const q = this.#tidy(raw), T = this.#time(q), rest = T ? T.rest : q, ws = [...new Set(rest.split(/[^\p{L}\p{N}]+/u).filter((w) => w && !STOP.has(w)))].slice(0, 9); if (!ws.length) return T ? this.around(T.year, T.to, { limit }).map((e) => ({ ...e, strong: false, note: "" })) : [];
    const { gain, full, n, I } = this, one = new Float32Array(n), head = new Uint8Array(n); gain.fill(0); full.fill(0); let sum = 0;
    for (const [j, w] of ws.entries()) { const m = this.#mean(w, j === ws.length - 1); let df = 1; for (const [i, v] of m) if (v > 0.8) df = Math.max(df, this.lists[i].length); const idf = Math.max(0.35, Math.log(n / df) / Math.log(n)); sum += idf; const hit = []; for (const [i, v] of m) for (const x of this.lists[i]) { const e = x >> 2, f = x & 3, g = v * (f === 0 ? 1 : f === 1 ? 0.9 : f === 2 ? 0.85 : 0.5); if (!one[e]) hit.push(e); if (g > one[e]) one[e] = g; if (!f && v > 0.6) head[e] = 1; } for (const e of hit) { gain[e] += one[e] * idf; if (head[e]) full[e] += 1 / Math.max(1, this.len[e]); one[e] = head[e] = 0; } }
    const best = []; for (let i = 0; i < n; i++) { if (!gain[i]) continue; const c = gain[i] / sum; if (c < 0.42) continue; let s = c * c * 100 + I.s[i] * 0.42 + Math.min(1, full[i]) * 16 + (full[i] > 0.99 ? 14 : 0), gap = 0; if (T) { gap = Math.max(0, T.year - this.b[i], this.a[i] - T.to); s += gap ? -Math.min(16, 3 + gap * (this.a[i] > 1500 ? 0.35 : 0.06)) : 24; } best.push([s, i, c, gap]); }
    best.sort((x, y) => y[0] - x[0]); let top = best.slice(0, Math.max(limit, 24));
    // a plain question such as "india pakistan war" has several right answers: give them in order of time
    if (!T && top.length > 1) { const lands = (this.lands ||= new Set(I.lands.flatMap((l) => cut(l).map(stem)))), plain = ws.every((w) => lands.has(stem(w)) || stem(w) === "war" || w === "wars") && ws.some((w) => stem(w) === "war" || w === "wars") && ws.length > 2; if (plain) { const own = top.filter(([, i, c]) => c > 0.8 && ["war", "conflict"].includes(I.kinds[I.k.charCodeAt(i) - 48]) && this.b[i] - this.a[i] < 6 && I.s[i] >= 40 && full[i] > 0.45 && this.b[i] > this.a[i]).sort((x, y) => this.a[x[1]] - this.a[y[1]]); if (own.length > 1) top = [...own, ...top.filter((x) => !own.includes(x))]; } }
    const lead = top[0]?.[0]; return top.slice(0, limit).map(([s, i, c, gap], r) => { const e = this.#make(i); e.strong = c > 0.8 && (r === 0 || s > lead - 6) && (full[i] > 0.45 || c > 0.86); e.note = T && gap > 0.5 && r === 0 && e.strong ? `${e.title} was ${/^\d{1,2} |^[A-Z][a-z]+ \d/.test(e.when) && !e.when.includes(" to ") ? "on " : ""}${e.when}` : ""; return e; });
  }
  /** What the person means: a time, an event, or both. */
  ask(raw) {
    if (!this.I) return {}; const q = this.#tidy(raw), T = this.#time(q), hits = this.search(raw, 5).filter((e) => e.strong), out = { year: T ? T.year : null, to: T ? T.to : null, text: T ? T.rest : q, place: cut(T ? T.rest : q).filter((w) => !STOP.has(w)).join(" "), events: hits.map((e) => e.id) };
    if (!T && hits[0] && /^(during|in the time of|at the time of|before|after|world war i+$|cold war$)/.test(q)) { const e = hits[0]; out.year = /^after/.test(q) ? e.to : e.year; out.to = e.to; } return out;
  }
}
