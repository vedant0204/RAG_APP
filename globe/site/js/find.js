// Search: every city, country, state, sea, sea route, port and story, in one box.
export const flat = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[’'`]/g, "").replace(/\s+/g, " ").trim();
const OLD = { bombay: "Mumbai", calcutta: "Kolkata", madras: "Chennai", bangalore: "Bengaluru", poona: "Pune", "new delhi": "New Delhi", gurgaon: "Gurugram", cochin: "Kochi", trivandrum: "Thiruvananthapuram", mysore: "Mysore", baroda: "Vadodara", vizag: "Visakhapatnam", banaras: "Varanasi", benares: "Varanasi", allahabad: "Prayagraj", saigon: "Ho Chi Minh City", peking: "Beijing", nyc: "New York City", "new york": "New York City", kiev: "Kyiv", rangoon: "Yangon" };
const SHORT = { ARE: ["uae", "emirates"], GBR: ["uk", "britain", "england", "scotland", "wales"], USA: ["us", "america"], KOR: ["korea"], NLD: ["holland"], CZE: ["czech republic"], TUR: ["turkiye"], MMR: ["burma"], COD: ["congo", "drc"], CIV: ["ivory coast"], ZAF: ["rsa"] };
const rank = (n, q) => (n === q ? 100 : n.startsWith(q) ? 74 - Math.min(14, n.length - q.length) : n.includes(" " + q) ? 52 : q.length > 3 && n.includes(q) ? 24 : 0);
export class Finder {
  constructor({ countries, cities, states, seas, gates, ports, stories, shown }) {
    Object.assign(this, { countries, cities, states, stories }); this.byA2 = new Map(); countries.forEach((c, i) => { if (!this.byA2.has(c.a2)) this.byA2.set(c.a2, i); }); // tiny territories share a code; the largest country comes first
    this.city = cities.name.map(flat); this.also = Object.entries(cities.other).map(([i, n]) => [+i, flat(n)]);
    this.fixed = [...countries.map((c, i) => ({ go: { type: "country", id: i }, label: c.name, kind: "Country", keys: [flat(c.name), flat(c.short), c.hi, c.id.toLowerCase(), ...(SHORT[c.id] || [])], w: 50 })), ...gates.flatMap((g) => [{ go: { type: "gate", name: g.name }, label: shown(g.name), kind: "Sea route", keys: [flat(g.name), flat(shown(g.name)), flat(shown(g.name)).replace(/^(strait of |the )/, "").replace(/ canal$/, "")], w: 50 }]), ...seas.map((s, i) => ({ go: { type: "sea", id: i }, label: s[0], kind: "Sea", keys: [flat(s[0])], w: 12 + Math.min(12, s[4] / 4) })), ...states.map((s, i) => ({ go: { type: "state", id: i }, label: s[0], sub: countries[s[1]].name, kind: (s[4] || "State").split("|")[0], keys: [flat(s[0])], w: 14 })), ...ports.map((p, i) => ({ go: { type: "port", id: i }, label: p[0], sub: countries.find((c) => c.id === p[1])?.name, kind: "Port", keys: [flat(p[0])], w: 3 }))];
    this.text = stories.map((s) => " " + flat(`${s.t} ${s.place || ""} ${s.k} ${s.topic || ""}`).replace(/[^\p{L}\p{N}.]+/gu, " "));
  }
  country(i) { return this.byA2.get(this.cities.a2.slice(2 * i, 2 * i + 2)) ?? -1; }
  look(raw) {
    const at = raw.match(/^\s*(-?\d{1,2}(?:\.\d+)?)\s*[, ]\s*(-?\d{1,3}(?:\.\d+)?)\s*$/); if (at) return [{ go: { type: "point", at: [+at[1], +at[2]] }, label: `${at[1]}, ${at[2]}`, kind: "Point" }];
    let q = flat(raw), shut = false; const m = q.match(/^(?:what if|if|what happens if)?\s*(?:close|closes|closing|block|blocks|shut|shuts|cut)?\s*(?:the )?(.*?)\s*(?:closes|closed|close|shuts|is closed|is blocked|gets blocked)?\??$/); if (/\b(close|closes|closed|block|blocked|shut|shuts|what if)\b/.test(q)) { shut = true; q = m?.[1]?.replace(/^(the|if)\s+/, "") || ""; }
    if (q.length < 1 && !shut) return []; const out = [];
    for (const f of this.fixed) { if (shut && f.go.type !== "gate") continue; let s = q ? Math.max(...f.keys.map((k) => (k ? rank(k, q) : 0))) : 30; if (!s) continue; s += f.w; if (f.go.type === "gate") { if (CLOSABLE(f.go.name)) out.push({ go: { type: "close", names: [f.go.name] }, label: `Close ${/^Bab/.test(f.label) ? "" : "the "}${f.label}`, kind: "What if", s: s + (shut ? 9 : -9) }); } out.push({ ...f, s }); }
    if (!shut) {
      const old = OLD[q] && flat(OLD[q]), n = this.city.length; for (let i = 0, k = 0; i < n && k < 60; i++) { const c = this.city[i]; let s = rank(c, q); if (old && c === old) s = 99; if (!s) continue; k++; out.push({ go: { type: "city", id: i }, label: this.cities.name[i], sub: this.countries[this.country(i)]?.name, kind: "City", s: s + Math.log10(this.cities.pop[i] + 1) * 8.5 }); }
      for (const [i, c] of this.also) { const s = rank(c, q); if (s > 50) out.push({ go: { type: "city", id: i }, label: this.cities.name[i], sub: `also ${this.cities.other[i]}, ${this.countries[this.country(i)]?.name}`, kind: "City", s: s - 6 + Math.log10(this.cities.pop[i] + 1) * 8.5 }); }
      const words = q.split(" ").filter((w) => w.length > 1); if (q.length > 2) { let k = 0; for (let i = 0; i < this.text.length && k < 24; i++) if (words.every((w) => this.text[i].includes(" " + w))) { out.push({ go: { type: "events", list: [this.stories[i]] }, label: this.stories[i].t, sub: this.stories[i].place, kind: this.stories[i].day, story: true, s: 71 - k * 2.2 + (words.length > 1 ? 24 : 0) }); k++; } }
    }
    const seen = new Set(); return out.sort((a, b) => b.s - a.s).filter((r) => { const k = JSON.stringify([r.label, r.kind, r.sub]); if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, 9);
  }
}
/** Two of the 28 passages are open ocean: nobody can close them. */
export const CLOSABLE = (n) => n !== "Cape of Good Hope" && n !== "Magellan Strait";
