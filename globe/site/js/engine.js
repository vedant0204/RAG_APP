// The brain. Plain arithmetic, no AI: which ships can still sail, which must go the long way, and who is left without.
// Runs in the page's worker and in the tests.

const R = 6371, rad = Math.PI / 180;
export function km(aLat, aLon, bLat, bLon) {
  const h = Math.sin(((bLat - aLat) * rad) / 2) ** 2 + Math.cos(aLat * rad) * Math.cos(bLat * rad) * Math.sin(((bLon - aLon) * rad) / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

// Kilometres a day at normal sailing speed (12.5 knots for tankers and bulk ships, 16 for container and car ships).
export const SPEED = { tanker: 556, dry_bulk: 556, general_cargo: 556, container: 711, roro: 711 };

/** The sea as a graph: points in the water, joined by lanes. */
export class Sea {
  constructor({ nodes, edges, gates }) {
    const n = nodes.length / 2, m = edges.length / 2;
    this.lon = new Float32Array(n); this.lat = new Float32Array(n); this.n = n; this.m = m; this.gates = gates;
    for (let i = 0; i < n; i++) { this.lon[i] = nodes[2 * i]; this.lat[i] = nodes[2 * i + 1]; }
    this.a = new Uint16Array(m); this.b = new Uint16Array(m); this.len = new Float32Array(m);
    const deg = new Uint32Array(n + 1);
    for (let e = 0; e < m; e++) {
      const a = (this.a[e] = edges[2 * e]), b = (this.b[e] = edges[2 * e + 1]); this.len[e] = km(this.lat[a], this.lon[a], this.lat[b], this.lon[b]); deg[a]++; deg[b]++;
    }
    this.start = new Uint32Array(n + 1); for (let i = 0; i < n; i++) this.start[i + 1] = this.start[i] + deg[i];
    const at = this.start.slice(); this.to = new Uint16Array(2 * m); this.via = new Uint16Array(2 * m);
    for (let e = 0; e < m; e++) { const a = this.a[e], b = this.b[e]; this.to[at[a]] = b; this.via[at[a]++] = e; this.to[at[b]] = a; this.via[at[b]++] = e; }
    // Only the ocean counts, not the Caspian Sea or stray points that no lane leaves: keep the largest connected water.
    const water = new Int32Array(n).fill(-1), size = [];
    for (let s = 0; s < n; s++) {
      if (water[s] >= 0) continue; const c = size.length, todo = [s]; water[s] = c; let k = 0;
      while (todo.length) { const u = todo.pop(); k++; for (let i = this.start[u]; i < this.start[u + 1]; i++) if (water[this.to[i]] < 0) { water[this.to[i]] = c; todo.push(this.to[i]); } }
      size.push(k);
    }
    const main = size.indexOf(Math.max(...size)); this.ocean = Uint8Array.from(water, (c) => (c === main ? 1 : 0));
  }
  nearest(lat, lon) {
    let best = -1, d = Infinity;
    for (let i = 0; i < this.n; i++) if (this.ocean[i]) { const dy = this.lat[i] - lat; if (Math.abs(dy) * 111 > d) continue; const k = km(lat, lon, this.lat[i], this.lon[i]); if (k < d) { d = k; best = i; } }
    return best;
  }
  /** Marks every lane that runs through one of the closed straits. */
  mask(closed) { const x = new Uint8Array(this.m); for (const g of this.gates) if (closed.includes(g.name)) for (const e of g.edges) x[e] = 1; return x; }
  /** Shortest way from one point to every other point (Dijkstra). `order` lists the points from near to far. */
  from(source, shut) {
    const dist = new Float64Array(this.n).fill(Infinity), prev = new Int16Array(this.n).fill(-1), done = new Uint8Array(this.n), order = new Uint16Array(this.n), heap = [source], key = [0]; dist[source] = 0; let k = 0;
    const { start, to, via, len } = this;
    while (heap.length) {
      const u = heap[0], lastN = heap.pop(), lastK = key.pop();
      if (heap.length) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && key[c + 1] < key[c]) c++; if (key[c] >= lastK) break; heap[i] = heap[c]; key[i] = key[c]; i = c; } heap[i] = lastN; key[i] = lastK; }
      if (done[u]) continue; done[u] = 1; order[k++] = u; const du = dist[u];
      for (let j = start[u]; j < start[u + 1]; j++) {
        const e = via[j]; if (shut && shut[e]) continue;
        const v = to[j], d = du + len[e];
        if (d < dist[v]) { dist[v] = d; prev[v] = e; let i = heap.length; heap.push(v); key.push(d); while (i) { const p = (i - 1) >> 1; if (key[p] <= d) break; heap[i] = heap[p]; key[i] = key[p]; i = p; } heap[i] = v; key[i] = d; }
      }
    }
    return { dist: Float32Array.from(dist), prev, order: order.slice(0, k) };
  }
  /** The points of the way that ends at `node`, first point first. */
  path(run, node) { const out = [node]; let e; while ((e = run.prev[node]) >= 0) { node = this.a[e] === node ? this.b[e] : this.a[e]; out.push(node); } return out.reverse(); }
  /** Distance already sailed when a way first enters a closed strait, or -1. */
  enters(run, node, shut) { let e, at = -1; while ((e = run.prev[node]) >= 0) { node = this.a[e] === node ? this.b[e] : this.a[e]; if (shut[e]) at = run.dist[node]; } return at; }
}

// Neighbours that nevertheless trade mostly by sea, because of mountains, islands or closed borders.
const BY_SEA = ["CHN-IND", "CHN-PAK", "IND-MMR", "IDN-MYS", "IDN-PNG", "IDN-TLS", "BRA-FRA", "FRA-SUR", "CAN-DNK", "ESP-MAR", "KOR-PRK", "OMN-YEM", "IRN-PAK", "SAU-YEM"];
const GULF = ["SAU", "ARE", "QAT", "KWT", "BHR", "OMN", "IRQ", "JOR", "SYR", "LBN"];

export class World {
  constructor(sea, trade, countries) {
    this.sea = new Sea(sea); this.trade = trade; this.C = countries; this.id = countries.map((c) => c.id); this.goods = Object.keys(trade.goods);
    this.node = trade.ports.map((p) => this.sea.nearest(p[2], p[3])); this.runs = new Map(); this.nameOf = new Map(this.id.map((x, i) => [x, i]));
    this.bySea = new Set(BY_SEA.flatMap((x) => { const [a, b] = x.split("-").map((i) => this.nameOf.get(i)); return [a * 999 + b, b * 999 + a]; }));
    this.gulf = new Set(GULF.map((x) => this.nameOf.get(x)));
    this.europe = new Set(countries.map((c, i) => (/Europe/.test(c.region) ? i : -1)));
    this.touch = new Map(Object.entries(trade.touch).map(([k, v]) => [+k, new Set(v)]));
  }
  /** Goods between these two go by road, rail or pipe, so a closed strait does not stop them. */
  byLand(a, b) {
    if (this.bySea.has(a * 999 + b)) return false;
    return !!this.touch.get(a)?.has(b) || (this.europe.has(a) && this.europe.has(b)) || (this.gulf.has(a) && this.gulf.has(b)) || (this.id[a] === "SGP" && this.id[b] === "MYS") || (this.id[a] === "MYS" && this.id[b] === "SGP");
  }
  /** Ways from one port. A closed strait only needs a new search if the usual ways from this port use it. */
  run(port, closed) {
    const n = this.node[port]; let r = this.runs.get(n); if (!r) this.runs.set(n, (r = this.sea.from(n, null)));
    if (!closed.length) return r;
    const k = closed.join("|"); if (k !== this.shutKey) { this.shutKey = k; this.shut = this.sea.mask(closed); this.after = new Map(); }
    let q = this.after.get(n); if (!q) { q = r.prev.some((e) => e >= 0 && this.shut[e]) ? this.sea.from(n, this.shut) : r; this.after.set(n, q); }
    return q;
  }
  /** Every pair of ports used for one good between two countries, with its share of that trade. */
  lanes(a, b, ship) {
    const o = this.trade.use[a]?.["out_" + ship], i = this.trade.use[b]?.["in_" + ship]; if (!o || !i) return [];
    return o.flatMap(([p, w]) => i.map(([q, x]) => ({ p, q, w: w * x })));
  }
  /**
   * What happens to one good when these straits are closed. For each buying country:
   * cut = share that cannot arrive at all, late = share that must take a longer way, days = extra days for that part,
   * stops = [day, share] pairs: on that day the last ship that already got through arrives, and that share ends.
   */
  shock(good, closed) {
    const g = this.trade.goods[good], shut = this.sea.mask(closed), speed = SPEED[g.ship], out = new Map();
    for (let r = 0; r < g.rows.length; r += 4) {
      const a = g.rows[r], b = g.rows[r + 1], v = g.rows[r + 2], s = v / g.total[b];
      if (!out.has(b)) out.set(b, { cut: 0, late: 0, days: 0, stops: [], known: 0, value: g.total[b], from: [] });
      const t = out.get(b), f = { id: a, share: s, cut: 0, late: 0, days: 0, land: this.byLand(a, b) }; t.known += s; t.from.push(f);
      if (f.land || !closed.length) continue;
      for (const { p, q, w } of this.lanes(a, b, g.ship)) {
        const before = this.run(p, []), n = this.node[q], d0 = before.dist[n]; if (d0 === Infinity) continue;
        const d1 = this.run(p, closed).dist[n];
        if (d1 === Infinity) { f.cut += w; const at = this.sea.enters(before, n, shut); t.stops.push([at >= 0 ? (d0 - at) / speed : 0, w * s]); }
        else if (d1 > d0 + 150) { f.late += w; f.days += w * ((d1 - d0) / speed); }
      }
      if (f.late) f.days /= f.late;
      t.cut += f.cut * s; t.late += f.late * s; t.days += f.late * s * f.days;
    }
    for (const t of out.values()) { if (t.late) t.days /= t.late; t.from.sort((x, y) => y.share - x.share); t.stops.sort((x, y) => x[0] - y[0]); }
    return out;
  }
  /** Who else sells this good and can still reach the buyer, largest sellers first. */
  others(good, buyer, closed, top = 5) {
    const g = this.trade.goods[good], sold = new Map(); for (let r = 0; r < g.rows.length; r += 4) sold.set(g.rows[r], (sold.get(g.rows[r]) || 0) + g.rows[r + 2]);
    const all = [...sold.values()].reduce((x, y) => x + y, 0), out = [];
    for (const [a, v] of [...sold].sort((x, y) => y[1] - x[1]).slice(0, 25)) {
      if (a === buyer || v / all < 0.01) continue; let days = 0, w = 0, blocked = 0;
      if (!this.byLand(a, buyer)) for (const l of this.lanes(a, buyer, g.ship)) { const d = this.run(l.p, closed).dist[this.node[l.q]]; if (d === Infinity) blocked += l.w; else { days += (l.w * d) / SPEED[g.ship]; w += l.w; } }
      if (blocked < 0.5 && (w || this.byLand(a, buyer))) out.push({ id: a, share: v / all, days: w ? days / w : 0 });
    }
    return out.slice(0, top);
  }
  /** The next domino: a country that loses an input also sells what it makes from it. Assumes it makes less in the same proportion. */
  next(good, hit) {
    const out = [];
    for (const [input, made] of CHAIN) if (input === good) {
      const g = this.trade.goods[made];
      for (let r = 0; r < g.rows.length; r += 4) { const h = hit.get(g.rows[r]); if (!h || h.cut < 0.2) continue; const risk = (h.cut * g.rows[r + 2]) / g.total[g.rows[r + 1]]; if (risk >= 0.05) out.push({ made, from: g.rows[r], to: g.rows[r + 1], risk, value: risk * g.total[g.rows[r + 1]] }); }
    }
    return out.sort((a, b) => b.value - a.value);
  }
  /** Tonnes a year on every lane of the sea, for these goods. Each cargo is added at its port of arrival, then handed back lane by lane. */
  load(goods, closed) {
    const { sea, node } = this, on = new Map(), out = new Float32Array(sea.m);
    for (const good of goods) { const g = this.trade.goods[good]; for (let r = 0; r < g.rows.length; r += 4) { const a = g.rows[r], b = g.rows[r + 1]; if (this.byLand(a, b)) continue; for (const l of this.lanes(a, b, g.ship)) { let t = on.get(l.p); if (!t) on.set(l.p, (t = new Float64Array(sea.n))); t[node[l.q]] += g.rows[r + 3] * l.w; } } }
    for (const [p, t] of on) { const { prev, order } = this.run(p, closed); for (let i = order.length - 1; i > 0; i--) { const v = order[i], x = t[v]; if (!x) continue; const e = prev[v]; out[e] += x; t[sea.a[e] === v ? sea.b[e] : sea.a[e]] += x; } }
    return out;
  }
  /** The heaviest streams of cargo as ways over the water, for the moving ships. `stop` is how far a ship gets before a closed strait. */
  streams(goods, closed, top = 700) {
    const all = [], shut = closed.length ? this.sea.mask(closed) : null;
    for (const good of goods) { const g = this.trade.goods[good]; for (let r = 0; r < g.rows.length; r += 4) { const a = g.rows[r], b = g.rows[r + 1]; if (!this.byLand(a, b)) for (const l of this.lanes(a, b, g.ship)) all.push({ good, a, b, p: l.p, q: l.q, t: g.rows[r + 3] * l.w }); } }
    all.sort((x, y) => y.t - x.t); const out = [];
    for (const s of all) {
      if (out.length >= top) break; const n = this.node[s.q], r0 = this.run(s.p, []); if (r0.dist[n] === Infinity || r0.dist[n] < 60) continue;
      s.path = this.sea.path(r0, n); s.km = r0.dist[n]; s.stop = shut ? this.sea.enters(r0, n, shut) : -1;
      if (s.stop >= 0) { const r1 = this.run(s.p, closed); if (r1.dist[n] < Infinity) { s.path2 = this.sea.path(r1, n); s.km2 = r1.dist[n]; } }
      out.push(s);
    }
    return out;
  }
  /** What a country buys: each good, from whom, how much of it comes by sea, and which straits it sails through. */
  needs(b) {
    if (!this.gateOf) { this.gateOf = new Uint32Array(this.sea.m); this.sea.gates.forEach((g, i) => { for (const e of g.edges) this.gateOf[e] |= 1 << i; }); }
    const goods = []; const gates = this.sea.gates.map(() => 0); let all = 0;
    for (const good of this.goods) {
      const g = this.trade.goods[good], value = g.total[b]; if (!value) continue; all += value; const from = [], through = this.sea.gates.map(() => 0);
      for (let r = 0; r < g.rows.length; r += 4) {
        if (g.rows[r + 1] !== b) continue; const a = g.rows[r], share = g.rows[r + 2] / value, land = this.byLand(a, b); from.push({ id: a, share, land }); if (land) continue;
        for (const { p, q, w } of this.lanes(a, b, g.ship)) { const run = this.run(p, []); let n = this.node[q], e, seen = 0; if (run.dist[n] === Infinity) continue; while ((e = run.prev[n]) >= 0) { seen |= this.gateOf[e]; n = this.sea.a[e] === n ? this.sea.b[e] : this.sea.a[e]; } for (let i = 0; i < through.length; i++) if (seen & (1 << i)) through[i] += share * w; }
      }
      from.sort((x, y) => y.share - x.share); through.forEach((x, i) => (gates[i] += x * value)); goods.push({ good, value, from: from.slice(0, 6), through });
    }
    goods.sort((x, y) => y.value - x.value); return { goods, value: all, gates: gates.map((x, i) => ({ name: this.sea.gates[i].name, share: all ? x / all : 0 })).sort((x, y) => y.share - x.share) };
  }
  /** Everything that follows from closing these straits. */
  close(closed) {
    const goods = {}, sum = new Map();
    for (const good of this.goods) { const s = this.shock(good, closed); goods[good] = s; for (const [b, t] of s) { let x = sum.get(b); if (!x) sum.set(b, (x = { value: 0, cut: 0, late: 0 })); x.value += t.value; x.cut += t.cut * t.value; x.late += t.late * t.value; } }
    const next = this.goods.flatMap((g) => this.next(g, goods[g]).map((x) => ({ input: g, ...x }))).sort((a, b) => b.value - a.value);
    return { goods, sum, next };
  }
}

export const CHAIN = [["Crude oil", "Petrol and diesel"], ["Crude oil", "Plastics"], ["Natural gas (LNG)", "Fertiliser"], ["Iron ore", "Steel"], ["Coal", "Steel"], ["Steel", "Cars"], ["Soybeans", "Cooking oil"]];
