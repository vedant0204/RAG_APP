// The brain runs here, off the main thread, so the globe never stutters while it thinks.
import { World } from "./engine.js";
const get = (f) => fetch(new URL(`../data/${f}`, import.meta.url)).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });
const ready = Promise.all(["sea.json", "trade.json", "countries.json"].map(get)).then(([sea, trade, countries]) => new World(sea, trade, countries));
const flat = (w, closed, goods) => ({ load: w.load(goods, closed), streams: w.streams(goods, closed, 650) });
const jobs = {
  async start() { const w = await ready; return { goods: w.goods, ports: w.trade.ports, lon: w.sea.lon, lat: w.sea.lat, a: w.sea.a, b: w.sea.b, gates: w.sea.gates.map(({ name, lat, lon }) => ({ name, lat, lon })), ...flat(w, [], w.goods) }; },
  async close({ closed, good }) { const w = await ready; return { result: w.close(closed), ...flat(w, closed, good ? [good] : w.goods), before: w.load(good ? [good] : w.goods, []) }; },
  async flow({ closed, good }) { const w = await ready, goods = good ? [good] : w.goods; return { ...flat(w, closed, goods), before: w.load(goods, []) }; },
  async needs({ country }) { return (await ready).needs(country); },
  async others({ good, country, closed }) { return (await ready).others(good, country, closed); },
  async gate({ name }) {
    const w = await ready, i = w.sea.gates.findIndex((g) => g.name === name); w.needs(0); const goods = [], who = new Map();
    for (const good of w.goods) { const g = w.trade.goods[good]; let t = 0, all = 0; for (let r = 0; r < g.rows.length; r += 4) { const a = g.rows[r], b = g.rows[r + 1]; if (w.byLand(a, b)) continue; for (const l of w.lanes(a, b, g.ship)) { const run = w.run(l.p, []); let n = w.node[l.q], e, hit = false; if (run.dist[n] === Infinity) continue; all += g.rows[r + 3] * l.w; while (!hit && (e = run.prev[n]) >= 0) { hit = !!(w.gateOf[e] & (1 << i)); n = w.sea.a[e] === n ? w.sea.b[e] : w.sea.a[e]; } if (hit) { t += g.rows[r + 3] * l.w; who.set(b, (who.get(b) || 0) + g.rows[r + 2] * l.w); } } } if (all) goods.push({ good, share: t / all, tonnes: t }); }
    return { goods: goods.sort((a, b) => b.share - a.share), buyers: [...who].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([id, v]) => ({ id, value: v })) };
  },
};
onmessage = async ({ data: { id, job, args } }) => { try { postMessage({ id, ok: await jobs[job](args || {}) }); } catch (e) { postMessage({ id, error: String(e?.message || e) }); } };
