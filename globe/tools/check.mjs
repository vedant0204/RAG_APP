// Compares the brain with what really happened. Nothing here is tuned to fit.
import { readFileSync, writeFileSync } from "node:fs"; import { World, km } from "../site/js/engine.js";
const J = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url))), C = J("../site/data/countries.json"), t0 = Date.now(), w = new World(J("../site/data/sea.json"), J("../site/data/trade.json"), C), daily = J("../dl/pw_daily.json");
console.log("ready in", Date.now() - t0, "ms; ocean points", w.sea.ocean.reduce((a, b) => a + b, 0), "of", w.sea.n);
const n = (i) => C[i].name, idx = (x) => w.nameOf.get(x), pct = (x) => (100 * x).toFixed(0) + "%";
const far = w.node.map((k, i) => [km(w.trade.ports[i][2], w.trade.ports[i][3], w.sea.lat[k], w.sea.lon[k]), w.trade.ports[i][0]]).sort((a, b) => b[0] - a[0]); console.log("ports farthest from a lane:", far.slice(0, 8).map((x) => x[1] + " " + x[0].toFixed(0) + "km").join(", "));
let t = Date.now();
for (const [good, closed] of [["Cooking gas (LPG)", ["Strait of Hormuz"]], ["Crude oil", ["Strait of Hormuz"]], ["Natural gas (LNG)", ["Strait of Hormuz"]], ["Cars", ["Bab el-Mandeb Strait"]], ["Crude oil", ["Malacca Strait"]], ["Wheat", ["Bosporus Strait"]], ["Soybeans", ["Panama Canal"]]]) {
  const s = w.shock(good, closed); t = Date.now() - t; const v = [...s].map(([k, x]) => [n(k), x]).sort((a, b) => (b[1].cut + b[1].late * .3) * b[1].value - (a[1].cut + a[1].late * .3) * a[1].value).slice(0, 8);
  console.log(`\n${good}, ${closed} closed (${t} ms)`); for (const [k, x] of v) console.log(`  ${k.padEnd(18)} cut ${pct(x.cut).padStart(4)} late ${pct(x.late).padStart(4)} by ${x.days.toFixed(0)} days, stops from day ${x.stops.length ? x.stops[0][0].toFixed(0) + " to " + x.stops.at(-1)[0].toFixed(0) : "-"}`); t = Date.now();
}
const s = w.shock("Cooking gas (LPG)", ["Strait of Hormuz"]); console.log("\nIndia could buy LPG from", w.others("Cooking gas (LPG)", idx("IND"), ["Strait of Hormuz"]).map((o) => `${n(o.id)} ${o.days.toFixed(0)}d ${pct(o.share)}`).join(", "));
console.log("next dominoes, crude:", w.next("Crude oil", w.shock("Crude oil", ["Strait of Hormuz"])).slice(0, 8).map((x) => `${n(x.from)} -> ${n(x.to)} ${x.made} ${pct(x.risk)}`).join("; "));
// 1. tonnes through each strait: the brain's own routes against ships really counted
const load = Object.fromEntries(w.sea.gates.map((g) => [g.name, 0]));
const count = (closed) => { const out = Object.fromEntries(w.sea.gates.map((g) => [g.name, 0])); w.needs(1);
  for (const g of Object.values(w.trade.goods)) for (let r = 0; r < g.rows.length; r += 4) { const a = g.rows[r], b = g.rows[r + 1]; if (w.byLand(a, b)) continue; for (const l of w.lanes(a, b, g.ship)) { const run = w.run(l.p, closed); let k = w.node[l.q], e, seen = 0; if (run.dist[k] === Infinity) continue; while ((e = run.prev[k]) >= 0) { seen |= w.gateOf[e]; k = w.sea.a[e] === k ? w.sea.b[e] : w.sea.a[e]; } w.sea.gates.forEach((x, i) => { if (seen & (1 << i)) out[x.name] += (g.rows[r + 3] * l.w) / 1e3; }); } } return out; };
Object.assign(load, count([]));
const real = {}, realB = {}; for (const d of daily) { if (d.date.startsWith("2025")) real[d.portname] = (real[d.portname] || 0) + d.capacity / 1e6; if (d.date >= "2022-07" && d.date < "2023-10") realB[d.portname] = (realB[d.portname] || 0) + d.capacity / 1e6 / 1.25; }
const names = Object.keys(load).sort((a, b) => realB[b] - realB[a]), rank = (o) => { const s = Object.keys(o).sort((a, b) => o[b] - o[a]); return (k) => s.indexOf(k); }, A = rank(load), B = rank(realB), N = names.length;
console.log("\nstrait: million tonnes a year, brain (17 goods) | counted before the Red Sea attacks (all goods) | counted 2025"); for (const k of names) console.log("  " + k.padEnd(24), load[k].toFixed(0).padStart(6), realB[k].toFixed(0).padStart(6), (real[k] || 0).toFixed(0).padStart(6));
console.log("rank agreement (1 = same order):", (1 - (6 * names.reduce((s, k) => s + (A(k) - B(k)) ** 2, 0)) / (N * (N * N - 1))).toFixed(2));

// 2. two real shocks the brain never saw: change in tonnes at every other passage, predicted against counted
const tests = {}; const avg = (name, a, b) => { let s = 0, n = 0; for (const d of daily) if (d.portname === name && d.date >= a && d.date < b) { s += d.capacity; n++; } return (s / n) * 365 / 1e6; };
for (const [title, closed, b0, b1, a0, a1] of [["Red Sea attacks (Dec 2023): Bab el-Mandeb closed", ["Bab el-Mandeb Strait"], "2022-12", "2023-11-15", "2024-02", "2024-12"], ["Strait of Hormuz closed (March 2026)", ["Strait of Hormuz"], "2025-03", "2026-01", "2026-03-15", "2026-12-28"]]) {
  const p = count(closed), xs = [], ys = [], rows = []; console.log(`\n${title}\n  passage                  tonnes before | brain says change | counted change`);
  for (const k of names) { const c0 = avg(k, b0, b1), c1 = avg(k, a0, a1); if (c0 < 200) continue; const x = p[k] / (load[k] || 1) - 1, y = c1 / c0 - 1; rows.push({ name: k, before: Math.round(c0), brain: +x.toFixed(3), counted: +y.toFixed(3) }); if (closed.includes(k)) continue; xs.push(x); ys.push(y); console.log(`  ${k.padEnd(24)} ${c0.toFixed(0).padStart(8)} ${pct(x).padStart(14)} ${pct(y).padStart(14)}`); }
  const m = (a) => a.reduce((s, v) => s + v, 0) / a.length, mx = m(xs), my = m(ys), r = xs.reduce((s, v, i) => s + (v - mx) * (ys[i] - my), 0) / Math.sqrt(xs.reduce((s, v) => s + (v - mx) ** 2, 0) * ys.reduce((s, v) => s + (v - my) ** 2, 0)); tests[closed[0]] = { rows, r: +r.toFixed(2), n: xs.length }; console.log("  passages (without the closed one)", xs.length, "correlation", r.toFixed(2), "same direction (over 3%):", xs.filter((v, i) => Math.abs(ys[i]) > .03 && Math.abs(v) > .03 && Math.sign(v) === Math.sign(ys[i])).length, "of", xs.filter((v, i) => Math.abs(ys[i]) > .03 && Math.abs(v) > .03).length);
}
t = Date.now(); const L0 = w.load(w.goods, []); console.log("\nload map", Date.now() - t, "ms"); t = Date.now(); const L1 = w.load(w.goods, ["Suez Canal"]); console.log("load after", Date.now() - t, "ms"); t = Date.now(); const cl = w.close(["Strait of Hormuz"]); console.log("close", Date.now() - t, "ms"); t = Date.now(); const st = w.streams(w.goods, ["Strait of Hormuz"], 700); console.log("streams", Date.now() - t, "ms", st.length, st.filter((s) => s.stop >= 0).length, "blocked");
const nd = w.needs(idx("IND")); console.log("India:", nd.goods.slice(0, 5).map((g) => g.good + " $" + (g.value / 1e6).toFixed(0) + "bn").join(", "), "|", nd.gates.slice(0, 6).map((g) => g.name + " " + pct(g.share)).join(", "));
const top = [...cl.sum].map(([k, x]) => [n(k), x.cut / x.value, x.value]).filter((x) => x[2] > 2e6).sort((a, b) => b[1] - a[1]).slice(0, 14); console.log("hardest hit by Hormuz (all 17 goods):", top.map((x) => x[0] + " " + pct(x[1])).join(", "));

writeFileSync(new URL("../site/data/tests.json", import.meta.url), JSON.stringify(tests));
