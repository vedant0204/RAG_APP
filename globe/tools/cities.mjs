// Cities of 5,000 people and more (GeoNames), biggest first, as plain columns to keep the file small.
import { createRequire } from "node:module"; import { writeFileSync, readFileSync } from "node:fs";
const D = new URL("../dl/", import.meta.url).pathname, r = createRequire(D + "x.js");
const all = r(D + "all-the-cities-3.1.0/package/index.js"); console.log(all.length, all[0]);
const c = all.filter((x) => x.population >= 5000 && x.featureCode !== "PPLX").sort((a, b) => b.population - a.population); console.log(c.length, "kept;", c.filter((x) => x.country === "IN").length, "in India");
const flat = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
const other = (x) => (x.altName && x.altName !== x.name && flat(x.altName) !== flat(x.name) ? x.altName : "");
writeFileSync(D + "../site/data/cities.json", JSON.stringify({ name: c.map((x) => x.name), other: Object.fromEntries(c.map((x, i) => [i, other(x)]).filter((x) => x[1])), a2: c.map((x) => x.country).join(""), lat: c.map((x) => Math.round(x.loc.coordinates[1] * 1e3)), lon: c.map((x) => Math.round(x.loc.coordinates[0] * 1e3)), pop: c.map((x) => Math.round(x.population / 1e3)) }));
console.log(c.slice(0, 12).map((x) => x.name + " " + x.population), c.filter((x) => /Beng|Mumb|Pune|Kochi/.test(x.name)).slice(0, 6).map((x) => [x.name, x.altName, x.population, x.featureCode]));
