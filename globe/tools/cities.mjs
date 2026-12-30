// Cities of 5,000 people and more (GeoNames), biggest first, as plain columns to keep the file small.
import { createRequire } from "node:module"; import { writeFileSync, readFileSync } from "node:fs";
const D = new URL("../dl/", import.meta.url).pathname, r = createRequire(D + "x.js");
const all = r(D + "all-the-cities-3.1.0/package/index.js"); console.log(all.length, all[0]);
const c = all.filter((x) => x.population >= 5000 && x.featureCode !== "PPLX").sort((a, b) => b.population - a.population); console.log(c.length, "kept;", c.filter((x) => x.country === "IN").length, "in India");
const flat = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
const other = (x) => (x.altName && x.altName !== x.name && flat(x.altName) !== flat(x.name) ? x.altName : "");
// Names as they are written today. The old name stays searchable.
const NOW = { Cochin: "Kochi", Allahabad: "Prayagraj", Gurgaon: "Gurugram", Mysore: "Mysuru", Mangalore: "Mangaluru", Belgaum: "Belagavi", Hubli: "Hubballi", Shimoga: "Shivamogga", Gulbarga: "Kalaburagi", Bellary: "Ballari", Tumkur: "Tumakuru", Hospet: "Hosapete", Tanjore: "Thanjavur", Alleppey: "Alappuzha", Quilon: "Kollam", Trichur: "Thrissur", Palghat: "Palakkad", Cannanore: "Kannur", Haora: "Howrah", Bhubaneshwar: "Bhubaneswar", "Dehra Dun": "Dehradun", Tuticorin: "Thoothukudi", Simla: "Shimla", Nasik: "Nashik" };
// English writes Osaka and Thane, not Ōsaka and Thāne. Macrons stay only where people really use them.
const MACRON = new Set(["NZ", "LV", "LT", "WS", "TO"]), DOTS = new Set("IN PK BD NP LK AF IR IQ SY JO LB SA YE OM AE QA KW BH EG LY SD DZ TN MA".split(" "));
const plain = (n, a2) => { let t = n.normalize("NFD"); if (!MACRON.has(a2)) t = t.replace(/\u0304/g, ""); if (DOTS.has(a2)) t = t.replace(/[\u0323\u0327\u0331\u0306]/g, ""); return t.normalize("NFC"); };
for (const x of c) { x.name = plain(x.name, x.country); if (x.altName) x.altName = plain(x.altName, x.country); if (x.country === "IN" && NOW[x.name]) { x.altName = x.name; x.name = NOW[x.name]; } }
// Missing from the source. People: Census of India 2011.
if (!c.some((x) => x.name === "Navi Mumbai")) c.push({ name: "Navi Mumbai", altName: "New Bombay", country: "IN", population: 1120547, loc: { coordinates: [73.0169, 19.0330] } });
c.sort((a, b) => b.population - a.population);
writeFileSync(new URL("../site/data/cities.json", import.meta.url), JSON.stringify({ name: c.map((x) => x.name), other: Object.fromEntries(c.map((x, i) => [i, other(x)]).filter((x) => x[1])), a2: c.map((x) => x.country).join(""), lat: c.map((x) => Math.round(x.loc.coordinates[1] * 1e3)), lon: c.map((x) => Math.round(x.loc.coordinates[0] * 1e3)), pop: c.map((x) => Math.round(x.population / 1e3)) }));
console.log(c.slice(0, 12).map((x) => x.name + " " + x.population), c.filter((x) => /Beng|Mumb|Pune|Kochi/.test(x.name)).slice(0, 6).map((x) => [x.name, x.altName, x.population, x.featureCode]));
