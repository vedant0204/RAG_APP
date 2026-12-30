"""What is happening: news from Wikipedia's Current Events pages, earthquakes (USGS), storms, fires and volcanoes (NASA EONET).
News is put on the map by the places the article links to. No guessing: a story without a place we know is left out."""
import collections, datetime as dt, html, json, pathlib, re, unicodedata
import pyarrow.parquet as pq
D = pathlib.Path(__file__).parent.parent; dl = D / "dl"; O = D / "site/data"
flat = lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).lower().strip()
C = json.load(open(O / "countries.json")); ci = json.load(open(O / "cities.json")); seas = json.load(open(O / "seas.json")); gates = json.load(open(O / "sea.json"))["gates"]
a2 = {}; country = {}
for n, c in enumerate(C): a2.setdefault(c["a2"], n)  # tiny territories share a code; the largest country comes first
for n, c in enumerate(C):
    for x in (c["name"], c["short"]): country[flat(x)] = n
country |= {k: next(n for n, c in enumerate(C) if c["id"] == v) for k, v in {"united states": "USA", "u.s.": "USA", "us": "USA", "uk": "GBR", "england": "GBR", "scotland": "GBR", "wales": "GBR", "northern ireland": "GBR", "ivory coast": "CIV", "democratic republic of the congo": "COD", "republic of the congo": "COG", "czech republic": "CZE", "south korea": "KOR", "north korea": "PRK", "russia": "RUS", "syria": "SYR", "iran": "IRN", "laos": "LAO", "vietnam": "VNM", "turkey": "TUR", "palestine": "PSE", "gaza strip": "PSE", "west bank": "PSE", "myanmar": "MMR", "georgia (country)": "GEO", "the gambia": "GMB", "the bahamas": "BHS", "east timor": "TLS", "cape verde": "CPV", "republic of ireland": "IRL", "bosnia and herzegovina": "BIH", "eswatini": "SWZ", "north macedonia": "MKD"}.items()}
city = collections.defaultdict(list); ALSO = {"gaza": "gaza city", "new york city": "new york", "washington": "washington, d.c.", "kyiv": "kiev", "sanaa": "sana'a"}
for n, name in enumerate(ci["name"]):
    for x in {flat(name), flat(ci["other"].get(str(n), "")), ALSO.get(flat(name), "")} - {""}: city[x].append(n)
state = collections.defaultdict(list); places = []
for r in pq.read_table(dl / "ne/admin1.parquet", columns=["name", "name_en", "adm0_a3", "admin", "latitude", "longitude", "type_en", "scalerank"]).to_pylist():
    k = country.get(flat(r["admin"] or ""));
    if k is None or not (r["name_en"] or r["name"]) or r["latitude"] is None: continue
    p = [r["name_en"] or r["name"], k, round(r["latitude"], 2), round(r["longitude"], 2), r["type_en"] or ""]; places.append(p)
    for x in {flat(p[0]), flat(r["name"] or "")} - {""}: state[x].append(p)
water = {flat(g["name"]): (g["name"], g["lat"], g["lon"]) for g in gates} | {"bab-el-mandeb": next((g["name"], g["lat"], g["lon"]) for g in gates if "Bab" in g["name"]), "strait of bab al-mandab": next((g["name"], g["lat"], g["lon"]) for g in gates if "Bab" in g["name"]), "strait of malacca": next((g["name"], g["lat"], g["lon"]) for g in gates if "Malacca" in g["name"]), "bosporus": next((g["name"], g["lat"], g["lon"]) for g in gates if "Bosporus" in g["name"])}
for s in reversed(seas): water.setdefault(flat(s[0]), (s[0], s[1], s[2]))
L = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]*))?\]\]"); URL = re.compile(r"\[(https?://[^\s\]]+)\s*([^\]]*)\]")
def plain(t):
    t = URL.sub("", t); t = L.sub(lambda m: m[2] if m[2] is not None else re.sub(r" \(.*\)$", "", m[1]), t); t = re.sub(r"\{\{[^{}]*\}\}|<ref.*?</ref>|<[^>]+>", "", t); return re.sub(r"\s+", " ", html.unescape(t.replace("'''", "").replace("''", ""))).strip()
def where(t):
    links = [(m.start(), m[1].split("#")[0].strip()) for m in L.finditer(t)]; txt = flat(plain(t)); said = {n for k, n in country.items() if len(k) > 3 and re.search(rf"\b{re.escape(k)}\b", txt)} | {country[flat(x)] for _, x in links if flat(x) in country}
    for _, x in links:
        if flat(x) in water and ("strait" in flat(x) or "canal" in flat(x)): w = water[flat(x)]; return dict(at=[w[1], w[2]], place=w[0], sure=2)
    found = []
    for at, x in links:
        f = flat(re.sub(r" \(.*\)$", "", x)); base, _, tail = f.partition(", "); before = re.search(r"\b(in|near|at|off|outside|of|from|on)\b[^.]{0,25}$", plain(t[:at]) + " ")
        if f in country: continue
        hit = None; inside = country.get(tail); s = [p for p in state.get(tail, [])] if tail else []
        cand = [n for n in city.get(base, []) if (inside is None or a2.get(ci["a2"][2 * n:2 * n + 2]) == inside) and (not s or a2.get(ci["a2"][2 * n:2 * n + 2]) in {p[1] for p in s})]
        named = [n for n in cand if a2.get(ci["a2"][2 * n:2 * n + 2]) in said] or ([n for n in cand if ci["pop"][n] >= 300] if not said or tail else [n for n in cand if ci["pop"][n] >= 1500])
        if named: n = max(named, key=lambda n: ci["pop"][n]); hit = (3, [ci["lat"][n] / 1e3, ci["lon"][n] / 1e3], ci["name"][n], a2.get(ci["a2"][2 * n:2 * n + 2]))
        else:
            p = [p for p in state.get(base, []) if p[1] in said or len(state[base]) == 1]
            if p: hit = (2, p[0][2:4], p[0][0], p[0][1])
        if hit: found.append((bool(before), hit[0], -at, hit))
    if found: _, k, _, h = max(found); return dict(at=h[1], place=h[2], c=h[3], sure=k)
    for _, x in links:
        if flat(x) in water: w = water[flat(x)]; return dict(at=[w[1], w[2]], place=w[0], sure=1)
    inside = [n for k, n in country.items() if len(k) > 3 and re.search(rf"\b(in|across|off|near|over) (the |northern |southern |eastern |western |central |occupied )*{re.escape(k)}\b", txt)]
    names = inside[:1] or [country[flat(x)] for _, x in links if flat(x) in country] or sorted(said, key=lambda n: txt.find(flat(C[n]["name"])) % 9999)
    if names: n = names[0]; return dict(at=C[n]["at"], place=C[n]["name"], c=n, sure=0)
KIND = {"armed": "Conflict", "disasters": "Disaster", "business": "Business", "law": "Law and crime", "politics": "Politics", "international": "Diplomacy", "health": "Health and nature", "science": "Science", "sports": "Sport", "arts": "Culture"}
news, lost = [], 0
for f in sorted((dl / "wiki").glob("*.txt")):
    kind, stack = "", []
    for line in f.read_text().split("\n"):
        h = re.match(r"^'''(.+?)'''", line)
        if h: kind = next((v for k, v in KIND.items() if h[1].lower().startswith(k)), "Politics"); stack = []; continue
        m = re.match(r"^(\*+)\s*(.+)", line)
        if not m: continue
        d, t = len(m[1]), m[2]; stack = stack[:d - 1]; src = [[re.sub(r"[()']", "", n).strip() or u.split("/")[2], u] for u, n in URL.findall(t)]
        if not src: stack.append(plain(t)); continue
        w = where(t); text = plain(t)
        if not w or len(text) < 25: lost += 1; continue
        gate = [g["name"] for g in gates if any(k in flat(text + " " + " ".join(stack)) for k in {"Strait of Hormuz": ["hormuz"], "Bab el-Mandeb Strait": ["mandeb", "mandab", "red sea"], "Suez Canal": ["suez canal"], "Panama Canal": ["panama canal"], "Bosporus Strait": ["bosporus", "turkish straits"], "Kerch Strait": ["kerch strait"], "Taiwan Strait": ["taiwan strait"], "Malacca Strait": ["malacca"]}.get(g["name"], ["~"]))]
        news.append({"d": f.stem, "k": kind, "t": text, "s": src[:3], **w, **({"topic": stack[-1]} if stack else {}), **({"gate": gate} if gate else {})})
print(len(news), "stories placed,", lost, "left out;", collections.Counter(n["sure"] for n in news), collections.Counter(n["k"] for n in news).most_common(), sum("gate" in n for n in news), "about a sea route")
q = [[round(f["properties"]["mag"], 1), f["properties"]["place"], f["properties"]["time"], round(f["geometry"]["coordinates"][1], 2), round(f["geometry"]["coordinates"][0], 2), round(f["geometry"]["coordinates"][2]), f["properties"]["url"]] for f in json.load(open(dl / "eq.json"))["features"]]
ev = {}
for f in json.load(open(dl / "eonet2.json"))["features"]:
    p = f["properties"]; k = p["categories"][0]["id"]
    if k == "seaLakeIce" or f["geometry"]["type"] != "Point": continue
    e = ev.setdefault(p["id"], dict(k={"severeStorms": "Storm", "wildfires": "Fire", "volcanoes": "Volcano"}.get(k, "Nature"), t=p["title"], url=(p["sources"] or [{}])[0].get("url", ""), path=[], open=p["closed"] is None)); x, y = f["geometry"]["coordinates"][:2]; e["path"].append([p["date"][:16], round(y, 2), round(x, 2), p.get("magnitudeValue"), p.get("magnitudeUnit")])
for e in ev.values(): e["path"].sort()
print(len(q), "earthquakes", len(ev), "storms and fires:", collections.Counter(e["k"] for e in ev.values()), list(ev.values())[0]["t"])
json.dump({"asof": "2026-12-29", "news": news[::-1], "quakes": q, "nature": list(ev.values())}, open(O / "events.json", "w"), ensure_ascii=False, separators=(",", ":"))
json.dump([p for p in places if p[4] not in ("",)], open(O / "states.json", "w"), ensure_ascii=False, separators=(",", ":")); print(len(places), "states;", (O / "states.json").stat().st_size, (O / "events.json").stat().st_size)
import random; random.seed(4)
for n in random.sample(news, 26): print(n["d"][5:], n["sure"], "|", n["place"], "|", n["t"][:150])
