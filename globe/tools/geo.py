"""Countries, coasts, borders, sea names, and the ports each country uses for each kind of ship.
Borders: Natural Earth 5.1.2, the version drawn from India's point of view."""
import base64, array, collections, json, math, pathlib, struct
import pyarrow.parquet as pq, shapely
from PIL import Image, ImageDraw
D = pathlib.Path(__file__).parent.parent / "dl"; OUT = D.parent / "site/data"
t = pq.read_table(D / "ne/ne_10m_admin_0_countries_ind.parquet", columns=["ADM0_A3_IN", "ADM0_A3", "NAME", "NAME_LONG", "NAME_HI", "CONTINENT", "SUBREGION", "POP_EST", "GDP_MD", "ISO_A2_EH", "LABEL_X", "LABEL_Y", "LABELRANK", "MIN_LABEL", "geometry"]).to_pylist()
A3 = {"SDS": "SSD", "KOS": "XKX", "PSX": "PSE", "SAH": "ESH"}
rows = sorted((r for r in t if r["geometry"]), key=lambda r: -(r["POP_EST"] or 0)); C, shape = [], []
for r in rows:
    g = shapely.from_wkb(r["geometry"]); c = A3.get(r["ADM0_A3"], r["ADM0_A3"])
    nm = r["NAME_LONG"] if "." in r["NAME"] else {"United States of America": "United States"}.get(r["NAME"], r["NAME"]); C.append(dict(id=c, name=nm, short=r["NAME"] if len(r["NAME"]) < len(nm) else nm, hi=r["NAME_HI"] or "", a2=r["ISO_A2_EH"], region=r["SUBREGION"], pop=int(r["POP_EST"] or 0), gdp=int(r["GDP_MD"] or 0), at=[round(r["LABEL_Y"], 2), round(r["LABEL_X"], 2)], rank=round(r["MIN_LABEL"], 1), size=round(math.sqrt(g.area), 1))); shape.append(g)
print(len(C), "countries, first", [c["id"] for c in C[:5]])
rings = lambda g: [r for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]) for r in (p.exterior, *p.interiors)]
# --- which country is where, as a picture: grey value = position in the list + 1
W = 8192; im = Image.new("L", (W, W // 2)); dr = ImageDraw.Draw(im); px = lambda q: [((x + 180) / 360 * W, (90 - y) / 180 * W / 2) for x, y in q]
for n in sorted(range(min(len(C), 254)), key=lambda n: -shape[n].area):
    for p in (shape[n].geoms if shape[n].geom_type == "MultiPolygon" else [shape[n]]): dr.polygon(px(p.exterior.coords), fill=n + 1)
im.resize((4096, 2048), Image.NEAREST).save(D.parent / "site/img/where.png", optimize=True)
# --- a line used by two countries is a border, by one country a coast
seen = collections.defaultdict(list); key = lambda p: (round(p[0], 5), round(p[1], 5))
for n, g in enumerate(shape):
    for r in rings(g):
        q = [key(p) for p in r.coords]
        for a, b in zip(q, q[1:]):
            if a != b: seen[(a, b) if a < b else (b, a)].append(n)
touch = collections.defaultdict(set)
for s in seen.values():
    if len(set(s)) > 1:
        for x in s: touch[C[x]["id"]] |= {C[y]["id"] for y in s if y != x}
def lines(border):
    out = []
    for n, g in enumerate(shape):
        for r in rings(g):
            q = [key(p) for p in r.coords]; cur = []
            for a, b in zip(q, q[1:]):
                if a == b: continue
                s = seen[(a, b) if a < b else (b, a)]; shared = len(set(s)) > 1
                ok = (shared and n == min(s)) if border else (not shared and not (abs(a[0]) > 179.99 and abs(b[0]) > 179.99) and not (a[1] < -89.9 and b[1] < -89.9))
                if ok: cur = cur or [a]; cur.append(b)
                elif cur: out.append(cur); cur = []
            if cur: out.append(cur)
    return out
def write(name, L, tol):  # each line: how many points, first point (0.002 degree steps, 32 bit), then small steps (16 bit)
    head, step = array.array("i"), array.array("h"); n = 0
    for l in L:
        if tol: l = list(shapely.LineString(l).simplify(tol).coords)
        q = []
        for x, y in l:
            p = (round(x * 500), round(y * 500))
            if not q or p != q[-1]: q.append(p)
        if len(q) < 2 or (tol and len(q) < 4 and max(abs(q[0][0] - q[-1][0]), abs(q[0][1] - q[-1][1])) < 40): continue
        head.extend((len(q), *q[0])); n += len(q)
        for a, b in zip(q, q[1:]): step.extend((b[0] - a[0], b[1] - a[1]))
    (OUT / name).write_text(json.dumps({"packed": base64.b64encode(struct.pack("<2i", len(head) // 3, len(step)) + head.tobytes() + step.tobytes()).decode()})); print(name, len(head) // 3, "lines", n, "points", (OUT / name).stat().st_size)
co, bo = lines(False), lines(True)
write("coast.json", co, .04); write("border.json", bo, .02); write("coast_fine.json", co, 0); write("border_fine.json", bo, 0)
# --- names of oceans and seas
sea = []
for r in pq.read_table(D / "ne/ne_10m_geography_marine_polys.parquet", columns=["name", "name_en", "featurecla", "scalerank", "min_label", "geometry"]).to_pylist():
    g = shapely.from_wkb(r["geometry"]); n = r["name_en"] or r["name"]
    if not n: continue
    big = max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g; p = shapely.maximum_inscribed_circle(big.simplify(.2) if big.area > 1 else big).coords[0]
    sea.append([n.title() if n.isupper() else n, round(p[1], 2), round(p[0], 2), r["scalerank"], round(math.sqrt(big.area), 1)])
sea.sort(key=lambda s: -s[4]); json.dump(sea, open(OUT / "seas.json", "w"), ensure_ascii=False); print("seas", len(sea), sea[:8])
# --- ports
F = json.load(open(D / "pw_flows.json")); kinds = [k[7:] for k in F["kinds"][:5]]; P = {p["portid"]: p for p in json.load(open(D / "pw_ports.json"))}
ports, at, use, by = [], {}, {}, collections.defaultdict(list)
for pid, p in P.items():
    if pid in F["ports"]: by[p["ISO3"]].append(pid)
def add(pid):
    if pid not in at: p = P[pid]; at[pid] = len(ports); ports.append([p["portname"].split(" (")[0], p["ISO3"], round(p["lat"], 3), round(p["lon"], 3)])
    return at[pid]
def pick(c, d, k, n=4):
    v = sorted(((F["ports"][p][d * 5 + k], p) for p in by[c]), reverse=True)[:n]; s = sum(x for x, _ in v)
    if s <= 0: return None
    v = [(x / s, p) for x, p in v if x / s >= .07]; s = sum(x for x, _ in v); return [[add(p), round(x / s, 3)] for x, p in v]
named = lambda n: next(p for p, v in P.items() if n in v["portname"].upper())
PIPE = {"KAZ": "NOVOROS", "AZE": "BOTAS", "TKM": "NOVOROS"}  # oil from the closed Caspian Sea leaves through these ports
for c in {x["id"] for x in C} | set(by):
    src = [c] if by[c] else sorted(n for n in touch[c] if by[n])
    if not src: continue
    use[c] = {}
    for d, w in enumerate(("out", "in")):
        for k, kind in enumerate(kinds):
            r = None
            if c in PIPE: r = [[add(named(PIPE[c])), 1]]
            elif by[c]: r = pick(c, d, k) or pick(c, d, 2) or pick(c, 1, 3) or pick(c, 1, 0) or pick(c, 0, 0)
            else:
                o = [x for n in src for x in (pick(n, d, k, 1) or [])]
                if o: r = [[p, round(1 / len(o), 3)] for p, _ in o]
            if r: use[c][w + "_" + kind] = r
json.dump(C, open(OUT / "countries.json", "w"), ensure_ascii=False, separators=(",", ":")); json.dump({"ports": ports, "use": use, "touch": {k: sorted(v) for k, v in touch.items()}}, open(D / "geo.json", "w"))
print(len(ports), "ports,", len(use), "countries with a way to the sea; India touches", sorted(touch["IND"]))
