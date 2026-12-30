"""Borders between the states and provinces inside each country, and the large rivers (Natural Earth, public domain) -> site/data/state_lines.json, rivers.json.
Same packing as border.json: steps of 1/500 degree."""
import base64, collections, json, pathlib
import numpy as np, pyarrow.parquet as pq, shapely
from shapely.ops import linemerge
D = pathlib.Path(__file__).parent.parent; NE = D / "dl/ne"
def write(name, lines, tol):
    head, steps = [], []
    for l in lines:
        c = np.round(np.array(l.simplify(tol).coords)[:, :2] * 500).astype(int); d = np.diff(c, axis=0); keep = np.r_[True, (d != 0).any(1)]; c = c[keep]; d = np.diff(c, axis=0)
        if len(c) < 2 or abs(d).max() > 32000: continue
        head += [len(c), c[0][0], c[0][1]]; steps += d.ravel().tolist()
    raw = np.array([len(head) // 3, len(steps)], "<i4").tobytes() + np.array(head, "<i4").tobytes() + np.array(steps, "<i2").tobytes(); p = D / "site/data" / name; p.write_text(json.dumps({"packed": base64.b64encode(raw).decode()})); print(name, len(head) // 3, "lines", p.stat().st_size // 1024, "KB")
t = pq.read_table(NE / "admin1.parquet", columns=["adm0_a3", "geometry"]).to_pydict(); seen = collections.defaultdict(list)
for a, g in zip(t["adm0_a3"], t["geometry"]):
    for ring in shapely.get_rings(shapely.from_wkb(g)):
        c = np.round(shapely.get_coordinates(ring), 5); k = [tuple(x) for x in c.tolist()]
        for p, q in zip(k, k[1:]):
            if p != q: seen[(p, q) if p < q else (q, p)].append(a)
inner = [k for k, v in seen.items() if len(v) > 1 and v[0] == v[1]]; m = linemerge(shapely.MultiLineString(inner)); write("state_lines.json", [l for l in m.geoms if l.length > .02], .012)
t = pq.read_table(NE / "ne_10m_rivers_lake_centerlines.parquet", columns=["scalerank", "featurecla", "name_en", "name", "geometry"]).to_pydict(); L, names = [], {}
for r, f, n, n2, g in zip(t["scalerank"], t["featurecla"], t["name_en"], t["name"], t["geometry"]):
    if r is None or r > 6 or g is None or "Lake" in (f or ""): continue
    for l in shapely.get_parts(shapely.from_wkb(g)):
        L.append(l); n0 = n or n2
        if n0 and r <= 5 and l.length > names.get(n0, [0])[0]: p = l.interpolate(.5, normalized=True); names[n0] = [l.length, r, round(p.y, 2), round(p.x, 2)]
write("rivers.json", L, .015); out = [[k, *v[1:]] for k, v in names.items() if v[0] > 1.2]; (D / "site/data/river_names.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"))); print(len(out), "river names")
# how wide each state is, in km, so that its name is written only where it fits
f = D / "site/data/states.json"; S = json.loads(f.read_text()); t = pq.read_table(NE / "admin1.parquet", columns=["geometry"]).to_pydict()["geometry"]; G = [shapely.from_wkb(g) for g in t]; tree = shapely.STRtree(G); n = 0
for s in S:
    p = shapely.Point(s[3], s[2]); hit = tree.query(p, predicate="intersects"); g = G[hit[0]] if len(hit) else G[tree.nearest(p)]; big = max(shapely.get_parts(g), key=lambda q: q.area); s[5:] = [round((big.area * 12364 * np.cos(np.radians(s[2]))) ** .5)]; n += len(hit) > 0
f.write_text(json.dumps(S, ensure_ascii=False, separators=(",", ":"))); print(n, "of", len(S), "states measured")
