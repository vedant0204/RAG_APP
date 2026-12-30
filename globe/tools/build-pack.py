"""Turns the raw outlines (build-fetch.py) and the ground pictures (build-ground.py) into one small JSON file per place.
    python3 -I tools/build-pack.py RAW_DIR [place ...]
Format of the packed text "b" (base64 of bytes), read by js/build.js. Units are half metres, east and north of the place, on the flat plane that touches the ball there.
  building: byte kind(0-2) est(3) has-min(4) roof(5-7) | byte colour | varint height | [varint min] | [varint roof height] | varint rings*2... see write()
"""
import base64, json, math, os, sys
from collections import defaultdict
import numpy as np, shapely
from shapely import STRtree, affinity
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = sys.argv[1]; OUT = os.path.join(HERE, "../site/data/build"); os.makedirs(OUT, exist_ok=True); R = 6371000.0
PLACES = json.load(open(os.path.join(HERE, "build-places.json"))); HAND = json.load(open(os.path.join(HERE, "build-hand.json"))); PICK = sys.argv[2:]
FLAT, PYRAMID, DOME, ONION, BOWL = range(5)
HOME, GLASS, HALL, BARE, OLD, SEATS = range(6) # how the walls look
ROOF = {"pyramidal": PYRAMID, "hipped": PYRAMID, "dome": DOME, "onion": ONION, "round": FLAT}
HALLS = {"industrial", "warehouse", "hangar", "factory", "manufacture", "retail", "supermarket", "train_station", "transportation", "sports_hall", "sports_centre", "storage_tank", "stadium", "grandstand", "garage", "garages", "parking", "service", "shed", "greenhouse", "farm_auxiliary"}
BLIND = {"roof", "carport", "shelter", "monument", "bridge_structure", "bunker", "toilets", "kiosk", "wall"}
OLDS = {"church", "cathedral", "temple", "mosque", "shrine", "chapel", "monastery", "basilica", "synagogue", "religious", "castle", "palace", "ruins"}

def rows(k, t): return [json.loads(l) for l in open(f"{RAW}/{k}.{t}.jsonl") if l.strip()]
def plane(at):
    la, lo = map(math.radians, at)
    def f(c):
        c = np.asarray(c, float); a, o = np.radians(c[:, 1]), np.radians(c[:, 0]) - lo; return np.column_stack([R * np.cos(a) * np.sin(o), R * (np.sin(a) * math.cos(la) - np.cos(a) * math.sin(la) * np.cos(o))])
    return f
def flat(g, f):
    s = shape(g); return shapely.make_valid(shapely.transform(s, f))
def polys(g):
    return [] if g.is_empty else [g] if g.geom_type == "Polygon" else [p for x in getattr(g, "geoms", []) for p in polys(x)]

def clean(p, tol):
    """Fewer corners, half metre steps, still a proper outline."""
    q = p.simplify(tol)
    if not q.is_valid or q.is_empty: q = shapely.make_valid(q)
    q = shapely.set_precision(q, .5); out = []
    for x in polys(q):
        if x.area < 6: continue
        out.append(Polygon(x.exterior, [h for h in x.interiors if Polygon(h).area > 25]))
    return out

def tall(r):
    """Height in metres and whether it is only worked out."""
    if r.get("height") and r["height"] > 1.5: return float(r["height"]), 0
    if r.get("num_floors"): return r["num_floors"] * 3.2 + 1.2, 1
    return None, 1

def kind(r, h, area):
    c, s = r.get("class") or "", r.get("subtype") or ""
    if c in BLIND: return BARE
    if c in OLDS or s == "religious": return OLD
    if c in HALLS or s in ("industrial", "transportation"): return HALL if h < 40 else GLASS
    if h > 60 and c in ("", "office", "commercial", "hotel"): return GLASS
    if c in ("office", "commercial") and h > 22: return GLASS
    if area > 2500 and h < 13 and c not in ("apartments", "residential", "house", "terrace"): return HALL
    return HOME

class Bytes(bytearray):
    def u(s, v):
        v = int(v)
        while v > 127: s.append(v & 127 | 128); v >>= 7
        s.append(v)
    def z(s, v): v = int(v); s.u(v * 2 if v >= 0 else -v * 2 - 1)

def write(b, at, o):
    """One building; at = first corner of the one before."""
    rings = [list(o["p"].exterior.coords)[:-1]] + [list(h.coords)[:-1] for h in o["p"].interiors]
    b.append(o["kind"] | o["est"] << 3 | (o["min"] > 0) << 4 | o["roof"] << 5); b.append(o["ink"]); b.u(round(o["h"] * 2))
    if o["min"] > 0: b.u(round(o["min"] * 2))
    if o["roof"]: b.u(round(o["rh"] * 2))
    b.u(len(rings[0]) * 2 + (len(rings) > 1))
    if len(rings) > 1: b.u(len(rings) - 1); [b.u(len(r)) for r in rings[1:]]
    x, y = at; first = None
    for r in rings:
        if first: x, y = first
        for i, (px, py) in enumerate(r):
            px, py = round(px * 2), round(py * 2); b.z(px - x); b.z(py - y); x, y = px, py
            if first is None: first = (x, y)
    return first

def morton(x, y):
    n = 0
    for i in range(16): n |= (x >> i & 1) << 2 * i | (y >> i & 1) << 2 * i + 1
    return n

def pack(k, p):
    f = plane(p["at"]); hand = HAND.get(k, {}); cap = p.get("cap", 12000); ra = p.get("r", 2600); g = np.load(f"{RAW}/{k}.ground.npz"); high = g["high"] if "high" in g else None; rgb = g["rgb"]; low = p.get("low", 8)
    parts = defaultdict(list); base = []; drop = set(hand.get("drop", [])); fix = hand.get("fix", {})
    if hand.get("parts", True):
        for r in rows(k, "part"):
            if r.get("is_underground"): continue
            r["s"] = flat(r["g"], f); parts[r.get("building_id")].append(r)
    for r in rows(k, "building"):
        if r.get("is_underground") or r["id"] in drop or r.get("name") in drop: continue
        r["s"] = flat(r["g"], f)
        if r["s"].area < 9 or not r["s"].centroid.within(shapely.Point(0, 0).buffer(ra)): continue
        r.update(fix.get(r.get("name") or "-", fix.get(r["id"], {}))); base.append(r)
    # what is known about heights near each building
    know = [(r["s"].centroid, tall(r)[0]) for r in base if tall(r)[0] and tall(r)[0] < 60]; tree = STRtree([c for c, _ in know]) if know else None; hs = np.array([h for _, h in know])
    def near(c):
        if tree is None: return None
        i = tree.query(c.buffer(220)); return float(np.median(hs[i])) if len(i) >= 6 else None
    def space(s):
        """Height seen from space."""
        if high is None: return None
        a, b, c, d = s.bounds; H, W = high.shape; X = np.arange(math.floor(a / 2), math.ceil(c / 2) + 1) + W // 2; Y = H // 2 - np.arange(math.floor(b / 2), math.ceil(d / 2) + 1)
        X, Y = X[(X >= 0) & (X < W)], Y[(Y >= 0) & (Y < H)]
        if not len(X) or not len(Y): return None
        mx, my = np.meshgrid(X, Y); inside = shapely.contains_xy(s, (mx - W // 2) * 2., (H // 2 - my) * 2.); v = high[my, mx]; v = v[inside & (v > 1.5)]
        return float(np.percentile(v, 75)) if len(v) >= 2 else None
    def guess(r):
        a = r["s"].area; rule = 3.5 if a < 40 else 6.5 if a < 160 else 10 if a < 420 else 13 if a < 1500 else 12
        s = space(r["s"])
        if s: return max(3., s)
        n = near(r["s"].centroid); c = r.get("class") or ""
        if c in BLIND: return 4.5
        if c in ("house", "detached", "bungalow"): return 7.
        if c in HALLS: return min(rule, 9.)
        if n and p.get("near", True): return n if a > 70 else min(n, 4 + a / 14)
        return rule * low / 8
    def ink(s):
        """Colour of the roof from above: the mean of the picture dots inside, or the nearest one."""
        a, b, c, d = s.bounds; H, W, _ = rgb.shape; X = np.clip(np.arange(round(a / 5), round(c / 5) + 1) + W // 2, 0, W - 1); Y = np.clip(H // 2 - np.arange(round(b / 5), round(d / 5) + 1), 0, H - 1)
        if len(X) * len(Y) < 9: q = s.representative_point(); return rgb[min(max(H // 2 - round(q.y / 5), 0), H - 1), min(max(W // 2 + round(q.x / 5), 0), W - 1)].astype(float)
        mx, my = np.meshgrid(X, Y); inside = shapely.contains_xy(s, (mx - W // 2) * 5., (H // 2 - my) * 5.); v = rgb[my, mx][inside]; return (v if len(v) else rgb[my, mx].reshape(-1, 3)).mean(0)
    out = []
    def add(s, h, est, knd, mn=0, roof=FLAT, rh=0, keep=False, tol=None):
        for q in clean(s, tol or (.35 if keep or s.area < 90 else .8)): out.append(dict(p=orient(q), h=h, est=est, kind=knd, min=mn, roof=roof, rh=rh, keep=keep, rgb=ink(q)))
    exact = hand.get("exact", [])
    for r in base:
        s = r["s"]; h, est = tall(r); ps = parts.get(r["id"], []); known = h; big = max([tall(x)[0] or 0 for x in ps] + [h or 0]); star = (r.get("name") or "") in exact or (r.get("en") or "") in exact
        if h is None: h = guess(r)
        kd = kind(r, h, s.area)
        if r.get("class") == "stadium" and s.area > hand.get("bowl_from", 3500) and polys(s)[0].interiors and not ps: # seats that fall towards the pitch, and a roof over the outer part
            hh = r.get("height") or 28; q = max(polys(s), key=lambda x: x.area); hole = max((Polygon(i) for i in q.interiors), key=lambda x: x.area); body = Polygon(q.exterior); w = body.exterior.distance(hole); add(Polygon(q.exterior, [hole.exterior]), hh - 2, est, SEATS, 0, BOWL, hh - 4, True)
            if r.get("roofed", True): add(Polygon(body.buffer(1).exterior, [body.buffer(-w * r.get("cover", .55)).exterior]), hh, est, BARE, hh - 1.5, FLAT, 0, True)
            continue
        if ps and (hand.get("parts_from", 0) <= big or star):
            cover = unary_union([x["s"] for x in ps]).area / max(s.area, 1)
            if cover < .3: add(s, min(h, guess(r) if known else h), est, kd, keep=star)
            for x in ps:
                x.update(fix.get(x["id"], {})); ph, pe = tall(x)
                if ph is None: ph, pe = (x.get("else") or min(h, 12)), 1
                mn = x.get("min_height") or 0; sh = x.get("roof_shape"); ro = ROOF.get(sh, FLAT); rh = x.get("roof_height") or 0
                if ro in (DOME, ONION, PYRAMID) and not rh: rh = min(ph - mn, math.sqrt(x["s"].area) * (.5 if ro != ONION else .9))
                if ro == PYRAMID and sh == "hipped" and x["s"].area > 900: ro, ph, rh = FLAT, ph - rh * .5, 0
                if sh in ("gabled", "skillion", "gambrel", "round", "mansard") and rh < 25: ph -= rh * .5
                if ph - mn < .6: mn = max(0, ph - .6)
                add(x["s"], ph, pe, kind({**r, **{a: b for a, b in x.items() if a in ("class",)}}, ph, x["s"].area), mn, ro, min(rh, ph - mn) if ro else 0, True)
            continue
        if ps and known is None:
            q = [(tall(x)[0] or 0, x["s"].area) for x in ps if tall(x)[0]]
            if q: q.sort(); t = sum(a for _, a in q); c = 0; h = next(v for v, a in q if (c := c + a) >= .6 * t)
        sh = r.get("roof_shape"); ro = ROOF.get(sh, FLAT) if star or sh in ("dome", "onion") else FLAT; add(s, h, est, kd, r.get("min_height") or 0, ro, (r.get("roof_height") or 0) if ro else 0, star)
    # small neighbours of the same height become one block where a town is too dense to draw house by house
    n0 = len(out); small = [i for i, o in enumerate(out) if not o["keep"] and o["p"].area < p.get("join", 140) and o["min"] == 0]
    if n0 > cap and small:
        t = STRtree([out[i]["p"] for i in small]); up = list(range(len(small))); size = [out[i]["p"].area for i in small]
        def root(i):
            while up[i] != i: up[i] = up[up[i]]; i = up[i]
            return i
        a, b = t.query([out[i]["p"].buffer(p.get("gap", 1.2)) for i in small], predicate="intersects")
        for i, j in zip(a, b):
            if i >= j: continue
            x, y = root(i), root(j)
            if x != y and size[x] + size[y] < p.get("block", 1100) and abs(out[small[i]]["h"] - out[small[j]]["h"]) < 4: up[y] = x; size[x] += size[y]
        grp = defaultdict(list); [grp[root(i)].append(small[i]) for i in range(len(small))]; gone = set(); extra = []
        for v in grp.values():
            if len(v) < 2: continue
            g2 = p.get("gap", 1.2) * .6; u = unary_union([out[i]["p"].buffer(g2, join_style="mitre") for i in v]).buffer(-g2, join_style="mitre"); A = [out[i]["p"].area for i in v]; h = float(np.average([out[i]["h"] for i in v], weights=A)); gone.update(v)
            for q in polys(u):
                for z in clean(q, 1.1): extra.append(dict(out[v[int(np.argmax(A))]], p=orient(z), h=h, est=1, many=len(v)))
        out = [o for i, o in enumerate(out) if i not in gone] + extra
    # the big and the near ones first; what is over the limit is left out
    for o in out: c = o["p"].centroid; o["d"] = math.hypot(c.x, c.y); o["w"] = 1e9 if o["keep"] else o["p"].area ** .7 * (o["h"] + 4) * math.exp(-(o["d"] / ra) ** 2 * 1.2)
    out.sort(key=lambda o: -o["w"]); left = max(0, len(out) - cap); out = out[:cap]; tri = 0; cut = 0
    for i, o in enumerate(out):
        n = len(o["p"].exterior.coords) - 1 + sum(len(h.coords) - 1 for h in o["p"].interiors); tri += n * 3 + (n * 10 if o["roof"] in (DOME, ONION) else 0); cut = i + 1
        if tri > p.get("tri", 245000): break
    left += len(out) - cut; out = out[:cut]
    # colours: 48 tones for the place
    C = np.array([o["rgb"] for o in out]); rng = np.random.default_rng(1); M = C[rng.choice(len(C), min(48, len(C)), replace=False)].copy()
    for _ in range(12):
        near_ = ((C[:, None] - M[None]) ** 2).sum(2).argmin(1)
        for j in range(len(M)):
            if (near_ == j).any(): M[j] = C[near_ == j].mean(0)
    for o, j in zip(out, near_): o["ink"] = int(j)
    phone = min(len(out), p.get("phone", 5000)); tiers = [out[:phone], out[phone:]]; b = Bytes(); at = (0, 0); order = []
    for t in tiers:
        t.sort(key=lambda o: morton(int(o["p"].centroid.x / 40) + 512, int(o["p"].centroid.y / 40) + 512))
        for o in t: at = write(b, at, o); order.append(o)
    corners = sum(len(o["p"].exterior.coords) - 1 + sum(len(h.coords) - 1 for h in o["p"].interiors) for o in out)
    roads, nr = streets(k, f, ra, p)
    j = dict(id=k, name=p["name"], at=p["at"], r=ra, count=len(out), phone=phone, est=sum(o["est"] for o in out), left=left, corners=corners, ink="".join("%02x%02x%02x" % tuple(int(v) for v in m) for m in M), own=hand.get("own", []), b=base64.b64encode(bytes(b)).decode(), roads=roads)
    s = json.dumps(j, separators=(",", ":"), ensure_ascii=False); open(f"{OUT}/{k}.json", "w").write(s)
    hh = [o["h"] for o in out]; print(f"{k:16} raw {len(base):6} packed {n0:6} -> {len(out):6} left out {left:5} est {j['est']:6} corners {corners:7} tri~{tri:7} roads {nr:5} {len(s) // 1024:4} KB  height median {np.median(hh):.0f} max {max(hh):.0f}", flush=True)
    return dict(id=k, name=p["name"], at=p["at"], r=ra, buildings=len(out), estimated=j["est"], high=round(max(hh)), kb=len(s) // 1024, space=high is not None)

WAY = {"motorway": 0, "trunk": 0, "primary": 1, "secondary": 2, "tertiary": 3, "residential": 4, "unclassified": 4, "living_street": 4, "pedestrian": 5}
def streets(k, f, ra, p):
    """Middle lines of roads: byte kind, varint corners, steps in metres."""
    b = Bytes(); at = (0, 0); n = 0; disc = shapely.Point(0, 0).buffer(ra); L = defaultdict(list)
    for r in rows(k, "road"):
        c = r.get("class")
        if r.get("subtype") != "road" or c not in WAY: continue
        s = shapely.transform(shape(r["g"]), f).intersection(disc); L[WAY[c]] += [x for x in (s.geoms if hasattr(s, "geoms") else [s]) if x.geom_type == "LineString" and x.length > 12]
    for c in sorted(L):
        m = shapely.line_merge(shapely.MultiLineString(L[c])); g = [x.simplify(2.2) for x in (m.geoms if hasattr(m, "geoms") else [m]) if x.length > (18 if c < 4 else 40)]
        g.sort(key=lambda x: morton(int(x.coords[0][0] / 40) + 512, int(x.coords[0][1] / 40) + 512))
        for x in g:
            q = [(round(a), round(d)) for a, d in x.coords]; b.append(c); b.u(len(q)); u, v = at
            for a, d in q: b.z(a - u); b.z(d - v); u, v = a, d
            at = q[0]; n += 1
    return base64.b64encode(bytes(b)).decode(), n

index = f"{OUT}/index.json"; old = {x["id"]: x for x in json.load(open(index))["places"]} if os.path.exists(index) else {}
for k, p in PLACES.items():
    if (PICK and k not in PICK) or not os.path.exists(f"{RAW}/{k}.ground.npz"): continue
    old[k] = pack(k, p)
rel = json.load(open(f"{RAW}/release.json"))["release"]
json.dump({"release": rel, "places": [old[k] for k in PLACES if k in old]}, open(index, "w"), separators=(",", ":"), ensure_ascii=False)
print("all", sum(x["kb"] for x in old.values()), "KB")
