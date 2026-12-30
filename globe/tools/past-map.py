"""Empires and states through time, from Cliopatria v0.2.2 (Seshat, CC BY 4.0, zenodo 24518977).
Every change year of the data becomes one small picture: the grey value of a dot = place of its state in that year's list.
The list is not stored: it is all rows with from <= year <= to, in file order (largest first), counted from 1.
usage: past-map.py <cliopatria.geojson> <work folder> rows|draw <part> <parts>|pack"""
import collections, io, json, math, pathlib, pickle, re, sys
import numpy as np, shapely
from PIL import Image, ImageDraw
from shapely.geometry import shape, LineString
from scipy import ndimage as nd
D = pathlib.Path(__file__).resolve().parent.parent; OUT = D / "site/data/past/map"; src, work, job = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]; work.mkdir(exist_ok=True); W, H = 4096, 2048
clean = lambda s: s[1:-1] if s.startswith("(") and s.endswith(")") else s
parts = lambda g: [q for p in g.geoms for q in parts(p)] if hasattr(g, "geoms") else [g] if g.geom_type == "Polygon" and not g.is_empty else []

def label(g):
    """The point deepest inside the largest piece, and how wide that piece is there, in km."""
    p = max(parts(g), key=lambda q: q.area * math.cos(math.radians(q.centroid.y))); k = math.cos(math.radians(max(-80, min(80, p.centroid.y))))
    flat = shapely.make_valid(shapely.transform(p, lambda a: a * [k, 1])); flat = max(parts(flat), key=lambda q: q.area) if parts(flat) else p; flat = flat.simplify(.05) if flat.area > .5 else flat
    c = shapely.maximum_inscribed_circle(flat, tolerance=max(.02, math.sqrt(flat.area) / 60)).coords[0]; x0, _, x1, _ = flat.bounds
    cut = flat.intersection(LineString([(x0 - 1, c[1]), (x1 + 1, c[1])])); segs = [s for s in getattr(cut, "geoms", [cut]) if s.geom_type == "LineString"]
    wide = max((s.length for s in segs if s.distance(shapely.Point(c)) < .05), default=math.sqrt(flat.area)) * 111.2
    return round(c[1], 2), round(((c[0] / k + 180) % 360) - 180, 2), round(min(wide, 2.2 * math.sqrt(flat.area) * 111.2))

# Mistakes found in the data (checked against Wikipedia), and what we do about them.
def repair(p):
    n, a, b = p["Name"], p["FromYear"], p["ToYear"]
    if n == "Republic of Vietnam" and b == 1966: p["ToYear"] = 1972            # the data gives South Vietnam to the United States from 1967 to 1972
    if n == "Republic of El Salvador" and b == 1978: p["ToYear"] = 1991        # no row at all from 1979 to 1991
    if n == "East Africa Protectorate": p.update(Name="British Africa", Wikipedia="British Empire") # that protectorate ended in 1920; these are the last British colonies in Africa
    if n == "British Africa": p["Wikipedia"] = "British Empire"
    if n == "British Gold Coast" and a >= 1900: p.update(Name="British West Africa", Wikipedia="British West Africa") # the shape is the Gold Coast and Nigeria together

if job == "rows":
    R = []
    for f in json.load(open(src))["features"]:
        p, g = f["properties"], shapely.make_valid(shape(f["geometry"])); repair(p)
        R.append((p, g, label(g) if p["Type"] == "POLITY" else None))
    R.sort(key=lambda r: (-round(r[0]["Area"]), r[0]["Name"], r[0]["FromYear"])); pickle.dump(R, open(work / "rows.pkl", "wb"))
    P = [r[0] for r in R if r[0]["Type"] == "POLITY"]; ys = sorted({p["FromYear"] for p in P} | {p["ToYear"] + 1 for p in P if p["ToYear"] < 2024}); ys = [y for y in ys if y]; json.dump(ys, open(work / "years.json", "w")); print(len(R), "rows", len(ys), "years with a change")

if job in ("draw", "near"):
    R = [r for r in pickle.load(open(work / "rows.pkl", "rb")) if r[0]["Type"] == "POLITY" and not r[0]["Components"]]; where = np.array(Image.open(D / "site/img/where.png")); land = where > 0
    if job == "near": # for every dot at sea the nearest dot on land: the sea takes the state of its nearest coast, the page cuts it off at the real coast
        d, (i, j) = nd.distance_transform_edt(~land, return_indices=True); np.savez(work / "near.npz", i=i.astype("i2"), j=j.astype("i2"), coast=nd.distance_transform_edt(land) <= 6); sys.exit()
    N = np.load(work / "near.npz"); ni, nj, coast = N["i"], N["j"], N["coast"]; C = json.load(open(D / "site/data/countries.json")); IND = [c["id"] for c in C].index("IND") + 1
    k, n = int(sys.argv[4]), int(sys.argv[5]); px = lambda c: [((x + 180) / 360 * W - .5, (90 - y) / 180 * H - .5) for x, y, *_ in c]; log = {}
    boxes = nd.find_objects(where)
    for y in json.load(open(work / "years.json"))[k::n]:
        A = [r for r in R if r[0]["FromYear"] <= y <= r[0]["ToYear"]]; assert len(A) < 255; im = Image.new("L", (W, H)); d = ImageDraw.Draw(im)
        for i, (p, g, _) in enumerate(A):
            for q in parts(g):
                d.polygon(px(q.exterior.coords), fill=i + 1)
                for h in q.interiors: # a hole shows what lies under it: larger states are drawn first, so ask for the row below
                    if shapely.Polygon(h).area < .05: continue
                    pt = shapely.Polygon(h).representative_point(); under = next((m + 1 for m in range(i - 1, -1, -1) if A[m][1].contains(pt)), 0); d.polygon(px(h.coords), fill=under)
        a = np.array(im); a[~land] = 0
        for _ in range(4): # coasts that do not fit: free land right at the sea and next to a state belongs to that state
            free = land & coast & (a == 0); fi, fj = np.nonzero(free); v = np.zeros(len(fi), "uint8")
            for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)): u = a[np.clip(fi + di, 0, H - 1), (fj + dj) % W]; v = np.where(v == 0, u, v)
            a[fi, fj] = v
        note = {}
        if y >= 1947: # from 1947 on: the globe's own borders (Indian view) wherever a country of today was not divided between states
            whole = {}
            for c, b in enumerate(boxes):
                if not b: continue
                m = where[b] == c + 1; h = np.bincount(a[b][m], minlength=256)
                if h[1:].sum() < 1: continue
                top = int(h[1:].argmax()) + 1; share = h[top] / h.sum(); name = A[top - 1][0]["Name"]
                if c + 1 == IND:
                    ids = {A[i - 1][0]["Name"]: int(h[i]) for i in np.nonzero(h)[0] if i}; note["india"] = ids; home = next(i + 1 for i, r in enumerate(A) if "India" in r[0]["Name"] and r[0]["Wikipedia"] in ("India", "Dominion of India", "Republic of India"))
                    keep = [i + 1 for i, r in enumerate(A) if re.search("Hyderabad|Portug|Estado Novo|French|Sikkim|Junagadh", r[0]["Name"])]; z = a[b]; z[m & ~np.isin(z, keep)] = home; a[b] = z
                elif share >= .8 or m.sum() < 12: z = a[b]; z[m] = top; a[b] = z; whole[C[c]["id"]] = name
                else: note.setdefault("split", {})[C[c]["id"]] = {(A[i - 1][0]["Name"] if i else "-"): round(h[i] / h.sum(), 2) for i in np.nonzero(h)[0] if h[i] / h.sum() > .04}
                z = a[b]
            note["whole"] = whole
        log[y] = dict(note, n=len(A), missing=[A[i][0]["Name"] for i in range(len(A)) if not (a == i + 1).any()])
        np.savez_compressed(work / f"id_{y}.npz", a=a); Image.fromarray(a[ni, nj]).save(work / f"id_{y}.webp", lossless=True, quality=90, method=5)
    json.dump(log, open(work / f"log_{k}.json", "w"))

if job == "squeeze": # smallest file for every picture, slow, so in parts
    k, n = int(sys.argv[4]), int(sys.argv[5]); N = np.load(work / "near.npz")
    for y in json.load(open(work / "years.json"))[k::n]:
        f = work / f"best_{y}.webp"; raw = work / f"id_{y}.npz"
        if f.exists() and f.stat().st_mtime > raw.stat().st_mtime: continue
        im = Image.fromarray(np.load(raw)["a"][N["i"], N["j"]]); im.save(f, lossless=True, quality=100, method=6)
        assert (np.array(Image.open(f).convert("L")) == np.array(im)).all(), y

if job == "pack":
    ALL = [r for r in pickle.load(open(work / "rows.pkl", "rb"))]; R = [r for r in ALL if r[0]["Type"] == "POLITY" and not r[0]["Components"]]; G = [r for r in ALL if r[0]["Type"] == "POLITY" and r[0]["Components"]]; REL = [r[0] for r in ALL if r[0]["Type"] == "RELATION"]
    years = json.load(open(work / "years.json")); log = {}
    for f in sorted(work.glob("log_*.json"), key=lambda f: f.stat().st_mtime): log.update({int(a): b for a, b in json.load(open(f)).items()})
    # --- who touches whom, and who follows whom on the same ground
    touch, dur, heir, kin = collections.Counter(), collections.Counter(), {}, collections.defaultdict(collections.Counter); names = lambda y: [r[0]["Name"] for r in R if r[0]["FromYear"] <= y <= r[0]["ToYear"]]
    prev = None
    for y in years:
        a = np.load(work / f"id_{y}.npz")["a"][::2, ::2]; L = ["-"] + names(y); size = np.bincount(a.ravel(), minlength=256); long = 1
        for A, B in ((a[:, :-1], a[:, 1:]), (a[:-1], a[1:]), (a[:, :-3], a[:, 3:]), (a[:-3], a[3:])):
            m = (A != B) & (A > 0) & (B > 0); u, c = np.unique(A[m].astype("i4") * 256 + B[m], return_counts=True)
            for k, v in zip(u, c): touch[tuple(sorted((L[k // 256], L[k % 256])))] += int(v)
        if prev:
            pa, pl, ps = prev; new, gone = {n for n in L if n not in pl}, {n for n in pl if n not in L}; m = (a > 0) & (pa > 0); u, c = np.unique(pa[m].astype("i4") * 256 + a[m], return_counts=True)
            for k, v in sorted(zip(u, c), key=lambda t: -t[1]):
                o, n = pl[k // 256], L[k % 256]
                if n in new and o in gone and v > .55 * ps[k // 256] and v > .5 * size[k % 256] and n not in heir and o not in heir.values(): heir[n] = o
        prev = (a, L, size)
    root = {}; find = lambda n: n if root.get(n, n) == n else find(root[n])
    for n, o in heir.items():
        if find(n) != find(o): root[find(n)] = find(o)
    inside = collections.defaultdict(collections.Counter)
    for p, *_ in R + G: inside[p["Name"]][clean(p["MemberOf"])] += p["ToYear"] - p["FromYear"] + 1
    home = {n: c.most_common(1)[0][0] for n, c in inside.items()} # the larger whole a state belonged to for most of its time ("" = none)
    everyone = sorted(inside); grp = {}
    for n in everyone:
        h = home[n]; seen = {n}
        while h and h not in seen: seen.add(h); nx = home.get(f"({h})", "") or ("" if h == clean(n) else home.get(h, "")); h2 = nx if nx and nx != h else ""; grp[n] = h; h = h2
        grp[n] = grp.get(n) or clean(n)
    key = lambda n: find(grp[n]) if grp[n] in inside else (find("(" + grp[n] + ")") if "(" + grp[n] + ")" in inside else grp[n])
    # one colour family per state; states inside a larger whole share its colour in lighter and darker shades
    W2 = collections.defaultdict(collections.Counter); mass = collections.Counter()
    for (a, b), v in touch.items():
        if a == "-" or b == "-": continue
        ka, kb = clean(key(a)), clean(key(b)); mass[ka] += v; mass[kb] += v
        if ka != kb: W2[ka][kb] += v; W2[kb][ka] += v
    INK = [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in "c8553d e0a03a 3f8f6b 3d78b8 8a5bb0 c94f7c 4fa8a0 a8b545 6f7fd0 d9774a b98a5e 5fae5a b04a5a 4c93cf d6bb55 9d6fc4 2f9a8c cf6fa0".split()]
    def lab(c):
        r, g, b = [(x / 255 / 12.92 if x / 255 <= .04045 else ((x / 255 + .055) / 1.055) ** 2.4) for x in c]; l, m, s = .4122 * r + .5363 * g + .0515 * b, .2119 * r + .6807 * g + .1074 * b, .0883 * r + .2817 * g + .6300 * b; l, m, s = [x ** (1 / 3) for x in (l, m, s)]
        return np.array([.2105 * l + .7936 * m - .0041 * s, 1.978 * l - 2.4286 * m + .4506 * s, .0259 * l + .7828 * m - .8087 * s])
    LAB = [lab(c) for c in INK]; near = np.array([[math.exp(-(np.linalg.norm(a - b) / .055) ** 2) for b in LAB] for a in LAB])
    SEED = {"Roman Empire": 0, "Mongol Empire": 1, "British Empire": 12, "Mughal Empire": 2, "Ottoman Empire": 6, "Spanish Empire": 14, "Kingdom of France": 3, "Achaemenid Empire": 4, "Russian Empire": 8, "Maurya Empire": 9}
    ink = {}; order = sorted(set(mass) | {clean(key(n)) for n in everyone}, key=lambda k: -mass[k]); used = collections.Counter()
    for s, i in SEED.items():
        k = next((clean(key(n)) for n in (f"({s})", s) if n in inside), None)
        if k and k not in ink: ink[k] = i
    def best(k): t = sum(W2[k].values()) or 1; c = sum((v / t) * near[ink[o]] for o, v in W2[k].items() if o in ink) + np.array([used[i] for i in range(len(INK))]) * .0004; return int(np.argmin(c))
    for k in order:
        if k not in ink: ink[k] = best(k)
        used[ink[k]] += 1
    fixed = {clean(key(n)) for s in SEED for n in (f"({s})", s) if n in inside}
    for _ in range(6):
        for k in order:
            if k not in fixed: used[ink[k]] -= 1; ink[k] = best(k); used[ink[k]] += 1
    clash = sorted(((v, a, b) for a in W2 for b, v in W2[a].items() if a < b and near[ink[a]][ink[b]] > .35), reverse=True); print(len(order), "colour groups; neighbours that look alike:", len(clash), clash[:12])
    # --- table of states
    state = {}; S = []
    def sid(p):
        k = (p["Name"], p["Wikipedia"], clean(p["MemberOf"]))
        if k not in state: state[k] = len(S); kids = sorted({n for n in everyone if clean(key(n)) == clean(key(p["Name"]))}); S.append([clean(p["Name"]), p["Wikipedia"] if p["Wikipedia"] != clean(p["Name"]) else 0, clean(p["MemberOf"]) or 0, ink[clean(key(p["Name"]))], (sum(map(ord, p["Name"])) % 5 - 2) if p["MemberOf"] else 0])
        return state[k]
    # from 1947 on: the short name of today, when a state covers just about the ground of one country of today
    C = json.load(open(D / "site/data/countries.json")); where = np.array(Image.open(D / "site/img/where.png")); full = np.bincount(where.ravel(), minlength=256); short = {}
    for y in years:
        if y < 1947: continue
        a = np.load(work / f"id_{y}.npz")["a"]; L = [r for r in R if r[0]["FromYear"] <= y <= r[0]["ToYear"]]; tot = np.bincount(a.ravel(), minlength=256); u, c = np.unique(a.astype("i4") * 256 + where, return_counts=True)
        for k, v in zip(u, c):
            i, w = k // 256, k % 256
            if i and w and v > .85 * tot[i] and v > .8 * full[w] and w - 1 < len(C): short.setdefault(L[i - 1][0]["Name"], collections.Counter())[C[w - 1]["name"]] += 1
    short = {n: c.most_common(1)[0][0] for n, c in short.items()}; json.dump(short, open(work / "short.json", "w"), indent=0, ensure_ascii=False)
    rows = [[sid(p), p["FromYear"], p["ToYear"], *l, round(p["Area"] / 1e3) or 1] for p, _, l in R]
    # wholes that lie together in one piece (Holy Roman Empire, not the British Empire) get a name of their own
    wholes = [[sid(p), p["FromYear"], p["ToYear"], *l, round(p["Area"] / 1e3) or 1, 1 if max(q.area for q in parts(g)) > .6 * g.area and sum(1 for r in R if r[0]["MemberOf"] == p["Name"] and r[0]["FromYear"] <= p["FromYear"] <= r[0]["ToYear"]) > 2 else 0] for p, g, l in G]
    rel = []
    for p in REL:
        t = clean(p["Name"]); m = re.match(r"(.+?) ((?:nominally )?subject to .+)$", t)
        if m: rel.append([m[1], p["FromYear"], p["ToYear"], m[2][0].upper() + m[2][1:]]); continue
        m = re.match(r"Alliance between (.+) and (.+)$", t) or re.match(r"Personal union of (.+) with (.+)$", t); w = "Allied with " if t.startswith("All") else "Same ruler as "
        if m: rel += [[m[1], p["FromYear"], p["ToYear"], w + m[2]], [m[2], p["FromYear"], p["ToYear"], w + m[1]]]
        else: print("relation not understood", t)
    # true dates where Wikidata agrees with the map: the maps jump from year to year, a real date lies inside the jump
    fix = json.load(open(work / "dates.json")) if (work / "dates.json").exists() else {}
    OUT.mkdir(parents=True, exist_ok=True); [f.unlink() for f in OUT.glob("*.webp") if f.stem != "land"]; size = 0
    for y in years: b = (work / f"best_{y}.webp"); b = b if b.exists() else work / f"id_{y}.webp"; (OUT / f"{y}.webp").write_bytes(b.read_bytes()); size += b.stat().st_size
    json.dump({"years": years, "inks": INK, "states": S, "rows": rows, "wholes": wholes, "relations": rel, "short": short, "dates": fix}, open(OUT / "index.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print(len(S), "states", len(rows), "rows", len(years), "pictures", size // 1024, "KB; index", (OUT / "index.json").stat().st_size // 1024, "KB; most at once", max(sum(1 for r in rows if r[1] <= y <= r[2]) for y in years))

if job == "land": # where land is, with soft edges, to cut the states off at the real coast
    import pyarrow.parquet as pq
    big = Image.new("L", (W * 4, H * 4)); d = ImageDraw.Draw(big)
    for r in pq.read_table(D / "dl/ne/ne_10m_admin_0_countries_ind.parquet", columns=["geometry"]).to_pylist():
        if not r["geometry"]: continue
        for q in parts(shapely.from_wkb(r["geometry"])):
            d.polygon([((x + 180) / 360 * W * 4, (90 - y) / 180 * H * 4) for x, y in q.exterior.coords], fill=255)
            for h in q.interiors: d.polygon([((x + 180) / 360 * W * 4, (90 - y) / 180 * H * 4) for x, y in h.coords], fill=0)
    OUT.mkdir(parents=True, exist_ok=True); big.resize((W, H), Image.BOX).save(OUT / "land.webp", quality=72, method=6); print("land", (OUT / "land.webp").stat().st_size // 1024, "KB")
