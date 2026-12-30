"""Checks the close-up pictures and the day pictures: files, sizes, boxes, credits, black gaps, seams between layers, and known landmarks. python3 -I close-check.py [runways.csv airports.csv from OurAirports]"""
import sys, json, math, csv, pathlib
import numpy as np
from PIL import Image
SITE = pathlib.Path(__file__).resolve().parent.parent / "site"; bad, warn = [], []; my = lambda la: math.degrees(math.log(math.tan(math.pi / 4 + math.radians(la) / 2))); DATES = {}
P = json.loads((SITE / "data/close.json").read_text()); KEYS = {c["key"] for f in (SITE / "data/credits").glob("*.json") for c in json.loads(f.read_text())}; memo = {}
def pic(f):
    if f not in memo: memo[f] = np.asarray(Image.open(SITE / f).convert("RGB"), np.float32)
    return memo[f]
ok = lambda c, t: c or bad.append(t)
ids = [p["id"] for p in P]; ok(len(ids) == len(set(ids)), "an id is used twice"); used = set()
for p in P:
    n = p["id"]; ok(all(k in p for k in ("name", "lat", "lon", "kind", "when", "date", "layers", "about")), f"{n}: a field is missing"); ok("\u2014" not in json.dumps(p, ensure_ascii=False) and "\u2013" not in json.dumps(p, ensure_ascii=False), f"{n}: long dash"); ok(p["when"] is None or p["when"][0] <= p["when"][1], f"{n}: when"); last = 1e9
    for i, l in enumerate(p["layers"]):
        f = SITE / l["f"]; t = f"{n} layer {i + 1}"
        if not f.exists(): bad.append(f"{t}: no file {l['f']}"); continue
        used.add(l["f"]); a = pic(l["f"]); h, w = a.shape[:2]; W, S, E, N = l["box"]; ok(w <= 2048 and h <= 2048, f"{t}: {w} x {h}"); ok(-180 <= W < E <= 180 and -85 < S < N < 85, f"{t}: box"); ok(abs((E - W) / (my(N) - my(S)) / (w / h) - 1) < .01, f"{t}: shape of picture and box differ"); ok(l["by"] in KEYS, f"{t}: no credit {l['by']}"); ok(l["m"] <= last, f"{t}: not sharper than the one before"); last = l["m"]; ok(i > 0 or (W < p["lon"] < E and S < p["lat"] < N), f"{t}: the place is outside"); ok(bool(l["date"]), f"{t}: no date")
        g = float((a.max(2) < 3).mean()); (g > .004) and warn.append(f"{t}: {g:.1%} black"); g = float((a.min(2) > 252).mean()); (g > .02) and warn.append(f"{t}: {g:.1%} burnt white")
    hs = [l for l in p["layers"] if l.get("h")]
    for l in hs[:1]:
        f = SITE / "close" / p["id"] / "h.png"
        if not f.exists(): f = SITE / pathlib.Path(l["f"]).parent / "h.png"
        if not f.exists(): bad.append(f"{n}: no h.png"); continue
        used.add(str(f.relative_to(SITE))); im = Image.open(f); ok(im.size == (256, 256), f"{n}: h.png size"); q = np.asarray(im.convert("RGB"), np.float64); q = q[..., 0] * 256 + q[..., 1] + q[..., 2] / 256 - 32768; ok(-500 < q.min() and q.max() < 8900, f"{n}: heights {q.min()} {q.max()}")
fs = [f for f in (SITE / "close").rglob("*") if f.is_file()]; mb = sum(f.stat().st_size for f in fs) / 1e6; ok(mb <= 75, f"{mb:.1f} MB"); ok(len(fs) <= 260, f"{len(fs)} files"); [bad.append(f"not used: {f.relative_to(SITE)}") for f in fs if str(f.relative_to(SITE)) not in used]

# seams: the sharp layer, made as coarse as the wide one, has to lie on it. The shift that fits best is measured by phase correlation.
def cut(a, b, c, n): h, w = a.shape[:2]; X = lambda x: (x - b[0]) / (b[2] - b[0]) * w; Y = lambda y: (my(b[3]) - my(y)) / (my(b[3]) - my(b[1])) * h; q = (X(c[0]), Y(c[3]), X(c[2]), Y(c[1])); return np.asarray(Image.fromarray(a.astype(np.uint8)).convert("L").resize((n, n), Image.LANCZOS, box=q), np.float32)
def edge(a): g = np.hypot(*np.gradient(a)); g = np.minimum(g, np.percentile(g, 97)); w = np.hanning(len(a)); return (g - g.mean()) * w[:, None] * w
shifts = []
for p in P:
    L = [l for l in p["layers"] if (SITE / l["f"]).exists()]
    for a, b in zip(L, L[1:]):
        A, B = a["box"], b["box"]
        if not (A[0] <= B[0] + 1e-4 and A[2] >= B[2] - 1e-4 and A[1] <= B[1] + 1e-4 and A[3] >= B[3] - 1e-4): warn.append(f"{p['id']}: {b['f']} reaches past {a['f']}"); continue
        k = math.cos(math.radians(p["lat"])); wide = (B[2] - B[0]) * 111320 * k; dot = max((A[2] - A[0]) * 111320 * k / pic(a["f"]).shape[1], a["m"] if a["by"] == "sentinel" else 0); n = int(min(1024, wide / dot * 2))
        if n < 48: continue
        u, v = edge(cut(pic(a["f"]), A, B, n)), edge(cut(pic(b["f"]), B, B, n)); F = np.fft.fft2(u) * np.conj(np.fft.fft2(v)); c = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-3 * np.abs(F).max())).real); r = min(n // 2, 24); mid = c[n // 2 - r:n // 2 + r, n // 2 - r:n // 2 + r]; y, x = np.unravel_index(mid.argmax(), mid.shape); y, x = y - r, x - r; s = float((mid.max() - mid.mean()) / mid.std()); m = wide / n; shifts.append((p["id"], b["f"], round(x * m, 1), round(-y * m, 1), round(m, 1), round(s, 1)))
        if s > 7 and math.hypot(x, y) > 3: warn.append(f"{p['id']}: {b['f']} lies {x * m:.0f} m east, {-y * m:.0f} m north of the wider picture (one dot there {m * 2:.0f} m)")
sure = [s for s in shifts if s[5] > 7]; print(f"seams: {len(shifts)} pairs, {len(sure)} measured surely, largest shift {max((math.hypot(s[2], s[3]) for s in sure), default=0):.0f} m, middle {np.median([math.hypot(s[2], s[3]) for s in sure]) if sure else 0:.1f} m")

# landmarks: a small patch must have the colour it has in life
def patch(id, lat, lon, r, layer=None):
    p = next((p for p in P if p["id"] == id), None)
    if not p: return None
    l = [l for l in p["layers"] if l["box"][0] < lon < l["box"][2] and l["box"][1] < lat < l["box"][3]][-1 if layer is None else layer]; a = pic(l["f"]); h, w = a.shape[:2]; b = l["box"]; d = (b[2] - b[0]) * 111320 * math.cos(math.radians(lat)) / w; x = (lon - b[0]) / (b[2] - b[0]) * w; y = (my(b[3]) - my(lat)) / (my(b[3]) - my(b[1])) * h; k = max(1, r / d); return a[int(max(0, y - k)):int(y + k) + 1, int(max(0, x - k)):int(x + k) + 1].reshape(-1, 3).mean(0)
green = lambda c, *_: c[1] > c[0] * 1.03 and c[1] > c[2] * 1.03
MARKS = [("wankhede", 18.9389, 72.8258, 30, "grass", green), ("dypatil", 19.0418, 73.0266, 25, "grass", green), ("ahmedabad", 23.0918, 72.5975, 30, "grass", green), ("eden", 22.5646, 88.3433, 30, "grass", green), ("maracana", -22.9122, -43.2302, 25, "grass", green), ("rose-bowl", 34.1613, -118.1676, 25, "grass", green), ("metlife", 40.8135, -74.0745, 20, "grass", green), ("stade-de-france", 48.9245, 2.3602, 20, "grass", green), ("bernabeu", 40.4531, -3.6883, 20, "grass", green), ("wembley", 51.5560, -0.2796, 25, "grass", green), ("johan-cruijff", 52.3143, 4.9419, 15, "grass", green), ("tokyo-stadium", 35.6779, 139.7145, 25, "grass", green),
    ("loud-park", 19.0605, 73.0755, 25, "blue floor", lambda c: c[2] > c[0] * 1.2), ("loud-park", 19.0618, 73.0732, 20, "pink floor", lambda c: c[0] > c[1] * 1.15 and c[2] > c[1]), ("loud-park-2025", 19.0605, 73.0755, 25, "blue floor", lambda c: c[2] > c[0] * 1.2), ("loud-park-before", 19.0605, 73.0755, 25, "bare ground", lambda c: c[0] > c[2] * 1.15), ("palm", 25.1210, 55.1310, 30, "land", lambda c: c[0] > c[2]), ("liberty", 40.6892, -74.0480, 30, "water", lambda c: c.mean() < 125)]
for id, la, lo, r, what, f in MARKS:
    c = patch(id, la, lo, r)
    if c is not None: (print if f(c) else warn.append)(f"landmark {id}: {what} at {la}, {lo} {'found' if f(c) else 'NOT found'}, colour {c.round().astype(int).tolist()}")

# runways: a dark or bright band of even colour has to run between the two ends that OurAirports gives
if len(sys.argv) > 2:
    A = {r["iata_code"]: r["ident"] for r in csv.DictReader(open(sys.argv[2], encoding="utf8")) if r["iata_code"]}; R = {}
    for r in csv.DictReader(open(sys.argv[1], encoding="utf8")): R.setdefault(r["airport_ident"], []).append(r)
    off = []
    for p in P:
        if p["kind"] != "airport": continue
        for r in R.get(A.get(p["id"].upper()), []):
            try: a, b, c, d = (float(r[k]) for k in ("le_latitude_deg", "le_longitude_deg", "he_latitude_deg", "he_longitude_deg"))
            except ValueError: continue
            if float(r["length_ft"] or 0) < 6000: continue
            L = [l for l in p["layers"] if all(l["box"][0] < x < l["box"][2] and l["box"][1] < y < l["box"][3] for y, x in ((a, b), (c, d)))]
            if not L: warn.append(f"{p['id']} runway {r['le_ident']}: not inside one picture"); continue
            l = L[-1]; im = pic(l["f"]).mean(2); h, w = im.shape; B = l["box"]; X = lambda x: (x - B[0]) / (B[2] - B[0]) * w; Y = lambda y: (my(B[3]) - my(y)) / (my(B[3]) - my(B[1])) * h; x0, y0, x1, y1 = X(b), Y(a), X(d), Y(c); D = (B[2] - B[0]) * 111320 * math.cos(math.radians(a)) / w; T = np.linspace(.12, .88, 400); n = math.hypot(x1 - x0, y1 - y0); nx, ny = -(y1 - y0) / n / D, (x1 - x0) / n / D; O = np.arange(-160, 161, 4.0)
            q = np.stack([im[np.clip((y0 + (y1 - y0) * T + ny * o).round().astype(int), 0, h - 1), np.clip((x0 + (x1 - x0) * T + nx * o).round().astype(int), 0, w - 1)] for o in O]); mean = np.median(q, 1); rough = np.median(np.abs(q - mean[:, None]), 1); best = None
            for i, o in enumerate(O):
                if abs(o) > 100: continue
                i0 = np.abs(O - o) <= 18; i1 = (np.abs(O - o) >= 34) & (np.abs(O - o) <= 60); s = abs(mean[i0].mean() - mean[i1].mean()) - 1.2 * rough[i0].mean() - np.ptp(mean[i0]) * .3
                if best is None or s > best[0]: best = (s, o)
            off.append(abs(best[1])); print(f"runway {p['id']} {r['le_ident']}/{r['he_ident']}: middle line {best[1]:+.0f} m from OurAirports")
            if abs(best[1]) > 45: warn.append(f"{p['id']} runway {r['le_ident']}: {best[1]:+.0f} m beside the line of OurAirports")
    if off: print(f"runways: {len(off)}, middle distance {np.median(off):.0f} m, {sum(o <= 25 for o in off)} within 25 m")

J = SITE / "data/days.json"
if J.exists():
    for x in json.loads(J.read_text()): f = SITE / x["f"]; ok(f.exists() and Image.open(f).size == (2048, 1024) and f.stat().st_size < 360000, f"day {x['day']}: file"); ok(x["by"] in KEYS, f"day {x['day']}: credit")
    print(len(json.loads(J.read_text())), "days", round(sum(f.stat().st_size for f in (SITE / "img/days").glob("*")) / 1e6, 1), "MB")
print(f"{len(P)} places, {len(fs)} files, {mb:.1f} MB"); [print("look at:", w) for w in warn]; [print("WRONG:", b) for b in bad]; sys.exit(bool(bad))
