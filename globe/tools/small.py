"""Real stars, daily ship counts, fonts, library files."""
import collections, datetime as dt, json, pathlib, shutil
D = pathlib.Path(__file__).parent.parent; dl = D / "dl"; O = D / "site/data"; pk = dl / "pk"
s = [[round(f["geometry"]["coordinates"][0], 2), round(f["geometry"]["coordinates"][1], 2), f["properties"]["mag"], round(float(f["properties"]["bv"] or .6), 2)] for f in json.load(open(pk / "d3-celestial/package/data/stars.6.json"))["features"]]
# the Milky Way: five nested outlines, painted on top of each other and softened, as one faint picture of the sky
from PIL import Image, ImageDraw, ImageFilter
W = 2048; sky = Image.new("F", (W, W // 2), 0)
for n, f in enumerate(json.load(open(pk / "d3-celestial/package/data/mw.json"))["features"]):
    m = Image.new("L", (W, W // 2), 0); d = ImageDraw.Draw(m); near = lambda r: any(abs(a[0] - b[0]) > 180 for a, b in zip(r, r[1:]))
    for poly in f["geometry"]["coordinates"]:
        for k, ring in enumerate(poly):
            if near(ring): ring = [[x + 360 if x < 0 else x, y] for x, y in ring]
            for off in (-360, 0, 360):
                q = [((x + off + 180) / 360 * W, (90 - y) / 180 * W / 2) for x, y in ring]
                if len(q) > 2 and max(x for x, _ in q) > 0 and min(x for x, _ in q) < W: d.polygon(q, fill=0 if k else 255)
    import numpy as np; v = np.asarray(m.filter(ImageFilter.GaussianBlur(9 - n)), np.float32) / 255; sky = (np.asarray(sky) + v * (.10, .14, .20, .26, .30)[n])
rng = np.random.default_rng(1); fine = np.asarray(Image.fromarray((rng.random((256, 512)) * 255).astype("uint8")).resize((W, W // 2), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
Image.fromarray((np.clip(sky * (.75 + .5 * fine), 0, 1) * 255).astype("uint8")).save(D / "site/img/milky.webp", quality=80); json.dump(s, open(O / "stars.json", "w"), separators=(",", ":"))
json.dump([[p["portname"].split(" (")[0], p["ISO3"], round(p["lat"], 3), round(p["lon"], 3), p["vessel_count_total"]] for p in sorted(json.load(open(dl / "pw_ports.json")), key=lambda p: -p["vessel_count_total"])], open(O / "ports.json", "w"), ensure_ascii=False, separators=(",", ":"))
day0 = dt.date(2019, 1, 1); h = collections.defaultdict(dict)
for r in json.load(open(dl / "pw_daily.json")): h[r["portname"]][(dt.date.fromisoformat(r["date"]) - day0).days] = (r["n_total"], r["n_tanker"], r["n_container"])
n = max(max(v) for v in h.values()) + 1; out = {"start": "2019-01-01", "days": n, "routes": {}}
for k, v in h.items(): out["routes"][k] = {"all": [v.get(i, (None,))[0] for i in range(n)]}
json.dump(out, open(O / "counts.json", "w"), separators=(",", ":")); print(len(s), "stars;", n, "days", (O / "counts.json").stat().st_size)
F = D / "site/fonts"
for sub in ("latin", "latin-ext", "devanagari"):
    for w in (400, 500, 600): shutil.copy(pk / f"_fontsource_mukta/package/files/mukta-{sub}-{w}-normal.woff2", F)
shutil.copy(pk / "_fontsource_mukta/package/LICENSE", F / "LICENSE.txt"); V = D / "site/vendor"
for a, b in (("three/package/build/three.module.js", "three.module.js"), ("three/package/build/three.core.js", "three.core.js"), ("three/package/LICENSE", "three-LICENSE.txt"), ("tz-lookup/package/LICENSE", "tz-LICENSE.txt")): shutil.copy(pk / a, V / b)
(V / "tz.js").write_text("// tz-lookup 6.1.25, CC0-1.0, made into a module\nconst module = { exports: {} };\n" + (pk / "tz-lookup/package/tz.js").read_text() + "\nexport default module.exports;\n")
print(sum(f.stat().st_size for f in F.iterdir()) // 1024, "KB fonts", [f.name for f in V.iterdir()])
