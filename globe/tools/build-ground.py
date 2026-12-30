"""For each place: the height of buildings as seen from space (only where Google Open Buildings 2.5D has data) and a true colour picture, both on a plain metre grid.
    python3 -I tools/build-ground.py RAW_DIR [place ...]
Heights: Google Open Buildings 2.5D Temporal, 2023, CC BY 4.0. Colour: Copernicus Sentinel-2 L2A true colour.
Writes RAW_DIR/<place>.ground.npz : high (2 m a dot, metres, 0 = none) and rgb (5 m a dot). Row 0 is the north edge; the grid is centred on the place."""
import json, math, os, sys, time, urllib.request
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT="globe-build/1.0", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")
import numpy as np, rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = sys.argv[1]; PLACES = json.load(open(os.path.join(HERE, "build-places.json"))); PICK = sys.argv[2:]; R = 6371000
B = "https://storage.googleapis.com/open-buildings-temporal-data/"; os.makedirs(f"{RAW}/gob", exist_ok=True)

def ask(url, body=None):
    for n in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(url, body and json.dumps(body).encode(), {"User-Agent": "globe-build/1.0", "Content-Type": "application/json"}), timeout=60).read()
        except Exception as e: err = e; time.sleep(2 ** n)
    raise SystemExit(f"{url}: {err}")

def grid(p, m):
    """lat, lon of every dot of a flat metre grid that touches the ball at the place."""
    la, lo = (math.radians(v) for v in p["at"]); w = p["box"]; hx = max(lo - math.radians(w[0]), math.radians(w[2]) - lo) * R * math.cos(la); hy = max(la - math.radians(w[1]), math.radians(w[3]) - la) * R
    nx, ny = int(hx // m) + 1, int(hy // m) + 1; e = np.arange(-nx, nx + 1) * m / R; n = np.arange(ny, -ny - 1, -1) * m / R; e, n = np.meshgrid(e, n); u = np.sqrt(1 - e * e - n * n)
    return np.degrees(np.arcsin(n * math.cos(la) + u * math.sin(la))), np.degrees(lo + np.arctan2(e, u * math.cos(la) - n * math.sin(la)))

def pull(d, band, lat, lon, over):
    """Reads a file at the wanted places."""
    x, y = Transformer.from_crs(4326, d.crs, always_xy=True).transform(lon, lat); res = d.res[0] * over; L, Bo, Ri, To = max(x.min() - 20, d.bounds.left), max(y.min() - 20, d.bounds.bottom), min(x.max() + 20, d.bounds.right), min(y.max() + 20, d.bounds.top)
    if L >= Ri or Bo >= To: return None
    win = from_bounds(L, Bo, Ri, To, d.transform); h, w = int(win.height / over), int(win.width / over); a = d.read(band, window=win, out_shape=((h, w) if isinstance(band, int) else (len(band), h, w)))
    c = ((x - L) / (Ri - L) * w).astype(int); r = ((To - y) / (To - Bo) * h).astype(int); ok = (c >= 0) & (c < w) & (r >= 0) & (r < h); return a[..., np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)], ok

tiles = []
def sheets():
    """Which height files exist for the Indian and Singapore zones."""
    if tiles: return tiles
    for z in ("39_EPSG_32643", "39_EPSG_32644", "3b_EPSG_32643", "3b_EPSG_32644", "31_EPSG_32648"):
        f = f"{RAW}/gob/{z}.json"
        if not os.path.exists(f): open(f, "wb").write(ask(f"{B}v1/manifests/{z}_2023_06_30.json"))
        d = json.load(open(f))
        for t in d["tilesets"]:
            for s in t["sources"]: a = s["affineTransform"]; tiles.append((int(z[-5:]), a["translateX"], a["translateY"], a["scaleX"] * s["dimensions"]["width"], d["uriPrefix"].replace("gs://open-buildings-temporal-data/", B) + s["uris"][0]))
    return tiles

def heights(p):
    lat, lon = grid(p, 2); out = np.zeros(lat.shape, "float32"); got = False
    for epsg in (32643, 32644, 32648):
        if abs(p["at"][1] - ((epsg % 100) * 6 - 183)) > 3.6: continue
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon[::50, ::50], lat[::50, ::50])
        for e, X, Y, S, u in sheets():
            if e != epsg or X > x.max() or X + S < x.min() or Y < y.min() or Y - S > y.max(): continue
            with rasterio.open("/vsicurl/" + u) as d: g = pull(d, 2, lat, lon, 4)
            if g is None: continue
            a, ok = g; a = np.where(ok & (a > 0) & np.isfinite(a), a, 0); out = np.maximum(out, a); got = True
    return out if got else None

def colour(p):
    lat, lon = grid(p, 5); f = json.loads(ask("https://earth-search.aws.element84.com/v1/search", {"collections": ["sentinel-2-l2a"], "bbox": p["box"], "datetime": "2024-06-01T00:00:00Z/2026-12-28T00:00:00Z", "query": {"eo:cloud_cover": {"lt": p.get("clouds", 3)}}, "limit": 100}))["features"]
    w = p["box"]; best = []
    for x in f:
        b = x["bbox"]
        if x["properties"].get("s2:nodata_pixel_percentage", 0) < 5 and b[0] <= w[0] and b[2] >= w[2] and b[1] <= w[1] and b[3] >= w[3]: best.append((-x["properties"].get("view:sun_elevation", 40), x["properties"]["eo:cloud_cover"], x["assets"]["visual"]["href"], x["id"]))
    if p.get("look"): best = [x for x in best if p["look"].replace("-", "") in x[3]] or best
    for s, c, u, i in sorted(best)[:3]:
        with rasterio.open("/vsicurl/" + u) as d: g = pull(d, [1, 2, 3], lat, lon, 1)
        if g is not None and g[1].mean() > .98: return g[0].transpose(1, 2, 0).astype("uint8"), i
    return None, None

for k, p in PLACES.items():
    f = f"{RAW}/{k}.ground.npz"
    if (PICK and k not in PICK) or os.path.exists(f): continue
    h = heights(p); c, i = colour(p); np.savez_compressed(f, **{a: b for a, b in (("high", h), ("rgb", c)) if b is not None}); print(k, "heights", None if h is None else (h.shape, float(np.percentile(h[h > 0], 50)), float(h.max())), "picture", i, flush=True)
