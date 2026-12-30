"""Where the close-up pictures come from. Every reader gives back (picture 0..1 as H x W x 3, mask H x W) for one Web Mercator box."""
import os, io, re, json, math, time, hashlib, pathlib, threading, urllib.request, urllib.parse, concurrent.futures as cf
import numpy as np
from scipy import ndimage
from PIL import Image
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT="globe-build/1.0", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3", GDAL_HTTP_TIMEOUT="60", VSI_CACHE="TRUE", GDAL_CACHEMAX="400", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", AWS_NO_SIGN_REQUEST="YES")
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.warp import transform, transform_bounds, reproject
from rasterio.transform import from_bounds
Image.MAX_IMAGE_PIXELS = None
UA = {"User-Agent": "globe-build/1.0"}; R = 6378137.0; HALF = math.pi * R
RAW = pathlib.Path(os.environ.get("CLOSE_RAW", "/tmp/claude-0/s/847656624559/scratchpad/swarm/pictures/raw")); RAW.mkdir(parents=True, exist_ok=True)

mx = lambda lon: math.radians(lon) * R
my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
lon_ = lambda x: math.degrees(x / R)
lat_ = lambda y: math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)
def box(lat, lon, km, hkm=None):
    """km on the ground, wide and high -> Mercator box [W,S,E,N] in map metres"""
    k = 1000 / math.cos(math.radians(lat)); w, h = km * k / 2, (hkm or km) * k / 2; return [mx(lon) - w, my(lat) - h, mx(lon) + w, my(lat) + h]
deg = lambda b: [round(lon_(b[0]), 6), round(lat_(b[1]), 6), round(lon_(b[2]), 6), round(lat_(b[3]), 6)]

def get(url, data=None, head=None, tries=6, timeout=60, ok404=False):
    f = RAW / "http" / hashlib.sha1((url + (data or b"").decode("latin1")).encode()).hexdigest(); f.parent.mkdir(exist_ok=True)
    if f.exists(): return f.read_bytes() or None
    for k in range(tries):
        try: b = urllib.request.urlopen(urllib.request.Request(url, data, {**UA, **(head or {})}), timeout=timeout).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (404, 204) and ok404: b = b""; break
            err = e; time.sleep(2 * (k + 1))
        except Exception as e: err = e; time.sleep(2 * (k + 1))
    else: raise RuntimeError(f"{url[:200]} {err}")
    t = f.with_suffix(f".{threading.get_ident()}"); t.write_bytes(b); t.rename(f); return b or None

# ---- Sentinel-2, 10 m -------------------------------------------------------------------------------------------
def scenes(b, a, z, cloud=100, col="sentinel-2-l2a"):
    w, s, e, n = deg(b); d = {"collections": [col], "bbox": [w, s, e, n], "datetime": f"{a}T00:00:00Z/{z}T23:59:59Z", "limit": 250, "query": {"eo:cloud_cover": {"lte": cloud}}}
    return json.loads(get("https://earth-search.aws.element84.com/v1/search", json.dumps(d).encode(), {"content-type": "application/json"}))["features"]
def warp(url, b, W, H, bands, how=Resampling.cubic):
    with rasterio.open("/vsicurl/" + url) as d, WarpedVRT(d, crs="EPSG:3857", transform=from_bounds(*b, W, H), width=W, height=H, resampling=how, nodata=d.nodata if d.nodata is not None else 0) as v: return v.read(bands)
def sentinel(b, W, H, date, only=None, col="sentinel-2-l2a"):
    """surface reflectance of red, green, blue on one day; neighbouring squares of the same pass are put together"""
    res = (b[2] - b[0]) / W * math.cos(math.radians(lat_((b[1] + b[3]) / 2))); how = Resampling.cubic if res < 11 else Resampling.average
    fs = [f for f in scenes(b, date, date, col=col) if not only or any(o in f["id"] for o in only)]; fs.sort(key=lambda f: f["properties"].get("s2:nodata_pixel_percentage", 0)); seen = set(); out = np.zeros((3, H, W), np.float32); m = np.zeros((H, W), bool)
    def one(f): return f, [warp(f["assets"][k]["href"], b, W, H, 1, how) for k in ("red", "green", "blue")]
    todo = []
    for f in fs:
        g = f["properties"]["grid:code"] + f["properties"]["datetime"][:16]
        if (g, f["properties"].get("s2:nodata_pixel_percentage")) in seen: continue
        seen.add((g, f["properties"].get("s2:nodata_pixel_percentage"))); todo.append(f)
    with cf.ThreadPoolExecutor(3) as p: got = [(f, np.stack(a).astype(np.float32)) for f, a in p.map(one, todo)]
    c = lambda a: (a[:, H // 4: -H // 4, W // 4: -W // 4] > 0).all(0).sum(); got.sort(key=lambda q: -c(q[1])); used = []
    for f, a in got:
        ok = (a > 0).all(0)
        if not (ok & ~m).any(): continue
        if not f["properties"].get("earthsearch:boa_offset_applied") and float(f["properties"].get("s2:processing_baseline", "0") or 0) >= 4: a = a - 1000
        a /= 10000; both = ok & m; used.append(f["id"])
        if both.sum() > 3000:   # two squares are corrected for haze separately: bring the second to the first where they overlap, then blend
            for i in range(3): p, q = a[i][both], out[i][both]; g = np.clip(q.std() / max(p.std(), 1e-4), .7, 1.4); a[i] = (a[i] - p.mean()) * g + q.mean()
            t = np.clip(ndimage.distance_transform_edt(m) / 60, 0, 1); out = np.where(both, out * t + a * (1 - t), out)
        out = np.where(ok & ~m, a, out); m = m | ok
    return out.transpose(1, 2, 0), m, used
def tone(a, m=None, expo=1.12, sat=1.14, haze=.62, gamma=1.8, bal=(.98, 1.01, 1.035)):
    """reflectance -> screen: takes most of the haze away, lifts the middle, rolls bright roofs, sand and snow off softly instead of cutting them"""
    v = a[m] if m is not None and m.any() else a.reshape(-1, 3); dark = np.clip(np.percentile(v[::7], .4, axis=0) * haze, 0, .03).astype(np.float32)
    x = np.clip(a - dark, 0, None) * np.array(bal, np.float32) / .36 * expo; x = np.clip(x, 0, None) ** (1 / gamma); k = .62; x = np.where(x > k, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k) * .92)), x)
    g = x @ np.array([.3, .59, .11], np.float32); return np.clip(g[..., None] + (x - g[..., None]) * sat, 0, 1).astype(np.float32)

def clear(b, a, z, cloud=40, top=6, px=96, months=None, exact=False):
    """days on which this very box is free of cloud, best first: [share of cloud, share without data, day, haze]"""
    days = {}
    for f in scenes(b, a, z, cloud): days.setdefault(f["properties"]["datetime"][:10], []).append(f)
    def one(day):
        c = np.zeros((px, px), np.uint8)
        for f in days[day]:
            try: s = warp(f["assets"]["scl"]["href"], b, px, px, 1, Resampling.nearest)
            except Exception: continue
            c = np.where(c == 0, s, c)
        return [round(float(np.isin(c, (3, 8, 9, 10)).mean()), 4), round(float((c == 0).mean()), 4), day]
    ds = [d for d in days if not months or int(d[5:7]) in months]
    with cf.ThreadPoolExecutor(6) as p: r = [x for x in p.map(one, ds) if x[1] < .02]
    r.sort(key=lambda x: (round(x[0], 3), -int(x[2].replace("-", "")))); return r[:top]

# ---- ready-made square pictures in Web Mercator -------------------------------------------------------------------
def geopf(layer, style="normal", fmt="jpeg", zmax=19): return dict(u="https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=" + layer + "&STYLE=" + style + "&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/" + fmt, z=zmax)
TILES = {
    "ign": geopf("ORTHOIMAGERY.ORTHOPHOTOS"), "ign1950": geopf("ORTHOIMAGERY.ORTHOPHOTOS.1950-1965", "BDORTHOHISTORIQUE", "png", 18),
    "gsi": dict(u="https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", z=18), "gsi1945": dict(u="https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png", z=17),
    "gsi1960": dict(u="https://cyberjapandata.gsi.go.jp/xyz/ort_old10/{z}/{x}/{y}.png", z=17), "pnoa": dict(u="https://tms-pnoa-ma.idee.es/1.0.0/pnoa-ma/{z}/{x}/{ty}.jpeg", z=19) }
def fit(im, m, src, b, W, H):
    """bring a picture with box src to box b, W x H, with a clean downscale"""
    k = lambda x, y: ((x - src[0]) / (src[2] - src[0]) * im.shape[1], (src[3] - y) / (src[3] - src[1]) * im.shape[0]); x0, y0 = k(b[0], b[3]); x1, y1 = k(b[2], b[1]); q = (x0, y0, x1, y1)
    f = lambda a: np.asarray(Image.fromarray(a).resize((W, H), Image.LANCZOS, box=q))
    a = f((im * 1).astype(np.uint8)); mm = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR, box=q)) > 250; return a.astype(np.float32) / 255, mm
def tiles(name, b, W, H, z=None):
    t = TILES[name]; res = (b[2] - b[0]) / W; z = min(t["z"], z or math.ceil(math.log2(2 * HALF / 256 / res) - .15)); s = 2 * HALF / 2 ** z
    x0, x1, y0, y1 = int((b[0] + HALF) // s), int((b[2] + HALF) // s), int((HALF - b[3]) // s), int((HALF - b[1]) // s); N = 2 ** z
    im = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), np.uint8); m = np.zeros(im.shape[:2], bool)
    def one(q):
        x, y = q; d = get(t["u"].format(z=z, x=x, y=y, ty=N - 1 - y), ok404=True)
        if not d and z > 10:   # a hole in the finer pictures: take the coarser one
            d = get(t["u"].format(z=z - 1, x=x // 2, y=y // 2, ty=N // 2 - 1 - y // 2), ok404=True)
            if d: X, Y = x % 2 * 128, y % 2 * 128; return q, np.asarray(Image.open(io.BytesIO(d)).convert("RGBA").resize((256, 256), Image.BICUBIC, box=(X, Y, X + 128, Y + 128)))
        if not d: return q, None
        try: return q, np.asarray(Image.open(io.BytesIO(d)).convert("RGBA").resize((256, 256)))
        except Exception: return q, None
    with cf.ThreadPoolExecutor(6) as p:
        for (x, y), a in p.map(one, [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]):
            if a is not None: sl = np.s_[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256]; im[sl] = a[..., :3]; m[sl] = a[..., 3] > 128
    return *fit(im, m, [x0 * s - HALF, HALF - (y1 + 1) * s, (x1 + 1) * s - HALF, HALF - y0 * s], b, W, H), f"zoom {z}, {(x1 - x0 + 1) * (y1 - y0 + 1)} squares"
def wms(url, b, W, H, step=1024, par=3, timeout=90):
    """a map server that draws any box: asked in pieces"""
    im = np.zeros((H, W, 3), np.uint8); q = [(x, y) for y in range(0, H, step) for x in range(0, W, step)]
    def one(p):
        x, y = p; w, h = min(step, W - x), min(step, H - y); r = (b[2] - b[0]) / W, (b[3] - b[1]) / H
        bb = (b[0] + x * r[0], b[3] - (y + h) * r[1], b[0] + (x + w) * r[0], b[3] - y * r[1]); return p, np.asarray(Image.open(io.BytesIO(get(url.format(b=",".join(f"{v:.3f}" for v in bb), w=w, h=h), timeout=timeout, tries=8))).convert("RGB"))
    with cf.ThreadPoolExecutor(par) as p:
        for (x, y), a in p.map(one, q): im[y:y + a.shape[0], x:x + a.shape[1]] = a
    return im.astype(np.float32) / 255, im.max(2) > 0, url.split("?")[0]
PDOK = "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0?service=WMS&version=1.3.0&request=GetMap&layers={L}&styles=&crs=EPSG:3857&bbox={b}&width={w}&height={h}&format=image/jpeg"
NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage?bbox={b}&bboxSR=3857&imageSR=3857&size={w},{h}&format=jpgpng&compressionQuality=95&interpolation=RSP_CubicConvolution&bandIds=0,1,2&f=image"
EOX = "https://tiles.maps.eox.at/wms?service=WMS&version=1.1.1&request=GetMap&layers=s2cloudless_3857&styles=&srs=EPSG:3857&bbox={b}&width={w}&height={h}&format=image/jpeg"

# ---- SpaceNet city pictures, 30 to 50 cm ---------------------------------------------------------------------------
SN = "https://spacenet-dataset.s3.amazonaws.com/AOIs/"
def spacenet(urls, b, W, H):
    out = np.zeros((H, W, 3), np.float32); m = np.zeros((H, W), bool)
    for u in urls:
        with rasterio.open("/vsicurl/" + SN + u) as d: q = transform_bounds(d.crs, "EPSG:3857", *d.bounds)
        if q[0] > b[2] or q[2] < b[0] or q[1] > b[3] or q[3] < b[1]: continue
        a = strips(SN + u, b, W, H).astype(np.float32) / 255; ok = a.max(0) > 0; ok = ndimage.binary_erosion(ndimage.binary_closing(np.pad(ok, 3, mode="edge"), iterations=2), iterations=2, border_value=1)[3:-3, 3:-3]; new = ok & ~m; out[new] = a.transpose(1, 2, 0)[new]; m |= ok
    return out, m, "spacenet"
def strips(u, b, W, H, n=8):
    """big reads in rows, side by side"""
    e = [round(H * i / n) for i in range(n + 1)]; r = (b[3] - b[1]) / H; f = lambda i: warp(u, [b[0], b[3] - e[i + 1] * r, b[2], b[3] - e[i] * r], W, e[i + 1] - e[i], (1, 2, 3), Resampling.average if (b[2] - b[0]) / W > .5 else Resampling.cubic)
    with cf.ThreadPoolExecutor(4) as p: return np.concatenate(list(p.map(f, range(n))), 1)

# ---- Satellogic, 1 m, second half of 2022 --------------------------------------------------------------------------
SL = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/"
def slist(prefix, after=None, deep=False):
    out, tok = [], None
    while True:
        t = get(SL + "?list-type=2&max-keys=1000" + ("" if deep else "&delimiter=/") + "&prefix=" + urllib.parse.quote(prefix) + ("&start-after=" + urllib.parse.quote(after) if after else "") + ("&continuation-token=" + urllib.parse.quote(tok) if tok else "")).decode()
        out += re.findall(r"<Prefix>([^<]*)</Prefix></CommonPrefixes>", t) + re.findall(r"<Key>([^<]*)", t); q = re.search(r"<NextContinuationToken>([^<]*)", t); yield out; out = []
        if not q: return
        tok = q.group(1).replace("&amp;", "&")
def satellogic_days(b):
    """every 384 m square of the box with the days it was photographed"""
    lon, lat = (lon_((b[0] + b[2]) / 2), lat_((b[1] + b[3]) / 2)); z = int((lon + 180) // 6) + 1; e = (32600 if lat >= 0 else 32700) + z; zz = f"{z:02d}{'N' if lat >= 0 else 'S'}"; u = transform_bounds("EPSG:3857", f"EPSG:{e}", *b); pre = f"data/tif/zone={zz}/region="; reg = []
    for page in slist(pre, pre + f"{int(u[0] - 500):06d}"):
        q = [x[len(pre):].strip("/") for x in page if x.startswith(pre)]; q = [(int(r.split("_")[0]), int(r.split("_")[1]), r) for r in q]; reg += [r for x, y, r in q if u[0] - 400 < x < u[2] + 400 and u[1] - 400 < y < u[3] + 400]
        if not q or q[-1][0] > u[2] + 400: break
    def days(r): return r, {re.search("date=([0-9-]+)", k).group(1): k for p in slist(f"{pre}{r}/", deep=True) for k in p if k.endswith("TOA.tif")}
    with cf.ThreadPoolExecutor(6) as p: return zz, dict(p.map(days, reg))
def satellogic(b, W, H, order):
    """order: days, best first. The squares are 384 m wide and lie edge to edge in UTM, so they are joined there and turned to Mercator once"""
    zz, reg = satellogic_days(b); epsg = (32600 if zz[2] == "N" else 32700) + int(zz[:2]); rs = [tuple(map(int, r.split("_"))) for r in reg]; X0, X1, Y0, Y1 = min(x for x, y in rs), max(x for x, y in rs) + 384, min(y for x, y in rs) - 384, max(y for x, y in rs)
    big = np.zeros((3, Y1 - Y0, X1 - X0), np.uint16); who = np.zeros(big.shape[1:], np.uint8); used = {}
    def one(q):
        return q[0], get(SL + reg[q[0]][q[1]])
    for i, day in enumerate(order, 1):
        with cf.ThreadPoolExecutor(6) as p: raws = [x for x in p.map(one, [(r, day) for r, ds in reg.items() if day in ds]) if x[1]]
        new = np.zeros_like(big); 
        for r, raw in raws:
            with rasterio.MemoryFile(raw) as mf, mf.open() as d: a = d.read((1, 2, 3)); x, y = round(d.bounds.left) - X0, Y1 - round(d.bounds.top)
            h, w = min(a.shape[1], big.shape[1] - y), min(a.shape[2], big.shape[2] - x); s = np.s_[:, y:y + h, x:x + w]; new[s] = np.where(a[:, :h, :w] > 0, a[:, :h, :w], new[s])
        ok = (new > 0).all(0); both = ok & (who > 0)
        if i > 1 and both.sum() > 20000:   # another day has another light: bring it to the first
            for c in range(3): p, q = new[c][both].astype(np.float32), big[c][both].astype(np.float32); new[c] = np.where(ok, np.clip((new[c].astype(np.float32) - p.mean()) * np.clip(q.std() / p.std(), .6, 1.6) + q.mean(), 1, 60000), 0).astype(np.uint16)
        t = ok & (who == 0); big[:, t] = new[:, t]; who[t] = i; used[day] = int(t.sum())
    r = (b[2] - b[0]) / W; src = rasterio.transform.from_origin(X0, Y1, 1, 1); out = np.zeros((3, H, W), np.float32)
    k = r * math.cos(math.radians(lat_((b[1] + b[3]) / 2))); reproject(big.astype(np.float32), out, src_transform=src, src_crs=f"EPSG:{epsg}", dst_transform=from_bounds(*b, W, H), dst_crs="EPSG:3857", src_nodata=0, dst_nodata=0, resampling=Resampling.average if k > 1.8 else Resampling.cubic, num_threads=2)
    return out.transpose(1, 2, 0) / 10000, (out > 0).all(0), used
def satellogic_look(b, px=128):
    """small pictures of every day over a box, to choose a clear one"""
    zz, reg = satellogic_days(b); days = {}; rs = [tuple(map(int, r.split("_"))) for r in reg]; X0, Y1 = min(x for x, y in rs), max(y for x, y in rs); W, H = max(x for x, y in rs) - X0 + 384, Y1 - min(y for x, y in rs) + 384
    def one(q):
        r, d = q; return r, d, get(SL + reg[r][d].replace("data/tif/", "data/png/").replace("TOA.tif", "preview.png"), ok404=True)
    with cf.ThreadPoolExecutor(6) as p:
        for r, d, raw in p.map(one, [(r, d) for r, ds in reg.items() for d in ds]):
            if raw: x, y = map(int, r.split("_")); im = days.setdefault(d, Image.new("RGB", (W // 3, H // 3))); im.paste(Image.open(io.BytesIO(raw)).convert("RGB"), ((x - X0) // 3, (Y1 - y) // 3))
    return days

def heights(b, n=256):
    """ground height in metres on n x n points"""
    res = (b[2] - b[0]) / n; z = min(14, max(1, math.ceil(math.log2(2 * HALF / 256 / res)))); s = 2 * HALF / 2 ** z; x0, x1, y0, y1 = int((b[0] + HALF) // s), int((b[2] + HALF) // s), int((HALF - b[3]) // s), int((HALF - b[1]) // s); a = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    def one(q): p = np.asarray(Image.open(io.BytesIO(get(f"https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{q[0]}/{q[1]}.png"))).convert("RGB"), np.float32); return q, p[..., 0] * 256 + p[..., 1] + p[..., 2] / 256 - 32768
    with cf.ThreadPoolExecutor(6) as p:
        for (x, y), h in p.map(one, [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]): a[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = h
    X = (b[0] + (np.arange(n) + .5) * res + HALF) / s * 256 - x0 * 256 - .5; Y = (HALF - b[3] + (np.arange(n) + .5) * (b[3] - b[1]) / n) / s * 256 - y0 * 256 - .5; k = max(1, res / (s / 256))
    return ndimage.map_coordinates(ndimage.gaussian_filter(a, .35 * k), np.meshgrid(Y, X, indexing="ij"), order=1, mode="nearest")
