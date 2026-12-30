"""Twice as sharp, only for squares where people live (a city of 5,000 or more inside): 11.25 degrees each."""
import concurrent.futures as cf, io, json, pathlib, time, urllib.request
from PIL import Image
D = pathlib.Path(__file__).parent.parent; RAW = D / "dl/tiles2"; OUT = D / "site/img/u"; RAW.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
LAYER = {"day": "BlueMarble_ShadedRelief_Bathymetry", "night": "VIIRS_Black_Marble&TIME=2016-01-01"}; S = 11.25
C = json.load(open(D / "site/data/cities.json")); n = {}
for la, lo, p in zip(C["lat"], C["lon"], C["pop"]): k = (int((lo / 1e3 + 180) // S), int((90 - la / 1e3) // S)); n[k] = n.get(k, 0) + p
want = sorted((k for k in n if n[k] >= 60), key=lambda k: -n[k]); print(len(n), "squares with people,", len(want), "kept")
def get(kind, c, r):
    f = RAW / f"{kind}_{c}_{r}.jpg"
    if f.exists() and f.stat().st_size > 2000: return Image.open(f).convert("RGB")
    w, t = -180 + c * S, 90 - r * S; u = f"https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326&BBOX={t - S},{w},{t},{w + S}&WIDTH=1024&HEIGHT=1024&FORMAT=image/jpeg&LAYERS={LAYER[kind]}"
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "globe-build/1.0 (static site build script)"}), timeout=60).read(); im = Image.open(io.BytesIO(b)).convert("RGB"); f.write_bytes(b); return im
        except Exception as e: err = e; time.sleep(1.5 * (k + 1))
    raise err
def one(q):
    c, r = q; im = Image.new("RGB", (1024, 2048)); im.paste(get("day", c, r), (0, 0)); im.paste(get("night", c, r), (0, 1024)); im.save(OUT / f"{c}_{r}.webp", quality=74, method=4)
t = time.time()
with cf.ThreadPoolExecutor(8) as p: list(p.map(one, want))
s = [f.stat().st_size for f in OUT.iterdir()]; json.dump([f"{c}_{r}" for c, r in want], open(D / "site/data/sharp.json", "w")); print(len(s), "squares", sum(s) // 1024, "KB, largest", max(s) // 1024, "KB,", round(time.time() - t), "s")
