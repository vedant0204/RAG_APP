"""Sharp pictures for zooming in: the Earth cut in 128 squares of 22.5 degrees, day on top and city lights below in one file."""
import concurrent.futures as cf, io, pathlib, sys, time, urllib.request
from PIL import Image
D = pathlib.Path(__file__).parent.parent; RAW = D / "dl/tiles"; OUT = D / "site/img/t"; RAW.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
LAYER = {"day": "BlueMarble_ShadedRelief_Bathymetry", "night": "VIIRS_Black_Marble&TIME=2016-01-01"}
def get(kind, c, r):
    f = RAW / f"{kind}_{c}_{r}.jpg"
    if f.exists() and f.stat().st_size > 2000: return Image.open(f).convert("RGB")
    w, n = -180 + c * 22.5, 90 - r * 22.5
    u = f"https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326&BBOX={n - 22.5},{w},{n},{w + 22.5}&WIDTH=1024&HEIGHT=1024&FORMAT=image/jpeg&LAYERS={LAYER[kind]}"
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "globe-build/1.0 (static site build script)"}), timeout=60).read()
            im = Image.open(io.BytesIO(b)).convert("RGB"); f.write_bytes(b); return im
        except Exception as e: err = e; time.sleep(1.5 * (k + 1))
    raise err
def one(q):
    c, r = q; im = Image.new("RGB", (1024, 2048)); im.paste(get("day", c, r), (0, 0)); im.paste(get("night", c, r), (0, 1024)); im.save(OUT / f"{c}_{r}.webp", quality=80, method=4)
t = time.time()
with cf.ThreadPoolExecutor(8) as p: list(p.map(one, [(c, r) for r in range(8) for c in range(16)]))
s = [f.stat().st_size for f in OUT.iterdir()]; print(len(s), "tiles", sum(s) // 1024, "KB, largest", max(s) // 1024, "KB,", round(time.time() - t), "s")
