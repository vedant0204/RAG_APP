"""The whole Earth on one real day, 2048 x 1024, from NASA GIBS true colour pictures. Gaps between passes are filled from the other satellite or the next day. python3 -I close-days.py [day ...]"""
import sys, io, json, pathlib, importlib.util, datetime, concurrent.futures as cf
import numpy as np
from PIL import Image
from scipy import ndimage
HERE = pathlib.Path(__file__).resolve().parent; SITE = HERE.parent / "site"; OUT = SITE / "img/days"; OUT.mkdir(parents=True, exist_ok=True)
sp = importlib.util.spec_from_file_location("src", HERE / "close-src.py"); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
SAT = {"terra": ("MODIS_Terra_CorrectedReflectance_TrueColor", "MODIS on Terra", "2000-02-24"), "aqua": ("MODIS_Aqua_CorrectedReflectance_TrueColor", "MODIS on Aqua", "2002-07-04"), "viirs": ("VIIRS_SNPP_CorrectedReflectance_TrueColor", "VIIRS on Suomi NPP", "2015-11-24"), "noaa20": ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "VIIRS on NOAA-20", "2020-01-01")}
DAYS = {
    "2001-09-11": ("The day of the attacks on New York and Washington: a clear morning over the east coast of the United States. Hurricane Erin turns in the Atlantic.", [40.7, -74.0]),
    "2004-12-26": ("The day of the Indian Ocean earthquake and tsunami.", [3.3, 95.98]),
    "2005-08-28": ("Hurricane Katrina fills the Gulf of Mexico, the day before it reached New Orleans.", [25.7, -87.7]),
    "2008-11-26": ("The day the attacks on Mumbai began.", [18.92, 72.83]),
    "2010-04-15": ("Ash from the volcano Eyjafjallajokull drifts from Iceland towards Europe, and airports close.", [63.63, -19.62]),
    "2011-04-02": ("The day India won the cricket World Cup in Mumbai.", [18.94, 72.83]),
    "2019-02-26": ("The day of the Indian air strike at Balakot.", [34.46, 73.32]),
    "2020-01-04": ("Smoke of the great bushfires in the south-east of Australia drifts over the Tasman Sea.", [-37.5, 149.5]),
    "2020-04-01": ("A day in the first weeks when India and many other countries were locked down against the coronavirus.", [28.6, 77.2]),
    "2022-01-15": ("The day the volcano Hunga Tonga exploded in the south Pacific.", [-20.55, -175.39]),
    "2023-08-23": ("The day Chandrayaan-3 landed on the Moon.", [13.72, 80.23]),
    "2025-05-07": ("The first day of Operation Sindoor.", [33.75, 74.08]),
    "2025-11-22": ("The first day of the first Rolling Loud India.", [19.06, 73.07]),
    "2026-12-12": ("The first day of the second Rolling Loud India.", [19.06, 73.07]),
}
def grab(layer, day):
    im = Image.new("RGBA", (4096, 2048))
    def one(q):
        x, y = q; bb = f"{90 - (y + 1) * 90},{-180 + x * 90},{90 - y * 90},{-180 + (x + 1) * 90}"
        b = S.get(f"https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326&BBOX={bb}&WIDTH=1024&HEIGHT=1024&FORMAT=image/png&TRANSPARENT=TRUE&LAYERS={layer}&TIME={day}", timeout=90); return q, Image.open(io.BytesIO(b)).convert("RGBA")
    with cf.ThreadPoolExecutor(4) as p:
        for (x, y), t in p.map(one, [(x, y) for x in range(4) for y in range(2)]): im.paste(t, (x * 1024, y * 1024))
    p = np.asarray(im); hole = ndimage.binary_opening(np.pad((p[..., :3].max(2) <= 10) | (p[..., 3] < 250), 8, mode="edge"), iterations=3)[8:-8, 8:-8]   # gaps come as black
    a = np.asarray(im.convert("RGB").resize((2048, 1024), Image.LANCZOS), np.float32); return a, ~hole.reshape(1024, 2, 2048, 2).any((1, 3))
def make(day):
    d = datetime.date.fromisoformat(day); near = lambda k: (d + datetime.timedelta(k)).isoformat(); have = [k for k in ("viirs", "noaa20", "terra", "aqua") if SAT[k][2] <= day]
    if day < "2015-11-24": have = [k for k in ("terra", "aqua") if SAT[k][2] <= day]
    plan = [(k, day) for k in have] + [(k, near(s)) for s in (1, -1, 2, -2) for k in have[:2] if near(s) <= "2026-12-29"]; out = None; used = []
    for k, t in plan:
        try: a, m = grab(SAT[k][0], t)
        except Exception as e: print("   no", k, t, str(e)[-80:]); continue
        m = ndimage.binary_erosion(ndimage.binary_opening(np.pad(m, 6, mode="edge"), iterations=1), iterations=2)[6:-6, 6:-6]
        if m.mean() < .2: print("   empty", k, t); continue
        if out is None: out, full = a * m[..., None], m.copy(); base = k; used.append([k, t, float(m.mean())]); print("  ", k, t, round(float(m.mean()), 3)); continue
        new = m & ~full
        if new.mean() < .0005: continue
        w = np.clip(ndimage.distance_transform_edt(full) / 10, 0, 1)[..., None]; both = (full & m)[..., None]; out = np.where(both, out * w + a * (1 - w), np.where(new[..., None], a, out)); full |= m; used.append([k, t, float(new.mean())]); print("  ", k, t, "adds", round(float(new.mean()), 4))
        lit = full[int(1024 * .15):int(1024 * .85)].mean()
        if lit > .9995: break
    # what is left has no daylight: fade to the colour of a dark sea instead of a hard edge
    t = np.clip(ndimage.distance_transform_edt(np.pad(full, 30, mode="edge"))[30:-30, 30:-30] / 24, 0, 1)[..., None]; out = out * t + np.array([7, 10, 16], np.float32) * (1 - t); rows = np.where(full.mean(1) > .5)[0]; lat = [round(90 - rows[-1] / 1024 * 180), round(90 - rows[0] / 1024 * 180)]
    im = Image.fromarray(np.clip(out + .5, 0, 255).astype(np.uint8)); f = OUT / f"{day}.webp"; q = 80
    while True:
        im.save(f, quality=q, method=6)
        if f.stat().st_size < 345000 or q <= 52: break
        q -= 4
    say = ", ".join(dict.fromkeys(SAT[k][1] for k, t, s in used)); other = [t for k, t, s in used if t != day]; share = sum(s for k, t, s in used if t != day)
    note = f"{say}. " + ("The gaps between two passes are filled with the other satellite of the same day" if any(t == day for k, t, s in used[1:]) else "There were no gaps to fill" if len(used) == 1 else "The gaps between two passes are filled") + (f", and {max(1, round(share * 100))} percent of the picture with {' and '.join(dict.fromkeys(other))}." if other else ".")
    print("  ", day, f.stat().st_size // 1024, "KB q", q, lat, note, flush=True); return dict(day=day, f=f"img/days/{day}.webp", say=DAYS[day][0], at=DAYS[day][1], lit=lat, made=note, by="gibs")
if __name__ == "__main__":
    J = SITE / "data/days.json"; old = {x["day"]: x for x in json.loads(J.read_text())} if J.exists() else {}
    for day in sys.argv[1:] or DAYS:
        print(day, flush=True)
        try: old[day] = make(day); J.write_text(json.dumps([old[k] for k in sorted(old)], ensure_ascii=False, separators=(",", ":")))
        except Exception as e: print("  FAILED", repr(e)[:300], flush=True)
