"""Builds the close-up pictures (site/close) from open aerial and satellite photos. python3 -I close-make.py [id ...]   needs rasterio, numpy, scipy, pillow"""
import sys, json, math, pathlib, importlib.util, time, io
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
HERE = pathlib.Path(__file__).resolve().parent; SITE = HERE.parent / "site"
def load(n): sp = importlib.util.spec_from_file_location(n.replace("-", "_"), HERE / f"{n}.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
S = load("close-src"); LOOK = S.RAW.parent / "look"; LOOK.mkdir(exist_ok=True); KEEP = S.RAW.parent / "made"; KEEP.mkdir(exist_ok=True)
LUM = np.array([.3, .59, .11], np.float32)

def fill(a, m):
    """small holes and thin seams take the colour next to them"""
    if m.all(): return a
    i = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True); return a[i[0], i[1]]
def sharpen(a, r, k):
    g = a @ LUM; d = np.clip(g - ndimage.gaussian_filter(g, r), -.12, .12); return np.clip(a + k * d[..., None], 0, 1)
def stretch(a, m, gamma=1.0, lo=.2, hi=99.7, wb=.0):
    """raw satellite numbers -> a normal picture"""
    v = a[m][::11]; p, q = np.percentile(v, lo, axis=0), np.percentile(v, hi, axis=0); q = q * (1 - wb) + q.mean() * wb if wb else q
    x = np.clip((a - p * .92) / (q.max() - p.min() if not wb else (q - p)), 0, None); x = x ** (1 / gamma); return np.where(x > .8, .8 + .2 * (1 - np.exp(-(x - .8) / .2)), x).astype(np.float32)
def match(a, m, ref, k=.7, local=.35, chroma=None):
    """bring light and colour close to the wider picture under it, so that the edge does not jump. Small things keep their contrast."""
    g, h = a @ LUM, ref @ LUM; v, w = g[m], h[m]; s = np.clip(w.std() / max(v.std(), 1e-3), .75, 1.35) ** (k * .5); g2 = (g - v.mean()) * s + v.mean() * (1 - k) + w.mean() * k
    c = a - g[..., None]; cr = ref - h[..., None]; kc = k if chroma is None else chroma; c = c + kc * (cr[m].mean(0) - c[m].mean(0)); o = np.clip(g2, 0, None)[..., None] + c
    if local:
        r = max(a.shape[:2]) / 14; f = lambda z: np.stack([ndimage.gaussian_filter(z[..., i], r) for i in range(3)], -1); o = o + local * np.clip(f(ref) - f(o), -.15, .15)
    return np.where(o > .85, .85 + .15 * (1 - np.exp(-(o - .85) / .15)), np.clip(o, 0, None)).astype(np.float32)
def levels(a, m, k=.75):
    """a clear darkest and lightest tone, so that the picture is not milky"""
    g = (a @ LUM)[m][::7]; lo, hi = np.percentile(g, [.6, 99.6]); b = (a - lo) / (hi - lo) * .9 + .045; o = a * (1 - k) + b * k; g = (o @ LUM)[..., None]; o = g + (o - g) * 1.08
    return np.where(o > .88, .88 + .12 * (1 - np.exp(-(o - .88) / .12)), np.clip(o, 0, None)).astype(np.float32)
def save(a, f, cap, q=80):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)); f.parent.mkdir(parents=True, exist_ok=True)
    while True:
        b = io.BytesIO(); im.save(b, "WEBP", quality=q, method=6)
        if b.tell() <= cap * 1024 or q <= 62: break
        q -= 3
    f.write_bytes(b.getvalue()); return b.tell() // 1024, q
def at(ref, b, W, H):
    """the part of an already made layer that lies under box b"""
    a, q = ref; h, w = a.shape[:2]; k = ((b[0] - q[0]) / (q[2] - q[0]) * w, (q[3] - b[3]) / (q[3] - q[1]) * h, (b[2] - q[0]) / (q[2] - q[0]) * w, (q[3] - b[1]) / (q[3] - q[1]) * h)
    if k[0] < -.5 or k[1] < -.5 or k[2] > w + .5 or k[3] > h + .5: return None
    k = (max(0, k[0]), max(0, k[1]), min(w, k[2]), min(h, k[3])); return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC, box=k), np.float32) / 255

def draw(L, p, under):
    """one layer -> picture, box"""
    b = S.box(L.get("lat", p["lat"]), L.get("lon", p["lon"]), L["km"], L.get("hkm")); W = L["px"]; H = round(W * (b[3] - b[1]) / (b[2] - b[0])); s = L["src"]; info = ""
    if s == "sentinel":
        a, m, ids = S.sentinel(b, W, H, L["date"], L.get("only")); info = ids
        for d in L.get("fill", []):   # the pass of that day does not reach the edge: another clear day goes on there
            if m.all(): break
            c, n, i2 = S.sentinel(b, W, H, d); info = info + i2; both = m & n
            if both.sum() > 3000: c = (c - c[both].mean(0)) * np.clip(a[both].std(0) / c[both].std(0), .7, 1.4) + a[both].mean(0)
            t = np.clip(ndimage.distance_transform_edt(m) / 40, 0, 1)[..., None]; a = np.where(both[..., None], a * t + c * (1 - t), np.where((n & ~m)[..., None], c, a)).astype(np.float32); m = m | n
        if not m.all(): print("   empty share", round(float(1 - m.mean()), 4))
        gap = None if m.all() else m; a = fill(a, m) if m.mean() > .5 else a; a = S.tone(a, m, **L.get("tone", {}))
        if gap is not None:   # outside the pass of that day: the cloudless picture of 2016 goes on, in the same light
            c, n, _ = S.wms(S.EOX, b, W, H); c = match(c, m, a, 1, 0); t = np.clip(ndimage.distance_transform_edt(m) / 40, 0, 1)[..., None]; a = (a * t + c * (1 - t)).astype(np.float32)
        L["_m"] = 10; own = L["km"] * 1000 / W   # own = metres in one picture dot
        if own < 9: a = sharpen(a, 8.5 / own, .75)
        elif own < 14: a = sharpen(a, 1.0, .35)
        else: a = sharpen(a, .8, .25)
    else:
        if s in S.TILES:
            a, m, info = S.tiles(s, b, W, H, L.get("z"))
            if s == "ign": z = ndimage.binary_opening(np.pad(a.min(2) > .975, 20, mode="edge"), iterations=12); m &= ~ndimage.binary_dilation(z, iterations=8)[20:-20, 20:-20]   # far out at sea there is only white
        elif s in ("pdok", "naip", "eox"): a, m, info = S.wms({"pdok": S.PDOK.replace("{L}", L.get("layer", "Actueel_orthoHR")), "naip": S.NAIP, "eox": S.EOX}[s], b, W, H, *({"naip": (1024, 3, 170)}.get(s, (1024, 3, 90))))
        elif s == "spacenet": a, m, info = S.spacenet(L["urls"], b, W, H); a = stretch(a, m, L.get("gamma", 1.35), wb=L.get("wb", 0))
        elif s == "satellogic": a, m, info = S.satellogic(b, W, H, L["days"]); a = stretch(a, m, L.get("gamma", 1.35), wb=.5)
        gap = None
        if m.mean() < .99999: print("   share with picture", round(float(m.mean()), 4)); L["_gap"] = round(float(1 - m.mean()), 4); gap = m if m.mean() < .9995 else None; a = fill(a, m)
        if L.get("grey"): g = a @ LUM; v = g[m]; lo, hi = np.percentile(v, [.5, 99.5]); g = np.clip((g - lo) / (hi - lo), 0, 1) ** L.get("ggamma", 1); a = np.repeat((g * .94 + .02)[..., None], 3, -1).astype(np.float32)
        r = next((x for x in (at(u, b, W, H) for u in reversed(under)) if x is not None), None)
        if r is not None and not L.get("grey") and L.get("k", .7): a = match(a, m, r, *(L.get(q, v) for q, v in zip(("k", "local", "chroma"), (.35, .12, .3) if s in ("ign", "pnoa", "pdok", "gsi", "naip") else (.6, .2, .7))))
        if not L.get("grey"): a = levels(a, m)
        if L.get("sharp"): a = sharpen(a, 1, L["sharp"])
        if gap is not None and r is not None: t = ndimage.distance_transform_edt(ndimage.binary_opening(np.pad(gap, 1, mode="edge"), iterations=2))[1:-1, 1:-1]; t = np.clip(t / (W / 40), 0, 1)[..., None]; a = (a * t + r * (1 - t)).astype(np.float32)   # where the sharp photo ends, the wider one goes on
    if L.get("sat"): g = (a @ LUM)[..., None]; a = np.clip(g + (a - g) * L["sat"], 0, 1)
    if L.get("bright"): a = np.clip(a, 0, 1) ** (1 / L["bright"])
    print("  ", s, L.get("date", ""), info if len(str(info)) < 300 else str(info)[:300], a.shape); return a, b
def ground(b, f):
    h = np.clip(S.heights(b), 0, 9000)   # the sea is flat: its floor is not wanted
    h = h + 32768; r, g = h // 256, h % 256 // 1; bl = (h % 1 * 256) // 16 * 16   # 1/16 m is enough and packs better
    Image.fromarray(np.stack([r, g, bl], -1).astype(np.uint8)).save(f, optimize=True); return f.stat().st_size // 1024, round(float(h.min() - 32768)), round(float(h.max() - 32768))

def make(p, P):
    under, out = [], []; d = SITE / "close" / p["id"]; n = 0
    for i, L in enumerate(p["layers"]):
        if "ref" in L:   # shares the file of another place
            q, j = L["ref"]; e = json.loads((KEEP / f"{q}.json").read_text())["layers"][j - 1]; out.append({**{k: v for k, v in e.items() if k != "h"}, **({"h": True} if L.get("h") else {})}); a = np.asarray(Image.open(SITE / e["f"]).convert("RGB"), np.float32) / 255; w = e["box"]; under.append((a, [S.mx(w[0]), S.my(w[1]), S.mx(w[2]), S.my(w[3])])); continue
        n += 1; f = d / f"{n}.webp"; t = time.time(); a, b = draw(L, p, under); kb, q = save(a, f, L.get("cap", 420), L.get("q", 80)); res = L["km"] * 1000 / L["px"]
        m = L.get("m") or max(L.get("_m", 0), round(res, 2 if res < 1 else 1)); e = {"f": f"close/{p['id']}/{n}.webp", "box": S.deg(b), "m": m, "date": L["date"], "by": L.get("by", {"spacenet": "spacenet", "ign1950": "ign", "gsi1945": "gsi", "gsi1960": "gsi"}.get(L["src"], L["src"]))}
        if L.get("h"): e["h"] = True
        out.append(e); under.append((a, b)); print("  ", e["f"], f"{kb} KB q{q} {round(time.time() - t)} s", flush=True)
        if L.get("h"): print("   heights", ground(b, d / "h.png"))
    e = {k: p[k] for k in ("id", "name", "lat", "lon", "kind")}; e.update(when=p.get("when"), date=p.get("date") or out[-1]["date"], layers=out, about=p["about"])
    if p.get("note"): e["note"] = p["note"]
    (KEEP / f"{p['id']}.json").write_text(json.dumps(e, ensure_ascii=False)); look(e, under); return e
def look(e, under, s=900):
    """a sheet to judge by eye: every layer, the place itself and the boxes of the sharper layers"""
    W = min(3, len(under)); sh = Image.new("RGB", (W * s, -(-len(under) // W) * s))
    for i, (a, b) in enumerate(under):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)); im.thumbnail((s - 6, s - 6), Image.LANCZOS); g = ImageDraw.Draw(im); w, h = im.size; k = lambda x, y: ((x - b[0]) / (b[2] - b[0]) * w, (b[3] - y) / (b[3] - b[1]) * h)
        for _, c in under[i + 1:]: g.rectangle([*k(c[0], c[3]), *k(c[2], c[1])], outline=(255, 255, 0))
        x, y = k(S.mx(e["lon"]), S.my(e["lat"])); [g.line(q, fill=(255, 0, 0)) for q in ([x - 14, y, x - 5, y], [x + 5, y, x + 14, y], [x, y - 14, x, y - 5], [x, y + 5, x, y + 14])]; g.text((5, 5), f"{e['id']} {i + 1} {e['layers'][i]['m']} m {e['layers'][i]['date']}", fill=(255, 255, 0), stroke_width=2, stroke_fill=0); sh.paste(im, (i % W * s, i // W * s))
    sh.thumbnail((1900, 1900)); sh.save(LOOK / f"{e['id']}.jpg", quality=88)
if __name__ == "__main__":
    P = {p["id"]: p for p in load("close-places").PLACES}; ask = sys.argv[1:]
    if ask != ["pack"]:
        for i in ask or list(P):
            t = time.time(); print(i, flush=True)
            try: make(P[i], P)
            except Exception as e: print("  FAILED", type(e).__name__, str(e)[:300], flush=True)
    done = [json.loads((KEEP / f"{i}.json").read_text()) for i, p in P.items() if (KEEP / f"{i}.json").exists() and not p.get("hidden")]
    (SITE / "data/close.json").write_text(json.dumps(done, ensure_ascii=False, separators=(",", ":"))); fs = [f for f in (SITE / "close").rglob("*") if f.is_file()]; print(len(done), "places", len(fs), "files", round(sum(f.stat().st_size for f in fs) / 1e6, 1), "MB")
