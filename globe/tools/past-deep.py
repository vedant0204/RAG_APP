"""Pictures of the Earth in deep time.
Heights: PaleoDEMs, Scotese & Wright 2018 (zenodo 5460860, CC BY 4.0). Warmth: Scotese 2021 (zenodo 8238875, CC BY 4.0). Rain: HadCM3L runs behind PhanDA (zenodo 8237751, CC BY 4.0).
Plate motions: PALEOMAP model, Kocsis & Scotese (zenodo 7994000, CC BY 4.0). Colours: learned from today's Earth (NASA Blue Marble) as a function of warmth, rain and depth.
The pictures are drawn, not photographed: land, sea and heights come from the data, colours and fine texture are ours.
usage: past-deep.py <past work folder> base | draw <part> <parts> | flow"""
import glob, json, math, pathlib, re, sys, importlib.util
import numpy as np, netCDF4
from PIL import Image
from scipy import ndimage as nd
D = pathlib.Path(__file__).resolve().parent.parent; OUT = D / "site/img/deep"; P = pathlib.Path(sys.argv[1]); job = sys.argv[2]; OUT.mkdir(parents=True, exist_ok=True); W, H = 2560, 1280
spec = importlib.util.spec_from_file_location("plates", D / "tools/past-plates.py"); plates = importlib.util.module_from_spec(spec); spec.loader.exec_module(plates)
AGES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 235, 250, 260, 280, 300, 320, 340, 360, 380, 400, 420, 445, 460, 480, 500, 520, 540]
TRUE = {65: 66, 200: 201.3, 250: 251.9, 445: 444.5} # maps the authors tie to an exact event; the rest keep their round age
lat, lon = 90 - (np.arange(H) + .5) * 180 / H, -180 + (np.arange(W) + .5) * 360 / W; LAT = np.repeat(lat[:, None], W, 1).astype("f4"); COS = np.cos(np.radians(LAT))
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
blur = lambda a, s: nd.gaussian_filter(a, (s, s) + (0,) * (a.ndim - 2), mode=("nearest", "wrap") + ("nearest",) * (a.ndim - 2))

def height(t):
    f = [f for f in glob.glob(str(P / "dem/x/*/Map*.nc")) if re.search(rf"_{t}Ma\.nc$", f)][0]; z, la = read(f); return z
def read(f):
    n = netCDF4.Dataset(f); z = np.array(n["z"][:], "f4"); k = [v for v in n.variables if v.lower().startswith("lat") or v == "y"]; la = np.array(n[k[0]][:])
    if la[0] < la[-1]: z = z[::-1]
    z = z[:, :-1] if z.shape[1] == 3601 else z; j, i = np.meshgrid((90 - lat) * 10, (lon + 180) * 10, indexing="ij"); return nd.map_coordinates(z, [j, i], order=1, mode="grid-wrap").astype("f4"), la
def warm(t):
    d = np.load(P / "work/tas.npz"); g = lambda a: d[f"t_{a}"].astype("f4"); have = sorted(int(k[2:]) for k in d.files if k[2:].isdigit())
    a = (g(60) + g(70)) / 2 if t == 65 else g(t) if t in have else None # the map at 66 is the winter after the impact, the picture shows the time before it
    if a is None: lo, hi = max(x for x in have if x < t), min(x for x in have if x > t); f = (t - lo) / (hi - lo); a = g(lo) * (1 - f) + g(hi) * f
    j, i = np.meshgrid(90 - lat, lon + 180, indexing="ij"); return nd.map_coordinates(a[:, :360] if a.shape[1] == 361 else a, [j, i], order=1, mode="grid-wrap").astype("f4")
def rain(t):
    d = np.load(P / "work/pr.npz"); have = sorted(int(k[3:]) for k in d.files if k[3:].isdigit()); g = lambda a: d[f"pr_{a}"].reshape(12, 96, 73).mean(0).T.astype("f4") if d[f"pr_{a}"].shape[-1] == 73 else d[f"pr_{a}"].reshape(12, 73, 96).mean(0).astype("f4")
    lo, hi = max([x for x in have if x <= t], default=have[0]), min([x for x in have if x >= t], default=have[-1]); f = 0 if hi == lo else (t - lo) / (hi - lo); a = g(lo) * (1 - f) + g(hi) * f
    j, i = np.meshgrid((90 - lat) / 2.5, ((lon + 360) % 360) / 3.75, indexing="ij"); return np.maximum(nd.map_coordinates(blur(a, .4), [np.clip(j, 0, 72), i], order=1, mode="grid-wrap"), 0).astype("f4")

def noise(seed, octaves, first, gain=.55):
    """Even noise on the ball, so that nothing shows at the date line or the poles."""
    r = np.random.default_rng(seed); a, b = np.radians(LAT), np.radians(np.repeat(lon[None], H, 0)); X = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]).astype("f4"); out = np.zeros((H, W), "f4"); amp = 1; tot = 0
    for o in range(octaves):
        n = 64; g = r.standard_normal((n, n, n)).astype("f4"); out += amp * nd.map_coordinates(g, X * first * 2 ** o + r.uniform(0, n, 3)[:, None, None].astype("f4"), order=1, mode="grid-wrap"); tot += amp * amp; amp *= gain
    return out / math.sqrt(tot) / .62

def light(z, k):
    """Hill shading with the sun in the north west, 1 = flat ground."""
    s = 2 * math.pi * 6371000 / W; dx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * s * np.maximum(COS, .15)); dy = np.gradient(z, axis=0) / s; n = 1 / np.sqrt(1 + (k * dx) ** 2 + (k * dy) ** 2); return ((-k * dx) * -.5 + (-k * dy) * -.5 + .707) * n / .707

if job == "base": # what today's Earth looks like for each warmth, rain and depth
    pic = np.asarray(Image.open(D / "site/img/day.webp").convert("RGB").resize((W, H), Image.BOX), "f4") / 255; z = height(0); T = warm(0); R = rain(0); where = np.asarray(Image.open(D / "site/img/where.png").resize((W, H), Image.NEAREST)); L = (where > 0) & (z > 0)
    lonn = np.repeat(lon[None], H, 0); ice = (LAT < -60) | ((LAT > 59.5) & (lonn > -74) & (lonn < -11) & (where > 0)); q = np.log2(R + 30); tb, rb = np.arange(-24, 34, 2), np.arange(4.9, 12, .3); m = L & ~ice
    ti, ri = np.clip(((T - tb[0]) / 2).round().astype(int), 0, len(tb) - 1), np.clip(((q - rb[0]) / .3).round().astype(int), 0, len(rb) - 1); C = np.zeros((len(tb), len(rb), 3)); N = np.zeros((len(tb), len(rb)))
    np.add.at(N, (ti[m], ri[m]), COS[m]); [np.add.at(C[..., c], (ti[m], ri[m]), COS[m] * pic[..., c][m]) for c in range(3)]
    out = np.zeros_like(C); w = np.zeros_like(N)
    for s, k in ((.8, 1), (1.6, .03), (3.2, .001), (7, 1e-5), (20, 1e-8)): g = lambda a: nd.gaussian_filter(a, s, mode="constant"); w += k * g(N); out += k * np.stack([g(C[..., c]) for c in range(3)], -1)
    out /= w[..., None]; good = nd.gaussian_filter(N, .6) > 25; idx = nd.distance_transform_edt(~good, sampling=(3, 1), return_distances=False, return_indices=True); out = nd.gaussian_filter(out[tuple(idx)], (.7, .7, 0)) # where today has no such climate, the nearest one it has
    sea = ~L & (where == 0) & (z < -5) & (np.abs(LAT) < 55); db = np.array([0, 25, 50, 100, 150, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 11000]); S = np.array([np.median(pic[sea & (-z >= a) & (-z < b)], 0) if (sea & (-z >= a) & (-z < b)).sum() > 50 else [0, 0, 0] for a, b in zip(db, db[1:])])
    icec = np.median(pic[(LAT < -75) & (LAT > -82) & (z > 1500)], 0); lum = pic @ [.3, .59, .11]; hp = np.clip(lum / np.maximum(blur(lum, 9), .03), .62, 1.5); hp = 1 + (hp - 1) * (nd.distance_transform_edt(L & ~ice) > 4)
    np.savez_compressed(P / "work/base.npz", tb=tb, rb=rb, C=out, S=S, db=(db[:-1] + db[1:]) / 2, ice=icec, hp=hp.astype("f4"), n1=noise(1, 7, 5).astype("f4"), n2=noise(2, 6, 9, .7).astype("f4"), n3=noise(3, 5, 3).astype("f4"))
    print("sea", (S * 255).round(), "ice", icec * 255); big = np.kron(np.clip(out, 0, 1), np.ones((14, 14, 1))); Image.fromarray((big * 255).astype("uint8")).save(P / "work/lookup.png")

def carry(M, t, layers):
    """Texture that lies on a plate today, moved to where the plate was; it glides with the land from picture to picture."""
    _, ids = M.field(t, W // 2, H // 2)
    ids2 = np.kron(ids, np.ones((2, 2), ids.dtype)); x = plates.xyz(LAT, np.repeat(lon[None], H, 0)); J, I = np.empty((H, W), "f4"), np.empty((H, W), "f4")
    for p in np.unique(ids2):
        m = ids2 == p; q = M.q(int(p), t) if p > 0 else None; y = x[m] @ plates.matrix(q) if q is not None else x[m]; la, lo = plates.latlon(y); J[m] = (90 - la) / 180 * H - .5; I[m] = (lo + 180) / 360 * W - .5
    return [nd.map_coordinates(l, [np.clip(J, 0, H - 1), I], order=1, mode="grid-wrap") for l in layers], ids2

def green(t): # how much of the ground plants cover: first small land plants about 470 Ma, forests by about 385 Ma
    return float(np.interp(t, [0, 340, 360, 385, 400, 420, 445, 470], [1, 1, .95, .75, .45, .25, .08, 0]))
def draw(t, M, B):
    z0 = height(t); (n1, n2, n3, hp), ids = carry(M, t, [B["n1"], B["n2"], B["n3"], B["hp"]]); true = TRUE.get(t, t)
    soft = 1.1 if t < 105 else 2.2; z = blur(z0, soft); rough = blur(np.abs(z0 - blur(z0, 14)), 10); flat = np.clip(np.abs(z), 0, 400) / 400
    z = z + (np.where(z > 0, 30, 45) + .06 * np.abs(np.clip(z, -1500, 4000)) + .55 * rough) * n1 * (.35 + .65 * flat) * (.6 if t < 105 else 1); ridge = 1 - np.abs(n2); hill = z + np.clip(z, 0, 3500) * .16 * ridge * sm(200, 1500, z)
    gy, gx = np.gradient(z); land = np.clip(z / np.maximum(np.hypot(gx, gy), 6) + .5, 0, 1)
    T = warm(t) - 5.5e-3 * np.clip(np.maximum(z, 0) - blur(np.maximum(z0, 0), 9), -1500, 3500) + 1.3 * n3; R = rain(t); q = np.log2(R + 30) + .22 * n3 + .12 * n1
    ti, ri = (np.minimum(T, 25) - B["tb"][0]) / 2, (q - B["rb"][0]) / .3; at = lambda r: np.stack([nd.map_coordinates(B["C"][..., c].astype("f4"), [np.clip(ti, 0, len(B["tb"]) - 1), np.clip(r, 0, len(B["rb"]) - 1)], order=1) for c in range(3)], -1)
    full = at(ri); dry = np.stack([np.interp(T + 2 * n2, [-20, -5, 5, 15, 25], c) for c in ([.44, .43, .46, .57, .70], [.42, .39, .40, .47, .56], [.40, .34, .32, .35, .405])], -1); wet = sm(7.5, 11, q)[..., None]; rock = np.array([.40, .33, .26]) * (1 + .10 * n2[..., None]) + np.array([.05, .0, -.035]) * n3[..., None]; dust = np.array([.27, .24, .21]); bare = dry * .45 + rock * .55; bare = bare * (1 - wet * .55) + dust * wet * .55 # bare ground: sand and rock where dry, darker and greyer where wet
    g = green(true); cover = sm(1 - g, 1.25 - g * .9, wet[..., 0] * .75 + .25 * sm(1200, 0, z) + .1 * n2)[..., None] if g < .97 else 1.; cover = np.clip(cover * min(1, g * 1.6), 0, 1); col = bare * (1 - cover) + full * cover
    col = col * np.clip(1 + .075 * n2 + .05 * n1, .7, 1.3)[..., None] * (1 + (hp - 1) * (.75 if true < 70 else .5 if true < 180 else .3))[..., None]
    snow = sm(-7, -15, T + 1.5 * n2) * sm(900, 2400, z); south = blur((LAT < -30).astype("f4"), 3)
    if 260 <= true <= 345 or 440 <= true <= 460 or true <= 34: # ages with ice sheets known from the rocks; the edge follows the model's warmth
        lim = -11 if true > 34 else -13; snow = np.maximum(snow, sm(lim + 1.5, lim - 1.5, blur(warm(t), 6) + 1.6 * n3 + .5 * n1) * south)
    col = col * (1 - snow[..., None]) + B["ice"] * (1 + .03 * n1[..., None]) * snow[..., None]; sh = light(hill, 5.5); col *= np.clip(1 + (sh - 1) * (.95 - .45 * snow), .38, 1.55)[..., None]
    dep = np.clip(-z, 0, 9000); sea = np.stack([np.interp(dep, B["db"], B["S"][:, c]) for c in range(3)], -1); sea *= (np.clip(1 + (light(z, 9) - 1) * .55, .6, 1.4) * (1 + .03 * n3))[..., None]
    out = sea * (1 - land[..., None]) + col * land[..., None]; out = np.clip(out, 0, 1); f = OUT / f"{round(true):03d}.webp"; Image.fromarray((out * 255 + .5).astype("uint8")).save(f, quality=80, method=6); return f.stat().st_size // 1024, float((COS * land).sum() / COS.sum())

if job == "draw":
    k, n = int(sys.argv[3]), int(sys.argv[4]); M = plates.Plates(P / "plates/model"); f = np.load(P / "work/base.npz"); B = {a: f[a] for a in f.files}; only = [int(a) for a in sys.argv[5].split(",")] if len(sys.argv) > 5 else AGES
    for t in only[k::n]: print(t, *draw(t, M, B), flush=True)

if job == "flow": # how far each place moves between two pictures, one small map per pair, stacked
    M = plates.Plates(P / "plates/model"); w, h = 128, 64; ages = [TRUE.get(a, a) for a in AGES][::-1]; rows = []; big = []
    for a, b in zip(ages, ages[1:]):
        m = (a + b) / 2; ww, hh = 512, 256; pos, ids = M.field(m, ww, hh); V = np.zeros((hh, ww, 3)); ok = np.zeros((hh, ww))
        for p in np.unique(ids):
            if p <= 0: continue
            qa, qb = M.q(int(p), a), M.q(int(p), b)
            if qa is None or qb is None: continue
            s = ids == p; x = pos[s] @ plates.matrix(M.q(int(p), m)); V[s] = x @ plates.matrix(qa).T - x @ plates.matrix(qb).T; ok[s] = 1
        cs = np.cos(np.radians(90 - (np.arange(hh) + .5) * 180 / hh))[:, None]; num, den = np.zeros_like(V), np.zeros((hh, ww))
        for s, k in ((1.5, 1), (5, .02), (14, 5e-4), (40, 1e-5), (110, 1e-8)): num += k * blur(V * (ok * cs)[..., None], s); den += k * blur(ok * cs, s)
        F = num / den[..., None]; F = F.reshape(h, 4, w, 4, 3).mean((1, 3)); F = np.stack([F[..., 0], F[..., 2], -F[..., 1]], -1); big.append(float(np.abs(F).max())); rows.append((F / big[-1] * 127 + 128).round().astype("uint8"))
    f = OUT / "flow.webp"; Image.fromarray(np.concatenate(rows)).save(f, lossless=True, quality=100, method=6); json.dump({"ages": ages, "pairs": [[i, round(s, 5)] for i, s in enumerate(big)], "rows": len(rows)}, open(P / "work/flow.json", "w")); print(f.stat().st_size // 1024, "KB", [round(b * 6371) for b in big])

if job == "ice": # the last ice age as clear pictures over the real Earth: ice sheets, and sea floor that lay dry
    n = netCDF4.Dataset(P / "ice/nadi/nadi.nc"); A = np.array(n["ice_thickness"][:], "f4"); when = np.abs(np.array(n["time"][:], float)); when = when / (1000 if when.max() > 100 else 1); A = A[np.argsort(when)]; when = np.sort(when); print(when[[0, 1, -1]]); w = np.cos(np.radians(np.linspace(-89.7, 89.7, A.shape[1])))[:, None]; cell = w / (w.sum() * A.shape[2]) * 5.1006e14; f = np.load(P / "work/base.npz"); B = {a: f[a] for a in f.files}; z = height(0); T = warm(0) - 6; R = rain(0); j, i = np.meshgrid((89.73 - lat) / 179.46 * (A.shape[1] - 1), ((lon + 360) % 360) / 360 * A.shape[2], indexing="ij"); level = {}
    # the sea at the height of the ice age: 120 m lower (the level used by zenodo 24136563); the other times follow the volume of the ice
    for ka in (21, 18, 16, 14, 12, 10):
        a = np.nan_to_num(A[int(np.abs(when - ka).argmin())]); now = np.nan_to_num(A[0]); low = float(((a - now) * cell).sum() * .917 / 1.028 / 3.61e14); print(ka, 'from the ice volume', round(low)); full = low if ka == 21 else full; low *= -120 / full; low = -abs(low); level[ka] = round(low); thick = nd.map_coordinates(a, [j, i], order=1, mode="grid-wrap"); t0 = nd.map_coordinates(now, [j, i], order=1, mode="grid-wrap")
        ice = sm(20, 160, blur(thick, 1) + 25 * B["n1"]); ice *= 1 - sm(300, 900, t0) * (ice > 0) * .6; q = np.log2(R + 30); col = np.stack([nd.map_coordinates(B["C"][..., c].astype("f4"), [np.clip((np.minimum(T, 25) - B["tb"][0]) / 2, 0, len(B["tb"]) - 1), np.clip((q - B["rb"][0]) / .3, 0, len(B["rb"]) - 1)], order=1) for c in range(3)], -1)
        gy, gx = np.gradient(z); g = np.maximum(np.hypot(gx, gy), 6); dry = np.clip((z - low) / g + .5, 0, 1) * np.clip(-z / g + .5, 0, 1); al = np.maximum(ice, dry); shade = np.clip(light(blur(thick, 1.5) + 40 * B["n1"], 4), .6, 1.2)[..., None]; rgb = col * (1 + .06 * B["n2"][..., None]) * (1 - ice[..., None]) + B["ice"] * shade * ice[..., None]
        al[LAT < -60] *= .9; Image.fromarray((np.clip(np.concatenate([rgb, al[..., None]], -1), 0, 1) * 255 + .5).astype("uint8")).save(OUT / f"ice{ka}.webp", quality=78, method=6)
    json.dump(level, open(P / "work/level.json", "w")); print("sea lower by", level)

if job == "json": # periods, moments and the names of old lands; every date is from the page named in the entry, opened 30 December 2026
    M = plates.Plates(P / "plates/model"); flow = json.load(open(P / "work/flow.json")); level = json.load(open(P / "work/level.json")); w = lambda t: "https://en.wikipedia.org/wiki/" + t.replace(" ", "_"); lgm = -level["21"]
    maps = [{"year": round(-a * 1e6), "file": f"{round(a):03d}.webp", "solid": True, "drawn": True} for a in flow["ages"]] + [{"year": -2580000, "file": None}, {"year": -33000, "file": None}] + [{"year": -k * 1000, "file": f"ice{k}.webp", "sea": level[str(k)], "drawn": True} for k in (21, 18, 16, 14, 12, 10)] + [{"year": -8000, "file": None}]
    span = [("Cambrian", 541, 486.85, "Complex animal life spread quickly in the sea. The land was bare."), ("Ordovician", 486.85, 443.1, "Life was mostly in the sea. The first land plants are known from this time."), ("Silurian", 443.1, 419.62, "Plants with stems and veins began to settle on land."), ("Devonian", 419.62, 358.86, "Plants spread across dry land and formed the first great forests."), ("Carboniferous", 358.86, 298.9, "The continents joined into one, and ice covered the far south."), ("Permian", 298.9, 251.902, "One huge continent, Pangaea. The period ended with the largest known extinction."), ("Triassic", 251.902, 201.4, "Life recovered and the first dinosaurs appeared."), ("Jurassic", 201.4, 143.1, "Dinosaurs ruled the land while Pangaea began to break apart."), ("Cretaceous", 143.1, 66, "The last great age of the dinosaurs. India set off to the north."), ("Paleocene", 66, 56, "The time after the impact. Mammals took the place of the dinosaurs."), ("Eocene", 56, 33.9, "A warm world. India pushed into Asia."), ("Oligocene", 33.9, 23.04, "The long ice age of today began, with ice on Antarctica."), ("Miocene", 23.04, 5.333, "The map comes close to the one we know."), ("Pliocene", 5.333, 2.58, "North and South America were joined by land."), ("Pleistocene", 2.58, .0117, "Ice sheets grew and melted again and again."), ("Holocene", .0117, .0034, "The time since the last ice age.")]
    periods = [{"name": n, "from": round(-a * 1e6), "to": round(-b * 1e6), "text": t, "source": w(n)} for n, a, b, t in span]
    def was(la, lo, t): p = M.back(la, lo, t); return [round(p[0], 1), round(p[1], 1)] if p else None
    mo = [(-538.8e6, "Life in the sea takes many new forms", "A sudden spread of complex animals began. It is called the Cambrian explosion.", None, "Cambrian explosion"), (-470e6, "The first land plants", "The first land plants are known from the Ordovician. The exact time is not certain.", None, "Ordovician"), (-445e6, "The first great extinction", "The first of the five great extinctions happened about 445 million years ago.", None, "Late Ordovician mass extinction"), (-375e6, "Forests cover the land", "During the Devonian, plants spread over dry land and formed large forests. The year is a round one.", None, "Devonian"), (-335e6, "Pangaea comes together", "Gondwana, Euramerica and Siberia joined into one continent.", was(5, 0, 335), "Pangaea"), (-300e6, "Ice over the south", "From about 360 to 255 million years ago large ice sheets lay on land.", None, "Late Paleozoic icehouse"), (-251.902e6, "The great dying", "The largest known extinction of life marks the end of the Permian.", None, "Permian–Triassic extinction event"), (-201.3e6, "Great eruptions where the Atlantic will open", "Lava covered about 11 million square km. After the extinction at this time dinosaurs became the leading land animals.", was(32, -8, 201.3), "Central Atlantic magmatic province"), (-175e6, "Pangaea breaks apart", "The one continent began to split at about this time.", was(30, -12, 175), "Pangaea"), (-100e6, "India sets off", "The Indian plate broke away from the rest of Gondwana and moved north.", was(22, 79, 100), "Indian plate"), (-66.3e6, "The Deccan eruptions", "Lava more than 2 km thick piled up in what is now western India, over some 600,000 to 800,000 years.", was(18.5, 74.5, 66), "Deccan Traps"), (-66.03e6, "The Chicxulub impact", "An asteroid about 10 km wide struck what is now Mexico. The crater is about 200 km wide.", was(21.3, -89.5, 66), "Chicxulub crater"), (-50e6, "India meets Asia", "The collision with Asia raised the Himalayas. The start is debated, the year here is a round one.", was(30, 80, 50), "Himalayas"), (-33.9e6, "Ice returns", "The long ice age that still goes on began about 33.9 million years ago.", [-82.0, 60.0], "Quaternary glaciation"), (-3e6, "Panama joins two continents", "The strip of land formed about 3 million years ago, some studies say earlier. It parted the Atlantic from the Pacific.", [8.8, -79.6], "Isthmus of Panama"), (-2.58e6, "The ice ages begin", "Cold and warm times have followed each other since then.", None, "Quaternary glaciation"), (-2e6, "Homo erectus leaves Africa", "The first human species spread beyond Africa about 2 million years ago.", [27.0, 33.5], "Early human migrations"), (-300000, "Our own species", "Homo sapiens spread within Africa roughly 300,000 years ago.", [5.0, 25.0], "Early human migrations"), (-60000, "People move out of Africa", "People outside Africa today descend mainly from one group that left 70,000 to 50,000 years ago.", [13.0, 43.3], "Recent African origin of modern humans"), (-21000, "The last ice age at its height", f"Ice sheets were at their largest between 26,000 and 20,000 years ago. The sea is drawn {lgm} m lower than today.", None, "Last Glacial Maximum"), (-11700, "The ice melts", "The Holocene, the time we live in, began about 11,700 years ago.", None, "Holocene")]
    moments = [{"year": round(y), "title": a, "text": b, "at": at, "source": w(s)} for y, a, b, at, s in mo]
    lands = [("India", 22, 79, 2400, 0, 200, "India"), ("Africa", 8, 21, 6000, 0, 170, "Africa"), ("South America", -13, -58, 4500, 0, 130, "South America"), ("North America", 45, -100, 5000, 0, 170, "North America"), ("Europe", 51, 22, 3000, 0, 60, "Europe"), ("Asia", 55, 95, 6000, 0, 60, "Asia"), ("Australia", -25, 134, 3800, 0, 130, "Australia"), ("Antarctica", -82, 60, 4500, 0, 130, "Antarctica"), ("Greenland", 73, -41, 1800, 0, 60, "Greenland"), ("Madagascar", -19, 47, 1300, 0, 140, "Madagascar"), ("Pangaea", 8, -4, 8000, 175, 335, "Pangaea"), ("Gondwana", -8, 24, 7000, 335.1, 541, "Gondwana"), ("Laurentia", 52, -95, 4000, 335.1, 541, "Laurentia"), ("Baltica", 58, 32, 2500, 335.1, 541, "Baltica"), ("Siberia", 63, 105, 3000, 335.1, 541, "Siberia (continent)")]
    places = []
    for n, la, lo, k, a, b, wk in lands:
        way = [[round(-t * 1e6), *was(la, lo, t)] for t in sorted({x for x in flow["ages"] if a <= x <= b} | {max(a, 5)}, reverse=True) if was(la, lo, t)]; places.append({"name": n, "wiki": wk, "km": k, "from": round(-b * 1e6), "to": round(-a * 1e6), "way": way})
    json.dump({"note": "Land and sea floor follow the PaleoDEM data. Colours, fine texture and the edges of old ice are drawn.", "maps": maps, "flow": {"file": "img/deep/flow.webp", "rows": flow["rows"], "pairs": flow["pairs"]}, "periods": periods, "moments": moments, "places": places}, open(D / "site/data/past/deep.json", "w"), ensure_ascii=False, separators=(",", ":")); print(len(maps), "maps", [m["title"] for m in moments if m["at"]], lgm)
