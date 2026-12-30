"""Plate motions of the PALEOMAP model (Scotese 2016, CC BY 4.0, zenodo 7994000): where a place of today was in the past."""
import math, pathlib, pickle, re, sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw

def quat(lat, lon, deg):
    a, b, h = math.radians(lat), math.radians(lon), math.radians(deg) / 2
    s = math.sin(h); return np.array([math.cos(h), s * math.cos(a) * math.cos(b), s * math.cos(a) * math.sin(b), s * math.sin(a)])
def mul(p, q):
    a, b, c, d = p; e, f, g, h = q
    return np.array([a*e - b*f - c*g - d*h, a*f + b*e + c*h - d*g, a*g - b*h + c*e + d*f, a*h + b*g - c*f + d*e])
def slerp(p, q, t):
    d = float(p @ q)
    if d < 0: q, d = -q, -d
    if d > 1 - 1e-12: return p
    w = math.acos(d); return (math.sin((1 - t) * w) * p + math.sin(t * w) * q) / math.sin(w)
def matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def xyz(lat, lon):
    a, b = np.radians(lat), np.radians(lon); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)
def latlon(v):
    return np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))), np.degrees(np.arctan2(v[..., 1], v[..., 0]))

class Plates:
    W, H = 1440, 720
    def __init__(self, folder):
        folder = pathlib.Path(folder); self.rows = {}
        for line in open(folder / "PALEOMAP_PlateModel.rot", encoding="latin1"):
            t = line.split("!")[0].split()
            if len(t) < 6 or t[0] == "999": continue
            p, age, lat, lon, ang, fix = int(t[0]), *map(float, t[1:5]), int(t[5]); self.rows.setdefault(p, []).append((age, quat(lat, lon, ang), fix))
        self.memo = {}; self.shapes = self._shapes(folder / "PALEOMAP_PlatePolygons.gpml"); self.ids, self.born = self._raster()
    def q(self, p, t):
        """Turn from today's place to the place at t million years ago, or None when the plate is not in the model."""
        if p == 0: return np.array([1., 0, 0, 0])
        k = (p, t)
        if k in self.memo: return self.memo[k]
        r = self.rows.get(p); out = None; self.memo[k] = None
        if r:
            for (a, qa, fa), (b, qb, fb) in zip(r, r[1:]):
                if a <= t <= b and fa == fb and b > a:
                    base = self.q(fa, t); out = None if base is None else mul(base, slerp(qa, qb, (t - a) / (b - a))); break
        self.memo[k] = out; return out
    def _shapes(self, f):
        N = {"p": "http://www.gplates.org/gplates", "g": "http://www.opengis.net/gml"}; out = []
        for m in ET.parse(f).getroot().findall("g:featureMember", N):
            x = m[0]; pid = int(x.find(".//p:reconstructionPlateId//p:value", N).text); tp = [t.text for t in x.findall(".//g:validTime//g:timePosition", N)]
            age = [9999. if "Past" in s else -9999. if "Future" in s else float(s) for s in tp]
            for pl in x.iter("{%s}posList" % N["g"]): out.append((pid, age[0], age[1], np.array(pl.text.split(), float).reshape(-1, 2)))
        return out
    def _raster(self):
        ids = Image.new("I", (self.W, self.H), 0); born = Image.new("F", (self.W, self.H), 0); di, db = ImageDraw.Draw(ids), ImageDraw.Draw(born)
        # younger pieces first, then the old cores on top, so that a place knows the oldest plate it belongs to
        for pid, a, b, s in sorted((s for s in self.shapes if s[1] > 0 and s[2] <= 0), key=lambda s: s[1]):
            lon = np.degrees(np.unwrap(np.radians(s[:, 1]))); lat = s[:, 0]
            if abs(lon[-1] - lon[0]) > 180: lat = np.r_[lat, -90, -90]; lon = np.r_[lon, lon[-1], lon[0]] # goes around the south pole
            for off in (-360, 0, 360):
                q = [((x + off + 180) / 360 * self.W, (90 - y) / 180 * self.H) for x, y in zip(lon, lat)]
                if max(p[0] for p in q) < 0 or min(p[0] for p in q) > self.W: continue
                di.polygon(q, fill=pid); db.polygon(q, fill=float(a))
        return np.array(ids), np.array(born)
    def plate_at(self, lat, lon):
        i = np.clip(((90 - np.asarray(lat)) / 180 * self.H).astype(int), 0, self.H - 1); j = ((np.asarray(lon) + 180) / 360 * self.W).astype(int) % self.W
        return self.ids[i, j], self.born[i, j]
    def back(self, lat, lon, t):
        """Where today's place was t million years ago."""
        p, _ = self.plate_at(lat, lon); q = self.q(int(p), t)
        if q is None: return None
        a, b = latlon(matrix(q) @ xyz(lat, lon)); return float(a), float(b)
    def field(self, t, w, h):
        """For every dot of a w x h map at age t: the plate it is on (0 = none, old sea floor) ."""
        lat = 90 - (np.arange(h) + .5) * 180 / h; lon = -180 + (np.arange(w) + .5) * 360 / w; lo, la = np.meshgrid(lon, lat); P = xyz(la, lo)
        out = np.zeros((h, w), int); age = np.full((h, w), -1.)
        for p in np.unique(self.ids):
            q = self.q(int(p), t) if p else None
            if q is None: continue
            a, b = latlon(P @ matrix(q)); i, bo = self.plate_at(a, b); on = (i == p) & (bo >= t) & (bo > age); out[on] = p; age[on] = bo[on]
        return P, out
