"""Reads building outlines, building parts, roads and parks for some places from Overture Maps (ODbL).
Only the row groups that touch the wanted boxes are read, over plain HTTPS range requests.
    python3 -I tools/build-fetch.py OUT_DIR [place ...]
The places and boxes stand in tools/build-places.json. The answer is one .jsonl file per place and kind, not kept in the repo."""
import io, json, os, re, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq, requests
from shapely import wkb

HERE = os.path.dirname(os.path.abspath(__file__)); BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); PLACES = json.load(open(os.path.join(HERE, "build-places.json"))); PICK = sys.argv[2:]
net = requests.Session(); net.headers["User-Agent"] = "globe-build/1.0"; net.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=6))

def get(url, a=None, b=None):
    for n in range(6):
        try:
            r = net.get(url, headers={"Range": f"bytes={a}-{b}"} if a is not None else {}, timeout=60)
            if r.status_code in (200, 206): return r.content
        except requests.RequestException: pass
        time.sleep(2 ** n)
    raise SystemExit("cannot read " + url)

def listing(prefix, delim=""):
    return get(f"{BUCKET}?list-type=2&prefix={prefix}&delimiter={delim}&max-keys=1000").decode()

RELEASE = sorted(re.findall(r"release/(\d{4}-\d\d-\d\d\.\d+)/", listing("release/", "/")))[-1]

class Far(io.RawIOBase):
    """A file on the web that can be read in pieces."""
    def __init__(s, url, size): s.url, s.size, s.at, s.hold = url, size, 0, {}
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.at
    def seek(s, o, w=0): s.at = o if w == 0 else s.at + o if w == 1 else s.size + o; return s.at
    def read(s, n=-1):
        if n < 0: n = s.size - s.at
        if n == 0: return b""
        a = s.at; s.at += n
        for (x, y), d in s.hold.items():
            if x <= a and a + n <= y: return d[a - x:a - x + n]
        return get(s.url, a, a + n - 1)

def foot(f):
    """The table of contents of a file, kept on disk so that it is read once."""
    key, size = f; keep = os.path.join(OUT, "foot", key.replace("/", "_")); os.makedirs(os.path.dirname(keep), exist_ok=True)
    if not os.path.exists(keep):
        end = get(BUCKET + key, size - 8, size - 1); n = struct.unpack("<I", end[:4])[0]; open(keep + "~", "wb").write(get(BUCKET + key, size - 8 - n, size - 1)); os.replace(keep + "~", keep)
    return key, size, keep

def boxes(meta):
    """Box of each row group from its statistics."""
    s = {meta.row_group(0).column(i).path_in_schema: i for i in range(meta.num_columns)} if meta.num_row_groups else {}; out = []
    for g in range(meta.num_row_groups):
        r = meta.row_group(g); m = lambda c, k: getattr(r.column(s[c]).statistics, k)
        out.append((m("bbox.xmin", "min"), m("bbox.ymin", "min"), m("bbox.xmax", "max"), m("bbox.ymax", "max")))
    return out

KINDS = {
    "building": ("theme=buildings/type=building", ["id", "geometry", "bbox", "height", "num_floors", "min_height", "subtype", "class", "names", "roof_height", "roof_shape", "has_parts", "is_underground", "sources"]),
    "part": ("theme=buildings/type=building_part", ["id", "geometry", "bbox", "height", "num_floors", "min_height", "building_id", "roof_height", "roof_shape", "is_underground"]),
    "road": ("theme=transportation/type=segment", ["id", "geometry", "bbox", "subtype", "class", "names"]),
    "land": ("theme=base/type=land_use", ["id", "geometry", "bbox", "subtype", "class", "names"]),
}

def main():
    want = {k: p for k, p in PLACES.items() if not PICK or k in PICK}
    for kind, (path, cols) in KINDS.items():
        todo = {k: p for k, p in want.items() if not os.path.exists(os.path.join(OUT, f"{k}.{kind}.jsonl"))}
        if not todo: continue
        x = listing(f"release/{RELEASE}/{path}/"); files = [(k, int(n)) for k, n in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x)]
        hits = []
        with ThreadPoolExecutor(6) as pool:
            for key, size, keep in pool.map(foot, files):
                meta = pq.read_metadata(keep)
                for g, b in enumerate(boxes(meta)):
                    for k, p in todo.items():
                        w = p["box"]
                        if b[0] < w[2] and b[2] > w[0] and b[1] < w[3] and b[3] > w[1]: hits.append((key, size, keep, g, k))
        print(kind, RELEASE, len(files), "files;", len({h[:4] for h in hits}), "row groups to read", flush=True)
        rows = {k: [] for k in todo}; jobs = {}
        for key, size, keep, g, k in hits: jobs.setdefault((key, size, keep, g), []).append(k)
        def job(j):
            (key, size, keep, g), ks = j; meta = pq.read_metadata(keep); far = Far(BUCKET + key, size); names = {c.split(".")[0] for c in (meta.schema.column(i).path for i in range(meta.num_columns))}
            r = meta.row_group(g); use = [r.column(i) for i in range(meta.num_columns) if r.column(i).path_in_schema.split(".")[0] in cols]
            for c in use: # fetch each column in one piece
                a = c.dictionary_page_offset or c.data_page_offset; a = min(a, c.data_page_offset); far.hold[(a, a + c.total_compressed_size)] = get(BUCKET + key, a, a + c.total_compressed_size - 1)
            t = pq.ParquetFile(far, metadata=meta).read_row_group(g, columns=[c for c in cols if c in names]); bb = t.column("bbox").combine_chunks(); q = [bb.field(n).to_numpy(zero_copy_only=False) for n in ("xmin", "ymin", "xmax", "ymax")]; out = []
            for k in ks:
                w = todo[k]["box"]; on = ((q[0] < w[2]) & (q[2] > w[0]) & (q[1] < w[3]) & (q[3] > w[1])).nonzero()[0]
                if not len(on): continue
                for d in t.take(on).to_pylist():
                    d.pop("bbox"); ge = wkb.loads(d.pop("geometry")); d["g"] = json.loads(json.dumps(ge.__geo_interface__)); n = d.get("names"); d["name"] = (n or {}).get("primary"); d["en"] = dict((n or {}).get("common") or []).get("en"); d.pop("names", None)
                    if d.get("sources"): d["src"] = sorted({s["dataset"] for s in d["sources"]})
                    d.pop("sources", None); out.append((k, {a: b for a, b in d.items() if b not in (None, False)}))
            return out
        with ThreadPoolExecutor(4) as pool:
            for out in pool.map(job, jobs.items()):
                for k, d in out: rows[k].append(d)
        for k, v in rows.items():
            f = os.path.join(OUT, f"{k}.{kind}.jsonl"); open(f + "~", "w").write("\n".join(json.dumps(d, separators=(",", ":"), ensure_ascii=False, default=str) for d in v)); os.replace(f + "~", f); print(" ", k, len(v), flush=True)
    json.dump({"release": RELEASE}, open(os.path.join(OUT, "release.json"), "w"))

main()
