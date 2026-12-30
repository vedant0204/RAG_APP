"""Puts the finer pictures of the globe (img/t and img/u, written by tiles.py and tiles2.py) together, four neighbours to a file.
One page may hold 512 files at most. img/t/3_2.webp goes into img/t/p1_1.json as {"3_2": "<base64>"}."""
import base64, collections, json, pathlib
for d in "tu":
    D = pathlib.Path(__file__).parent.parent / "site/img" / d; G = collections.defaultdict(dict)
    for f in sorted(D.glob("*.webp")): q, r = map(int, f.stem.split("_")); G[f"p{q >> 1}_{r >> 1}"][f.stem] = base64.b64encode(f.read_bytes()).decode()
    for k, v in G.items(): (D / f"{k}.json").write_text(json.dumps(v))
    for f in D.glob("*.webp"): f.unlink()
    print(d, sum(map(len, G.values())), "pictures in", len(G), "files")
