"""The world's sea lanes as a small graph, with the 28 straits that ships squeeze through marked on it."""
import json, math, pathlib, collections
D = pathlib.Path(__file__).parent.parent / "dl"; ns = {}; exec((D / "srx/searoute/data/marnet_dict.py").read_text(), ns); E = ns["edge_list"]
wrap = lambda x: (x + 180) % 360 - 180
def km(a, b):
    p, q = math.radians(a[1]), math.radians(b[1]); h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 12742 * math.asin(min(1, math.sqrt(h)))
ids, nodes, edges = {}, [], {}
def node(p):
    k = (round(wrap(p[0]), 3), round(p[1], 3)); k = (180.0 if k[0] == -180.0 else k[0], k[1])
    if k not in ids: ids[k] = len(nodes); nodes.append(k)
    return ids[k]
for a, nb in E.items():
    for b, w in nb.items():
        i, j = node(a), node(b)
        if i == j or w.get("passage") in ("northwest", "don-volga"): continue
        edges[(min(i, j), max(i, j))] = w.get("passage", "")
# how near an edge must come to the middle of a strait to count as going through it (km)
R = {"Strait of Hormuz": 60, "Suez Canal": 40, "Panama Canal": 40, "Bab el-Mandeb Strait": 40, "Malacca Strait": 90, "Bosporus Strait": 40, "Taiwan Strait": 130, "Luzon Strait": 230, "Korea Strait": 150,
     "Gibraltar Strait": 40, "Dover Strait": 60, "Oresund Strait": 130, "Cape of Good Hope": 700, "Magellan Strait": 900, "Sunda Strait": 50, "Lombok Strait": 60, "Makassar Strait": 170, "Tsugaru Strait": 60, "Yucatan Channel": 130,
     "Windward Passage": 80, "Mona Passage": 80, "Torres Strait": 120, "Ombai Strait": 90, "Mindoro Strait": 90, "Balabac Strait": 90, "Bohai Strait": 90, "Kerch Strait": 50, "Bering Strait": 120}
S = json.load(open(D / "pw_choke.json")); gates = {}
def near(p, a, b):  # distance from p to the stretch a-b on a flat local map, km
    c = math.cos(math.radians(p[1])); X = lambda q: (wrap(q[0] - p[0]) * 111.2 * c, (q[1] - p[1]) * 111.2); (x1, y1), (x2, y2) = X(a), X(b); dx, dy = x2 - x1, y2 - y1
    if abs(dx) > 9000: return 1e9
    t = max(0, min(1, -(x1 * dx + y1 * dy) / ((dx * dx + dy * dy) or 1))); return math.hypot(x1 + t * dx, y1 + t * dy)
for s in S:
    p = (s["lon"], s["lat"]); n = s["portname"]
    gates[n] = [k for k in edges if min(near(p, nodes[k[0]], nodes[k[1]]), 1e9) <= R[n] and km(p, nodes[k[0]]) < 3500]
    print(f"{n:24} {len(gates[n]):4} edges; label {collections.Counter(edges[k] for k in gates[n]).most_common(2)}")
if __name__ == "__main__":
    order = list(edges); at = {k: i for i, k in enumerate(order)}
    json.dump({"nodes": [c for p in nodes for c in p], "edges": [c for k in order for c in k], "gates": [{"name": s["portname"], "lat": round(s["lat"], 3), "lon": round(s["lon"], 3), "edges": [at[k] for k in gates[s["portname"]]]} for s in S]}, open(D / "sea.json", "w"), separators=(",", ":"))
    print(len(nodes), "nodes", len(edges), "edges", (D / "sea.json").stat().st_size)
