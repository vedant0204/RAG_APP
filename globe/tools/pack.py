"""Puts sea lanes, ports and trade together in the two files the page reads."""
import json, pathlib
D = pathlib.Path(__file__).parent.parent / "dl"; OUT = D.parent / "site/data"
C = {c["id"]: n for n, c in enumerate(json.load(open(OUT / "countries.json")))}; G = json.load(open(D / "geo.json")); T = json.load(open(D / "trade_raw.json")); S = json.load(open(D / "sea.json"))
goods, lost = {}, set()
for name, g in T.items():
    rows = []
    for a, b, v, q in g["rows"]:
        if a in C and b in C: rows += [C[a], C[b], v, max(1, round(q / 1000))]
        else: lost |= {x for x in (a, b) if x not in C}
    goods[name] = {"ship": g["ship"], "rows": rows, "total": {C[k]: v for k, v in g["total"].items() if k in C}}
use = {C[k]: v for k, v in G["use"].items() if k in C}
json.dump({"ports": G["ports"], "use": use, "touch": {C[k]: [C[x] for x in v if x in C] for k, v in G["touch"].items() if k in C}, "goods": goods}, open(OUT / "trade.json", "w"), separators=(",", ":"), ensure_ascii=False)
S["nodes"] = [round(x, 2) for x in S["nodes"]]; json.dump(S, open(OUT / "sea.json", "w"), separators=(",", ":"))
json.dump({k: [r for r in g["rows"]] for k, g in T.items()}, open(D / "trade_tonnes.json", "w"))
print("codes without a country on the map:", sorted(lost)); print({p.name: p.stat().st_size for p in OUT.iterdir()})
