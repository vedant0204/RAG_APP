"""World trade in 2024 (CEPII BACI), cut down to goods that travel by sea and matter to daily life."""
import pandas as pd, pathlib, json
D = pathlib.Path(__file__).parent.parent / "dl/baci"
def between(a, b): return lambda k: (k >= a) & (k <= b)
GOODS = {  # name: (customs codes, kind of ship)
 "Cooking gas (LPG)": ([271112, 271113, 271114, 271119], "tanker"), "Crude oil": ([270900], "tanker"), "Petrol and diesel": ([271000], "tanker"),
 "Natural gas (LNG)": ([271111], "tanker"), "Coal": (between(270100, 270199), "dry_bulk"), "Fertiliser": (between(310000, 319999), "dry_bulk"),
 "Wheat": (between(100100, 100199), "dry_bulk"), "Rice": (between(100600, 100699), "dry_bulk"), "Maize": (between(100500, 100599), "dry_bulk"),
 "Soybeans": (between(120100, 120199), "dry_bulk"), "Cooking oil": (between(150700, 151599), "tanker"), "Iron ore": (between(260100, 260199), "dry_bulk"),
 "Copper": ([*range(260300, 260400), *range(740300, 740400)], "dry_bulk"), "Steel": (between(720600, 722999), "general_cargo"), "Plastics": (between(390100, 391499), "container"),
 "Cars": (between(870300, 870399), "roro"), "Clothes": (between(610000, 629999), "container"),
}
def main():
    d = pd.read_csv(D / "BACI_HS22_Y2024_V202601.csv", dtype={"i": "int16", "j": "int16", "k": "int32", "v": "float32"}, usecols=list("ijkvq")); d["q"] = pd.to_numeric(d.q, errors="coerce").fillna(0)
    c = pd.read_csv(D / "country_codes_V202601.csv", keep_default_na=False); iso = {**dict(zip(c.country_code, c.country_iso3)), 490: "TWN"}; out = {}
    for name, (codes, ship) in GOODS.items():
        m = d[codes(d.k)] if callable(codes) else d[d.k.isin(codes)]
        g = m.groupby(["i", "j"], as_index=False)[["v", "q"]].sum(); g["share"] = g.v / g.groupby("j").v.transform("sum")
        keep = g[(g.share >= .004) & (g.v >= 50)]  # thousand dollars
        out[name] = {"ship": ship, "rows": [[iso[a], iso[b], round(float(v)), round(float(q))] for a, b, v, q in keep[["i", "j", "v", "q"]].itertuples(index=False)]}
        tot = g.groupby("j").v.sum(); out[name]["total"] = {iso[k]: round(float(v)) for k, v in tot.items() if v >= 50}
        print(f"{name:20} pairs {len(g):6} kept {len(keep):5} value kept {keep.v.sum() / g.v.sum():.3f}  world ${g.v.sum() / 1e6:.0f}bn")
    json.dump(out, open(D.parent / "trade_raw.json", "w"))
    x = pd.DataFrame(out["Cooking gas (LPG)"]["rows"], columns=["from", "to", "v", "t"]); i = x[x.to == "IND"].sort_values("v", ascending=False); print(i.assign(p=(i.v / i.v.sum() * 100).round(1)).head(9).to_string())
main()
