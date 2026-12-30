"""City sizes through time: cleaned set of Reba, Reitsma & Seto 2016 (Chandler, Modelski) with UN World Urbanization Prospects from 1975 (zenodo 24134676, CC BY 4.0).
A gap of more than 300 years without a count ends a city; it comes back with its next count. Between two counts the size grows evenly.
usage: past-cities.py <folder with snapshots.csv and places.csv>"""
import csv, json, pathlib, sys
D = pathlib.Path(__file__).resolve().parent.parent; src = pathlib.Path(sys.argv[1]); SAY = {"Vijayanagar": "Vijayanagara", "A Coruna": "A Coruña", "Sao Paulo": "São Paulo", "Bombay": "Mumbai", "Calcutta": "Kolkata", "Madras": "Chennai", "Peking": "Beijing"}
place = {r["place_id"]: r for r in csv.DictReader(open(src / "places.csv", encoding="utf8"))}; runs = {}
for r in csv.DictReader(open(src / "snapshots.csv", encoding="utf8")):
    if r["population"] and float(r["population"]) > 0 and int(r["year"]) <= 2025: runs.setdefault(r["place_id"], []).append((int(r["year"]), round(float(r["population"]) / 1000, 1)))
out = []
for k, s in runs.items():
    p = place.get(k); s.sort(); part = [s[0]]
    if not p or not p["lat"]: continue
    for a, b in zip(s, s[1:] + [(9999, 0)]):
        if b[0] - a[0] > 300: out.append([SAY.get(p["name"], p["name"]), round(float(p["lat"]), 3), round(float(p["lon"]), 3), [v for q in part for v in q]]); part = []
        part.append(b)
f = D / "site/data/past/cities.json"; json.dump({"after": 40, "cities": out}, open(f, "w"), ensure_ascii=False, separators=(",", ":")); print(len(out), f.stat().st_size // 1024, "KB", sorted(((c[3][c[3].index(1500) + 1], c[0]) for c in out if 1500 in c[3][::2]), reverse=True)[:8])
