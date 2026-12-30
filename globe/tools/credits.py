"""Joins the credit lists of all parts into data/credits.json, which the page shows."""
import json, pathlib
D = pathlib.Path(__file__).parent.parent / "site/data"; out = {}
SHORT = {"sentinel": "Copernicus Sentinel-2", "eox": "Sentinel-2 cloudless by EOX", "spacenet": "SpaceNet", "satellogic": "Satellogic", "ign": "IGN France", "pnoa": "PNOA scne.es", "pdok": "Beeldmateriaal Nederland", "gsi": "GSI Japan", "naip": "USGS, USDA", "gibs": "NASA GIBS"}
for f in ("pictures", "past", "events", "travel"):
    for c in json.loads((D / "credits" / f"{f}.json").read_text()):
        assert c["key"] and c["who"] and c["say"] and c["licence"] and c["url"].startswith("https://"), c
        if c["key"] in out and out[c["key"]]["say"] != c["say"]: out[c["key"]]["say"] += ". " + c["say"]
        out.setdefault(c["key"], {k: c[k] for k in ("key", "who", "say", "licence", "url")} | ({"short": SHORT[c["key"]]} if c["key"] in SHORT else {}))
(D / "credits.json").write_text(json.dumps(list(out.values()), ensure_ascii=False, separators=(",", ":")) + "\n"); print(len(out), "sources")
