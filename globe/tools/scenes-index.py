"""Collects the heads of all scenes into one small file for the search box and the time line."""
import json, pathlib
D = pathlib.Path(__file__).parent.parent / "site/data"; out = []
FIRST = ["hiroshima", "sindoor", "rolling-loud", "ww2", "indo-pak", "titanic", "apollo-11", "alexander", "mongol", "war-1971", "berlin-wall", "tsunami-2004"]
for f in sorted((D / "scenes").glob("*.json")):
    s = json.loads(f.read_text()); assert s["id"] == f.stem, f
    out.append({k: s[k] for k in ("id", "title", "kind", "year", "at", "sum")} | {"from": s["from"], "to": s["to"], "words": s.get("words", []), "steps": len(s["steps"]), "secs": round(sum(x.get("ms", 8000) for x in s["steps"]) / 1000)})
out.sort(key=lambda s: (FIRST.index(s["id"]) if s["id"] in FIRST else 99, s["year"]))
(D / "scenes.json").write_text("[\n" + ",\n".join(json.dumps(s, ensure_ascii=False, separators=(",", ":")) for s in out) + "\n]\n"); print(len(out), "scenes")
