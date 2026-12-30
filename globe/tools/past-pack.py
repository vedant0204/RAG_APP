"""Puts the border maps (site/data/past/map/<year>.webp, written by past-map.py) together, 12 to a file, so the site has fewer files.
The page asks for the file that holds the year it needs: number = place of the year in index.json / 12."""
import base64, json, pathlib
D = pathlib.Path(__file__).parent.parent / "site/data/past/map"; I = json.loads((D / "index.json").read_text()); N = 12; Y = I["years"]
if not (D / f"{Y[0]}.webp").exists(): raise SystemExit("nothing to pack")
for f in D.glob("p*.json"): f.unlink()
for k in range(0, len(Y), N): (D / f"p{k // N}.json").write_text(json.dumps([base64.b64encode((D / f"{y}.webp").read_bytes()).decode() for y in Y[k:k + N]]))
I["pack"] = N; (D / "index.json").write_text(json.dumps(I, ensure_ascii=False, separators=(",", ":")))
for y in Y: (D / f"{y}.webp").unlink()
print(len(Y), "maps in", len(list(D.glob("p*.json"))), "files")
