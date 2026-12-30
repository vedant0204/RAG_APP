"""Fetches the raw files for flights and airports. Run: python3 -I tools/air-fetch.py RAW_DIR base|wiki|names|sky|sea
base: OurAirports (public domain) and VRS standing data (CC0). names: airline names and codes from Wikidata (CC0).
wiki: destination lists from the airport articles on Wikipedia (CC BY-SA 4.0). sky: aircraft now in the air from adsb.lol (ODbL).
sea: ships in the Baltic now from Fintraffic (CC BY 4.0). Every raw answer is saved as it came."""
import csv, gzip, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
RAW, WHAT = Path(sys.argv[1]), sys.argv[2:]; UA = {"User-Agent": "globe-build/1.0", "Accept-Encoding": "gzip"}

def get(url, data=None, tries=4, extra={}):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={**UA, **extra}), timeout=90) as r:
                b = r.read(); return gzip.decompress(b) if r.headers.get("content-encoding") == "gzip" else b
        except Exception as e:
            print("  again:", url[:90], e, flush=True)
            if n == tries - 1: raise
            time.sleep(max(5 * (n + 1), int((getattr(e, "headers", None) or {}).get("retry-after") or 0) + 2))

def base():
    for d, f in (("oa", "airports.csv"), ("oa", "runways.csv"), ("oa", "countries.csv")): (RAW / d).mkdir(parents=True, exist_ok=True); (RAW / d / f).write_bytes(get("https://davidmegginson.github.io/ourairports-data/" + f))
    (RAW / "vrs").mkdir(exist_ok=True)
    for f in ("routes.csv.gz", "airports.csv.gz"): (RAW / "vrs" / f).write_bytes(get("https://vrs-standing-data.adsb.lol/" + f))

def names():
    q = """SELECT ?a ?aLabel ?icao ?iata ?end ?country ?page WHERE { ?a wdt:P230 ?icao. OPTIONAL{?a wdt:P229 ?iata} OPTIONAL{?a wdt:P576 ?end} OPTIONAL{?a wdt:P17 ?c. ?c wdt:P297 ?country}
      OPTIONAL{?page schema:about ?a; schema:isPartOf <https://en.wikipedia.org/>} SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }"""
    (RAW / "wd").mkdir(exist_ok=True); (RAW / "wd/airlines.json").write_bytes(get("https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q, "format": "json"})))

def wiki():
    """The articles of all airports with airline service, the big ones first. Can be stopped and started again."""
    out = RAW / "wiki"; out.mkdir(exist_ok=True); size = {"large_airport": 0, "medium_airport": 1}; ts = {}; done = set()
    for r in csv.DictReader(open(RAW / "oa/airports.csv", encoding="utf-8")):
        m = re.match(r"https?://en\.(?:m\.)?wikipedia\.org/wiki/([^#?]+)", r["wikipedia_link"])
        if r["scheduled_service"] == "yes" and r["iata_code"] and m: ts[urllib.parse.unquote(m[1]).replace("_", " ")] = size.get(r["type"], 2)
    for f in out.glob("*.json"): d = json.loads(f.read_text()); done |= set(d.get("asked", [])) | set(d["pages"]) | {x["from"] for x in d["redirects"]}
    todo = [t for t in sorted(ts, key=lambda t: (ts[t], t)) if t not in done]; print(len(todo), "to go", flush=True)
    for i in range(0, len(todo), 50): pages(todo[i:i + 50], out / f"n{int(time.time())}.json"); print(i, flush=True); time.sleep(4)

def pages(titles, file, text=True):
    p = {"action": "query", "format": "json", "formatversion": "2", "redirects": "1", "maxlag": "5", "titles": "|".join(titles), **({"prop": "revisions", "rvprop": "content|timestamp", "rvslots": "main"} if text else {})}; got, c, red = {}, {}, []
    while True:
        d = json.loads(get("https://en.wikipedia.org/w/api.php", urllib.parse.urlencode({**p, **c}).encode(), tries=12))
        if "error" in d: print(d["error"]); time.sleep(6); continue
        red += d["query"].get("redirects", []) + d["query"].get("normalized", [])
        for x in d["query"]["pages"]:
            if x.get("revisions"): got[x["title"]] = {"at": x["revisions"][0]["timestamp"], "text": x["revisions"][0]["slots"]["main"]["content"]}
            elif not text and not x.get("missing"): got[x["title"]] = {}
        if "continue" not in d: break
        c = d["continue"]; time.sleep(3)
    file.write_text(json.dumps({"asked": titles, "pages": got, "redirects": red}))

def names2():
    """Where links in the destination lists lead that are not the title of an article we have (written by air-build.py links)."""
    ts = json.loads((RAW / "unknown.json").read_text()); out = RAW / "redirects"; out.mkdir(exist_ok=True)
    for i in range(0, len(ts), 50): pages(ts[i:i + 50], out / f"r{int(time.time())}.json", text=False); print(i, flush=True); time.sleep(4)

TYPES = """A20N A21N A19N A318 A319 A320 A321 A306 A30B A310 A332 A333 A337 A338 A339 A342 A343 A345 A346 A359 A35K A388 A3ST B732 B733 B734 B735 B736 B737 B738 B739 B37M B38M B39M B3XM B712 B742 B744 B748 B752 B753
B762 B763 B764 B772 B773 B77L B77W B778 B779 B788 B789 B78X BCS1 BCS3 E135 E145 E45X E170 E75L E75S E190 E195 E290 E295 CRJ1 CRJ2 CRJ7 CRJ9 CRJX AT43 AT45 AT46 AT72 AT73 AT75 AT76 DH8A DH8B DH8C DH8D MD11 MD82 MD83 MD88 DC10
SU95 C919 AJ27 F70 F100 RJ85 RJ1H B462 B463 SF34 SB20 D328 J328 IL96 IL76 T204 AN24 L410""".split()

def sky():
    """One pass over every airliner type: about 95 calls in two minutes, so all planes are seen at nearly the same moment."""
    out = RAW / "adsb/sky"; out.mkdir(parents=True, exist_ok=True)
    for t in TYPES:
        f = out / f"{t}.json"
        if f.exists(): continue
        try: b = get(f"https://api.adsb.lol/v2/type/{t}", tries=2)
        except Exception as e: print(t, "failed", e); continue
        f.write_bytes(b); d = json.loads(b); print(t, d.get("total"), time.strftime("%H:%M:%S", time.gmtime(d["now"] / 1000)), flush=True); time.sleep(2.2)

def sea():
    out = RAW / "sea"; out.mkdir(exist_ok=True)
    for n in ("locations", "vessels"): (out / f"{n}.json").write_bytes(get(f"https://meri.digitraffic.fi/api/ais/v1/{n}", extra={"Digitraffic-User": "globe-build/1.0"}))

for w in WHAT: {"base": base, "names": names, "wiki": wiki, "names2": names2, "sky": sky, "sea": sea}[w]()
