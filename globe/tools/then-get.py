"""Downloads what the past needs: events from Wikidata (CC0) and their first sentences from English Wikipedia (CC BY-SA 4.0).
Steps, run in this order:  harvest  more  details  wikitext  latest  places  (each keeps what it already has, so it can be stopped and started again)
Raw files go to the folder given by THEN_RAW. Nothing here is shipped; then-build.py makes the small files the page loads."""
import csv, io, json, os, pathlib, re, sys, time
import requests
RAW = pathlib.Path(os.environ.get("THEN_RAW", "/tmp/then")); RAW.mkdir(parents=True, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "globe-build/1.0"
def load(name, other): f = RAW / name; return json.loads(f.read_text()) if f.exists() else other
def save(name, d): f = RAW / (name + ".new"); f.write_text(json.dumps(d, ensure_ascii=False)); f.replace(RAW / name)
def sparql(q, tries=6):
    for n in range(tries):
        try:
            r = S.post("https://query.wikidata.org/sparql", data={"query": q}, headers={"Accept": "text/csv"}, timeout=90)
            if r.status_code == 200 and "java.util.concurrent.TimeoutException" not in r.text: return list(csv.DictReader(io.StringIO(r.text)))
            wait = int(r.headers.get("retry-after") or 0) or 5 * (n + 1); print("  sparql", r.status_code, r.text[:90].replace("\n", " "), "waiting", wait, flush=True)
        except requests.RequestException as e: wait = 5 * (n + 1); print("  sparql", type(e).__name__, flush=True)
        time.sleep(min(wait, 90))
    raise SystemExit("query failed: " + q[:300])
q_ = lambda u: u.rsplit("/", 1)[-1]
# name of the group -> (Wikidata class, fewest Wikipedia languages). Many small questions, one group at a time.
GROUPS = dict(
    battle=("Q178561", 2), siege=("Q188055", 2), war=("Q198", 2), conflict=("Q350604", 3), operation=("Q645883", 3), campaign=("Q831663", 2), airraid=("Q2380335", 2), treaty=("Q131569", 3),
    revolution=("Q10931", 2), rebellion=("Q124734", 2), coup=("Q45382", 2), protest=("Q273120", 3), riot=("Q124757", 2), strike=("Q49776", 3),
    massacre=("Q3199915", 2), genocide=("Q41397", 2), assassination=("Q3882219", 2), terror=("Q2223653", 2), shooting=("Q21480300", 3), bombing=("Q18493502", 2), kidnapping=("Q318296", 3), hijack=("Q898712", 3),
    quake=("Q7944", 2), eruption=("Q7692360", 2), tsunami=("Q8070", 2), cyclone=("Q8092", 3), flood=("Q8068", 2), famine=("Q168247", 2), epidemic=("Q44512", 2), pandemic=("Q12184", 2), landslide=("Q167903", 2), avalanche=("Q7935", 2), heat=("Q215864", 3),
    disaster=("Q3839081", 2), air=("Q744913", 3), train=("Q1078765", 2), shipwrecking=("Q906512", 2), shipwreck=("Q852190", 3), fire=("Q168983", 2), explosion=("Q179057", 2), spill=("Q220187", 2), atom=("Q15725976", 2), nuke=("Q210112", 3),
    spaceflight=("Q5916", 6), mission=("Q2133344", 6), launch=("Q797476", 3), expedition=("Q2401485", 3), discovery=("Q12772819", 3),
    fair=("Q172754", 3), concert=("Q182832", 5), festival=("Q868557", 10), election=("Q40231", 8), referendum=("Q43109", 6), summit=("Q1072326", 5), conference=("Q625994", 5), council=("Q51645", 3), trial=("Q8016240", 4), coronation=("Q209715", 2), wedding=("Q49836", 3),
    history=("Q13418847", 3))
SPECIAL = dict(
    launched="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P619 []; wikibase:sitelinks ?s FILTER(?s>=8) }",
    sunk="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P31/wdt:P279* wd:Q11446; wdt:P793 ?x; wikibase:sitelinks ?s FILTER(?s>=10) VALUES ?x { wd:Q906512 wd:Q30880545 } }",
    placed="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P585 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=6) }",
    placed2="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P580 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=12) }",
    located="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P585 []; wdt:P276 []; wikibase:sitelinks ?s FILTER(?s>=12) }",
    located2="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P580 []; wdt:P276 []; wikibase:sitelinks ?s FILTER(?s>=20) }",
    game="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P3450 ?c; wikibase:sitelinks ?s FILTER(?s>=6) VALUES ?c { wd:Q19317 wd:Q159821 wd:Q82414 wd:Q192202 wd:Q979298 wd:Q16640 wd:Q178750 wd:Q83145 wd:Q157894 wd:Q260858 wd:Q483463 wd:Q178340 wd:Q230186 wd:Q391394 wd:Q3327913 wd:Q19323 wd:Q186196 wd:Q32096 wd:Q190042 wd:Q1580299 wd:Q2866609 } }",
    final="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P31/wdt:P279* wd:Q1366722; wikibase:sitelinks ?s FILTER(?s>=12) }",
    city="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P31/wdt:P279* wd:Q515; wdt:P571 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=70) }",
    capital="SELECT DISTINCT ?e ?s WHERE { ?c wdt:P31 wd:Q3624078; wdt:P36 ?e. ?e wdt:P571 []; wikibase:sitelinks ?s }",
    ancient="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P31/wdt:P279* wd:Q15661340; wdt:P571 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=20) }",
    made="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P571 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=35) }",
    opened="SELECT DISTINCT ?e ?s WHERE { ?e wdt:P1619 []; wdt:P625 []; wikibase:sitelinks ?s FILTER(?s>=15) }")
def harvest():
    got = load("harvest.json", {}); todo = {k: f"SELECT DISTINCT ?e ?s WHERE {{ ?e wdt:P31/wdt:P279* wd:{c}; wikibase:sitelinks ?s FILTER(?s>={n}) }}" for k, (c, n) in GROUPS.items()} | SPECIAL
    for k, q in todo.items():
        if k in got: continue
        t = time.time(); got[k] = {q_(r["e"]): int(r["s"]) for r in sparql(q)}; print(k, len(got[k]), round(time.time() - t, 1), flush=True); save("harvest.json", got); time.sleep(.5)
    print(len({e for v in got.values() for e in v}), "things in all")
WHEN = dict(at="P585", start="P580", end="P582", made="P571", opened="P1619", launched="P619", gone="P576", landed="P620")
def batches(name, ids, size, ask):
    """Runs one question for many things, `size` at a time, and remembers which were done."""
    got = load(name, {}); todo = [i for i in ids if i not in got]; print(name, len(got), "known,", len(todo), "to ask", flush=True); t = time.time()
    for n in range(0, len(todo), size):
        part = todo[n:n + size]; new = {i: {} for i in part}; ask(part, new); got |= new
        if n // size % 12 == 11: save(name, got); print(" ", n + size, round(time.time() - t), "s", flush=True)
        time.sleep(.2)
    save(name, got); return got
def details():
    """Kind, dates with their precision, and the English article of every candidate."""
    h = load("harvest.json", {}); extra = load("extra.json", []); ids = sorted({e for v in h.values() for e in v} | set(extra), key=lambda e: int(e[1:]))
    def ask(part, new):
        v = " ".join("wd:" + i for i in part)
        for r in sparql(f'SELECT ?e ?c WHERE {{ VALUES ?e {{ {v} }} ?e wdt:P31 ?c }}'): new[q_(r["e"])].setdefault("is", []).append(q_(r["c"]))
        for r in sparql(f'SELECT ?e ?n ?s ?l WHERE {{ VALUES ?e {{ {v} }} ?e wikibase:sitelinks ?s. OPTIONAL {{ ?a schema:about ?e; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?n }} OPTIONAL {{ ?e rdfs:label ?l FILTER(LANG(?l)="en") }} }}'): new[q_(r["e"])] |= {"wiki": r["n"], "s": int(r["s"]), "name": r["l"]}
        u = " ".join(f'(p:{p} psv:{p} "{k}")' for k, p in WHEN.items())
        for r in sparql(f'SELECT ?e ?k ?t ?p ?m ?r WHERE {{ VALUES ?e {{ {v} }} VALUES (?a ?b ?k) {{ {u} }} ?e ?a ?x. ?x ?b ?n; wikibase:rank ?r. ?n wikibase:timeValue ?t; wikibase:timePrecision ?p; wikibase:timeCalendarModel ?m }}'):
            if r["r"].endswith("DeprecatedRank"): continue
            new[q_(r["e"])].setdefault("when", []).append([r["k"], r["t"], int(r["p"]), "j" if r["m"].endswith("Q1985786") else "g", int(r["r"].endswith("PreferredRank"))])
    batches("details.json", ids, 500, ask)
def wiki(params, tries=40):
    """One question to English Wikipedia; when told to slow down it waits as long as it was told."""
    for n in range(tries):
        try:
            r = S.post("https://en.wikipedia.org/w/api.php", data={"format": "json", "formatversion": "2", "action": "query", **params}, timeout=60)
            if r.status_code == 200: return r.json()
            wait = int(r.headers.get("retry-after") or 0) or 10 * (n + 1); print("  wikipedia", r.status_code, "waiting", wait, flush=True)
        except (requests.RequestException, ValueError) as e: wait = 5 * (n + 1); print("  wikipedia", type(e).__name__, flush=True)
        time.sleep(min(wait, 120) + 1)
    raise SystemExit("Wikipedia does not answer")
def more():
    """Finds the Wikidata number of every article named in then-more.py, and of the places it names."""
    import importlib.util; sp = importlib.util.spec_from_file_location("more", pathlib.Path(__file__).with_name("then-more.py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    names = set()
    for part in m.PARTS:
        for l in part.strip().split("\n"): b = l.split(" | "); names.add(b[0].strip()); names |= {x.split("=", 1)[1].strip() for x in (b[1].split(" ; ") if len(b) > 1 else []) if x.startswith("p=")}
    names |= set(m.AT.values()); got = load("titles.json", {}); todo = sorted(names - set(got)); print(len(todo), "titles to look up")
    for n in range(0, len(todo), 50):
        d = wiki({"titles": "|".join(todo[n:n + 50]), "redirects": "1", "prop": "pageprops|coordinates", "ppprop": "wikibase_item|disambiguation", "colimit": "max"})["query"]; to = {x["from"]: x["to"] for k in ("normalized", "redirects") for x in d.get(k, [])}; pages = {p["title"]: p for p in d["pages"]}
        for t in todo[n:n + 50]:
            u = t
            for _ in range(3): u = to.get(u, u)
            p = pages.get(u, {}); c = (p.get("coordinates") or [{}])[0]; got[t] = {"wiki": u, "id": p.get("pageprops", {}).get("wikibase_item"), "dis": "disambiguation" in p.get("pageprops", {}), "at": [c["lat"], c["lon"]] if c else None, "missing": bool(p.get("missing", not p))}
        save("titles.json", got); time.sleep(1)
    print("no article:", [t for t in sorted(names) if got[t]["missing"]]); print("many meanings:", [t for t in sorted(names) if got[t]["dis"]]); print("no number:", [t for t in sorted(names) if not got[t]["id"] and not got[t]["missing"]])
    save("extra.json", sorted({g["id"] for g in got.values() if g["id"]}))
# single kinds of thing that are let in from the wide questions ("placed", "located"): most of those answers are tennis and film prizes
ALSO = {q: n for n, qs in {3: "Q3002150 Q750215 Q12890393 Q180684 Q24871403 Q1309431 Q3149875 Q171558 Q208383 Q1464916 Q135010 Q3002772 Q1227249 Q5791104 Q766875 Q154278 Q486775 Q2406205 Q61039291 Q109217482 Q2252077 Q473853 Q175331 Q837556 Q1174599 Q5510053 Q207628", 8: "Q13418847 Q1190554 Q3030513 Q88178910 Q81672 Q17164849 Q8081 Q7884274 Q2727213 Q130192067 Q27889498 Q60186 Q3010369 Q321839", 15: "Q132821 Q149086 Q16738832 Q4 Q201676 Q934744 Q192909 Q110288240 Q111161 Q49773 Q3240715",
    20: "Q32096 Q12708896 Q80716240 Q59658968 Q135976384 Q137592217 Q3327913 Q121909180 Q106043413 Q107540719 Q178750 Q3241045 Q2761147"}.items() for q in qs.split()}
WIDE = ("placed", "placed2", "located", "located2", "history"); BUILT = ("made", "opened"); PLACES = ("city", "capital", "ancient")
def classes():
    """All kinds of building, and the kinds that are too common to be history."""
    got = {k: [q_(r["c"]) for r in sparql(f"SELECT DISTINCT ?c WHERE {{ ?c wdt:P279* wd:{q} }}")] for k, q in dict(structure="Q811979", settlement="Q486972", stop="Q719456", stadium="Q483110", port="Q1248784", road="Q34442", school="Q2385804", ship="Q11446", site="Q839954", prison="Q40357").items()}; print({k: len(v) for k, v in got.items()}); save("classes.json", got); return got
def chosen():
    """Every candidate worth asking more about, with the groups it was found in."""
    h = load("harvest.json", {}); d = load("details.json", {}); extra = set(load("extra.json", [])); C = {k: set(v) for k, v in (load("classes.json", None) or classes()).items()}; of = {}
    for k, v in h.items():
        for e in v: of.setdefault(e, []).append(k)
    out = {}
    def keep(e, g, x, kinds, s):
        if not (x.get("when") or {"sunk", "shipwreck"} & set(g)) or "Q13406463" in kinds or not (x.get("name") or x.get("wiki")): return False
        if any(k not in WIDE + BUILT for k in g) or any(s >= ALSO[k] for k in kinds if k in ALSO): return True
        return any(k in BUILT for k in g) and bool(kinds & (C["structure"] | C["site"])) and not kinds & (C["settlement"] | C["stop"] | C["school"]) and s >= (55 if kinds & (C["stadium"] | C["port"]) else 40 if "opened" not in g else 28)
    for e in set(of) | extra:
        x = d.get(e, {}); g = of.get(e, [])
        if keep(e, g, x, set(x.get("is", [])), x.get("s", 0)): out[e] = g
        elif e in extra: out[e] = ["extra"]
    return out
def places():
    c = chosen(); ids = sorted(c, key=lambda e: int(e[1:])); print(len(ids), "chosen")
    def ask(part, new):
        v = " ".join("wd:" + i for i in part)
        for r in sparql(f"SELECT ?e ?a ?b ?r WHERE {{ VALUES ?e {{ {v} }} ?e p:P625 ?x. ?x psv:P625 ?n; wikibase:rank ?r. ?n wikibase:geoLatitude ?a; wikibase:geoLongitude ?b; wikibase:geoGlobe wd:Q2 }}"):
            if not r["r"].endswith("DeprecatedRank"): new[q_(r["e"])].setdefault("at", []).append([round(float(r["a"]), 4), round(float(r["b"]), 4), int(r["r"].endswith("PreferredRank"))])
        u = " ".join(f'(wdt:{p} "{p}")' for p in ("P276", "P131", "P17", "P361", "P710", "P1427", "P1444", "P4155"))
        for r in sparql(f"SELECT ?e ?k ?o WHERE {{ VALUES ?e {{ {v} }} VALUES (?p ?k) {{ {u} }} ?e ?p ?o }}"):
            if "/Q" in r["o"]: new[q_(r["e"])].setdefault(r["k"], []).append(q_(r["o"]))
        for r in sparql(f'SELECT ?e ?l WHERE {{ VALUES ?e {{ {v} }} ?e skos:altLabel ?l FILTER(LANG(?l)="en") }}'): new[q_(r["e"])].setdefault("also", []).append(r["l"])
        for r in sparql(f'SELECT ?e ?l WHERE {{ VALUES ?e {{ {v} }} ?e schema:description ?l FILTER(LANG(?l)="en") }}'): new[q_(r["e"])]["say"] = r["l"]
    got = batches("places.json", ids, 500, ask)
    ships = [e for e in ids if set(c[e]) & {"sunk", "shipwreck"}]
    def lost(part, new):
        v = " ".join("wd:" + i for i in part)
        for r in sparql(f"SELECT ?e ?v ?t ?p ?m ?a ?o WHERE {{ VALUES ?e {{ {v} }} ?e p:P793 ?x. ?x ps:P793 ?v. OPTIONAL {{ ?x pqv:P585 ?n. ?n wikibase:timeValue ?t; wikibase:timePrecision ?p; wikibase:timeCalendarModel ?m }} OPTIONAL {{ ?x pq:P625 ?a }} OPTIONAL {{ ?x pq:P276 ?o }} }}"): new[q_(r["e"])].setdefault("did", []).append([q_(r["v"]), r["t"], r["p"], "j" if r["m"].endswith("Q1985786") else "g", r["a"], q_(r["o"]) if r["o"] else ""])
    batches("ships.json", ships, 400, lost)
    where = sorted({p for e in ids for k in ("P276", "P131", "P17", "P1427", "P1444") for p in got[e].get(k, [])} | {s[5] for v in load("ships.json", {}).values() for s in v.get("did", []) if s[5]} | {t["id"] for t in load("titles.json", {}).values() if t["id"]})
    def spot(part, new):
        v = " ".join("wd:" + i for i in part)
        for r in sparql(f"SELECT ?e ?l ?a ?b ?s WHERE {{ VALUES ?e {{ {v} }} OPTIONAL {{ ?e rdfs:label ?l FILTER(LANG(?l)='en') }} OPTIONAL {{ ?e p:P625/psv:P625 ?n. ?n wikibase:geoLatitude ?a; wikibase:geoLongitude ?b; wikibase:geoGlobe wd:Q2 }} ?e wikibase:sitelinks ?s }}"):
            x = new[q_(r["e"])]; x["name"] = r["l"]; x["s"] = int(r["s"])
            if r["a"] and "at" not in x: x["at"] = [round(float(r["a"]), 4), round(float(r["b"]), 4)]
        for r in sparql(f"SELECT ?e ?k ?o WHERE {{ VALUES ?e {{ {v} }} VALUES (?p ?k) {{ (wdt:P17 'P17') (wdt:P31 'is') (wdt:P36 'P36') (wdt:P131 'P131') }} ?e ?p ?o }}"):
            if "/Q" in r["o"]: new[q_(r["e"])].setdefault(r["k"], []).append(q_(r["o"]))
    w = batches("where.json", where, 400, spot); caps = sorted({c for v in w.values() for c in v.get("P36", [])}); batches("where.json", caps, 400, spot)
HF = "https://huggingface.co/datasets/wikimedia/structured-wikipedia/resolve/main/enwiki/data/enwiki_namespace_0_{}.parquet"
def ranged(url, a, b):
    for n in range(10):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "globe-build/1.0"}, timeout=120)
            if r.status_code == 206: return r
            if r.status_code in (401, 403): return None  # the signed address has run out
            wait = int(r.headers.get("retry-after") or 0) or 10 * (n + 1)
        except requests.RequestException: wait = 5 * (n + 1)
        time.sleep(min(wait, 90))
    raise SystemExit("no answer")
def flatbox(b, out, deep=0):
    """An infobox as plain lines: name: value."""
    for x in b or []:
        if x.get("name") and x.get("value"): out.append(f'{x["name"]}: {x["value"]}'[:300])
        elif x.get("type") == "section" and x.get("name"): out.append("# " + x["name"][:80])
        if deep < 6: flatbox(x.get("has_parts"), out, deep + 1)
    return out
def shard(n):
    """The first paragraph, short description and infobox of every candidate, from one file of Wikimedia's own dataset (13 May 2026).
    Only the columns that are needed are read: about 65 MB of 440."""
    import pyarrow as pa, pyarrow.parquet as pq
    f = RAW / "wiki" / f"{n}.jsonl"
    if f.exists(): return
    f.parent.mkdir(exist_ok=True); want = {e for v in load("harvest.json", {}).values() for e in v} | set(load("extra.json", [])); url = HF.format(n); real = None; COL = ["abstract", "description", "infoboxes", "main_entity", "name"]; rows = []; blobs = {}
    def part(a, b):
        nonlocal real
        for _ in range(4):
            r = ranged(real or url, a, b)
            if r is not None: real = r.url; return r
            real = None
        raise SystemExit("no answer")
    size = int(part(0, 1).headers["Content-Range"].split("/")[1]); tail = part(size - 3_000_000, size).content; blobs[size - 3_000_000] = tail
    class View(io.RawIOBase):
        pos = 0
        def readable(s): return True
        def seekable(s): return True
        def tell(s): return s.pos
        def seek(s, o, w=0): s.pos = o if w == 0 else s.pos + o if w == 1 else size + o; return s.pos
        def read(s, k=-1):
            k = size - s.pos if k < 0 else k
            for a, d in blobs.items():
                if a <= s.pos and s.pos + k <= a + len(d): out = d[s.pos - a:s.pos - a + k]; s.pos += k; return out
            out = part(s.pos, s.pos + k).content; s.pos += k; return out
    pf = pq.ParquetFile(pa.PythonFile(View(), "r"), pre_buffer=False)
    for g in range(pf.metadata.num_row_groups):
        m = pf.metadata.row_group(g); at = [(m.column(i).dictionary_page_offset or m.column(i).data_page_offset, m.column(i).total_compressed_size) for i in range(m.num_columns) if m.column(i).path_in_schema.split(".")[0] in COL]; a, b = min(x for x, _ in at), max(x + y for x, y in at)
        for k in [k for k in blobs if k != size - 3_000_000]: del blobs[k]
        if a < size - 3_000_000: blobs[a] = part(a, b).content
        ids = pf.read_row_group(g, columns=["main_entity"]).column(0).to_pylist(); hit = [i for i, x in enumerate(ids) if x and x.get("identifier") in want]
        if not hit: continue
        t = pf.read_row_group(g, columns=COL).take(hit)
        for r in t.to_pylist():
            box = r["infoboxes"]; box = json.loads(box) if isinstance(box, str) else box
            rows.append({"id": r["main_entity"]["identifier"], "wiki": r["name"], "about": r["description"], "text": (r["abstract"] or "")[:1500], "box": flatbox(box, [])[:60]})
    f.with_suffix(".new").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); f.with_suffix(".new").replace(f); print(n, len(rows), flush=True)
def wikitext():
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(3) as p: list(p.map(shard, range(86)))
def latest():
    """What the snapshot does not have: the whole article behind every date in then-more.py, and the first lines of articles the snapshot lacks (need.json, written by then-build.py)."""
    import importlib.util; sp = importlib.util.spec_from_file_location("more", pathlib.Path(__file__).with_name("then-more.py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); T = load("titles.json", {})
    pages = sorted({T[l.split(" | ")[0].strip()]["wiki"] for part in m.PARTS for l in part.strip().split("\n") if re.search(r"\bd=", l)}); full = load("full.json", {}); todo = [p for p in pages if p not in full]; print(len(todo), "whole articles to read")
    for n in range(0, len(todo), 25):
        q = {"titles": "|".join(todo[n:n + 25]), "prop": "revisions", "rvprop": "content", "rvslots": "main"}; more = {}
        while True:
            d = wiki(q | more)
            for p in d["query"]["pages"]:
                if p.get("revisions"): full[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
            more = d.get("continue") or {}
            if not more: break
            time.sleep(2)
        save("full.json", full); time.sleep(2)
    got = load("latest.json", {}); need = [n for n in load("need.json", []) if n[1] not in got][:int(sys.argv[2]) if len(sys.argv) > 2 else 400]; print(len(need), "first lines to read")
    for n in range(0, len(need), 20):
        part = need[n:n + 20]; q = {"titles": "|".join(x[2] for x in part), "redirects": "1", "prop": "extracts|description", "exintro": "1", "explaintext": "1", "exlimit": "max"}; more = {}; pages = {}; to = {}
        while True:
            d = wiki(q | more); to |= {x["from"]: x["to"] for k in ("normalized", "redirects") for x in d["query"].get(k, [])}
            for p in d["query"]["pages"]: pages.setdefault(p["title"], {}).update({k: v for k, v in p.items() if v})
            more = d.get("continue") or {}
            if not more: break
            time.sleep(1)
        for s, e, t in part: u = to.get(t, t); u = to.get(u, u); p = pages.get(u, {}); got[e] = {"wiki": u, "about": p.get("description"), "text": (p.get("extract") or "")[:1500]}
        save("latest.json", got); time.sleep(2)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
