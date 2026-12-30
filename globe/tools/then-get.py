"""Downloads what the past needs: events from Wikidata (CC0) and their first sentences from English Wikipedia (CC BY-SA 4.0).
Steps, run in this order:  harvest  details  places  wiki  (each keeps what it already has, so it can be stopped and started again)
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
    got = load("titles.json", {}); todo = sorted(names - set(got)); print(len(todo), "titles to look up")
    for n in range(0, len(todo), 50):
        d = wiki({"titles": "|".join(todo[n:n + 50]), "redirects": "1", "prop": "pageprops|coordinates", "ppprop": "wikibase_item|disambiguation", "colimit": "max"})["query"]; to = {x["from"]: x["to"] for k in ("normalized", "redirects") for x in d.get(k, [])}; pages = {p["title"]: p for p in d["pages"]}
        for t in todo[n:n + 50]:
            u = t
            for _ in range(3): u = to.get(u, u)
            p = pages.get(u, {}); c = (p.get("coordinates") or [{}])[0]; got[t] = {"wiki": u, "id": p.get("pageprops", {}).get("wikibase_item"), "dis": "disambiguation" in p.get("pageprops", {}), "at": [c["lat"], c["lon"]] if c else None, "missing": bool(p.get("missing", not p))}
        save("titles.json", got); time.sleep(1)
    print("no article:", [t for t in sorted(names) if got[t]["missing"]]); print("many meanings:", [t for t in sorted(names) if got[t]["dis"]]); print("no number:", [t for t in sorted(names) if not got[t]["id"] and not got[t]["missing"]])
    save("extra.json", sorted({g["id"] for g in got.values() if g["id"]}))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
