"""Downloads the public data the globe is made from. Every source is free and needs no key."""
import concurrent.futures as cf, json, sys, time, urllib.parse, urllib.request, datetime as dt, pathlib
OUT = pathlib.Path(__file__).parent.parent / "dl"; UA = {"User-Agent": "globe-build/1.0 (static site build script)"}
ARC = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/{}/FeatureServer/0/query?"
def get(url, tries=4):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: return r.read()
        except Exception as e:
            if n == tries - 1: raise
            time.sleep(2 * (n + 1))
def arc(name, **q):
    q = {"where": "1=1", "outFields": "*", "f": "json", "returnGeometry": "false", **q}
    d = json.loads(get(ARC.format(name) + urllib.parse.urlencode(q)))
    if "error" in d: raise SystemExit(f"{name}: {d['error']}")
    return d
def everything(name, step=1000, **q):
    n = arc(name, returnCountOnly="true", **{k: v for k, v in q.items() if k == "where"})["count"]
    with cf.ThreadPoolExecutor(6) as p: pages = list(p.map(lambda o: arc(name, resultOffset=o, resultRecordCount=step, **q)["features"], range(0, n, step)))
    rows = [f["attributes"] for pg in pages for f in pg]; print(name, n, len(rows)); return rows
def save(name, data): (OUT / name).write_text(json.dumps(data))
def portwatch():
    save("pw_choke.json", everything("PortWatch_chokepoints_database")); save("pw_ports.json", everything("PortWatch_ports_database"))
    save("pw_disrupt.json", everything("portwatch_disruptions_database")); save("pw_daily.json", everything("Daily_Chokepoints_Data", orderByFields="ObjectId"))
def flows():
    """How much each port loads and unloads, by kind of ship: four sample months of 2025, added up."""
    kinds = [f"{w}_{k}" for w in ("export", "import") for k in ("tanker", "dry_bulk", "container", "general_cargo", "roro")]
    st = json.dumps([{"statisticType": "sum", "onStatisticField": n, "outStatisticFieldName": "s_" + n} for n in kinds]); jobs = [(m, o) for m in (1, 4, 7, 10) for o in (0, 1000, 2000)]
    def one(j):
        m, o = j; q = f"date >= DATE '2025-{m:02}-01' AND date < DATE '2025-{m + 1:02}-01'"
        return [x["attributes"] for x in arc("Daily_Ports_Data", where=q, outStatistics=st, groupByFieldsForStatistics="portid", orderByFields="portid", resultOffset=o, resultRecordCount=1000)["features"]]
    tot = {}
    with cf.ThreadPoolExecutor(4) as p:
        for rows in p.map(one, jobs):
            for r in rows:
                t = tot.setdefault(r["portid"], [0] * len(kinds))
                for n, k in enumerate(kinds): t[n] += r["s_" + k] or 0
    print("port flows", len(tot)); save("pw_flows.json", {"kinds": kinds, "ports": tot})
def news(days=45):
    p = OUT / "wiki"; p.mkdir(exist_ok=True); today = dt.date(2026, 12, 29)
    for n in range(days):
        d = today - dt.timedelta(n); f = p / f"{d}.txt"
        if not f.exists():
            t = d.strftime("%Y_%B_") + str(d.day); f.write_bytes(get(f"https://en.wikipedia.org/w/index.php?title=Portal:Current_events/{t}&action=raw")); time.sleep(.4)
    print("news days", len(list(p.iterdir())))
if __name__ == "__main__": globals()[sys.argv[1]]()
