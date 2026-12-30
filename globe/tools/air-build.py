"""Makes data/air from the raw files of air-fetch.py. Run: python3 -I tools/air-build.py RAW_DIR ports|links|sky|sea [OUT_DIR]
ports.json  airports with airline service and their runways (OurAirports)
links.json  which airports are linked by which airlines (VRS standing data, checked against the destination lists on Wikipedia)
sky.json    real flights in the air at one moment (adsb.lol), with their route (VRS standing data)
baltic.json real ships of the Baltic Sea at one moment (Fintraffic)"""
import collections, csv, gzip, html, json, math, re, sys, time, unicodedata, urllib.parse
from pathlib import Path
RAW, WHAT = Path(sys.argv[1]), sys.argv[2]; HERE = Path(__file__).resolve().parent.parent; OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "site/data/air"; OUT.mkdir(parents=True, exist_ok=True)
RAD = math.pi / 180; R = 6371.0
def km(a, b): h = math.sin((b[0] - a[0]) * RAD / 2) ** 2 + math.cos(a[0] * RAD) * math.cos(b[0] * RAD) * math.sin((b[1] - a[1]) * RAD / 2) ** 2; return 2 * R * math.asin(min(1, math.sqrt(h)))
def bearing(a, b): d = (b[1] - a[1]) * RAD; y = math.sin(d) * math.cos(b[0] * RAD); x = math.cos(a[0] * RAD) * math.sin(b[0] * RAD) - math.sin(a[0] * RAD) * math.cos(b[0] * RAD) * math.cos(d); return math.atan2(y, x) / RAD % 360
def move(p, brg, d): a = d / R; la, lo, b = p[0] * RAD, p[1] * RAD, brg * RAD; y = math.asin(math.sin(la) * math.cos(a) + math.cos(la) * math.sin(a) * math.cos(b)); x = lo + math.atan2(math.sin(b) * math.sin(a) * math.cos(la), math.cos(a) - math.sin(la) * math.sin(y)); return (y / RAD, (x / RAD + 540) % 360 - 180)
def turn(a, b): return abs((a - b + 540) % 360 - 180)
flat = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", "".join(c for c in unicodedata.normalize("NFD", s.lower().replace("ı", "i").replace("ø", "o").replace("ł", "l").replace("đ", "d").replace("ß", "ss").replace("æ", "ae")) if not unicodedata.combining(c)))).strip()
def save(name, d): f = OUT / name; f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"))); print(f, f.stat().st_size)

# ---- airports ----
AP = [r for r in csv.DictReader(open(RAW / "oa/airports.csv", encoding="utf-8"))]
VRS = {r["Code"]: r for r in csv.DictReader(gzip.open(RAW / "vrs/airports.csv.gz", "rt", encoding="utf-8-sig"))}
SERVED = [r for r in AP if r["scheduled_service"] == "yes" and r["iata_code"] and r["type"] in ("large_airport", "medium_airport", "small_airport")]
CITY = {"ATH": "Athens", "DEL": "Delhi", "BLR": "Bengaluru", "GOI": "Goa", "GOX": "Goa", "DPS": "Bali", "DWC": "Dubai", "NRT": "Tokyo", "BVA": "Paris", "SDU": "Rio de Janeiro", "GIG": "Rio de Janeiro", "TRV": "Thiruvananthapuram", "ISB": "Islamabad", "EWR": "New York", "NMI": "Navi Mumbai", "SFB": "Orlando", "OAK": "Oakland", "GMP": "Seoul", "ICN": "Seoul",
  "MXP": "Milan", "BGY": "Milan", "LIN": "Milan", "HHN": "Frankfurt", "NYO": "Stockholm", "ARN": "Stockholm", "BMA": "Stockholm", "OSL": "Oslo", "TRF": "Oslo", "KEF": "Reykjavik", "RKV": "Reykjavik", "CRL": "Brussels", "GRU": "São Paulo", "CGH": "São Paulo", "VCP": "Campinas", "EZE": "Buenos Aires", "AEP": "Buenos Aires", "SVO": "Moscow", "DME": "Moscow", "VKO": "Moscow", "ZIA": "Moscow", "KIX": "Osaka", "ITM": "Osaka", "UKB": "Kobe",
  "IAD": "Washington", "DCA": "Washington", "BWI": "Baltimore", "HDO": "Delhi", "DXN": "Noida", "HKT": "Phuket", "USM": "Koh Samui", "CGK": "Jakarta", "HLP": "Jakarta", "KUL": "Kuala Lumpur", "SZB": "Kuala Lumpur", "CCU": "Kolkata", "MNL": "Manila", "CRK": "Clark", "MLE": "Malé", "TFS": "Tenerife", "TFN": "Tenerife", "LPA": "Gran Canaria", "ACE": "Lanzarote", "FUE": "Fuerteventura", "PMI": "Palma de Mallorca", "IBZ": "Ibiza", "MAH": "Menorca", "JTR": "Santorini", "JMK": "Mykonos", "CFU": "Corfu", "RHO": "Rhodes", "KGS": "Kos", "CHQ": "Chania", "HER": "Heraklion",
  "LGW": "London", "STN": "London", "LTN": "London", "LCY": "London", "SEN": "London", "SAW": "Istanbul", "IST": "Istanbul", "PKX": "Beijing", "PEK": "Beijing", "PVG": "Shanghai", "SHA": "Shanghai", "TFU": "Chengdu", "CTU": "Chengdu", "DMK": "Bangkok", "BKK": "Bangkok", "UTP": "Pattaya", "IXB": "Siliguri", "IXC": "Chandigarh", "CEB": "Cebu", "HNL": "Honolulu", "OGG": "Maui", "KOA": "Kona", "PPT": "Tahiti", "NAN": "Nadi", "MRU": "Mauritius", "SEZ": "Mahé", "ZNZ": "Zanzibar", "JRO": "Kilimanjaro", "CPT": "Cape Town", "JNB": "Johannesburg", "HLA": "Johannesburg", "TLV": "Tel Aviv", "JED": "Jeddah", "MED": "Medina", "RUH": "Riyadh", "DMM": "Dammam", "SXF": "Berlin", "NCE": "Nice", "MRS": "Marseille", "BSL": "Basel", "CIA": "Rome", "FCO": "Rome", "TSF": "Venice", "VCE": "Venice", "CTA": "Catania", "ORY": "Paris", "CDG": "Paris", "YYZ": "Toronto", "YTZ": "Toronto", "YUL": "Montreal", "YVR": "Vancouver", "MDW": "Chicago", "ORD": "Chicago", "LGA": "New York", "JFK": "New York", "HPN": "White Plains", "ISP": "Long Island", "DAL": "Dallas", "DFW": "Dallas", "HOU": "Houston", "IAH": "Houston", "FLL": "Fort Lauderdale", "MIA": "Miami", "CUN": "Cancún", "NLU": "Mexico City", "MEX": "Mexico City", "TQO": "Tulum", "MEL": "Melbourne", "AVV": "Melbourne", "SYD": "Sydney", "WSI": "Sydney"}
def city(r):
    if r["iata_code"] in CITY: return CITY[r["iata_code"]]
    m = re.sub(r"\s*\(.*?\)", "", r["municipality"]).split(",")[0].split("/")[0].strip(); v = (VRS.get(r["icao_code"] or r["ident"]) or {}).get("Location", ""); return m or v.split("/")[0].strip() or r["name"].replace(" Airport", "")
num = lambda s: float(s) if s not in ("", None) else None
def runways(refs):
    out = []; seen = []
    for x in refs:
        if x["closed"] == "1": continue
        a, b = (num(x["le_latitude_deg"]), num(x["le_longitude_deg"])), (num(x["he_latitude_deg"]), num(x["he_longitude_deg"])); ft = num(x["length_ft"]) or 0; w = round((num(x["width_ft"]) or 148) * 0.3048)
        if None in a or None in b: continue
        off = [(num(x[k]) or 0) * 0.3048 for k in ("le_displaced_threshold_ft", "he_displaced_threshold_ft")]; L0, d0 = ft * 0.3048, km(a, b) * 1000
        if sum(off) > 0 and L0 and d0 > 500 and abs(d0 + sum(off) - L0) < abs(d0 - L0): # the points are where planes touch down, the runway goes on behind them
            a, b = tuple(a[i] + (a[i] - b[i]) * off[0] / d0 for i in (0, 1)), tuple(b[i] + (b[i] - a[i]) * off[1] / d0 for i in (0, 1))
        d = km(a, b) * 1000; hard = not re.search(r"(?i)grass|turf|dirt|gravel|grvl|sand|water|ice|snow|soil|clay|laterite|^GR|^TU|^WAT", x["surface"] or "")
        way = bearing(a, b); fits = not ft or abs(d - ft * 0.3048) <= max(250, 0.14 * d); right = [abs((way + 180 * i - h + 540) % 360 - 180) < 4 for i, h in enumerate((num(x["le_heading_degT"]), num(x["he_heading_degT"]))) if h is not None]
        if d < 500 or d > 5600 or not (fits or (right and all(right) and abs(d - ft * 0.3048) < 0.35 * d)): continue # ends that fit neither the stated length nor the stated direction
        if any(km(a, s[0]) < 0.03 and km(b, s[1]) < 0.03 for s in seen): continue
        seen.append((a, b)); el = [num(x["le_elevation_ft"]), num(x["he_elevation_ft"])]; el = [None if e is None else round(e * 0.3048) for e in el]
        out.append([round(a[0], 5), round(a[1], 5), round(b[0], 5), round(b[1], 5), round(ft * 0.3048 if fits and ft else d), min(80, max(18, w)), x["le_ident"], x["he_ident"], el[0], el[1], int(hard), *([round(off[0]), round(off[1])] if sum(off) > 30 else [])]) # the last two: metres before the place where planes may touch down
    return sorted(out, key=lambda q: (-q[10], -q[4]))[:6]
def ports():
    by = collections.defaultdict(list)
    for x in csv.DictReader(open(RAW / "oa/runways.csv", encoding="utf-8")): by[x["airport_ref"]].append(x)
    rows = []
    for r in sorted(SERVED, key=lambda r: r["iata_code"]):
        e = num(r["elevation_ft"]) or 0; name = re.sub(r"\s*/.*$", "", r["name"]); rows.append([r["iata_code"], r["icao_code"] or r["gps_code"] or r["ident"], name, city(r), r["iso_country"], round(float(r["latitude_deg"]), 5), round(float(r["longitude_deg"]), 5), round(e * 0.3048), {"large_airport": 2, "medium_airport": 1}.get(r["type"], 0), runways(by[r["id"]])])
    return rows

# ---- airlines ----
def airlines():
    d = json.load(open(RAW / "wd/airlines.json"))["results"]["bindings"]; by = collections.defaultdict(dict); val = lambda b, k: b.get(k, {}).get("value", "")
    for b in d: q = val(b, "a"); by[val(b, "icao")].setdefault(q, dict(name=val(b, "aLabel"), end=val(b, "end")[:10], page=urllib.parse.unquote(val(b, "page")[30:]).replace("_", " "), iata=val(b, "iata")))
    fix = {"AIC": "Air India", "UAE": "Emirates", "IGO": "IndiGo", "SEJ": "SpiceJet", "AXB": "Air India Express", "SKW": "SkyWest Airlines", "SWR": "Swiss", "KLM": "KLM", "SAS": "SAS", "TOM": "TUI Airways", "ENT": "Enter Air", "EJU": "easyJet Europe", "EZS": "easyJet Switzerland", "EZY": "easyJet", "RYR": "Ryanair", "RUK": "Ryanair UK", "WMT": "Wizz Air Malta", "WUK": "Wizz Air UK", "WZZ": "Wizz Air", "WAZ": "Wizz Air Abu Dhabi", "FDX": "FedEx Express", "UPS": "UPS Airlines", "UAL": "United Airlines", "DAL": "Delta Air Lines", "ADY": "Air Arabia Abu Dhabi", "AZU": "Azul Brazilian Airlines", "BBC": "Biman Bangladesh Airlines", "DKH": "Juneyao Air", "KNE": "Flynas", "LZB": "Bulgaria Air", "SBI": "S7 Airlines", "SEH": "Sky Express"}; gone = {"VTI", "GWI", "JAI", "COA", "AWE", "NWA", "TCX", "BER", "MON", "FLI", "GOW", "LLX"}
    out = {}
    for c, m in by.items():
        live = [x for x in m.values() if not x["end"] and not re.match(r"^Q\d+$", x["name"])]; dead = not live
        pick = sorted(live or m.values(), key=lambda x: (not x["page"], bool(re.search(r"(?i)cargo|freight", x["name"])), len(x["name"])))[0]; out[c] = dict(name=re.sub(r" \(.*\)$", "", pick["name"]), gone=dead or c in gone, page=pick["page"], iata=pick["iata"], pages=[x["page"] for x in m.values() if x["page"]], end=pick["end"])
    for c, n in fix.items(): out.setdefault(c, dict(gone=False, page=n, iata="", pages=[n], end=""))["name"] = n
    return out
def routes():
    for r in csv.DictReader(gzip.open(RAW / "vrs/routes.csv.gz", "rt", encoding="utf-8-sig")): yield r["Callsign"], r["AirlineCode"], r["AirportCodes"].split("-")

# ---- who flies between which airports ----
def links():
    """Wikipedia lists for each airport which airline flies where today; the VRS data lists flight numbers people have seen, also old ones.
    A link is kept when the lists of both airports name it, or one list and the VRS data. Where neither airport has a list, the VRS data alone counts, if the airline still exists."""
    page, text, red = {}, {}, {}
    for f in sorted((RAW / "wiki").glob("*.json")):
        d = json.loads(f.read_text()); red |= {x["from"]: x["to"] for x in d["redirects"]}
        for t, p in d["pages"].items(): text[t] = p["text"]
    known = set()
    for f in sorted((RAW / "redirects").glob("*.json")) if (RAW / "redirects").exists() else []:
        d = json.loads(f.read_text()); red |= {x["from"]: x["to"] for x in d["redirects"]}; known |= set(d["asked"])
    def end(t):
        t = t.split("#")[0].replace("_", " ").strip(); t = t[:1].upper() + t[1:]
        for _ in range(4):
            if t not in red: break
            t = red[t]
        return t
    icao = {}
    for r in SERVED:
        m = re.match(r"https?://en\.(?:m\.)?wikipedia\.org/wiki/([^#?]+)", r["wikipedia_link"]); code = r["iata_code"]
        for c in {r["ident"], r["icao_code"], r["gps_code"]} - {""}: icao[c] = code
        if m: page.setdefault(end(urllib.parse.unquote(m[1])), code)
    line = airlines()
    seen = collections.defaultdict(set); gone = {c for c, a in line.items() if a["gone"]}
    for cs, al, legs in routes():
        for x, y in zip(legs, legs[1:]):
            a, b = icao.get(x), icao.get(y)
            if a and b and a != b: seen[tuple(sorted((a, b)))].add(al)
    # a link in a list may use another name than the title of the article: then the words of it must all fit one airport that flight numbers connect with this one
    few = set("airport international intl regional the of de del da do la le el al and municipal domestic air base".split()); words = {}
    for r in SERVED: words[r["iata_code"]] = set(flat(" ".join((r["name"], r["municipality"], r["keywords"]))).split())
    mates = collections.defaultdict(set)
    for a, b in seen: mates[a].add(b); mates[b].add(a)
    def guess(a, t):
        w = set(flat(re.sub(r"\(.*?\)", "", t)).split()) - few
        if not w: return None
        c = [b for b in mates[a] if w <= words[b]]; return c[0] if len(c) == 1 else None
    listed, wrote = collections.defaultdict(set), set(); unknown = collections.Counter()
    LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]*))?\]\]"); HEAD = re.compile(r"\n(=+[^=\n]+=+|;[^\n]+|'{3}[^'\n]+'{3}\s*\n)")
    for t, x in text.items():
        a = page.get(end(t))
        if not a: continue
        x = re.sub(r"<!--.*?-->", "", x, flags=re.S); x = re.sub(r"<ref[^>/]*/>|<ref.*?</ref>", "", x, flags=re.S)
        for m in re.finditer(r"\{\{\s*[Aa]irport[- _][Dd]est[^|\n}]*", x):
            head = HEAD.findall(x[:m.start()]); cargo = bool(head and re.search(r"(?i)cargo|freight", head[-1]))
            if cargo: continue
            i, deep = m.end(), 1 # to the end of the template
            while i < len(x) and deep > 0:
                two = x[i:i + 2]
                if two == "{{": deep += 1; i += 2
                elif two == "}}": deep -= 1; i += 2
                else: i += 1
            body = x[m.end():i - 2]; cells, cur, lvl, j = [], "", 0, 0
            while j < len(body):
                two = body[j:j + 2]
                if two in ("[[", "{{"): lvl += 1; cur += two; j += 2; continue
                if two in ("]]", "}}"): lvl -= 1; cur += two; j += 2; continue
                if body[j] == "|" and lvl == 0: cells.append(cur); cur = ""
                else: cur += body[j]
                j += 1
            cells.append(cur); cells = [c for c in cells[1:] if not re.match(r"\s*\w+\s*=", c)] # named settings are no cells
            step = 3 if re.search(r"(?i)3rdcoltitle", body) else 2; rows = [(cells[k], cells[k + 1]) for k in range(0, len(cells) - step + 1, step)]
            if rows: wrote.add(a)
            for who, to in rows:
                w = LINK.search(who); name = re.sub(r"\s*\(.*?\)$", "", (w[2] or w[1]) if w else re.sub(r"\{\{nowrap\||[\[\]{}']|<[^>]+>", "", who)).strip()
                if not name or len(name) > 40 or re.search(r"(?i)cargo|freight|fedex|ups airlines|dhl", name): continue
                for l in LINK.finditer(to):
                    q = re.match(r"\s*\(([^)]*)\)", to[l.end():l.end() + 60])
                    if q and re.search(r"(?i)begin|resum|start|from ", q[1]): continue # announced, not flying yet
                    b = page.get(end(l[1])) or guess(a, end(l[1]))
                    if b and b != a: listed[(a, b)].add(name)
                    elif not b: unknown[end(l[1])] += 1
    out = {}; why = collections.Counter(); pairs = {tuple(sorted(p)) for p in listed}
    for p in pairs | set(seen):
        a, b = p; A, B, V = listed.get((a, b), set()), listed.get((b, a), set()), seen.get(p, set())
        if A and B: out[p] = (A & B) or (A | B); why["both lists"] += 1
        elif A or B:
            if V or (b if A else a) not in wrote: out[p] = A | B; why["one list and VRS" if V else "one list, the other airport has none"] += 1
            else: why["dropped: only one of two lists"] += 1
        elif a in wrote or b in wrote: why["dropped: VRS only, not on Wikipedia"] += 1
        else:
            live = {line[c]["name"] for c in V if c in line and c not in gone and not re.match(r"^Q\d+$", line[c]["name"]) and not re.search(r"(?i)cargo|freight|fedex|ups |dhl|military|air force|navy|ambulance|netjets|charter|jet ?aviation", line[c]["name"])}
            if live: out[p] = live; why["VRS only"] += 1
            else: why["dropped: airline gone"] += 1
    print(len(text), "articles,", len(wrote), "with a list;", len(out), "links", dict(why)); (RAW / "unknown.json").write_text(json.dumps([t for t, n in unknown.most_common() if t not in known and len(t) < 90][:1500])); print(len(unknown), "unknown", unknown.most_common(12))
    count = collections.Counter(n for v in out.values() for n in v); names = [n for n, _ in count.most_common()]; at = {n: i for i, n in enumerate(names)}; row = collections.defaultdict(list)
    for (a, b), v in sorted(out.items()): row[a].append([b, *sorted(at[n] for n in v)][:9])
    save("links.json", dict(date="2026-12-30", note="Which airlines fly between two airports. From the VRS standing data (flight numbers seen by volunteers, CC0), checked against the destination lists in the airport articles on Wikipedia (CC BY-SA 4.0). Both were read on 30 December 2026. This is not a timetable: seasonal flights are included and mistakes are possible.", airlines=names, rows=[[a, *v] for a, v in sorted(row.items())]))

# ---- flights in the air ----
TYPE = {"A19N": "Airbus A319neo", "A20N": "Airbus A320neo", "A21N": "Airbus A321neo", "A318": "Airbus A318", "A319": "Airbus A319", "A320": "Airbus A320", "A321": "Airbus A321", "A306": "Airbus A300", "A30B": "Airbus A300", "A310": "Airbus A310", "A332": "Airbus A330-200", "A333": "Airbus A330-300", "A337": "Airbus Beluga XL", "A338": "Airbus A330-800", "A339": "Airbus A330-900", "A342": "Airbus A340-200", "A343": "Airbus A340-300", "A345": "Airbus A340-500", "A346": "Airbus A340-600", "A359": "Airbus A350-900", "A35K": "Airbus A350-1000", "A388": "Airbus A380", "A3ST": "Airbus Beluga",
  "B732": "Boeing 737-200", "B733": "Boeing 737-300", "B734": "Boeing 737-400", "B735": "Boeing 737-500", "B736": "Boeing 737-600", "B737": "Boeing 737-700", "B738": "Boeing 737-800", "B739": "Boeing 737-900", "B37M": "Boeing 737 MAX 7", "B38M": "Boeing 737 MAX 8", "B39M": "Boeing 737 MAX 9", "B3XM": "Boeing 737 MAX 10", "B712": "Boeing 717", "B742": "Boeing 747-200", "B744": "Boeing 747-400", "B748": "Boeing 747-8", "B752": "Boeing 757-200", "B753": "Boeing 757-300", "B762": "Boeing 767-200", "B763": "Boeing 767-300", "B764": "Boeing 767-400", "B772": "Boeing 777-200", "B773": "Boeing 777-300", "B77L": "Boeing 777-200LR", "B77W": "Boeing 777-300ER", "B778": "Boeing 777-8", "B779": "Boeing 777-9", "B788": "Boeing 787-8", "B789": "Boeing 787-9", "B78X": "Boeing 787-10",
  "BCS1": "Airbus A220-100", "BCS3": "Airbus A220-300", "E135": "Embraer 135", "E145": "Embraer 145", "E45X": "Embraer 145XR", "E170": "Embraer 170", "E75L": "Embraer 175", "E75S": "Embraer 175", "E190": "Embraer 190", "E195": "Embraer 195", "E290": "Embraer E190-E2", "E295": "Embraer E195-E2", "CRJ1": "Bombardier CRJ100", "CRJ2": "Bombardier CRJ200", "CRJ7": "Bombardier CRJ700", "CRJ9": "Bombardier CRJ900", "CRJX": "Bombardier CRJ1000", "AT43": "ATR 42", "AT45": "ATR 42", "AT46": "ATR 42", "AT72": "ATR 72", "AT73": "ATR 72", "AT75": "ATR 72", "AT76": "ATR 72", "DH8A": "Dash 8-100", "DH8B": "Dash 8-200", "DH8C": "Dash 8-300", "DH8D": "Dash 8-400",
  "MD11": "McDonnell Douglas MD-11", "MD82": "McDonnell Douglas MD-82", "MD83": "McDonnell Douglas MD-83", "MD88": "McDonnell Douglas MD-88", "DC10": "McDonnell Douglas DC-10", "SU95": "Sukhoi Superjet 100", "C919": "Comac C919", "AJ27": "Comac C909", "F70": "Fokker 70", "F100": "Fokker 100", "RJ85": "Avro RJ85", "RJ1H": "Avro RJ100", "B462": "BAe 146", "B463": "BAe 146", "SF34": "Saab 340", "SB20": "Saab 2000", "D328": "Dornier 328", "J328": "Dornier 328JET", "IL96": "Ilyushin Il-96", "IL76": "Ilyushin Il-76", "T204": "Tupolev Tu-204", "AN24": "Antonov An-24", "L410": "Let L-410"}
WIDE = re.compile(r"^(A3[03458]|A30|A310|A3ST|A306|B74|B76|B77|B78|MD11|DC10|IL)"); PROP = re.compile(r"^(AT\d|DH8|SF34|SB20|D328|AN24|L410)")
def sky():
    where = {}
    for r in AP:
        for c in {r["ident"], r["icao_code"], r["gps_code"]} - {""}: where.setdefault(c, r)
    for r in SERVED:
        for c in {r["ident"], r["icao_code"], r["gps_code"]} - {""}: where[c] = r
    way = {c: a for c, _, a in routes()}; line = airlines(); seen = {}; n = collections.Counter(); stamps = []
    for f in sorted((RAW / "adsb/sky").glob("*.json")): stamps.append(json.load(open(f))["now"])
    stamps.sort(); T = stamps[len(stamps) // 2]; print("from", time.strftime("%H:%M:%S", time.gmtime(stamps[0] / 1000)), "to", time.strftime("%H:%M:%S", time.gmtime(stamps[-1] / 1000)))
    for f in sorted((RAW / "adsb/sky").glob("*.json")):
        d = json.load(open(f))
        for a in d["ac"]:
            n["all"] += 1; cs = (a.get("flight") or "").strip()
            if (a.get("dbFlags") or 0) & 13: n["military or private"] += 1; continue # 1 military, 4 and 8: owners who asked not to be shown
            if a.get("alt_baro") == "ground" or not isinstance(a.get("alt_baro"), (int, float)) or a["alt_baro"] < 1000: n["on the ground or very low"] += 1; continue
            if a.get("lat") is None or a.get("gs") is None or a.get("track") is None: n["no position"] += 1; continue
            late = a.get("seen_pos", 0)
            if late > (1500 if str(a.get("type", "")).startswith("adsc") else 60): n["old position"] += 1; continue
            if not 90 < a["gs"] < 700 or a["alt_baro"] > 47000: n["impossible"] += 1; continue
            if not re.match(r"^[A-Z]{3}\d[0-9A-Z]{0,4}$", cs) or cs[:3] not in line: n["no airline call sign"] += 1; continue
            if cs not in way: n["route not known"] += 1; continue
            p = (a["lat"], a["lon"]); best = None; legs = way[cs]
            for x, y in zip(legs, legs[1:]): # the call sign can stand for several legs: take the one the plane is really on
                A, B = where.get(x), where.get(y)
                if not A or not B or x == y: continue
                A2, B2 = (float(A["latitude_deg"]), float(A["longitude_deg"])), (float(B["latitude_deg"]), float(B["longitude_deg"])); D, u, v = km(A2, B2), km(A2, p), km(p, B2)
                if D < 60 or u + v > D * 1.12 + 160: continue
                off = turn(a["track"], bearing(p, B2)); 
                if v > 260 and u > 160 and off > 55: continue
                if u <= 160 and v > 260 and off > 150 and u > 60: continue
                if a["alt_baro"] > 25000 and v < 25: continue
                s = (u + v) / D + off / 400
                if best is None or s < best[0]: best = (s, x, y, B2, v)
            if not best: n["not on its stated route"] += 1; continue
            t = d["now"] / 1000 - late; dt = T / 1000 - t; v = a["gs"] * 1.852; q = move(p, a["track"] if abs(dt) < 200 else bearing(p, best[3]), v * dt / 3600) if dt > 0 else move(p, (a["track"] + 180) % 360, -v * dt / 3600)
            if km(q, best[3]) > best[4] + 60: q = p
            row = dict(sign=cs, t=t, type=a.get("t") or f.stem, lat=q[0], lon=q[1], m=round(a["alt_baro"] * 0.3048), kmh=round(v), a=best[1], b=best[2], old=late > 60)
            if cs in seen and seen[cs]["t"] >= t: n["twice"] += 1; continue
            seen[cs] = row
    P = sorted(seen.values(), key=lambda r: r["sign"]); n["kept"] = len(P); print(dict(n)); n["older"] = sum(r["old"] for r in P)
    # which one is shown first when there is little room: long flights by big planes, then by chance; gap = km to the next more important one
    import random; random.seed(7); size = lambda t: 2 if WIDE.match(t) else 0 if PROP.match(t) else 1
    xyz = [(math.cos(r["lat"] * RAD) * math.cos(r["lon"] * RAD), math.sin(r["lat"] * RAD), -math.cos(r["lat"] * RAD) * math.sin(r["lon"] * RAD)) for r in P]; order = sorted(range(len(P)), key=lambda i: -(size(P[i]["type"]) + random.random() * 1.6)); gap = [0] * len(P); grid = collections.defaultdict(list)
    G = 0.05; key = lambda p: tuple(math.floor(c / G) for c in p)
    for i in order:
        best = 9e9; p = xyz[i]; k = key(p)
        for r in range(0, 9): # rings of cells around the plane until nothing nearer can come
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        if max(abs(dx), abs(dy), abs(dz)) == r:
                            for q in grid.get((k[0] + dx, k[1] + dy, k[2] + dz), ()): best = min(best, math.dist(p, q))
            if best <= r * G: break
        gap[i] = min(3000, round(best * R)); grid[k].append(p)
    pc, lc, tc = {}, {}, {}; port, al, ty = [], [], []
    def idx(m, l, k, row):
        if k not in m: m[k] = len(l); l.append(row())
        return m[k]
    def prow(c): r = where[c]; return [r["iata_code"] or c, re.sub(r"\s*/.*$", "", r["name"]), city(r), r["iso_country"], round(float(r["latitude_deg"]), 4), round(float(r["longitude_deg"]), 4)]
    cols = collections.defaultdict(list)
    for r, g in zip(P, gap):
        cols["sign"].append(r["sign"]); cols["line"].append(idx(lc, al, r["sign"][:3], lambda: [r["sign"][:3], re.sub(r"^Q\d+$", r["sign"][:3], line[r["sign"][:3]]["name"])])); cols["type"].append(idx(tc, ty, r["type"], lambda: [r["type"], TYPE.get(r["type"], r["type"]), size(r["type"])]))
        cols["lat"].append(round(r["lat"], 3)); cols["lon"].append(round(r["lon"], 3)); cols["m"].append(r["m"]); cols["kmh"].append(r["kmh"]); cols["a"].append(idx(pc, port, r["a"], lambda: prow(r["a"]))); cols["b"].append(idx(pc, port, r["b"], lambda: prow(r["b"]))); cols["gap"].append(g)
    save("sky.json", dict(time=T, note="Aircraft positions: adsb.lol volunteers, ODbL 1.0. Routes: VRS standing data, CC0. Only airline flights whose public route fits their position. Few receivers over oceans, Africa, India and China, so many flights are missing there. Nothing was added.", dropped={k: v for k, v in n.items()}, ports=port, airlines=al, types=ty, planes=cols))

def sea():
    at, who = json.load(open(RAW / "sea/locations.json")), {v["mmsi"]: v for v in json.load(open(RAW / "sea/vessels.json"))}; t = at["dataUpdatedTime"]; import datetime as dt; T = dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp() * 1000; out = []
    for f in at["features"]: # the same rules as Traffic.vessels in js/traffic.js
        p, v = f["properties"], who.get(f["mmsi"]); lon, lat = f["geometry"]["coordinates"]; k = v["shipType"] // 10 if v else 0
        if k not in (6, 7, 8) or T - p["timestampExternal"] > 18e5 or p["sog"] > 45 or abs(lat) > 85: continue
        c = p["cog"] if p["sog"] > 1 and p["cog"] < 360 else p["heading"] if p["heading"] < 360 else p["cog"] % 360; out.append([f["mmsi"], round(lat, 4), round(lon, 4), p["sog"], round(c), {8: 1, 6: 3}.get(k, 2), (v.get("name") or "").strip(), (v.get("destination") or "").strip()])
    print(len(out), "ships"); save("baltic.json", dict(time=int(T), note="Ships seen by the Finnish Transport Infrastructure Agency's AIS receivers. Fintraffic / digitraffic.fi, CC BY 4.0.", ships=out))

if WHAT == "links": links()
if WHAT == "sky": sky()
if WHAT == "sea": sea()
if WHAT == "ports": save("ports.json", dict(note="OurAirports, public domain. Row: code, ICAO, name, city, country, lat, lon, metres above sea, size 0-2, runways [lat, lon, lat, lon, length m, width m, name, name, height m, height m, hard surface]", rows=ports()))
