"""Turns the raw answers of then-get.py into the small files the page loads (site/data/past/events/).
Every date is compared with the English article, every place with the country it should be in; what cannot be confirmed is left out or marked."""
import calendar, collections, glob, json, math, os, pathlib, re, sys, unicodedata
import pyarrow.parquet as pq, shapely, shapely.wkb
from shapely.strtree import STRtree
HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); RAW = pathlib.Path(os.environ["THEN_RAW"]); OUT = HERE.parent / "site/data/past/events"; NE = pathlib.Path(os.environ.get("NE", HERE.parent / "dl/ne"))
import importlib.util
def module(f): sp = importlib.util.spec_from_file_location(f.replace("-", "_"), HERE / (f + ".py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
get, more = module("then-get"), module("then-more"); load = lambda f, o=None: json.loads((RAW / f).read_text()) if (RAW / f).exists() else o
flat = lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).lower()
D, P, W, SHIPS, TITLES = load("details.json"), load("places.json"), load("where.json"), load("ships.json", {}), load("titles.json"); GROUP = get.chosen(); note = collections.Counter(); show = collections.defaultdict(list)
TEXT = {}
for f in glob.glob(str(RAW / "wiki/*.jsonl")):
    for l in open(f): r = json.loads(l); TEXT[r["id"]] = r
for q, r in load("latest.json", {}).items():
    if r.get("text"): TEXT.setdefault(q, {"id": q, "wiki": r["wiki"], "about": r.get("about"), "box": [], "text": r["text"]})
# ---- dates ----
MONTH = {m.lower(): i for i, m in enumerate(calendar.month_name) if m} | {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}; MN = "|".join(sorted(MONTH, key=len, reverse=True))
def jd(y, m, d, g):  # y counted with a year 0; g: Gregorian calendar, else Julian
    a = (14 - m) // 12; y2 = y + 4800 - a; m2 = m + 12 * a - 3; return d + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 + (-(y2 // 100) + y2 // 400 - 32045 if g else -32083)
def fromjd(j, g):
    if g: a = j + 32044; b = (4 * a + 3) // 146097; c = a - 146097 * b // 4
    else: b = 0; c = j + 32082
    d = (4 * c + 3) // 1461; e = c - 1461 * d // 4; m = (5 * e + 2) // 153; return 100 * b + d - 4800 + m // 10, m + 3 - 12 * (m // 10), e - (153 * m + 2) // 5 + 1
assert fromjd(jd(1066, 10, 20, True), False) == (1066, 10, 14)
def day(v, prec, cal):
    """Wikidata's time -> (year, month, day, how sure). Before Christ: 44 BC is -44. The database turns old dates to the new calendar; this turns them back."""
    m = re.match(r"(-?)(\d+)-(\d\d)-(\d\d)", v)
    if not m or prec < 7: return None
    y, mo, d = int(m[1] + m[2]), int(m[3]), int(m[4])
    if prec >= 11 and cal == "j": y, mo, d = fromjd(jd(y, mo, d, True), False)
    y = y if y > 0 else y - 1
    if prec >= 11: return y, mo, d, "day"
    if prec == 10: return y, mo, 0, "month"
    if prec == 9: return y, 0, 0, "year"
    if prec == 8: return (y // 10 * 10 if y > 0 else y), 0, 0, "decade"
    return ((math.ceil(y / 100) - 1) * 100 + 1 if y > 0 else -math.ceil(-y / 100) * 100), 0, 0, "century"
def best(e, k):
    w = [x for x in D[e].get("when", []) if x[0] == k and x[2] >= 7]
    if not w: return None
    top = [x for x in w if x[4]] or w; top.sort(key=lambda x: (-x[2], x[1])); return day(*top[0][1:4])
RE_D = re.compile(rf"(?:(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MN})\.?,?\s+(\d{{1,4}})\s*(BC|BCE)?\b)|(?:\b({MN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{3,4}})\s*(BC|BCE)?\b)|(?:\b({MN})\.?,?\s+(\d{{3,4}})\s*(BC|BCE)?\b)", re.I)
M_ = f"({MN})"; SPAN = [(re.compile(rf"\b(\d{{1,2}})\s*(?:[–—-]|to|and|/)\s*(\d{{1,2}})\s+{M_}\.?,?\s+(\d{{3,4}})", re.I), r"\1 \3 \4 ; \2 \3 \4"), (re.compile(rf"\b{M_}\.?\s+(\d{{1,2}})\s*(?:[–—-]|to|and|/)\s*(\d{{1,2}}),?\s+(\d{{3,4}})", re.I), r"\2 \1 \4 ; \3 \1 \4"),
    (re.compile(rf"\b(\d{{1,2}})\s+{M_}\.?\s*(?:[–—-]|to|and|/)\s*(\d{{1,2}})\s+{M_}\.?,?\s+(\d{{3,4}})", re.I), r"\1 \2 \5 ; \3 \4 \5"), (re.compile(rf"\b{M_}\.?\s+(\d{{1,2}})\s*(?:[–—-]|to|and|/)\s*{M_}\.?\s+(\d{{1,2}}),?\s+(\d{{3,4}})", re.I), r"\2 \1 \5 ; \4 \3 \5"), (re.compile(rf"\b{M_}\.?\s*(?:[–—-]|to|and)\s*{M_}\.?,?\s+(\d{{3,4}})", re.I), r"\1 \3 ; \2 \3")]
def dates(t):
    out = []
    for a, b in SPAN: t = a.sub(b, t)
    for m in RE_D.finditer(t):
        if m[1]: x = (int(m[3]) * (-1 if m[4] else 1), MONTH[m[2].lower()], int(m[1]), "day")
        elif m[5]: x = (int(m[7]) * (-1 if m[8] else 1), MONTH[m[5].lower()], int(m[6]), "day")
        else: x = (int(m[10]) * (-1 if m[11] else 1), MONTH[m[9].lower()], 0, "month")
        if x[2] <= 31: out.append(x)
    return out
def years(t):
    """Every year a text speaks of, also '1914–18' and '490 BC'."""
    s = set(); t = t.replace(",", "")
    for m in re.finditer(r"(?<![\d.])(\d{1,4})(?:\s*[–—-]\s*(\d{1,4}))?\s*(BCE?|B\.C\.)", t): s.add(-int(m[1])); m[2] and s.add(-int(m[2]))
    for m in re.finditer(r"(?<![\d.])(\d{3,4})(?:\s*[–—/-]\s*(\d{1,4}))?(?![\d]|\s*(?:BC|km|m\b|ft|people|dead|men\b|ships|years|days|weeks|months))", t):
        a = int(m[1]); s.add(a)
        if m[2]: b = m[2]; s.add(int(str(a)[:-len(b)] + b) if len(b) < len(str(a)) else int(b))
    for m in re.finditer(r"\bAD (\d{1,4})(?:\s*[–—-]\s*(\d{1,4}))?|(\d{1,4})(?:\s*[–—-]\s*(\d{1,4}))?\s*(?:AD|CE)\b", t): s |= {int(x) for x in m.groups() if x}
    return {y for y in s if -5000 < y < 2028 and y}
def centuries(t): return {(int(m[1]) * (-1 if m[2] else 1)) for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)[- ]century( BC)?", t, re.I)} | {w * 1 for w in ()}
cent = lambda y: math.ceil(y / 100) if y > 0 else -math.ceil(-y / 100)
def boxed(r, *names): return " ; ".join(b.split(":", 1)[1] for b in (r or {}).get("box", []) if ":" in b and b.split(":")[0].strip().lower() in names)
def said(e): r = TEXT.get(e); return None if not r else f'{D[e].get("wiki") or ""} . {r["wiki"]} . {r.get("about") or ""} . {r["text"]} . ' + boxed(r, "date", "dates", "local date", "launch date", "opened", "founded", "established", "completed", "inaugurated", "built", "signed", "date signed", "founded by", "construction started", "start date", "began", "first settled", "outbreak", "duration", "event date", "occurrence date", "formed", "years", "opening date", "opening", "year", "years active", "utc time", "coronation", "period", "first outbreak", "index case", "last eruption", "constructed", "consecrated", "official opening", "finished")
def near_year(y, ys, slack=0): return any(abs(y - q) <= slack for q in ys)
def when(e, sort):
    """(start, end or None, how it was checked) or None. The article has the last word on the year."""
    r = TEXT.get(e); t = said(e); a = b = None
    if sort == "building": a = best(e, "opened") or best(e, "made")
    elif sort == "founding": a = best(e, "made")
    elif sort == "spaceflight": a = best(e, "launched") or best(e, "at") or best(e, "start")
    elif sort == "shipwreck" and set(GROUP.get(e, [])) & {"sunk", "shipwreck"} and not best(e, "at"):
        s = [x for x in SHIPS.get(e, {}).get("did", []) if x[0] in ("Q906512", "Q30880545", "Q2620513") and x[1]]; a = day(s[0][1], int(s[0][2]), s[0][3]) if s else best(e, "gone")
    elif sort in ("election", "referendum"): a = best(e, "at") or best(e, "end") or best(e, "start")
    else: a = best(e, "at") or best(e, "start"); s = best(e, "start"); f = best(e, "end"); a, b = (s, f) if s and (f or best(e, "at") is None) else (a, None)
    box = dates(boxed(r, "date", "dates", "local date", "launch date", "date signed", "signed", "opened" if sort == "building" else "date")) if r else []; ys = years(t) if t else set(); bys = years(boxed(r, "date", "dates", "local date", "launch date", "date signed", "signed")) if r else set()
    if not a:
        if sort in ("building", "founding", "spaceflight", "shipwreck") or not box and not bys: return None
        a = box[0] if box else (min(bys), 0, 0, "year"); return a, (box[-1] if len(box) > 1 and box[-1][:3] > a[:3] else None), "article"
    if not t: return a, b, "unread"
    ok = near_year(a[0], ys) if a[3] in ("day", "month", "year") else any(cent(y) == cent(a[0]) for y in ys) or cent(a[0]) in centuries(t)
    if not ok and a[0] < 0 and near_year(a[0], ys, 1) and a[3] == "year": y = min(ys, key=lambda q: abs(q - a[0])); note["BC year moved by one, as the article says"] += 1; return (y, 0, 0, "year"), b, "article"
    if not ok:
        if sort in ("building", "founding"): return None if a[3] != "century" else (a, b, "unsure")
        if box or bys: x = box[0] if box else (min(bys), 0, 0, "year"); note["year taken from the article"] += 1; show["year"].append((D[e].get("wiki"), a, x)); return x, (box[-1] if len(box) > 1 and box[-1][:3] > x[:3] else None), "article"
        return a, b, "unsure"
    if a[3] == "day" and box:
        same = [x for x in box if x[0] == a[0] and x[3] == "day"]
        if same and a[:3] not in [x[:3] for x in box]: note["day taken from the article"] += 1; a = same[0]
    if b and (b[0], b[1], b[2]) < (a[0], a[1], a[2]) and not (b[0] == a[0] and 0 in (b[1], a[1], b[2], a[2])): note["end before start, end dropped"] += 1; b = None
    if b and b[0] - a[0] > 3 and not near_year(b[0], ys) and sort != "founding": b = None if b[0] - a[0] > 60 else b
    return a, b, "checked"
# ---- places ----
t = pq.read_table(NE / "ne_10m_admin_0_countries_ind.parquet"); cols = t.column_names; name = next(c for c in cols if c.upper() == "NAME_LONG"); cont = next(c for c in cols if c.upper() == "CONTINENT"); geo = next(c for c in cols if c.lower() in ("geometry", "geom", "wkb_geometry"))
SHAPE = [shapely.wkb.loads(bytes(x)) for x in t[geo].to_pylist()]; NAME = [x for x in t[name].to_pylist()]; CONT = t[cont].to_pylist(); TREE = STRtree(SHAPE)
SAY = {"Russian Federation": "Russia", "Republic of Korea": "South Korea", "Dem. Rep. Korea": "North Korea", "Lao PDR": "Laos", "Brunei Darussalam": "Brunei", "Côte d'Ivoire": "Ivory Coast", "United Republic of Tanzania": "Tanzania", "Democratic Republic of the Congo": "DR Congo", "Czech Republic": "Czechia", "Kingdom of eSwatini": "Eswatini", "Macedonia": "North Macedonia", "The Gambia": "Gambia", "Timor-Leste": "East Timor", "Republic of the Congo": "Congo"}
NAME = [SAY.get(n, n) for n in NAME]; BYNAME = {flat(n): i for i, n in enumerate(NAME)} | {k: v for k, v in ()}
for a, b in {"people's republic of china": "China", "united states": "United States", "united states of america": "United States", "myanmar": "Myanmar", "state of palestine": "Palestine", "democratic republic of the congo": "DR Congo", "republic of ireland": "Ireland", "the bahamas": "Bahamas", "republic of the congo": "Congo", "czech republic": "Czechia", "turkiye": "Turkey", "turkey": "Turkey", "taiwan": "Taiwan", "ivory coast": "Ivory Coast", "kingdom of denmark": "Denmark", "kingdom of the netherlands": "Netherlands", "netherlands": "Netherlands", "the gambia": "Gambia", "timor-leste": "East Timor", "federated states of micronesia": "Federated States of Micronesia"}.items():
    if flat(b) in BYNAME: BYNAME[a] = BYNAME[flat(b)]
def country(at, reach=1.0):
    p = shapely.Point(at[1], at[0]); hit = [i for i in TREE.query(p, predicate="intersects")]
    if hit: return int(hit[0])
    if not reach: return -1
    i = int(TREE.nearest(p)); return i if SHAPE[i].distance(p) < reach else -1
def far(at, i): return SHAPE[i].distance(shapely.Point(at[1], at[0]))  # in degrees
def km(a, b): h = math.sin(math.radians(b[0] - a[0]) / 2) ** 2 + math.cos(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2; return 12742 * math.asin(min(1, math.sqrt(h)))
BIG = set("Q6256 Q3624078 Q3024240 Q48349 Q5107 Q1520223 Q165 Q9430 Q82794 Q10864048 Q15642541 Q28171280 Q1763527 Q7275 Q417175 Q107390 Q35657 Q12443800 Q467745 Q4835091 Q36784 Q1221156 Q1250464 Q1549591X Q179049 Q23442X Q46831 Q4022 Q93352 Q34763 Q105731 Q1620908 Q3455524 Q15239622 Q208511X Q133156 Q56061 Q161243 Q202216".split())
SMALL = get.load("classes.json", {})
CITY = set("Q515 Q1549591 Q3957 Q1637706 Q5119 Q486972 Q532 Q200250 Q7930989 Q15284 Q484170 Q747074 Q22865 Q262166 Q70208 Q2039348 Q174844 Q1093829 Q15127012 Q13220204 Q22674925 Q3327874 Q1066984 Q2264924 Q123705 Q5084 Q11879590 Q1852859 Q2983893 Q15273785 Q51929311 Q1115575 Q3184121 Q1907114 Q1187811 Q21672098 Q2616791 Q1363145 Q4286337 Q23012917 Q15661340 Q15303838 Q1131296 Q188509 Q15063611 Q3301053 Q2989470 Q15078955 Q3685430 Q498162 Q667509 Q18608871 Q2590631 Q15221310 Q12131624 Q1500350 Q56436498 Q1530824 Q634099 Q2514025".split())
built = set(SMALL.get("structure", [])) | set(SMALL.get("site", []))
def size(q):
    """0 a town, building or field; 1 not sure; 2 as big as a province or more."""
    k = set(W.get(q, {}).get("is", []));
    if k & {"Q515", "Q1549591", "Q1637706", "Q5119", "Q200250", "Q3957", "Q532", "Q486972", "Q15661340", "Q133442", "Q747074", "Q484170", "Q262166", "Q70208", "Q174844"} or k & CITY: return 0
    if k & BIG or W.get(q, {}).get("P36"): return 2
    if k & built: return 0
    return 1
COORD = re.compile(r"(-?\d+\.\d+)°\s*([NS])[,\s]+(-?\d+\.\d+)°\s*([EW])")
def article_at(e):
    for b in TEXT.get(e, {}).get("box", []):
        m = COORD.search(b)
        if m: return [round(float(m[1]) * (1 if m[2] == "N" else -1), 4), round(float(m[3]) * (1 if m[4] == "E" else -1), 4)]
WIDE_KIND = {"war", "campaign", "conflict", "rebellion", "revolution", "genocide", "famine", "epidemic", "storm", "flood", "heat wave", "protest", "election", "treaty", "independence", "coup", "referendum", "sport", "strike", "drought", "expedition"}
PADS = {}
for q, w in W.items():
    for k in ("Kennedy", "Cape Canaveral", "Baikonur", "Vandenberg", "Jiuquan", "Xichang", "Taiyuan", "Wenchang", "Plesetsk", "Guiana", "Tanegashima", "Uchinoura", "Satish Dhawan", "Mahia", "Wallops", "Starbase", "Vostochny", "Kapustin Yar", "Edwards"):
        if w.get("at") and re.search(rf"\b{k}\b", w.get("name") or "") and re.search(r"Space|Cosmodrome|Launch|LC-|Pad|Site|Base|Range|Starbase|Mahia", w["name"]) and k not in PADS: PADS[k] = w["at"]
PADS["Sriharikota"] = PADS.get("Satish Dhawan"); PADS["Kourou"] = PADS.get("Guiana"); PADS = {k: v for k, v in PADS.items() if v}
CI = json.load(open(HERE.parent / "site/data/cities.json")); CO = json.load(open(HERE.parent / "site/data/countries.json")); ST = json.load(open(HERE.parent / "site/data/states.json")); GAZ = collections.defaultdict(list); A2 = {}
for i, c in enumerate(CO): A2.setdefault(c["a2"], i)
for i, n in enumerate(CI["name"]): GAZ[flat(n)].append((CI["pop"][i], CI["lat"][i] / 1e3, CI["lon"][i] / 1e3, A2.get(CI["a2"][2 * i:2 * i + 2]), 0))
for n, c, a, b, _ in ST: GAZ[flat(n)].append((1, a, b, c, 1))
COUNTRY = {flat(c["name"]): i for i, c in enumerate(CO)} | {flat(c["short"]): i for i, c in enumerate(CO)} | {flat(k): next(i for i, c in enumerate(CO) if c["id"] == v) for k, v in {"england": "GBR", "scotland": "GBR", "wales": "GBR", "northern ireland": "GBR", "u.s.": "USA", "us": "USA", "united states": "USA", "uk": "GBR", "south korea": "KOR", "north korea": "PRK", "russia": "RUS", "burma": "MMR", "czech republic": "CZE", "iran": "IRN", "syria": "SYR", "vietnam": "VNM", "turkey": "TUR", "british india": "IND", "soviet union": "RUS", "palestine": "PSE", "drc": "COD"}.items()}
def geocode(e):
    """Reads 'Location: Kampot, Cambodia' in an infobox: a town or state counts only if its country (or state) stands there too."""
    t = boxed(TEXT.get(e), "location", "areas affected", "epicenter", "epicentre", "site", "place"); t = re.sub(r"\((?:now|present-day|modern|today)[^)]*?(?:in |-day )?([^()]*)\)", r", \1", t); w = [flat(x).strip() for x in re.split(r"[,;()/]| and | near | in | of |\bnear\b", t) if x.strip()]; w = [re.sub(r"^(the|northern|southern|eastern|western|central|modern|present-day|present day|now) ", "", x) for x in w]
    lands = [COUNTRY[x] for x in w if x in COUNTRY]
    for x in w:
        if x in COUNTRY or x not in GAZ: continue
        hit = [g for g in GAZ[x] if g[3] in lands] if lands else []
        if hit: g = max(hit, key=lambda g: (g[4] == 0 and g[0] > 0, g[0])); g = next((h for h in hit if h[4] == 1), g) if g[4] == 0 and g[0] < 20000 and any(h[4] for h in hit) else g; note["place read from the article's box"] += 1; show["box"].append((D[e].get("wiki"), t[:90], x, g[1:3], g[4])); return [g[1], g[2]], g[4] == 1, "box"
TOLD = re.compile(r"\b(?:in|at|near|on|outside|struck|hit|off) (?:the (?:city|town|port|village|capital|province|state) of |the capital,? |central |downtown |northern |southern |eastern |western )?((?:[A-ZÀ-Þ][\w'’-]+)(?:[ -][A-ZÀ-Þ][\w'’-]+){0,3})")
def told(e):
    """Last way out: 'signed in Tilsit', 'broke out in Lyon'. Counts only for a town of some size in a country the text or the database names; always marked as rough."""
    r = TEXT.get(e)
    if not r: return None
    t = " ".join(sentences(strip(r["text"]))[:4]); f = " " + re.sub(r"[^a-z0-9]+", " ", flat(t + " " + (r.get("about") or ""))) + " "; own = set(filter(lambda i: i is not None, (COUNTRY.get(flat(W.get(q, {}).get("name") or "~")) for q in P.get(e, {}).get("P17", [])))); lands = own or {i for n, i in COUNTRY.items() if len(n) > 3 and f" {n} " in f}
    for m in TOLD.finditer(t):
        w = m[1].split(" ")
        for n in range(len(w), 0, -1):
            x = flat(" ".join(w[:n]))
            if x in MONTH or x in COUNTRY or len(x) < 4: continue
            hit = [g for g in GAZ.get(x, []) if g[3] in lands and (g[0] >= 40000 or g[4])]
            if hit: g = max(hit, key=lambda g: g[0]); note["place read from the first lines"] += 1; show["told"].append((D[e].get("wiki"), t[max(0, m.start() - 30):m.end() + 12], g[1:])); return [g[1], g[2]], True, "told"
    if len(own) == 1 and D[e].get("s", 0) >= 12: c = CO[own.pop()]; note["only the country is known"] += 1; return c["at"], True, "country"
def nations(e): return [i for i in (BYNAME.get(flat(W.get(q, {}).get("name") or "~")) for q in P.get(e, {}).get("P17", [])) if i is not None]
def where(e, sort):
    """([lat, lon], rough, how) or None"""
    p = P.get(e, {}); a = sorted(p.get("at", []), key=lambda x: -x[2]); wd = a[0][:2] if a else None; art = article_at(e); own = nations(e); nat = own if len(own) and len(own) == len(p.get("P17", [])) else []
    if wd == [0, 0] or wd and abs(wd[0]) > 90: wd = None
    if sort == "spaceflight":
        for q in p.get("P1427", []):
            if W.get(q, {}).get("at"): return W[q]["at"], False, "launch site"
        b = boxed(TEXT.get(e), "launch site") + " ".join(W.get(q, {}).get("name") or "" for q in p.get("P1427", []))
        return next(((at, False, "launch site") for k, at in PADS.items() if k in b), None)
    if sort == "shipwreck":
        for s in SHIPS.get(e, {}).get("did", []):
            m = re.match(r"Point\((-?[\d.]+) (-?[\d.]+)\)", s[4] or "")
            if s[0] in ("Q906512", "Q30880545", "Q2620513") and m: return [round(float(m[2]), 4), round(float(m[1]), 4)], False, "wreck"
    if wd and art and km(wd, art) > 60:
        bad = [min((far(x, i) for i in nat), default=0) > 0.6 for x in (wd, art)]; show["coord"].append((D[e].get("wiki"), wd, art, round(km(wd, art)), bad))
        if bad[1] and not bad[0]: note["two places, database kept (article outside its country)"] += 1
        else: wd = art; note["two places, article kept"] += 1
    at = wd or art; loc = [q for q in p.get("P276", []) if W.get(q, {}).get("at") and q != "Q2"]
    if at:
        if nat and sort not in ("spaceflight", "shipwreck", "air crash", "expedition", "war", "campaign", "battle") and min(far(at, i) for i in nat) > 3:
            i = country(at); known = flat((TEXT.get(e) or {}).get("text", "") + " " + boxed(TEXT.get(e), "location", "areas affected", "epicenter", "epicentre"))
            if art and km(at, art) < 60 or loc and any(km(at, W[q]["at"]) < 300 for q in loc) or i >= 0 and flat(NAME[i]) in known or "gibraltar" in known or sort in ("nuclear test", "earthquake"): return at, size(loc[0]) > 0 if loc else False, "own"
            fix = next((W[q]["at"] for q in loc if min(far(W[q]["at"], i) for i in nat) < 1), None); note["place outside its country" + (", moved to its town" if fix else ", dropped")] += 1; show["outside"].append((D[e].get("wiki"), at, [NAME[i] for i in nat], fix)); return (fix, True, "town") if fix else None
        rough = sort in ("war", "campaign", "conflict", "genocide", "famine", "heat wave") or any(km(at, W[c]["at"]) < 3 for q in p.get("P17", []) for c in [q] if W.get(c, {}).get("at")); return at, rough, "own"
    if loc: loc.sort(key=lambda q: (size(q), -W[q].get("s", 0))); q = loc[0]; z = size(q); return (W[q]["at"], z > 0 or sort in ("war", "campaign", "battle", "siege") and z > 0 or sort in ("war", "campaign", "conflict", "genocide", "famine", "epidemic", "storm", "flood"), "town") if z < 2 or sort in WIDE_KIND or sort in ("earthquake", "disaster", "event", "conference", "attack", "massacre") and z < 2 else None
    town = [q for q in p.get("P131", []) if W.get(q, {}).get("at") and size(q) < 2]
    if town and sort not in ("war", "campaign"): return W[town[0]]["at"], size(town[0]) > 0, "town"
    g = geocode(e)
    if g: return g
    if sort in ("battle", "siege", "building", "founding", "earthquake", "sport"): return None
    g = told(e)
    if g: return g
    if sort in ("election", "referendum", "coup", "revolution", "protest", "epidemic", "independence"):
        for q in p.get("P17", []):
            for c in W.get(q, {}).get("P36", []):
                if W.get(c, {}).get("at"): return W[c]["at"], True, "capital"
    return None
# ---- kinds ----
ORDER = [("assassination", "assassination"), ("nuke", "nuclear test"), ("atom", "nuclear accident"), ("genocide", "genocide"), ("hijack", "hijacking"), ("terror", "attack"), ("bombing", "attack"), ("massacre", "massacre"), ("siege", "siege"), ("war", "war"), ("airraid", "air raid"), ("quake", "earthquake"), ("eruption", "eruption"), ("tsunami", "tsunami"), ("cyclone", "storm"), ("flood", "flood"), ("famine", "famine"), ("pandemic", "epidemic"), ("epidemic", "epidemic"), ("landslide", "landslide"), ("avalanche", "avalanche"), ("heat", "heat wave"), ("air", "air crash"), ("train", "rail accident"), ("spill", "oil spill"), ("shipwrecking", "shipwreck"), ("spaceflight", "spaceflight"), ("mission", "spaceflight"), ("launch", "spaceflight"), ("launched", "spaceflight"), ("shipwreck", "shipwreck"), ("sunk", "shipwreck"), ("coup", "coup"), ("revolution", "revolution"), ("rebellion", "rebellion"), ("battle", "battle"), ("campaign", "campaign"), ("shooting", "attack"), ("kidnapping", "kidnapping"), ("fire", "fire"), ("treaty", "treaty"), ("riot", "riot"), ("referendum", "referendum"), ("election", "election"), ("strike", "strike"), ("protest", "protest"), ("explosion", "explosion"), ("operation", "campaign"), ("disaster", "disaster"), ("council", "conference"), ("summit", "conference"), ("trial", "trial"), ("coronation", "coronation"), ("wedding", "wedding"), ("fair", "world fair"), ("conference", "conference"), ("concert", "concert"), ("festival", "festival"), ("game", "sport"), ("final", "sport"), ("expedition", "expedition"), ("discovery", "discovery"), ("conflict", "conflict"), ("ancient", "founding"), ("city", "founding"), ("capital", "founding"), ("opened", "building"), ("made", "building")]
CLASS = {"Q3002150": "air crash", "Q3149875": "air crash", "Q24871403": "road accident", "Q3241045": "epidemic", "Q12708896": "sport", "Q80716240": "sport", "Q32096": "sport", "Q59658968": "sport", "Q135976384": "sport", "Q137592217": "sport", "Q3327913": "sport", "Q121909180": "sport", "Q106043413": "sport", "Q107540719": "sport", "Q178750": "sport", "Q130192067": "sport", "Q27889498": "sport", "Q110288240": "concert", "Q8081": "storm", "Q132821": "murder", "Q149086": "murder", "Q750215": "attack", "Q473853": "attack", "Q109217482": "attack", "Q61039291": "attack", "Q1174599": "attack", "Q208383": "treaty", "Q321839": "treaty", "Q2761147": "conference", "Q111161": "conference", "Q60186": "meteorite", "Q1464916": "independence", "Q180684": "conflict", "Q766875": "conflict", "Q88178910": "assassination", "Q175331": "protest", "Q1309431": "disaster", "Q171558": "disaster", "Q201676": "funeral", "Q106673346": "disaster"}
def kind(e):
    g = set(GROUP.get(e, [])); k = D[e].get("is", [])
    if "Q198" in k and "genocide" not in g: return "war"
    if g & {"battle"} and "Q178561" in k: return "battle"
    if g & {"rebellion"} and "Q124734" in k: return "rebellion"
    for a, b in ORDER:
        if a in g: return b
    return next((CLASS[x] for x in k if x in CLASS), "event")
# ---- the list somebody wrote by hand ----
def byhand():
    out = []
    for part in more.PARTS:
        for l in part.strip().split("\n"):
            b = l.split(" | "); x = {"page": b[0].strip()} | dict(f.split("=", 1) for f in (b[1].strip().split(" ; ") if len(b) > 1 else []) if f.strip()); x = {k.strip(): v.strip() for k, v in x.items()}; 
            if x["page"] not in TITLES or not TITLES[x["page"]]["id"] or x.get("p") and x["p"] not in TITLES: print("not looked up yet:", x["page"]); continue
            x["id"] = TITLES[x["page"]]["id"]; out.append(x)
    return out
def written(d):
    """A date from the list: 1853-04-16, -261, 1632/1653, ~1450"""
    def one(t):
        m = re.fullmatch(r"(~?)(-?\d+)(?:-(\d\d))?(?:-(\d\d))?", t); return int(m[2]), int(m[3] or 0), int(m[4] or 0), "about" if m[1] else "day" if m[4] else "month" if m[3] else "year"
    a, _, b = d.partition("/"); return one(a), one(b) if b else None
TYPES = r"rover|spacecraft|satellite|statue|festival|nuclear test|disambiguation|airport|ship|bathyscaphe|building|hominid|country|tennis|1st generation"
def title(e): t = D[e].get("wiki") or D[e].get("name") or ""; return re.sub(rf" \((?:[^)]*\d[^)]*|{TYPES})\)$", "", t)
def strip(t):
    """The first lines of an article without the brackets that hold other alphabets and sounds."""
    out, deep, buf = [], 0, ""
    for ch in t:
        if ch == "(": deep += 1
        if deep: buf += ch
        else: out.append(ch)
        if ch == ")" and deep:
            deep -= 1
            if not deep:
                bad = re.search(r"pronounc|romani[sz]ed|\blit\.|\bIPA\b|listen|also known|or simply|\[|;|:|[^\x00-\u024f–—‘’“”°′″×−…]|\b(?:Arabic|French|German|Spanish|Italian|Latin|Greek|Turkish|Russian|Portuguese|Dutch|Polish)\b", buf); 
                if not bad and len(buf) < 90: out.append(buf)
                buf = ""
    t = "".join(out) if not deep else t; t = re.sub(r"\[[^\]]{0,12}\]", "", t); return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s+", " ", t.replace("—", ", ").replace("–", "–"))).strip()
NOEND = re.compile(r"(?:\b(?:St|Mt|Dr|Mr|Mrs|Ms|Jr|Sr|Gen|Lt|Col|Maj|Capt|Sgt|Adm|Brig|No|Nos|vs|c|ca|fl|r|d|b|lit|approx|Inc|Ltd|Co|Rev|Hon|Prof|Fr|Ft|v|cf|etc|i\.e|e\.g|Jan|Feb|Aug|Sept|Oct|Nov|Dec|Op|pp|Vol|Cdr|Cmdr|Pvt|Sen|Gov|Pres|Bros|Mts|km|ft|mi|hrs|a\.m|p\.m|U\.S|U\.N|U\.K|B\.C|A\.D|Mass|Calif|Ave)|\b[A-Z])\.$")
def sentences(t):
    out, start = [], 0
    for m in re.finditer(r"[.!?][\"”’')]*\s+(?=[A-Z0-9“\"'(])", t):
        if NOEND.search(t[start:m.start() + 1]): continue
        out.append(t[start:m.end()].strip()); start = m.end()
    if t[start:].strip(): out.append(t[start:].strip())
    return out
def unhat(t, title):
    """The dataset puts a second name from the box in front of the text: 'Toyohara Yuzhno-Sakhalinsk is a city'."""
    i = t.find(title); j = i - 4 if i >= 4 and t[i - 4:i] in ("The ", "the ") else i; head = t[:max(j, 0)].strip(); return t[j:] if 0 < j <= 90 and head and not re.search(r"[.,:]|\b(?:is|was|were|are|and|by|when|after|during)\b", head) and all(w[0].isupper() or w[0].isdigit() or not w[0].isascii() or w in ("of", "the", "in", "de", "at") for w in head.split()) and not re.match(r"(?:The|On|In|A|An|At|During|After)\b", head) else t
def lead(t, room=330):
    ss = sentences(strip(t.split("\n")[0] if len(t.split("\n")[0]) > 60 else t.replace("\n", " ")))
    if not ss: return ""
    s = ss[0]
    if len(ss) > 1 and (len(s) + len(ss[1]) < room or len(s) < 70): s += " " + ss[1]
    if len(s) > 480: s = s[:460].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s if re.search(r"[.!?…][\"”’')]*$", s) else (s + "." if len(s) < 470 else s)
FACTOR = {"founding": .2, "building": .4, "sport": .55, "election": .4, "referendum": .45, "spaceflight": .62, "conference": .6, "concert": .5, "festival": .45, "treaty": .8, "world fair": .7, "storm": .8, "heat wave": .7, "air crash": .85, "shipwreck": .7, "epidemic": .75, "event": .8, "murder": .7, "funeral": .7, "kidnapping": .8, "attack": .9, "discovery": .8, "expedition": .9}
FLOOR = {"election": 14, "referendum": 12, "conference": 12, "concert": 12, "festival": 14, "sport": 20, "founding": 70, "building": 28, "spaceflight": 10, "storm": 8, "murder": 18, "event": 9, "wedding": 6, "funeral": 12, "epidemic": 9, "heat wave": 8, "treaty": 6, "strike": 5, "conflict": 8, "campaign": 9, "shipwreck": 9, "sport": 20, "air crash": 7}
SOUTH = {"India", "Pakistan", "Bangladesh", "Nepal", "Sri Lanka", "Bhutan", "Maldives", "Afghanistan", "Myanmar"}
LESS = {"Asia": .62, "Africa": .5, "South America": .55, "Oceania": .55}
def words(t): return [w for w in re.split(r"[^a-z0-9]+", flat(t).replace("’", "").replace("'", "")) if w]
def value(d):  # a date as a number to sort by
    y, m, dd = d[:3]; return (y if y > 0 else y + 1) + (max(m, 1) - 1) / 12 + max(dd - 1, 0) / 372
def main():
    hand = byhand(); own = {x["id"]: x for x in hand if "t" not in x and "d" not in x}; plain = {TITLES[p]["id"] for p in TITLES}; recs = {}; lost = collections.Counter(); need = []
    for e, g in GROUP.items():
        x = own.get(e)
        if not x and "extra" in g: continue
        if e not in D: continue
        d = D[e]; s = d.get("s", 0); k = (x or {}).get("k") or kind(e); wiki = d.get("wiki")
        if not wiki or re.match(r"(List|Lists|Timeline|Outline|Index|Bibliography|Category|Casualties|Order of battle|Aftermath|Media|Reactions) (of|in|to) |.* order of battle$|.*\b(squads|medal table|qualification)\b", wiki): lost["no article or a list"] += 1; continue
        if not x and s < min(FLOOR.get(k, 5), 5 if k not in FLOOR else 99): lost["too few languages"] += 1; continue
        if e not in TEXT and s >= 8: need.append((s, e, wiki))
        if k == "spaceflight" and not x and re.search(r"\b(?:proposed|cancell?ed|planned|will be|is expected|scheduled to)\b", TEXT.get(e, {}).get("text", "")[:260]): lost["never flew"] += 1; continue
        w = when(e, k)
        if not w: lost["no date, or the article does not know it"] += 1; x and show["hand"].append((x["page"], "no date")); continue
        a, b, how = w
        if how == "unread" and not x: lost["article not read"] += 1; continue
        if how == "unsure" and not x: lost["date not in the article"] += 1; show["unsure"].append((wiki, a)); continue
        if a[0] > 2026 or (a[0] < -4500 and k != "founding"): lost["odd year"] += 1; continue
        recs[e] = {"id": e, "q": e, "t": x.get("t", title(e)) if x else title(e), "k": k, "a": a, "b": b, "s": s, "wiki": TEXT[e]["wiki"] if e in TEXT else wiki, "hand": bool(x), "more": (x or {}).get("w", ""), "x": x, "how": how, "open": k in ("war", "conflict", "campaign", "rebellion", "protest") and not b and not best(e, "at") and not best(e, "end") and best(e, "start") is not None}
    # places; a war without one stands where its best known battle was
    kids = collections.defaultdict(list); names = {flat(r["wiki"]): e for e, r in recs.items()} | {flat(D[e].get("name") or "~"): e for e in recs}
    for e, r in recs.items():
        up = [q for q in P.get(e, {}).get("P361", []) if q in recs and q != e and recs[q]["k"] in ("war", "campaign", "conflict", "rebellion", "revolution", "siege", "battle", "genocide", "expedition", "epidemic", "event", "massacre", "protest")]
        for b in (TEXT.get(e, {}).get("box", []) if r["k"] in ("battle", "siege", "campaign", "massacre", "war", "conflict", "air raid", "treaty", "attack") else [])[:3]:
            m = re.search(r"Part of (?:the )?(.+)", b); up += [names[q] for q in (flat(z).strip() for z in re.split(r",| and |/|;| during | in | of the ", re.sub(r"\bthe ", "", m[1])) + [m[1]]) if q in names and names[q] != e] if m else []
        up = [q for q in dict.fromkeys(up) if value(recs[q]["a"]) <= value(r["a"]) + 1.2 and value((recs[q]["b"] or recs[q]["a"])) >= value(r["a"]) - 1.2]
        long = lambda q: value(recs[q]["b"] or recs[q]["a"]) - value(recs[q]["a"]); up = [q for q in up if long(q) >= long(e) and not (long(q) == long(e) and recs[q]["s"] <= r["s"])]
        if up: up.sort(key=lambda q: (recs[q]["k"] != "war", long(q))); r["up"] = up[0]; kids[up[0]].append(e)
    for e in list(recs):
        r = recs[e]; x = r["x"]; p = (x or {}).get("p") or more.AT.get((x or {}).get("page")); p = p if p in TITLES else None; w = None
        if p and (TITLES[p]["at"] and TITLES[p]["at"][1] is not None or W.get(TITLES[p]["id"], {}).get("at")): r["at"] = TITLES[p]["at"] or W[TITLES[p]["id"]]["at"]; r["rough"] = r["k"] in ("war",) or size(TITLES[p]["id"]) == 2; r["how2"] = "hand"; continue
        w = where(e, r["k"])
        if w: r["at"], r["rough"], r["how2"] = w
    def below(e, seen): 
        for q in kids.get(e, []):
            if q not in seen: seen.add(q); below(q, seen)
        return seen
    for e in list(recs):
        r = recs[e]
        if "at" in r: continue
        c = sorted((q for q in below(e, set()) if q in recs and "at" in recs[q] and not recs[q]["rough"]), key=lambda q: -recs[q]["s"])
        if c: r["at"], r["rough"], r["how2"] = recs[c[0]]["at"], True, "battle"; continue
        lost["no place"] += 1; r["x"] and show["hand"].append((r["wiki"], "no place")); del recs[e]
    for x in hand:  # firsts and foundings that have no event of their own
        if "t" not in x and "d" not in x: continue
        q = x["id"]; p = TITLES.get(x.get("p") or more.AT.get(x["page"]) or x["page"]) or TITLES[x["page"]]; at = p["at"] if p["at"] and p["at"][0] is not None else W.get(p["id"], {}).get("at") or (P.get(q, {}).get("at") or [[None]])[0][:2]
        if not at or at[0] is None:
            if "d" not in x and q in recs: recs[q]["t"] = x.get("t", recs[q]["t"]); recs[q]["more"] += " " + x.get("w", ""); recs[q]["hand"] = True; recs[q]["k"] = x.get("k", recs[q]["k"]); continue
            if q in GROUP and "d" not in x: at = (where(q, x.get("k", "event")) or [None])[0]
            if not at or at[0] is None: show["hand"].append((x["page"], x.get("t"), "no place")); continue
        if "d" in x: a, b = written(x["d"]); i = re.sub(r"[^a-z0-9]+", "-", flat(x.get("t") or x["page"])).strip("-"); 
        else:
            w = when(q, x.get("k") or kind(q))
            if not w: show["hand"].append((x["page"], x.get("t"), "no date")); continue
            a, b, _ = w; i = q
        s = D.get(q, {}).get("s", 20); recs[i] = {"id": i, "q": q, "t": x.get("t") or x["page"], "k": x.get("k") or kind(q), "a": a, "b": b, "s": s if i == q else min(s * .45, 72), "wiki": TEXT[q]["wiki"] if q in TEXT else p["wiki"] if x["page"] == x.get("p") else TITLES[x["page"]]["wiki"], "hand": True, "more": x.get("w", ""), "x": x, "how": "hand", "at": [round(at[0], 4), round(at[1], 4)], "rough": x.get("k") == "independence", "how2": "hand", "first": "d" in x}
    # country, weight, choice
    for e, r in list(recs.items()):
        r["c"] = country(r["at"], 0 if r["k"] in ("shipwreck",) else .8); con = CONT[r["c"]] if r["c"] >= 0 else "Sea"; con = "Asia" if con.startswith("Seven") and 0 else con; r["con"] = con; land = NAME[r["c"]] if r["c"] >= 0 else ""; south = land in SOUTH
        r["w"] = r["s"] * (1 if r.get("first") else FACTOR.get(r["k"], 1)) * (1.3 if r["hand"] else 1) * (1.25 if south else 1)
        need_s = FLOOR.get(r["k"], 7) * LESS.get(con, 1) * (.8 if south else 1)
        if not r["hand"] and r["s"] < max(3, need_s): lost["below the line"] += 1; del recs[e]
    # twins
    seen = {}; order = sorted(recs, key=lambda e: (-recs[e]["hand"], -recs[e]["w"])); byday = collections.defaultdict(list)
    for e in order:
        r = recs[e]; key = (" ".join(sorted(set(words(r["t"])))), r["a"][0]); tw = set(words(r["t"])) - {"the", "of", "in", "and", "at", "on", "a", "battle", "siege"} - {str(r["a"][0])}; twin = seen.get(key)
        for q in byday[r["a"][:2]] if r["a"][1] else []:
            o = recs[q]; ow = set(words(o["t"])) - {"the", "of", "in", "and", "at", "on", "a", "battle", "siege"} - {str(o["a"][0])}
            if r.get("up") == q or o.get("up") == e or r["a"][:3] != o["a"][:3] or r["q"] == o["q"]: continue
            both = len(tw & ow); same = both / max(1, min(len(tw), len(ow)))
            if same >= .99 and (r["k"] == "shipwreck" or km(r["at"], o["at"]) < 60 and r["k"] == o["k"]): twin = q; break
        if twin and not (r["hand"] and recs[twin]["hand"]): lost["twin"] += 1; show["twin"].append((r["t"], recs[twin]["t"], r["a"][0])); recs[twin]["more"] += " " + r["t"]; r["gone"] = twin; continue
        seen[key] = e; byday[r["a"][:2]].append(e)
    recs = {e: r for e, r in recs.items() if "gone" not in r}
    print(len(recs), "events;", dict(lost)); print(dict(note)); need.sort(reverse=True); (RAW / "need.json").write_text(json.dumps([n for n in need if n[1] not in TEXT])); print(len(need), "articles with 8 languages or more not read yet")
    print(collections.Counter(r["k"] for r in recs.values()).most_common()); print(collections.Counter(r["con"] for r in recs.values()).most_common()); print(sorted(collections.Counter(max(-30, cent(r["a"][0])) for r in recs.values()).items())); print(collections.Counter(r["how2"] for r in recs.values()), sum(r["rough"] for r in recs.values()), "rough"); print("South Asia", sum(NAME[r["c"]] in SOUTH for r in recs.values() if r["c"] >= 0))
    return recs, kids
# ---- the small files ----
def code(d):
    y, m, dd, how = d; m = {"decade": 13, "century": 14, "about": 15}.get(how, m); dd = 0 if m > 12 else dd; return (1 if y > 0 else -1) * (abs(y) * 10000 + m * 100 + dd)
def whole(x):
    """A hand-made entry speaks of one moment in a long article: the sentence that names its year is the one to show."""
    y = str(abs(x["a"][0])); t = TEXT.get(x["q"], {}).get("text", ""); ss = sentences(strip(t)); hit = [s for s in ss if re.search(rf"\b{y}\b", s) and len(s) < 420]; return hit[0] if hit else lead(t)
def pack(recs, most=18500):
    order = sorted(recs, key=lambda e: -recs[e]["w"])[:most]; at = {e: i for i, e in enumerate(order)}; top = math.log(1 + recs[order[0]]["w"]); kinds = sorted({recs[e]["k"] for e in order}); lands = sorted({NAME[recs[e]["c"]] for e in order if recs[e]["c"] >= 0})
    I = dict(kinds=kinds, lands=lands, q=[], t=[], d=[], e={}, a=[], o=[], k="", r="", c=[], p={}, s=[], w=[], f=[]); say = {}
    for i, e in enumerate(order):
        r = recs[e]; I["q"].append(int(e[1:]) if re.fullmatch(r"Q\d+", e) else e); I["t"].append(r["t"]); I["d"].append(code(r["a"]))
        if r["b"] and code(r["b"]) != code(r["a"]): I["e"][i] = code(r["b"])
        I["a"].append(round(r["at"][0] * 1000)); I["o"].append(round(r["at"][1] * 1000)); I["k"] += chr(48 + kinds.index(r["k"])); I["r"] += str((1 if r["rough"] else 0) + (2 if r.get("open") and not r["b"] else 0)); I["c"].append(lands.index(NAME[r["c"]]) if r["c"] >= 0 else -1); I["s"].append(round(100 * math.log(1 + r["w"]) / top))
        up = r.get("up"); seen = {e}
        while up and up not in at and up in recs and up not in seen: seen.add(up); up = recs[up].get("up")
        if up in at and at[up] != i: I["p"][i] = at[up]
        pr = P.get(r["q"], {}); have = set(words(r["t"])); more_w = []; room = 110 if r["w"] > 40 else 60 if r["w"] > 14 else 34
        who = [W.get(q, {}).get("name") or "" for q in pr.get("P276", [])[:2]] + ([D[q].get("name") or "" if q in D else W.get(q, {}).get("name") or "" for q in pr.get("P710", [])[:6]] if r["k"] in ("war", "conflict", "campaign", "treaty") else [])
        for w in words(r["more"]) + [w for n in who for w in words(n)] + ([] if r.get("first") else [w for n in pr.get("also", []) if n.isascii() or r["w"] > 40 for w in words(n)]):
            if w in have or len(w) < 2 or w in ("the", "of", "in", "and", "at", "on", "to", "de", "by", "for") or w == str(abs(r["a"][0])): continue
            if room < len(w) and w not in words(r["more"]): continue
            have.add(w); more_w.append(w); room -= len(w) + 1
        I["w"].append(" ".join(more_w)); t = TEXT.get(r["q"], {}); s = (whole(r) if r.get("first") else lead(unhat(t.get("text", ""), title(r["q"])))) or (P.get(r["q"], {}).get("say") or D.get(r["q"], {}).get("say") or ""); say[i] = [s, r["wiki"]] if r["wiki"] != r["t"] else [s]
    OUT.mkdir(parents=True, exist_ok=True); [f.unlink() for f in OUT.glob("*.json")]; dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")); size_ = lambda x: len(dump(x).encode()); part = {}; n = 0; got = 0
    for i in sorted(say, key=lambda i: (abs(I["d"][i]) // 10000 * (1 if I["d"][i] > 0 else -1), i)):  # texts by period
        z = size_(say[i]) + 9; y = recs[order[i]]["a"][0]
        if got + z > 640000 and I["f"] and y != last: (OUT / f"{n}.json").write_text(dump(part)); n += 1; part = {}; got = 0
        if not part: I["f"].append(y)
        part[i] = say[i]; got += z; last = y
    (OUT / f"{n}.json").write_text(dump(part)); (OUT / "index.json").write_text(dump(I)); fs = {f.name: f.stat().st_size for f in OUT.glob("*.json")}; print(len(order), "events packed;", fs, sum(fs.values())); print("no text:", sum(not v[0] for v in say.values()), "| parents:", len(I["p"]), "| rough:", I["r"].count("1") + I["r"].count("3"))
def handcheck():
    """Looks for the year of every hand-written date in the article it is taken from."""
    full = load("full.json", {}); no = [(x["page"], x["d"]) for x in byhand() if "d" in x and not x["d"].startswith("~") and str(abs(written(x["d"])[0][0])) not in full.get(TITLES[x["page"]]["wiki"], "") + TEXT.get(x["id"], {}).get("text", "")]; print("hand-written dates whose year is not in the article:", no)
if __name__ == "__main__": handcheck(); pack(main()[0])

