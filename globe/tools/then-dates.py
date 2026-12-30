"""Checks the date of every past event against the years written in its own title and text.
Prints how many agree, and a sample of those that do not. Most of these are right too: their text only names other years."""
import json, pathlib, re, sys, random
D = pathlib.Path(__file__).parent.parent / "site/data/past/events"; I = json.loads((D / "index.json").read_text()); n = len(I["t"]); say = {}
for k in range(len(I["f"])):
    for i, x in json.loads((D / f"{k}.json").read_text()).items(): say[int(i)] = x[0]
year = lambda c: int(abs(c) // 10000) * (1 if c > 0 else -1); how = lambda c: abs(c) // 100 % 100
bad, seen, none = [], 0, 0
for i in range(n):
    a = year(I["d"][i]); b = year(I["e"][str(i)]) if I["e"].get(str(i)) else a
    if a < 1000: none += 1; continue
    slack = 10 if how(I["d"][i]) == 13 else 100 if how(I["d"][i]) == 14 else 6 if how(I["d"][i]) == 15 else 1
    fits = lambda ys: any(a - slack <= y <= b + slack for y in ys); title = [int(y) for y in re.findall(r"\b(1\d{3}|20[0-2]\d)\b", I["t"][i])]; text = [int(y) for y in re.findall(r"\b(1\d{3}|20[0-2]\d)\b", say.get(i, ""))]
    text += [y // 100 * 100 + int(t) for y, t in ((int(y), t) for y, t in re.findall(r"\b(1\d{3}|20[0-2]\d)[–-](\d{2})\b", say.get(i, "") + " " + I["t"][i]))]
    if title and not fits(title) and not fits(text): bad.append(i); seen += 1; continue
    if not text: none += 1 if not title else 0; seen += 1 if title else 0; continue
    seen += 1
    if not fits(text) and not fits(title): bad.append(i)
print(f"{n} events, {seen} could be checked, {len(bad)} do not fit, {none} name no year or are older than AD 1000")
random.seed(4)
for i in random.sample(bad, min(26, len(bad))): print(I["d"][i], I["e"].get(str(i)), "|", I["t"][i], "|", say.get(i, "")[:170])
