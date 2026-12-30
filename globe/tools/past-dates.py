# True start and end years: the maps jump from frame to frame, so where the Wikidata item named by Cliopatria has a year close by, that year is shown.
# usage: python3 -I past-dates.py <work folder>   reads wq.json and map/rows.pkl, writes map/dates.json
import json, pickle, sys, collections, re
from pathlib import Path
W=Path(sys.argv[1]); wq=json.load(open(W/"wq.json")); R=pickle.load(open(W/"map/rows.pkl","rb")); years=json.load(open(W/"map/years.json"))
def yr(t): 
    m=re.match(r"([+-]?)(\d+)-",t); 
    if not m: return None
    y=int(m[2]); return -(y+1) if m[1]=="-" else (y or -1) # SPARQL counts a year 0, people do not
span=collections.defaultdict(lambda:[9999,-9999]); q={}
for r in R:
    p=r[0]
    if p["Type"]!="POLITY": continue
    n0=p["Name"]; k=(n0[1:-1] if n0[0]=="(" and n0[-1]==")" else n0, p["Wikipedia"]); s=span[k]; s[0]=min(s[0],p["FromYear"]); s[1]=max(s[1],p["ToYear"]); q[k]=p["Wikidata"]
out={}; 
def tol(y): return 3 if y>=1900 else 8 if y>=1700 else 15 if y>=1000 else 25 if y>=0 else 40
prev=lambda y: max([a for a in years if a<y] or [y]); nxt=lambda y: min([a for a in years if a>y] or [y])
n=ok0=ok1=0; miss=[]
for k,(a,b) in span.items():
    c=wq.get(q[k])
    if not c: continue
    c=[(p,yr(t),int(pr),rk) for p,t,pr,rk in c if int(pr)>=9 and "epr" not in rk]
    s=[y for p,y,_,_ in c if p in("P571","P580") and y]; e=[y for p,y,_,_ in c if p in("P576","P582") and y]
    f=g=None
    if s:
        f=min(s,key=lambda y:abs(y-a)); n+=1; good=min(prev(a),a-tol(a))<=f<=a+tol(a)
        if good: ok0+=1
        else: miss.append((a-f,k[0],"start map",a,"wd",f)); f=None
    if e and b<2024:
        g=min(e,key=lambda y:abs(y-b)); good=b-tol(b)<=g<=max(nxt(b),b+tol(b))
        if good: ok1+=1
        else: miss.append((g-b,k[0],"end map",b,"wd",g)); g=None
    if f is not None or g is not None: out["|".join(k)]=[f if f is not None else a, g if g is not None else b]
json.dump(out,open(W/"map/dates.json","w"),ensure_ascii=False)
print(len(span),"states",n,"with a start in wikidata",ok0,"agree; ends agree",ok1,"kept",len(out),"misses",len(miss))
