"""Agents 1-2: creative director (concept -> brief) and scriptwriter (brief -> lines). Offline and rule based."""
import json,os,random,re
from story.bank import *
HIST=os.path.join(os.path.dirname(__file__),"..","..","output","history.json")
def history():
    try: return json.load(open(HIST))
    except (OSError,ValueError): return []
def director(job):
    c=job["concept"].lower(); s=job["settings"]; score={k:sum(w in c for w in v["keys"]) for k,v in DANGERS.items()}
    best=max(score.values()); danger=s.get("danger") or (max(score,key=score.get) if best else random.Random(c).choice(list(DANGERS)))
    m=re.search(r"\b(\d{1,2})\s*(?:-?\s*)sec",c); w=re.search(r"\b("+"|".join(NUM[3:])+r")\s+sec",c)
    n=int(m.group(1)) if m else NUM.index(w.group(1)) if w else 7; n=max(3,min(10,n))
    return dict(plot="escape",danger=danger,countdown=n,matched=bool(best),time=s.get("time") or dict(fire="day",collapse="sunset",tnt="day")[danger],
        note="" if best else f"No known danger in the concept, so '{danger}' was chosen.")
def script(job):
    b=job["brief"]; D=DANGERS[b["danger"]]; used={h.get("signature") for h in history()}; n=b["countdown"]; f=dict(n=n,N=NUM[n].capitalize(),M=NUM[n-1])
    for i in range(60):
        r=random.Random(job["seed"]*101+i); pick={k:r.choice(D[k]) if k in("hook","turn") else D["end"] if k=="end" else r.choice(COMMON[k]) for k in ORDER}; title=r.choice(D["title"])
        sig="|".join([title,*pick.values()])
        if sig not in used: break
    fmt=lambda k,s:s.format(**f) if s.startswith("{N}") or k!="hook" else s.format(**{**f,"N":NUM[n]})
    lines=[dict(id=k,text=re.sub(r"\{M\}",NUM[n-1],fmt(k,pick[k]))) for k in ORDER]
    tags=["#minecraft","#oneblock","#shorts"]
    return dict(title=title.format(**f),lines=lines,signature=sig,description=f"{title.format(**f)}. I tossed the slime block... and it saved me.\n\nMinecraft-inspired animation made with an original block engine. Not official, not affiliated with Mojang or Microsoft.\n\n"+" ".join(tags),tags=tags)
