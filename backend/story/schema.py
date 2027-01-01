"""Checks a written story before anything is rendered. Prints the action list with: python backend/story/schema.py [story.json]"""
import difflib,os,re,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
BANNED="subscribe|insane|hey guys|you won't believe|creeper|steve|herobrine|ender ?man|ender dragon|roblox"
STRONG=dict(talk=0,look=0,cheer=0,heal=0)
OPEN=("lightning","tnt","fire","collapse","lava","iron_rain","monster")   # dangers a stranger understands on the first frame, sound off
AFTER=("talk","look","cheer","heal","hurt","night","day","collapse","explode","lava","drain","fire","lightning","tnt","animals","monster","roar")
def check(s,history=()):
    from gameplay.sandbox import ACTIONS,BLOCKS
    e=[]; L=s.get("lines") or []; T=" ".join(l.get("text","") for l in L); n=len(T.split())
    if not 7<=len(L)<=16: e.append("use 7 to 16 beats")
    if not 65<=n<=125: e.append(f"{n} words; use 65 to 125 (about 20 to 38 seconds, as long as the story needs)")
    if not 10<=len(s.get("title",""))<=70: e.append("title must be 10 to 70 characters")
    if re.search(BANNED,(T+s.get("title","")+s.get("description","")).lower()): e.append("banned word: "+re.search(BANNED,(T+s.get("title","")+s.get("description","")).lower())[0])
    if L and len(L[0]["text"].split())>16: e.append("first line must be 16 words or fewer")
    if L and L[0].get("action") not in OPEN: e.append("the first beat must show the danger on the very first frame: "+", ".join(OPEN))
    acts=[l.get("action") for l in L]
    for i,l in enumerate(L):
        a=l.get("action"); p=l.get("params",{})
        if a not in ACTIONS: e.append(f"beat {i+1}: unknown action {a}")
        if a=="break_block" and p.get("block") not in BLOCKS: e.append(f"beat {i+1}: block must be one of {', '.join(BLOCKS)}")
        if a in("break_block","tree","hut","tnt","iron_rain","jackpot","animals","launch","explode","collapse") and len(l["text"].split())<4: e.append(f"beat {i+1}: line too short for {a} (4+ words)")
        if a=="fall" and i<len(L)-1: e.append("'fall' only works as the last beat")
        if a in("chomp","roar","feed","monster_falls") and "monster" not in acts[:i]: e.append(f"beat {i+1}: {a} needs an earlier monster beat")
        if a in("chomp","feed","monster_falls") and len(l["text"].split())<4: e.append(f"beat {i+1}: line too short for {a} (4+ words)")
        if a=="monster_falls" and "monster_falls" in acts[:i] : e.append("monster_falls only once")
        if a in("chomp","roar","feed") and "monster_falls" in acts[:i] and "monster" not in acts[acts.index("monster_falls"):i]: e.append(f"beat {i+1}: he already fell; bring him back with monster first")
        if a=="explode" and "tnt" not in acts[:i]: e.append(f"beat {i+1}: explode needs an earlier tnt beat")
        if a=="animals" and p.get("kind","chicken") not in("chicken","pig","sheep"): e.append(f"beat {i+1}: unknown animal")
        if l.get("cue") and l["cue"].lower() not in re.sub(r"[^a-z' ]"," ",l["text"].lower()).split(): e.append(f"beat {i+1}: cue word is not in the line")
        if i>1 and acts[i]==acts[i-1]==acts[i-2]: e.append(f"beat {i+1}: same action three times in a row")
    if "escape" in acts:
        k=acts.index("escape"); p=L[k].get("params",{})
        if acts.count("escape")>1 or k<len(L)/2: e.append("escape: once, in the second half")
        if any(a not in AFTER for a in acts[k+1:]): e.append("after escape only: "+", ".join(AFTER))
        if not 2<=int(p.get("blocks",4))<=5 or not 1<=int(p.get("gap",1))<=2: e.append("escape: blocks 2-5, gap 1-2")
        if len(L[k]["text"].split())<6: e.append("escape needs a line of 6+ words")
    if any(l.get("params",{}).get("goal") for l in L) and "escape" not in acts: e.append("goal needs an escape beat later")
    if len(set(acts)-set(STRONG))<5: e.append("use at least 5 different event actions")
    for h in list(history)[-30:]:
        r=difflib.SequenceMatcher(None,acts,h.get("actions") or []).ratio()
        if h.get("title","").lower()==s.get("title","").lower(): e.append("title already used")
        elif r>.7: e.append(f"too similar to '{h['title']}' ({r:.0%} same order of events)")
    return e
THREAT=OPEN+("explode","hurt","chomp","roar")
def shorts_rules(s):
    """what our own numbers ask of a Short (31 Dec 2026): most viewers leave at 4-6 s when the danger pauses, and lists of unrelated dangers lose people"""
    L=s.get("lines") or []; e=[]
    for i,l in enumerate(L[:3]):
        if l.get("action") not in THREAT: e.append(f"beat {i+1}: the danger may not pause in the first 7 seconds; use one of "+", ".join(THREAT))
    if not any(l.get("action") in("hurt","collapse","explode","chomp") for l in L[1:3]): e.append("beat 2 or 3 must cost the player something you can see: hurt, collapse, explode or chomp")
    k={"tnt" if l.get("action")=="explode" else l.get("action") for l in L}&set(OPEN)-{"collapse"}
    if len(k)>2: e.append("one threat that grows, not a list: use at most 2 of monster, lightning, tnt, fire, lava, iron_rain (this story has "+", ".join(sorted(k))+")")
    return e
if __name__=="__main__":
    import json
    if len(sys.argv)>1:
        from agents.writers import history; d=json.load(open(sys.argv[1])); r=check(d,history())+shorts_rules(d); print("OK" if not r else "\n".join(r)); sys.exit(bool(r))
    from gameplay.sandbox import ACTIONS,BLOCKS; print("\n".join(f"{k}: {v}" for k,v in ACTIONS.items())); print("blocks:",", ".join(BLOCKS))
