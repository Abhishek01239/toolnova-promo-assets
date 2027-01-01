"""Free-form One Block stories. A story is a list of beats; each beat has a spoken line and one action from ACTIONS.
The player stands on the one block at the centre; the island grows, burns, breaks and fills with things around him."""
import re
import numpy as np
from character.actor import Actor,PI
from character.animals import animal
from camera.director import Cameras
from gameplay.escape import Escape
from gameplay.world import World,INF
from world_generation.islands import noise
from graphics.blocks import *
from engine.anim import Burst,gather
from engine.geometry import box_vertices
BLOCKS="dirt grass stone cobble planks log sand gravel coal iron_ore gold_ore diamond_ore gold iron_block diamond obsidian slime leaves glass tnt lava".split()
ACTIONS=dict(talk="stand and talk (mood: calm|scared|happy)",look="look around (params.goal true = show the second island, only in a story with escape)",cheer="jump for joy",break_block="mine the one block (params.block = what appears)",grow="island grows to params.radius 2-5",tree="an oak tree grows",hut="a small plank hut builds itself",animals="params.kind chicken|pig|sheep, params.count 1-5",jackpot="a ring of params.block (default diamond) appears",tnt="params.count 1-6 lit TNT blocks drop in; after an escape they land on the second island",explode="all TNT explodes and tears holes",fire="fire spreads inward from the edge",collapse="the outer island falls away down to params.radius",lava="lava rises from below, up to just under the island (params.to 50-62 = stop lower, the island top is 65)",drain="the lava sinks away",iron_rain="heavy iron blocks crash down (params.count 2-8)",night="day turns to night",day="night turns to day",lightning="lightning strikes the island",launch="a slime block shoots the player high up and back",hurt="player takes damage (params.hearts lost)",heal="player eats and heals",escape="player runs over a plank bridge (params.blocks 2-5), jumps the last gap (params.gap 1-2) and lands on a second island; bridge falls behind him. Once, second half only. The second island is visible from the start",monster="MUNCH, our own giant purple block-eating beast, climbs up the edge behind the player (also works as the first beat: he is already there, eating). After an escape he lands on the second island",chomp="Munch lunges one step closer and eats a big bite out of the island (params.step 0.8-2, default 1.2); needs monster first",roar="Munch opens his huge mouth and roars",feed="player throws params.block into his mouth (default tnt: it blows up inside him and knocks him back; any other block: he likes it and stops for a moment)",monster_falls="the edge breaks under Munch and he falls away",smoke="the one block starts smoking (cliffhanger)",fall="the last block vanishes and the player falls (last beat only)")
NEED=dict(tree=4,hut=4,animals=3,jackpot=3,tnt=3,iron_rain=3,fire=3,lightning=3)
Y=65.
# what is already happening on the very first frame: seconds the opening event started before the video
HOOK=dict(monster=0.,lightning=0.,fire=-1.7,collapse=-1.5,tnt=-.75,iron_rain=-.6,lava=0.,launch=.12,smoke=-.5,explode=.05)
class Sandbox(Escape):
    def build(s):
        st=s.story; s.danger="sandbox"; W=s.W=World(); a=s.A=Actor(); C=s.sfx.append; s.ev=[]; s.T={}; s.oneT=[]; s.an=[]; s.lava=[(-1,48. if st["lines"][0]["action"]=="lava" else 30.)]; s.sky_ev=[]; s.hp=[(-1,10.)]; s.tn=[]; s.fallers=[]; s.puffs=[]; s.smk=INF; s.flash=[]; s.mon=None; X,Z=.5,.5; esc=None; s.items=[(-1,None)]; s.toastq=[]
        L=[]; 
        for i,l in enumerate(st["lines"]):
            w=[x for x in s.words if x["line"]==i]; L.append((w[0]["start"]-.08 if i else 0.,w))
        E=[t for t,_ in L[1:]]+[s.dur]; n=noise(s.seed); rmax=5; s.R=int(st.get("start_radius",0)); g={}
        def cells(r): return [(x,z) for x in range(-r-1,r+2) for z in range(-r-1,r+2) if (x*x+z*z)**.5<=r+.35+(.7*n(x*2,z*2) if r>2 else 0) and (x,z)!=(0,0)]
        past=[]
        def add(x,z,on,mat="grass"):
            if (x,z) in g:
                if g[x,z]["off"]>on: return
                past.append(((x,z),g[x,z]))                      # tiles lost earlier stay in the film when new ground grows there later
            d=(x*x+z*z)**.5; k=1 if s.R<2 else max(1,int(round(3.6-d*.6+n(x*3,z*3)))); e=dict(off=INF,burn=INF,L=[]); g[x,z]=e
            for q in range(k): e["L"].append([(x,64-q,z),(mat if q==0 else "dirt" if q<2 else "stone"),on+.04*q])
        def grow(r,t0,t1,mat="grass"):
            new=[c for c in sorted(cells(r),key=lambda c:c[0]**2+c[1]**2) if c not in g or g[c]["off"]<t0]; s.R=max(s.R,r)
            for i,(x,z) in enumerate(new):
                t=t0+(t1-t0)*i/max(1,len(new)) if t1>t0 else t0; add(x,z,t,mat)
                if t1>t0 and i%max(1,len(new)//14)==0: C((t,"place",-10,{}))
        def ground(t): return [c for c,e in g.items() if min(b[2] for b in e["L"])<=t-.1 and e["off"]>t+.1 and c not in used]
        used=set(); props=[]
        if s.R: grow(s.R,-10,-10)
        s.one=[(-INF,st.get("first_block","grass"))]; mode="idle"; cam=[]; sm=lambda i,k:st["lines"][i].get("params",{}).get(k)
        def near(t,k,rmin=1.6,rmax=9): return sorted([c for c in ground(t) if rmin<=np.hypot(*c)<=rmax and not(abs(c[0])<=2 and c[1]>=2) and not(c[0]==0 and c[1]>0)],key=lambda c:(abs(c[1]-1.5)*.7+abs(abs(c[0])-2)*.6+((c[0]*7+c[1]*13+s.seed)%5)*.25))[:k]
        for i,l in enumerate(st["lines"]):
            t0,w=L[i]; t1=E[i]; A=l["action"]; p=l.get("params",{}); cue=next((x["start"] for x in w if re.sub(r"[^a-z']","",x["word"].lower())==str(l.get("cue","")).lower()),None); d=t1-t0; tc=cue if cue else t0+min(.55,d*.3); r=NEED.get(A,0); tc=min(tc,HOOK.get(A,.3)) if i==0 else tc
            if s.R<r and not esc: grow(r,t0-.15 if i else -10,(t0+min(.7,d*.35)) if i else -10); tc=max(tc,t0+.35) if i else tc
            half=t0+d*.52; long=d>2.5; face=0.
            if A in("talk","look"): m=p.get("mood","calm"); a.add(t0,"idle",(X,Y,Z),look=.7 if A=="look" or m=="scared" else .22,pitch=.08 if m=="happy" else 0); cam.append((t0,"goal" if p.get("goal") and not esc else "close" if i%2 else "front"))
            elif A=="cheer": a.add(t0,"idle",(X,Y,Z)); a.add(tc,"cheer",(X,Y,Z)); a.add(min(t1-.05,tc+1.5),"idle",(X,Y,Z)); cam.append((t0,"front"))
            elif A=="break_block":
                b=p["block"]; hit=max(t0+.55,min(tc,t1-.35)); a.add(t0,"mine",(X,Y,Z)); a.add(hit+.10,"idle",(X,Y,Z),item="b:"+b if b not in("lava",) else None,pitch=-.25); s.one.append((hit,b)); s.oneT.append(hit); s.items.append((hit+.05,b)); C((hit,"break",-5,{})); [C((q,"hit",-13,{})) for q in np.arange(t0+.05,hit,.17)]; cam+= [(t0,"fp"),(hit+.18,"close" if i%2 else "low")]
            elif A=="grow": a.add(t0,"idle",(X,Y,Z),look=.5); grow(int(p.get("radius",min(5,s.R+2))),tc,min(t1-.15,tc+1.8),p.get("block","grass")); cam.append((t0,"wide"))
            elif A in("tree","hut"):
                from world_generation.islands import tree,hut
                q=(-3,-3) if A=="tree" else (2,-3); b=tree(q[0],64,q[1],4,s.seed) if A=="tree" else hut(q[0],64,q[1]-1); K=sorted(b,key=lambda k:(k[1],k[0],k[2])); te=min(t1-.2,tc+1.3)
                for c in {(k[0],k[2]) for k in b if k[1]<=66}: used.add(c)
                for j,k in enumerate(K): props.append([k,b[k],tc+(te-tc)*j/len(K),q])
                [C((x,"place",-9,{})) for x in np.linspace(tc,te,9)]; a.add(t0,"idle",(X,Y,Z),yaw=-2.3 if A=="tree" else 2.3,blend=.3); cam.append((t0,"wide" if long else "hero"))
            elif A=="animals":
                for j,(x,z) in enumerate([(1,esc["zs"]+2),(-1,esc["zs"]+3),(-1,esc["zs"]+1)][:int(p.get("count",3))] if esc else [c for c in ((1,1),(-1,1)) if c in ground(tc)][:1] or near(tc,1) if int(p.get("count",3))==1 else near(tc,int(p.get("count",3)))): used.add((x,z)); s.an.append(dict(kind=p.get("kind","chicken"),t=tc+j*.16,p=(x+.5,z+.5),yaw=float((x*3+z*5+s.seed)%6),off=INF,cell=(x,z))); C((tc+j*.16,"pop",-8,{}))
                a.add(t0,"idle",(X,Y,Z),look=.5); cam+=[(t0,"hero")]+([(half,"wide")] if long else [])
            elif A=="jackpot":
                b=p.get("block","diamond")
                for j,(x,z) in enumerate(near(tc,8,1.6,3.6)): used.add((x,z)); props.append([(x,65,z),b,tc+j*.09,(x,z)]); C((tc+j*.09,"pop",-9,{}))
                a.add(t0,"idle",(X,Y,Z),look=.4); a.add(tc+.7,"cheer",(X,Y,Z)); a.add(max(tc+.9,t1-.15),"idle",(X,Y,Z)); cam+=[(t0,"hero")]+([(half,"wide")] if long else []); C((tc+.8,"toast",-13,{}))
            elif A=="tnt":
                for j,(x,z) in enumerate([(-1,-1),(1,-2),(-2,0),(2,-1),(0,-2),(-2,-2)][:int(p.get("count",4))] if i==0 else [(-1,esc["zs"]+1),(1,esc["zs"]+2),(-1,esc["zs"]+3)][:int(p.get("count",3))] if esc else near(tc,int(p.get("count",4)),1.6,3.8)): used.add((x,z)); tl=tc+.35+j*.12; s.fallers.append((tl-.55,tl,(x,65,z),"tnt")); s.tn.append(dict(c=(x,z),t=tl,off=INF)); C((tl,"land",-10,{}))
                C((tc+.5,"hiss",-13,dict(dur=max(.5,t1-tc)))); a.add(t0,"idle",(X,Y,Z),look=.7); cam+=[(t0,"hero")]+([(half,"close")] if long else [])
            elif A=="explode":
                for j,q in enumerate(s.tn):
                    if q["off"]<INF: continue
                    te=tc+j*.07; q["off"]=te; s.puffs.append((te,(q["c"][0]+.5,65.6,q["c"][1]+.5)))
                    for c,e in g.items():
                        if np.hypot(c[0]-q["c"][0],c[1]-q["c"][1])<1.75 and e["off"]>te: e["off"]=te+.02; e["how"]="boom"
                C((tc,"boom",-1,{})); s.flash.append(tc); a.add(t0,"idle",(X,Y,Z),look=.3); a.add(tc,"hop",(X,Y,Z),te=tc+.5); a.add(tc+.55,"idle",(X,Y,Z),look=.5); cam.append((t0,"wide"))
            elif A=="fire":
                rr=max([np.hypot(*c) for c in ground(tc)] or [3])
                for c,e in g.items():
                    if e["off"]>tc: h=np.hypot(*c); e["burn"]=min(e["burn"],tc+(rr-h)*1.25); e["off"]=min(e["off"],tc+(rr-h)*1.25+3.4+(c[0]*5+c[1]*3)%3*.4) if h>1.8 else e["off"]; e.setdefault("how","fall")
                a.add(t0,"idle",(X,Y,Z),look=.8); cam+=[(t0,"front")]+([(half,"wide")] if long else [])
            elif A=="collapse":
                k=int(p.get("radius",0)); out=sorted([c for c in g if g[c]["off"]>tc and np.hypot(*c)>k+.35],key=lambda c:-np.hypot(*c)-((c[0]*3+c[1])%3)*.3)
                for j,c in enumerate(out): g[c]["off"]=tc+max(.8,min(t1-.2-tc,2.6))*j/max(1,len(out)); g[c]["how"]="fall"
                s.R=k; [C((x,"rumble",-9,{})) for x in np.arange(tc,tc+min(2.4,max(.6,t1-tc)),.45)]; a.add(t0,"idle",(X,Y,Z),look=.9); cam+=[(t0,"wide")]+([(half,"front")] if long else [])
            elif A in("lava","drain"): y=dict(lava=min(63.1 if s.R else 62.7,float(p.get("to",70))),drain=30.)[A]; s.lava+=[(tc,s.lava[-1][1]),(max(t1-.1,tc+1.6),y)]; a.add(t0,"idle",(X,Y,Z),pitch=-.4,look=.4); C((tc,"rumble",-7,{})); cam+=[(t0,"low_wide")]+([(half,"close")] if long else [])
            elif A=="iron_rain":
                for j,(x,z) in enumerate([(-1,-1),(1,-2),(-2,0),(2,-1),(-2,-2),(2,1),(0,-3),(-3,-1)][:int(p.get("count",5))] if i==0 else near(tc,int(p.get("count",5)),1.6,4.2)): used.add((x,z)); tl=tc+.4+j*.19; s.fallers.append((tl-.6,tl,(x,65,z),"iron_block")); props.append([(x,65,z),"iron_block",tl,(x,z)]); C((tl,"land",-3,{}))
                a.add(t0,"idle",(X,Y,Z),look=1.,pitch=.3); cam.append((t0,"hero"))
            elif A in("night","day"): s.sky_ev.append((tc,A)); a.add(t0,"idle",(X,Y,Z),look=.6); cam.append((t0,"wide")); C((tc,"whoosh",-12,dict(dur=.9)))
            elif A=="lightning":
                q=(1,-2) if i==0 else (near(tc,1,2.2,4) or [(2,2)])[0]; s.flash.append(tc); s.bolts=getattr(s,"bolts",[])+[(tc,q)]; C((tc,"boom",-7,{})); g[q]["burn"]=tc if q in g else INF; a.add(t0,"idle",(X,Y,Z),look=.5); a.add(tc,"hop",(X,Y,Z),te=tc+.4); a.add(tc+.45,"idle",(X,Y,Z),look=.7); cam.append((t0,"hero"))
            elif A=="launch":
                te=max(tc+1.2,t1-.12); h=float(p.get("height",13)); s.one.append((tc-.05,"slime")); s.oneT.append(tc-.05); a.add(t0,"idle",(X,Y,Z)); a.add(tc,"bounce",(X,Y,Z),(X,Y,Z),ab=(4*h,4*h),te=te); a.add(te,"idle",(X,Y,Z),look=.3); C((tc,"boing",-3,{})); C((te,"land",-6,{})); cam+=[(t0,"front"),(tc+.05,"track")]
            elif A=="hurt": k=float(p.get("hearts",3)); s.hp.append((tc,max(.5,s.hp[-1][1]-k))); s.flash.append(-tc); C((tc,"hurt",-5,{})); a.add(t0,"idle",(X,Y,Z)); a.add(tc,"hop",(X,Y,Z),te=tc+.4); a.add(tc+.42,"idle",(X,Y,Z),look=.6); cam.append((t0,"close"))
            elif A=="heal": s.hp.append((tc,10.)); C((tc,"pop",-8,{})); C((tc+.2,"toast",-15,{})); a.add(t0,"mine" if 0 else "eat",(X,Y,Z)); cam.append((t0,"close"))
            elif A=="escape":
                tc=min(tc,max(t0+.05,t1-1.85))                     # he always lands before the next line starts
                P_=[int(sm(k,"radius") or min(5,s.R+2)) for k in range(len(st["lines"])) if st["lines"][k]["action"]=="grow"]+[s.R,int(st.get("start_radius",0))]+[NEED.get(k["action"],0) for k in st["lines"]]
                hr=max(P_); nb=int(p.get("blocks",4)); gp=int(p.get("gap",1)); zs=hr+nb+gp+1; tl=max(tc+1.5,t1-.3); tj=tl-.55; z0,zt,zl=Z,hr+nb+.8,zs+1.3
                a.add(t0,"idle",(X,Y,Z),look=.5); a.add(tc,"run",(X,Y,z0),(X,Y,zt),te=tj); a.add(tj,"leap",(X,Y,zt),(X,Y,zl),ab=(4.4,4.4),te=tl-.05); a.add(tl,"idle",(X,Y,zl),look=.4)
                esc=dict(tc=tc,tj=tj,tl=tl,z0=z0,zt=zt,hr=hr,nb=nb,zs=zs); Z=zl; s.items.append((tc,"planks")); C((tl,"land",-6,{})); [C((q,"place",-10,{})) for q in np.linspace(tc+(tj-tc)*(hr+.5)/(zt-z0),tj-.1,nb)]; C((tj,"whoosh",-10,dict(dur=.5)))
                if s.mon and s.mon["end"]>t1:                       # he runs, Munch comes after him and eats the rest of the island
                    m=s.mon; r0=m["r"]; m["K"]+=[(tc+.1,r0,-1.9),(tl,-.6,-1.9)]; m["r"]=-.6; m["O"].append((tc,tl+.4)); [C((q,"crunch",-5,{})) for q in np.arange(tc+.3,tl,.42)]; C((tc+.1,"roar",-4,{}))
                    for c,e in g.items(): q=tc+.1+(tl-tc)*np.clip((r0+c[1])/(r0+.6),0,1.); e["off"],e["how"]=(q,"boom") if e["off"]>q and c[1]<1 else (e["off"],e.get("how","fall"))
                cam+=[(t0,"close")] if tc-t0>.5 else []; cam+=[(tc if tc-t0>.5 else t0,"chase"),(tj-.05,"jump")]
            elif A in("monster","chomp","roar","feed","monster_falls"):
                m=s.mon; base=(X,Z)
                def key(t,r,y): m["K"].append((t,r,y))
                def cut(t,r):                                      # everything under his jaw and behind him is gone
                    px,pz=m["b"][0]+r*np.sin(m["a"]),m["b"][1]-r*np.cos(m["a"])
                    for c,e in g.items():
                        cx,cz=c[0]+.5,c[1]+.5; al=(cx-m["b"][0])*np.sin(m["a"])-(cz-m["b"][1])*np.cos(m["a"]); la=abs((cx-m["b"][0])*np.cos(m["a"])+(cz-m["b"][1])*np.sin(m["a"]))
                        if e["off"]>t and (np.hypot(cx-px,cz-pz)<1.75 or (al>r+.2 and la<2.1+.25*(c[0]%2))): e["off"]=t+.03*((c[0]*3+c[1])%4); e["how"]="boom"
                def bite(t,st_):
                    m["r"]=max(2.15,m["r"]-st_); key(t-.22,m["K"][-1][1],m["K"][-1][2]); key(t,m["r"],-1.9); m["B"].append(t); C((t,"crunch",-1,{})); C((t+.5,"gulp",-9,{})); cut(t,m["r"]) if not esc else None
                if A=="monster":
                    rr=max([np.hypot(*c) for c in ground(max(tc,0))] or [1.5]) if not esc else 1.5; m=dict(b=base,a=((s.seed%7)-3)*.07,r=rr+1.5,K=[],B=m["B"] if m else [],O=m["O"] if m else [],F=m["F"] if m else [],t=tc if i else -9,end=INF,old=m); s.mon=m
                    if i: key(tc-.05,m["r"]+.6,-7.5); key(tc+.55,m["r"],-1.5); key(tc+.75,m["r"],-1.9); C((tc,"rumble",-5,{})); C((tc+.5,"land",-3,{})); m["O"].append((tc+.6,tc+1.5)); C((tc+.6,"roar",-4,{})); cut(tc+.55,m["r"]-.2) if not esc else None
                    else: key(-9,m["r"],-1.9); bite(-.35,1.1); bite(.95,.9); C((.05,"roar",-5,{})); m["O"].append((-.2,.72))
                    a.add(t0,"idle",(X,Y,Z),look=.9); cam+=[(t0,"beast")]+([(max(half,tc+1.2),"beast2")] if long else [])
                elif A=="chomp": bite(min(max(tc,t0+.3),max(t0+.25,t1-.5)),float(p.get("step",1.2))); tb=m["B"][-1]; a.add(t0,"idle",(X,Y,Z),look=.9); a.add(tb,"hop",(X,Y,Z),te=tb+.4); a.add(tb+.42,"idle",(X,Y,Z),look=1.); cam+=[(t0,"beast")]+([(tb+.45,"beast2")] if t1-tb>1.1 else [])
                elif A=="roar": m["O"].append((tc,min(t1,tc+1.3))); C((tc,"roar",-2,{})); a.add(t0,"idle",(X,Y,Z),look=.6); cam.append((t0,"face"))
                elif A=="feed":
                    b=p.get("block","tnt"); te=tc+.55; yw=PI-m["a"]; a.add(t0,"idle",(X,Y,Z),item="b:"+b if b!="lava" else None,yaw=yw,blend=.25); a.add(tc+.12,"idle",(X,Y,Z),yaw=yw,pitch=.1); m["F"].append((tc+.1,te,b)); m["O"].append((t0,te-.04)); C((tc+.1,"whoosh",-8,dict(dur=.4))); C((te,"gulp",-3,{})); m["B"].append(te); cam.append((t0,"over"))
                    if b=="tnt":
                        tx_=min(t1-.15,te+.55); s.flash.append(tx_); px,pz=m["b"][0]+m["r"]*np.sin(m["a"]),m["b"][1]-m["r"]*np.cos(m["a"]); s.puffs.append((tx_,(px,66.4,pz-.4))); C((tx_,"boom",-3,{})); m["O"].append((tx_,tx_+1.)); m["H"]=m.get("H",[])+[tx_]; key(tx_,m["r"],-1.9); m["r"]+=2.; key(tx_+.25,m["r"],-1.7); key(tx_+.5,m["r"],-2.); cam.append((tx_-.02,"beast"))
                elif A=="monster_falls": key(tc,m["r"],-1.9); key(tc+.25,m["r"]+.3,-2.5); key(tc+1.1,m["r"]+.8,-26); m["end"]=tc+1.3; m["O"].append((tc,tc+1.2)); C((tc,"rumble",-3,{})); C((tc+.05,"roar",-5,{})); cut(tc,m["r"]-.1) if not esc else None; a.add(t0,"idle",(X,Y,Z),yaw=PI-m["a"],blend=.25); cam.append((t0,"down"))
            elif A=="smoke": s.smk=tc; C((tc,"hiss",-10,dict(dur=max(.6,s.dur-tc)))); a.add(t0,"idle",(X,Y,Z),pitch=-.7); cam+=[(t0,"low")]+([(half,"close")] if d>1.6 else [])
            elif A=="fall": s.one.append((tc,None)); C((tc,"break",-3,{})); C((tc+.1,"whoosh",-6,dict(dur=1.2))); a.add(t0,"idle",(X,Y,Z),pitch=-.5); a.add(tc,"drop",(X,Y,Z),te=INF); cam+=[(t0,"front"),(tc+.05,"above")]
            if l.get("toast"): s.toastq.append((l["toast"],tc+.15))
        a.done(s.dur+1)
        if esc:                                                      # second island, bridge ahead of the runner, both falling behind him
            q=esc; v=lambda z:q["tc"]+(q["tj"]-q["tc"])*(z-q["z0"])/(q["zt"]-q["z0"])
            for z in range(1,q["hr"]+q["nb"]+1):
                b,f=v(z),v(z+1); e=g.get((0,z)); alive=e and min(k[2] for k in e["L"])<=b-.3
                if alive and e["off"]>f+.15: continue
                W.put("prop",(0,64,z),"planks",on=min(max(e["off"]+.17,b-.45),max(b-.05,e["off"])) if alive else b-.45,off=f+.3+.05*(z%2),how="fall")
            for x in range(-2,3):
                for z in range(q["zs"],q["zs"]+5):
                    h=np.hypot(x,z-q["zs"]-2)
                    if h<2.6 or (x==0 and z==q["zs"]):
                        for k in range(max(1,int(4-h*1.2))): W.put("isle",(x,64-k,z),"grass" if k==0 else "dirt" if k<2 else "stone",on=-10)
        # ---- write the world
        for (x,z),e in past+list(g.items()):
            for pos,nm,on in e["L"]:
                if on<e["off"]: W.put("isle",pos,nm,on=on,off=e["off"]+.04*(64-pos[1]),how=e.get("how","fall"),burn=e["burn"] if pos[1]==64 else INF)
        gone=lambda c:g[c]["off"] if c in g else INF
        for pos,nm,on,c in props:
            if on<gone(c): W.put("prop",pos,nm,on=on,off=gone(c),how=g[c].get("how","fall") if c in g else "fall",burn=g[c]["burn"]+.4 if c in g and nm in("log","leaves","planks") else INF)
        for q in s.tn:
            if q["t"]<gone(q["c"]): W.put("prop",(q["c"][0],65,q["c"][1]),"tnt",on=q["t"],off=min(q["off"],gone(q["c"])),how="boom" if q["off"]<=gone(q["c"]) else "fall")
        for q in s.an: q["off"]=gone(q["cell"])
        for (t,b),(u,_) in zip(s.one,s.one[1:]+[(INF,None)]):
            if b: W.put("one",(0,64,0),"water" if b=="water" else b,on=t,off=u,how="gone")
        W.index(); s.fol=[(x,65,z,("tallgrass","tallgrass","poppy","dandelion","cornflower")[(x*3+z*7+s.seed)%5]) for (x,z),e in g.items() if e["L"][0][1]=="grass" and n(x*5,z*5)>.02 and (x,z) not in used and np.hypot(x,z)>1.5]
        # ---- cameras: preset per action, scaled to the island, never the same preset twice in a row
        c=s.cam=Cameras(a,W.solid); last=None; rad=lambda t:max([np.hypot(*q) for q,e in g.items() if min(b[2] for b in e["L"])<=t+1 and e["off"]>t] or [1.])
        ALT=dict(close="front",front="low",wide="orbit",hero="front",low="close")
        for j,(t,k) in enumerate(sorted(cam)):
            nx=sorted(cam)[j+1][0] if j+1<len(cam) else s.dur
            if nx-t<.35: continue
            if k==last: k=ALT.get(k,k)
            last=k; gone_=esc and t>=esc["tl"]-.1; k="front" if gone_ and k in("hero","fp") else "far" if gone_ and k in("wide","orbit","low_wide") else k; R_=rad(t); sg=1 if (j+s.seed)%2 else -1; D=max(6.5,R_*2.1+4.2)*float(st.get("zoom",1)); S=c.shot
            if j==0 and k in("hero","wide","front") and st["lines"][0]["action"] in HOOK and st["lines"][0]["action"]!="collapse": S(t,"danger next to the player","front",(.5+sg*1.7,67.7,7.4),(.5,65.5,.4),(.5+sg*1.2,67.2,6.6),fov=58)
            elif j==0 and st["lines"][0]["action"] in("collapse","lava"): S(t,"danger below the player","wide",(.5+sg*(R_*.75+1.4),68.5+R_*1.05,R_*1.5+4.6),(.5,64.3,.2),(.5+sg*(R_*.65+1.2),68+R_*.95,R_*1.35+4.2),fov=54)
            elif 0<t<7.5 and k in("close","front","low") and not st.get("calm_start"): S(t,"player with the danger around him","front",(sg*2.4,4.6,5.6),(-sg*.2,-.2,-.7),(sg*1.9,4.1,4.9),fov=58,follow=1)      # viewers leave when the danger is out of the picture here
            elif k in("beast","beast2","face","over","down") and s.mon:
                mm=s.mon; b0,b1=(X,Z) if gone_ else (.5,.5); al=mm["a"]; rm=s.mon_at(t+.3)[1] if s.mon_at(t+.3) else 3.; fx_,fz_=np.sin(al),-np.cos(al)
                if k=="beast": S(t,"the monster behind him","front",(b0+sg*1.9-fx_*2,67.3,b1+5.9),(b0+fx_*rm*.45,66.15,b1+fz_*rm*.5),(b0+sg*1.4-fx_*2,67.0,b1+5.2),fov=58)
                elif k=="beast2": S(t,"between them","low",(b0+sg*5.4,69.6,b1+1.9),(b0+fx_*rm*.5,65.5,b1+fz_*rm*.55),(b0+sg*4.9,69.1,b1+2.1),fov=60)
                elif k=="face": S(t,"into the mouth","close",(b0+sg*1.55,66.7,b1+1.1),(b0+fx_*rm,66.1,b1+fz_*rm),(b0+sg*1.35,66.5,b1+.6),fov=60)
                elif k=="down": S(t,"watching him fall","over",(b0-fx_*2.6+sg*2.2,69.6,b1-fz_*2.6),(b0+fx_*rm*.9,64.2,b1+fz_*rm*.9),(b0-fx_*1.9+sg*1.9,69.6,b1-fz_*1.9),fov=62)
                else: S(t,"over his shoulder","over",(b0-fx_*3.1+sg*1.5,67.9,b1-fz_*3.1),(b0+fx_*rm,65.8,b1+fz_*rm),(b0-fx_*2.8+sg*1.3,67.7,b1-fz_*2.8),fov=58)
            elif k=="chase": S(t,"running at the camera","tracking",(sg*1.5,2.5,6.2),(0,.9,-.4),(sg*1.1,2.2,5.4),fov=60,follow=1)
            elif k=="goal": S(t,"the way out","goal",(sg*1.9,3.0,-4.6),(-sg*.2,.4,5.),(sg*1.5,2.7,-4.0),fov=58,follow=1)
            elif k=="jump": S(t,"the jump","tracking",(sg*4.6,1.7,4.6),(0,.7,.3),(sg*4.2,1.4,4.4),fov=60,follow=1)
            elif k=="far": S(t,"looking back at the old island","wide",(sg*5.,4.2,6.),(-sg*.8,.2,-3.),(sg*4.4,3.8,5.6),fov=58,follow=1)
            elif k=="fp": S(t,"mining","first_person",(0,1.62,.02),(0,-.3,.36),fov=72,follow=1)
            elif k=="close": S(t,"reaction","close",(sg*.7,1.8,2.5),(-sg*.1,1.12,0),(sg*.55,1.7,2.1),fov=50,follow=1)
            elif k=="front": S(t,"facing the player","front",(sg*1.1,2.1,3.8),(-sg*.1,1.0,0),(sg*.9,1.8,3.2),fov=56,follow=1,look=1)
            elif k=="low": S(t,"low angle","low",(sg*1.5,.9,3.0),(0,.95,0),(sg*1.2,.75,2.6),fov=58,follow=1)
            elif k=="hero": S(t,"player and surroundings","front",(sg*2.2,69.4,D+.6),(.5,64.9,.4),(sg*1.4,68.6,D-.4),fov=50)
            elif k=="wide": S(t,"the whole island","wide",(.5+sg*D*1.0,65+D*.72,.5+D*.95),(.5,63.7,.5),(.5+sg*D*.85,65+D*.62,.5+D*.85),fov=50)
            elif k=="orbit": S(t,"orbit","orbit",(.5+sg*D*1.15,65+D*.5,.5+D*.5),(.5,64.0,.5),(.5+sg*D*.55,65+D*.5,.5+D*1.1),fov=50)
            elif k=="low_wide": lo=60.5 if R_>2 else 64.4; S(t,"danger below","wide",(.5+sg*D*1.05,65+D*(.42 if R_>2 else .62),.5+D*.9),(.5,lo,.5),(.5+sg*D*.95,65+D*(.36 if R_>2 else .54),.5+D*.85),fov=56)
            elif k=="track": S(t,"launched","tracking",(sg*4.2,1.4,6.6),(0,1.0,0),(sg*3.4,1.8,5.8),fov=58,follow=1)
            elif k=="above": S(t,"falling away","above",(sg*1.4,4.6,-1.8),(0,-1.6,.6),(sg*1.2,6.5,-1.4),fov=62,follow=1)
        c.done(s.dur+.5); a_=st.get("countdown") or {}; s.cd=(L[int(a_.get("from_line",0))][0],E[int(a_.get("to_line",len(L)-1))],int(a_["n"])) if a_.get("n") else None
        if s.cd: [C((s.cd[0]+(s.cd[1]-s.cd[0])*q/s.cd[2],"tick" if q<s.cd[2]-3 else "tock",-10,{})) for q in range(1,s.cd[2])]
        s.labels=[(L[i][0],l["label"]) for i,l in enumerate(st["lines"]) if l.get("label")]; C((0,"impact",-9,{})); bad={"tnt","fire","collapse","lava","iron_rain","lightning","fall","explode","escape","monster","chomp","roar","feed"}; s.music=[]; m0=None
        for (t,_),l,e in zip(L,st["lines"],E):
            m="panic" if l["action"] in bad else "resolve" if l["action"] in("cheer","jackpot","heal","drain","day") else "suspense" if l["action"] in("smoke","night","talk") and t>s.dur*.35 else "adventure"
            if s.music and s.music[-1][0]==m: s.music[-1]=(m,s.music[-1][1],e)
            else: s.music.append((m,t,e))
        s.sfx[:]=[(max(0.,q[0]),*q[1:]) for q in s.sfx]; s.L,s.E=L,E
    def fxs(s):
        s.b=s.W.debris()
        for t in s.oneT: s.b.append(Burst(t,(.5,65.05,.5),18,speed=(.8,2.8),life=(.35,.7),size=(.07,.13),colors=[(.5,.5,.5,1),(.55,.4,.27,1),(.65,.6,.5,1)],gravity=-13,up_bias=.8,seed=int(t*99),box=.4,fade=False))
        for i,(t,p) in enumerate(s.puffs): s.b.append(Burst(t,p,75,speed=(2,9),life=(.45,1.2),size=(.28,.85),colors=[(.97,.95,.92,1),(.80,.79,.78,1),(.58,.57,.57,1),(1,.72,.30,1)],gravity=1,drag=3.6,grow=.35,seed=90+i,fade=False))
        for i,(a,b,p,n) in enumerate(s.fallers): s.b.append(Burst(b,(p[0]+.5,65.1,p[2]+.5),16,speed=(1,3),life=(.3,.6),size=(.07,.14),colors=[(.45,.63,.25,1),(.5,.36,.25,1)],gravity=-12,up_bias=.6,seed=200+i,fade=False))
    def mon_at(s,t):
        """-> (position, distance, mouth 0..1, yaw, hurt) of Munch, or None"""
        m=s.mon
        while m and m["t"]>t+.1 and m["old"]: m=m["old"]
        if not m or t<m["t"]-.1 or t>m["end"]: return None
        K=sorted(m["K"]); T=[k[0] for k in K]; r=float(np.interp(t,T,[k[1] for k in K])); y=float(np.interp(t,T,[k[2] for k in K])); o=.16+.07*np.sin(t*2.4); e=lambda x:x*x*(3-2*x)
        for a,b in m["O"]:
            if a-.15<t<b+.15: o=max(o,(.95+.05*np.sin(t*40))*e(np.clip(min((t-a+.15)/.15,(b+.15-t)/.15),0,1)))
        for q in m["B"]:
            if q-.38<t<q: o=max(o,e(np.clip((t-q+.38)/.2,0,1))*(1. if t<q-.07 else (q-t)/.07))
            elif q<=t<q+.75 and not any(a<=t<=b for a,b in m["O"]): o=.22*abs(np.sin((t-q)*17))*(1-(t-q)/.75)
        h=max([1-(t-q)/.5 for q in m.get("H",[]) if q<=t<q+.5] or [0]); return (m["b"][0]+r*np.sin(m["a"]),65+y,m["b"][1]-r*np.cos(m["a"])),r,o,-m["a"],h
    def lava_y(s,t): return float(np.interp(t,[q[0] for q in s.lava],[q[1] for q in s.lava]))
    def sky_at(s,t):
        k=1. if s.look is TIMES["night"] else 0.
        for a,m in s.sky_ev: u=np.clip((t-a)/1.1,0,1); k=k*(1-u)+(1. if m=="night" else 0.)*u
        A,B=(s.look if s.look is not TIMES["night"] else TIMES["day"]),TIMES["night"]; mix=lambda x,y:tuple(np.array(x)*(1-k)+np.array(y)*k) if isinstance(x,tuple) else x*(1-k)+y*k
        sk={q:mix(A["sky"][q],B["sky"][q]) for q in A["sky"]}; sk["sun_dir"]=A["sky"]["sun_dir"]; return sk,{q:mix(A["fog"][q],B["fog"][q]) for q in A["fog"]},mix(A["light"],B["light"])
    def frame(s,r,t):
        c=s.cam.at(t); P,yaw,p,it,kind=s.A.at(t); W=s.W; E_=np.array(c["eye"]); d=W.falling(t); tr=[]; fl=[q for q in W.flames(t) if np.linalg.norm(np.array(q)+.5-E_)>1.6]; fx=[cross(*q,t=t) for q in s.fol if W.solid((q[0],64,q[2]),t) and not any(e[5]<t for e in W.ix.get((q[0],64,q[2]),()))]+[fire(*q) for q in fl]; fp=c["kind"]=="first_person"
        if fp:
            e,g=E_,np.array(c["target"]); f=(g-e)/np.linalg.norm(g-e); rt=np.cross(f,[0,0,1.]); rt=-rt/np.linalg.norm(rt) if np.linalg.norm(rt)>.1 else np.array([1.,0,0]); rt=np.array([-1.,0,0]); up=np.cross(rt,f); h=p.get("use",.3); m=np.eye(4,dtype=np.float32); m[:3,0],m[:3,1],m[:3,2]=rt,up,-f; m[:3,3]=e+f*(.62+.16*h)+rt*(.24-.12*h)+up*(-.36+.10*h)
            m=m@rot_x(-1.05-.45*h)@rot_y(.25)@rot_z(.18); d.append(box_vertices((.13,.42,.13),["p_arm","p_arm","p_hand","p_armt","p_arm","p_arm"],matrix=m)); H=[x for x in s.oneT if x>t]
            if H and H[0]-t<.5: d.append(box_vertices((1.006,)*3,"crack%d"%min(3,int((.5-(H[0]-t))*8)),offset=(.5,64.5,.5)))
        hurt=any(-q<=t<-q+.35 for q in s.flash if q<0)
        if not fp: d.append(player(P,yaw,p,item=it,flash=.45 if hurt else 0))
        for q in s.an:
            if q["t"]<=t<q["off"]+1.5:
                u=t-q["t"]; hop=.9*np.exp(-u*1.2)*abs(np.sin(u*7)); y=65+hop-(10*(t-q["off"])**2 if t>q["off"] else 0); wob=.22*np.sin(u*1.3+q["yaw"]); d.append(animal(q["kind"],(q["p"][0]+wob,y,q["p"][1]),q["yaw"]+.5*np.sin(u*.8),t+q["yaw"],walk=1. if hop>.1 or t>q["off"] else abs(np.cos(u*1.3+q["yaw"]))*.6))
        for a,b,q,n in s.fallers:
            if a<=t<b: y=65+11*(1-((t-a)/(b-a))**2); d.append(box_vertices((.98,)*3,tx.block_faces(n),offset=(q[0]+.5,y+.5,q[2]+.5)))
        for q in s.tn:
            if q["t"]<t<min(q["off"],s.W.ix.get((q["c"][0],65,q["c"][1]),[[0,0,0,0]])[0][3]) and int((t-q["t"])*(3+(4 if q["off"]-t<1.2 else 0)))%2: d.append(box_vertices((1.01,)*3,"tnt_side",offset=(q["c"][0]+.5,65.5,q["c"][1]+.5),flash=.7))
        b=next((x for x in getattr(s,"bolts",[]) if x[0]<=t<x[0]+.28),None)
        if b and int((t-b[0])*25)%3!=2:
            rr=np.random.default_rng(int(t*25)); x,z=b[1][0]+.5,b[1][1]+.5
            for k in range(14): nx,nz=x+rr.uniform(-1,1)*.9,z+rr.uniform(-1,1)*.4; fx.append(box_vertices((.22,2.3,.22),"cloudw",offset=((x+nx)/2,66+k*2.1,(z+nz)/2),emissive=1.)); x,z=nx,nz
        ly=s.lava_y(t); st=W.meshes(r,t); r.set_static("lavap",np.concatenate([quad((x,ly,z),(x+4,ly,z),(x+4,ly,z+4),(x,ly,z+4),"lava") for x in range(-60,60,4) for z in range(-60,60,4)])) if ly>31 else None
        if ly>31: st.append("lavap")
        o=[]; q=np.random.default_rng(5)
        for i,(x,y,z) in enumerate(fl[:60]):
            h=np.random.default_rng(i*17+int(z)*5+300)
            for j in range(2): ph=(t*h.uniform(.35,.6)+h.random())%1; g=h.choice([.13,.2,.29]); o.append((x+h.random()+ph*.4,y+1+ph*3,z+h.random(),h.uniform(.2,.34)*(1-.5*ph),g,g,g,.92))
        if t>s.smk:
            for i in range(26): ph=(t*q.uniform(.5,.9)+q.random())%1; g=q.choice([.18,.3,.42]); a=q.random()*6.28; o.append((.5+.75*np.cos(a),64.9+ph*2.,.5+.75*np.sin(a),q.uniform(.12,.26)*(1-.4*ph),g,g,g,.9))
        if ly>31:
            for i in range(70): ph=(t*q.uniform(.5,.9)+q.random())%1; hh=q.uniform(1,3.2); o.append((q.uniform(-16,17),ly+hh*4*ph*(1-ph),q.uniform(-16,17),.17,1.,.6,.15,1.))
        pa=np.array(o,np.float32).reshape(-1,8); g=gather(s.b,t,False); pa=pa if g is None else np.concatenate([pa,g]); pa=pa[np.linalg.norm(pa[:,:3]-E_,axis=1)>1.6]; post=dict(POST)
        for q in s.flash:
            if q>0 and q<=t<q+.16: post["white_flash"]=.6*(1-(t-q)/.16)
        sk,fg,li=s.sky_at(t)
        if P[1]>=65 and P[1]<72: tr.append(shadow(P[0],65,P[2],.42,.3*(1-min(.9,(P[1]-65)/4))))
        return dict(t=t,camera=c,sky=sk,fog=fg,sky_light=li,static=st,static_trans=["clouds"],dynamic=np.concatenate(d) if d else None,fx=np.concatenate(fx) if fx else None,trans=np.concatenate(tr) if tr else None,particles=pa,focus=np.array([.5,64,.5]),shadow_r=22,flash_col=(1,.15,.15) if hurt else (1,1,1),lava_y=ly if ly>31 else -900,fire=(.5,63,2.5,1.) if ly>52 else (.5,66,.5,.7 if fl else 0.),post=post)
    def ui(s,t):
        cur=[b for a,b in s.items if a<=t][-1]; hp=[h for a,h in s.hp if a<=t][-1]; n=None; lab=[x for a,x in s.labels if a<=t]
        if s.cd and s.cd[0]<=t<s.cd[1]: k=(t-s.cd[0])/(s.cd[1]-s.cd[0])*s.cd[2]; n=(s.cd[2]-int(k),(k-int(k))*(s.cd[1]-s.cd[0])/s.cd[2])
        elif lab: a=[x for x,_ in s.labels if x<=t][-1]; n=(lab[-1],t-a)
        q=[(x,a) for x,a in s.toastq if a<=t]; q=q[-1] if q else ("",INF); have=[]
        for a,b in s.items:
            if a<=t and b and b not in("lava","glass") and b not in[x for x,_ in have]: have.insert(0,(b,1))
        return dict(items=have[:8],hearts=hp,count=n,toast=("diamond","Goal reached",q[0],q[1]),crosshair=s.cam.at(t)["kind"]=="first_person",low=hp<=3)
