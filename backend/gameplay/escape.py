"""Agent 4: the 'escape' plot as real, timed gameplay events. All cuts and actions are cued to spoken words."""
import re
import numpy as np
from character.actor import Actor,PI
from camera.director import Cameras
from gameplay.world import World,INF
from world_generation.islands import island,tree,hut,foliage
from graphics.blocks import *
from engine.anim import Burst,gather
from engine.geometry import box_vertices
X=.5; Y=65.; SL=(0,45,16); HB=(0,64,24)
class Escape:
    def __init__(s,job):
        b=job["brief"]; s.story=job["script"]; s.danger=b.get("danger"); s.N=b.get("countdown") or 0; s.words=job["voice"]["words"]; s.ids=[l.get("id") for l in job["script"]["lines"]]; s.seed=job["seed"]; s.look=TIMES[b["time"]]; s.title=job["script"]["title"]
        s.dur=s.words[-1]["end"]+1.1; s.sfx=[]; s.build(); s.fxs()
    def w(s,id_,word=None,k=0,fr=0.):
        L=[x for x in s.words if x["line"]==s.ids.index(id_)]; n=lambda q:re.sub(r"[^a-z']","",q.lower())
        if word:
            m=[x for x in L if n(x["word"])==word]
            if len(m)>k: return m[k]["start"]
        return L[0]["start"]+fr*(L[-1]["end"]-L[0]["start"])
    def build(s):
        w=s.w; T=s.T=dict(setup=w("setup")-.08,brk=w("setup","break",fr=.55),slime=w("setup","slime",fr=.8)-.12,throw=w("throw")-.05,dig=w("throw","keep",fr=.6)-.1,planks=w("planks")-.08,leave=w("planks","just",fr=.3)-.05,turn=w("turn")-.08,short=w("short")-.08,five=w("short","five",fr=.7)-.06,jump=w("jump","jump",fr=.3)+.02,miss=w("jump","miss",fr=.8)-.05,fall=w("fall")-.05,wait=w("fall","wait",fr=.5)-.05 if any("wait" in x["word"].lower() for x in s.words) else w("fall","hold",fr=.5)-.05,boing=w("boing")+.02,made=w("made")-.03,old=w("made","old",fr=.45)-.05,gone=w("made","gone",fr=.85)-.1,end=w("end")-.08)
        E=[x["start"] for x in s.words if x["line"]==len(s.ids)-1]; T["gone"]=T["old"]+.45; T["c1"],T["c2"]=E[-2]-.05,E[-1]-.05; f=s.danger; W=s.W=World(); C=s.sfx.append
        # ---- islands
        home=island(0,0,4,s.seed+3); home.update({(x,64,z):"grass" for x in(-1,0,1) for z in range(-3,5)}); home.update({(x,64,z):"grass" for x in range(-3,4) for z in(-4,-3)}); home.update({(0,64,5):"grass"}); home={k:v for k,v in home.items() if k[2]<=4 or k==(0,64,5)}; home.pop((0,64,5)); home.update(tree(-3,64,-2,4,s.seed)); home.update({(3,65,-2):"planks",(3,65,-3):"log",(2,65,-3):"cobble"}); home.pop((0,64,0),None)
        for k in[(x,y,z) for (x,y,z) in home if z>4]: home.pop(k)
        far=island(0,23,6,s.seed+8,depth=6,taper=.7); far={k:v for k,v in far.items() if k[2]>=17}; far.update({(x,64,z):"grass" for x in(-2,-1,0,1,2) for z in range(17,27)}); far.update(tree(-4,64,25,4,s.seed+1)); far.update(hut(3,64,24)); far.pop(HB,None)
        ledge=island(0,16,2,s.seed+5,top=44,depth=3); ledge.update({(x,44,z):"grass" for x in(-1,0,1) for z in(15,16,17)})
        tend=T["jump"]; bn=lambda x,z:({-2:1.03}.get(z,.0)*T["leave"] if z<-1 else T["leave"]+.55+(z+1)*.26)+abs(x)*.06
        T["boom"]=T["jump"]+.05
        for (x,y,z),n in home.items():
            dep=64-y; core=abs(x)<=1 and z>=-2
            if f=="fire": b=bn(x,z)+.5*dep if y<=64 else .2+.55*np.linalg.norm([x+4,(y-69)*.8,z+4]) if n in("log","leaves") and x<0 else .3; W.put("home",(x,y,z),n,burn=b if y>=64 else INF,off=T["gone"]+.03*(abs(x)+abs(z))+.05*max(0,dep),how="fall")
            elif f=="collapse": q=(abs(x)*.9+max(0,2-z)*.75); o=max(.35,T["leave"]*(1-q/6.5)) if not core else T["leave"]+.5+(z+2)*.2; W.put("home",(x,y,z),n,off=o+.05*dep,how="fall")
            else: W.put("home",(x,y,z),n,off=T["boom"]+.02*dep,how="boom")
        if f=="tnt":
            for p in((-2,65,1),(2,65,0),(1,65,-3),(-1,65,-3)): W.put("home",p,"tnt",off=T["boom"],how="boom")
        for k,v in far.items(): W.put("far",k,v)
        for k,v in ledge.items(): W.put("far",k,v)
        # ---- the one block: breaks on real mining hits
        t1=T["brk"]+.32; seq=[(-INF,"grass"),(t1,"slime"),(t1+.16,"stone")]; ts=T["dig"]; q=["iron_ore","gravel","sand","coal","planks"]; st=(T["planks"]-ts)/len(q)
        for i,n in enumerate(q): seq.append((ts+(i+1)*st-.02,n))
        seq.append((T["planks"]+.3,"dirt"))
        for (a,n),(b,_) in zip(seq,seq[1:]+[(T["gone"] if f!="tnt" else T["boom"],None)]): W.put("one",(0,64,0),n,on=a,off=b,how="gone" if b<T["leave"] else "fall")
        for a,_ in seq[1:]: C((a,"break",-7,{}))
        for a in np.arange(T["brk"]-.25,t1,.17): C((a,"hit",-13,{}))
        for a in np.arange(T["dig"],T["planks"],.17): C((a,"hit",-13,{}))
        s.oneT=[a for a,_ in seq[1:]]
        # ---- slime thrown to the ledge
        T["th"]=T["throw"]+.22; T["ld"]=min(T["th"]+1.15,T["dig"]-.05); W.put("slime",SL,"slime",on=T["ld"]); C((T["th"],"whoosh",-12,dict(dur=.5))); C((T["ld"],"slime",-9,{}))
        # ---- bridge
        T["b0"]=T["leave"]+.62; T["b1"]=T["short"]-.12; dt=(T["b1"]-T["b0"])/7; s.place=[T["b0"]+dt*(i+.30) for i in range(7)]; s.dt=dt
        bt=lambda i:max(s.place[i]+.55,T["turn"]+.35+i*(T["jump"]-T["turn"]-.4)/6.4)
        for i,a in enumerate(s.place):
            z=5+i; b=bt(i)
            if f=="fire": W.put("br",(0,64,z),"planks",on=a,burn=b,off=max(b+1.35,T["jump"]+.35 if i>4 else 0))
            elif f=="collapse": W.put("br",(0,64,z),"planks",on=a,off=max(b,T["jump"]+.1*(i-3) if i>4 else 0),how="fall")
            else: W.put("br",(0,64,z),"planks",on=a,off=T["boom"]+.03*(6-i),how="boom")
            C((a,"place",-7,{}))
        n=dict(fire="grass",collapse="cracked",tnt="tnt")[f]; W.put("hb",HB,"grass",off=T["end"]+.25,how="silent"); W.put("hb",HB,n,on=T["end"]+.25)
        W.index()
        # ---- player
        a=s.A=Actor(); z0=-1.35; zE=11.55; it="b:slime"
        a.add(0,"idle",(X,Y,z0),look=.55); a.add(T["brk"]-.3,"mine",(X,Y,z0)); a.add(t1+.05,"idle",(X,Y,z0),item=it,pitch=-.35); a.add(T["throw"],"throw",(X,Y,z0),item=it); a.add(T["th"],"throw",(X,Y,z0)); a.add(T["dig"]-.08,"mine",(X,Y,z0))
        a.add(T["planks"]+.12,"idle",(X,Y,z0),item="b:planks",pitch=-.1); a.add(T["leave"],"run",(X,Y,z0),(X,Y,4.35),item="b:planks",te=T["b0"],blend=.05); a.add(T["b0"],"bridge",(X,Y,4.35),(X,Y,zE),item="b:planks",te=T["b1"],n=7)
        a.add(T["b1"],"idle",(X,Y,zE),pitch=-.45); a.add(T["five"],"idle",(X,Y,zE),pitch=-.1,look=.4); a.add(T["jump"],"leap",(X,Y,zE),(X,46.,16.5),ab=(12.9,31.9),te=T["boing"])
        a.add(T["boing"],"bounce",(X,46.,16.5),(X,Y,20.2),ab=(62.2,43.2),zr=(.46,1.),te=T["made"]-.05); a.add(T["made"]-.05,"cheer",(X,Y,20.2)); a.add(T["old"],"idle",(X,Y,20.2),yaw=PI); a.add(T["end"]-.02,"walk",(X,Y,20.2),(X,Y,22.2),te=T["end"]+.75,blend=.05); a.add(T["end"]+.75,"idle",(X,Y,22.2),pitch=-.5); a.add(T["c2"],"idle",(X,Y,22.2),pitch=.1); a.done(s.dur+1)
        # ---- cameras
        c=s.cam=Cameras(a,W.solid); S=c.shot
        S(0,"hook: danger behind him","front",(.9,1.75,3.2),(-.05,1.35,0),(1.25,2.2,4.3),(-.05,1.0,0),fov=56,follow=1,ease="out",shake=.012)
        S(max(.9,w("hook","and",fr=.55)-.05),"tiny island in the sky","wide",(14,73.5,12.5),(.3,63.6,-.4),(11.5,71.5,11),fov=50)
        S(T["setup"],"him and his one block","front",(2.6,2.9,3.4),(.1,.65,.7),(2.2,2.6,3.1),fov=60,follow=1)
        S(T["brk"]-.32,"mining","first_person",(0,1.62,.28),(0,-.15,1.62),fov=70,follow=1)
        S(T["slime"],"reaction","close",(.75,1.75,2.5),(-.12,1.12,0),(.6,1.7,2.1),fov=50,follow=1)
        S(T["throw"],"throw","front",(2.7,2.3,3.9),(.2,1.15,.6),fov=62,follow=1)
        S(T["th"]+.42,"slime lands","tracking",(6.5,52,8.5),(.5,47,14.5),(5.5,49.5,9.5),(.5,45.4,16.2),fov=54)
        S(T["dig"]-.05,"mining","first_person",(0,1.62,.28),(0,-.15,1.62),fov=70,follow=1)
        S(T["planks"],"planks","front",(-1.0,1.8,2.7),(.1,1.15,0),fov=52,follow=1)
        S(T["leave"],"running out","behind",(1.5,2.9,-4.2),(0,.5,6),(1.4,3.4,-3.4),(0,-.4,5),fov=66,follow=1)
        S(T["turn"],"danger behind","front",(1.35,2.35,3.7),(-.25,.8,-1.5),(1.2,2.2,3.3),fov=62,follow=1,shake=.02)
        S((T["turn"]+T["short"])/2,"bridge from the side","side",(9.5,3.0,.6),(0,-.1,-1.6),(9.0,2.7,1.2),fov=58,follow=1)
        S(T["short"],"out of blocks","close",(.95,1.95,2.7),(-.1,1.1,0),fov=52,follow=1)
        S(T["five"],"the gap","high",(1.5,4.0,-2.7),(-.05,-1.2,4.6),(1.4,3.7,-2.3),(-.05,-1.6,4.8),fov=70,follow=1)
        if f=="tnt": S(T["jump"]-.18,"blast behind him","front",(4.6,68.3,17.6),(.3,65.2,8.5),(4.2,67.6,18.2),(.4,64.6,10),fov=62,shake=.10)
        else: S(T["jump"]-.18,"the jump","side",(9.5,67.2,11),(.5,65.4,13),(9,66.5,12.5),(.5,64,14),fov=58)
        S(T["miss"],"falling away","above",(1.9,4.2,-2.6),(0,-1.6,1.6),fov=66,follow=1)
        S(T["fall"],"falling","low",(2.3,-.4,3.4),(0,1.0,0),(2.0,-.8,3.0),fov=60,follow=1,shake=.03)
        S(T["wait"],"slime below","above",(1.5,3.9,-2.2),(0,-6,1.5),(1.3,3.3,-1.9),(0,-6,1.2),fov=62,follow=1)
        S(T["boing"]-.05,"bounce","tracking",(7.5,2.0,-4.0),(0,1.0,0),(6.5,1.2,-3.5),fov=60,follow=1)
        S(T["made"]-.1,"landing","front",(-1.6,2.0,3.9),(.1,1.1,0),(-1.4,1.9,3.5),fov=54,follow=1)
        S(T["old"],"looking back","behind",(1.7,3.3,4.6),(-.2,.7,-6),(1.5,3.0,4.0),fov=56,follow=1)
        S(T["end"],"the new block","shoulder",(2.6,2.9,-2.6),(0,.2,1.6),(2.3,2.7,-2.2),fov=60,follow=1)
        S(T["c1"],"realising","close",(.62,1.95,2.75),(-.1,1.25,0),(.5,1.8,2.3),fov=48,follow=1)
        S(T["c2"],"cliffhanger","low",(2.5,66.4,27),(.5,65.2,23.6),(1.9,66.0,26.2),fov=52)
        c.done(s.dur+.5)
        for t in np.arange(T["leave"],T["b0"],.2): C((t,"step",-11,{}))
        for t in s.place: C((t-.12,"step",-13,{}))
        C((T["jump"],"whoosh",-9,dict(dur=.6))); C((T["boing"],"boing",-3,{})); C((T["made"]-.05,"land",-7,{})); C((T["made"]+.12,"toast",-12,{})); C((0,"impact",-9,{})); C((T["five"],"impact",-8,{})); C((T["fall"]+.2,"heart",-6,{})); C((T["fall"]+.9,"heart",-5,{})); C((T["gone"],"rumble",-7,{})); C((T["end"]+.3,"hiss",-12,dict(dur=s.dur-T["end"]-.3))); C((T["c2"],"impact",-5,{}))
        if f=="tnt": C((T["turn"],"hiss",-10,dict(dur=T["boom"]-T["turn"]))); C((T["boom"],"boom",-1,{}))
        if f=="collapse":
            for i in range(9): C((.4+i*T["leave"]/9,"rumble",-14,{}))
        for i in range(1,s.N): C((T["jump"]*i/s.N,"tick" if i<s.N-3 else "tock",-10,{}))
        s.fol=foliage(home,s.seed,avoid={(0,0),*((0,z) for z in range(-2,5)),(-1,-2),(1,-1),(1,1)})+foliage(far,s.seed+2,avoid={(0,z) for z in range(17,27)}|{(1,25),(1,26),(2,26),(-1,z) and (-1,22)}); s.music=[("adventure",0,T["dig"]),("build",T["dig"],T["turn"]),("panic",T["turn"],T["jump"]),("silence",T["jump"],T["fall"]),("suspense",T["fall"],T["boing"]),("resolve",T["boing"],T["end"]),("suspense",T["end"],s.dur)]
    # ---- particles
    def fxs(s):
        T=s.T; B=s.b=s.W.debris(); G=[(.44,.75,.36,1),(.35,.65,.29,1),(.55,.85,.45,1)]
        for t in s.oneT: B.append(Burst(t,(.5,65.05,.5),16,speed=(.8,2.6),life=(.35,.7),size=(.07,.13),colors=[(.5,.5,.5,1),(.55,.4,.27,1),(.65,.6,.5,1)],gravity=-13,up_bias=.8,seed=int(t*99),box=.35,fade=False))
        B.append(Burst(T["ld"],(.5,46,16.5),22,speed=(1,3),life=(.3,.7),size=(.09,.16),colors=G,gravity=-12,up_bias=.8,seed=4,fade=False)); B.append(Burst(T["boing"],(.5,46.1,16.5),70,speed=(1.5,5),life=(.4,.9),size=(.10,.2),colors=G,gravity=-13,up_bias=.7,seed=5,fade=False))
        B.append(Burst(T["made"]-.05,(.5,65.1,20.2),20,speed=(.8,2.2),life=(.3,.6),size=(.07,.13),colors=[(.45,.63,.25,1),(.5,.36,.25,1)],gravity=-12,up_bias=.6,seed=6,fade=False))
        if s.danger=="tnt":
            for i,p in enumerate(((-1.5,65.5,1.5),(2.5,65.5,.5),(1.5,65.5,-2.5),(-.5,65,-2.5),(.5,64.5,7))): B.append(Burst(T["boom"]+.05*i,p,34,speed=(2,9),life=(.5,1.2),size=(1.,2.4),colors=[(1,1,1,1),(.86,.86,.86,1),(.62,.62,.62,1)],gravity=1,drag=3.6,grow=.35,seed=40+i,fade=False))
    def smoke(s,t,cells):
        o=[]; r=np.random.default_rng(5); T=s.T
        for i,(x,y,z) in enumerate(cells[:60]):
            q=np.random.default_rng(i*17+int(z)*5+300)
            for j in range(2): ph=(t*q.uniform(.35,.6)+q.random())%1; g=q.choice([.13,.2,.29]); o.append((x+q.random()+ph*.4,y+1+ph*3,z+q.random(),q.uniform(.2,.34)*(1-.5*ph),g,g,g,.92))
        if t>T["end"]+.25:
            for i in range(26): ph=(t*r.uniform(.5,.9)+r.random())%1; g=r.choice([.18,.3,.42]); o.append((HB[0]+r.random(),HB[1]+1+ph*2.2,HB[2]+r.random(),r.uniform(.12,.26)*(1-.4*ph),g,g,g,.9))
        for i in range(40):                                        # drifting leaves
            ph=(t*r.uniform(.10,.18)+r.random())%1; c=(-3,-2) if i%2 else (-4,25); o.append((c[0]+.5+r.uniform(-2.5,2.5)+np.sin(t+i)*.5,69.5-ph*6,c[1]+.5+r.uniform(-2.5,2.5)+ph*1.5,.10,.30,.50,.18,1.))
        return np.array(o,np.float32)
    # ---- one frame
    def frame(s,r,t):
        T=s.T; c=s.cam.at(t); P,yaw,p,it,kind=s.A.at(t); W=s.W; d=W.falling(t); tr=[]; fx=[cross(*q,t=t) for q in s.fol if W.solid((q[0],q[1]-1,q[2]),t) and not any(e[5]<t for e in W.ix.get((q[0],q[1]-1,q[2]),()))]; E_=np.array(c["eye"]); fl=[q for q in W.flames(t) if np.linalg.norm(np.array(q)+.5-E_)>2.3]; fx+=[fire(*q) for q in fl]
        if s.danger=="fire" and t>T["end"]+.9: fx.append(fire(HB[0],HB[1]+1,HB[2],h=.5+.8*min(1,(t-T["end"]-.9)/1.2)))
        fp=c["kind"]=="first_person"
        if fp:
            e,g=np.array(c["eye"]),np.array(c["target"]); f=(g-e)/np.linalg.norm(g-e); rt=np.cross(f,[0,1,0]); rt/=np.linalg.norm(rt); up=np.cross(rt,f); h=p.get("use",.3); m=np.eye(4,dtype=np.float32); m[:3,0],m[:3,1],m[:3,2]=rt,up,-f; m[:3,3]=e+f*(.62+.16*h)+rt*(.24-.12*h)+up*(-.36+.10*h)
            m=m@rot_x(-1.05-.45*h)@rot_y(.25)@rot_z(.18); d.append(box_vertices((.13,.42,.13),["p_arm","p_arm","p_hand","p_armt","p_arm","p_arm"],matrix=m))
            hits=[x for x in s.oneT if x>t]
            if hits and hits[0]-t<.5: d.append(box_vertices((1.006,)*3,"crack%d"%min(3,int((.5-(hits[0]-t))*8)),offset=(.5,64.5,.5)))
        else: d.append(player(P,yaw,p,item=it,flash=.4 if s.danger=="tnt" and T["boom"]<t<T["boom"]+.35 else 0))
        if T["th"]<=t<T["ld"]:
            u=(t-T["th"])/(T["ld"]-T["th"]); q=np.array([.2,66.6,-.7])*(1-u)+np.array([.5,45.5,16.5])*u; q[1]=66.6+(9*u-30.1*u*u); d.append(box_vertices((.55,)*3,"slime",matrix=translate(*q)@rot_y(t*7)@rot_x(t*5)))
        flash=(1,1,1)
        if s.danger=="tnt":
            for q in((-2,65,1),(2,65,0),(1,65,-3),(-1,65,-3)):
                if t<T["boom"] and int(t*(2+4*t/T["boom"]))%2: d.append(box_vertices((1.01,)*3,"tnt_side",offset=(q[0]+.5,q[1]+.5,q[2]+.5),flash=.7))
            if t>T["end"]+.25 and int(t*7)%2: d.append(box_vertices((1.01,)*3,"tnt_side",offset=(HB[0]+.5,HB[1]+.5,HB[2]+.5),flash=.7))
            if T["boom"]<t<T["boom"]+.35: flash=(1,.15,.15)
        pa=s.smoke(t,fl); g=gather(s.b,t,False); pa=pa if g is None else np.concatenate([pa,g]); pa=pa[np.linalg.norm(pa[:,:3]-E_,axis=1)>1.7]; z=np.mean([q[2] for q in fl]) if fl else 0; post=dict(POST)
        if s.danger=="tnt" and T["boom"]<=t<T["boom"]+.15: post["white_flash"]=.6*(1-(t-T["boom"])/.15)
        if T["fall"]<=t<T["boing"]: post["saturation"]=.92
        fo=np.array([P[0],P[1]-2,P[2]])
        return dict(t=t,camera=c,sky=s.look["sky"],fog=s.look["fog"],sky_light=s.look["light"],static=W.meshes(r,t)+["clouds"][:0],static_trans=["clouds"],dynamic=np.concatenate(d) if d else None,fx=np.concatenate(fx) if fx else None,trans=None,particles=pa,focus=fo,shadow_r=26,flash_col=flash,fire=(.5,66,z,.8 if fl and z<16 else 0.),post=post)
    def setup(s,r):
        q=np.random.default_rng(8); v=[]
        for y,p,a in((96,.26,.72),(18,.40,.85)):
            for x in range(-13,14):
                for z in range(-12,16):
                    if q.random()<p: v.append(box_vertices((12,4,12),"cloudw",offset=(x*12,y,z*12),emissive=.45,alpha=a))
        r.set_static("clouds",np.concatenate(v))
    # ---- interface state
    def ui(s,t):
        T=s.T; left=7-sum(a<=t for a in s.place); have=[]
        if s.oneT[0]+.05<t<T["th"]: have=[("slime",1)]
        elif t>=T["planks"]+.1 and left>0: have=[("planks",left)]
        n=None
        if t<T["jump"]: k=int(t/T["jump"]*s.N); n=(s.N-k,t-k*T["jump"]/s.N)
        elif t<T["jump"]+.5: n=(0,t-T["jump"])
        elif T["c1"]<=t<T["c2"]: n=(s.N,t-T["c1"])
        elif t>=T["c2"]: n=(s.N-1,t-T["c2"])
        return dict(items=have+[("cobble",12),("dirt",30)],hearts=10 if t<T["boing"] else 6.5,count=n,toast=("slime","Advancement Made!","Slime Saved Me",T["made"]+.1),crosshair=s.cam.at(t)["kind"]=="first_person",low=T["fall"]<t<T["boing"])
