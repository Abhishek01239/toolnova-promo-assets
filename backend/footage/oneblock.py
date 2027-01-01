"""Draws a One Block story (gameplay/sandbox.py) with the footage engine. The story logic, cameras and timing stay the same."""
import numpy as np
from . import actors as A, render as R
from .materials import ARR,L
from .world import World,SPEC,NAMES,box,T as Tr,RX,RY,RZ,fbm,vnoise
from . import builders as B
from engine import textures as tx
from engine.anim import gather
MAP=dict(planks="oak",log="oak_log",leaves="oak_leaves",iron_block="iron",coal="coal_ore",water="glass"); nm=lambda n:MAP.get(n,n)
# hot-bar icons and block chips use the new textures too
_om=tx._make_blocks
def _mk():
    _om()
    for o,n in dict(grass_top="grass_top",grass_side="grass_side",dirt="dirt",stone="stone",cobble="cobble",planks="oak",log_side="oak_log",log_top="oak_top",sand="sand",gravel="gravel",coal="coal_ore",iron_ore="iron_ore",gold_ore="gold_ore",diamond_ore="diamond_ore",gold="gold",iron_block="iron",diamond="diamond",obsidian="obsidian",slime="slime",tnt_side="tnt_side",tnt_top="tnt_top",char="char",leaves="oak_leaves").items():
        a=ARR[L[n]].astype(float)
        if n=="oak_leaves": a[...,3]=255
        tx.add(o,a.astype(np.uint8))
tx._make_blocks=_mk
OX,OY,OZ,NX,NY,NZ=-14,54,-14,29,30,36
def pickaxe(o,m,sky,blk): A.pick(o,m@RX(-.35),sky,blk)
def held(b):
    n=nm(b); t=[NAMES.index(n)]; from .world import TEX; s,tp,bt=TEX[t[0]]; inv={v:k for k,v in L.items()}; q=[inv[s]]*2+[inv[tp],inv[bt]]+[inv[s]]*2
    return lambda o,m,sky,blk:o.append(box((-.14,-.14,-.14),(.14,.14,.14),q,m@Tr(0,-.10,.20)@RY(.6),[(16,16)]*6,sky,blk))
def cube(n,c,s=.98,tint=(1,1,1),glow=0.):
    from .world import TEX; inv={v:k for k,v in L.items()}; a,b,d=TEX[NAMES.index(n)]; h=s/2; q=box((-h,-h,-h),(h,h,h),[inv[a]]*2+[inv[b],inv[d]]+[inv[a]]*2,Tr(*c),[(16,16)]*6,1.,glow,tint); return q
def backdrop(seed):
    """far floating islands with trees and waterfalls, so every direction has depth"""
    w=World(230,70,230,seed+3); r=w.r; c=115; spots=[]
    for k in range(13):
        a=k*2.39996+seed; d=r.uniform(38,96); x,z=int(c+np.cos(a)*d),int(c+np.sin(a)*d); y=int(r.uniform(26,46) if d<60 else r.uniform(18,54)); s=r.uniform(5,10)*(1+d/140); spots.append((x,y,z,s))
    for i,(cx,cy,cz,s) in enumerate(spots):
        rx,rz=s,s*r.uniform(.7,1.); dp=s*1.25; K=int(s*1.5)+1
        for x in range(cx-K,cx+K+1):
            for z in range(cz-K,cz+K+1):
                if not w.ok(x,0,z): continue
                d=np.hypot((x-cx)/rx,(z-cz)/rz)+(vnoise(x,z,5,i)-.5)*.55
                if d>=1: continue
                top=min(66,int(cy+1.8*(1-d)*fbm(x,z,8,i+1,2)*1.6)); bot=int(cy-1-dp*(1-d)**.75*(.45+.9*vnoise(x,z,3.2,i+2)))
                for y in range(max(0,bot),top+1): k=top-y; w.b[x,y,z]=SPEC["grass" if k==0 else "dirt" if k<3 else "stone" if vnoise(x+y,z-y,4,9)<.72 else "andesite"]
        for _ in range(int(s*.8)):
            x,z=int(cx+r.uniform(-.7,.7)*rx),int(cz+r.uniform(-.7,.7)*rz); y=w.top(x,z) if w.ok(x,0,z) else 0
            if 0<y<55 and w.b[x,y-1,z]==SPEC["grass"]: [B.oak,B.birch,B.spruce][int(r.integers(3))](w,x,y,z)
    B.scatter(w,(0,0,230,230),[("tg1",3,1),("tg2",3,1),("poppy",.4,.9),("dandelion",.4,.9)],.35); wf=[]
    for cx,cy,cz,s in spots[:9:2]:
        x=cx; 
        while w.ok(x,cy-1,cz) and w.b[x,cy-1,cz]: x+=1
        if w.ok(x,0,cz): wf.append(B.fall(x,cz,max(0,cy-34),w.top(x-1,cz)-.1,"x"))
    return w,wf,np.array((-c+.0,64-38.,-c+.0))
class Film:
    def __init__(s,sc,W,H,samples=4):
        s.sc=sc; r=s.r=R.Renderer(W,H,samples=samples,shadow=4096 if W>600 else 2048); w,wf,o=backdrop(sc.seed%97); v=w.mesh(); v[:,:3]+=o; s.base=v; a=np.array(w.plants,np.float32); a[:,8]=1; a[:,:3]+=o; s.farp=a; s.bv=v; f=np.concatenate(wf); f[:,:3]+=o; s.water=r.watermesh(f); s.lavam=r.watermesh(B.sea(0.)); s.clouds=r.cloudmesh(R.clouds(3+sc.seed%5)); s.far=r.mesh(v); s.key=None; s.plants=None; s.wmesh=None
    def world(s,t):
        """re-mesh the play island only when a block, burn state or flame changed"""
        W=s.sc.W; st=[]; k=[]
        for g,Ls in W.g.items():
            on,off,bu=W.arr[g]; a=(on<=t)&(t<off); c=a&(t>bu+1.1); st.append((Ls,a,c)); k+=[a.tobytes(),c.tobytes()]
        fl=tuple(W.flames(t)); k=(tuple(k),fl)
        if k==s.key: return
        s.key=k; w=World(NX,NY,NZ)
        for Ls,a,c in st:
            for e,x,y in zip(Ls,a,c):
                if x: p=e[0]; w.set(p[0]-OX,p[1]-OY,p[2]-OZ,"char" if y and e[1]!="leaves" else nm(e[1]))
        for x,y,z in fl: w.lights.append((x-OX,y-OY,z-OZ,13))
        for x in range(NX):                                   # nothing below the island: it hangs in open air
            pass
        v=w.mesh(); v[:,:3]+=(OX,OY,OZ); v[:,10]=np.maximum(v[:,10],np.where(v[:,7]<0,.55,.0)); s.isle=v; s.w=w; s.flames=fl
        P=[]
        for x,y,z,n in s.sc.fol:
            if W.solid((x,64,z),t) and not any(e[5]<t for e in W.ix.get((x,64,z),())):
                h=(x*37+z*91)%7/7.; n=n if (x*53+z*29+s.sc.seed)%6==0 else "tallgrass"; tn=dict(tallgrass=("tg1","tg2","tg3","fern")[(x*5+z*3)%4]).get(n,n); P.append([x+.5+h*.2-.1,65,z+.5-h*.2+.1,.95+.1*h,*(np.ones(3)*(.95+.1*h)),L[tn],1.,h-.5])
        P=np.concatenate([s.farp,np.array(P,np.float32).reshape(-1,10)]).astype(np.float32)
        if s.plants: [q.release() for q in s.plants[2:0:-1]]; s.plants[0].release()
        s.plants=s.r.plants(P)
    def at(s,p): a=s.w.at((p[0]-OX,p[1]-OY,p[2]-OZ)); return max(a[0],.55),a[1]
    def human(s,t,hurt):
        P,yaw,p,it,kind=s.sc.A.at(t); g=lambda k,d=0.:float(p.get(k,d)); up=g("up"); u=g("use"); w=g("walk"); ph=g("phase"); k=g("kick"); kp=g("kphase"); b=np.sin(t*1.7)
        o=dict(ll=np.sin(ph)*w+k*np.sin(kp)*.7,rl=-np.sin(ph)*w-k*np.sin(kp)*.7,la=(1-up)*(-np.sin(ph)*w+.05*b)+up*(-2.7+.3*np.sin(g("fph")+1.3)),ra=(1-up)*(np.sin(ph)*w-.05*b-1.55*u-(.45 if it and not u else 0))+up*(-2.7+.3*np.sin(g("fph")-1.3)),lz=.05-.40*up,rz=.05-.40*up,hx=-g("hpitch"),hy=g("hyaw"),bend=.45*g("sneak"),y=0.,pitch=0.)
        item=pickaxe if kind=="mine" else held(it[2:]) if it and it.startswith("b:") and it[2:] not in("lava","water") else None; sk,bl=s.at((P[0],P[1]+1,P[2])); v=A.human(tuple(P),yaw,"idle",0.,"h",sk,bl,item=item,**o)
        if hurt: v[:,12:15]*=(1.9,.45,.42)
        return v
    def arm(s,t,c):
        e,g=np.array(c["eye"],float),np.array(c["target"],float); f=(g-e)/np.linalg.norm(g-e); rt=np.array([-1.,0,0]); up=np.cross(rt,f); p=s.sc.A.at(t)[2]; h=float(p.get("use",.3)); m=np.eye(4); m[:3,0],m[:3,1],m[:3,2]=rt,up,-f; m[:3,3]=e+f*(.70+.10*h)+rt*(.36-.10*h)+up*(-.40+.08*h); o=[]
        m=m@RZ(.25)@RX(-.95-.55*h); o.append(box((-.075,-.45,-.075),(.075,.02,.075),["h_hand"]*6,m,[(3,9)]*2+[(3,3)]*2+[(3,9)]*2))
        q=m@Tr(0,.02,0); o.append(box((-.028,-.10,-.028),(.028,.52,.028),"spruce",q,[(2,10)]*2+[(2,2)]*2+[(2,10)]*2))
        for y,z in((.50,0),(.485,.07),(.485,-.07),(.45,.14),(.45,-.14),(.39,.20),(.39,-.20)): o.append(box((-.03,y-.035,z-.037),(.03,y+.035,z+.037),"iron",q,[(1,1)]*6))
        return o
    def frame(s,t):
        sc=s.sc; W=sc.W; s.world(t); c=sc.cam.at(t); E=np.array(c["eye"],float); d=[s.isle]; fp=c["kind"]=="first_person"; hurt=any(-q<=t<-q+.35 for q in sc.flash if q<0); f=f"fire{int(t*12)%8}"
        for (x,y,z),n,on,off,how,bu in (e for g in W.g.values() for e in g):
            q=t-off
            if how=="fall" and 0<=q<1.7: d.append(cube("char" if t>bu+1.1 else nm(n),(x+.5,y+.5-10*q*q,z+.5)))
        for x,y,z in s.flames:
            if np.linalg.norm(np.array((x+.5,y+.5,z+.5))-E)<(2.7 if len(s.flames)>3 else 1.5): continue      # no flame wall in front of the lens
            for a in(.785,-.785): q=box((-.62,0,-.001),(.62,1.3,.001),f,Tr(x+.5,y,z+.5)@RY(a),[(16,16)]*6); q[:,11]=2.; d.append(q)
        if fp:
            d+=s.arm(t,c); H=[x for x in sc.oneT if x>t]
            if H and H[0]-t<.55: d.append(box((-.002,63.998,-.002),(1.002,65.004,1.002),f"crack{min(3,int((.55-(H[0]-t))*7.5))}",None,[(16,16)]*6))
        else: d.append(s.human(t,hurt))
        M=sc.mon_at(t) if getattr(sc,"mon",None) else None
        if M:
            p,rm,mo,yw,hu=M; sk,bl=s.at((p[0],66,p[2]+.6)); d.append(A.munch(p,yw,t,mo,1.,max(.12,bl),blink=1. if (t*.37+.5)%1<.03 else 0.,look=.5*np.sin(t*1.3),hurt=hu))
            for a,b,n in sc.mon["F"]:
                if a<=t<b: u=(t-a)/(b-a); w=sc.A.at(t)[0]; d.append(cube(nm(n),(w[0]+(p[0]-w[0])*u,66.3+1.5*4*u*(1-u),w[2]+(p[2]+.5-w[2])*u),.62))
        for q in sc.an:
            if q["t"]<=t<q["off"]+1.5: u=t-q["t"]; hop=.9*np.exp(-u*1.2)*abs(np.sin(u*7)); y=65+hop-(10*(t-q["off"])**2 if t>q["off"] else 0); wb=.22*np.sin(u*1.3+q["yaw"]); d.append(A.animal(q["kind"],(q["p"][0]+wb,y,q["p"][1]),q["yaw"]+.5*np.sin(u*.8),t+q["yaw"],1. if hop>.1 or t>q["off"] else abs(np.cos(u*1.3+q["yaw"]))*.6,graze=.0))
        for a,b,q,n in sc.fallers:
            if a<=t<b: d.append(cube(nm(n),(q[0]+.5,65.5+11*(1-((t-a)/(b-a))**2),q[2]+.5)))
        for q in sc.tn:
            if t>.9 and q["t"]<t<min(q["off"],W.ix.get((q["c"][0],65,q["c"][1]),[[0,0,0,0]])[0][3]) and (t-q["t"])*(2.2+(3 if q["off"]-t<1.2 else 0))%1>.68: k=cube("w_white",(q["c"][0]+.5,65.5,q["c"][1]+.5),1.015); k[:,11]=2.; k[:,12:15]=(1.,.72,.5); d.append(k)
        b=next((x for x in getattr(sc,"bolts",[]) if x[0]<=t<x[0]+.28),None)
        if b and int((t-b[0])*25)%3!=2:
            rr=np.random.default_rng(int(t*25)); x,z=b[1][0]+.5,b[1][1]+.5
            for k in range(14): nx,nz=x+rr.uniform(-1,1)*.9,z+rr.uniform(-1,1)*.4; q=box((-.12,-1.15,-.12),(.12,1.15,.12),"w_white",Tr((x+nx)/2,66+k*2.1,(z+nz)/2),[(16,16)]*6); q[:,11]=2.; q[:,12:15]=1.6; d.append(q); x,z=nx,nz
        ly=sc.lava_y(t); o=[]; q=np.random.default_rng(5)
        for i,(x,y,z) in enumerate(s.flames[:60]):
            h=np.random.default_rng(i*17+int(z)*5+300)
            for j in range(3): ph=(t*h.uniform(.35,.6)+h.random())%1; g=h.choice([.05,.09,.15]); o.append((x+h.random()+ph*.5,y+1.1+ph*3.2,z+h.random(),h.uniform(.16,.30)*(1-.4*ph),g,g,g,.85*(1-ph)))
            if i%2==0: ph=(t*h.uniform(.6,1.)+h.random())%1; o.append((x+h.random(),y+.4+ph*3.,z+h.random(),.07,1.6,.7,.12,1.))
        if t>sc.smk:
            for i in range(26): ph=(t*q.uniform(.5,.9)+q.random())%1; g=q.choice([.04,.09,.15]); a=q.random()*6.28; o.append((.5+.75*np.cos(a),64.9+ph*2.,.5+.75*np.sin(a),q.uniform(.12,.26)*(1-.4*ph),g,g,g,.9))
        if ly>31:
            for i in range(90): ph=(t*q.uniform(.4,.8)+q.random())%1; hh=q.uniform(1,3.6); o.append((q.uniform(-18,19),ly+hh*4*ph*(1-ph),q.uniform(-18,19),q.uniform(.08,.17),1.7,.75,.14,1.))
        pa=np.array(o,np.float32).reshape(-1,8); g=gather(sc.b,t,False)
        if g is not None: g=g.copy(); g[:,4:7]=np.clip(g[:,4:7],0,1)**2.2; pa=np.concatenate([pa,g])
        pa=pa[np.linalg.norm(pa[:,:3]-E,axis=1)>1.4]
        from graphics.blocks import TIMES
        k=1. if sc.look is TIMES["night"] else 0.                 # a story that starts at night can still have a sunrise
        for a,m in sc.sky_ev: u=np.clip((t-a)/1.1,0,1); k=k*(1-u)+(1. if m=="night" else 0.)*u
        base="sunset" if sc.look is TIMES["sunset"] else "day"
        X,Y=R.PRESETS[base],dict(R.PRESETS["night"],amb=(.17,.21,.34),sunc=(.20,.26,.42)); pr={n:tuple(np.array(X[n],float)*(1-k)+np.array(Y[n],float)*k) if isinstance(X[n],tuple) else X[n]*(1-k)+Y[n]*k for n in X}; pr["sun"]=X["sun"]; pr["stars"]=float(k)
        lk=float(np.clip((ly-34)/18,0,1))
        if lk>0: a=.35*lk; pr["hor"]=tuple(np.array(pr["hor"])*(1-a)+np.array((.95,.46,.22))*a)
        P=sc.A.at(t)[0]; foc=(.5,64+max(0,min(6,(P[1]-65)*.3)),.5)
        r=s.r; old=s.lavam; 
        d=np.concatenate(d); dd=dict(mesh=s.far,plants=s.plants,water=s.water,clouds=s.clouds,cloudy=130,lowcloud=(-26,64,20) if ly<31 else None,preset=pr,focus=foc,radius=26,lavay=ly,lavak=lk)
        if ly>31: dd["lavamesh"]=r.watermesh(B.sea(ly,700))
        im=r.draw(dd,dict(eye=tuple(E),target=tuple(c["target"]),fov=c["fov"]),t,d,pa)
        if ly>31: [x.release() for x in dd["lavamesh"][::-1]]
        for q in sc.flash:
            if q>0 and q<=t<q+.16: k_=.55*(1-(t-q)/.16); im=(np.arange(256)*(1-k_)+255*k_).astype(np.uint8)[im]
        return im
