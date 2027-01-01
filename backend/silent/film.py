"""Silent first-person films: one unbroken take, two hands, one title line, no voice. A story is a list of beats (stories/silent/*.json); every beat is an action below.
python3 backend/silent/film.py story.json out.mp4 [--fps 60] [--part 0/2]   |   --stills 0,1.5,3 sheet.png   |   --check   |   --actions"""
import sys,os,json,subprocess
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
import numpy as np
from footage import actors as A,render as R,builders as B
from footage.materials import ARR,L
from footage.world import World,SPEC,NAMES,TEX,KIND,box,T,RX,RY,RZ,fbm,vnoise
from engine.anim import Burst,gather,noise1
W,H,PY=1080,1440,300                                   # picture inside the 1080x1920 frame, like a game clip with a title above it
G=10; PI=np.pi; ss=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); V=lambda *a:np.array(a,float); INV={v:k for k,v in L.items()}
ACTIONS=dict(feed="hold params.item out, he bites it off your hand, chews and grows to params.size",pet="stroke his head; he purrs with closed eyes",notice_house="he turns, sees your house and hops over to it",eat_house="he eats the whole house in params.bites bites and grows to params.size",turn="he turns to you, now huge, and stomps closer",roar="roar with the mouth wide open, the camera shakes",feed_tnt="you throw your last TNT into his mouth; gulp",boom="silence, rumble, a muffled explosion inside, a burp of smoke, he shrinks back to a baby",walk_up="you walk over to the baby",pick_up="both hands lift him up to your face",night="the sun goes down while you hold him, a big moon rises",eat_moon="he opens his mouth and eats the moon; only his glowing eyes are left",wait="nothing moves for a moment (params.dur)")
DUR=dict(feed=2.0,pet=2.3,notice_house=2.4,eat_house=9.,turn=3.,roar=1.7,feed_tnt=2.1,boom=3.6,walk_up=2.,pick_up=2.4,night=3.2,eat_moon=4.2,wait=1.)
ITEMS=("grass","dirt","oak_log","hay","gold","diamond","pickaxe","stone","cake","tnt")
class Track:
    """smooth value over time: add(start, target, duration)"""
    def __init__(s,v): s.v0=np.array(v,float); s.K=[]
    def add(s,t,v,d=.4): s.K.append((t,np.array(v,float),max(d,1e-4)))
    def __call__(s,t):
        x=s.v0
        for a,v,d in s.K:
            if t>a: x=x+(v-x)*ss((t-a)/d)
        return x
def cube(n,c,s=.98,m=None,sky=1.,blk=0.):
    a,b,d=TEX[NAMES.index(n)]; h=s/2; return box((-h,-h,-h),(h,h,h),[INV[a]]*2+[INV[b],INV[d]]+[INV[a]]*2,T(*c)@(m if m is not None else np.eye(4)),[(16,16)]*6,sky,blk)
class Film:
    def __init__(s,st):
        s.st=st; s.seed=int(st.get("seed",3)); s.cam=Track((60.5,11.62,60.1)); s.look=Track((60.5,10.45,57.9)); s.shake=[]; s.sfx=[]; s.music=[]; s.b=[]; s.flash=[]; s.fly=[]
        s.pos=Track((60.5,G,57.9)); s.yaw=Track([0.]); s.size=Track([st.get("size",.30)]); s.cute=Track([1.]); s.hops=[]; s.open=[]; s.bites=[]; s.shut=[]; s.sq=[]; s.eye=Track((0,.4)); s.held=Track([0.]); s.glow=[]; s.puff=[]; s.roll=Track([0.]); s.lean=Track([0.])
        rest=lambda k:(k*.62,-1.05,-.55); s.hand={k:Track(rest(k)) for k in(1,-1)}; s.rest=rest; s.elb={k:Track((0.,0.,0.)) for k in(1,-1)}; s.item=[]; s.tod=Track([0.]); s.moon=Track((0.,0.)); s.hb=[]; s.toss=None; s.rumble=[]; s.ends={}
        s.world(); t=0.
        for i,q in enumerate(st["beats"]): d=float(q.get("dur",DUR[q["action"]])); getattr(s,"a_"+q["action"])(t,d,q,i); s.ends[i]=(t,t+d,q["action"]); t+=d
        s.dur=t; s.house_plan(); s.r=None
    # ---------------------------------------------------------------- world
    def world(s):
        w=World(120,52,120,s.seed); X,Z=np.meshgrid(np.arange(120),np.arange(120),indexing="ij"); d=np.hypot((X-60)/1.1,Z-58); H_=(G-1+np.clip((d-24)/6,0,9)*(.25+1.3*fbm(X,Z,17,s.seed,3))*np.clip((d-22)/10,0,1)).astype(int); r=w.r
        for x in range(120):
            for z in range(120): h=H_[x,z]; w.b[x,0:h-2,z]=SPEC["stone"]; w.b[x,max(0,h-3):h,z]=SPEC["dirt"]; w.b[x,h,z]=SPEC["grass"]
        for z in range(51,75):
            for x in range(56,66):
                if abs(x-60.3-.9*np.sin(z*.45))<1.2+vnoise(x,z,2,3)*.8: w.b[x,G-1,z]=SPEC["path"]
        for x,z,k in((45,46,1),(43,55,0),(78,44,1),(80,56,0),(50,36,2),(70,35,1),(60,33,2),(39,40,0),(84,38,2),(76,66,0),(42,66,1)): [B.oak,B.bigoak,B.birch][k](w,x,w.top(x,z),z)
        for _ in range(420):
            x,z=int(r.integers(4,116)),int(r.integers(4,116))
            if d[x,z]>27 and w.b[x,w.top(x,z)-1,z]==SPEC["grass"]: (B.spruce if r.random()<.35 else B.oak if r.random()<.6 else B.bigoak)(w,x,w.top(x,z),z)
        B.lamppost(w,51,57,3,"spruce","+x"); B.lamppost(w,77,60,3,"spruce","-x"); B.fenceline(w,[(x,38) for x in range(48,74)]+[(48,z) for z in range(38,54)],"spruce")
        B.scatter(w,(26,26,96,92),[("tg1",5,.95),("tg2",5,.9),("tg3",4,.85),("poppy",.9,.9),("dandelion",.9,.9),("daisy",.9,.9),("cornflower",.7,.9),("allium",.4,.95)],.30,avoid=lambda x,z:abs(x-60)<4 and 52<z<66)
        s.o=V(51,G-3,40); h=s.h=World(20,30,15,s.seed+1); h.b[:,0:2,:]=SPEC["dirt"]; h.b[:,2,:]=SPEC["grass"]
        h.b[8:11,2,11:15]=SPEC["path"]; y=3; B.house(h,5,y,3,10,7,5,"birch","dark_log","dark",door=5,front="+z")
        for x in(4,15): B.lantern(h,x,y,11); 
        for x in(7,8,12,13): h.set(x,y,10,"bush")
        for x in(6,13): h.w_=0; B.fence(h,x,y,12,"dark"); B.fence(h,x,y+1,12,"dark"); B.fence(h,x,y+2,12,"dark")
        for x in range(5,15):
            for z in(10,11,12,): B.slab(h,x,y+3+(.5 if z==10 else 0),z,"dark")
        B.lantern(h,9,y+2,12,True); s.w=w
    def house_plan(s):
        """when is every block, box and plant of the house eaten"""
        h=s.h; C=np.argwhere(h.b>0); s.C=C[C[:,1]>=3]; s.Cn=[NAMES[h.b[tuple(c)]] for c in s.C]; r=np.random.default_rng(4); INF=1e9
        P=s.C+.5+s.o; BX=[b for b in h.boxes]; bc=np.array([b[:,:3].mean(0) for b in BX])+s.o; pl=np.array(h.plants,np.float32).reshape(-1,10); pc=pl[:,:3]+s.o
        def off(c):
            o=np.full(len(c),INF)
            for tb,ce,ra,k in s.hb: m=(np.hypot(*(c-ce).T[:2])<1e9)&(np.linalg.norm((c-ce)*V(1,.8,1),axis=1)<ra)&(o>1e8); o[m]=tb-.42+.34*r.random(m.sum())
            return o
        s.Co,s.Bo,s.Po=off(P),off(bc),off(pc); s.BX,s.bc,s.pl=BX,bc,pl; s.tr=s.trample(np.array(s.w.plants,np.float32)[:,:3]); s.Po=np.minimum(s.Po,s.trample(pc)); door=[i for i,b in enumerate(BX) if b[0,5] in(L["door_bot"],L["door_top"])]; s.Bo[door]=INF
        s.hkey=None
    def trample(s,P):
        """when does he step on each plant (grass never grows through him)"""
        o=np.full(len(P),1e9)
        for t in np.arange(0,s.dur,.04):
            if float(s.held(t)[0])>.3: break
            z=float(s.size(t)[0])*.0586; p=s.pos(t); a=float(s.yaw(t)[0]); d=P-p; x=d[:,0]*np.cos(a)-d[:,2]*np.sin(a); f=d[:,0]*np.sin(a)+d[:,2]*np.cos(a); m=(np.abs(x)<22*z+.42)&(f>-17*z-.42)&(f<29*z+.42)&(s.hopy(t)<1)&(o>1e8); o[m]=t
        return o
    def mouth(s,t): z=float(s.size(t)[0]); a=float(s.yaw(t)[0]); p=s.pos(t); l=float(s.lean(t)[0]); return V(p[0]+np.sin(a)*(.95*np.cos(l)+1.55*np.sin(l))*z,p[1]+s.hopy(t)+(1.55*np.cos(l)-.95*np.sin(l))*z,p[2]+np.cos(a)*(.95*np.cos(l)+1.55*np.sin(l))*z)
    # ---------------------------------------------------------------- helpers for actions
    def S(s,t,name,db=-8,**k): s.sfx.append((float(t),name,db,k))
    def hopy(s,t): return sum(h*4*((t-a)/d)*(1-(t-a)/d) for a,d,h in s.hops if a<=t<a+d)
    def hopto(s,t,d,to,n=2,h=.5):
        p0=s.pos(t); to=np.array(to,float); e=d/n
        for i in range(n): a=t+i*e; s.pos.add(a+e*.08,p0+(to-p0)*(i+1)/n,e*.84); s.hops.append((a+e*.08,e*.84,h)); z=float(s.size(a)[0]); s.sq.append((a+e*.92,.25)); s.S(a+e*.92,"stomp" if z>1.2 else "hop",-3 if z>1.2 else -12,z=z); s.shake+=[(a+e*.92,.35,.05*z)] if z>1.2 else []
    def crumbs(s,t,p,n,k=18,sp=(.8,2.6),sz=(.03,.07)):
        im=ARR[TEX[NAMES.index(n)][1]].reshape(-1,4)[:,:3]/255. if n in NAMES else np.array([[.95,.9,.8],[.8,.3,.3]]); r=np.random.default_rng(int(t*97)); s.b.append(Burst(t,tuple(p),k,speed=sp,life=(.4,.9),size=sz,colors=[(*im[j],1) for j in r.integers(0,len(im),6)],gravity=-11,drag=.6,up_bias=.6,seed=int(t*31),box=.12,fade=False))
    def grow(s,t,z):
        s.size.add(t,[z],.22); s.cute.add(t,[float(np.clip(1.25-z*.75,0,1))],.3); s.sq+=[(t,-.30),(t+.24,.22)]; s.S(t,"grow",-13,z=z); p=s.pos(t)+V(0,z,0); s.b.append(Burst(t,tuple(p),16,speed=(1.5*z+1,3*z+1),life=(.35,.7),size=(.03+.03*z,.07+.05*z),colors=[(.27,.89,.82,1),(.55,.3,.75,1),(1,1,1,1)],gravity=0,drag=2.5,seed=int(t*7),fade=True))
    def reach(s,k,t,p,d=.3): s.hand[k].add(t,p,d)
    def tocam(s,t,p):
        c=s.cam(t); f=s.look(t)-c; f/=np.linalg.norm(f); rt=np.cross(f,(0,1,0)); rt/=np.linalg.norm(rt); u=np.cross(rt,f); q=np.array(p,float)-c; return V(q@rt,q@u,-(q@f))
    # ---------------------------------------------------------------- actions
    def spin(s,t,y):
        """he hops and turns in the air between the open hands, then sits down in them at height y"""
        y0=float(s.hy_(t)[0]); s.hy_.add(t+.1,[max(y0,y)+.10],.22); s.hy_.add(t+.5,[y],.30); s.S(t+.8,"cloth",-16)
        for k in(1,-1): s.reach(k,t,(k*.92,y0+.60,-1.10),.16); s.reach(k,t+.62,(k*.44,y+.60,-1.10),.22)
    def a_wait(s,t,d,q,i): pass
    def a_feed(s,t,d,q,i):
        it=q.get("item","grass"); z1=float(q.get("size",float(s.size(t)[0])*1.4)); first=t<.01; tb=t+(.62 if first else d*.44); z=float(s.size(t)[0]); p=s.pos(t); tip=p+V(.10,z*1.55-.20,z*.95+.32)
        c=s.cam(t); back=V(c[0],c[1],p[2]+1.75+z1*1.25); s.cam.add(tb+.35,back,.7); s.look.add(tb+.35,p+V(0,z1*1.25,0),.6)
        h=s.tocam(tb,tip); pre=h+V(.06,-.05,.22)
        if first: s.hand[1].v0=pre; s.hand[1].add(t+.12,h,.34)
        else: s.reach(1,t,(.5,-.75,-.6),.01); s.reach(1,t+.02,pre,.34); s.reach(1,tb-.28,h,.24); s.S(t+.05,"cloth",-20)
        s.item.append((t if first else t+.02,tb,it,1)); s.open.append((t-.3 if first else t+.25,tb-.05)); s.bites.append(tb); s.eye.add(t,(.1,.5),.2); s.S(tb,"crunch",0,z=z,kind=it); s.S(tb+.30,"crunch",-9,z=z,kind=it); s.S(tb+.52,"gulp",-13,z=z); s.crumbs(tb,tip+V(0,.22,-.1),it if it in NAMES else "gold",22)
        s.reach(1,tb+.03,h+V(.10,-.12,.35),.14); s.reach(1,tb+.35,s.rest(1),.5); s.grow(tb+.66,z1); s.S(tb+.80,"chirp",-12,z=z1); s.shake.append((tb,.18,.02)); 
        s.sq.append((tb,.18)); s.eye.add(tb+.5,(0,.7),.3)
    def a_pet(s,t,d,q,i):
        z=float(s.size(t)[0]); p=s.pos(t); c=s.cam(t); s.cam.add(t,(c[0],c[1],p[2]+1.55+z*1.35),.5); s.look.add(t,p+V(.28,z*1.7,0),.5); top=lambda u:s.tocam(t+.6,p+V(z*.99+.135,z*(2.02+.17*np.sin(u)),z*.42))
        s.elb[1].add(t,(.30,.34,.10),.3); s.elb[1].add(t+d-.4,(0,0,0),.4); s.reach(1,t+.02,top(0)+V(.30,.05,.20),.3); s.reach(1,t+.32,top(0),.2); n=int((d-.9)/.34)
        for k in range(n): s.reach(1,t+.55+k*.34,top(1.5 if k%2 else -1.5),.33); s.S(t+.55+k*.34,"cloth",-17)
        s.shut.append((t+.5,t+d-.35)); s.eye.add(t,(.5,.2),.2); s.eye.add(t+d-.4,(0,.5),.2); s.S(t+.5,"purr",-9,dur=d-.8); s.reach(1,t+d-.45,top(0)+V(.35,.02,.25),.2); s.reach(1,t+d-.25,s.rest(1),.3)
    def a_notice_house(s,t,d,q,i):
        s.S(t+.05,"chirp",-9,z=1.2,ask=1); s.yaw.add(t+.1,[PI*.92],.35); s.hops.append((t+.1,.35,.25)); s.S(t+.45,"hop",-12,z=.6); s.look.add(t+.35,(61.5,13.6,49),.7); s.cam.add(t+.8,(57.6,11.62,65.2),d-.7); s.S(t+.8,"run",-13,n=5); s.look.add(t+1.1,(63.6,13.2,52),d-1.)
        s.hopto(t+.7,d-.75,(66.9,G,54.0),4,.45); s.yaw.add(t+.7,[PI*.72],.3); s.yaw.add(t+d-.35,[-PI*.68],.35)
    def a_eat_house(s,t,d,q,i):
        n=int(q.get("bites",4)); z1=float(q.get("size",3.5)); z0=float(s.size(t)[0]); ce=[((66,12,51.5),4.3),((64.5,17.5,47),5.6),((59,12.5,49),6.4),((60,15,47),40.)]; ce=ce[:n-1]+ce[-1:]; e=d/n
        for k in range(n):
            a=t+k*e; tb=a+e*.46; z=z0+(z1-z0)*(k+1)/n; c,ra=ce[k]; s.open.append((a+.12,tb-.04)); s.S(a+.2,"suck",-9,dur=tb-a-.2); s.hb.append((tb,np.array(c,float),ra,k)); s.bites.append(tb); s.S(tb,"bigcrunch",-1,z=z); s.S(tb+.28,"crunch",-5,z=z,kind="oak"); s.S(tb+.55,"gulp",-11,z=z); s.shake.append((tb,.45,.05+.035*k)); s.sq.append((tb,.12)); m=s.mouth(tb)
            s.b.append(Burst(tb,tuple(m),40,speed=(1.5,5+z),life=(.6,1.2),size=(.06,.2),colors=[(.32,.2,.12,1),(.85,.78,.6,1),(.22,.14,.1,1)],gravity=-9,drag=.5,up_bias=.5,seed=k+50,box=.8,fade=False)); s.grow(tb+e*.36,z); s.pos.add(tb+e*.36,(66.9+.5*(k+1),G,54.0+.15*k),.3)
            s.look.add(a+.1,(63.7+.25*k,12.9+.9*k,52),.7); s.cam.add(a+.15,(57.6-.75*k,11.62,65.2+1.5*k),.9); s.S(a+.15,"run",-15,n=2)
    def a_turn(s,t,d,q,i):
        s.S(t+.1,"growl",-6,z=3); c=s.cam(t); p=s.pos(t); to=c+(V(64,G,50)-c)*V(1,0,1)/np.hypot(64-c[0],50-c[2])*8.6; to[1]=G; s.yaw.add(t+.25,[float(np.arctan2(c[0]-to[0],c[2]-to[2]))],.8); s.eye.add(t,(.2,-.3),.5); s.hopto(t+.75,d-1.05,to,2,1.1); z=float(s.size(t)[0]); s.look.add(t+.5,to+V(.2,z*1.55,0),d-.9); s.cam.add(t+1.3,c+V(-.15,-.1,.5),.8); s.lean.add(t+d-.8,[.34],.7); s.S(t+.9,"heart",-8); s.S(t+1.9,"heart",-7)
    def a_roar(s,t,d,q,i):
        z=float(s.size(t)[0]); s.open.append((t+.1,t+d-.35)); s.S(t+.1,"roar",0,z=z,dur=d-.3); s.shake.append((t+.12,d-.3,.13)); c=s.cam(t); s.cam.add(t+.12,c+V(0,-.12,.8),d*.6); s.reach(1,t+.1,(.25,-.20,-.70),.2); s.reach(-1,t+.1,(-.25,-.20,-.70),.2); s.reach(1,t+d-.3,s.rest(1),.3); s.reach(-1,t+d-.3,s.rest(-1),.3)
        m=s.mouth(t+.3); f=c-m; f/=np.linalg.norm(f); s.spit=getattr(s,"spit",[])+[(t+.15,t+d-.3,m,f)]
    def a_feed_tnt(s,t,d,q,i):
        z=float(s.size(t)[0]); s.reach(1,t,(.37,-.47,-.95),.35); s.reach(-1,t,(-.27,-.47,-.95),.35); s.S(t+.05,"cloth",-16); s.S(t+.2,"hiss",-12,dur=1.2); te=t+d*.52; s.item.append((t,te,"tnt",0)); s.reach(1,te-.22,(.37,-.60,-.74),.2); s.reach(-1,te-.22,(-.27,-.60,-.74),.2); s.reach(1,te-.02,(.37,.0,-1.1),.12); s.reach(-1,te-.02,(-.27,.0,-1.1),.12)
        ta=te+.55; s.toss=(te,ta); s.S(te,"whoosh",-7); s.open.append((t+.35,ta-.02)); s.bites.append(ta); s.S(ta,"gulp",-6,z=z); s.S(ta+.02,"crunch",-10,z=z,kind="oak"); s.sq.append((ta,.1)); s.reach(1,te+.3,s.rest(1),.4); s.reach(-1,te+.3,s.rest(-1),.4)
    def a_boom(s,t,d,q,i):
        z=float(s.size(t)[0]); s.eye.add(t,(0,.9),.3); s.S(t+.15,"rumblebelly",-8,dur=.75); tb=t+1.0; s.rumble.append((t+.2,tb)); s.S(tb,"boom",-1); s.shake.append((tb,.7,.16)); s.glow.append((tb,tb+.5)); s.sq+=[(tb,-.34),(tb+.35,.3)]; s.open.append((tb+.02,tb+1.3)); s.S(tb+.42,"burp",-2); p=s.pos(t); s.puff.append((tb+.05,z))
        ts=tb+.95; s.size.add(ts,[.30],.55); s.cute.add(ts,[1.],.4); s.lean.add(ts,[0.],.3); s.S(ts,"deflate",-7); s.hopto(ts,.9,p+V(-.6,0,.6),1,2.2); s.look.add(ts,p+V(-.6,.5,.6),.8); s.S(t+d-.5,"chirp",-7,z=.35,ask=1); s.b.append(Burst(ts,tuple(p+V(0,2,0)),60,speed=(2,7),life=(.5,1.2),size=(.08,.26),colors=[(.95,.95,.97,1),(.8,.8,.84,1),(.27,.89,.82,1)],gravity=1,drag=2.,seed=9,fade=True))
    def a_walk_up(s,t,d,q,i):
        p=s.pos(t+d); f=s.cam(t)-p; f[1]=0; f/=np.linalg.norm(f); s.cam.add(t,V(p[0],11.62,p[2])+f*1.75,d*.9); s.look.add(t,p+V(0,.45,0),d*.7); s.S(t+.1,"run",-10,n=int(d/.33)); s.yaw.add(t,[float(np.arctan2(f[0],f[2]))],.5); s.S(t+d*.6,"chirp",-9,z=.3)
    def a_pick_up(s,t,d,q,i):
        p=s.pos(t); c=s.cam(t); s.cam.add(t,c+V(0,-.35,0),.45); [(s.elb[k].add(t,(k*.20,0,0),.3),s.reach(k,t+.02,s.tocam(t+.55,p+V(0,.60,0))+V(k*.62,0,0),.3),s.reach(k,t+.34,s.tocam(t+.55,p+V(0,.60,0))+V(k*.44,0,0),.2)) for k in(1,-1)]; s.held.add(t+.55,[1.],.55); s.S(t+.5,"cloth",-12); s.S(t+.6,"chirp",-7,z=.28); s.cam.add(t+.6,c,.5); f=s.look(t)-c; f[1]=0; f/=np.linalg.norm(f); s.look.add(t+.6,c+f*6+V(0,.35,0),.7)
        for k in(1,-1): s.reach(k,t+.55,(k*.44,-.02,-1.10),.55)
        s.shut.append((t+1.3,t+d-.3)); s.S(t+1.2,"purr",-10,dur=d-1.3)
    def a_night(s,t,d,q,i):
        s.tod.add(t,[1.],d*.8); c=s.cam(t); s.look.add(t+.1,V(c[0],11.62+13,c[2]-40),d*.6); s.mc=c; s.hy_=getattr(s,'hy_',Track([-.62])); s.spin(t+.15,-.98); s.moon.add(t+.1,(1.,1.),d*.85); s.S(t+.3,"crickets",-15,dur=99); s.yaw.add(t+.1,[PI],.6); s.S(t+.2,"whoosh",-16); s.nightk=t; s.S(t+d*.45,"bell",-10)
        s.hyaw=getattr(s,"hyaw",Track([0.])); s.hyaw.add(t+.32,[PI],.45)
    def a_eat_moon(s,t,d,q,i):
        s.hyaw=getattr(s,"hyaw",Track([PI])); s.open.append((t+.25,t+1.35)); s.S(t+.25,"suck",-7,dur=1.1); tb=t+1.4; s.moon.add(t+.35,(1.,0.),1.05); s.bites.append(tb); s.S(tb,"crunch",-1,z=1.,kind="stone"); s.S(tb+.45,"gulp",-9,z=.5); s.tod.add(tb-.05,[2.],.25); s.shake.append((tb,.3,.04)); s.hyaw.add(tb+1.02,[0.],.45); s.spin(tb+.85,-.66); s.S(tb+1.0,"hop",-14,z=.4); s.S(tb+1.5,"chirp",-7,z=.4,ask=1); s.blinks=[tb+2.0,tb+2.3]; s.dark=tb
    # ---------------------------------------------------------------- drawing
    def setup(s,W_=W,H_=H,samples=4):
        s.r=r=R.Renderer(W_,H_,samples=samples,shadow=4096 if W_>600 else 2048); v=s.w.mesh(); c=v.reshape(-1,3,v.shape[1])[:,:,:3].mean(1); o=s.o; m=(c[:,0]>o[0])&(c[:,0]<o[0]+20)&(c[:,2]>o[2])&(c[:,2]<o[2]+15)&(c[:,1]>G-3)&(c[:,1]<G+.01)
        tri=v.reshape(-1,3,v.shape[1]); nn=tri[:,0,6:9]; cc=V(60,13,58); back=((cc-c)*nn).sum(1)+15*np.abs(nn[:,[0,2]]).max(1)+9*np.abs(nn[:,1])<0      # faces that can never be seen from the garden
        keep=~m&~back&(c[:,1]>2.); tk,ck=tri[keep],c[keep]; dd=np.hypot(ck[:,0]-60,ck[:,2]-58); o2=np.argsort(dd); tk,ck,dd=tk[o2],ck[o2],dd[o2]; az=np.arctan2(ck[:,0]-60,-(ck[:,2]-58)); sec=np.where(dd<20,-1,((az+PI)/(2*PI)*16).astype(int)%16)      # near to far, in 16 directions: only what the camera faces is drawn
        s.near_=r.mesh(tk[sec==-1].reshape(-1,v.shape[1])); s.secs=[r.mesh(tk[sec==k].reshape(-1,v.shape[1])) if (sec==k).any() else None for k in range(16)]; nr=~m&(np.hypot(c[:,0]-60,c[:,2]-54)<40)&(c[:,1]>G-2); s.shade=r.mesh(tri[nr].reshape(-1,v.shape[1])); pl=np.array(s.w.plants,np.float32); m=(pl[:,0]>o[0])&(pl[:,0]<o[0]+20)&(pl[:,2]>o[2])&(pl[:,2]<o[2]+15); s.pl0=pl[~m]; s.tr0=s.tr[~m]; s.hplants=None
    def housemesh(s,t):
        k=(tuple(np.packbits(s.Co>t)),tuple(s.Bo>t),tuple(s.Po>t),int((s.tr>t).sum()))
        if k==s.hkey: return
        s.hkey=k; h=World(*s.h.n,1); h.b=s.h.b.copy(); g=s.C[s.Co<=t]; h.b[tuple(g.T)]=0; h.boxes=[b.copy() for b,o in zip(s.BX,s.Bo) if o>t]; h.lights=[l for l in s.h.lights if h.b.size and (s.Co>t).mean()>.35]; v=h.mesh(); v[:,:3]+=s.o; s.hm=v; p=s.pl[s.Po>t].copy(); p[:,:3]+=s.o
        for q in(s.hplants or ())[2::-1]: q.release()
        s.hplants=s.r.plants(np.concatenate([s.pl0[s.tr0>t],p]))
    def munch(s,t):
        z=float(s.size(t)[0]); p=s.pos(t).copy(); p[1]+=s.hopy(t); o=.0
        for a,b in s.open:
            if a<t<b+.1: o=max(o,(.9+.06*np.sin(t*30))*ss((t-a)/.18)*(1. if t<b else 1-(t-b)/.1))
        for q in s.bites:
            if q<=t<q+.62 and not any(a<t<b for a,b in s.open): o=max(o,.30*abs(np.sin((t-q)*15))*(1-(t-q)/.62))
        bl=max([1. if a<t<b else 0. for a,b in s.shut]+[1. if (t*.31+.4)%1<.035 else 0.]+[1. if a<t<a+.12 else 0. for a in getattr(s,"blinks",[])]); sq=sum(k*np.exp(-(t-a)*7)*np.cos((t-a)*22) for a,k in s.sq if a<=t<a+.8); gl=max([1-(t-a)/(b-a) for a,b in s.glow if a<=t<b] or [0]); e=s.eye(t)
        for a,b in s.rumble:
            if a<t<b: sq+=.05*np.sin(t*55)*(t-a)/(b-a); p[0]+=.05*np.sin(t*47)*(t-a)/(b-a)
        return p,z,o,bl,float(np.clip(sq,-.4,.4)),gl,e
    def frame(s,t):
        if s.r is None: s.setup()
        r=s.r; s.housemesh(t); E=s.cam(t); Lk=s.look(t); dE=(s.cam(t+.03)-s.cam(t-.03))/.06; sp=float(np.hypot(dE[0],dE[2])); ph=s.bobphase(t); bob=min(sp/3.,1.); E=E+V(0,.055*bob*np.sin(ph*2),0); sh=np.zeros(3)
        for a,d,k in s.shake:
            if a<=t<a+d: sh+=V(noise1(t*22,1),noise1(t*22,2),noise1(t*22,3))*k*(1-(t-a)/d)**1.3
        E=E+sh*.6; f=Lk-E; D=np.linalg.norm(f); Lk=Lk+(V(noise1(t*.7,5),noise1(t*.6,6),0)*.012+sh*.35)*D; f=Lk-E; f/=np.linalg.norm(f); rt=np.cross(f,(0,1,0)); rt/=np.linalg.norm(rt); up=np.cross(rt,f); E=E+rt*.035*bob*np.sin(ph); C=np.eye(4); C[:3,0],C[:3,1],C[:3,2],C[:3,3]=rt,up,-f,E
        tod=float(s.tod(t)[0]); n=min(tod,1.); dark=max(0.,tod-1.); d=[s.hm]; hands=[]; s.parts=dict(munch=[],arm=[],item=[]); cw=lambda p:C[:3,:3]@np.array(p,float)+E
        # ---- eaten pieces fly into the mouth
        M=s.mouth(t)
        for off,c,nm_ in zip(s.Co,s.C,s.Cn):
            if off<=t<off+.30: u=(t-off)/.30; q=c+.5+s.o; d.append(cube(nm_,q+(M-q)*u*u+V(0,.8*u*(1-u),0),.46*(1-.45*u),RY(u*4+c[0])@RX(u*3)))
        for off,b,c in zip(s.Bo,s.BX,s.bc):
            if off<=t<off+.30: u=(t-off)/.30; v=b.copy(); v[:,:3]=(v[:,:3]+s.o-c)*.45*(1-.45*u)+c+(M-c)*u*u; d.append(v)
        # ---- Munch
        p,z,o,bl,sq,gl,e=s.munch(t); fl=lambda m:m.__setitem__((slice(None),1),m[:,1]+max(0.,G-m[:,1].min())); hk=float(s.held(t)[0]); yw=float(s.yaw(t)[0]); cu=float(s.cute(t)[0]); rl=float(s.roll(t)[0]); skl=1. if not dark else 1-.97*dark
        if hk>0:
            m=A.munch((0,0,0),0.,t,o,1.,0.,size=z,blink=bl,look=e[0],cute=cu,looky=e[1],squash=sq,roll=rl); hy=float(getattr(s,"hyaw",lambda q:[0.])(t)[0]); hp=cw((0,float(getattr(s,'hy_',lambda q:[-.62])(t)[0])+.012*np.sin(t*2.2),-1.10)); g=p*(1-ss(hk))+hp*ss(hk); cy=np.arctan2(-f[0],-f[2]); tl=np.eye(4); q=T(*g)@RY(yw*(1-ss(hk))+(cy+hy)*ss(hk) if hk<1 else cy+hy); m[:,:3]=m[:,:3]@q[:3,:3].T+q[:3,3]; m[:,6:9]=m[:,6:9]@q[:3,:3].T; hands.append(m)
        else: m=A.munch(tuple(p),yw,t,o,1.,0.,size=z,blink=bl,look=e[0],cute=cu,looky=e[1],squash=sq,glow=gl,roll=rl,lean=float(s.lean(t)[0])); fl(m); d.append(m)
        s.parts['munch']=[m]
        if dark>0:
            k=np.isin(m[:,5],[L["meye"],L["mpup"],L["w_white"]]); m[~k,10]*=1-.96*dark; m[~k,12:15]*=1-.93*dark
        # ---- hands: orange sleeves, skin at the tip, reaching from the shoulders
        sway=.012*np.sin(t*1.9)
        for k in(1,-1):
            h=s.hand[k](t)+V(.02*bob*np.sin(ph),sway-.03*bob*abs(np.sin(ph)),0); S0=V(k*.52,-.78,.10)+s.elb[k](t); v=h-S0; ln=np.linalg.norm(v); v/=ln; x=np.cross(V(0,1,0),v); x/=np.linalg.norm(x); y=np.cross(v,x); m=np.eye(4); m[:3,0],m[:3,1],m[:3,2],m[:3,3]=x,y,v,h; m=C@m; w_=.105; lg=max(ln,.9)
            if h[1]<-.95 and h[2]>-.7: continue
            a=box((-w_,-w_,-.30),(w_,w_,0),["h_hand"]*6,m,[(4,3),(4,3),(4,4),(4,4),(4,4),(4,4)],1.); b=box((-w_*1.12,-w_*1.12,-lg),(w_*1.12,w_*1.12,-.26),["h_armt"]*6,m,[(4,4)]*6,1.); hands+=[a,b]; s.parts['arm']+=[a,b]
        for a,b,it,k in s.item:
            if a<=t<b:
                h=s.hand[1](t) if k else (s.hand[1](t)+s.hand[-1](t))/2; sz=.24 if k else .36; q=cw(h+(V(0,.245,-.10) if it!='pickaxe' else V(-.01,.13,-.10)) if k else h+V(0,.03,-.10)); rot=C.copy(); rot[:3,3]=0; hands.append(s.thing(it,q,rot@RY(.5)@RX(.10) if k else rot,sz,t)); s.parts['item'].append(hands[-1])
        if s.toss and s.toss[0]<=t<s.toss[1]:
            a,b=s.toss; u=(t-a)/(b-a); q0=cw((.03,.05,-1.15)); q=q0+(M-q0)*u+V(0,1.9*4*u*(1-u),0); d.append(s.thing("tnt",q,RX(u*9)@RZ(u*5),.36+.16*u,t)); s.parts['item'].append(d[-1])
        # ---- particles
        o_=[]; r_=np.random.default_rng(2)
        for a,z_ in s.puff:
            if a<=t<a+2.6:
                m0=s.mouth(a); y_=float(s.yaw(a)[0]); ff=V(np.sin(y_),.12,np.cos(y_)); u=t-a
                for i in range(70):
                    b0=r_.uniform(0,.8); x=r_.normal(size=3); l=u-b0
                    if 0<l<1.5: g=r_.uniform(.10,.34); o_.append((*(m0+ff*(.2+5*(1-np.exp(-l*1.3)))+x*(.25+1.1*l)+V(0,l*1.2,0)),.25+.75*l,g,g,g*1.05,.85*(1-l/1.5)))
        for a,b,m0,ff in getattr(s,"spit",[]):
            if a<=t<b+.5:
                for i in range(46):
                    b0=r_.uniform(0,b-a); x=r_.normal(size=3); l=t-a-b0
                    if 0<l<.55: o_.append((*(m0+ff*13*l+x*(.3+2.2*l)),.05+.05*r_.random(),.75,.9,.85,.8))
        for q in s.w.lights[:2]:
            pass
        if n>.4 and not dark:
            for i in range(26): a=r_.uniform(0,6.28); x=r_.uniform(2.5,11); o_.append((60+np.cos(a+t*.15)*x,10.6+1.6*r_.random()+.3*np.sin(t*1.3+i),52+np.sin(a+t*.11)*x,.035,1.5,1.5,.5,float((np.sin(t*2+i*1.7)>.1)*(n-.4)*1.6)))
        pa=np.array(o_,np.float32).reshape(-1,8); g=gather(s.b,t,False)
        if g is not None: g=g.copy(); g[:,4:7]=np.clip(g[:,4:7],0,1)**2.2; pa=np.concatenate([pa,g])
        # ---- sky, moon
        D_=dict(R.PRESETS["day"],sun=(-.50,.66,.56),sunc=(1.08,.98,.80),amb=(.44,.50,.62),zen=R.S(36,104,232),mid=R.S(92,160,250),hor=R.S(200,226,250),bloom=.08,shaft=.05,cloud=(1.02,1.02,1.03)); N=dict(R.PRESETS["night"],sunc=(.17,.22,.36),amb=(.13,.17,.29),cloud=(.045,.06,.11),disc=0.); SU=dict(R.PRESETS["sunset"],cloud=(1.05,.66,.5)); X,Y,k=(D_,SU,n*2) if n<.5 else (SU,N,n*2-1); pr={q:tuple(np.array(X[q],float)*(1-k)+np.array(Y[q],float)*k) if isinstance(X[q],tuple) else X[q]*(1-k)+Y[q]*k for q in X}; pr["sun"]=D_["sun"]; pr["stars"]=max(0.,n*2-1.2)*(1-.55*dark)
        if dark>0:
            for q in("sunc","amb","hor","mid","zen"): pr[q]=tuple(np.array(pr[q])*(1-.90*dark))
        mr,ms=s.moon(t)
        if mr>.02 and ms>.02:
            q0=V(s.mc[0],s.mc[1]+4+24*mr,s.mc[2]-62); q=q0+(cw((0,-.30,-1.15))-q0)*(1-ms)**1.6; sz=max(.12,9.*ms**1.5); v=box((-sz/2,)*3,(sz/2,)*3,["moonb"]*6,T(*q)@RY((1-ms)*7+.25)@RX(.2+(1-ms)*5),[(16,16)]*6); v[:,11]=2.; v[:,12:15]=(.52,.54,.60); (hands if ms<.35 else d).append(v)
        gh=A.human((E[0]-f[0]*.45,G,E[2]-f[2]*.45),np.arctan2(f[0],f[2]),"walk" if bob>.3 else "idle",ph/7.5 if bob>.3 else t,"h")
        im=r.draw(dict(mesh=s.near_,more=[s.secs[k] for k in range(16) if s.secs[k] and abs((-PI+(k+.5)*PI/8-np.arctan2(f[0],-f[2])+PI)%(2*PI)-PI)<1.25],shade=s.shade,shade_key=1,plants=s.hplants,preset=pr,focus=(61,12,54),radius=26,soft=1.-.6*dark,sat=1.15,con=.28,ghost=gh,hands=np.concatenate(hands) if hands else None),dict(eye=tuple(E),target=tuple(Lk),fov=68,roll=.012*bob*np.sin(ph)+sh[0]*.25),t,np.concatenate(d),pa)
        return im
    def bobphase(s,t):
        if not hasattr(s,"_ph"): g=np.arange(0,s.dur+1,.02); c=np.array([s.cam(x) for x in g]); v=np.hypot(np.diff(c[:,0]),np.diff(c[:,2])); s._g=g; s._ph=np.r_[0,np.cumsum(v)]*3.4
        return float(np.interp(t,s._g,s._ph))
    def thing(s,it,q,m,sz,t):
        if it=="pickaxe": o=[]; A.pick(o,T(*q)@m@RZ(.6)@RX(-.9)@np.diag([.9,.9,.9,1]),1.,0.); return np.concatenate(o)
        if it=="cake":
            M_=T(*q)@m; h=sz/2; return np.concatenate([box((-h,-h,-h),(h,h*.2,h),"dark",M_,[(12,5)]*6),box((-h,h*.2,-h),(h,h*.75,h),"w_white",M_,[(12,3)]*6)]+[box((x-.02,h*.75,y-.02),(x+.02,h*1.05,y+.02),"w_red",M_,[(2,2)]*6) for x in(-h*.5,h*.5) for y in(-h*.5,h*.5)])
        v=cube(it,q,sz,m)
        if it=="tnt" and (t*7)%1>.5: v[:,12:15]=1.7
        return v
def _moon():
    from footage.materials import add
    r=np.random.default_rng(6); im=np.zeros((16,16,4)); im[...,3]=255; im[...,:3]=(246,240,214)
    for x,y,a in((3,4,3),(10,2,2),(9,9,4),(2,11,2),(13,12,2)): im[y:y+a,x:x+a,:3]=(214,206,178); im[y+a-1,x:x+a,:3]=(228,222,196)
    im[...,:3]*=r.uniform(.97,1.03,(16,16,1)); add("moonb",im)
_moon()
# -------------------------------------------------------------------- story check, title, output
def kind(st):
    """which film class a story needs"""
    k=st.get('film')
    if k=='obby': from silent.obby import Obby as F
    elif k=='song': from silent.song import Song as F
    elif k=='stick': from silent.stick import Stick as F
    elif k: import importlib; F=importlib.import_module('silent.'+k).FILM      # any new film: backend/silent/<name>.py with FILM = the class
    else: F=Film
    return F
def check(st):
    if st.get('film'): from silent.obby import check as c; return c(st)
    e=[]; B_=st.get("beats") or []; T_=st.get("title_lines") or []
    if not 1<=len(T_)<=2 or any(len(x)>24 for x in T_): e.append("title_lines: 1 or 2 lines, at most 24 characters each")
    for i,q in enumerate(B_):
        if q.get("action") not in ACTIONS: e.append(f"beat {i+1}: unknown action {q.get('action')}")
        if q.get("action")=="feed" and q.get("item","grass") not in ITEMS: e.append(f"beat {i+1}: item must be one of {', '.join(ITEMS)}")
    a=[q.get("action") for q in B_]
    if not a or a[0]!="feed": e.append("the first beat must be feed: something happens on frame 1")
    for x,y in(("eat_house","notice_house"),("boom","feed_tnt"),("night","pick_up"),("eat_moon","night"),("turn","eat_house")):
        if x in a and (y not in a or a.index(y)>a.index(x)): e.append(f"{x} needs {y} before it")
    d=sum(float(q.get("dur",DUR.get(q.get("action"),1))) for q in B_)
    if not 15<=d<=58: e.append(f"length {d:.0f}s, must be 15-58 s")
    return e
def canvas(lines):
    from PIL import Image,ImageDraw,ImageFont
    o=Image.new("RGB",(1080,1920)); g=ImageDraw.Draw(o); p=os.path.join(os.path.dirname(HERE),"assets","Poppins-Bold.ttf"); F=ImageFont.truetype(p,66); y=PY-36-84*len(lines)
    for i,x in enumerate(lines): g.text((540,y+84*i),x,font=F,fill=(255,255,255),anchor="mt")
    return np.array(o)
def main():
    import argparse
    P=argparse.ArgumentParser(); P.add_argument("story",nargs="?"); P.add_argument("out",nargs="?"); P.add_argument("--fps",type=int,default=60); P.add_argument("--part"); P.add_argument("--stills"); P.add_argument("--check",action="store_true"); P.add_argument("--actions",action="store_true"); a=P.parse_args()
    if a.actions: print("\n".join(f"{k} ({DUR[k]} s): {v}" for k,v in ACTIONS.items())); print("items:",", ".join(ITEMS)); return
    st=json.load(open(a.story)); e=check(st)
    if a.check or e: print("OK" if not e else "\n".join(e)); sys.exit(bool(e))
    from PIL import Image
    F=kind(st)
    f=F(st)
    if a.stills:
        f.setup(W//3,H//3,2); ts=[float(x) for x in a.stills.split(",")] if a.stills!="auto" else list(np.arange(0,f.dur,f.dur/24)); n=8; ch=480 if getattr(f,'full',0) else 360; o=Image.new("RGB",(n*270,(len(ts)+n-1)//n*ch))
        for i,t in enumerate(ts): o.paste(Image.fromarray(f.frame(t)).resize((270,ch),Image.LANCZOS),(i%n*270,i//n*ch))
        o.save(a.out); print(f"{f.dur:.1f}s",[(round(x,1),n_) for x,_,n_ in f.ends.values()]); return
    import time; d=a.out+".parts"; os.makedirs(d,exist_ok=True); N=round(f.dur*a.fps); k=4*a.fps; segs=[(i,min(i+k,N)) for i in range(0,N,k)]
    if a.part:                                                          # worker: renders its share, finished pieces are kept
        i,n=map(int,a.part.split("/")); f.setup(); bg=canvas(st["title_lines"])
        for j,(x,y) in enumerate(segs):
            fn=f"{d}/{j:03d}.mp4"
            if j%n!=i or os.path.exists(fn): continue
            p=subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1080x1920","-r",str(a.fps),"-i","-","-c:v","libx264","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",fn+".tmp.mp4"],stdin=subprocess.PIPE)
            full=getattr(f,'full',0)
            for q in range(x,y):
                if full: p.stdin.write(f.frame(q/a.fps).tobytes())
                else: bg[PY:PY+H]=f.frame(q/a.fps); p.stdin.write(bg.tobytes())
            p.stdin.close(); assert p.wait()==0; os.replace(fn+".tmp.mp4",fn); print("piece",j,flush=True)
        return
    from silent.sound import mix; from silent.overlap import scan
    if not os.path.exists(d+'/000.mp4'): bad=scan(F(st),.05); assert not bad,f'things overlap, fix the story or the action first: {bad}'
    mix(f,d+"/mix.wav"); P_=[subprocess.Popen([sys.executable,__file__,a.story,a.out,"--fps",str(a.fps),"--part",f"{i}/2"]) for i in(0,1)]; assert all([p.wait()==0 for p in P_])
    open(d+"/l.txt","w").write("".join(f"file {j:03d}.mp4\n" for j in range(len(segs)))); subprocess.run(["ffmpeg","-y","-v","error","-f","concat","-i",d+"/l.txt","-i",d+"/mix.wav","-map","0:v","-map","1:a","-c:v","libx264","-crf","19","-preset","fast","-maxrate","20M","-bufsize","40M","-pix_fmt","yuv420p","-af","loudnorm=I=-14.5:TP=-2,aresample=48000,alimiter=limit=0.75:level=false","-c:a","aac","-b:a","256k","-shortest","-movflags","+faststart",a.out],check=True); print("done",a.out)
if __name__=="__main__": main()
