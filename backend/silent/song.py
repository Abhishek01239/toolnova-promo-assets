"""Silent Roblox-style tower run where every platform is a note: the jumps play "In the Hall of the Mountain King" (Edvard Grieg, 1875, public domain), faster and faster, then he dives back to the start."""
import numpy as np
from silent.obby import *
from silent.obby import _tiles
from silent import obby as OB
from engine.anim import Burst,gather,noise1
def _sq():
    from PIL import Image,ImageDraw,ImageFilter
    s=4; im=Image.new("RGB",(64*s,64*s),(236,236,236)); d=ImageDraw.Draw(im)
    for x in(16,48):
        for y in(16,48): r=9.5; d.rounded_rectangle([(x-r+1.5)*s,(y-r+2.2)*s,(x+r+1.5)*s,(y+r+2.2)*s],4*s,fill=(176,176,176)); d.rounded_rectangle([(x-r)*s,(y-r)*s,(x+r)*s,(y+r)*s],4*s,fill=(255,255,255)); d.rounded_rectangle([(x-r+1.6)*s,(y-r+1.6)*s,(x+r-1.2)*s,(y+r-1.2)*s],3*s,fill=(240,240,240))
    X._tiles["m_stud2"]=np.concatenate([np.array(im.resize((64,64),Image.LANCZOS)),np.full((64,64,1),255,np.uint8)],2)
X._atlas=None; X._index.clear(); _sq(); X.get_atlas()
# the tune in B minor: (semitones above the low B, length in eighths)
A1=[(0,1),(2,1),(3,1),(5,1),(7,1),(3,1),(7,2),(6,1),(2,1),(6,2),(5,1),(1,1),(5,2),(0,1),(2,1),(3,1),(5,1),(7,1),(3,1),(7,1),(12,1),(10,1),(7,1),(3,1),(7,1),(10,4)]
B1=[(7,1),(9,1),(11,1),(12,1),(14,1),(11,1),(14,2),(15,1),(11,1),(15,2),(14,1),(11,1),(14,2),(7,1),(9,1),(11,1),(12,1),(14,1),(11,1),(14,2),(15,1),(11,1),(15,2),(14,4)]
#        notes, octave, seconds per eighth, platform colour, wall colour
PH=[(A1,0,.315,(232,234,240),(196,200,210)),(B1,0,.268,(255,66,58),(214,22,20)),(A1,12,.225,(255,150,40),(232,104,14)),(B1,12,.188,(255,222,48),(244,180,10)),(A1,24,.160,(92,226,96),(30,172,64))]
HUE=[(255,64,64),(255,110,40),(255,160,30),(255,214,40),(190,232,50),(84,220,90),(40,214,170),(50,196,255),(70,130,255),(120,96,255),(190,90,255),(255,90,200)]      # one colour for every note
TOP=((70,186,255),(24,126,232)); R0=15.5; HW=27.
class Song(Obby):
    def story(s):
        a=s.a=Mover(-.4,(0,0,0),0.); s.c=Mover(-9,(0,-500,0),0.); S=s.S; t=.34; N_=[]; e8=0
        s.face=[(-9,"happy")]; s.fwd=Track([0.]); s.spread=Track([0.]); s.flip=[]; s.lie=Track([0.]); s.win=1e9; s.letgo=-1e9; s.stars=(1e9,1e9)
        for k,(ph,o,e,c,w) in enumerate(PH):
            for p,l in ph: N_.append(dict(t=t,p=p+o,l=l,e=e,k=k,c=c,x8=e8,rel=p)); t+=l*e; e8+=l
        s.tend=t
        # ---- the way up: a round staircase that changes direction between the colours
        P=[]; ang=PI*.25; sg=1
        for k,(ph,o,e,c,w) in enumerate(PH):
            L=sum(l for _,l in ph); st=[5.0,4.9,4.7,4.3,4.0][k]; n=L-(9 if k<4 else 0); n_=n*st/R0
            for i in np.linspace(0,1,80): P.append((R0*np.cos(ang+sg*n_*i),R0*np.sin(ang+sg*n_*i)))
            ang+=sg*n_
            if k<4: ang+=PI; sg=-sg                                     # straight across the tower, then the other way round
        P=np.array(P); 
        for _ in range(3): q=np.empty((2*len(P)-2,2)); q[0::2]=.75*P[:-1]+.25*P[1:]; q[1::2]=.25*P[:-1]+.75*P[1:]; P=np.r_[P[:1],q,P[-1:]]
        D=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; at=lambda d:V(np.interp(d,D,P[:,0]),np.interp(d,D,P[:,1])); tot=D[-1]; w=np.cumsum([0]+[x["l"]*[5.0,4.9,4.7,4.3,4.0][x["k"]] for x in N_]); w=w/w[-1]*(tot-1.)
        h=0.; base=0.
        for i,x in enumerate(N_):
            q=at(w[i]); q2=at(w[i]+.5); q1=at(max(0,w[i]-.5)); d=q2-q1; x["y"]=2.+.98*x["x8"]+.30*(x["rel"]-5); x["pos"]=V(q[0],x["y"],q[1]); x["yaw"]=float(np.arctan2(d[0],d[1])); x["gap"]=w[i+1]-w[i]
        s.N=N_; s.tn=np.array([x["t"] for x in N_]); s.H=N_[-1]["y"]
        # ---- the last two chords, the dive, the trampoline
        cor=V(18.5,0,18.5); s.pad=V(18.5,1.2,18.5); f1=t+.05; top=s.H+4.; s.topP=V(18.5,top,18.5); s.chords=[t+.02,t+.50]
        first=N_[0]["pos"]
        up=.72; T0=N_[0]["t"]; s.up=up
        a.S=[(T0-up,T0,"jump",V(*s.pad),V(*first),4.6)]; d0=first-s.pad; a.y=np.arctan2(d0[0],d0[2]); a.yaw=Track([a.y])
        for i,x in enumerate(N_[:-1]):
            y=N_[i+1]; l=x["l"]; dt=y["t"]-x["t"]; p,q=x["pos"],y["pos"]; dy=abs(q[1]-p[1])
            if l>=4:                                                   # a long note: run along the long block, then jump
                m=p+(q-p)*.55; m[1]=p[1]; a.go(x["t"],x["t"]+dt*.55,"run",m,turn=False); a.go(x["t"]+dt*.55,y["t"],"jump",q,1.3+dy*.35,turn=False); S(x["t"]+.02,"run2",-16,n=int(dt*.55/.155))
            else: a.go(x["t"],y["t"],"jump" if dt>.24 or q[1]-p[1]>1.7 else "run",q,max((1.3 if x['k']>=3 else 1.05)+.72*dy,14*dt*dt),turn=False)
            a.face(y["t"]-min(.16,dt*.7),y["yaw"],min(.3,dt*1.3))
        x=N_[-1]; e=x["t"]; q=s.topP; m=x["pos"]+V(np.sin(x["yaw"])*2.2,0,np.cos(x["yaw"])*2.2); a.go(e,t-.42,"run",m,turn=False); d=q-m; a.face(t-.55,np.arctan2(d[0],d[2]),.3); a.go(t-.42,t+.02,"jump",q,3.,turn=False); S(e+.02,"run2",-15,n=3)
        a.go(t+.02,t+.50,"jump",q,2.6,turn=False); S(t+.02,"land",-15); S(t+.5,"land",-13); s.face.append((t,"laugh")); s.face.append((t+.62,"shocked")); s.shake+=[(t+.02,.25,.15),(t+.5,.35,.25)]
        s.open=t+.72; S(s.open,"trapdoor",-13); s.quiet.append((t+.95,t+1.12,.0)) if 0 else None; s.fly=(t+1.0,t+1.0+3.05); S(s.fly[0],"wind",-17,dur=3.0); s.face.append((t+1.3,"scared")); s.face.append((t+2.,"happy")); a.S.append((t+.5,s.fly[0],"idle",q,q,0.)); a.S.append((s.fly[0],s.fly[1],"fall",q,V(*s.pad),0.)); b=s.fly[1]; s.hit=b; S(b,"spring",-15); S(b,"thud",-13); s.shake.append((b,.25,.2)); s.dust(b,tuple(s.pad+V(0,.3,0)),24,(.6,1,.7),(3,9),(.15,.4))
        a.face(b-.3,np.arctan2(d0[0],d0[2]),.3); a.S.append((b,b+up,"jump",V(*s.pad),V(*first),4.6)); s.dur=round(b+up-T0,3); s.reset=1e9
        for x in N_: p=x["pos"]; s.dust(x["t"],tuple(p+V(0,.25,0)),9,tuple(np.clip(np.array(x["c"])/255*1.15,0,1)),(1.5,4.5),(.1,.24))
        for i,x in enumerate(N_): S(x["t"],"step2",-19,f=1.1+.04*(x["rel"]))
        s.flip=[(x["t"]+.05,N_[i+1]["t"]-.02) for i,x in enumerate(N_) if x["l"]==2 and x["k"]==2 and i%2==0][:2]
        s.plat()
    def prep2(s): pass
    def plat(s):
        """all note blocks as one vertex array, so each can dip and glow on its own"""
        L=K.LOG; K.LOG=None; V_=[];I=[];B=[]
        def stud(w,d,col,top):
            o=[]; nx,nz=max(1,int(w)),max(1,int(d))
            for i in range(nx):
                for j in range(nz): q=c15(box((.58,.2,.58),"m_white",matrix=Tr((i-(nx-1)/2)*w/nx,top+.1,(j-(nz-1)/2)*d/nz))); o.append(q[q[:,7]>-.5])
            o=np.concatenate(o); o[:,12:15]=lin(col); return o
        for i,x in enumerate(s.N):
            long=x["l"]>=4; d=min(.70*x["gap"],3.7) if not long else x["gap"]*.62; w=4.4; m=Tr(*(x["pos"]-V(0,.2,0)))@rot_y(x["yaw"]); off=0. if not long else d/2-1.6; b=c15(box((w,1.,d),"m_white",matrix=Tr(0,-.5,off))); b[:,12:15]=lin(x["c"]); q=stud(w,d,x["c"],0.); q[:,2]+=off; q=np.concatenate([b,q]); q[:,:3]=q[:,:3]@m[:3,:3].T+m[:3,3]; q[:,6:9]=q[:,6:9]@m[:3,:3].T; V_.append(q); I.append(np.full(len(q),i)); B.append((m@Tr(0,-.4,off),V(w,1.2,d),V(0,0,0)))
        s.hue=np.array([lin(HUE[x['p']%12]) for x in s.N]); s.own=np.array([lin(x['c']) for x in s.N]); s.white=np.array([x['k']==0 for x in s.N]); s.PV=np.concatenate(V_); s.PI=np.concatenate(I); s.PB=B; K.LOG=L
    def dip(s,t):
        u=t-s.tn; u=np.where(u>=0,u,-9.); g=np.where(u>=0,np.exp(-u*4.5),0.); return .38*np.where(u>=0,np.exp(-u*7)*np.sin(np.clip(u*16,0,PI)),0.),g
    def moving(s,t):
        y,g=s.dip(t); k=np.searchsorted(s.tn,t); near=np.abs(np.arange(len(s.tn))-k)<(44 if t<s.tend else 999); q=s.PV[near[s.PI]].copy(); i=s.PI[near[s.PI]]; q[:,1]-=y[i]; on=(t>=s.tn); w=np.where(s.white,on*1.-np.clip((t-s.hit)/.26,0,1)*on,np.clip(1.25*g,0,1)*on); c=s.own*(1-w)[:,None]+s.hue*w[:,None]; c=c*(1+1.1*g)[:,None]+.10*g[:,None]; q[:,12:15]=c[i]; 
        if K.LOG is not None: [K.LOG.append((Tr(0,-y[j],0)@m,z,o)) for j,(m,z,o) in enumerate(s.PB) if near[j]]
        o=[q]; f=float(np.clip((t-s.open)*8,0,1))*PI/2*.97; p=s.topP
        for k_ in(1,-1): o.append(slab(-k_*1.6,0,0,3.18,6.4,.8,(255,206,60),m=Tr(p[0]+k_*3.2,p[1],p[2])@rot_z(k_*f)))
        b=sum(np.exp(-(t-q_)*6)*np.cos((t-q_)*24) for q_ in(s.hit,s.hit-s.dur) if t>=q_); o.append(slab(s.pad[0],s.pad[1]+.0-.25*abs(b),s.pad[2],7,7,.35,(60,255,130),False,glow=.5)); return o
    def solid(s):
        o=[]; p=s.pad; o.append(slab(0,0,0,2*HW,2*HW,1.5,(214,216,224))); o.append(slab(p[0],.8,p[2],8.4,8.4,.8,(70,78,104),False)); return o
    def scenery(s):
        """the inside of the tower: four studded walls that change colour with the music"""
        o=[]; h0=0.; Ys=[0.]; 
        for k in range(5): Ys.append(max(x["y"] for x in s.N if x["k"]==k)+1.5 if k<4 else s.H-1.)
        Ys.append(s.H+46); s.Ys=Ys; cols=[p[4] for p in PH]+[TOP[1]]; st=tl("m_stud2")
        for k in range(6):
            y0,y1=Ys[k],Ys[k+1]; ny=max(1,int(round((y1-y0)/4))); nx=int(2*HW/4); gy=np.linspace(y0,y1,ny+1); gx=np.linspace(-HW,HW,nx+1); w=HW+.0-.5*(k%2)
            for n,f in(((0,0,1),lambda a,y:(a,y,-w)),((0,0,-1),lambda a,y:(-a,y,w)),((1,0,0),lambda a,y:(-w,y,-a)),((-1,0,0),lambda a,y:(w,y,a))):
                q=[]
                for i in range(nx):
                    for j in range(ny):
                        for a,b in((0,0),(1,0),(1,1),(0,0),(1,1),(0,1)): q.append([*f(gx[i+a],gy[j+b]),a*.98+.01,(1-b)*.98+.01,st,*n,1,1,0,1,1,1])
                q=np.array(q,np.float32); q[:,12:15]=lin(cols[k]); o.append(q)
            if k: [o.append(slab(*a,cols[k] if k%2 else cols[k-1],False)) for a in((0,y0+.5,-HW+.5,2*HW,1.4,1.),(0,y0+.5,HW-.5,2*HW,1.4,1.),(-HW+.5,y0+.5,0,1.4,2*HW-2.8,1.),(HW-.5,y0+.5,0,1.4,2*HW-2.8,1.))]
        return o
    def heading(s,t):
        g=np.linspace(-.55,.55,15); k=np.exp(-(g/.42)**2); k/=k.sum(); d=sum((s.a.pos(min(t+q,s.tend-.5)+.05)-s.a.pos(min(t+q,s.tend-.5)-.05))*w for q,w in zip(g,k)); d[1]=0; return d/max(np.linalg.norm(d),1e-6)
    def zoom(s,t):
        """like the game camera: it comes closer when a block would stand between it and him"""
        if not hasattr(s,"_z"):
            s._z=(np.array([0.,s.dur]),np.ones(2)); g=np.arange(0,s.tend,.04); B=obb(s.PB); C=np.array([b[0] for b in B]); q=[]
            for u in g:
                k=np.searchsorted(s.tn,u); best=.58
                for z in(1.,.9,.8,.72,.65,.58):
                    s._z=(np.array([0.,s.dur]),np.full(2,z)); E,_=s.view(u); p=s.a.pos(u)+V(0,3.2,0); L_=E+(p-E)*np.linspace(-.06,.86,22)[:,None]; ok=True
                    for i in np.nonzero(np.linalg.norm(C-(E+p)/2,axis=1)<15)[0]:
                        if abs(i-k)<5: continue
                        c,A_,h=B[i]; d=np.abs((L_-c)@A_.T)-h; 
                        if np.linalg.norm(np.maximum(d,0),axis=1).min()<1.5: ok=False; break
                    if ok: best=z; break
                q.append(best)
            q=np.array(q); n=14; q=np.array([q[max(0,i-n):i+n+1].min() for i in range(len(q))]); k=np.exp(-(np.arange(-16,17)/8.)**2); q=np.convolve(np.pad(q,16,mode="edge"),k/k.sum(),"valid"); s._z=(g,q)
        return float(np.interp(t,*s._z)) if t<s.tend else float(s._z[1][-1])
    def view(s,t):
        """high camera behind him; on the dive it falls with him and looks straight down the tower"""
        cyl=lambda p,y,r,h:p+V(-np.sin(y)*r,h,-np.cos(y)*r); mix=lambda a,b,u:a+((b-a+PI)%(2*PI)-PI)*u
        t0=min(t,s.tend+.0); g=np.linspace(-.32,.32,9); k=np.exp(-(g/.2)**2); k/=k.sum(); an=sum(s.a.pos(min(t0+q,s.tend+.02))*w for q,w in zip(g,k)); gg=np.linspace(-.7,.7,15); k=np.exp(-(gg/.5)**2); k/=k.sum(); an[1]=sum(s.a.pos(min(t0+q,s.tend+.02))[1]*w for q,w in zip(gg,k)); f=s.heading(t0); z=s.zoom(t0); E=an-f*10.6*z+V(0,1.9+9.5*z,0)+np.cross(f,(0,1,0))*1.6; L_=an+f*3.6+V(0,1.9,0)
        if t>s.tend-.3:
            u=ss((t-s.tend+.3)/1.25); y=mix(float(np.arctan2(f[0],f[2])),-PI*.75,u); p=an*(1-u)+s.a.pos(min(t,s.hit))*u; E=cyl(p,y,10.6-.6*u,11.4-1.5*u); L_=p+V(np.sin(y),0,np.cos(y))*(3.6-1.6*u)+V(0,1.9,0)
        if t>s.open:
            u=ss((t-s.open)/.45); p=s.a.pos(min(t,s.hit)); lag=V(4.3,12.5+3.*np.sin(PI*np.clip((t-s.fly[0])/3.05,0,1)),4.3); E2=p+lag; L2=p+V(-2.4,-1.,-2.4); E,L_=E*(1-u)+E2*u,L_*(1-u)+L2*u
        if t>s.hit-.25:
            u=ss((t-s.hit+.25)/(s.dur-s.hit+.25)); E2,L2=s.view(t-s.dur) if t-s.dur>-1.2 and not getattr(s,"_v",0) else (E,L_); E,L_=E*(1-u)+E2*u,L_*(1-u)+L2*u
        return E,L_
    def setup(s,W_=W,H_=H,samples=4):
        im=X.get_atlas(); n=X.GRID; T=im.reshape(n,64,n,64,4).transpose(0,2,1,3,4).reshape(-1,64,64,4)[:len(X._tiles)]; r=s.r=R.Renderer(W_,H_,samples=samples,shadow=4096 if W_>600 else 2048,tiles=T.copy()); s.mesh=r.mesh(np.concatenate(s.solid()+s.scenery())); s.none=r.mesh(slab(0,-90,0,1,1,1,(0,0,0),False))
    def frame(s,t):
        if s.r is None: s.setup()
        t=min(t,s.dur-.0005); E,L_=s.view(t); sh=np.zeros(3)
        for a,d,q in s.shake:
            if a<=t<a+d: sh+=V(noise1(t*24,1),noise1(t*24,2),noise1(t*24,3))*q*(1-(t-a)/d)**1.3
        E=E+sh; L_=L_+sh*.5; d=[s.man(t)]+s.moving(t); o=[]; p=s.a.pos(t); r_=np.random.default_rng(3)
        if s.fly[0]+.2<t<s.fly[1]:
            for i in range(46): a=r_.uniform(0,6.28); q=r_.uniform(2.5,8); y=(r_.uniform(0,30)+t*26)%30-16; o.append((p[0]+np.cos(a)*q,p[1]+y,p[2]+np.sin(a)*q,.07,1.1,1.1,1.1,.55))
        pa=np.array(o,np.float32).reshape(-1,8); g=gather(s.b,t,False)
        if g is not None: g=g.copy(); g[:,4:7]=np.clip(g[:,4:7],0,1)**2.0*1.4; pa=np.concatenate([pa,g])
        pa=pa[np.linalg.norm(pa[:,:3]-E,axis=1)>1.5]; pr=dict(R.PRESETS["day"],sun=(.34,.88,.33),sunc=(.98,.95,.88),amb=(.62,.64,.70),zen=R.S(40,120,240),mid=R.S(104,178,255),hor=R.S(206,234,255),bloom=.06,shaft=.0,cloud=(1.04,)*3,fog=(260,1200)); f0=np.round(p/8)*8
        return s.r.draw(dict(mesh=s.mesh,shade=s.none,shade_key=1,preset=pr,focus=tuple(f0),radius=34,soft=1.,sat=1.16,con=.20),dict(eye=tuple(E),target=tuple(L_),fov=72,roll=sh[0]*.05),t,np.concatenate(d),pa)
    def groups(s,t):
        def rec(f): K.LOG=[]; f(); o=obb(K.LOG); K.LOG=None; return o
        if s.static_obb is None: s.static_obb=rec(s.solid)
        M_=rec(lambda:s.man(t)); [q[2].__isub__(.045) for q in M_]; return dict(man_world=(M_,[q for q in s.static_obb+rec(lambda:s.moving(t)) if np.linalg.norm(q[0]-M_[0][0])<14 or q[2].max()>12]))
    # ------------------------------------------------------------ the music
    def music(s):
        o=A.Score(s.dur); M=S_.mallet; B0=47                              # low B
        for i,x in enumerate(s.N):
            m=B0+x["p"]; t=x["t"]; k=x["k"]; g=.62; o.add(t,M(m+12,.5+.25*x["l"]),g,.12*(-1)**i); o.add(t,M(m,.5),.40)
            o.add(t,pluck(m+12,.35+.2*x["l"]),.42,-.2)
            if k>=2: o.add(t,S_.brass(m,min(.5,x["l"]*x["e"]+.05)),.10+.03*k)
            if k>=3: o.add(t,S_.box_(m+24,.5),.10)
        t=s.N[0]["t"]
        for k,(ph,oc,e,c,w) in enumerate(PH):
            n=sum(l for _,l in ph); rt=(35,42) if ph is A1 else (42,37)
            for j in range(0,n,1):
                q=t+j*e; b=j//2
                if j%2==0:
                    r=rt[b%2]; o.add(q,S_.sub(r,e*1.5),.30+.03*k); 
                    if k>=1 or b%2==0: o.add(q,A.drum_kick(j,1.1),.26+.05*k)
                else:
                    ch=(59,62,66) if ph is A1 else (54,58,61); ch=(54,58,61) if ph is A1 and j//8%4==1 and j%8<4 else (55,60,64) if ph is A1 and j//8%4==1 else ch; [o.add(q,pluck(x,.16),.12+.02*k) for x in ch]; k>=1 and o.add(q,A.drum_hat(j),.30)
                    if k>=3: [o.add(q,S_.brass(x,e*.8),.055) for x in ch]
                if k>=2 and j%4==2: o.add(q,A.drum_snare(j),.26+.04*k)
                if k>=3: o.add(q+e/2,A.drum_hat(j+50),.26)
            if k: o.add(t,cym(1.8),.20+.03*k)
            t+=n*e
        for q,g in zip(s.chords,(1.,1.25)): [o.add(q,S_.brass(m,.9),.20*g) for m in(35,47,54,59,62,66,71)]; o.add(q,A.drum_kick(3,1.4),.8*g); o.add(q,cym(2.2),.42*g); o.add(q,A.drum_tom(60),.7*g)
        q=s.fly[0]+.1; sc=[0,2,3,5,7,8,10]; n=30                         # the whole scale runs down while he falls
        for i in range(n): j=n-1-i; m=47+12*(j//7)+sc[j%7]; u=i/n; o.add(q+2.85*u,M(m,.5),.24,.5*np.sin(i)); o.add(q+2.85*u,pluck(m-12,.3),.14)
        o.add(s.hit,A.drum_kick(5,1.3),.7); o.add(s.hit,cym(1.),.2); return A.reverb(o.buf,1.3,.13)[:int(s.dur*SR)]
def pluck(m,d): f=A.hz(m); t=tt(d); x=sum(np.sin(PI2*f*k*t)*np.exp(-t*(6+2.6*k))/k for k in range(1,9)); return x*np.clip(t*700,0,1)*np.clip((d-t)*30,0,1)
def cym(d): t=tt(d); return hp(N(4,len(t)),4200)*np.exp(-t*3.2)*.8
def wind(s,dur=3.,**k): t=tt(dur); u=t/dur; x=N(s,len(t)); return (bp(x,300,900)*(1-u)+bp(x,700,2600)*u*1.2)*np.clip(t*3,0,1)*np.clip((1-u)*10,0,1)
SND["wind"]=wind
