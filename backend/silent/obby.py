"""Silent Roblox-style obby chase (third person, one take): the golden trophy grows legs and runs. Own plastic look, own characters, no game assets, no voice."""
import os,numpy as np
from plastic import core as K,textures as X,nature as Nt
from plastic.core import rbox,box,translate as Tr,rot_x,rot_y,rot_z,scale
from footage import render as R
from engine.anim import Burst,gather,noise1
from silent.film import Track,ss,V,W,H
from silent import sound as S_
from silent.sound import tt,put,phase,N,lp,hp,bp,SR,PI2,A
PI=np.pi; G4=X.GRID
RAIN=[(236,58,64),(255,138,36),(255,210,46),(92,206,82),(46,176,240),(92,104,236),(190,92,232)]
lin=lambda c:tuple((np.array(c)/255.)**2.2)
def _tiles():
    from PIL import Image,ImageDraw,ImageFont
    s=4; im=Image.new("RGB",(64*s,64*s),(238,238,238)); d=ImageDraw.Draw(im)
    for x in(16,48):
        for y in(16,48): r=9.5; d.ellipse([(x-r+1.2)*s,(y-r+1.8)*s,(x+r+1.2)*s,(y+r+1.8)*s],fill=(205,205,205)); d.ellipse([(x-r)*s,(y-r)*s,(x+r)*s,(y+r)*s],fill=(252,252,252))
    X._add("m_stud",np.array(im.resize((64,64),Image.LANCZOS)))
    F=ImageFont.truetype(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"assets","Poppins-Bold.ttf"),54*s); im=Image.new("RGB",(256*s,64*s),(250,250,250)); d=ImageDraw.Draw(im); d.text((128*s,31*s),"FINISH",font=F,fill=(24,26,34),anchor="mm"); im=np.array(im.resize((256,64),Image.LANCZOS))
    for i in range(4): X._add(f"m_fin{i}",im[:,i*64:i*64+64])
    im=np.zeros((64,64,3),np.uint8)+250; im[:32,:32]=24; im[32:,32:]=24; X._add("m_check",im); X._add("m_white",np.full((64,64,3),250,np.uint8))
_tiles(); LOOK=K.ensure_look(dict(skin="light",shirt=("lightning","teal","yellow"),pants=("navy","white"),hair=("messy","dark_brown"),accessory=None)); X.get_atlas()
def c15(v):
    """vertices of the plastic parts -> vertices of the footage renderer (one texture layer per tile)"""
    v=np.asarray(v,np.float32); o=np.zeros((len(v),15),np.float32); u=v[:,3]*G4; w=v[:,4]*G4; gx=np.clip(np.floor(u.reshape(-1,3).mean(1)),0,G4-1).repeat(3); gy=np.clip(np.floor(w.reshape(-1,3).mean(1)),0,G4-1).repeat(3)
    o[:,:3]=v[:,:3]; o[:,3]=np.clip(u-gx,.01,.99); o[:,4]=np.clip(w-gy,.01,.99); o[:,5]=gy*G4+gx; o[:,6:9]=v[:,5:8]; o[:,9]=1; o[:,10]=1; o[:,11]=np.where(v[:,11]>.5,2.,0.); o[:,12:15]=1+v[:,11:12]*.6*(v[:,11:12]<=.5); return o
def tl(n): return X._index[n]
def slab(x,top,z,w,d,h,col,studs=True,m=None,glow=0.):
    """a plastic platform; the studs are always 1 stud wide, whatever its size"""
    K._log((w,h,d),(np.eye(4) if m is None else m)@Tr(x,top-h/2,z),(0,0,0)); q=c15(box((w,h,d),"m_white",matrix=Tr(x,top-h/2,z))) if K.LOG is None else None
    if q is None: L=K.LOG; K.LOG=None; q=c15(box((w,h,d),"m_white",matrix=Tr(x,top-h/2,z))); K.LOG=L
    if studs:
        q=q[q[:,7]<.5]; nx,nz=max(1,round(w/2)),max(1,round(d/2)); gx=np.linspace(x-w/2,x+w/2,nx+1); gz=np.linspace(z-d/2,z+d/2,nz+1); o=[]
        for i in range(nx):
            for j in range(nz):
                for a,b in((0,0),(0,1),(1,1),(0,0),(1,1),(1,0)): o.append([gx[i+a],top,gz[j+b],a*.98+.01,b*.98+.01,tl("m_stud"),0,1,0,1,1,0,1,1,1])
        q=np.concatenate([q,np.array(o,np.float32)])
    q[:,12:15]=lin(col)
    if glow: q[:,11]=2.; q[:,12:15]*=glow
    if m is not None: q[:,:3]=q[:,:3]@m[:3,:3].T+m[:3,3]; q[:,6:9]=q[:,6:9]@m[:3,:3].T
    return q
def obb(L):
    o=[]
    for m,s,of in L: c=(m@np.r_[of,1.])[:3]; A_=m[:3,:3].T.copy(); n=np.linalg.norm(A_,axis=1); o.append((c,A_/n[:,None],s/2*n))
    return o
class Mover:
    """a runner: a list of moves, each from the place where the last one ended"""
    def __init__(s,t,p,yaw): s.S=[(t-9,t,"idle",V(*p),V(*p),0.)]; s.yaw=Track([yaw]); s.y=yaw
    def go(s,t0,t1,kind,p,h=0.,turn=True,snap=False):
        p0=V(*p) if snap else s.S[-1][4]; p=V(*p)
        if s.S[-1][1]<t0-1e-6: s.S.append((s.S[-1][1],t0,"idle",s.S[-1][4],s.S[-1][4],0.))
        s.S.append((t0,t1,kind,p0,p,h)); d=p-p0
        if turn and np.hypot(d[0],d[2])>.3: a=np.arctan2(d[0],d[2]); s.face(t0-.08,a,.2)
        return s
    def face(s,t,a,d=.25): a=s.y+(a-s.y+PI)%(2*PI)-PI; s.y=a; s.yaw.add(t,[a],d)
    def seg(s,t): 
        for q in reversed(s.S):
            if t>=q[0]: return q
        return s.S[0]
    def pos(s,t):
        a,b,k,p,q,h=s.seg(t); u=np.clip((t-a)/max(b-a,1e-6),0,1); u=ss(u) if k=="ease" else .42*u+.58*u*u if k=="fall" else u*u if k=="drop" else u; return p+(q-p)*u+V(0,4*h*u*(1-u),0)
    def w(s,t,k,r=.07): return float(np.mean([s.seg(t+d)[2] in k for d in np.linspace(-r,r,5)]))
    def prep(s,d): g=np.arange(0,d+1,.02); P=np.array([s.pos(t) for t in g]); s._g,s._d=g,np.r_[0,np.cumsum(np.hypot(*np.diff(P[:,[0,2]],axis=0).T))]
    def dist(s,t): return float(np.interp(t,s._g,s._d))
Y=20.; PED=V(0,Y+2,-8.)
class Obby:
    def __init__(s,st):
        s.st=st; s.sfx=[]; s.b=[]; s.quiet=[]; s.shake=[]; s.r=None; s.SOUNDS=SND; s.story(); s.a.prep(s.dur); s.c.prep(s.dur); s.ends={0:(0,s.dur,"obby")}; s.static_obb=None
    def S(s,t,name,db=-8,**k): s.sfx.append((float(t),name,db,k))
    def dust(s,t,p,n=10,c=(1,1,1),sp=(1,4),sz=(.12,.3)): s.b.append(Burst(t,tuple(p),n,speed=sp,life=(.3,.7),size=sz,colors=[(*c,1)],gravity=-4,drag=2,up_bias=.4,seed=int(t*100),fade=True))
    def story(s):
        a=s.a=Mover(-.25,(0,Y,8.5),PI); c=s.c=Mover(-.25,tuple(PED),0.); S=s.S
        s.eye=Track([0.]); s.leg=Track([0.]); s.mad=Track([0.]); s.look=Track((0.,0.)); s.mouth=Track([0.]); s.face=[(-9,"happy")]; s.fwd=Track([0.]); s.spread=Track([0.]); s.flip=[]; s.lie=Track([0.]); s.hold=Track([0.]); s.arm=Track([0.]); s.sq=[]
        # ---- 1 the win that isn't
        a.go(-.25,.42,"jump",(0,Y,-2.2),4.); S(.42,"land",-7); s.dust(.42,(0,Y+.2,-2.2)); a.go(.44,.62,"run",(0,Y,-4.0)); S(.0,"sparkle",-10); S(.45,"run2",-14,n=1); s.fwd.add(.55,[1.1],.3); s.b.append(Burst(-.3,(0,Y+12,-9),90,speed=(1,6),life=(2.,3.4),size=(.14,.24),colors=[(1,.25,.3,1),(1,.85,.2,1),(.25,.7,1,1),(.4,.95,.4,1),(1,.5,.9,1)],gravity=-3.5,drag=1.,spread=(1.6,.6,1),seed=3,fade=False))
        s.eye.add(1.22,[1.3],.10); s.eye.add(1.33,[1.],.12); S(1.22,"pop2",-4); S(1.24,"boing2",-12); s.face.append((1.32,"shocked")); s.fwd.add(1.35,[0.],.2); s.look.add(1.3,(0,.5),.1); s.sq.append((1.22,.18)); s.quiet.append((1.2,2.12,0.)); s.mouth.add(1.55,[.5],.1)
        s.leg.add(1.78,[1.],.16); s.arm.add(1.8,[1.],.16); S(1.78,"pop2",-5); S(1.9,"pop2",-7); s.sq.append((1.94,-.15)); s.look.add(1.95,(.7,.2),.12); s.mouth.add(2.0,[1.],.1)
        # ---- 2 the bridge
        c.go(2.12,2.48,"jump",(0,Y,-12.2),2.4); S(2.12,"jump2",-13,f=1.5); c.go(2.5,3.9,"run",(1.9,Y,-36.6)); S(2.5,"scurry",-9,dur=2.0); c.go(3.9,4.12,"jump",(1.9,Y+.5,-39.),2.); S(4.12,"click",-3); S(4.14,"crumble",-4); c.go(4.16,4.5,"run",(0,Y,-45.))
        a.go(2.45,2.72,"jump",(0,Y,-4.0),1.1); S(2.45,"jump2",-17); s.face.append((2.72,"angry")); a.go(2.74,3.04,"run",(4.9,Y,-4.6)); a.go(3.04,3.27,"run",(3.9,Y,-10.9)); a.go(3.27,3.48,"run",(.3,Y,-13.)); a.go(3.48,4.36,"run",(-.6,Y,-27.6)); S(2.74,"run2",-9,n=8); a.go(4.36,5.0,"jump",(-.6,Y,-39.4),4.2); S(4.36,"jump2",-12); S(5.0,"land",-8); s.dust(5.,(-.6,Y+.1,-39.4)); a.go(5.0,5.4,"run",(0,Y,-46.)); S(5.05,"run2",-9,n=5)
        s.tile=[]                                                      # (centre z, colour, fall time)
        for i in range(8): z=-15.-4*i; s.tile.append((z,RAIN[i%7],[3.98,4.22,4.44,4.62,4.14,4.17,5.4,5.62][i])); S(s.tile[-1][2],"tick2",-15,f=1+.06*i)
        # ---- 3 the spinning bar
        c.go(4.5,5.35,"run",(6.3,Y,-58.)); c.go(5.35,6.0,"jump",(6.3,Y,-66.4),4.8); S(5.35,"jump2",-15,f=1.5); c.go(6.0,6.1,"run",(6.,Y,-67.2)); S(5.75,"scurry",-10,dur=1.5)
        a.go(5.4,5.98,"run",(6.4,Y,-53.2)); a.go(5.98,6.62,"jump",(6.4,Y,-62.6),4.6); S(5.98,"jump2",-12); S(6.28,"whoosh",-5); S(6.62,"land",-8); a.go(6.62,7.06,"run",(1.2,Y,-66.9)); S(6.66,"run2",-9,n=5); s.bar=lambda t:.14-1.8*(t-6.3)
        # ---- 4 the rainbow stairs and the ball
        t=6.1
        for i in range(8): c.go(t,t+.2,"jump",(max(0.,5.4-1.6*i),Y+1.5*(i+1),-71.-4*i),1.3); S(t,"step2",-13,f=1.4+.08*i); t+=.2
        c.go(t,t+.25,"run",(5.6,Y+12,-103.5)); t+=.25                         # 8.0 at the top, behind the ball? no: beside it
        s.ball=Mover(-1,(0,Y+12,-107.5),0.); s.mad.add(8.1,[1.],.2); s.mouth.add(8.1,[.4],.1)
        c.go(8.0,8.35,"run",(5.6,Y+12,-111.6)); c.go(8.35,8.58,"run",(1.2,Y+12,-112.9)); c.face(8.56,-.25,.1); c.go(8.66,8.76,"run",(1.0,Y+12,-112.2),turn=False); S(8.72,"kick",-3)
        q=7.08
        for i in range(5): a.go(q,q+.27,"jump",(1.2,Y+1.5*(i+1),-71.-4*i),1.7 if i else 2.4); S(q,"step2",-9,f=.9+.07*i); q+=.27+.02
        b=s.ball; b.go(8.74,9.0,"run",(0,Y+12,-101.5)); z0=-101.5; y0=Y+12; tb=9.0
        for i,(zz,yy) in enumerate([(-91,9),(-79,4.5),(-64,0),(-44,0)]): b.go(tb,tb+.36,"jump",(0,Y+yy,zz),1.6); S(tb+.36,"thud",-3); s.shake.append((tb+.36,.25,.12)); tb+=.36
        b.go(tb,tb+1.1,"drop",(0,Y-60,-28)); s.face.append((8.9,"scared")); s.quiet.append((8.62,8.8,.25))
        a.go(8.86,9.2,"jump",(6.1,Y+7.5,-87.),2.6); a.face(8.9,PI,.1); S(8.86,"jump2",-11); S(9.25,"whoosh",-4); s.face.append((9.7,"angry")); q=9.78
        for i in range(5,8): a.go(q,q+.24,"jump",(4.-1.2*(i-5),Y+1.5*(i+1),-71.-4*i),1.7); S(q,"step2",-9,f=.95+.07*i); q+=.25
        a.go(q,q+.72,"run",(0,Y+12,-112.9)); S(q,"run2",-9,n=6); q+=.72                          # 11.25
        # ---- 5 the bounce pad
        c.go(9.2,9.5,"jump",(0,Y+12.5,-118.),1.6); S(9.5,"spring",-10); c.go(9.5,11.2,"jump",(0,Y+18,-150.),13.); S(11.2,"land",-13); s.mad.add(9.4,[0.],.2); s.mouth.add(9.4,[1.],.1)
        a.go(q,q+.27,"jump",(0,Y+12.5,-118.),1.7); q+=.27; S(q,"spring",-6); s.pad=[9.5,q]; a.go(q,q+1.7,"jump",(0,Y+18,-149.5),14.); s.flip.append((q+.35,q+1.25)); s.face.append((q+.1,"happy")); S(q+.85,"ring",-5); s.ringt=q+.85; S(q+1.7,"land",-6); s.dust(q+1.7,(0,Y+18.1,-149.5),14); s.shake.append((q+1.7,.2,.06)); e=q+1.7         # 13.1
        s.ring=a.pos(q+.85)+V(0,2.6,0); s.b.append(Burst(q+.85,tuple(s.ring),40,speed=(3,9),life=(.4,.9),size=(.12,.3),colors=[(1,.9,.35,1),(1,1,.8,1)],gravity=-3,drag=1.5,seed=8,fade=True))
        # ---- 6 cornered
        c.go(11.3,12.1,"run",(0,Y+18,-161.6)); S(11.3,"scurry",-13,dur=.9); s.sq.append((12.1,.2)); c.face(12.7,0.,.25); s.look.add(12.9,(0,.3),.1); s.mouth.add(12.9,[.7],.2); s.trem=(13.0,14.5); S(13.1,"rattle",-13,dur=1.4)
        s.face.append((e+.1,"smirk")); a.go(e+.15,e+1.25,"ease",(0,Y+18,-157.2)); s.fwd.add(e+.1,[.95],.5); s.spread.add(e+.1,[.40],.4); s.arm.add(e+1.26,[0.],.1); [S(e+.25+.34*k,"sneak",-12,f=1+.12*k) for k in range(3)]; g=s.grab=e+1.38     # 14.5
        s.spread.add(g+.42,[.34],.1); s.spread.add(g+.62,[.05],.2); s.hold.add(g,[1.],.30); s.leg.add(g,[0.],.15); S(g,"pop2",-6); s.fwd.add(g+.28,[1.93],.28); s.face.append((g+.2,"laugh")); s.win=g+.55; c.face(g+.4,PI,.01); s.mouth.add(g+.6,[0.],.2); s.look.add(g+.6,(0,-.5),.2)
        for k,(x,y,z,cc) in enumerate([(-11,15,-172,(1,.35,.4)),(10,18,-170,(.35,.75,1)),(-4,21,-176,(1,.85,.3)),(13,11,-150,(.5,1,.5)),(-13,19,-152,(1,.5,.95))]): t=s.win+.05+.27*k; S(t,"firework",-7,f=1+.1*k); s.b.append(Burst(t,(x,Y+18+y,z),70,speed=(6,11),life=(.7,1.2),size=(.25,.5),colors=[(*[min(1,v*1.0) for v in cc],1),(1,1,.9,1)],gravity=-4,drag=1.6,seed=20+k,fade=True))
        # ---- 7 the remote control
        m=s.win+1.55; s.mad.add(m-.35,[1.],.15); s.mouth.add(m-.35,[.35],.15); s.look.add(m-.35,(.8,-.2),.1); s.rem=(m-.3,m+.6); s.arm.add(m-.34,[1.],.12); S(m-.3,"pop2",-9); S(m,"click",-1); s.trap=m+.06; S(m+.07,"trapdoor",-3); s.quiet.append((m-.02,m+2.55,0.)); s.face.append((m+.15,"worried"))
        s.hold.add(m+.08,[0.],.01); s.letgo=m+.08; c.go(m+.08,m+.5,"jump",(-5.2,Y+18,-158.4),2.6,turn=False); c.S[-1]=(m+.08,m+.5,"jump",V(0,Y+18+5.55,-157.2),V(-5.2,Y+18,-158.4),2.2); s.leg.add(m+.1,[1.],.15); c.face(m+.75,1.3,.25); s.fwd.add(m+.12,[0.],.2); s.face.append((m+.42,"scared"))
        f0=m+.72; a.go(f0,f0+1.25,"drop",(0,Y-75,-157.2)); S(f0,"fallwhistle",-15); s.fly=(f0,f0+1.25); s.white=(f0+.95,f0+1.35); n=s.reset=f0+1.27
        # ---- 8 back at the start
        a.go(n,n+.62,"drop",(0,Y,44.),snap=True); a.S[-1]=(n,n+.62,"drop",V(0,Y+46,44.),V(0,Y,44.),0.); a.yaw.K.append((n-.01,np.array([a.y+PI]),.001)); a.y+=PI; h=s.bonk=n+.62; S(h,"bonk",0); S(h+.02,"ouch",-7); s.shake.append((h,.35,.3)); s.dust(h,(0,Y+.3,44.),30,(1,1,1),(3,9),(.2,.6)); s.face+=[(n,"scared"),(h,"dead"),(h+1.35,"angry")]; s.lie.add(n+.1,[1.],.001); s.lie.add(h+.95,[0.],.3); S(h+.95,"cloth",-10); s.stars=(h+.1,h+1.)
        c.go(h+.15,h+.6,"run",(0,Y,-12.),snap=True); c.S[-1]=(h+.15,h+.6,"run",V(6,Y,-16.),V(0,Y,-12.),0.); c.go(h+.62,h+.95,"jump",tuple(PED),2.6,turn=False); c.face(h+.9,0.,.2); S(h+.95,"ting",-12); s.leg.add(h+1.5,[0.],.15); s.arm.add(h+1.5,[0.],.15); s.eye.add(h+1.62,[0.],.1); s.mouth.add(h+1.5,[0.],.1); s.mad.add(h+1.5,[0.],.1); s.look.add(h+1.4,(0,0),.1); s.wave=(h+.95,h+1.45)
        g=h+1.62; s.face.append((g+.3,"happy")); a.go(g,g+.36,"run",(0,Y,38.6)); S(g,"run2",-8,n=3)
        for z0,t1,z1 in((29.6,.62,27.4),(19.4,.55,17.6),(9.4,.55,8.5)): a.go(a.S[-1][1],a.S[-1][1]+t1,"jump",(0,Y,z0),3.6); S(a.S[-1][0],"jump2",-14); S(a.S[-1][1],"land",-12); a.go(a.S[-1][1],a.S[-1][1]+(.12 if z1>10 else .05),"run",(0,Y,z1))
        l=a.S[-1][1]; a.go(l,l+.67,"jump",(0,Y,-2.2),4.); S(l,"jump2",-13); s.dur=round(l+.25,3); a.face(g,PI,.15)
        # ---- camera: offset from the runner, and where it looks
        s.co=Track((5.6,6.6,9.6)); s.lo=Track((1.2,1.8,-6.5)); s.abs=Track([0.]); s.ca=Track((0.,0.,0.)); s.la=Track((0.,0.,0.)); q=s.co.add; r=s.lo.add
        q(.2,(7.4,4.4,4.6),.9); r(.2,(.2,3.1,-2.4),.8); q(1.22,(6.2,4.2,3.4),.16); r(1.22,(.3,3.5,-3.4),.16); q(2.15,(2.6,6.6,11.),.7); r(2.15,(0,1.5,-9.),.6); q(5.1,(-2.,7.8,11.5),.8); q(6.9,(5.,6.,10.8),.8); r(6.9,(0,4.5,-9.),.8); q(8.7,(7.,6.5,10.),.4); r(8.7,(-1.5,4.,-9.),.3); q(9.9,(3.,6.5,13.),.8); r(9.9,(0,3.,-9.),.6)
        q(11.3,(8.,2.5,13.),.5); r(11.3,(0,3.,-8.),.5); q(12.3,(4.,7.,12.5),.7); r(12.5,(0,1.8,-7.),.6); q(e+.3,(5.6,4.6,8.),1.1); r(e+.3,(0,2.,-3.),.9); s.ca.add(s.grab,(6.5,Y+23.5,-170.),.01); s.la.add(s.grab,(0,Y+23.,-157.),.01); s.abs.add(s.win-.05,[1.],.75); s.ca.add(s.win+.6,(4.2,Y+22.,-168.6),1.2); s.ca.add(s.letgo+.25,(3.8,Y+32,-149.5),.45); s.la.add(s.letgo+.25,(0,Y+14,-157.6),.4)
        s.ca.add(s.reset-.02,(5.5,Y+8.,57.),.001); s.la.add(s.reset-.02,(0,Y+4.5,42.),.001); s.la.add(s.bonk+.02,(0,Y+2.5,34.),.3); s.co.add(s.reset,(5.6,6.6,9.6),.01); s.lo.add(s.reset,(1.2,1.8,-6.5),.01); s.abs.add(g+.0,[0.],.9)
    # ---------------------------------------------------------------- bodies
    def cup(s,t):
        """the trophy: gold bowl on a dark foot, big eyes, little legs and gloves"""
        n0=len(K.LOG) if K.LOG is not None else 0; p=s.c.pos(t).copy(); y=float(s.c.yaw(t)[0]); e=float(s.eye(t)[0]); l=float(s.leg(t)[0]); ar=float(s.arm(t)[0]); md=float(s.mad(t)[0]); lk=s.look(t); mo=float(s.mouth(t)[0]); hd=float(s.hold(t)[0]); run=s.c.w(t,("run",)); g_=p[1]; ph=s.c.dist(t)*2.1; sq=sum(k*np.exp(-(t-a)*8)*np.cos((t-a)*24) for a,k in s.sq if a<=t<a+.7); wob=.16*np.sin(ph)*run
        if s.trem[0]<t<s.trem[1]: p[0]+=.035*np.sin(t*70)
        if hd>0:
            ap=s.a.pos(t); ay=float(s.a.yaw(t)[0]); f=float(s.fwd(t)[0])*1.5; D=2.5+1.85*np.clip((f-1.45)/1.4,0,1); cz,cy=D*np.sin(f),3.85-D*np.cos(f); q=ap+V(np.sin(ay)*cz,cy-1.9,np.cos(ay)*cz); k=ss(hd); p=p*(1-k)+q*k; y=y*(1-k)+(y+(ay-y+PI)%(2*PI)-PI)*k+0.; 
        lg=.95*l; m=Tr(p[0],p[1]+1.3*lg+abs(np.sin(ph))*.12*run,p[2])@rot_y(y)@rot_z(wob)@rot_x(.14*run)@scale(1.3*(1+sq*.4),1.3*(1-sq),1.3*(1+sq*.4)); o=[]; g=lambda sz,of,c,r=.1,mm=None,n=4,**kw:o.append(c15(rbox(sz,c,r,matrix=m if mm is None else mm,offset=of,n=n,**kw)))
        g((1.5,.42,1.5),(0,.21,0),"black",.08); g((1.1,.3,1.1),(0,.56,0),"gold",.1); g((.42,.5,.42),(0,.92,0),"gold",.18); g((1.62,1.55,1.62),(0,1.9,0),"gold",.55,n=7); g((1.8,.26,1.8),(0,2.66,0),"gold",.12,n=5)
        for k in(1,-1): g((.16,.9,.2),(k*.92,2.0,0),"gold",.07); g((.2,.16,.2),(k*.84,2.42,0),"gold",.06); g((.2,.16,.2),(k*.84,1.58,0),"gold",.06)
        if e>.03:
            for k,rr in((-1,.40),(1,.34)):
                c=V(k*.37,2.16,.80); g((rr*2*e,rr*2.1*e,.34*e),c,"white",.17*e,n=5); g((rr*.95*e,rr*1.05*e,.12),(c[0]+lk[0]*rr*.42,c[1]+lk[1]*rr*.42,c[2]+.17*e),"black",.05,n=3); g((rr*.3*e,rr*.3*e,.06),(c[0]+lk[0]*rr*.42+.09,c[1]+lk[1]*rr*.42+.13,c[2]+.17*e+.07),"white",.02,n=2)
                if md>.05: g((rr*2.2,.13,.3),(0,0,0),"dark_wood",.05,mm=m@Tr(c[0],c[1]+rr*(1.15-.25*md),c[2]+.1)@rot_z(k*.45*md),n=2)
        if mo>.03: g((.34+.12*mo,.07+.34*mo,.12),(0,1.48,.80),"black",.05,n=3); mo>.4 and g((.24,.10*mo,.05),(0,1.48-.12*mo,.875),"red",.02,n=2)
        if l>.05:
            for k in(1,-1): h=m@Tr(k*.36,0,0)@rot_x(np.sin(ph)*1.0*run*k); g((.2,lg,.2),(0,-lg/2+.02,0),"black",.08,mm=h,n=2); g((.42,.26,.66),(0,-lg+.13,.12),"red",.11,mm=h,n=3)
        if ar>.05:
            wv=1. if s.wave[0]<t<s.wave[1] else 0.; rem=s.rem[0]<t<s.rem[1]
            for k in(1,-1):
                an=(-1.0 if rem and k<0 else .35+1.1*run*(.5+.5*np.sin(ph*1.0+k))) ; an=2.6+.4*np.sin(t*16) if wv and k>0 else an; hh=m@Tr(k*1.06,1.9,0)@rot_z(k*(2.5 if s.trem[0]-.3<t<s.trem[1]-.1 else an if not(rem and k<0) else 1.1))@rot_x(0 if not(rem and k<0) else -.9); g((.15,.8*ar,.15),(0,-.36*ar,0),"black",.06,mm=hh,n=2); g((.36,.36,.36),(0,-.86*ar,0),"white",.15,mm=hh,n=3)
                if rem and k<0: g((.34,.16,.6),(0,-1.1,.1),"dark_gray",.05,mm=hh,n=2); g((.2,.1,.2),(0,-1.02,.2),"red",.04,mm=hh,n=2)
        o=np.concatenate(o); dy=g_-o[:,1].min() if hd<=0 else 0.                         # the lowest point stands exactly on the floor
        if abs(dy)>1e-4: o[:,1]+=dy; s.shiftlog(n0,dy)
        return o
    def shiftlog(s,n0,dy):
        if K.LOG is not None: K.LOG[n0:]=[(Tr(0,dy,0)@m,z,o) for m,z,o in K.LOG[n0:]]
    def man(s,t):
        a=s.a; p=a.pos(t); y=float(a.yaw(t)[0]); ru=a.w(t,("run",)); ez=a.w(t,("ease",)); ju=a.w(t,("jump",)); dr=a.w(t,("drop","fall")); f=next(n for k,n in reversed(s.face) if t>=k); li=float(s.lie(t)[0]); fw=float(s.fwd(t)[0]); po=dict(t=t,walk=ru+.45*ez,walk_phase=a.dist(t)*(.62 if ru else 1.9),arms_up=max(ju,dr)*(1. if fw<.3 else 0.)); po.update(fwd=fw,spread=float(s.spread(t)[0])) if fw>.01 else None
        if s.win+.3<t<s.letgo: po["bounce"]=min(1.,(t-s.win-.3)*4)*min(1.,max(0.,(s.letgo-.25-t)*6))
        if s.letgo+.15<t<s.fly[0]: po["head_pitch"]=-.5*min(1,(t-s.letgo-.15)*8)
        n0=len(K.LOG) if K.LOG is not None else 0; bo=abs(np.sin(t*7.0))*.35*po.get("bounce",0.); q=K.avatar(LOOK,tuple(p),y,po,f); r=Tr(p[0],p[1]+bo,p[2])@rot_y(y); q=K.cat([q,rbox((1.5,1.6,.62),"red",.22,matrix=r,offset=(0,3.0,-.83),n=4),rbox((1.1,.7,.2),"dark_red",.09,matrix=r,offset=(0,2.72,-1.23),n=3)]); M=None
        for u,v in s.flip:
            if u<t<v: M=Tr(*p)@Tr(0,2.8,0)@rot_y(y)@rot_x(2*PI*ss((t-u)/(v-u)))@rot_y(-y)@Tr(0,-2.8,0)@Tr(*-p)
        if s.fly[0]+.15<t<s.fly[1]: M=Tr(*p)@Tr(0,2.8,0)@rot_x(1.2*min(1,(t-s.fly[0]-.15)*2))@rot_z(.8*(t-s.fly[0]))@Tr(0,-2.8,0)@Tr(*-p)
        if li>.01: k=ss(li); M=Tr(*p)@rot_y(y)@rot_x(PI/2*k)@rot_y(-y)@Tr(0,0,0)@Tr(*-p)
        if M is not None:
            q=K.transform_vertices(q.copy(),M)
            if K.LOG is not None: K.LOG[n0:]=[(M@m,z,o) for m,z,o in K.LOG[n0:]]
        low=q[:,1].min(); dy=p[1]-low if M is None or li>.01 else 0.
        if M is None and ju+dr>.2: dy=max(0.,dy)
        if abs(dy)>1e-4: q[:,1]+=dy; s.shiftlog(n0,dy)
        return c15(q)
    def moving(s,t):
        """tiles, flaps, bar, ball, pad"""
        o=[]; back=t>=s.reset
        for z,c,tf in s.tile:
            d=0. if back else max(0.,t-tf); wob=0. if back or not tf-.16<t<tf else .06*np.sin(t*90)
            if d<2.2: m=Tr(0,Y-.6-45*d*d+wob,z)@rot_x(.9*d)@rot_z(.5*d*(1 if int(z)%2 else -1)); o.append(slab(0,.6,0,7,3.96,1.2,c,m=m))
        bt=Y+.5-(.38 if 4.1<t<s.reset else 0); o.append(slab(1.9,bt,-39.,1.8,1.8,.5,(235,40,48),False))
        o.append(slab(5.0,0,0,12,.7,.7,(255,62,70),False,m=Tr(0,Y+1.95,-57.)@rot_y(s.bar(t)),glow=.62))
        k=sum(np.exp(-(t-q)*7)*np.cos((t-q)*26) for q in s.pad if t>=q); o.append(slab(0,Y+12.4+.2*min(0,k),-118.,5,5,.3+.2*min(0,k),(70,255,120),False,glow=.5))
        f=0. if back or t<s.trap else min(1.,(t-s.trap)*9); f=f*PI/2*.97
        for k in(1,-1): o.append(slab(-k*1.22,0,0,2.42,4.9,.5,(112,200,96),m=Tr(k*2.45,Y+18,-157.2)@rot_z(k*f)))
        p=s.ball.pos(t)
        if p[1]>Y-58 and not back: r=3.; d=s.ball.pos(t)[2]; o.append(c15(K.ball((0,0,0),r,"m_white",matrix=None) if False else rbox((2*r,)*3,["purple","gold","gold","purple","purple","gold"],r*.98,matrix=Tr(p[0],p[1]+r,p[2])@rot_x(d/r),n=12)))
        return o
    def solid(s):
        """everything that never moves"""
        o=[]; a=lambda *q,**k:o.append(slab(*q,**k)); a(0,Y,44,12,12,1.6,(196,206,226)); a(0,Y+.02,44,5,5,.3,(120,208,255)); a(0,Y,29,6,6,1.4,RAIN[0]); a(0,Y,19,5,5,1.4,RAIN[1]); a(0,Y,9.5,5,5,1.4,RAIN[2]); a(0,Y,-6,14,14,1.8,(200,208,226)); a(0,Y+.9,-8,4,4,.9,(214,222,240),False); a(0,Y+2,-8,3,3,1.1,(250,214,80),False)
        for k in(1,-1): a(k*6.2,Y+10,-12.2,.9,.9,10,(238,70,76),False); [o.append(c15(box((.95,1.,.95),"m_check",matrix=Tr(k*6.2,Y+.5+2*j,-12.2)))) for j in range(1,4)]
        for i in range(4): o.append(c15(box((2.9,2.6,.7),["m_white","m_white","m_white","m_white",f"m_fin{i}","m_check"],matrix=Tr(-4.35+2.9*i,Y+11.2,-12.2))))
        a(0,Y,-57,24,23.9,1.8,(176,188,220)); a(0,Y+1.5,-57,2.2,2.2,1.5,(70,78,100),False); a(0,Y+3.,-57,1.2,1.2,.6,(70,78,100),False)
        for i in range(8): a(0,Y+1.5*(i+1),-71-4*i,16,4,1.5+(1.5 if i else .3),RAIN[i%7])
        a(0,Y+12,-112,16,18,2,(236,214,160)); a(0,Y+12.1,-118,6,6,.1,(60,66,84),False)
        for x,z,w,d in((0,-150.35,18,8.7),(0,-161.9,18,4.4),(5.75,-157.2,6.5,5.),(-5.75,-157.2,6.5,5.)): a(x,Y+18,z,w,d,1.2,(112,200,96)); a(x,Y+16.8,z,w-.01,d-.01,1.6,(150,108,72),False)
        return o
    def scenery(s):
        r=np.random.default_rng(4); o=[]; L=K.LOG; K.LOG=None
        for i,(x,y,z,q) in enumerate([(-38,12,-30,9),(40,20,-62,10),(-34,30,-96,8),(36,8,2,8),(-46,2,18,9),(34,34,-128,8),(-40,38,-150,10),(44,14,-176,9),(-30,10,-190,8),(18,26,-200,9),(-64,22,-70,12),(70,24,-110,13),(-16,4,-214,10),(60,4,40,10)]):
            o.append(c15(rbox((2*q,2.4,1.8*q),"leaf_b",1.,matrix=Tr(x,y-1.2,z),n=5)))
            for k in range(4): w=q*(1.75-.42*k); o.append(c15(rbox((w,2.6,w*.9),"dirt" if k<1 else "rock" if k%2 else "rock_dark",.8,matrix=Tr(x+r.uniform(-.6,.6),y-3.2-2.3*k,z)@rot_y(.3*k),n=3)))
            for k in range(3): f=[Nt.oak,Nt.pine,Nt.birch][int(r.integers(3))]; b=r.uniform(0,6.28); v=f(0,0,float(r.uniform(.7,1.05)),seed=i*7+k); v=c15(v); v[:,:3]+=V(x+np.cos(b)*q*.5,y-.1,z+np.sin(b)*q*.45); o.append(v)
        for i in range(70):
            x,z=r.uniform(-130,130),r.uniform(-260,90); y=r.uniform(-30,-10); 
            if abs(x)<9 and -175<z<-140: continue
            for k in range(4): q=r.uniform(4,9); o.append(c15(rbox((q*2.2,q*1.1,q*1.7),"white",q*.54,matrix=Tr(x+r.uniform(-9,9),y+r.uniform(-1.5,1.5),z+r.uniform(-6,6)),n=5)))
        K.LOG=L; return o
    # ---------------------------------------------------------------- picture
    def setup(s,W_=W,H_=H,samples=4):
        im=X.get_atlas(); n=X.GRID; T=im.reshape(n,64,n,64,4).transpose(0,2,1,3,4).reshape(-1,64,64,4)[:len(X._tiles)]; r=s.r=R.Renderer(W_,H_,samples=samples,shadow=4096 if W_>600 else 2048,tiles=T.copy()); v=np.concatenate(s.solid()+s.scenery()); s.mesh=r.mesh(v)
    def anchor(s,t):
        g=np.linspace(-.3,.3,9); k=np.exp(-(g/.18)**2); k/=k.sum(); lo,hi=(s.reset,1e9) if t>=s.reset else (-9,s.reset-.01); P=np.array([s.a.pos(np.clip(t+q,lo,min(hi,s.fly[0] if t<s.reset else hi))) for q in g]); p=(P*k[:,None]).sum(0); g=np.linspace(-.55,.55,13); k=np.exp(-(g/.4)**2); k/=k.sum(); p[1]=sum(s.a.pos(np.clip(t+q,lo,min(hi,s.fly[0] if t<s.reset else hi)))[1]*w for q,w in zip(g,k)); return p
    def frame(s,t):
        if s.r is None: s.setup()
        if t>=s.dur-.001: t=s.dur-.001
        an=s.anchor(t); k=float(s.abs(t)[0]); E=(an+s.co(t))*(1-k)+s.ca(t)*k; L_=(an+s.lo(t))*(1-k)+s.la(t)*k
        if s.fly[0]<t<s.fly[1]: L_=L_*.5+.5*(s.a.pos(t)*V(1,0,1)+V(0,max(Y-20,s.a.pos(t)[1]),0))
        sh=np.zeros(3)
        for a,d,q in s.shake:
            if a<=t<a+d: sh+=V(noise1(t*24,1),noise1(t*24,2),noise1(t*24,3))*q*(1-(t-a)/d)**1.3
        E=E+sh; L_=L_+sh*.4+V(noise1(t*.8,5),noise1(t*.7,6),0)*.06; d=[s.cup(t),s.man(t)]+s.moving(t); o=[]; r_=np.random.default_rng(5)
        if t<s.ringt+1.2 or t>=s.reset:                                # the gold ring he flies through
            q=max(0.,t-s.ringt) if t<s.reset else 0.; rr=3.9*(1+2.2*q); 
            if q<.35:
                for i in range(20): an_=i/20*2*PI+t; d.append(c15(rbox((1.3*(1-q*2.6),.42,.42),"gold",.18,matrix=Tr(*s.ring)@rot_z(an_)@Tr(0,rr,0),n=3,emissive=.3)))
        c=s.c.pos(t)
        if float(s.eye(t)[0])<.1:
            for i in range(26): u=(t*.55+r_.random())%1; a=r_.uniform(0,6.28)+t*.5; q=1.3+1.2*r_.random(); z=np.sin(u*PI); o.append((c[0]+np.cos(a)*q,c[1]+.2+3.6*u,c[2]+np.sin(a)*q,.05+.12*z,2.2,1.8,.7,z))
        if s.trem[0]<t<s.trem[1]:
            for i in range(7): u=(t*1.6+r_.random())%1; a=r_.uniform(0,6.28); o.append((c[0]+np.cos(a)*(1.1+u),c[1]+3.3+1.6*u-2.4*u*u,c[2]+np.sin(a)*(1.1+u),.10,.25,.65,1.1,1-u))
        if s.stars[0]<t<s.stars[1]:
            p=s.a.pos(t); y=float(s.a.yaw(t)[0])
            for i in range(6): a=i/6*6.28+t*5; o.append((p[0]+np.sin(y)*4.6+1.3*np.cos(a),p[1]+2.9+.15*np.sin(a*2),p[2]+np.cos(y)*4.6+1.3*np.sin(a),.2,2.,1.7,.4,1.))
        pa=np.array(o,np.float32).reshape(-1,8); g=gather(s.b,t,False)
        if g is not None: g=g.copy(); g[:,4:7]=np.clip(g[:,4:7],0,1)**2.0*1.1; pa=np.concatenate([pa,g])
        pa=pa[np.linalg.norm(pa[:,:3]-E,axis=1)>1.5]; pr=dict(R.PRESETS["day"],sun=(.46,.74,.50),sunc=(1.10,1.02,.88),amb=(.52,.58,.70),zen=R.S(40,120,240),mid=R.S(104,178,255),hor=R.S(206,234,255),bloom=.07,shaft=.0,cloud=(1.04,1.04,1.05),fog=(150,700)); p=s.a.pos(t); f0=an if t<s.reset and k<.5 else L_; f0=np.round(f0/10)*10; f0[1]=np.clip(f0[1],Y,Y+20)
        im=s.r.draw(dict(mesh=s.mesh,shade=s.mesh,shade_key=tuple(f0),preset=pr,focus=tuple(f0),radius=40,soft=1.,sat=1.12,con=.22),dict(eye=tuple(E),target=tuple(L_),fov=70,roll=sh[0]*.06),t,np.concatenate(d),pa)
        w=max([0.]+[np.interp(t,[a,b],[0,1]) if t<=b else np.interp(t,[b,b+.35],[1,0]) for a,b in(s.white,)])
        if w>0: im=(im*(1-w)+255*w).astype(np.uint8)
        return im
    def groups(s,t):
        """pairs that may never touch more than their surfaces"""
        def rec(f): K.LOG=[]; f(); o=obb(K.LOG); K.LOG=None; return o
        if s.static_obb is None: s.static_obb=rec(s.solid)
        M_=rec(lambda:s.man(t)); C_=rec(lambda:s.cup(t)); [q[2].__isub__(.045) for q in M_]; [q[2].__isub__(np.minimum(.085,q[2]*.5)) for q in C_]; O_=rec(lambda:s.moving(t)); near=lambda Q:[q for q in Q if np.linalg.norm(q[0]-M_[0][0])<30 or np.linalg.norm(q[0]-C_[0][0])<30]
        B=O_[:-1] if (s.ball.pos(t)[1]>Y-58 and t<s.reset) else O_; ball=O_[-1:] if len(B)<len(O_) else []
        for b in ball: b[2][:]=b[2]*.70                                 # a round ball in its square box
        return dict(man_world=(M_,near(s.static_obb+B)),cup_world=(C_,near(s.static_obb+B)),man_cup=(M_,C_),man_ball=(M_,ball),cup_ball=(C_,ball))
    # ---------------------------------------------------------------- music: a cheeky chase
    def music(s):
        o=A.Score(s.dur); b=60/150; lead=[76,79,83,79,84,83,79,76,74,78,81,78,83,81,78,74]; roots=[40,40,45,47]
        def chase(t0,t1,lv=1):
            k=0
            while t0+k*b/2<t1-.02:
                t=t0+k*b/2; r=roots[(k//8)%4]; o.add(t,S_.sub(r-12 if k%2==0 else r,b*.42),.42); 
                if k%2==0: o.add(t,A.drum_kick(k,1.15),.46)
                if k%4==2: o.add(t,A.drum_snare(k),.30)
                o.add(t,A.drum_hat(k),.34); o.add(t,S_.mallet(lead[k%16]+(0 if (k//16)%2==0 else 5),.35),.22,.25*(-1)**k)
                if k%2==1: [o.add(t,A.inst_stab(A.hz(r+x),b*.45),.34) for x in(12,16,19)]
                if lv>1 and k%4==0: [o.add(t,S_.brass(r+x,b*1.2),.10) for x in(12,19)]
                k+=1
        def fan(t,g=1.):
            for q,m,d in((0,(60,64,67),.2),(.2,(60,64,67),.2),(.4,(65,69,72),.25),(.62,(67,71,74),1.3)): [o.add(t+q,S_.brass(x,d+.15),.17*g) for x in m]; o.add(t+q,A.drum_kick(1),.35*g)
        [o.add(0.,S_.pad(x,1.9,1800),.07) for x in(60,64,67,72)]; [o.add(.06+.07*i,S_.box_(x,1.2),.22) for i,x in enumerate((72,76,79,84,88))]
        chase(2.12,8.62); chase(8.8,s.pad[1]+1.7,2); e=s.pad[1]+1.7
        for i in range(6): o.add(e+.1+.23*i,S_.mallet((52,55,58,55,59,62)[i],.3),.34); o.add(e+.1+.23*i,S_.sub(40-12+(i%2)*3,.12),.25)
        fan(s.grab+.3); chase(s.win+.75,s.letgo,2)
        for i,m in enumerate((67,66,65,64)): o.add(s.bonk+.30+.26*i,S_.brass(m-12,.26 if i<3 else .9),.26); o.add(s.bonk+.30+.26*i,S_.brass(m-24,.26 if i<3 else .9),.20)
        chase(s.bonk+1.62,s.dur); return A.reverb(o.buf,1.1,.10)[:int(s.dur*SR)]
# -------------------------------------------------------------------- sounds of the plastic world
def tok(s,f=1.,**k): t=tt(.09); return np.sin(phase(620*f*np.exp(-t*12)))*np.exp(-t*60)+bp(N(s,len(t)),900,5200)*np.exp(-t*90)*.7
def run2(s,n=5,**k):
    o=np.zeros(int((n*.155+.2)*SR))
    for i in range(n): put(o,i*.155,tok(s+i,.92+.14*(i%2)))
    return o
def scurry(s,dur=1.5,**k):
    o=np.zeros(int((dur+.2)*SR)); i=0
    while i*.075<dur: put(o,i*.075,tok(s+i,1.9+.25*(i%2)),.8+.2*(i%2)); i+=1
    return o
def jump2(s,f=1.,**k): t=tt(.26); u=t/.26; return np.sin(phase(f*(250+430*u**.7)))*np.sin(np.pi*np.clip(u*1.05,0,1))**.5+.3*np.sin(phase(2*f*(250+430*u**.7)))*(1-u)
def land(s,**k): t=tt(.2); return np.sin(phase(170*np.exp(-t*14)))*np.exp(-t*22)+bp(N(s,len(t)),400,3000)*np.exp(-t*45)*.8
def pop2(s,**k): t=tt(.12); return np.sin(phase(380+2400*t))*np.exp(-t*30)*np.clip(t*900,0,1)
def boing2(s,**k): t=tt(.7); return np.sin(phase(190+170*t+38*np.sin(PI2*(15-9*t)*t)))*np.exp(-t*4.5)
def click(s,**k): o=np.zeros(int(.25*SR)); [put(o,a,bp(N(s+a,int(.03*SR)),1500,7000)*np.exp(-np.arange(int(.03*SR))/SR*160),g) for a,g in((0,1.),(.07,.7))]; t=tt(.14); put(o,.02,np.sign(np.sin(PI2*1320*t))*np.exp(-t*22),.35); return o
def crumble(s,**k):
    o=np.zeros(int(1.1*SR)); r=np.random.default_rng(int(s*9))
    for i in range(16): put(o,r.beta(1.2,2.5)*.9,tok(s+i*.3,r.uniform(.35,.9)),r.uniform(.5,1.2))
    t=tt(.5); put(o,0,np.sin(phase(70*np.exp(-t*3)))*np.exp(-t*6),1.2); return o
def tick2(s,f=1.,**k): t=tt(.14); return np.sin(PI2*520*f*t)*np.exp(-t*30)+.4*np.sin(PI2*1040*f*t)*np.exp(-t*45)
def kick(s,**k): t=tt(.35); return np.sin(phase(60+190*np.exp(-t*28)))*np.exp(-t*12)+bp(N(s,len(t)),700,3500)*np.exp(-t*50)
def thud(s,**k): t=tt(.7); return 1.4*np.sin(phase(42+85*np.exp(-t*20)))*np.exp(-t*7)+lp(N(s,len(t)),350)*np.exp(-t*10)*1.5+np.sin(phase(210*np.exp(-t*6)))*np.exp(-t*12)*.5
def spring(s,**k): t=tt(.75); return (np.sin(phase(150+760*t**.8+60*np.sin(PI2*21*t)*np.exp(-t*3)))+.3*np.sin(phase(2*(150+760*t**.8))))*np.exp(-t*3.6)*np.clip(t*200,0,1)
def bells(L,d):
    o=np.zeros(int((d+.9)*SR))
    for a,m,g in L: put(o,a,A.inst_bell(A.hz(m),.9),g)
    return A.reverb(A.stereo(o),1.3,.3)
def ring(s,**k): return bells(((0,88,1),(.07,95,.9),(.14,100,.7)),.3)
def ting(s,**k): t=tt(.9); return sum(np.sin(PI2*f*t)*np.exp(-t*d) for f,d in((2093,5),(4190,8),(5600,14)))
def sparkle(s,**k): return bells([(i*.055,84+m,1.) for i,m in enumerate((0,4,7,12,16,19,24))],.5)
def rattle(s,dur=1.4,**k):
    o=np.zeros(int((dur+.1)*SR)); i=0
    while i*.052<dur: t=tt(.05); put(o,i*.052,(np.sin(PI2*2900*t)+.6*np.sin(PI2*4300*t))*np.exp(-t*90),.6+.4*(i%2)); i+=1
    return o
def sneak(s,f=1.,**k): t=tt(.22); return S_.mallet(50*1.,.25)[:len(t)]*.9+tok(s,.6*f).sum()*0 if False else np.sin(phase(150*f*(1+.5*t/.22)))*np.sin(np.pi*t/.22)
def firework(s,f=1.,**k): o=np.zeros(int(1.3*SR)); t=tt(.9); put(o,0,np.sin(phase(52+110*np.exp(-t*20)))*np.exp(-t*6)+bp(N(s,len(t)),300,4500)*np.exp(-t*9)); r=np.random.default_rng(int(s*7)); [put(o,.25+r.uniform(0,.7),hp(N(s+i,int(.02*SR)),3000)*np.exp(-np.arange(int(.02*SR))/SR*200),.35) for i in range(22)]; return o
def trapdoor(s,**k): o=np.zeros(int(.6*SR)); t=tt(.16); put(o,0,np.tanh(3*np.sin(phase(300+500*t)))*np.exp(-t*10),.35); put(o,.10,land(s),1.3); put(o,.13,tok(s+1,.4),1.); return o
def fallwhistle(s,**k): t=tt(1.25); u=t/1.25; f=1500*np.exp(-u*1.55)*(1+.012*np.sin(PI2*7*t)); return (np.sin(phase(f))+.15*np.sin(phase(2*f)))*np.clip(t*12,0,1)*np.clip((1-u)*8,0,1)
def bonk(s,**k): o=np.zeros(int(.8*SR)); t=tt(.6); put(o,0,np.sin(phase(70+160*np.exp(-t*25)))*np.exp(-t*8)*1.3+lp(N(s,len(t)),900)*np.exp(-t*25)); put(o,.01,(np.sin(PI2*410*t)+.6*np.sin(PI2*1080*t)*np.exp(-t*10))*np.exp(-t*14),.8); return o
def ouch(s,**k): t=tt(.34); u=t/.34; f=230*(1.15-.5*u); p=phase(f); src=np.tanh(2*sum(np.sin(n*p)/n for n in range(1,10))); return S_.formant(src,((620,1.2),(1050,.9),(2500,.25)))*np.sin(np.pi*np.clip(u*1.1,0,1))**.7
def whoosh2(s,**k): x=A.sfx_whoosh(.5,int(s)); return x
SND=dict(step2=tok,run2=run2,scurry=scurry,jump2=jump2,land=land,pop2=pop2,boing2=boing2,click=click,crumble=crumble,tick2=tick2,kick=kick,thud=thud,spring=spring,ring=ring,ting=ting,sparkle=sparkle,rattle=rattle,sneak=sneak,firework=firework,trapdoor=trapdoor,fallwhistle=fallwhistle,bonk=bonk,ouch=ouch,whoosh=whoosh2)
def check(st): T=st.get("title_lines") or []; return [] if 1<=len(T)<=2 and all(len(x)<=24 for x in T) else ["title_lines: 1 or 2 lines, at most 24 characters each"]
