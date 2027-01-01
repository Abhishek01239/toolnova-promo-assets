"""Silent notebook film: a stickman runs from a giant eraser, every move on the beat of the Can-Can (Offenbach, 1858, public domain). The more it erases, the smaller it gets. All drawn with vectors, hand-drawn wobble."""
import os,numpy as np,skia
from scipy.interpolate import PchipInterpolator
from silent.film import Track,ss,V
from silent import sound as S_
from silent.sound import tt,put,phase,N,lp,hp,bp,SR,PI2,A
from silent.obby import jump2,pop2,spring,bonk,click,SND as SN0
from silent.song import pluck,cym
W,H=1080,1920; PI=np.pi; B=.395; bt=lambda b:b*B
INK=skia.Color(34,34,44); PAPER=skia.Color(252,250,242); RED=skia.Color(226,48,52); PINK=skia.Color(248,140,160); PINKD=skia.Color(226,104,130); BLUE=skia.Color(58,110,220)
TH,SH_,TO,UA,FA,HR=74,74,100,54,56,43
CL,YL=4600.,0.                                                            # the cliff
def bez(p,q,r,s,n=90): t=np.linspace(0,1,n)[:,None]; return (1-t)**3*V(*p)+3*(1-t)**2*t*V(*q)+3*(1-t)*t*t*V(*r)+t**3*V(*s)
def course():
    a=bez((CL,0),(CL+330,0),(CL+640,-430),(CL+1080,-430)); b=bez((CL+1080,-430),(CL+1360,-430),(CL+1400,-30),(CL+1780,-30)); th=np.linspace(0,2*PI,140); c=np.c_[CL+1780+225*np.sin(th)+110*th/(2*PI),-255+225*np.cos(th)]; d=bez((CL+1890,-30),(CL+2150,-30),(CL+2300,0),(CL+2640,0)); P=np.concatenate([[(-3000,0)],a,b[1:],c[1:],d[1:],[(CL+12000,0)]]); return P
P_=course(); D_=np.r_[0,np.cumsum(np.hypot(*np.diff(P_,axis=0).T))]-3000-0.   # arclength, equal to x before the cliff
def C(s): return V(np.interp(s,D_,P_[:,0]),np.interp(s,D_,P_[:,1]))
def slope(s): d=C(s+6)-C(s-6); return float(np.arctan2(d[1],d[0]))
S2=float(D_[-1]-(CL+12000-(CL+2640))); STOP=S2+3350.; OFF=S2-(CL+2640); SX=STOP-OFF      # OFF: the line is longer than the way along the ground
def ik(a,c,l1,l2,bend):
    d=c-a; L=np.clip(np.hypot(*d),1e-3,(l1+l2)*.999); u=d/max(np.hypot(*d),1e-6); q=(l1*l1-l2*l2+L*L)/(2*L); h=np.sqrt(max(l1*l1-q*q,0)); return a+u*q+V(-u[1],u[0])*h*bend,a+u*L
def pn(c,w=0,a=255,fill=False,eff=None,cap=True):
    p=skia.Paint(AntiAlias=True,Color=skia.ColorSetA(c,int(a))); p.setStyle(skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style); p.setStrokeWidth(w); p.setStrokeJoin(skia.Paint.kRound_Join); cap and p.setStrokeCap(skia.Paint.kRound_Cap); eff and p.setPathEffect(eff); return p
def poly(P,close=False): q=skia.Path(); q.moveTo(*map(float,P[0])); [q.lineTo(*map(float,x)) for x in P[1:]]; close and q.close(); return q
class Stick:
    full=True
    def __init__(s,st):
        s.st=st; s.sfx=[]; s.quiet=[(bt(56.05),bt(57.95),0.)]; s.SOUNDS=SND; s.dur=round(bt(64),3); s.ends={0:(0,s.dur,"stick")}; s.story()
    def S(s,b,name,db=-8,**k): s.sfx.append((bt(b) if b>=0 else 0.,name,db,k))
    def story(s):
        S=s.S; LD=S2-CL; K=[(-2,0.),(0.,0.),(.5,16.),(1.2,150.),(17.2,CL-30.),(21.6,CL+1010.),(22.6,CL+1420),(24.9,CL+1420+(LD-1420)*.72),(26.2,S2+30),(28.,S2+520.),(28.6,S2+600.),(30.,S2+640.),(32.,S2+660.)]
        b0=S2+660.; L=(STOP-130-b0)/4
        for i in range(4): K+=[(32.3+2*i,b0+L*i+6),(33.95+2*i,b0+L*(i+1)-4)]
        K+=[(40.3,STOP-130+40),(41.3,STOP),(70,STOP+.01)]; K=np.array(K); s.sf=PchipInterpolator(K[:,0]*B,K[:,1])
        x=lambda b:float(s.sf(bt(b)))
        # jumps: from beat, to beat, height, start and end height
        s.J=[(2.5,3.5,170,0,0),(4,5,120,0,0),(6,7,170,0,0),(7.5,8.5,170,0,0),(11.5,12.25,120,0,150),(12.75,14.5,300,150,0),(15.5,16.2,175,0,0),(26.5,27.5,170,0,0),(28,28.6,46,0,0)]+[(29+.5*i,29.45+.5*i,30,0,0) for i in range(2)]+[(32.25+2*i,34.+2*i,560,0,0) for i in range(4)]+[(60.,60.7,60,0,0)]
        for a,b,h,_,e in s.J:
            big=h>400; S(a,"spring" if big else "jump2",-10 if big else -15,**({} if big else dict(f=1.+h/500))); S(b,"tap",-9 if h<100 else -5,z=1.6 if h>150 else 1.)
        for i in np.arange(1,28,.5):
            if not any(a-.1<=i<b+.05 for a,b,*_ in s.J) and not 9.2<i<10.9 and not 21.5<i<26.2: S(i,"tap",-15)
        # kinds of movement
        s.M=[(-9,"scared"),(.45,"run"),(9.25,"under"),(11.0,"run"),(17.1,"drawrun"),(21.7,"ride"),(26.25,"run"),(28.,"trip"),(28.7,"hop"),(30.3,"fixleg"),(31.6,"ready"),(32.2,"leap"),(40.3,"stand"),(42.9,"scribble"),(47.2,"watch"),(57.,"crouch"),(58.7,"lift"),(60.,"win")]
        S(9.25,"zip",-10,dur=.55); S(21.7,"zip",-9,dur=1.7); s.flip=[(12.85,14.4,1)]
        # the world: (x, kind, seed)
        s.obj=[(-330,"house",1),(-900,"tree",2),(x(3),"mush",4),(x(4.5),"rock",5),(x(6.5),"cactus",6),(x(8),"flower",7),(x(10.05),"sign",8),(x(12.5),"car",9),(x(13.6),"flower",11),(x(15.9),"flower",12),(CL-120,"grass",3)]+[(x(27)-OFF,"mush",13)]+[(b0-OFF+L*(i+.5)+(95 if i==0 else 0),["tree","cactus","house"][i],20+i) for i in range(3)]+[(SX+360,"tree",41),(SX+660,"house",42),(SX+170,"flower",43)]
        # ---- the eraser: size, and where it lands
        s.z=Track([1.]); s.E=[]; w=lambda z:430*z
        for i in range(9): s.E.append((2*i,x(2*i)-(165 if i==0 else 250 if i==5 else 170)))
        for i,(b,_) in enumerate(s.E): s.z.add(bt(b)+.02,[1.-.022*(i+1)],.3); S(b,"slam",-2 if i else -3); S(b+.12,"rub",-9,dur=.3)
        s.z.add(bt(18),[.66],bt(8.5)); [S(18+.5*i,"rub",-15,dur=.16) for i in range(16)]; S(28,"slam",-1); S(28.1,"rub",-7,dur=.7); S(28.05,"ouch",-9); s.z.add(bt(28),[.62],.5)
        s.E2=[(b_,q-OFF) for b_,q in((28.,x(28)-72),(32.55,x(32)-95),(34.2,x(34)-240),(36.2,x(36)-240),(38.2,x(38)-260),(40.2,STOP-690))]
        for i,(b,_) in enumerate(s.E2[1:]): s.z.add(bt(b)+.02,[.60-.035*i],.3); S(b,"slam",-3-i); S(b+.12,"rub",-11,dur=.25)
        S(41.9,"ding2",-6); S(16.45,"pop2",-7); S(17.1,"pencil",-13,dur=bt(4.4)); S(30.4,"pencil",-9,dur=bt(1.)); S(31.5,"boing2",-10); S(42.95,"pencil",-5,dur=bt(4.1),fast=1)
        s.z.add(bt(48.3),[.085],bt(7.1)); S(47.3,"growl2",-7); S(48.,"slam",-4); [S(48.3+.25*i,"rub",-8,dur=.13,f=1+i*.03) for i in range(28)]; S(55.6,"squeak",-12)
        for i,b in enumerate((56.35,56.8,57.25)): S(b,"squeak",-14,f=1.1+.1*i)
        S(58.6,"pop2",-5); S(60.,"pop2",-3); S(60.,"ding2",-5); S(61.6,"page",-3)
        # the big scribble
        u=np.linspace(0,1,1500); r=np.random.default_rng(3); cx,cy=SX-335,-262; rad=222*np.sqrt(np.clip(u*1.6+.12,0,1)); a=u*2*PI*21+1.3*np.sin(u*40); s.scr=np.c_[cx+rad*np.cos(a)*(1+.10*np.sin(7.3*a+u*9)),cy+rad*np.sin(a*1.03+.3)*(1+.1*np.cos(5.1*a))]; s.scr[:,1]=np.minimum(s.scr[:,1],-8)
        v=np.linspace(0,1,700); q=np.c_[cx+255*(1-.15*v)*np.cos(PI+v*2*PI*6.1),cy+205*np.sin(v*2*PI*8.3+.4)]; q[:,1]=np.minimum(q[:,1],-30); s.chew=q
    # ------------------------------------------------------------ the runner
    def air(s,t):
        b=t/B
        for a,e,h,h0,h1 in s.J:
            if a<=b<e: u=(b-a)/(e-a); return h0+(h1-h0)*u+4*h*u*(1-u),u,h
        return (150. if 12.25<=b<12.75 else 0.),-1,0
    def pose(s,k,t):
        """local pose: x forward, y up, from the point under him. hands are relative to the shoulder"""
        b=t/B; sd=float(s.sf(t)); ph=(sd/300.)%1; sn,cs=np.sin,np.cos; br=sn(t*5)*2.5
        def leg(p):
            if p<.36: return V(54*(1-2*p/.36),0)
            u=(p-.36)/.64; return V(-54+108*ss(u)+22*sn(PI*u),88*sn(PI*min(1,u*1.0))**1.3*(1-.35*u))
        R=dict(hip=V(6,138+9*cs(4*PI*ph)),lean=.24,f=[leg(ph),leg((ph+.5)%1)],h=[V(8-62*sn(2*PI*ph),-56+20*cs(2*PI*ph)),V(8+62*sn(2*PI*ph),-56-20*cs(2*PI*ph))],head=.05,face="run")
        if k=="run": R["face"]="scared" if b<8 or 26<b<28 else "run"; return R
        if k=="drawrun": R["h"][0]=V(88,-34+8*sn(4*PI*ph)); R["face"]="happy"; return R
        if k=="scared": return dict(hip=V(-4,136+br),lean=-.10,f=[V(30,0),V(-34,0)],h=[V(44,38+4*sn(t*40)),V(36,52+4*cs(t*40))],head=-.2,face="scared",back=1)
        if k=="under": return dict(hip=V(-20,46),lean=-1.12,f=[V(112,12),V(70,10)],h=[V(40,46),V(-38,-26)],head=.5,face="happy")
        if k=="ride": return dict(hip=V(-26,42+3*sn(t*60)),lean=-.35,f=[V(104,10),V(92,22)],h=[V(66,-26+5*sn(t*14)),V(-34,88+8*cs(t*14))],head=.1,face="happy")
        if k=="trip": return dict(hip=V(30,96),lean=.9,f=[V(-96,30),V(-10,0)],h=[V(86,-50),V(40,50)],head=-.5,face="shock")
        if k=="hop": return dict(hip=V(2,132+br),lean=-.10,f=[V(-36,44),V(6,0)],h=[V(64,-34+6*sn(t*22)),V(-60,22+18*cs(t*22))],head=.35,face="shock")
        if k=="fixleg": return dict(hip=V(-8,122),lean=.46,f=[V(38,0),V(-26,0)],h=[V(70,-72+7*sn(t*46)),V(-36,-50)],head=.55,face="focus")
        if k=="ready": u=np.clip((b-31.6)/.6,0,1); return dict(hip=V(0,126-56*ss(u)),lean=.25,f=[V(20,0),V(-34,0 if u<.9 else 6)],h=[V(66,-44),V(-60,-10)],head=.1,face="happy")
        if k=="leap":
            a,u,h=s.air(t); q=sn(PI*np.clip(u,0,1)); return dict(hip=V(0,128-(0 if u>=0 else 50)),lean=.18-.25*q,f=[V(26-20*q,-22*q),V(-44-10*q,48*q)],h=[V(58,-34+14*q),V(-52,20+54*q)],head=-.05,face="happy" if u<.75 else "run")
        if k=="stand": return dict(hip=V(0,136+2*br),lean=.10 if b<41.5 else -.05,f=[V(30,0),V(-30,0)],h=[V(84,-46),V(-22,-90)] if b<41.9 else [V(84,-46),V(-44,50)],head=0.,face="run" if b<41.9 else "idea",turn=1)
        if k=="scribble": return dict(hip=V(4,124+8*sn(t*21)),lean=.20+.1*sn(t*17),f=[V(46,0),V(-44,0)],h=[V(0,0),V(-46,26+16*sn(t*19))],head=0.,face="focus",turn=1)
        if k=="watch": return dict(hip=V(-14,134+br),lean=-.16,f=[V(26,0),V(-36,0)],h=[V(84,-50),V(-26,-86)],head=.05,face="smirk" if b<55.5 else "normal",turn=1)
        if k=="crouch": u=ss((b-57.)/.9); return dict(hip=V(-10*u,136-62*u),lean=.10+.52*u,f=[V(34,0),V(-34,0)],h=[V(84,-50)*(1-u)+V(66,-76)*u,V(-26,-86)],head=.1+.2*u,face="normal" if b<58 else "happy",turn=1)
        if k=="lift": u=ss((b-58.7)/.8); return dict(hip=V(-10*(1-u),74+62*u),lean=.62*(1-u),f=[V(34,0),V(-34,0)],h=[V(66,-76)*(1-u)+V(74,58)*u,V(-26,-86)*(1-u)+V(58,14)*u],head=.3*(1-u)-.25*u,face="happy",turn=1)
        u=ss((b-60)/.5); return dict(hip=V(0,136+br),lean=-.04,f=[V(40,0),V(-40,0)],h=[V(54,-62),V(72,72)],head=-.06,face="happy",turn=1 if b<60.1 else 0)
    def man(s,t):
        b=t/B; i=max(j for j,q in enumerate(s.M) if b>=q[0]); p=s.pose(s.M[i][1],t); a,u,hh=s.air(t); nm=s.M[i][1]
        if u>=0 and nm in("run","win"): q=min(1,min(u,1-u)*6); J=dict(f=[V(62,58),V(-66,44)],h=[V(54,66),V(-50,58)]); p=dict(p,f=[x*(1-q)+y*q for x,y in zip(p["f"],J["f"])],h=[x*(1-q)+y*q for x,y in zip(p["h"],J["h"])])
        if i and b-s.M[i][0]<.26:
            q=ss((b-s.M[i][0])/.26); o=s.pose(s.M[i-1][1],bt(s.M[i][0]-.001)); p=dict(p,hip=o["hip"]*(1-q)+p["hip"]*q,lean=o["lean"]*(1-q)+p["lean"]*q,f=[x*(1-q)+y*q for x,y in zip(o["f"],p["f"])],h=[x*(1-q)+y*q for x,y in zip(o["h"],p["h"])],head=o["head"]*(1-q)+p["head"]*q)
        sd=float(s.sf(t)); c=C(sd); an=slope(sd); fx=-1. if p.get("turn") or 60<=b<60.15 else 1.; 
        if p.get("turn") and nm=="stand" and b<41.5: fx=1.
        cn,sn=np.cos(an),np.sin(an); up=V(sn,-cn); fw=V(cn,sn)*fx; c=c+up*0-V(0,a); rot=0.
        for x,y,k in s.flip:
            if x<b<y: rot=2*PI*k*ss((b-x)/(y-x))
        g=lambda q:c+fw*q[0]+up*q[1]; hip=p["hip"]; 
        def turn(q):
            if not rot: return q
            d=q-hip-V(0,40); co,si=np.cos(-rot),np.sin(-rot); return hip+V(0,40)+V(d[0]*co-d[1]*si,d[0]*si+d[1]*co)
        sh=hip+TO*V(np.sin(p["lean"]),np.cos(p["lean"])); hd=sh+(HR+12)*V(np.sin(p["lean"]+p["head"]),np.cos(p["lean"]+p["head"])); o=dict(hip=g(turn(hip)),sh=g(turn(sh)),head=g(turn(hd)),face=p["face"],fx=fx,up=up,fw=fw,rot=rot*fx+an,back=p.get("back",0),legs=[],arms=[],c=c)
        for q in p["f"]: q=V(q[0],max(q[1],-60)+8); k,f=ik(hip,q,TH,SH_,1); o["legs"].append((g(turn(k)),g(turn(f)),q))
        tip=s.tip(t); 
        for j,q in enumerate(p["h"]):
            q=sh+q
            if j==0 and nm=="scribble": d=tip-g(sh); d=d/np.hypot(*d); w=g(sh)+d*96; e,f=ik(g(sh),w,UA,FA,1*fx); o["arms"].append((e,f)); continue
            e,f=ik(sh,q,UA,FA,-1); o["arms"].append((g(turn(e)),g(turn(f))))
        return o
    def tip(s,t):
        b=t/B
        if 17.1<=b<21.7: return C(min(float(s.sf(t))+255,S2+20))
        if 42.9<=b<47.2: return s.scr[int(np.clip((b-42.95)/4.1,0,.9999)*len(s.scr))]
        return None
    def drawn(s,t):
        """how far the line over the gap exists (arclength): he draws up to the top, then it runs ahead of him"""
        b=t/B
        if b<17.1: return CL
        return min(S2,max(float(s.sf(t))+255,0) if b<21.7 else float(s.sf(t))+255+(b-21.7)*1500)
    # ------------------------------------------------------------ the eraser
    def rubber(s,t):
        """position of its bottom centre, angle, squash, mood, and how far everything is erased"""
        b=t/B; z=float(s.z(t)[0]); w=430*z
        def hops(E,b,h):
            i=max([j for j,q in enumerate(E) if q[0]<=b] or [0]); b0,x0=E[i]; f=max(q[1] for q in E[:i+1])
            if i==len(E)-1 or b<b0+.45: u=b-b0; return V(x0-w/2+(7*np.sin(b*38) if .1<u<.45 else 0),0),.05*np.sin(b*38)*(u<.45),.20*np.exp(-u*5)*np.cos(u*13),f
            b1,x1=E[i+1]; u=(b-b0-.45)/(b1-b0-.45); u=np.clip(u,0,1); q=u**1.15; return V((x0+(x1-x0)*q)-w/2,-4*h*u*(1-u)**.8 if u<1 else 0),.22*np.sin(PI*2*u)*-1,-.08*np.sin(PI*u),f
        if b<16.45: return (*hops(s.E,b,300),"mad",z)
        if b<26.6:
            if b>=22.7:
                X0=C(float(s.sf(bt(22.7)))-430)[0]; X1=CL+1300; X2=C(float(s.sf(bt(26.6)))-430)[0]; u=ss((b-22.7)/.9); w_=ss((b-24.75)/1.85); X=(X0+(X1-X0)*u)*(1-w_)+X2*w_; sg=np.interp(X,[X0,CL+1640,CL+1860,X2],[D_[np.argmin(abs(P_[:,0]-X0))],CL+1690+80,float(np.interp(CL+1890,P_[-60:,0],D_[-60:])),float(s.sf(bt(26.6)))-430]); gy=np.interp(X,[X0,CL+1400,CL+1700,CL+2640],[C(float(s.sf(bt(22.7)))-430)[1],C(CL+1440)[1],-30,0]); return V(X,gy-14*abs(np.sin(b*9))),.12*np.sin(b*12.6)+.18*(1-u),.05*np.sin(b*25),sg,"mad",z
            f=s.E[-1][1]; sd=float(s.sf(t)); s0=f+(sd-430-f)*ss((b-16.45)/1.6) if b<18.1 else sd-430; c=C(s0); a=slope(s0); k=ss((b-16.45)/.8); return c+V(0,-30*np.sin(PI*np.clip((b-16.45)/1.6,0,1))),a+.20*np.sin(b*12.6)*k,.05*np.sin(b*25),s0+20 if b>18.1 else max(f,min(s0,CL)),"mad",z
        if b<28: f0=float(s.sf(bt(26.6)))-430; u=(b-26.6)/1.4; c=C(f0); x1=s.E2[0][1]-w/2; q_=CL+2640+(s.E2[0][1]-CL-2640)*max(0,u-.98); return V(c[0]+(x1-c[0])*u,c[1]*(1-u)-4*330*u*(1-u)),.3*np.sin(PI*u),-.08,CL+2300,"mad",z
        if b<47.9: q=hops(s.E2,b,250 if b<32.2 else 330); m="laugh" if 28.6<b<31.3 else "tired" if 40.6<b<46.8 else "mad"; return (*q,m,z)
        if b<55.5: u=(b-47.9)/7.6; k=int(np.clip(u*1.02,0,.999)*len(s.chew)); c=s.chew[k]; x0=s.E2[-1][1]-w/2; q=ss((b-47.9)/.5); cx_=min(c[0],SX-150-235*z); return V(x0*(1-q)+cx_*q,(c[1]+280*z)*q-60*np.sin(PI*q)),.5*np.sin(b*17),.08*np.sin(b*33),s.E2[-1][1],"greedy",z
        c=s.chew[-1]; x1=SX-118; u=np.clip((b-55.5)/.4,0,1); y=(c[1]+280*z)*(1-u*u); q=np.clip((b-56.35)/1.35,0,1); hop=abs(np.sin(PI*3*q)) if 0<q<1 else 0; return V(c[0]+(x1-c[0])*q,min(0,y)-34*hop),.1*np.sin(b*20)*(0<q<1),0.,s.E2[-1][1],"tiny",z
    # ------------------------------------------------------------ drawing
    def eff(s,t,d=1.5,l=17.): return skia.DiscretePathEffect.Make(l,d,int(t*9)%997)
    def doodle(s,c,x,k,sd,t,al=255):
        r=np.random.default_rng(sd); e=s.eff(t+sd); back=k in('house','tree','mush','flower'); al=al*(.50 if back else 1.); ln=pn(INK if not back else skia.Color(70,74,100),6 if back else 7.5,al,eff=e); F=lambda col,a=150:pn(skia.Color(*col),0,a*al/255,True); c.save(); c.translate(float(x),0)
        P=lambda p,f=None,cl=True:((c.save(),c.translate(5,4),c.drawPath(poly(p,cl),F(f)),c.restore()) if f else None,c.drawPath(poly(p,cl),ln))
        O=lambda x,y,q,f=None,w=None:((c.drawOval(skia.Rect.MakeXYWH(x-q+5,y-(w or q)+4,2*q,2*(w or q)),F(f)) if f else None),c.drawOval(skia.Rect.MakeXYWH(x-q,y-(w or q),2*q,2*(w or q)),ln))
        sw=3*np.sin(t*2+sd)
        if k=="house": P([(-130,0),(-130,-170),(130,-170),(130,0)],(255,226,150)); P([(-160,-165),(0,-290),(160,-165)],(240,110,90)); P([(-35,0),(-35,-95),(35,-95),(35,0)],(150,110,80)); P([(55,-140),(105,-140),(105,-92),(55,-92)],(150,210,250)); P([(70,-235),(70,-300),(100,-300),(100,-212)],None,False); [O(88+12*i+6*np.sin(t*2+i),-330-34*i,13+5*i) for i in range(3)]
        elif k=="tree": P([(-16,0),(-12,-130),(12,-130),(18,0)],(170,120,80)); [O(a+sw,-b,q,(140,205,110)) for a,b,q in((-48,165,55),(48,170,55),(0,235,68))]; c.drawPath(poly([(-60+sw,-170),(-40+sw,-190),(-25+sw,-165)]),pn(INK,4,al,eff=e))
        elif k=="rock": P([(-74,0),(-58,-46),(-14,-68),(38,-58),(70,-20),(76,0)],(190,190,200)); c.drawPath(poly([(-20,-40),(2,-24),(-4,-8)]),pn(INK,4,al,eff=e))
        elif k=="cactus": P([(-22,0),(-24,-110),(0,-132),(24,-110),(22,0)],(130,200,130)); P([(24,-50),(56,-50),(56,-92)],None,False); P([(-24,-36),(-54,-36),(-54,-76)],None,False); [c.drawPath(poly([(a,-q),(a+9,-q-7)]),pn(INK,4,al)) for a,q in((-8,40),(6,64),(-6,90))]
        elif k=="sign": P([(-96,0),(-96,-330)],None,False); P([(96,0),(96,-330)],None,False); P([(-120,-330),(120,-330),(120,-176),(-120,-176)],(250,220,110)); q=pn(INK,10,al,eff=e); c.drawPath(poly([(-60,-252),(50,-252)]),q); c.drawPath(poly([(18,-284),(54,-252),(18,-220)]),q)
        elif k=="car": P([(-170,-34),(-170,-84),(-96,-92),(-62,-146),(64,-146),(100,-92),(170,-80),(170,-34)],(120,180,250)); P([(-50,-132),(-4,-132),(-4,-94),(-76,-94)],(225,240,255)); P([(10,-132),(54,-132),(80,-94),(10,-94)],(225,240,255)); [O(a,-30,30,(90,90,100)) for a in(-100,100)]; O(160,-62,8,(255,230,120))
        elif k=="mush": P([(-14,0),(-12,-46),(12,-46),(14,0)],(250,240,220)); P([(-52,-44),(-40,-82),(0,-100),(40,-82),(52,-44)],(235,80,80)); [O(a,-q,7,(255,255,255)) for a,q in((-20,68),(14,76))]
        elif k=="flower": c.drawPath(poly([(0,0),(sw,-62)]),pn(skia.Color(70,150,80),6,al,eff=e)); [O(sw+17*np.cos(a),-70+17*np.sin(a),10,[(255,150,190),(255,200,90),(160,160,255)][sd%3]) for a in np.arange(5)*2*PI/5]; O(sw,-70,8,(255,220,90))
        elif k=="grass": [c.drawPath(poly([(a,0),(a+q,-26)]),pn(skia.Color(70,150,80),5,al,eff=e)) for a,q in((-40,-8),(-30,4),(-20,12),(30,-6),(42,8))]
        c.restore()
    def eraser(s,c,t,R=None):
        p,an,sq,f,m,z=R or s.rubber(t); w,h=430.,560.; c.save(); c.translate(*map(float,p)); c.scale(z*(1+sq),z*(1-sq)); c.translate(0,-h/2); c.rotate(float(np.degrees(an))); c.translate(0,h/2); e=s.eff(t,2.,24); q=skia.Path(); wr=20+90*(1-z); q.addRoundRect(skia.Rect.MakeLTRB(-w/2,-h,w/2,0),[46,46,46,46,wr,wr,wr,wr]); c.drawPath(q,pn(PINK,0,255,True)); c.save(); c.clipPath(q,True); c.drawRect(skia.Rect.MakeLTRB(w/2-58,-h,w/2,0),pn(PINKD,0,255,True)); c.drawRect(skia.Rect.MakeLTRB(-w/2,-h,w/2,-h+205),pn(BLUE,0,255,True)); c.drawRect(skia.Rect.MakeLTRB(-w/2,-h+150,w/2,-h+176),pn(skia.ColorWHITE,0,255,True)); c.drawRect(skia.Rect.MakeLTRB(w/2-58,-h,w/2,-h+205),pn(skia.Color(20,40,120),0,70,True)); r=np.random.default_rng(2); [c.drawCircle(float(r.uniform(-w/2,w/2)),float(r.uniform(-60,0)),float(r.uniform(8,26)),pn(skia.Color(120,110,125),0,46,True)) for _ in range(16)]; c.restore(); c.drawPath(q,pn(INK,13/max(z,.35)**.5,eff=e))
        L=pn(INK,15 if z>.2 else 30); wh=pn(skia.ColorWHITE,0,255,True); dk=pn(INK,0,255,True); ey=-h+282; lk=18
        big=1.35 if m=="tiny" else 1.
        for k in(-1,1): c.drawOval(skia.Rect.MakeXYWH(30+k*82-46*big,ey-52*big,92*big,104*big),wh); c.drawOval(skia.Rect.MakeXYWH(30+k*82-46*big,ey-52*big,92*big,104*big),pn(INK,11 if z>.2 else 24)); c.drawCircle(30+k*82+lk,ey+(8 if m!="tired" else 20),(21 if m!="tiny" else 34),dk)
        if m in("mad","greedy","laugh"): c.drawPath(poly([(-112,ey-96),(0,ey-44)]),pn(INK,22)); c.drawPath(poly([(172,ey-96),(62,ey-44)]),pn(INK,22))
        if m=="tired": c.drawPath(poly([(-110,ey-50),(-6,ey-78)]),L); c.drawPath(poly([(170,ey-50),(66,ey-78)]),L); [c.drawPath(poly([(w/2-10+i*26,ey-130+i*44),(w/2+6+i*26,ey-96+i*44)]),pn(skia.Color(90,170,240),14)) for i in range(2)]
        o=dict(mad=.5+.5*abs(np.sin(t*9)),greedy=.5+.5*abs(np.sin(t*26)),laugh=.4+.6*abs(np.sin(t*18)),tired=.35+.2*np.sin(t*12),tiny=.25)[m]; mo=skia.Path(); y=ey+100; mw=104 if m!="tiny" else 60; mo.addRoundRect(skia.Rect.MakeLTRB(30-mw,y,30+mw,y+34+88*o),30,30); c.drawPath(mo,pn(skia.Color(120,24,44),0,255,True))
        if m!="tiny": c.save(); c.clipPath(mo,True); [c.drawPath(poly([(30-mw+i*35,y-4),(30-mw+i*35+17,y+27),(30-mw+i*35+35,y-4)],True),wh) for i in range(6)]; [c.drawPath(poly([(30-mw+i*35,y+40+88*o),(30-mw+i*35+17,y+12+88*o),(30-mw+i*35+35,y+40+88*o)],True),wh) for i in range(6)]; c.restore()
        c.drawPath(mo,pn(INK,11 if z>.2 else 22)); c.restore()
    def pencil(s,c,a,b,t,cap=False):
        """from the flat end a to the tip b"""
        a,b=V(*a),V(*b); d=b-a; L=np.hypot(*d); u=d/L; n=V(-u[1],u[0]); w=15.; q=lambda f,k:a+u*f+n*w*k; c.drawPath(poly([q(0,-1),q(L-46,-1),q(L-46,1),q(0,1)],True),pn(skia.Color(255,196,46),0,255,True)); c.drawPath(poly([q(0,.3),q(L-46,.3),q(L-46,1),q(0,1)],True),pn(skia.Color(226,152,20),0,255,True)); c.drawPath(poly([q(L-46,-1),b,q(L-46,1)],True),pn(skia.Color(248,218,170),0,255,True)); c.drawPath(poly([q(L-15,-.33),b,q(L-15,.33)],True),pn(INK,0,255,True)); c.drawPath(poly([q(0,-1.05),q(26,-1.05),q(26,1.05),q(0,1.05)],True),pn(skia.Color(180,186,200),0,255,True)); c.drawPath(poly([q(0,-1),q(L-46,-1),b,q(L-46,1),q(0,1)],True),pn(INK,6,eff=s.eff(t,1.)))
    def figure(s,c,t,M):
        b=t/B; e=s.eff(t,1.3,15); L=pn(INK,19,eff=e); hv=s.penhold(t,M); far,near=(1,0)
        # scarf: follows where the neck was a moment ago
        nk=M["sh"]+(M["head"]-M["sh"])*.12; q=[]
        for i in range(9): u=max(t-i*.026,0) if t>.3 else t; p=s.neck(u); q.append(p+V(-M["fx"]*i*(7+2*(t<.3)),i*3.2+6*np.sin(t*11-i*.8)*(i/5)))
        for i in range(1,9): d=q[i]-q[i-1]; l=np.hypot(*d); q[i]=q[i-1]+d*min(1,15/max(l,1e-6))
        arm=lambda k:c.drawPath(poly([M["sh"]+(M["hip"]-M["sh"])*.08,*M["arms"][k]]),L)
        def leg(k):
            kn,f,_=M["legs"][k]
            if k==0 and b>=28.02:
                c.drawPath(poly([M["hip"],M["hip"]+(kn-M["hip"])*.92]),L); g=np.clip((b-30.4)/1.05,0,1)
                if g>0:
                    d=f-kn; l=np.hypot(*d); u=d/l; n=V(-u[1],u[0]); m=int(2+g*13); z=[kn]+[kn+u*l*(i+.5)/13+n*17*(1 if i%2 else -1) for i in range(min(m,13))]+([f] if g>=1 else []); c.drawPath(poly(z),pn(RED,11,eff=e))
                    if g>=1: c.drawPath(poly([f-n*26,f+n*26]),pn(RED,13))
                return
            c.drawPath(poly([M["hip"],kn,f,f+M["fw"]*20*(1 if k or b<28 else 1)+M["up"]*-1]),L)
        arm(far); hv and hv[2] and s.pencil(c,hv[0],hv[1],t); leg(1); leg(0); c.drawPath(poly([M["hip"],M["sh"],M["sh"]+(M["head"]-M["sh"])*.5]),L)
        c.drawPath(poly(q),pn(skia.Color(150,20,30),27)); c.drawPath(poly(q),pn(RED,20,eff=s.eff(t,1.,20)))
        hd=M["head"]; c.drawCircle(*map(float,hd),HR,pn(skia.ColorWHITE,0,255,True)); c.drawCircle(*map(float,hd),HR,pn(INK,13,eff=s.eff(t,1.1,20))); s.face(c,t,M)
        hv and not hv[2] and s.pencil(c,hv[0],hv[1],t); arm(near)
    def neck(s,t): m=s.man(t); return m["sh"]+(m["head"]-m["sh"])*.12
    def face(s,c,t,M):
        f=M["face"]; c.save(); c.translate(*map(float,M["head"])); c.rotate(float(np.degrees(M["rot"]))); c.scale(M["fx"]*(-1 if M["back"] else 1),1); dk=pn(INK,0,255,True); L=pn(INK,6); wh=pn(skia.ColorWHITE,0,255,True)
        E=[(6,-8),(27,-8)]
        if f in("scared","shock"):
            for x,y in E: c.drawOval(skia.Rect.MakeXYWH(x-10,y-15,20,28),wh); c.drawOval(skia.Rect.MakeXYWH(x-10,y-15,20,28),pn(INK,4.5)); c.drawCircle(x+3,y,4.2,dk)
            c.drawOval(skia.Rect.MakeXYWH(8,12,18,18 if f=="scared" else 23),dk)
        elif f=="happy": [c.drawArc(skia.Rect.MakeXYWH(x-8,y-7,16,16),180,180,False,L) for x,y in E]; p=skia.Path(); p.addArc(skia.Rect.MakeXYWH(0,-6,33,34),10,160); p.close(); c.drawPath(p,pn(skia.Color(150,30,44),0,255,True)); c.drawPath(p,pn(INK,5))
        elif f in("focus","run"): [c.drawCircle(x,y+2,5.5,dk) for x,y in E]; c.drawPath(poly([(-4,-25),(12,-19)]),L); c.drawPath(poly([(36,-25),(22,-19)]),L); c.drawPath(poly([(6,17),(27,17)]) if f=="run" else poly([(10,18),(18,14),(26,18)]),L)
        elif f=="idea": [c.drawCircle(x,y-2,7,dk) for x,y in E]; c.drawOval(skia.Rect.MakeXYWH(11,11,13,13),dk)
        elif f=="smirk": [c.drawPath(poly([(x-8,y-2),(x+8,y-2)]),L) for x,y in E]; [c.drawCircle(x+3,y+3,5,dk) for x,y in E]; c.drawPath(poly([(4,17),(18,19),(30,10)]),L)
        else: [c.drawCircle(x,y,5.8,dk) for x,y in E]; c.drawPath(poly([(8,16),(18,19),(27,16)]),L)
        c.restore()
    def penhold(s,t,M):
        """(flat end, tip, behind the body)"""
        b=t/B; L=300.
        if b<16.45: return None
        h=M["arms"][0][1]; tp=s.tip(t)
        if tp is not None: d=tp-h; n=np.hypot(*d); u=d/n; e=min(n,L*.86) if b<30 else n; tp=h+u*e; return h-u*(L-min(e,L*.8)),tp,False
        if 30.3<=b<31.6: k,f,_=M["legs"][0]; g=np.clip((b-30.4)/1.05,0,1); q=k+(f-k)*g; u=(q-h)/np.hypot(*(q-h)); return q-u*L,q,False
        if b>=59.3:
            k=ss((b-59.3)/.6) if b<60 else 1.; h=M["arms"][1][1]; g=ss((b-60)/.5); o_=s.pen0 if k<1 and hasattr(s,'pen0') else None; return h-V(0,1)*(175+70*g),h+V(0,1)*(125-70*g),False
        h=M["arms"][0][1]+(M["arms"][1][1]-M["arms"][0][1])*ss((b-56.9)/.7); u=M["fw"]*.55-M["up"]*.15 if b<40.3 else V(.12*M["fx"],1); u=u/np.hypot(*u); e=h+u*L*.45; e[1]=min(e[1],-3.); k=ss((b-40.3)/.4)
        return ((h-u*L*.5)*(1-k)+(e-u*L)*k,(h+u*L*.5)*(1-k)+e*k,b<40.3 or b>57.2) if b>=40.3 else (h-u*L*.5,h+u*L*.5,False)
    def cam(s,t):
        b=t/B; ks=[(0,-130,-190,1.04),(8,-85,-190,1.02),(16,-30,-190,1.02),(18,0,-150,.98),(21,30,-110,.95),(26,0,-170,.98),(28.3,-60,-190,1.14),(31,-70,-190,1.14),(32.8,-60,-130,.90),(39,-70,-130,.90),(41.,-330,-240,1.0),(43,-345,-255,1.0),(47,-335,-255,1.0),(49,-300,-260,1.06),(54.5,-270,-240,1.12),(56.2,-180,-110,1.75),(58.2,-110,-130,1.85),(60.,-30,-250,1.3),(61.4,-20,-235,1.2),(64,-20,-235,1.2)]; K=np.array(ks); q=[float(np.interp(0,[0],[0])+PchipInterpolator(K[:,0],K[:,i])(b)) for i in(1,2,3)]
        g=np.linspace(-.28,.28,9); k=np.exp(-(g/.17)**2); k/=k.sum(); m=sum((C(float(s.sf(max(0,t+d))))-V(0,s.air(max(0,t+d))[0]*.45))*w for d,w in zip(g,k)); z=q[2]; x,y=m[0]+q[0],m[1]+q[1]
        for a,_ in s.E+s.E2:
            u=t-bt(a)
            if 0<=u<.3: f=float(s.z(t)[0]); x+=14*f*np.sin(u*70)*(1-u/.3); y+=20*f*np.cos(u*64)*(1-u/.3)
        return x,y,z
    def paper(s,c,x,y,z,t):
        c.clear(PAPER); L=pn(skia.Color(120,170,230),2.4,110); st=78*z; o=(1215-(y)*z)%st; [c.drawLine(0,float(k),W,float(k),L) for k in np.arange(o-st,H+st,st)]; r=np.random.default_rng(1)
        # far doodles in blue pencil, they move slower
        e=s.eff(t,1.4,20); q=pn(skia.Color(110,150,215),6,120,eff=e); px=x*.35
        for i in range(-2,40):
            X=i*520-px%1e9+(i*137%200); 
            if not -400<X<W+400: continue
            Y=330+(i*211%330); k=i%4; c.save(); c.translate(float(X),float(Y))
            if k in(0,2): [c.drawCircle(a,b_,r_,q) for a,b_,r_ in((-46,8,34),(0,-12,46),(50,8,34))]
            elif k==1: c.drawCircle(0,0,52,q); [c.drawLine(float(70*np.cos(a)),float(70*np.sin(a)),float(96*np.cos(a)),float(96*np.sin(a)),q) for a in np.arange(8)*PI/4+t*.3]; c.drawCircle(-16,-8,4,q); c.drawCircle(16,-8,4,q); c.drawArc(skia.Rect.MakeXYWH(-20,-14,40,36),20,140,False,q)
            else: f=18*np.sin(t*9+i); [c.drawPath(poly([(a-34,b_-f),(a,b_),(a+34,b_-f)]),q) for a,b_ in((0,0),(90,44),(-60,70))]
            c.restore()
    def under(s,c,t,x0,x1):
        """small things under the ground"""
        q=pn(skia.Color(150,150,165),6,150,eff=s.eff(t,1.4,20))
        for i in range(int(x0//430)-1,int(x1//430)+2):
            X,Y=i*430+(i*97%160),150+(i*173%260); 
            if CL-90<X<CL+2760: continue
            k=i%5; c.save(); c.translate(float(X),float(Y))
            if k==0: c.drawPath(poly([(-60,0),(40,0)]),q); [c.drawCircle(a,b_,13,q) for a,b_ in((-66,-10),(-66,10),(48,-10),(48,10))]
            elif k==1: w=[(j*13-50,14*np.sin(j*.9+t*5)) for j in range(9)]; c.drawPath(poly(w),pn(skia.Color(240,150,150),13,170)); c.drawCircle(float(w[-1][0]),float(w[-1][1])-3,3,pn(INK,0,200,True))
            elif k==2: c.drawPath(poly([(-44,24),(-44,-16),(44,-16),(44,24)],True),q); c.drawPath(poly([(-44,-16),(-30,-42),(30,-42),(44,-16)]),q); c.drawCircle(0,0,8,q)
            elif k==3: [c.drawPath(poly([(a,b_),(a+26,b_-12),(a+44,b_+10),(a+14,b_+24)],True),q) for a,b_ in((-50,0),(20,30))]
            else: c.drawArc(skia.Rect.MakeXYWH(-46,-30,92,70),180,180,False,q); c.drawLine(-46,5,46,5,q); c.drawCircle(-14,-8,5,q); c.drawCircle(14,-8,5,q)
            c.restore()
    def world(s,c,t,R):
        b=t/B; x,y,z=s.cam(t); hw=W/2/z+60; f=R[3]; x0,x1=x-hw,x+hw; second=b>=26.6; e=s.eff(t,1.4,26); G=pn(INK,11,eff=e); s.under(c,t,x0,x1)
        def ground(a,b_,al=255):
            a,b_=max(a,x0),min(b_,x1)
            if b_>a: c.drawPath(poly([(a,0),(b_,0)]),pn(INK,11,al,eff=e)); [c.drawLine(float(k),14,float(k-18),38,pn(INK,4,al*.5)) for k in np.arange(np.ceil(a/46)*46,b_,46)]
        ground(-3000,CL,20); ground(max(-3000,f) if not second else 1e9,CL); ground(max(CL+2640,f) if second else CL+2640,1e6); 
        for X,k,sd in s.obj:
            if not x0-250<X<x1+250: continue
            fx=(1e9 if second else f) if X<CL else (f if b>=28 else -1e9)
            if fx>X-260: s.doodle(c,X,k,sd,t,16)
            if fx<X+260: c.save(); c.clipRect(skia.Rect.MakeLTRB(float(fx),-3000,1e7,3000)); s.doodle(c,X,k,sd,t); c.restore()
        # the cliffs and the line he draws
        if not second:
            [c.drawPath(poly(q),G) for q in([(CL,0),(CL-12,120),(CL+6,260),(CL-20,420),(CL-4,900)],)]
        c.drawPath(poly([(CL+2640,0),(CL+2652,140),(CL+2632,300),(CL+2650,900)]),G)
        d=s.drawn(t); a=max(CL,f)
        if d>CL+4 and a<S2 and not second:
            g=np.arange(CL,S2,14); q=[C(v) for v in g if v<=a]; len(q)>1 and c.drawPath(poly(q),pn(INK,11,18)); q=[C(v) for v in np.r_[a,g[(g>a)&(g<d)],d]] if d>a else []; len(q)>1 and c.drawPath(poly(q),pn(INK,12,eff=e))
        if 42.95<=b<56: 
            n=int(np.clip((b-42.95)/4.1,0,1)*len(s.scr)); 
            if n>3:
                c.saveLayer(None,None); c.drawPath(poly(s.scr[:n]),pn(INK,11,eff=s.eff(t,1.2,24)))
                if b>47.9:
                    u=(b-47.9)/7.6; k=int(np.clip(u*1.02,0,1)*len(s.chew)); q=pn(INK,150); q.setBlendMode(skia.BlendMode.kClear); k>2 and c.drawPath(poly(s.chew[:k]),q)
                    if u>.93: c.clear(skia.ColorTRANSPARENT)
                c.restore()
    def crumbs(s,c,t):
        ev=[(b,x,1.) for b,x in s.E+s.E2]+[(48.3+.45*i,None,.7) for i in range(16)]
        for j,(b,x,k) in enumerate(ev):
            u=t-bt(b)
            if not 0<u<1.1: continue
            z=float(s.z(bt(b))[0]); r=np.random.default_rng(j); p=V(x,0) if x is not None else s.rubber(bt(b))[0]
            for i in range(int(16*k)): a=r.uniform(.15,2.9); v=r.uniform(250,900)*(.4+z); X=p[0]-r.uniform(0,300*z)+np.cos(a)*v*u; Y=min(6.,p[1]-np.sin(a)*v*u+900*u*u); c.save(); c.translate(float(X),float(Y)); c.rotate(float(r.uniform(0,360)+u*300)); g=r.uniform(7,17)*(.5+z); c.drawRoundRect(skia.Rect.MakeXYWH(-g,-g*.4,2*g,g*.8),g*.4,g*.4,pn([PINK,PINKD,skia.Color(150,130,140)][i%3],0,255*min(1,(1.1-u)*3),True)); c.restore()
    def icon(s,c,t,M):
        b=t/B; p=M["head"]+V(0,-HR-58)
        if 41.9<b<43: k=min(1,(b-41.9)*8); k=k*(1+.25*np.sin(min(1,(b-41.9)*3)*PI)); c.save(); c.translate(*map(float,p)); c.scale(k,k); c.drawCircle(0,-26,32,pn(skia.Color(255,224,80),0,255,True)); c.drawCircle(0,-26,32,pn(INK,8)); c.drawPath(poly([(-12,8),(12,8),(10,24),(-10,24)],True),pn(INK,7)); [c.drawLine(float(50*np.cos(a)),float(-26+50*np.sin(a)),float(70*np.cos(a)),float(-26+70*np.sin(a)),pn(INK,7)) for a in np.linspace(PI,2*PI,5)]; c.restore()
        if 28.9<b<30.2: c.save(); c.translate(*map(float,p+V(10,-20))); L=pn(RED,12); c.drawLine(0,-50,0,-12,L); c.drawCircle(0,12,7,pn(RED,0,255,True)); c.restore()
        if 0<=b<1.0: [c.drawPath(poly([p+V(k*34,-4-10*abs(k)),p+V(k*52,-32-8*abs(k))]),pn(INK,8)) for k in(-1,0,1)]
    def picture(s,t):
        su=skia.Surface(W,H); c=su.getCanvas(); b=t/B; x,y,z=s.cam(t); s.paper(c,x,y,z,t); R=s.rubber(t); M=s.man(t); c.save(); c.translate(W/2,1215); c.scale(z,z); c.translate(-x,-y); s.world(c,t,R); held=b>=58.6
        if 16.45>b>9 or b<=9: X=float(s.sf(bt(16.5)))+88; s.pencil(c,(X,-292),(X,8),t)
        if not held and b<28: s.eraser(c,t,R)
        s.figure(c,t,M)
        if not held and b>=28: s.eraser(c,t,R)
        if held:
            h=M["arms"][0][1]; e=h-V(0,2); pe=s.penhold(t,M); u=ss((b-59.5)/.5); top=V(*pe[0])+V(0,8) if b>=59.3 else e; q=e*(1-u)+top*u; s.eraser(c,t,(q,0.,.15*np.exp(-max(0,b-60)*4)*np.cos((b-60)*20)*(b>60),0,"tiny",.085+.05*ss((b-60)/.4)))
            if 60<b<61.6: [c.drawLine(*map(float,q+V(np.cos(a),np.sin(a))*(60+40*(b-60))+V(0,-20)),*map(float,q+V(np.cos(a),np.sin(a))*(90+50*(b-60))+V(0,-20)),pn(skia.Color(255,190,40),9)) for a in np.arange(10)*PI/5]
        s.crumbs(c,t); s.icon(c,t,M); c.restore(); s.title(c); return su.toarray(colorType=skia.kRGBA_8888_ColorType)[:,:,:3]
    def title(s,c):
        if not hasattr(s,"tf"): s.tf=skia.Typeface.MakeFromFile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"assets","Poppins-Bold.ttf"))
        f=skia.Font(s.tf,70); L=s.st["title_lines"]; w=max(f.measureText(x) for x in L)+90; h=92*len(L)+46; c.save(); c.translate(W/2,118); c.rotate(-1.6); c.drawRect(skia.Rect.MakeXYWH(-w/2+7,9,w,h),pn(skia.Color(60,60,80),0,50,True)); c.drawRect(skia.Rect.MakeXYWH(-w/2,0,w,h),pn(skia.Color(255,236,120),0,255,True)); c.drawRect(skia.Rect.MakeXYWH(-80,-24,160,46),pn(skia.Color(200,215,235),0,190,True)); [c.drawString(x,-f.measureText(x)/2,86+92*i,f,pn(INK,0,255,True)) for i,x in enumerate(L)]; c.restore()
    def setup(s,*a,**k): s.first=s.picture(0.)
    def frame(s,t):
        if not hasattr(s,"first"): s.setup()
        b=t/B; im=s.picture(t)
        if b<=61.6: return im
        u=np.clip((b-61.6)/2.25,0,1); u=u*u*(3-2*u); xf=W*(1-u)+(-460)*u; su=skia.Surface(W,H); c=su.getCanvas(); q=lambda a:skia.Image.fromarray(np.ascontiguousarray(np.dstack([a,np.full(a.shape[:2],255,np.uint8)])),colorType=skia.kRGBA_8888_ColorType); c.drawImage(q(s.first),0,0); sl=130*np.sin(PI*u)      # the page turns
        F=poly([(-10,-10),(xf+sl,-10),(xf-sl,H+10),(-10,H+10)],True); g=skia.Paint(Shader=skia.GradientShader.MakeLinear([(xf,0),(xf+230,0)],[skia.Color(0,0,0,120),skia.Color(0,0,0,0)])); c.drawRect(skia.Rect.MakeLTRB(xf-sl,0,xf+240+sl,H),g) if u>0 else None; c.save(); c.clipPath(F,True); c.drawImage(q(im),0,0); c.restore(); bw=min(W-xf,W*.62)*(.35+.65*np.sin(PI*min(1,u*.9+.1))); bk=poly([(xf+sl,-10),(xf+sl-bw,-10),(xf-sl-bw*.94,H+10),(xf-sl,H+10)],True); c.drawPath(bk,skia.Paint(AntiAlias=True,Shader=skia.GradientShader.MakeLinear([(xf-bw,0),(xf,0)],[skia.Color(246,243,232),skia.Color(206,203,196)]))); c.drawPath(bk,pn(skia.Color(150,150,160),3)); return su.toarray(colorType=skia.kRGBA_8888_ColorType)[:,:,:3]
    def clash(s,t):
        """how deep he sticks in the eraser, the obstacles or the ground (pixels / 100)"""
        b=t/B; M=s.man(t); Q=[]; seg=lambda p,q,w=9:[(p+(q-p)*k,w) for k in np.linspace(0,1,6)]
        for k,(kn,f,_) in enumerate(M["legs"]): Q+=seg(M["hip"],kn)+([] if k==0 and 28<=b<31.5 else seg(kn,f))
        for e,f in M["arms"]: Q+=seg(M["sh"],e)+seg(e,f)
        Q+=seg(M["hip"],M["sh"])+[(M["head"],HR)]; o={}
        if b<58.5 and not 27.9<b<28.9:
            p,an,sq,_,m,z=s.rubber(t); w,h=215*z*(1+sq),560*z*(1-sq); c=p-V(0,h/2); co,si=np.cos(-an),np.sin(-an); d=-1e9
            for q,r in Q: v=q-c; v=V(v[0]*co-v[1]*si,v[0]*si+v[1]*co); d=max(d,min(w-abs(v[0]),h/2-abs(v[1]))+r*.9)
            o["man_eraser"]=max(0,d/100)
        for X,k,_ in s.obj:
            for a,y0,y1 in dict(rock=[(-66,-50,0)],cactus=[(-46,-112,0)],car=[(-160,-80,-10),(-70,-140,-80)],sign=[(-118,-328,-178)],tree=[(-96,-300,-112),(-14,-112,0)],house=[(-130,-170,0),(-90,-230,-170),(-30,-285,-230)],mush=[(-50,-98,0)],flower=[(-26,-94,0)]).get(k,[]):
                d=max([min(-a-abs(q[0]-X),q[1]-y0,y1-q[1])+r*.6 for q,r in Q]); o["man_"+k]=max(o.get("man_"+k,0),max(0,d/100))
        H_=dict(tree=100,house=160,rock=75,cactus=58,sign=120,car=170,mush=52,flower=28,grass=44); G=sorted(s.obj); o['two_objects']=max([0]+[H_[a[1]]+H_[c[1]]-(c[0]-a[0]) for a,c in zip(G,G[1:])])/100
        if b<17 or b>27: o["man_ground"]=max(0,max(q[1]+r-9-9 for q,r in Q if r<20)/100)
        return o
    # ------------------------------------------------------------ the Can-Can
    def music(s):
        o=A.Score(s.dur); M=S_.mallet; C_,D,E,F,G,Aa,Bb,Cc=72,74,76,77,79,81,83,84; e=B/2
        a=[(C_,4),(D,1),(F,1),(E,1),(D,1),(G,2),(G,2),(G,1),(Aa,1),(E,1),(F,1),(D,2),(D,2),(D,1),(F,1),(E,1),(D,1)]; T1=a+[(C_,1),(Cc,1),(Bb,1),(Aa,1),(G,1),(F,1),(E,1),(D,1)]; T2=a+[(C_,1),(G,1),(D,1),(E,1),(C_,2),(C_+12,2)]
        ch=[(48,(60,64,67)),(43,(59,62,65)),(48,(60,64,67)),(48,(60,64,67)),(43,(59,62,65)),(43,(59,62,65)),(48,(60,64,67)),(43,(59,62,65))]
        def phrase(b0,T,k,up=0,to=99):
            t=bt(b0); i=0
            for p,l in T:
                if (t/B)<to-.01: o.add(t,M(p+up,.3+.2*l),.60,.15); o.add(t,pluck(p+up,.2+.16*l),.44,-.2); k>=1 and o.add(t,S_.brass(p+up-12,min(.3,l*e)),.11); k>=2 and o.add(t,S_.box_(p+up+12,.4),.13)
                t+=l*e
            for j in range(16):
                q=bt(b0+j)
                if b0+j>=to-.01: break
                r,c=ch[j//2]; o.add(q,S_.sub(r+up-12 if j%2==0 else r+up-5,B*.5),.38); o.add(q,A.drum_kick(j,1.1),.36); [o.add(q+e,pluck(x+up,.15),.17) for x in c]; [o.add(q+e,A.inst_stab(A.hz(x+up),.16),.16) for x in c]; o.add(q+e,A.drum_snare(j),.17+.03*k); o.add(q+e,A.drum_hat(j),.28)
                if k>=2: [o.add(q+e*h,A.drum_hat(j*3+int(h*2)),.22) for h in(.5,1.5)]
            o.add(bt(b0),cym(1.6),.22+.05*k)
        phrase(0,T1,0); phrase(16,T2,1); phrase(32,T1,1,0,40.3); 
        for i,m in enumerate((60,63,66,69)): o.add(bt(41+.25*i),M(m,.3),.3)
        [o.add(bt(43+.25*i),M(60+(i*5)%12+i//3,.2),.34) for i in range(17)]; [o.add(bt(43+i),A.drum_tom(70+8*i),.4) for i in range(5)]; phrase(48,T1,2,2,55.4)
        for i,m in enumerate((72,76,79)): o.add(bt(58.6+.25*i),pluck(m,.3),.5)
        [o.add(bt(60),S_.brass(m,1.2),.20) for m in(48,60,64,67,72,76)]; o.add(bt(60),A.drum_kick(1,1.3),.6); o.add(bt(60),cym(2.),.4)
        [o.add(bt(62.1),S_.pad(m,bt(1.9),420),.10) for m in(36,37,43)]; o.add(bt(62.2),A.sfx_riser(bt(1.7)),.10) if A.sfx_riser(1.).ndim==1 else None
        return A.reverb(o.buf,1.1,.10)[:int(s.dur*SR)]
def tap(s,z=1.,**k): t=tt(.09); return bp(N(s,len(t)),500,2600)*np.exp(-t*75)+.9*np.sin(phase(190/z*np.exp(-t*12)))*np.exp(-t*42)
def slam(s,**k): t=tt(.8); return 1.6*np.sin(phase(46+110*np.exp(-t*22)))*np.exp(-t*7)+lp(N(s,len(t)),700)*np.exp(-t*16)*1.2+.5*np.sin(phase(230*np.exp(-t*7)+20*np.sin(PI2*30*t)))*np.exp(-t*14)
def rub(s,dur=.3,f=1.,**k): t=tt(dur); g=.5+.5*np.abs(np.sin(PI2*9*t)); return (bp(N(s,len(t)),700*f,3000*f)*g+.35*np.sin(phase(620*f+240*np.sin(PI2*9*t)))*g)*np.sin(PI*np.clip(t/dur,0,1))**.5
def pencil_s(s,dur=1.,fast=0,**k): t=tt(dur); r=17 if fast else 7; g=np.abs(np.sin(PI2*r/2*t+1.5*np.sin(PI2*1.7*t)))**.6; return (bp(N(s,len(t)),1800,7500)+.4*bp(N(s+1,len(t)),500,1500))*g*np.clip(t*20,0,1)*np.clip((dur-t)*12,0,1)
def zip_(s,dur=.6,**k): t=tt(dur); u=t/dur; return (bp(N(s,len(t)),900,4200)*.7+.5*np.sin(phase(330+760*u+25*np.sin(PI2*18*t))))*np.sin(PI*np.clip(u,0,1))**.6
def squeak(s,f=1.,**k): t=tt(.16); u=t/.16; return np.sin(phase(f*(1500+1300*np.sin(PI*u))))*np.sin(PI*u)**.7+.3*np.sin(phase(2*f*(1500+1300*np.sin(PI*u))))*np.sin(PI*u)
def ding2(s,**k): t=tt(1.1); return sum(np.sin(PI2*f*t)*np.exp(-t*d)*g for f,d,g in((1568,4,1),(3136,7,.5),(4720,11,.3)))
def page(s,**k): t=tt(.95); u=t/.95; return bp(N(s,len(t)),500,2200)*np.sin(PI*u)**2*1.2+bp(N(s+1,len(t)),2000,8500)*(np.exp(-((u-.25)/.1)**2)+np.exp(-((u-.75)/.08)**2))
def growl2(s,**k): return S_.beast(s,.7,58,.7)
SND={**SN0,**dict(tap=tap,slam=slam,rub=rub,pencil=pencil_s,zip=zip_,squeak=squeak,ding2=ding2,page=page,growl2=growl2)}
