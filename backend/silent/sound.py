"""Sound for the silent films: every noise and every note is made here. Foley follows the picture; the music follows the story (cute, tension, feast, threat, silence, lullaby)."""
import numpy as np
from engine import audio as A
SR=A.SR; tt=lambda d:np.arange(int(d*SR))/SR; PI2=2*np.pi
N=lambda s,n:np.random.default_rng(abs(int(s*1000))%2**31).normal(size=n); lp,hp,bp=A.lowpass,A.highpass,A.bandpass
def put(o,t,x,g=1.): i=int(t*SR); n=min(len(x),len(o)-i); o[i:i+n]+=x[:n]*g
def phase(f): return PI2*np.cumsum(f)/SR
def crunch(s,z=.5,kind="oak",**k):
    o=np.zeros(int(.5*SR)); r=np.random.default_rng(int(s*100)); stone=kind in("stone","pickaxe","diamond","gold"); soft=kind in("grass","dirt","hay","cake"); lo,hi=(900,6500) if soft else (700,5200) if stone else (380,3600)
    for i,a in enumerate([0,.022,.05,.085,.15,.22,.30][:7 if not soft else 5]): n=int(r.uniform(.03,.09)*SR); put(o,a+r.uniform(0,.01),bp(N(s+i,n),lo,hi)*np.exp(-np.arange(n)/SR*r.uniform(40,80)),[1,.8,.7,.6,.45,.35,.3][i]*1.6)
    t=tt(.2); put(o,0,np.sin(phase((210-70*min(z,2)/2)*np.exp(-t*9)))*np.exp(-t*26),.9)
    if stone: t=tt(.4); put(o,.01,sum(np.sin(PI2*f*t)*np.exp(-t*d) for f,d in((1870,16),(2930,22),(4410,30)))*.22)
    return np.tanh(o*1.6)
def bigcrunch(s,z=2.,**k):
    o=np.zeros(int(1.5*SR)); r=np.random.default_rng(int(s*10)); t=tt(.7); put(o,0,np.sin(phase(38+95*np.exp(-t*16)))*np.exp(-t*5),1.5)
    for i in range(34): a=r.beta(1.1,3.2)*1.1; n=int(r.uniform(.025,.11)*SR); f=r.uniform(260,1500); put(o,a,bp(N(s+i*.37,n),f,f*3.2)*np.exp(-np.arange(n)/SR*r.uniform(28,75)),r.uniform(.4,1.3)*np.exp(-a*1.7)*1.7)
    n=int(1.2*SR); put(o,.02,lp(N(s+5,n),500)*np.exp(-np.arange(n)/SR*4.5),1.3); return np.tanh(o*1.4)
def gulp(s,z=.5,**k):
    q=1/(.65+.35*z); o=np.zeros(int(.6*SR)); 
    for a,f,g in((0,300*q,1.),(.15,210*q,.75)): t=tt(.16); put(o,a,np.sin(phase(f*(1+.9*np.sin(np.pi*t/.16))-f*.5*t/.16))*np.sin(np.pi*t/.16)**.7,g); put(o,a+.02,lp(N(s+a,len(t)),900)*np.sin(np.pi*t/.16)**2,.35*g)
    return o
def grow(s,z=.5,**k):
    t=tt(.42); q=1/(.55+.5*z); f=(260+420*A.np.clip(t/.26,0,1)**1.6)*q*(1+.035*np.sin(PI2*17*t)); x=(np.sin(phase(f))+.35*np.sin(phase(2*f))+.12*np.sin(phase(3*f)))*np.clip(t*60,0,1)*np.exp(-np.clip(t-.22,0,None)*16); o=np.zeros(int(.6*SR)); put(o,0,x); p=tt(.05); put(o,.235,np.sin(phase(900*q*np.exp(-p*25)))*np.exp(-p*60),1.1); return o
def formant(src,F): return sum(bp(src,max(60,f*.86),f*1.16)*g for f,g in F)
def chirp(s,z=.3,ask=0,**k):
    d=.42 if ask else .30; t=tt(d); u=t/d; b=620/(.7+.9*z); f=b*((.85+.55*u**1.4) if ask else (1+.38*np.sin(np.pi*min(1,1)*u)-.15*u))*(1+.03*np.sin(PI2*13*t)); p=phase(f); src=sum(np.sin(n*p)/n for n in range(1,9)); q=1/(.9+.25*z); x=formant(src,((850*q,1.),(1900*q,.8),(3100*q,.35)))+.5*np.sin(p); return x*np.sin(np.pi*np.clip(u*1.02,0,1))**.6
def purr(s,dur=1.5,**k):
    t=tt(dur); a=.5+.5*np.sign(np.sin(PI2*25*t))*np.abs(np.sin(PI2*25*t))**.5; br=.65+.35*np.sin(PI2*.9*t); return (lp(N(s,len(t)),420)*2.4+.5*np.sin(PI2*78*t)+.3*np.sin(PI2*156*t))*a*br*np.clip(t*5,0,1)*np.clip((dur-t)*4,0,1)
def cloth(s,**k): t=tt(.24); return bp(N(s,len(t)),600,3600)*np.sin(np.pi*t/.24)**2
def hop(s,z=.4,**k): t=tt(.16); return bp(N(s,len(t)),500,4200)*np.exp(-t*40)+.8*np.sin(phase(150*np.exp(-t*12)))*np.exp(-t*34)
def run(s,n=4,**k):
    o=np.zeros(int((n*.31+.3)*SR))
    for i in range(n): t=tt(.13); put(o,i*.31,bp(N(s+i,len(t)),700,5200)*np.exp(-t*36)*(1 if i%2 else .8)+.4*np.sin(PI2*95*t)*np.exp(-t*45)); put(o,i*.31+.045,bp(N(s+i+.5,len(t)),1500,7000)*np.exp(-t*50),.35)
    return o
def stomp(s,z=3.,**k): t=tt(1.1); return 1.5*np.sin(phase(34+70*np.exp(-t*18)))*np.exp(-t*5.5)+lp(N(s,len(t)),240)*np.exp(-t*6)*2.+bp(N(s+1,len(t)),500,3000)*np.exp(-t*22)*.6
def suck(s,dur=1.,**k):
    n=int(dur*SR); t=np.arange(n)/SR; u=t/dur; x=N(s,n); B=6; o=np.zeros(n); e=u**2.2*np.clip((1-u)*40,0,1)
    for i in range(B): f=260*2**(i*.62); o+=bp(x,f,f*1.7)*np.exp(-((u*B-i)/1.25)**2)
    return (o*1.5+.35*np.sin(phase(90+420*u**2)))*e
def beast(s,dur,f0,rough):
    t=tt(dur); u=t/dur; f=f0*(1+.55*np.sin(np.pi*np.clip(u*1.25,0,1)))*(1+.05*np.sin(PI2*7*t)); p=phase(f); src=np.tanh(2.8*(np.sin(p)+.8*np.sin(.5*p)+.6*np.sin(2.01*p)+.45*np.sin(3.03*p))); am=1-rough*(.5+.5*np.sin(PI2*(27+6*np.sin(PI2*1.3*t))*t)); x=formant(src,((240,1.3),(520,1.1),(1050,.7),(2300,.3)))*am+lp(src,160)*.8+bp(N(s,len(t)),300,2600)*.35*am; return x*np.clip(t*9,0,1)*np.clip((1-u)*3.5,0,1)**1.3
def roar(s,z=3.,dur=1.4,**k): return A.reverb(A.stereo(beast(s,dur+.3,64,.55)),1.3,.22)
def growl(s,z=3.,**k): return beast(s,1.5,40,.8)*.9
def hiss(s,dur=1.2,**k): t=tt(dur); return hp(N(s,len(t)),3800)*(.5+.5*np.clip(t/dur,0,1))*np.clip(t*12,0,1)*np.clip((dur-t)*18,0,1)+.35*bp(N(s+1,len(t)),900,2400)*(np.random.default_rng(3).random(len(t))>.995)*9
def rumblebelly(s,dur=.8,**k):
    o=np.zeros(int((dur+.3)*SR)); r=np.random.default_rng(5)
    for i in range(9): a=i*dur/9+r.uniform(0,.03); t=tt(r.uniform(.08,.17)); f=r.uniform(80,190); put(o,a,np.sin(phase(f*(1+.8*t/t[-1])))*np.sin(np.pi*t/t[-1]),.6+.05*i)
    t=tt(dur+.2); put(o,0,lp(N(s,len(t)),110)*2.2*(t/t[-1])); return o
def boom(s,**k): x=A.sfx_explosion(int(s*10)); x=x if x.ndim==1 else x.mean(1); t=np.arange(len(x))/SR; y=lp(x,420)*1.6; n=min(len(t),int(1.5*SR)); y[:n]+=1.3*np.sin(phase(30+75*np.exp(-t[:n]*9)))*np.exp(-t[:n]*3.2); return y
def burp(s,**k):
    d=1.05; t=tt(d); u=t/d; f=(118-52*u)*(1+.06*np.sin(PI2*9*t)+.05*lp(N(s,len(t)),30)*6); p=phase(f); src=np.tanh(3*np.sin(p)+1.6*np.sin(.5*p+.4)); am=.62+.38*np.sin(PI2*21*t); w=.5+.5*np.sin(np.pi*u); x=formant(src,((430,1.3),(760,1.),(1500,.35)))*am+bp(N(s+1,len(t)),300,1500)*.18*w; return x*np.clip(t*22,0,1)*np.clip((1-u)*5,0,1)
def deflate(s,**k): t=tt(.62); u=t/.62; f=1250*np.exp(-u*2.0)*(1+.05*np.sin(PI2*19*t)); return (np.sin(phase(f))*.7+.25*np.sin(phase(2*f))+hp(N(s,len(t)),2500)*.22)*np.clip(t*40,0,1)*(1-u)**.5
def bell(s,**k): return A.reverb(A.stereo(sum(A.inst_bell(A.hz(m),2.5)*g for m,g in((76,1),(83,.6),(88,.4)))),2.2,.4)
def crickets(s,dur=9.,n=10.,**k):
    d=min(dur,12.); o=np.zeros(int(d*SR)); r=np.random.default_rng(8)
    for v in(4300,4750,5150):
        a=r.uniform(0,.4)
        while a<d-.3:
            for j in range(3): t=tt(.035); put(o,a+j*.05,np.sin(PI2*v*t)*np.sin(np.pi*t/.035),.5)
            a+=r.uniform(.32,.62)
    return o*np.clip(np.arange(len(o))/SR/1.5,0,1)
def heart(s,**k): t=tt(.5); o=np.sin(phase(42+40*np.exp(-t*30)))*np.exp(-t*13); put(o,.17,(np.sin(phase(38+34*np.exp(-t*30)))*np.exp(-t*14)),.7); return o
def whoosh(s,dur=.45,**k): x=A.sfx_whoosh(dur,int(s)); return x
MAP={k:v for k,v in globals().items() if k in "crunch bigcrunch gulp grow chirp purr cloth hop run stomp suck roar growl hiss rumblebelly boom burp deflate bell crickets heart whoosh".split()}
# ------------------------------------------------------------------ music
def mallet(m,d=.9): f=A.hz(m); t=tt(d); return (np.sin(PI2*f*t)+.32*np.sin(PI2*3.93*f*t)*np.exp(-t*16)+.10*np.sin(PI2*9.2*f*t)*np.exp(-t*40))*np.exp(-t*(5+f/260))*np.clip(t*900,0,1)
def box_(m,d=2.4): f=A.hz(m); t=tt(d); return (np.sin(PI2*f*t)+.25*np.sin(PI2*2*f*t)*np.exp(-t*3)+.12*np.sin(PI2*5.4*f*t)*np.exp(-t*12))*np.exp(-t*2.3)*np.clip(t*700,0,1)
def sub(m,d): f=A.hz(m); t=tt(d); return np.tanh(1.5*np.sin(PI2*f*t)+.25*np.sin(PI2*2*f*t))*np.clip(t*60,0,1)*np.clip((d-t)*9,0,1)
def pad(m,d,c=1100): f=A.hz(m); t=tt(d); x=sum(np.sin(PI2*f*k*q*t+k)/k for k in range(1,7) for q in(.997,1.004)); return lp(x,c)*np.clip(t/(d*.25),0,1)*np.clip((d-t)/(d*.3),0,1)
def brass(m,d): f=A.hz(m); t=tt(d); x=sum(np.sin(PI2*f*k*q*t)/k for k in range(1,14) for q in(.994,1.,1.006)); return np.tanh(lp(x,500+900*1)*1.2)*np.clip(t*28,0,1)*np.exp(-t*2.2)*np.clip((d-t)*9,0,1)
def music(f):
    E=[(a,b,n) for a,b,n in f.ends.values()]; o=A.Score(f.dur); at=lambda n,d=None:next((x for x in E if x[2]==n),d)
    def cute(t0,t1,half=False,soft=1.):                              # little marimba tune over warm chords
        b=60/104*(2 if half else 1); ch=[(60,64,67),(57,60,64),(53,57,60),(55,59,62)]; tune=[76,None,79,76,None,74,72,None,76,None,72,69,None,72,None,None,77,None,76,74,None,72,69,None,74,None,71,74,None,79,None,None]; k=0; t=t0
        while t<t1-.05:
            c=ch[(k//8)%4]; m=tune[k%32]; P=box_ if half else mallet
            if m: o.add(t,P(m),.30*soft,.2)
            if not half:
                if k%4==0: o.add(t,sub(c[0]-24,b*.9),.34*soft)
                if k%4==2: [o.add(t,mallet(x,.4),.13*soft,-.3) for x in c]
                if k%2==1: o.add(t,hp(N(k,int(.05*SR)),6500)*np.exp(-np.arange(int(.05*SR))/SR*90),.05)
            elif k%2==0: o.add(t,box_(c[(k//2)%3]+12),.14*soft,-.3)
            if k%8==0: [o.add(t,pad(x-(0 if half else 12),b*4.4),.035*soft if not half else .05*soft) for x in c]
            k+=1; t+=b/2
    def feast(t0,t1,hits):                                              # heavy, funny, unstoppable: layers join with each bite
        b=60/132; n=int((t1-t0)/b); rt=[33,33,36,31,33,33,29,32]
        for k in range(n):
            t=t0+k*b; lv=sum(h<=t for h in hits); m=rt[(k//4)%8]; o.add(t,sub(m,b*.5),.46); o.add(t+b*.5,sub(m+(12 if k%4==3 else 0),b*.4),.34)
            if k%2==0: o.add(t,A.drum_kick(k,1.1),.42)
            if k%2==1 and lv>=1: o.add(t,A.drum_snare(k),.24)
            if lv>=1: [o.add(t+j*b/2,A.drum_hat(k*2+j),.34) for j in(0,1)]
            if k%4==0 and lv>=1: [o.add(t,brass(m+x,b*1.6),.10+.015*lv) for x in(12,19,24)]
            if k%8==6 and lv>=2: [o.add(t,brass(m+x,b*.8),.12) for x in(13,20,25)]
            if lv>=2: o.add(t+b*.25,mallet(m+[36,39,43,48][k%4],.3),.13,.3*(-1)**k)
            if lv>=3: o.add(t,A.drum_tom(70+12*(k%3)),.26)
    a=at("notice_house"); h=at("eat_house"); tu=at("turn"); tnt=at("feed_tnt"); bo=at("boom"); pk=at("walk_up",at("pick_up")); ni=at("night"); mo=at("eat_moon")
    cute(.0,(a or h or (f.dur,))[0]+.1)
    if a:
        for k in range(int((a[1]-a[0])/.2885)): o.add(a[0]+.3+k*.2885,sub(33,.2),.20+.03*k); o.add(a[0]+.3+k*.2885,mallet(57+[0,3,6,3][k%4],.3),.12+.01*k,.3)
        r=A.sfx_riser(a[1]-a[0]); o.add(a[0],A.stereo(r) if r.ndim==1 else r,.10)
    if h: feast(h[0],h[1],[x[0] for x in f.hb])
    if tu:
        e=tnt[0] if tnt else tu[1]+1.7; [o.add(tu[0],pad(m,e-tu[0]+.4,500),.10) for m in(33,34,45)]; o.add(tu[0],sub(28,min(3.,e-tu[0])),.35)
        for q in(tu[0]+.75+.97,tu[1]-.3): [o.add(q,brass(m,1.2),.16) for m in(33,34,45)]
    if tnt:
        for k in range(8): o.add(tnt[0]+k*.13,mallet(69+k,.25),.10+.012*k)
        t=tnt[0]; [o.add(t,pad(m,1.3,900),.05) for m in(57,60,63)]
    if pk: cute(pk[0]-.55,(mo[0] if mo else f.dur),True)
    if mo:
        m=mo[0]+1.4; o.add(mo[0]+.1,pad(45,1.4,700),.08); o.add(mo[0]+.1,pad(51,1.4,900),.05); [o.add(m+1.45,x,g) for x,g in((sub(29,1.3),.4),(pad(41,1.4,500),.09),(pad(47,1.4,700),.06))]; o.add(m+1.5,box_(83,1.2),.12)
    return A.reverb(o.buf,1.5,.16)[:int(f.dur*SR)]
def mix(f,out):
    n=int(f.dur*SR); M=f.music() if callable(getattr(f,'music',None)) else music(f); S=np.zeros((n,2)); t=np.arange(n)/SR; db=lambda x:10**(x/20)
    nt=next((a for a,_,k in f.ends.values() if k=="night"),f.dur)     # air: a little wind, birds by day
    w=lp(N(1,n),420)*(.6+.4*np.sin(PI2*.13*t))*.5; S+=A.stereo(w/np.abs(w).max(),width=.6)*db(-30); r=np.random.default_rng(12); q=.8
    while q<nt-1.5:
        b=r.uniform(2600,4200); u=tt(.09); 
        for j in range(int(r.integers(2,5))): x=np.sin(phase(b*(1+.18*np.sin(np.pi*u/.09)*r.choice([-1,1]))))*np.sin(np.pi*u/.09)**2; i=int((q+j*.13)*SR); k=min(len(x),n-i); S[i:i+k]+=A.stereo(x[:k],r.uniform(-.7,.7))*db(-33)
        q+=r.uniform(1.6,3.6)
    for a,name,g,k in f.sfx:
        x=(getattr(f,'SOUNDS',{}).get(name) or MAP[name])(a+1,**k); x=x if x.ndim==2 else A.stereo(x); x=x/(np.abs(x).max()+1e-9)*db(g); i=int(a*SR); m=min(len(x),n-i)
        if m>0: S[i:i+m]+=x[:m]
    e=A.envelope(S,.005,.22); duck=1-.55*np.clip(e*1.5,0,1); cut=np.ones(n)                # music steps back for the big noises and stops dead for the best jokes
    for a,b,k in f.ends.values():
        if k=="boom": cut*=np.interp(t,[a-.02,a+.05,b-.25,b+.1],[1,0,0,1])
        if k=="eat_moon": cut*=np.interp(t,[a+1.38,a+1.42,a+2.7,a+2.75],[1,0,0,1])
        if k=="roar": cut*=np.interp(t,[a,a+.1,b-.3,b],[1,.35,.35,1])
    for a,b,lv in getattr(f,'quiet',[]): cut*=np.interp(t,[a-.02,a+.04,b-.04,b],[1,lv,lv,1])
    X=S*.95+M/(np.abs(M).max()+1e-9)*db(-4.5)*(duck*cut)[:,None]; X=np.tanh(X*1.15)/np.tanh(1.15); X*=.92/np.abs(X).max(); k=int(.12*SR); X[-k:]*=np.linspace(1,0,k)[:,None]; A.write_wav(out,X)
