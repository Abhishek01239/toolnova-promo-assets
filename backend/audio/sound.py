"""Agent 8: every sound is synthesised here and placed at the time of a gameplay event."""
import numpy as np
from engine import audio as A
SR=A.SR; tt=lambda d:np.arange(int(d*SR))/SR; N=lambda s,n:np.random.default_rng(abs(int(s))).normal(size=n)
def hit(s=0,f=190,k=42): t=tt(.15); return A.stereo(np.sin(2*np.pi*f*t)*np.exp(-t*k)+A.lowpass(N(s,len(t)),1600)*np.exp(-t*55))
def brk(s=0): return A.stereo(sum(np.pad(A.bandpass(N(s+i,2600),250,2600)*np.exp(-np.arange(2600)/600),(i*1700,(3-i)*1700)) for i in range(4)))
def pop(s=0): t=tt(.1); return A.stereo(np.sin(2*np.pi*(480+4000*t)*t)*np.exp(-t*32))
def slime(s=0): t=tt(.3); return A.stereo(np.sin(2*np.pi*(150-160*t)*t+3*np.sin(2*np.pi*38*t))*np.exp(-t*13)+.4*A.lowpass(N(s,len(t)),700)*np.exp(-t*20))
def boing(s=0): t=tt(.9); return A.stereo(np.sin(2*np.pi*(110*t+190*t*t)+4.5*np.sin(2*np.pi*(17-8*t)*t))*np.exp(-t*3.6))
def step(s=0): t=tt(.13); return A.stereo(A.bandpass(N(s,len(t)),300,3000)*np.exp(-t*34))
def tick(s=0,f=880): t=tt(.12); return A.stereo((np.sin(2*np.pi*f*t)+.4*np.sin(2*np.pi*f*2.01*t))*np.exp(-t*34))
def rumble(s=0): t=tt(1.1); return A.stereo(A.lowpass(N(s,len(t)),160)*np.exp(-t*2.6)*2+A.lowpass(N(s+1,len(t)),900)*np.exp(-t*4)*.4)
def toast(s=0):
    t=tt(1.1); x=0
    for i,f in enumerate((659,784,988,1319)): q=np.clip(t-i*.085,0,None); x=x+np.sin(2*np.pi*f*q)*np.exp(-q*5)*(t>i*.085)
    return A.stereo(x)
def roar(s=0):
    t=tt(1.5); f=62+34*np.sin(np.pi*np.clip(t/1.1,0,1))+6*np.sin(2*np.pi*23*t); p=2*np.pi*np.cumsum(f)/SR; x=np.tanh(2.6*(np.sin(p)+.7*np.sin(2.01*p)+.5*np.sin(3.02*p)))*(.72+.28*np.sin(2*np.pi*31*t)); return A.stereo((A.lowpass(x,1500)+.5*A.bandpass(N(s,len(t)),200,1300))*np.clip(t*14,0,1)*np.exp(-np.clip(t-.7,0,None)*4))
def crunch(s=0):
    o=np.zeros(int(.62*SR))
    for i,(a,g) in enumerate(((0,1.),(.045,.7),(.1,.55),(.21,.5),(.34,.4),(.46,.3))): k=int(a*SR); n=int(.12*SR); e=np.exp(-np.arange(n)/SR*48); o[k:k+n]+=g*(A.bandpass(N(s+i,n),350,3800)*2.2+np.sin(2*np.pi*(120-25*i)*np.arange(n)/SR))*e
    return A.stereo(o)
def gulp(s=0): t=tt(.34); return A.stereo(np.sin(2*np.pi*np.cumsum(260-520*np.clip(t-.06,0,.25))/SR)*np.exp(-np.abs(t-.1)*14))
MAP=dict(roar=roar,crunch=crunch,gulp=gulp,hit=hit,place=lambda s=0:hit(s,150,30),boing=boing,slime=slime,step=step,land=rumble,rumble=rumble,toast=toast,tick=tick,tock=lambda s=0:tick(s,1175),pop=pop,impact="impact",whoosh="whoosh",heart="heartbeat",hiss="hiss",hurt="hurt",boom="explosion"); MAP["break"]=brk
def mix(sc,out,music=True):
    d=sc.dur; m=A.Mixer(d); m.add_voice(0,A.load_audio(out+"/voice.wav"),-16); n=int(d*SR); t=np.arange(n)/SR
    if music: m.add_music(A.compose(sc.music,d,bpm=124),-17)
    if sc.danger=="fire":
        r=np.random.default_rng(1); f=A.lowpass(r.normal(size=n),380)*.35
        for i in r.integers(0,n-700,int(d*22)): k=int(r.integers(80,500)); f[i:i+k]+=r.normal(size=k)*np.exp(-np.arange(k)/(k/5))*r.uniform(.3,1.3)
        m.add_sfx(0,A.stereo(f*np.interp(t,[0,sc.T["jump"],sc.T["fall"],sc.T["end"],sc.T["end"]+1,d],[1,1,.12,.1,.7,.9]),width=.5),-15)
    if "boing" in sc.T: m.add_sfx(sc.T["jump"],A.sfx_wind(sc.T["boing"]-sc.T["jump"]+.2),-13)
    for i,(a,k,g,kw) in enumerate(sc.sfx):
        if a<d: q=MAP[k]; m.add_sfx(max(0,a),q if isinstance(q,str) else q(i),g,**(kw if isinstance(q,str) else {}))
    A.write_wav(out+"/mix.wav",m.render(-7)); return len(sc.sfx)
