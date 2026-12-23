"""Player motion: timed segments -> position, heading and a blended pose."""
import numpy as np
PI=np.pi; ss=lambda x:(lambda x:x*x*(3-2*x))(np.clip(x,0,1)); seg=lambda t,a,b:float(np.clip((t-a)/max(b-a,1e-6),0,1))
class Actor:
    def __init__(s): s.S=[]
    def add(s,t0,kind,p0,p1=None,yaw=0.,item=None,**k): s.S.append(dict(t0=t0,kind=kind,p0=np.array(p0,float),p1=np.array(p1 if p1 is not None else p0,float),yaw=yaw,item=item,**k)); return s
    def done(s,end):
        s.S.sort(key=lambda q:q["t0"])
        for a,b in zip(s.S,s.S[1:]+[dict(t0=end)]): a["t1"]=b["t0"]
    def raw(s,q,t):
        u=seg(t,q["t0"],q.get("te",q["t1"])); k=q["kind"]; p=q["p0"]+(q["p1"]-q["p0"])*u; o={}; d=np.linalg.norm((q["p1"]-q["p0"])[[0,2]])
        if k=="idle": o=dict(hyaw=q.get("look",0)*np.sin((t-q["t0"])*3.4),hpitch=q.get("pitch",0)+.02*np.sin(t*2))
        elif k=="mine": o=dict(use=.35+.65*abs(np.sin((t-q["t0"])*11)),hpitch=-.75,sneak=.15)
        elif k in("walk","run","bridge"):
            on=1. if u<1 else 0.; o=dict(walk=(.95 if k=="run" else .6)*on,phase=d*u*(2.3 if k=="run" else 2.7),hpitch=-.65 if k=="bridge" else -.05)
            if k=="bridge": o["use"]=.55*max(0,np.sin(u*q.get("n",7)*2*PI)); o["sneak"]=.5*on
        elif k=="throw": o=dict(use=np.sin(PI*seg(t,q["t0"],q["t0"]+.35)),hpitch=-.2)
        elif k in("leap","bounce"):
            a,b=q["ab"]; p[1]=q["p0"][1]+a*u-b*u*u; h=seg(u,*q.get("zr",(0,1))); h=ss(h) if k=="bounce" else h**.8; p[0]=q["p0"][0]+(q["p1"]-q["p0"])[0]*h; p[2]=q["p0"][2]+(q["p1"]-q["p0"])[2]*h
            up=1. if k=="bounce" else ss(u*6); o=dict(up=up,fph=t*9,kick=.9,kphase=t*8,hpitch=-.5 if k=="leap" else .4,roll=.12*np.sin(t*5))
        elif k=="hop": p[1]+=.7*4*u*(1-u); o=dict(up=.6*np.sin(PI*u),fph=t*9)
        elif k=="eat": o=dict(use=.95+.05*np.sin(t*20),hpitch=-.12+.06*np.sin(t*20))
        elif k=="drop": h=t-q["t0"]; p[1]-=min(60,7*h*h); o=dict(up=ss(h*5),fph=t*9,kick=.9,kphase=t*8,hpitch=.5)
        elif k=="cheer": h=abs(np.sin((t-q["t0"])*5.5)); p[1]+=.45*h; o=dict(up=ss((t-q["t0"])*8),fph=t*6)
        return p,q["yaw"],o
    def at(s,t):
        i=max([j for j,q in enumerate(s.S) if q["t0"]<=t] or [0]); q=s.S[i]; p,y,o=s.raw(q,t); b=q.get("blend",.14)
        if i and t-q["t0"]<b:                                    # pose blending between segments
            k=ss((t-q["t0"])/b); _,y0,o0=s.raw(s.S[i-1],q["t0"]-1e-4); o={n:(1-k)*o0.get(n,0)+k*o.get(n,0) if n not in("phase","fph","kphase","walk") else o.get(n,o0.get(n,0)) for n in set(o)|set(o0)}; dy=(y-y0+PI)%(2*PI)-PI; y=y0+dy*k
        return p,y,o,q["item"],q["kind"]
