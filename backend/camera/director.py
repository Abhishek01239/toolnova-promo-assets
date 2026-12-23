"""Agent 7: data-driven shots. Offsets marked follow=1 move with the player. Blocked views are repaired."""
import numpy as np
from engine.anim import shake,ease_out
sm=lambda x:x*x*(3-2*x)
class Cameras:
    def __init__(s,actor,solid): s.a,s.solid=actor,solid; s.S=[]; s.fixed=[]
    def shot(s,t,name,kind,e0,g0,e1=None,g1=None,fov=60,fov1=None,follow=0,look=None,shake=0.,ease="smooth",y=1.):
        A=lambda v:np.array(v,float); s.S.append(dict(t0=t,name=name,kind=kind,e0=A(e0),e1=A(e1 if e1 is not None else e0),g0=A(g0),g1=A(g1 if g1 is not None else g0),f0=fov,f1=fov1 or fov,follow=follow,look=follow if look is None else look,shake=shake,ease=ease,y=y))
    def done(s,end):
        s.S.sort(key=lambda q:q["t0"])
        for a,b in zip(s.S,s.S[1:]+[dict(t0=end)]): a["t1"]=b["t0"]
        for q in s.S:
            if q["kind"]=="first_person" or q.get("free"): continue
            for d in((0,0,0),(0,1,0),(0,2,0),(-1.5,1,0),(1.5,1,0),(0,3.2,0)):
                q["fix"]=np.array(d,float)
                if not s.blocked(q): break
            if any(q["fix"]): s.fixed.append((q["name"],q["fix"].tolist()))
    def blocked(s,q):
        for u in(.15,.5,.85):
            t=q["t0"]+u*(q["t1"]-q["t0"]); c=s.at(t); P=s.a.at(t)[0]+[0,1.2,0] if q["look"] else np.array(c["target"]); e=np.array(c["eye"]); n=int(np.linalg.norm(P-e)*4)+1
            for i in range(max(1,n-3)):
                if s.solid(tuple(np.floor(e+(P-e)*i/n).astype(int)),t): return True
        return False
    def at(s,t):
        q=s.S[max([i for i,x in enumerate(s.S) if x["t0"]<=t] or [0])]; u=np.clip((t-q["t0"])/(q["t1"]-q["t0"]),0,1); u=ease_out(u) if q["ease"]=="out" else sm(u); P=s.a.at(t)[0]; w=np.array([1,q["y"],1])
        e=q["e0"]*(1-u)+q["e1"]*u+q.get("fix",0)+(P*w+[0,(1-q["y"])*65,0] if q["follow"] else 0); g=q["g0"]*(1-u)+q["g1"]*u+(P if q["look"] else 0)
        return dict(eye=e+shake(t,q["shake"]),target=g,fov=q["f0"]*(1-u)+q["f1"]*u,name=q["name"],kind=q["kind"])
    def cuts(s): return [q["t0"] for q in s.S]
