"""Agent 10: motion checks on the simulation and file checks on the finished video."""
import numpy as np
from engine import qc
def motion(sc,fps=30):
    bad=[]; prev=None; off=0
    for i in range(int(sc.dur*fps)):
        t=i/fps; P,y,p,_,k=sc.A.at(t)
        if prev is not None:
            v=np.linalg.norm((P-prev)[[0,2]])*fps; ground=k in("idle","walk","run","bridge","mine","throw","cheer")
            if ground and v>.4 and p.get("walk",0)<.12: bad.append(f"sliding at {t:.2f}s ({k})")
            if np.linalg.norm(P-prev)>2.2: bad.append(f"jump in position at {t:.2f}s ({k})")
        if k in("idle","walk","run","bridge","mine","throw","eat") and not any(sc.W.solid((int(np.floor(P[0]+dx)),64,int(np.floor(P[2]+dz))),t) for dx in(-.3,.3) for dz in(-.3,.3)): bad.append(f"standing on air at {t:.2f}s ({k})")
        prev=P
    if sc.danger=="sandbox": return dict(problems=bad,hook=sc.story["lines"][0]["action"])
    W=sc.W; z=sc.A.at(.3)[0][2]                                  # the hook must show its danger
    n=dict(fire=len([q for q in W.flames(.3) if q[2]<z]),tnt=sum(e[1]=="tnt" for e in W.g["home"])*3,collapse=sum(e[3]<2.6 for e in W.g["home"]))[sc.danger]
    if n<8: bad.append(f"hook shows too little danger ({n})")
    return dict(problems=bad,hook_danger=n)
def video(path,sc,draft,fps,wide=False):
    W,H=(540,960) if draft else (1080,1920); W,H=(H,W) if wide else (W,H); r=qc.report(path,W,H,20,60); w=sc.words
    s=dict(resolution=r["resolution"],resolution_ok=r["resolution_ok"],fps=r["fps"],fps_ok=r["fps"]==f"{fps}/1",duration=r["duration"],duration_ok=abs(r["duration"]-sc.dur)<.3,black=r["black_segments"],decode_errors=r["decode_errors"],audio=r["audio"],loudness=r["loudness_lufs"],true_peak=r["true_peak_dbfs"],no_clipping=(r["true_peak_dbfs"] or 0)<0,captions_in_order=all(a["start"]<=b["start"]+.01 for a,b in zip(w,w[1:])),hook_under_1s=w[0]["start"]<1)
    s["pass"]=bool(s["resolution_ok"] and s["fps_ok"] and s["duration_ok"] and s["audio"] and s["no_clipping"] and s["captions_in_order"] and s["hook_under_1s"] and not s["black"] and not s["decode_errors"]); return s
