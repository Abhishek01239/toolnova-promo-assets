"""Agent 11 worker: python render_worker.py job.json start end out.mp4 [scale] | stills t1,t2 out.png"""
import json,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from graphics.blocks import BlockRenderer
from gameplay.plots import scene
from subtitles.interface import Interface
from engine import overlay as ov
from engine.render import Encoder
def widescreen(l):
    """re-lays the vertical interface out for 1920x1080: label on top, captions low, bar and bag small at the bottom"""
    o=Image.new("RGBA",(1920,1080)); a=lambda im,p:o.alpha_composite(im,p)
    a(l.crop((0,180,1080,420)).resize((810,180),0),(555,20)); a(l.crop((0,1240,1080,1400)),(420,760)); a(l.crop((180,1490,900,1680)).resize((504,133),0),(708,935)); a(l.crop((500,920,580,1000)),(920,500)); return o
def make(job,scale=1.):
    sc=scene(job); wide=bool(job.get("settings",{}).get("wide")); W,H=[int(v*scale)//2*2 for v in((1920,1080) if wide else (1080,1920))]; new=job["brief"]["plot"]=="sandbox" and job.get("settings",{}).get("look","new")!="classic"
    if new: from footage.oneblock import Film; r=Film(sc,W,H,4 if scale==1 else 2)      # new footage engine
    else: r=BlockRenderer(W,H,samples=4 if scale==1 else 2); sc.setup(r)
    ui=Interface(sc.words)
    def f(t):
        im=r.frame(t) if new else r.render(sc.frame(r,t)); l=Image.new("RGBA",(1080,1920)); ui.draw(l,t,sc.ui(t))
        if wide: l=widescreen(l)
        if scale!=1: l=l.resize((W,H),0)
        return ov.composite(im,l)
    return sc,f,W,H
if __name__=="__main__":
    job=json.load(open(sys.argv[1]))
    if sys.argv[2]=="stills":
        sc,f,*_=make(job,.4 if len(sys.argv)>5 else 1.); c=sc.cam.cuts()+[sc.dur]; ts=[float(x) for x in sys.argv[3].split(",")] if sys.argv[3]!="auto" else [a+.55*(b-a) for a,b in zip(c,c[1:])]
        cell=(480,270) if job.get("settings",{}).get("wide") else (270,480); sh=Image.new("RGB",(8*cell[0],((len(ts)+7)//8)*cell[1]))
        for i,t in enumerate(ts): sh.paste(Image.fromarray(f(t)).resize(cell,1),(i%8*cell[0],i//8*cell[1]))
        sh.save(sys.argv[4]); print([round(t,2) for t in ts],sc.cam.fixed); sys.exit()
    a,b,out,scale,fps=float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],float(sys.argv[5]),int(sys.argv[6]); sc,f,W,H=make(job,scale); e=Encoder(out,W,H,fps)
    for i in range(round(a*fps),round(b*fps)):
        e.write(f(i/fps))
        if i%10==0: print("frame",i-round(a*fps)+1,flush=True)
    e.close()
