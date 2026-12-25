"""Unedited footage test: one moving shot per benchmark scene. python3 -m footage.test_footage out.mp4  (or --sheet out.png for a cheap preview)"""
import sys,subprocess,os,numpy as np
from . import scenes as S,render as R,actors as A
def ease(u): return u*u*(3-2*u)
def shots(name,st):
    w=st.d["w"]; base=st.d["dyn"]; ty=lambda x,z:w.top(int(x),int(z)); L=lambda a,b,u:tuple(np.array(a)+(np.array(b)-np.array(a))*u)
    if name=="ocean": return base,lambda u,t:dict(eye=L((90,19.6,104),(80.4,18.0,92.4),ease(u)),target=L((74,18.4,74),(72.9,17.6,74),ease(u)),fov=56)
    if name=="forest":
        P=lambda z:48+5*np.sin(z/13.)+3*np.sin(z/6.1)
        def dyn(t):
            z=70+t*2.1; x=P(z)+.4; dx=P(z+.3)-P(z); q,p=base(t); q=q[1:]; return [A.human((x,ty(x,z),z),np.arctan2(dx,.3),"walk",t,"h",item=A.pick)]+q,p
        return dyn,lambda u,t:dict(eye=(P(76+t*2.1)-1.1,11.35,75.9+t*2.1),target=(P(70+t*2.1)+.5,11.75,70+t*2.1),fov=62)
    if name=="village": return base,lambda u,t:dict(eye=L((66.4,22.5,104),(61.8,13.0,95.0),ease(u)),target=L((58,11.5,66),(59.6,11.6,72),ease(u)),fov=60)
    if name=="bridge":
        sag=lambda z:np.round((31.5-2.2*(1-((z-72)/32.)**2))*8)/8+.25
        def dyn(t): z=88-t*4.4; q,p=base(t); return [A.human((54.4,sag(z),z),np.pi,"run",t,"h",item=A.lamp)],p
        return dyn,lambda u,t:dict(eye=(51.2+.9*u,sag(88-t*4.4)+3.0-.7*u,94.2-t*4.4),target=(55.4,sag(80-t*4.4)+.7,80-t*4.4),fov=64)
    if name=="oneblock":
        def cam(u,t): a=-.36+.62*ease(u); r=34-13*ease(u); c=np.array((61.,45.,60.)); return dict(eye=tuple(c+np.array((np.sin(a)*r,9.2-4*u,np.cos(a)*r))),target=(61.2,44.0-.0*u,59.5),fov=54)
        return base,cam
ORDER=["ocean","forest","village","bridge","oneblock"]
def run(out,sheet=False,secs=4.,fps=30,W=1080):
    from PIL import Image
    r=R.Renderer(W,W*16//9); f=[]; T=[]
    for n in ORDER:
        st=S.Stage(r,n); dyn,cam=shots(n,st); st.d["dyn"]=dyn; N=int(secs*fps)
        if sheet: f+=[st.frame(t,cam(t/secs,t)) for t in(0.02,secs*.35,secs*.68,secs-.03)]; continue
        p=f"{out}.{n}.mp4"; T.append(p); q=subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{r.w}x{r.h}","-r",str(fps),"-i","-","-c:v","libx264","-preset","fast","-crf","16","-pix_fmt","yuv420p","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",p],stdin=subprocess.PIPE)
        for i in range(N): t=i/fps; q.stdin.write(np.ascontiguousarray(st.frame(t,cam(i/(N-1),t))).tobytes())
        q.stdin.close(); q.wait(); print(n,"done",flush=True)
    if sheet: Image.fromarray(np.concatenate([np.concatenate(f[k::4],1) for k in range(4)],0)).save(out)
    else:
        open(out+".txt","w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in T)); subprocess.run(["ffmpeg","-y","-v","error","-f","concat","-safe","0","-i",out+".txt","-c","copy","-movflags","+faststart",out],check=True); [os.remove(p) for p in T+[out+".txt"]]
if __name__=="__main__": a=sys.argv[1:]; run(a[-1],"--sheet" in a,W=360 if "--sheet" in a else 1080)
