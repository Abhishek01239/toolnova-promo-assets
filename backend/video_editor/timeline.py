"""Agent 9: the scene timeline (what the dashboard shows) and the final assembly."""
import os,re,subprocess
def scenes(sc,d):
    S=sc.cam.S; o=[]
    for i,q in enumerate(S):
        a,b=q["t0"],min(q["t1"],sc.dur); m=(a+b)/2; w=[x["word"] for x in sc.words if a<=x["start"]<b]
        o.append(dict(n=i+1,start=round(a,2),end=round(b,2),visual=q["name"],action=sc.A.at(m)[4],camera=q["kind"],dialogue=" ".join(w),sfx=sorted({x[1] for x in sc.sfx if a<=x[0]<b}),transition="hard cut" if i else "cold open"))
    return o
def assemble(o,d):
    n=re.sub(r"[^\w\- ]","",d["script"]["title"]).strip().replace(" ","_"); out=f"{o}/{n}.mp4"; open(o+"/l.txt","w").write("file part0.mp4\nfile part1.mp4\n")
    subprocess.run(["ffmpeg","-y","-v","error","-f","concat","-i",o+"/l.txt","-i",o+"/mix.wav","-map","0:v","-map","1:a","-c:v","libx264","-crf","20","-preset","veryfast","-maxrate","16M","-bufsize","32M","-pix_fmt","yuv420p","-af","loudnorm=I=-14.5:TP=-3,aresample=48000,alimiter=limit=0.75:level=false","-c:a","aac","-b:a","192k","-shortest","-movflags","+faststart",out],check=True)
    open(o+"/description.txt","w").write(d["script"].get("description","")); return out
