"""Runs the 11 agents in order on one shared job.json. Progress is measured, never simulated.
CLI: python backend/pipeline.py "concept" [--danger fire|collapse|tnt] [--seed 7] [--draft] [--voice-file x.mp3]"""
import argparse,json,os,subprocess,sys,time,zlib
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); sys.path.insert(0,HERE)
AGENTS=["Creative director","Scriptwriter","Audio: voice","World generation","Gameplay","Character animation","Camera director","Graphics","Audio: sound","Renderer","Video editor","Quality control"]
class Job:
    def __init__(s,concept,settings=None,id_=None):
        st=dict(settings or {}); s.id=id_ or time.strftime("%Y%m%d-%H%M%S"); s.dir=os.path.join(ROOT,"output",s.id); os.makedirs(s.dir,exist_ok=True)
        seed=int(st.get("seed") or (zlib.crc32((concept+s.id).encode())%9000+1)); s.d=dict(id=s.id,concept=concept.strip(),settings=st,seed=seed,status="queued",progress=0.,agents=[dict(name=a,status="waiting") for a in AGENTS],created=time.time())
    def save(s): p=s.dir+"/job.json"; json.dump(s.d,open(p+".tmp","w"),indent=1); os.replace(p+".tmp",p)
    def step(s,name,fn):
        a=next(x for x in s.d["agents"] if x["name"]==name); a.update(status="running",started=time.time()); s.save(); t=time.time()
        try: a["result"]=fn()
        except Exception as e: a.update(status="failed",result=f"{type(e).__name__}: {e}"); s.d.update(status="failed",error=a["result"]); s.save(); raise
        a.update(status="done",seconds=round(time.time()-t,1)); s.save()
    def run(s):
        d=s.d; d["status"]="running"; o=s.dir; st=d["settings"]; draft=bool(st.get("draft")); fps=int(st.get("fps",30)); box={}
        def A1():
            if st.get("story"):
                from story.schema import check; from agents.writers import history; e=check(st["story"],history()); assert not e,"; ".join(e); d["brief"]=dict(plot="sandbox",danger=None,countdown=0,time=st["story"].get("time","day"),note=""); return f"Written story, {len(st['story']['lines'])} beats"
            from agents.writers import director; d["brief"]=director(d); return f"Danger: {d['brief']['danger']}, {d['brief']['countdown']}s countdown. {d['brief']['note']}".strip()
        def A2():
            from agents.writers import script
            if st.get("story"): d["script"]=st["story"]
            else: d["script"]=script(d)
            return d["script"]["title"]
        def A3(): from audio.voice import make; d["voice"]=make([l["text"] for l in d["script"]["lines"]],o,st); return f"{d['voice']['source']} voice, {d['voice']['words'][-1]['end']:.1f}s. "+" ".join(d["voice"]["log"])
        def A4(): from gameplay.plots import scene; box["s"]=scene(d); return f"{sum(map(len,box['s'].W.g.values()))} blocks"
        def A5(): sc=box["s"]; return f"{sum(1 for L in sc.W.g.values() for e in L if e[3]<1e8 or e[5]<1e8 or e[2]>-1e8)} timed block events"
        def A6(): from quality_control.checks import motion; r=motion(box["s"]); box["m"]=r; assert not r["problems"],r["problems"][:3]; return f"{len(box['s'].A.S)} moves, no sliding, no jumps"
        def A7():
            sc=box["s"]; from video_editor.timeline import scenes; d["scenes"]=scenes(sc,d); return f"{len(sc.cam.S)} shots, {len(sc.cam.fixed)} blocked views repaired"
        def A8():
            p=o+"/preview.png"; s.sub(["stills","auto",p]); return "Preview sheet rendered"
        def A9(): from audio.sound import mix; return f"{mix(box['s'],o,st.get('music',True))} sounds synced to events"
        def A10():
            sc=box["s"]; n=2; T=[sc.dur*i/n for i in range(n+1)]; tot=round(sc.dur*fps); sf=str(.5 if draft else 1.); jp=o+"/job.json"; s.save(); P=[subprocess.Popen([sys.executable,HERE+"/render_worker.py",jp,str(T[i]),str(T[i+1]),f"{o}/part{i}.mp4",sf,str(fps)],stdout=open(f"{o}/part{i}.log","w"),stderr=subprocess.STDOUT) for i in range(n)]
            while any(p.poll() is None for p in P): time.sleep(1); d["progress"]=round(min(.999,sum(s.frames(f"{o}/part{i}.log") for i in range(n))/tot),3); s.save()
            assert all(p.returncode==0 for p in P),open(f"{o}/part{[p.returncode!=0 for p in P].index(True)}.log").read()[-600:]
            d["progress"]=1.; return f"{tot} frames"
        def A11(): from video_editor.timeline import assemble; d["video"]=assemble(o,d); return os.path.basename(d["video"])
        def A12(): from quality_control.checks import video; r=video(d["video"],box["s"],draft,fps,bool(st.get("wide"))); d["qc"]={**r,"motion":box["m"]}; assert r["pass"],r; return f"Passed: {r['resolution']}, {r['duration']}s, {r['loudness']} LUFS"
        try:
            for n,f in zip(AGENTS,(A1,A2,A3,A4,A5,A6,A7,A8,A9,A10,A11,A12)): s.step(n,f)
        except Exception: return d
        d["status"]="done"; s.save(); from agents.writers import HIST,history
        json.dump(history()+[dict(id=s.id,title=d["script"]["title"],signature=d["script"].get("signature",""),actions=[l.get("action","") for l in d["script"]["lines"]])],open(HIST,"w"),indent=1); return d
    def frames(s,p):
        try: return int([x for x in open(p) if x.startswith("frame")][-1].split()[1])
        except (OSError,IndexError,ValueError): return 0
    def sub(s,a): s.save(); r=subprocess.run([sys.executable,HERE+"/render_worker.py",s.dir+"/job.json",*a],capture_output=True,text=True); assert r.returncode==0,r.stderr[-800:]; print(r.stdout.strip())
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("concept"); p.add_argument("--story"); p.add_argument("--danger"); p.add_argument("--time"); p.add_argument("--seed",type=int); p.add_argument("--voice"); p.add_argument("--voice-file",dest="voice_file"); p.add_argument("--draft",action="store_true"); p.add_argument("--wide",action="store_true"); p.add_argument("--fps",type=int,default=30); a=vars(p.parse_args()); c=a.pop("concept")
    if a["story"]: a["story"]=json.load(open(a["story"]))
    r=Job(c,{k:v for k,v in a.items() if v}).run()
    for x in r["agents"]: print(f"{x['status']:8} {x['name']:20} {x.get('seconds','')}s  {x.get('result','')}")
    print(r.get("video") or r.get("error"))
