"""FastAPI: python -m uvicorn main:app --app-dir backend --port 8000  (binds to this computer only)."""
import glob,json,os,queue,re,threading
from fastapi import FastAPI,HTTPException,UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from pipeline import Job,ROOT
OUT=ROOT+"/output"; UP=ROOT+"/temp/uploads"; os.makedirs(UP,exist_ok=True); app=FastAPI(title="One Block Shorts Studio"); Q=queue.Queue(); LIVE={}
class Req(BaseModel):
    concept:str=Field(min_length=3,max_length=300); danger:str|None=Field(None,pattern="^(fire|collapse|tnt)$"); time:str|None=Field(None,pattern="^(day|sunset|night)$"); voice:str=Field("am_michael",pattern="^[a-z]{2}_[a-z]+$"); speed:float=Field(1.08,ge=.8,le=1.3); voice_upload:str|None=Field(None,pattern="^[a-f0-9]{16}$"); draft:bool=False; fps:int=Field(30,ge=30,le=60); music:bool=True; seed:int|None=Field(None,ge=1,le=99999)
def worker():
    while True:
        j=Q.get()
        try: j.run()
        except Exception as e: j.d.update(status="failed",error=str(e)); j.save()
        finally: LIVE.pop(j.id,None)
threading.Thread(target=worker,daemon=True).start()
def read(i):
    if not re.fullmatch(r"[\w-]{3,40}",i): raise HTTPException(404)
    if i in LIVE: return LIVE[i].d
    try: d=json.load(open(f"{OUT}/{i}/job.json"))
    except (OSError,ValueError): raise HTTPException(404,"No such Short")
    if d["status"] in("running","queued"): d["status"]="failed"; d["error"]="The studio was restarted during this job."
    return d
@app.post("/api/generate")
def generate(r:Req):
    st={k:v for k,v in r.model_dump().items() if v is not None and k not in("concept","voice_upload")}
    if r.voice_upload:
        f=glob.glob(f"{UP}/{r.voice_upload}.*")
        if not f: raise HTTPException(400,"Upload the voice file again")
        st["voice_file"]=f[0]
    j=Job(r.concept,st); 
    while j.id in LIVE: j=Job(r.concept,st,j.id+"b")
    LIVE[j.id]=j; j.save(); Q.put(j); return dict(id=j.id)
@app.post("/api/voice")
async def voice(file:UploadFile):
    e=os.path.splitext(file.filename or "")[1].lower()
    if e not in(".mp3",".wav",".m4a",".ogg"): raise HTTPException(400,"Use an MP3, WAV, M4A or OGG file")
    b=await file.read(20_000_001)
    if len(b)>20_000_000: raise HTTPException(400,"Voice file is over 20 MB")
    i=os.urandom(8).hex(); open(f"{UP}/{i}{e}","wb").write(b); return dict(id=i,name=file.filename)
@app.get("/api/jobs")
def jobs():
    o=[]
    for p in sorted(glob.glob(OUT+"/2*/job.json"),reverse=True)[:40]:
        try: d=read(os.path.basename(os.path.dirname(p))); o.append(dict(id=d["id"],concept=d["concept"],status=d["status"],title=d.get("script",{}).get("title"),created=d["created"]))
        except HTTPException: pass
    return o
@app.get("/api/jobs/{i}")
def job(i:str): d=dict(read(i)); d.pop("voice",None); d["video"]=bool(d.get("video")); return d
@app.get("/api/jobs/{i}/video")
def video(i:str,download:bool=False):
    d=read(i); p=d.get("video")
    if not p or not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p,media_type="video/mp4",filename=os.path.basename(p) if download else None)
@app.get("/api/jobs/{i}/sheet")
def sheet(i:str):
    read(i); p=f"{OUT}/{i}/preview.png"
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p)
if os.path.isdir(ROOT+"/frontend/dist"): app.mount("/",StaticFiles(directory=ROOT+"/frontend/dist",html=True))
