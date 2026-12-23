"""Voice layer: imported file -> ElevenLabs API (if a key is set) -> free local Kokoro. Returns word timings."""
import json,os,re,subprocess,urllib.request
import numpy as np
from scipy.io import wavfile
ROOT=os.path.join(os.path.dirname(__file__),"..",".."); os.environ.setdefault("KOKORO_DIR",os.path.join(ROOT,"models"))
SAY=lambda t:re.sub(r"\b[A-Z]{3,}\b",lambda m:m[0] if m[0]=="TNT" else m[0].lower(),t)
def load(p,sr=24000): return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",p,"-f","f32le","-ac","1","-ar",str(sr),"-"],capture_output=True,check=True).stdout,np.float32)
def align(a16,lines):
    """Whisper word times mapped onto the script (difflib + interpolation)."""
    from faster_whisper import WhisperModel
    from engine.voice import align as al
    s,_=WhisperModel("base.en",compute_type="int8").transcribe(a16,word_timestamps=True); return al(lines,[dict(word=w.word.strip(),start=w.start,end=w.end) for x in s for w in x.words])
def kokoro(lines,voice,speed):
    from kokoro_onnx import Kokoro
    d=os.environ["KOKORO_DIR"]
    if not os.path.exists(d+"/kokoro-v1.0.onnx"): raise RuntimeError("Local voice missing: run scripts/setup.sh")
    k=Kokoro(d+"/kokoro-v1.0.onnx",d+"/voices-v1.0.bin"); out=[np.zeros(2000,np.float32)]; sr=24000
    for l in lines:
        for part in re.split(r"(?<=\.\.\.)\s+|(?<=[.!?])\s+",SAY(l)):
            hot=part.endswith("!"); a,sr=k.create(part,voice=voice,speed=speed*(1.05 if hot else .97),lang="en-us"); i=np.where(abs(a)>.01)[0]; a=a[max(0,i[0]-300):i[-1]+900]
            out+=[a*(1.12 if hot else 1.),np.zeros(int(sr*(.34 if part.endswith("...") else .13)),np.float32)]
        out.append(np.zeros(int(sr*.07),np.float32))
    return np.concatenate(out),sr
def eleven(text,key,voice):
    q=urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",json.dumps(dict(text=text,model_id="eleven_multilingual_v2")).encode(),{"xi-api-key":key,"Content-Type":"application/json"}); return urllib.request.urlopen(q,timeout=120).read()
def make(lines,out,cfg):
    log=[]; src="kokoro"; raw=out+"/voice_raw.wav"; imp=cfg.get("voice_file"); key=os.environ.get("ELEVENLABS_API_KEY")
    if imp and os.path.exists(imp): a,sr=load(imp),24000; src="imported"
    else:
        a=None
        if key and cfg.get("provider","auto") in("auto","elevenlabs"):
            try: open(out+"/e.mp3","wb").write(eleven(" ".join(lines),key,os.environ["ELEVENLABS_VOICE_ID"])); a,sr=load(out+"/e.mp3"),24000; src="elevenlabs"
            except Exception as e: log.append(f"ElevenLabs failed ({type(e).__name__}), used the local voice")
        if a is None: a,sr=kokoro(lines,cfg.get("voice","am_michael"),float(cfg.get("speed",1.08)))
    wavfile.write(raw,sr,(np.clip(a,-1,1)*32767).astype(np.int16))
    subprocess.run(["ffmpeg","-y","-v","error","-i",raw,"-af","highpass=f=80,equalizer=f=3200:t=q:w=1.2:g=2.5,acompressor=threshold=-20dB:ratio=3:attack=4:release=90:makeup=3,alimiter=limit=0.95","-ar","44100","-ac","1",out+"/voice.wav"],check=True)
    w=align(load(out+"/voice.wav",16000),lines); return dict(source=src,words=[{**x,"start":float(x["start"]),"end":float(x["end"])} for x in w],log=log)
