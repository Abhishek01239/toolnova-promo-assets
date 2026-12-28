"""Narrator "Leo" (Orpheus): acts the lines of a story, checks every line by listening back, retries bad takes.
Usage: python3 backend/audio/leo.py stories/new.json voice.wav     (about 20 s of work per second of speech on 2 cores)
Exit code 1 = a line never came out right: reword that line and run again."""
import difflib,json,os,re,subprocess,sys,time
import numpy as np
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..",".."); SR=24000
POST=("silenceremove=stop_periods=-1:stop_duration=0.25:stop_threshold=-42dB:stop_silence=0.18,"
      "aresample=44100,asetrate=50715,aresample=44100,atempo=1.13,loudnorm=I=-16:TP=-1.5")
NUM=dict(zip("0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 30 50 100".split(),"zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty fifty hundred".split()))
SAME=dict(cole="coal",cool="coal",asked="ask",boeing="boing")
def spoken(t): return re.sub(r"\b[A-Z]{2,}\b",lambda m:m[0] if m[0]=="I" else m[0].capitalize(),t.replace("TNT","T-N-T")).replace("T-n-t","T-N-T")
def words(t): return [SAME.get(NUM.get(w,w),NUM.get(w,w)) for w in re.findall(r"[a-z0-9]+",re.sub(r"t-n-t","tnt",t.lower()).replace("'",""))]
def score(want,got): return difflib.SequenceMatcher(None,"".join(words(want)),"".join(words(got))).ratio()
class Leo:
    def __init__(s):
        from llama_cpp import Llama; import onnxruntime as ort; from faster_whisper import WhisperModel
        s.llm=Llama(model_path=ROOT+"/models/orpheus.gguf",n_ctx=4096,n_threads=os.cpu_count() or 2,verbose=False)
        s.snac=ort.InferenceSession(ROOT+"/models/snac.onnx",providers=["CPUExecutionProvider"]); s.ear=WhisperModel("small.en",compute_type="int8")
    def take(s,t,seed):
        o=s.llm(f"<|audio|>leo: {t}<|eot_id|>",max_tokens=1600,temperature=.6,top_p=.9,repeat_penalty=1.1,seed=seed)["choices"][0]["text"]; c=[]
        for n in re.findall(r"<custom_token_(\d+)>",o):
            v=int(n)-10-(len(c)%7)*4096
            if 0<=v<4096: c.append(v)
        f=np.array(c[:len(c)//7*7],np.int64).reshape(-1,7)
        if len(f)<2: return np.zeros(2400,np.float32)
        return s.snac.run(None,{"audio_codes.0":f[:,0][None],"audio_codes.1":f[:,[1,4]].reshape(-1)[None],"audio_codes.2":f[:,[2,3,5,6]].reshape(-1)[None]})[0].reshape(-1).astype(np.float32)
    def hear(s,a):
        b=np.interp(np.arange(0,len(a),1.5),np.arange(len(a)),a).astype(np.float32); return " ".join(x.text.strip() for x in s.ear.transcribe(b)[0])
def narrate(lines,out,tries=4):
    import soundfile as sf
    L=Leo(); t0=time.time(); parts=[np.zeros(1200,np.float32)]; bad=[]
    for i,l in enumerate(lines):
        best=(-1,None,"")
        for k in range(tries):
            a=L.take(spoken(l),1000+i+k*37); h=L.hear(a); r=score(l,h)
            if r>best[0]: best=(r,a,h)
            if r>=.92: break
        ok=best[0]>=.85; bad+=[] if ok else [i+1]
        print(f"line {i+1}/{len(lines)} {'ok ' if ok else 'BAD'} {best[0]:.2f} take {k+1} heard: {best[2]} ({time.time()-t0:.0f}s)",flush=True); parts+=[best[1],np.zeros(int(SR*.14),np.float32)]
    r=np.concatenate(parts); r=r/max(abs(r).max(),1e-6)*.9; sf.write(out+".raw.wav",r,SR)
    subprocess.run(["ffmpeg","-v","error","-y","-i",out+".raw.wav","-af",POST,"-ac","1",out],check=True); os.remove(out+".raw.wav"); return bad
if __name__=="__main__":
    b=narrate([l["text"] for l in json.load(open(sys.argv[1]))["lines"]],sys.argv[2]); print("LEO DONE" if not b else f"LEO FAILED on lines {b}: reword them and run again"); sys.exit(bool(b))
