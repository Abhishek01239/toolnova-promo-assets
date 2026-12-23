import React,{useEffect,useState} from "react"; import {createRoot} from "react-dom/client"; import "./index.css";
const get=u=>fetch(u).then(r=>r.ok?r.json():Promise.reject(new Error(r.statusText)));
const EX=["Minecraft One Block but I have only 7 seconds to escape my burning island.","Minecraft One Block but the island is slowly disappearing","Minecraft One Block but everything explodes in 5 seconds"];
const Panel=({title,children})=><section className="bg-panel border-2 border-line p-4 min-w-0"><h2 className="font-px text-base mb-3">{title}</h2>{children}</section>;
const Pick=({label,value,set,options})=><label className="block text-sm"><span className="block mb-1 font-medium">{label}</span><select className="w-full border-2 border-line bg-white p-2" value={value} onChange={e=>set(e.target.value)}>{options.map(([v,t])=><option key={v} value={v}>{t}</option>)}</select></label>;
const dot={waiting:"bg-line",running:"bg-lava animate-pulse",done:"bg-grass",failed:"bg-red-700"};
function App(){
  const [f,sf]=useState({concept:EX[0],danger:"",time:"",voice:"am_michael",speed:1.08,quality:"full",fps:"30",music:true}),[up,setUp]=useState(null),[id,setId]=useState(null),[job,setJob]=useState(null),[list,setList]=useState([]),[err,setErr]=useState("");
  const set=k=>v=>sf(o=>({...o,[k]:v})), load=()=>get("/api/jobs").then(setList).catch(()=>setErr("The studio server is not running."));
  useEffect(()=>{load()},[]);
  useEffect(()=>{ if(!id) return; let live=true,h; const tick=()=>get("/api/jobs/"+id).then(j=>{ if(!live) return; setJob(j); if(["queued","running"].includes(j.status)) h=setTimeout(tick,1500); else load(); }).catch(e=>live&&setErr(e.message)); tick(); return()=>{live=false;clearTimeout(h)} },[id]);
  const go=async()=>{ setErr(""); const b={concept:f.concept,voice:f.voice,speed:+f.speed,draft:f.quality==="draft",fps:+f.fps,music:f.music,danger:f.danger||null,time:f.time||null,voice_upload:up?.id||null}; const r=await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)}); if(!r.ok) return setErr("That concept could not be started. Use 3 to 300 characters."); const j=await r.json(); setJob(null); setId(j.id); };
  const file=async e=>{ const x=e.target.files[0]; if(!x) return setUp(null); const d=new FormData(); d.append("file",x); const r=await fetch("/api/voice",{method:"POST",body:d}); const j=await r.json(); r.ok?setUp(j):setErr(j.detail); };
  const busy=job&&["queued","running"].includes(job.status);
  return <div className="max-w-6xl mx-auto p-4 md:p-6">
    <header className="flex items-center gap-3 mb-5"><span aria-hidden className="w-9 h-9 block border-2 border-dirt" style={{background:"linear-gradient(#5f9f35 0 34%,#7a5638 34%)"}}/><h1 className="font-px text-xl md:text-2xl">One Block Shorts Studio</h1></header>
    {err&&<p role="alert" className="bg-red-100 border-2 border-red-700 p-3 mb-4">{err}</p>}
    <div className="grid gap-4 lg:grid-cols-[1fr_1.15fr] items-start"><div className="grid gap-4 min-w-0">
      <Panel title="New Short">
        <label className="block"><span className="block mb-1 text-sm font-medium">Concept</span><textarea rows="3" maxLength="300" className="w-full border-2 border-line bg-white p-2" value={f.concept} onChange={e=>set("concept")(e.target.value)}/></label>
        <div className="flex flex-wrap gap-2 my-3">{["Burning","Disappearing","Exploding"].map((n,i)=><button key={n} className="border-2 border-line bg-white px-3 py-1 text-sm hover:border-grass" onClick={()=>set("concept")(EX[i])}>{n}</button>)}</div>
        <div className="grid grid-cols-2 gap-3">
          <Pick label="Danger" value={f.danger} set={set("danger")} options={[["","From the concept"],["fire","Fire"],["collapse","Collapsing island"],["tnt","TNT"]]}/>
          <Pick label="Sky" value={f.time} set={set("time")} options={[["","Match the danger"],["day","Day"],["sunset","Sunset"],["night","Night"]]}/>
          <Pick label="Voice" value={f.voice} set={set("voice")} options={[["am_michael","Michael (male)"],["am_fenrir","Fenrir (male)"],["am_puck","Puck (male)"],["af_heart","Heart (female)"],["af_bella","Bella (female)"]]}/>
          <Pick label="Quality" value={f.quality} set={set("quality")} options={[["full","Full 1080 × 1920"],["draft","Quick draft 540 × 960"]]}/>
          <Pick label="Frame rate" value={f.fps} set={set("fps")} options={[["30","30 fps"],["60","60 fps, twice as slow"]]}/>
          <label className="block text-sm"><span className="block mb-1 font-medium">Voice pace {Number(f.speed).toFixed(2)}×</span><input type="range" min=".9" max="1.25" step=".01" className="w-full mt-2 accent-grass" value={f.speed} onChange={e=>set("speed")(e.target.value)}/></label>
        </div>
        <label className="block text-sm mt-3"><span className="block mb-1 font-medium">Your own voiceover (optional, must match the script)</span><input type="file" accept=".mp3,.wav,.m4a,.ogg" onChange={file} className="block w-full text-sm"/></label>
        <label className="flex items-center gap-2 text-sm my-3"><input type="checkbox" className="accent-grass w-4 h-4" checked={f.music} onChange={e=>set("music")(e.target.checked)}/>Background music</label>
        <button onClick={go} disabled={busy||f.concept.trim().length<3} className="btn w-full bg-grass hover:bg-grass2 disabled:opacity-60 text-white font-px text-lg py-3">{busy?"Generating…":"Generate"}</button>
      </Panel>
      <Panel title="History">{list.length?<ul className="divide-y-2 divide-line">{list.map(j=><li key={j.id}><button className="w-full text-left py-2 flex gap-3 items-center hover:text-grass2" onClick={()=>{setJob(null);setId(j.id)}}><i className={"w-3 h-3 shrink-0 "+(dot[j.status]||"bg-line")}/><span className="min-w-0 truncate flex-1">{j.title||j.concept}</span><span className="text-sm">{j.status}</span></button></li>)}</ul>:<p className="text-sm">Finished Shorts will be listed here.</p>}</Panel>
    </div><div className="grid gap-4 min-w-0">
      {!job&&<Panel title="Preview"><p>Type a concept and press Generate. The finished video plays here.</p></Panel>}
      {job&&<Panel title={job.script?.title||"Working on it"}>
        {job.video&&<><video controls playsInline className="w-full max-h-[70vh] bg-black" src={`/api/jobs/${job.id}/video`}/><a className="btn block text-center bg-dirt text-white font-px py-3 mt-3" href={`/api/jobs/${job.id}/video?download=true`}>Download MP4</a></>}
        {job.error&&<p role="alert" className="bg-red-100 border-2 border-red-700 p-3 text-sm break-words">{job.error}</p>}
        {busy&&<div className="mb-3"><div className="flex justify-between text-sm mb-1"><span>Frames rendered</span><span>{Math.round(job.progress*100)}%</span></div><div className="h-4 border-2 border-dirt bg-white"><div className="h-full bg-grass" style={{width:job.progress*100+"%"}}/></div></div>}
        <ol className="mt-3 text-sm">{job.agents.map(a=><li key={a.name} className="flex gap-3 py-1.5 border-b border-line items-baseline"><i className={"w-3 h-3 shrink-0 "+dot[a.status]}/><span className="w-36 shrink-0 font-medium">{a.name}</span><span className="flex-1 min-w-0 break-words">{a.result||a.status}</span><span className="tabular-nums">{a.seconds!=null?a.seconds+"s":""}</span></li>)}</ol>
      </Panel>}
      {job?.scenes&&<Panel title="Scenes"><div className="overflow-x-auto"><table className="text-sm w-full"><thead><tr className="text-left"><th className="pr-3">Time</th><th className="pr-3">Shot</th><th className="pr-3">Camera</th><th>Words</th></tr></thead><tbody>{job.scenes.map(s=><tr key={s.n} className="border-t border-line align-top"><td className="pr-3 py-1 whitespace-nowrap tabular-nums">{s.start.toFixed(1)}–{s.end.toFixed(1)}</td><td className="pr-3 py-1">{s.visual}</td><td className="pr-3 py-1 whitespace-nowrap">{s.camera.replace("_"," ")}</td><td className="py-1">{s.dialogue}</td></tr>)}</tbody></table></div></Panel>}
    </div></div></div>;
}
createRoot(document.getElementById("root")).render(<App/>);
