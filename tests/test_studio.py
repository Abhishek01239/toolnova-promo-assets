import os,sys
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","backend"))
import pytest
from agents.writers import director,script
from gameplay.escape import Escape
from quality_control.checks import motion
def job(concept,seed=3,**s):
    d=dict(concept=concept,settings=s,seed=seed); d["brief"]=director(d); d["script"]=script(d); t=.1; w=[]
    for i,l in enumerate(d["script"]["lines"]):
        for x in l["text"].split(): w.append(dict(word=x,line=i,start=t,end=t+.3)); t+=.34
        t+=.25
    d["voice"]=dict(words=w); return d
def test_concept_parsing():
    f=lambda c:(lambda b:(b["danger"],b["countdown"]))(director(dict(concept=c,settings={})))
    assert f("One Block but I have only 7 seconds to escape my burning island")==("fire",7)
    assert f("the island is slowly disappearing in 10 seconds")==("collapse",10); assert f("everything explodes in five seconds")==("tnt",5)
    assert director(dict(concept="only one item",settings={}))["note"]
@pytest.mark.parametrize("c",["burning 7 seconds","disappearing","tnt 5 seconds"])
@pytest.mark.parametrize("seed",range(1,9))
def test_no_sliding_or_air_walking(c,seed):
    s=Escape(job(c,seed)); assert motion(s)["problems"]==[]; assert 20<s.dur<60
def test_shots_are_ordered_and_short():
    s=Escape(job("burning")); c=s.cam.cuts()+[s.dur]; g=[b-a for a,b in zip(c,c[1:])]; assert min(g)>.1 and max(g)<4
def test_blocks_on_grid():
    s=Escape(job("burning")); assert all(isinstance(v,int) for L in s.W.g.values() for e in L for v in e[0])
def test_api():
    from fastapi.testclient import TestClient; import main
    c=TestClient(main.app); assert c.get("/api/jobs").status_code==200; assert c.get("/api/jobs/nope").status_code==404; assert c.get("/api/jobs/..%2f..%2fetc").status_code==404
    assert c.post("/api/generate",json=dict(concept="x")).status_code==422; assert c.post("/api/generate",json=dict(concept="fine",danger="bad")).status_code==422
    assert c.post("/api/voice",files=dict(file=("a.exe",b"x"))).status_code==400
import glob,json
from story.schema import check
from gameplay.plots import scene
STORIES=sorted(glob.glob(os.path.join(os.path.dirname(__file__),"..","stories","*.json")))
def sjob(s,seed):
    t=.1; w=[]
    for i,l in enumerate(s["lines"]):
        for x in l["text"].split(): w.append(dict(word=x,line=i,start=t,end=t+.28)); t+=.33
        t+=.2
    return dict(seed=seed,settings={},brief=dict(plot="sandbox",danger=None,time=s.get("time","day")),script=s,voice=dict(words=w))
@pytest.mark.parametrize("p",STORIES)
def test_written_stories(p):
    s=json.load(open(p)); assert check(s)==[]
    for seed in range(1,6):
        q=scene(sjob(s,seed)); assert motion(q)["problems"]==[]; c=q.cam.cuts()+[q.dur]; assert max(b-a for a,b in zip(c,c[1:]))<5.5
def test_every_action_compiles():
    from gameplay.sandbox import ACTIONS
    P=dict(break_block=dict(block="gold"),collapse=dict(radius=2)); L=[a for a in ACTIONS if a not in("explode","fall","escape")]; L=L[:L.index("tnt")+1]+["explode"]+L[L.index("tnt")+1:]+["fall"]
    s=dict(title="All of them",lines=[dict(text="this line has six words here",action=a,params=P.get(a,{})) for a in L]); q=scene(sjob(s,2)); assert motion(q)["problems"]==[]
def test_similar_story_rejected():
    s=json.load(open(STORIES[0])); assert any("too similar" in e or "already used" in e for e in check(s,[dict(title="x",actions=[l["action"] for l in s["lines"]])]))
def test_footage_mesh_survives_an_empty_island():
    from footage.world import World
    w=World(6,6,6); assert w.mesh().shape==(0,15); w.set(2,2,2,"grass"); assert len(w.mesh())==36
def test_escape_reaches_the_second_island():
    s=json.load(open([p for p in STORIES if "four_planks" in p][0]))
    for bl in(2,3,4,5):
        for gp in(1,2):
            for l in s["lines"]:
                if l["action"]=="escape": l["params"]=dict(blocks=bl,gap=gp)
            q=scene(sjob(s,bl*3+gp)); assert motion(q)["problems"]==[]; assert q.A.at(q.dur-.5)[0][2]>8
def test_first_frame_shows_the_danger():
    s=json.load(open([p for p in STORIES if "four_planks" in p][0])); q=scene(sjob(s,4)); assert sum(a["t"]<=0 for a in q.tn)>=3
    s["lines"][0]=dict(text="I am standing here thinking about it",action="talk"); assert any("first frame" in e for e in check(s))
def test_early_ground_is_kept_when_new_ground_grows_later():
    T="this line has six words here"; s=dict(title="x",start_radius=3,lines=[dict(text=T,action=a,params=p) for a,p in (("tnt",dict(count=4)),("explode",{}),("collapse",dict(radius=0)),("fire",{}),("cheer",{}))]); q=scene(sjob(s,3)); assert all(q.W.solid((x,64,0),0) for x in(-2,-1,0,1,2))
def test_shorts_rules_keep_the_danger_on():
    from story.schema import shorts_rules
    f=lambda n:json.load(open([p for p in STORIES if n in p][0])); assert shorts_rules(f("one_threat"))==[]; assert shorts_rules(f("four_planks"))

def test_silent_film_story_and_sound(tmp_path):
    from silent.film import Film,check; from silent.sound import mix,MAP
    for p in glob.glob(os.path.join(os.path.dirname(__file__),"..","stories","silent","*.json")):
        st=json.load(open(p)); assert check(st)==[]; from silent.obby import Obby; f=(Obby if st.get("film")=="obby" else Film)(st); assert all(n in MAP or n in getattr(f,"SOUNDS",{}) for _,n,_,_ in f.sfx); mix(f,str(tmp_path/"a.wav")); assert (tmp_path/"a.wav").stat().st_size>1e6
