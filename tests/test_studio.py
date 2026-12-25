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
    P=dict(break_block=dict(block="gold"),collapse=dict(radius=2)); L=[a for a in ACTIONS if a not in("explode","fall")]; L=L[:L.index("tnt")+1]+["explode"]+L[L.index("tnt")+1:]+["fall"]
    s=dict(title="All of them",lines=[dict(text="this line has six words here",action=a,params=P.get(a,{})) for a in L]); q=scene(sjob(s,2)); assert motion(q)["problems"]==[]
def test_similar_story_rejected():
    s=json.load(open(STORIES[0])); assert any("too similar" in e or "already used" in e for e in check(s,[dict(title="x",actions=[l["action"] for l in s["lines"]])]))
def test_footage_mesh_survives_an_empty_island():
    from footage.world import World
    w=World(6,6,6); assert w.mesh().shape==(0,15); w.set(2,2,2,"grass"); assert len(w.mesh())==36
