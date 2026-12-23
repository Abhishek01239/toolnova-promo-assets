"""Block world over time: every block has a birth, an optional ignition and an optional death."""
import numpy as np
from engine.geometry import VoxelWorld,box_vertices
from engine import textures as tx
from engine.anim import Burst
from graphics.blocks import fire
INF=1e9
class World:
    def __init__(s): s.g={}; s.cache={}
    def put(s,group,pos,name,on=-INF,off=INF,how="gone",burn=INF): s.g.setdefault(group,[]).append([tuple(int(v) for v in pos),name,on,off,how,burn])
    def alive(s,p,t): return any(e[0]==p and e[2]<=t<e[3] and e[1] not in("leaves","glass") for L in s.g.values() for e in L)
    def index(s):
        s.arr={k:(np.array([e[2] for e in L]),np.array([e[3] for e in L]),np.array([e[5] for e in L])) for k,L in s.g.items()}
        s.ix={}
        for L in s.g.values():
            for e in L: s.ix.setdefault(e[0],[]).append(e)
    def solid(s,p,t): return any(e[2]<=t<e[3] for e in s.ix.get(p,()))
    def meshes(s,r,t):
        ks=[]
        for k,L in s.g.items():
            on,off,bu=s.arr[k]; a=(on<=t)&(t<off); c=a&(t>bu+1.1); key=(a.tobytes(),c.tobytes())
            if s.cache.get(k)!=key:
                w=VoxelWorld()
                for e,x,y in zip(L,a,c):
                    if x: w.set(e[0],"char" if y and e[1]!="leaves" else e[1])
                o,_=w.mesh(); r.set_static("w_"+k,o); s.cache[k]=key
            ks.append("w_"+k)
        return ks
    def falling(s,t):
        o=[]
        for L in s.g.values():
            for (x,y,z),n,on,off,how,bu in L:
                d=t-off
                if how=="fall" and 0<=d<1.7: o.append(box_vertices((.98,)*3,tx.block_faces("char" if t>bu+1.1 else n),offset=(x+.5,y+.5-10*d*d,z+.5)))
        return o
    def flames(s,t):
        o=[]
        for L in s.g.values():
            for (x,y,z),n,on,off,how,bu in L:
                if bu<=t<off and not s.solid((x,y+1,z),t): o.append((x,y+1,z))
        return o
    def debris(s):
        """Block-break particles, fired by the actual block events."""
        B=[]; i=0
        for L in s.g.values():
            for (x,y,z),n,on,off,how,bu in L:
                if -50<off<1e8 and how!="silent":
                    i+=1; im=np.asarray(tx.tile_image(tx.BLOCKS[n][1],16)).reshape(-1,4)[:,:3]/255; r=np.random.default_rng(i); C=[(*im[j],1) for j in r.integers(0,256,5)]
                    B.append(Burst(off,(x+.5,y+.6,z+.5),dict(boom=5).get(how,14),speed=(3,11) if how=="boom" else (.8,2.8),life=(.4,.9),size=(.08,.16),colors=C,gravity=-14,drag=.6,up_bias=.5,seed=i,box=.4,fade=False))
        return B
