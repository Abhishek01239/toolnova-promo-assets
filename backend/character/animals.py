"""Original blocky farm animals: chicken, pig, sheep. Rigid parts only."""
import numpy as np
from engine import textures as tx
from engine.geometry import box_vertices,translate,rot_x,rot_y
from graphics import blocks as G
_m=G.make
def make():
    _m(); r=np.random.default_rng(77)
    for n,c in dict(a_pink=[(236,160,158),(226,148,146),(242,172,168)],a_snout=[(206,120,120),(196,110,112),(212,128,126)],a_wool=[(236,234,226),(224,222,212),(246,244,238)],a_skin=[(196,164,140),(186,154,130),(204,172,148)],a_feather=[(244,244,240),(232,232,226),(250,250,248)],a_beak=[(232,168,48),(220,154,40),(240,180,62)],a_red=[(206,40,34),(190,32,28),(216,52,44)]).items(): tx.add(n,G.pick(r,c,[4,3,2]))
    for n,b in dict(a_pigface="a_pink",a_sheepface="a_skin",a_chickface="a_feather").items():
        f=tx._tiles[b][...,:3].copy(); f[5:9,1:4]=(250,250,250); f[5:9,12:15]=(250,250,250); f[5:9,3:5]=(24,22,28); f[5:9,11:13]=(24,22,28); tx.add(n,f)
G.make=make
D=dict(pig=dict(b=(.6,.5,.95),y=.62,h=(.5,.5,.5),hy=.78,hz=.62,l=.36,c="a_pink",f="a_pigface",leg="a_pink"),sheep=dict(b=(.72,.66,.98),y=.82,h=(.42,.42,.46),hy=1.12,hz=.62,l=.5,c="a_wool",f="a_sheepface",leg="a_skin"),chicken=dict(b=(.4,.36,.5),y=.46,h=(.27,.38,.24),hy=.80,hz=.30,l=.28,c="a_feather",f="a_chickface",leg="a_beak"))
def animal(kind,pos,yaw=0.,t=0.,walk=0.):
    d=D[kind]; m=translate(*pos)@rot_y(yaw); o=[]; B=lambda s,c,at,mm=None:o.append(box_vertices(s,c,matrix=m if mm is None else mm,offset=at)); w=np.sin(t*11)*.6*walk
    B(d["b"],d["c"],(0,d["y"],0)); hm=m@translate(0,d["hy"],d["hz"])@rot_x(.10*np.sin(t*3)); f=[d["c"] if kind!="sheep" else "a_wool"]*6; f[4]=d["f"]; B(d["h"],f,(0,0,0),hm)
    if kind=="pig": B((.26,.18,.08),"a_snout",(0,-.08,.28),hm)
    if kind=="chicken":
        B((.18,.09,.14),"a_beak",(0,.0,.18),hm); B((.09,.12,.06),"a_red",(0,-.11,.15),hm)
        for s in(-1,1): o.append(box_vertices((.06,.28,.38),"a_feather",matrix=m@translate(s*.23,.56,0)@rot_x(.35*abs(np.sin(t*14))*max(walk,.2)),offset=(0,-.08,0)))
    for i,(sx,sz) in enumerate(((-1,1),(1,1),(-1,-1),(1,-1)) if kind!="chicken" else ((-1,0),(1,0))):
        k=.17 if kind!="chicken" else .07; o.append(box_vertices((k,d["l"],k),d["leg"],matrix=m@translate(sx*(d["b"][0]/2-.12),d["l"],sz*(d["b"][2]/2-.13))@rot_x(w*(1 if i%2 else -1)),offset=(0,-d["l"]/2,0)))
    return np.concatenate(o)
