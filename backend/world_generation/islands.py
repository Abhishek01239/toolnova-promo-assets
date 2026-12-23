"""Procedural block islands (FastNoiseLite). Blocks always stay on the grid."""
from pyfastnoiselite.pyfastnoiselite import FastNoiseLite
def noise(seed,f=.16):
    n=FastNoiseLite(seed); n.frequency=f; return lambda *p:n.get_noise(*[float(v) for v in p])
def island(cx,cz,r,seed,top=64,depth=5,taper=1.0):
    n=noise(seed); m=noise(seed+1,.35); b={}
    for x in range(cx-r-2,cx+r+3):
        for z in range(cz-r-2,cz+r+3):
            d=((x-cx)**2+(z-cz)**2)**.5; e=r+.4+1.1*n(x,z)
            if d>e: continue
            k=max(1,round((1-(d/e)**taper)*depth+1.4+1.6*m(x,z)))
            for i in range(k):
                y=top-i; q=m(x*3,y*3,z*3)
                b[x,y,z]="grass" if i==0 else "dirt" if i<3 else "diamond_ore" if q>.60 else "gold_ore" if q>.52 else "iron_ore" if q>.42 else "coal" if q<-.55 else "stone"
    return b
def tree(x,y,z,h=4,seed=0):
    """Oak: log trunk with a two-tier leaf crown. (x,y,z) is the ground block."""
    import random; r=random.Random(seed); b={(x,y+i,z):"log" for i in range(1,h+2)}
    for dy in range(h-1,h+3):
        R=2 if dy<h+1 else 1
        for dx in range(-R,R+1):
            for dz in range(-R,R+1):
                if abs(dx)==R==abs(dz) and (dy==h+2 or r.random()<.5): continue
                b.setdefault((x+dx,y+dy,z+dz),"leaves")
    return b
def hut(x,y,z):
    """3x3 plank hut with log corners, a doorway and a window. (x,y,z) is the low corner ground block."""
    b={}
    for i in range(3):
        for k in range(3):
            for j in(1,2):
                if i in(0,2) and k in(0,2): b[x+i,y+j,z+k]="log"
                elif (i in(0,2) or k in(0,2)) and not(k==2 and i==1): b[x+i,y+j,z+k]="glass" if j==2 else "planks"
            b[x+i,y+3,z+k]="planks"
    return b
def foliage(blocks,seed,top=64,avoid=()):
    n=noise(seed+9,.9); out=[]
    for (x,y,z),v in blocks.items():
        if v!="grass" or y!=top or (x,y+1,z) in blocks or (x,z) in avoid: continue
        q=n(x*1.7,z*1.7)
        if q>.12: out.append((x,y+1,z,"tallgrass" if q<.42 else ("poppy","dandelion","cornflower")[abs(x*3+z*5)%3]))
    return out
