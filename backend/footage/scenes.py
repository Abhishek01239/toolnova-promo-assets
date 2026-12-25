"""Five benchmark scenes. Each returns static world data plus a function giving moving parts for time t."""
import numpy as np
from .builders import *
from . import actors as A, render as R
from .world import World,fbm,vnoise,T,RY,RX,RZ,box
FL=[("tg1",5,1.),("tg2",6,.95),("tg3",5,.9),("poppy",.5,.9),("dandelion",.6,.9),("daisy",.6,.9),("cornflower",.5,.9),("allium",.25,.95)]
def island(w,cx,cz,rx,rz,sea,hi,seed=1,top="sand"):
    """noise-shaped island: beach steps above the sea, sea bed falling away below it"""
    X,Z=np.meshgrid(np.arange(w.n[0]),np.arange(w.n[2]),indexing="ij"); d=np.hypot((X-cx)/rx,(Z-cz)/rz)+(fbm(X,Z,11,seed,3)-.5)*.75; h=np.where(d<1,sea+1+np.clip((1-d)*hi,0,hi)*(.75+.5*fbm(X,Z,7,seed+3,2)),sea-1-(d-1)*7); return np.floor(h).astype(int)
def ocean():
    w=World(150,34,150,2); S=14; H=np.maximum(island(w,74,72,12,9.5,S,1.7,5),island(w,34,30,12,9,S,5,8)); H=np.maximum(H,island(w,118,22,14,8,S,7,12)); H=np.maximum(H,2)
    for x in range(150):
        for z in range(150): h=H[x,z]; w.b[x,0:h,z]=SPEC["stone"]; w.b[x,max(0,h-3):h,z]=SPEC["sandstone"]; w.b[x,max(0,h-2):h+1,z]=SPEC["sand"]
    for x in range(150):
        for z in range(60):
            if H[x,z]>=S+3: w.b[x,H[x,z],z]=SPEC["grass"]; w.b[x,H[x,z]-1,z]=SPEC["dirt"]
    palm(w,67,w.top(67,69),69,8,(1,.2)); palm(w,82,w.top(82,66),66,6,(-.4,-1)); palm(w,64,w.top(64,74),74,5,(-1,.4))
    for x,z in((30,28),(37,31),(112,20),(120,23),(125,19),(33,34)): palm(w,x,w.top(x,z),z,int(w.r.integers(5,8)),(w.r.uniform(-1,1),w.r.uniform(-1,1)))
    w.set(80,w.top(80,71),71,"stone"); w.set(81,w.top(81,71),71,"mossy"); w.set(80,w.top(80,70),70,"cobble"); w.set(80,w.top(80,70),70,"stone")
    for x,z in((70,64),(71,64),(70,63)): w.set(x,w.top(x,z),z,"andesite")
    chest(w,71,w.top(71,71),71); barrel(w,70,w.top(70,70),70)
    scatter(w,(55,55,95,90),[("dry",2,.8),("reed",1,1.1),("tg3",1.4,.8)],.10,("sand",),avoid=lambda x,z:abs(x-75)<3 and 70<z<84 or H[x,z]<=S)
    scatter(w,(15,15,135,45),FL,.5)
    # dock
    for z in range(80,88):
        for x in(70,71):
            if w.b[x,S+1,z]==0: slab(w,x,S+1-.45,z,"oak",True)
        if z%3==2:
            for y in range(int(min(H[70,z],S))+1,S+2): fence(w,69,y,z,"spruce"); fence(w,72,y,z,"spruce")
    lantern(w,72,S+2,86)
    y=w.top(74,76); yb=S+.86
    def dyn(t):
        o=[A.human((74.2,w.top(74,79),79.5),.35,"hold",t,"fisher",item=A.rod,head=(-.22,0)),boat(T(76.4,yb-.12+.03*np.sin(t*1.7),86.6)@RY(1.05+.03*np.sin(t))@RZ(.02*np.sin(t*1.3))),A.animal("chicken",(78.2,w.top(78,76),76.7),-1.0,t)]; return o,None
    return dict(w=w,dyn=dyn,sea=S+.88,water=[sea(S+.88)],focus=(75,15,72),radius=40,preset="day",cloudy=128,cloudoff=70,cam=lambda t:dict(eye=(80.6-.15*t,y+2.7,92.5-.1*t),target=(72.9,y+1.55,74),fov=56),title="Ocean island")
def forest():
    w=World(110,46,120,4); X,Z=np.meshgrid(np.arange(110),np.arange(120),indexing="ij"); H=np.floor(9+5.5*(fbm(X,Z,34,4,3)-.45)*2+np.clip((52-Z)/52.,0,1)*7*fbm(X,Z,22,9,2)).astype(int); P=48+5*np.sin(Z/13.)+3*np.sin(Z/6.1); near=np.abs(X-P)
    H=np.where(near<4,np.floor(H*.35+8.4*.65),H).astype(int); H=np.where(Z>62,np.where(near<9,9,np.minimum(H,11)),H); H=np.maximum(H,3)
    for x in range(110):
        for z in range(120): h=H[x,z]; w.b[x,0:h-2,z]=SPEC["stone"]; w.b[x,max(0,h-3):h,z]=SPEC["dirt"]; w.b[x,h,z]=SPEC["grass"]
    for x in range(110):
        for z in range(120):
            if near[x,z]<1.25+vnoise(x,z,3,2)*.9: w.b[x,H[x,z],z]=SPEC["path"]
    pts=[]; r=w.r
    for _ in range(2600):
        x,z=int(r.integers(3,106)),int(r.integers(3,112)); g=5.0 if r.random()<.75 else 3.8
        if near[x,z]<4.2 or (z>64 and near[x,z]<9+3*(x>P[x,z])) or any(abs(x-a)+abs(z-b)<g for a,b in pts): continue
        pts.append((x,z)); y=w.top(x,z); k=r.random()
        if w.b[x,y-1,z]!=SPEC["grass"]: continue
        if k<.42: oak(w,x,y,z)
        elif k<.62: birch(w,x,y,z)
        elif k<.76: bigoak(w,x,y,z,int(r.integers(8,12)),"dark" if r.random()<.35 else "oak")
        elif z<60: spruce(w,x,y,z)
        else: oak(w,x,y,z,7)
    for _ in range(80):
        x,z=int(r.integers(4,104)),int(r.integers(4,110))
        if near[x,z]>3 and w.b[x,w.top(x,z)-1,z]==SPEC["grass"]:
            y=w.top(x,z)
            for a,b,c in((0,0,0),(1,0,0),(0,0,1),(0,1,0)):
                if r.random()<.72: leaf(w,x+a,y+b,z+c,"bush")
    for x,z in((39,75),(54,66),(55,67),(43,58)): y=w.top(x,z); w.set(x,y,z,"mossy"); w.set(x+1,w.top(x+1,z),z,"cobble")
    for i in range(5): w.boxes.append(box((52+i,w.top(52,80),80),(53+i,w.top(52,80)+1,81),["oak_top","oak_top"]+["oak_log"]*4))
    scatter(w,(0,0,110,120),FL+[("fern",2.4,1.05)],.80,avoid=lambda x,z:near[x,z]<2.6 and z>66)
    px,pz=48.0+5*np.sin(77/13)+3*np.sin(77/6.1),77; y=w.top(int(px),pz)
    def dyn(t): return [A.human((px+.1,y,pz+.3),-.12,"idle",t,"h",item=A.pick,ra=-.30,head=(-.12,0)),A.animal("sheep",(px-7.6,w.top(int(px-7.6),76),76.),1.1,t,graze=.9),A.animal("pig",(px+3.2,w.top(int(px+3.2),68),68.5),-1.2,t)],None
    return dict(w=w,dyn=dyn,focus=(px,10,72),radius=42,preset="day",cloudy=120,shaftk=2.6,cam=lambda t:dict(eye=(px-1.4+.10*t,y+1.55,pz+5.2-.12*t),target=(px+.35,y+1.95,pz-2),fov=66),title="Forest")
def village():
    w=World(120,48,120,6); X,Z=np.meshgrid(np.arange(120),np.arange(120),indexing="ij"); G=9; H=np.where(Z<34,G+np.clip((34-Z)/3.2,0,14)*(.35+1.1*fbm(X,Z,18,3,3)),G).astype(int); H=np.where((X<26)|(X>94),np.maximum(H,G+(np.maximum(26-X,X-94)/4*(.4+fbm(X,Z,12,5,2))).astype(int)),H)
    for x in range(120):
        for z in range(120):
            h=H[x,z]; w.b[x,0:h-2,z]=SPEC["stone"]; w.b[x,max(0,h-3):h,z]=SPEC["dirt"]; w.b[x,h,z]=SPEC["grass"] if h<G+13 else SPEC["stone"]
    r=w.r; y=G+1
    def path(a,b,wd=1.4):
        for t in np.linspace(0,1,int(np.hypot(b[0]-a[0],b[1]-a[1])*3)):
            cx,cz=a[0]+(b[0]-a[0])*t+1.2*np.sin(t*7),a[1]+(b[1]-a[1])*t
            for x in range(int(cx-3),int(cx+4)):
                for z in range(int(cz-3),int(cz+4)):
                    if np.hypot(x-cx,z-cz)<wd+vnoise(x,z,2,3)*.7: w.b[x,G,z]=SPEC["path"]
    path((60,112),(60,38),1.7); path((60,62),(38,60)); path((60,62),(84,62)); path((60,82),(76,82),1.0); path((60,44),(44,44)); path((60,42),(78,42))
    house(w,44,y,72,8,7,4,"oak","oak_log","spruce",door=5,front="+z"); house(w,67,y,69,8,7,5,"birch","dark_log","dark",door=3,front="+z"); house(w,43,y,49,8,7,4,"w_white","spruce_log","dark",door=4); house(w,69,y,50,9,7,4,"spruce","oak_log","brick",door=3); house(w,51,y,33,7,7,5,"stonebrick","dark_log","spruce",door=3); house(w,66,y,31,9,8,4,"oak","spruce_log","dark",door=4)
    # well
    for x in range(58,62):
        for z in range(58,62):
            e=x in(58,61) or z in(58,61); w.set(x,G,z,"cobble"); w.set(x,y,z,"stonebrick" if e else None); 
            if not e: w.set(x,G,z,None); w.set(x,G-1,z,"stone")
    for x in(58,61):
        for z in(58,61): fence(w,x,y+1,z,"dark"); fence(w,x,y+2,z,"dark")
    for x in range(57,63):
        for z in range(57,63):
            if 57<x<62 and 57<z<62: w.set(x,y+3,z,"dark")
            else: slab(w,x,y+3,z,"dark")
    for x in(59,60):
        for z in(59,60): slab(w,x,y+4,z,"dark")
    # farm
    for x in range(48,56):
        for z in range(84,93):
            e=x in(48,55) or z in(84,92); w.b[x,G,z]=SPEC["oak_log" if e else "farmland"]
            if x==51 and not e: w.b[x,G,z]=0; w.b[x,G-1,z]=SPEC["dirt"]
            elif not e: [w.plants.append([x+.5+a,G+.94,z+.5+b,.95*r.uniform(.8,1.05),1,1,1,L["wheat"],1.,r.uniform(-.3,.3)]) for a in(-.22,.22) for b in(-.2,.25)]
    # stall
    sx,sz=66,80
    for x in(0,4):
        for z in(0,2): [fence(w,sx+x,y+i,sz+z,"oak") for i in range(3)]
    for x in range(-1,6):
        for z in range(-1,4): slab(w,sx+x,y+3-(.25 if z in(-1,3) else 0),sz+z,"w_red" if x%2 else "w_white")
    for x in range(0,5): w.boxes.append(box((sx+x,y,sz+2.1),(sx+x+1,y+.95,sz+2.9),"spruce")); w.boxes.append(box((sx+x-.02,y+.95,sz+2.0),(sx+x+1.02,y+1.05,sz+3.0),"oak"))
    for i,c in enumerate(["w_orange","w_red","w_green","w_yellow","w_orange","w_red","w_green"]): w.boxes.append(box((sx+.25+i*.66,y+1.05,sz+2.3),(sx+.55+i*.66,y+1.35,sz+2.62),c)); w.boxes.append(box((sx+.36+i*.66,y+1.05,sz+2.62),(sx+.62+i*.66,y+1.30,sz+2.88),c))
    for x,z in((73,79),(73,80),(74,80),(43,81)): w.set(x,y,z,"hay")
    w.set(73,y+1,80,"hay"); barrel(w,72,y,82); barrel(w,64,y,81); barrel(w,53,y,80)
    lamppost(w,56,80,3,"spruce","+x"); lamppost(w,57,69,3,"spruce","+x"); lamppost(w,64,55,3,"spruce","-x"); lamppost(w,57,44,3,"spruce","+x")
    fenceline(w,[(x,95) for x in range(44,57)]+[(44,z) for z in range(82,96)]); fenceline(w,[(x,90) for x in range(65,80)]+[(79,z) for z in range(78,91)])
    for x,z,k in((40,66,0),(81,66,1),(64,40,0),(41,84,1),(82,80,2),(38,42,0),(84,44,1),(62,29,0),(36,92,2),(85,92,2)): [oak,birch,bigoak][k](w,x,w.top(x,z),z)
    for _ in range(120):
        x,z=int(r.integers(4,116)),int(r.integers(3,116))
        if (z<30 or x<34 or x>88) and w.b[x,w.top(x,z)-1,z]==SPEC["grass"]: (spruce if r.random()<.6 and z<40 else oak)(w,x,w.top(x,z),z)
    scatter(w,(20,20,100,118),FL,.42)
    wt=pool([(x,z) for x in(59,60) for z in(59,60)],G+.8); wt=np.concatenate([wt,pool([(51,z) for z in range(85,92)],G+.85)])
    def dyn(t):
        q=[A.human((58.3,y-.06,87.0+.0*t),.45,"wave",t,"farmer"),A.human((61.9,y-.06,79.5-t*.55),np.pi,"walk",t,"smith"),A.human((68.4,y,81.0),.0,"idle",t,"baker",head=(-.5,0)),A.human((63.4,y-.06,66.5),-.9,"idle",t,"mayor"),A.human((57.0,y,65.8),1.3,"point",t+2,"fisher"),A.animal("cow",(70.5,y,87.4),-.9,t,graze=.8),A.animal("horse",(75.2,y,86.2),-1.6,t),A.animal("chicken",(62.6,y-.06,84.4),2.2,t),A.animal("chicken",(56.8,y,82.8),.6,t+3)]
        return q,puffs(w.smoke,t)
    return dict(w=w,dyn=dyn,water=[wt],shallow=(.10,.30,.70),focus=(61,12,70),radius=46,preset="day",cloudy=130,cam=lambda t:dict(eye=(62.6-.12*t,y+5.2,99.5-.25*t),target=(59.8,y+2.0,74),fov=60),title="Village")
def bridge():
    w=World(110,64,150,9); X,Z=np.meshgrid(np.arange(110),np.arange(150),indexing="ij"); S=8; c=54+4*np.sin(Z/21.); gap=np.where((Z>40)&(Z<104),1,0); n=fbm(X,Z,17,6,4)
    e=np.where(Z>=72,(Z-103)/9.,(41-Z)/9.)+(n-.5)*1.7; H=np.where(e>0,30+np.clip(e*3,0,4)+(n-.45)*6,S-5-3*n).astype(int); side=np.minimum(np.hypot((X-14)/13,(Z-66)/18),np.hypot((X-97)/12,(Z-52)/20))+(n-.5)*.9; H=np.where(side<1,np.maximum(H,(S+34*np.sqrt(np.clip(1-side,0,1))*(.5+.6*n)).astype(int)),H); H=np.clip(H,2,46)
    H=np.where((abs(X-54)<5)&(Z>=103),31,H); H=np.where((abs(X-54)<5)&(Z<=41),31,H)
    for x in range(110):
        for z in range(150):
            h=H[x,z]; w.b[x,0:h+1,z]=SPEC["stone"]; 
            for q in range(4,h,1):
                k=vnoise(x+q*3.1,z+q*1.7,5,q//5)
                if k>.80: w.b[x,q,z]=SPEC["andesite"]
                elif k<.09: w.b[x,q,z]=SPEC["cobble"]
            if h>S+2: w.b[x,h,z]=SPEC["grass"]; w.b[x,h-2:h,z]=SPEC["dirt"]
            else: w.b[x,h,z]=SPEC["gravel" if n[x,z]>.5 else "sand"]
    r=w.r
    for _ in range(260):
        q=(int(r.integers(4,106)),int(r.integers(20,103)),); y0=int(r.integers(12,30))
        if w.b[q[0],y0,q[1]]==SPEC["stone"]: w.b[q[0],y0,q[1]]=SPEC[str(r.choice(["coal_ore","iron_ore","mossy","coal_ore"]))]
    Y=31
    for x in range(48,61):
        for z in list(range(102,118))+list(range(28,43)):
            if abs(x-54)<2.0+vnoise(x,z,2,1)*1.0 and w.b[x,Y,z]: w.b[x,Y+1:Y+6,z]=0; w.b[x,Y,z]=SPEC["path"]
    sag=lambda z:-2.2*(1-((z-72)/32.)**2)
    for z in range(40,105):                           # plank deck, side beams, rails, hangers
        y=np.round((Y+.5+max(-9,sag(z)))*8)/8
        if w.b[54,Y,z] and not 42<z<102: continue
        w.boxes+= [box((52,y,z+.03),(57,y+.25,z+.97),"spruce" if (z*7)%5 else "oak"),box((51.8,y-.22,z),(52.2,y+.30,z+1),"dark"),box((56.8,y-.22,z),(57.2,y+.30,z+1),"dark")]
        for x in(51.88,56.88):
            w.boxes.append(box((x,y+1.0,z),(x+.24,y+1.2,z+1),"oak"))
            if z%3==0: w.boxes.append(box((x,y+.2,z+.38),(x+.24,y+1.3,z+.62),"dark_log"))
            else: w.boxes.append(box((x+.06,y+.3,z+.44),(x+.18,y+1.0,z+.56),"oak"))
        if z%12==6:
            for x in(52,56): w.boxes.append(box((x+.1,y+1.2,z+.38),(x+.34 if x==52 else x+1,y+1.3,z+.62),"dark")) if False else None
            lantern(w,51 if (z//12)%2 else 57,int(y),z,False) if False else w.boxes.append(np.where(np.arange(15)==11,1.9,box((51.80,y+1.3,z+.32),(52.18,y+1.75,z+.68),"lantern")).astype(np.float32)); w.boxes.append(np.where(np.arange(15)==11,1.9,box((56.82,y+1.3,z+.32),(57.2,y+1.75,z+.68),"lantern")).astype(np.float32))
    for z in(41,103):                                  # gate towers standing on the cliff
        for x in(50,58):
            for q in range(Y-7,Y+7): w.set(x,q,z,"stonebrick" if q<Y+1 else "spruce_log")
            w.set(x,Y+7,z,"stonebrick")
        for x in range(51,58): w.boxes.append(box((x,Y+5.2,z+.2),(x+1,Y+5.8,z+.8),"spruce")); 
        for x in range(49,60): stair(w,x,Y+8,z,"-z","dark"); 
        lantern(w,52,Y+4,z,True); lantern(w,56,Y+4,z,True)
    for _ in range(150):
        x,z=int(r.integers(4,106)),int(r.integers(4,146)); y=w.top(x,z)
        if y>S+5 and abs(x-54)>6 and w.b[x,y-1,z]==SPEC["grass"] and y<50: (spruce if r.random()<.55 else oak)(w,x,y,z)
    scatter(w,(0,0,110,150),FL,.5)
    fx=[(x,z) for x,z in((24,77),)]; wf=[]
    for x,z in((24,82),(85,63)):
        for q in range(-1,2):
            zz=z+q; h=w.top(x,zz)
            d=1 if x<54 else -1; xx=x
            while w.ok(xx,20,zz) and w.b[xx,20,zz]: xx+=d
            wf.append(fall(xx,zz,S+.8,w.top(xx-d,zz)-.1,"x"))
    pz=79.; py=np.round((Y+.5+sag(79))*8)/8+.25
    def dyn(t): 
        z=pz-t*.0; return [A.human((54.3,py,pz),-.55,"idle",t,"h",item=A.lamp,ra=-.55,head=(-.15,0.0))],puffs([(w_[0,0]+.5,S+1.,w_[0,2]) for w_ in wf],t,3,10,(.86,.92,1.),.35,.5,1.8)
    return dict(w=w,dyn=dyn,sea=S+.88,water=[sea(S+.88)]+wf,focus=(54,24,72),radius=52,preset="day",cloudy=150,shaftk=.6,cam=lambda t:dict(eye=(47.6+.1*t,py+4.4,87.2-.1*t),target=(56.2,py-1.4,75.),fov=66),title="Bridge")
def oneblock():
    w=World(120,80,120,11); r=w.r
    def isl(cx,cy,cz,rx,rz,dp,seed,ht=1.6):
        for x in range(int(cx-rx*1.5),int(cx+rx*1.5)+1):
            for z in range(int(cz-rz*1.5),int(cz+rz*1.5)+1):
                if not w.ok(x,0,z): continue
                d=np.hypot((x-cx)/rx,(z-cz)/rz)+(fbm(x,z,6,seed,2)-.5)*.55
                if d>=1: continue
                top=int(cy+np.floor(ht*(1-d)*fbm(x,z,8,seed+1,2)*1.6)); bot=int(cy-1-dp*(1-d)**.75*(.45+.9*vnoise(x,z,3.2,seed+2)))
                for y in range(max(0,bot),top+1): k=top-y; w.b[x,y,z]=SPEC["grass" if k==0 else "dirt" if k<3+int(2*vnoise(x,z,3,4)) else ("stone" if vnoise(x+y,z-y,4,9)<.72 else "andesite")]
    isl(60,44,60,10.5,8.5,15,3); isl(28,52,26,9,7,12,21); isl(97,38,18,12,8,14,33); isl(88,56,40,5,4.4,8,41); isl(20,34,70,5,5,8,55); isl(48,60,8,8,6,11,61)
    ty=lambda x,z:w.top(x,z)
    bigoak(w,65,ty(65,56),56,7); oak(w,54,ty(54,56),56,6); birch(w,68,ty(68,63),63)
    for x,z,k in((28,26,2),(24,29,0),(33,24,1),(97,18,2),(90,20,0),(104,17,0),(88,40,0),(20,70,0),(48,8,2),(44,10,1)): [oak,birch,lambda w,x,y,z:bigoak(w,x,y,z,6)][k](w,x,ty(x,z),z)
    P=[(57,61),(58,61),(57,62),(58,62),(56,62),(57,63),(56,63),(56,61),(56,64),(55,63),(55,64),(55,65),(54,65),(54,66),(53,66)]; g=min(w.top(x,z) for x,z in P)-1
    for x,z in P: w.b[x,g:g+3,z]=0; w.b[x,g-1,z]=SPEC["sand"] if w.b[x,g-1,z] or True else 0
    for x,z in P:
        for a,b in((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)):
            if (x+a,z+b) not in P and w.b[x+a,g,z+b]==0 and z<66: w.b[x+a,g-2:g,z+b]=SPEC["dirt"]; w.b[x+a,g,z+b]=SPEC["grass"]
    wt=[pool(P,g+.85),fall(52,66,0,g+.85,"x"),fall(53,67,0,g+.85,"x")]
    ox,oz=62,64; oy=ty(ox,oz); w.b[ox,oy-1,oz]=SPEC["diamond_ore"]
    for a in range(-1,2):
        for b in range(-1,2):
            if a or b: y=w.top(ox+a,oz+b); w.b[ox+a,oy-1,oz+b]=SPEC["stonebrick"]; w.b[ox+a,oy:oy+4,oz+b]=0
    chest(w,66,ty(66,59),59); lamppost(w,59,57,3,"spruce","+x"); y=ty(64,60); w.set(64,y,60,"hay")
    scatter(w,(0,0,120,120),FL,.62,avoid=lambda x,z:abs(x-ox)<=2 and abs(z-oz)<=2 or (x,z) in P)
    def dyn(t):
        q=[A.human((ox+.9,oy,oz-.95),-.5,"mine",t,"h",item=A.pick),A.animal("cow",(67.3,ty(67,60),60.8),-.7,t,graze=.7),A.animal("chicken",(59.6,ty(59,63),63.7),.6,t),A.animal("sheep",(55.2,ty(55,59),59.4),.9,t,graze=.5)]
        k=np.random.default_rng(int(t*2.6)); u=(t*2.6)%1; n=k.uniform(-1,1,(16,3)); pr=np.c_[ox+.5+n[:,0]*(.3+u*.9),oy+.1+abs(n[:,1])*u*1.8-1.6*u*u,oz+.4+n[:,2]*(.3+u*.9),np.full(16,.09),np.where((n[:,0]>0)[:,None],(.24,.68,.66),(.22,.22,.23)),np.ones(16)]
        mist=puffs([(52.5,g-14.,66.5),(53.5,g-17,67.5)],t,5,14,(.88,.94,1.),-1.2,.6,2.4); return q,np.concatenate([pr.astype(np.float32),mist])
    return dict(w=w,dyn=dyn,water=wt,shallow=(.12,.36,.78),focus=(60,42,58),radius=44,preset="day",lowcloud=(16,55,0),cloudy=112,cam=lambda t:dict(eye=(50.0+.35*t,52.0,88.),target=(61.4,43.4,58),fov=54),title="One Block island")
SCENES=dict(ocean=ocean,forest=forest,village=village,bridge=bridge,oneblock=oneblock)
class Stage:
    def __init__(s,r,name): 
        d=s.d=SCENES[name]() if isinstance(name,str) else name(); w=d["w"]; w.sea=d.get("sea"); s.r=r; v=w.mesh(); d["mesh"]=r.mesh(v); d["tris"]=len(v)//3
        if w.plants:
            a=np.array(w.plants,np.float32); a[:,8]=[max(.45,w.at((q[0],q[1]+.5,q[2]))[0]) for q in a]; d["plants"]=r.plants(a)
        if d.get("water"): d["water"]=r.watermesh(np.concatenate(d["water"]))
        d["clouds"]=r.cloudmesh(R.clouds(d.get("cseed",3)))
    def frame(s,t,cam=None,preset=None):
        d=dict(s.d); q,p=d["dyn"](t); q=list(q)+fires(d["w"],t)
        if preset: d["preset"]=preset
        return s.r.draw(d,cam or d["cam"](t),t,np.concatenate(q),p)
