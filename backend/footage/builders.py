"""Reusable builders: terrain, trees, plants, houses, bridges, props, water."""
import numpy as np
from .materials import L
from .world import World,box,T,RX,RY,RZ,vnoise,fbm,SPEC,KIND,OP
def leaf(w,x,y,z,n): w.set(x,y,z,n,over=False)
def oak(w,x,y,z,h=None,kind="oak"):
    r=w.r; h=h or int(r.integers(5,8)); 
    for dy,R in((h-3,2),(h-2,2),(h-1,1),(h,1)):
        for a in range(-R,R+1):
            for b in range(-R,R+1):
                if abs(a)==R and abs(b)==R and (dy==h or r.random()<.55): continue
                leaf(w,x+a,y+dy,z+b,kind+"_leaves")
    for i in range(h): w.set(x,y+i,z,kind+"_log")
def birch(w,x,y,z): oak(w,x,y,z,int(w.r.integers(6,9)),"birch")
def blob(w,cx,cy,cz,R,n,sq=.72,den=.93):
    k=int(R+1)
    for a in range(-k,k+1):
        for b in range(-k,k+1):
            for c in range(-k,k+1):
                d=np.sqrt(a*a+c*c+(b/sq)**2)
                if d<R-.4 or (d<R+.35 and w.r.random()<den*.6): leaf(w,cx+a,cy+b,cz+c,n)
def bigoak(w,x,y,z,h=9,kind="oak"):
    r=w.r; e=r.uniform(0,6.28)
    for a in(0,1):
        for b in(0,1):
            for i in range(h+(a==b)): w.set(x+a,y+i,z+b,kind+"_log")
    for a,b in((-1,0),(2,1),(0,-1),(1,2)):
        for i in range(int(r.integers(1,3))): w.set(x+a,y+i,z+b,kind+"_log")
    blob(w,x,y+h+1,z,4.1,kind+"_leaves")
    for k in range(4):
        a=e+k*1.571+r.uniform(-.3,.3); q=3.4; bx,bz=x+np.cos(a)*q,z+np.sin(a)*q; by=y+h-3+int(r.integers(0,3))
        for t in np.linspace(0,1,6): w.set(int(round(x+(bx-x)*t)),int(round(y+h-5+(by-y-h+5)*t)),int(round(z+(bz-z)*t)),kind+"_log")
        blob(w,int(round(bx)),by+1,int(round(bz)),2.9,kind+"_leaves")
def spruce(w,x,y,z,h=None):
    r=w.r; h=h or int(r.integers(9,14)); R=1
    for i in range(h,1,-1):
        q=0 if i==h else R
        for a in range(-q,q+1):
            for b in range(-q,q+1):
                if q and abs(a)==q and abs(b)==q: continue
                leaf(w,x+a,y+i,z+b,"spruce_leaves")
        R=(1 if R>=min(3,1+(h-i)//3) else R+1)
    for i in range(h): w.set(x,y+i,z,"spruce_log")
def palm(w,x,y,z,h=7,lean=(1,0)):
    px,pz=x,z
    for i in range(h):
        px=x+int(round(lean[0]*(i/h)**1.7*2.2)); pz=z+int(round(lean[1]*(i/h)**1.7*2.2)); w.set(px,y+i,pz,"palm_log")
    t=y+h; w.set(px,t,pz,"palm_leaves")
    for dx,dz in((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
        n=4 if dx*dz==0 else 3
        for k in range(1,n+1):
            leaf(w,px+dx*k,t+(1 if k==1 else 0 if k<n else -1),pz+dz*k,"palm_leaves")
            if k==n and dx*dz==0: leaf(w,px+dx*k,t-2,pz+dz*k,"palm_leaves")
    for dx,dz in((1,0),(0,1)): w.boxes.append(box((px+dx*.62+.25,t-.62,pz+dz*.62+.25),(px+dx*.62+.72,t-.12,pz+dz*.62+.72),"w_brown"))
def scatter(w,area,items,den,on=("grass",),avoid=None):
    """area x0 z0 x1 z1; items [(texture,weight,scale)]; clustered by noise."""
    x0,z0,x1,z1=area; P=np.array([i[1] for i in items],float); P/=P.sum(); ids={SPEC[o] for o in on}
    for x in range(max(0,x0),min(w.n[0],x1)):
        for z in range(max(0,z0),min(w.n[2],z1)):
            y=w.top(x,z)
            if y<1 or y>=w.n[1] or w.b[x,y,z] or int(w.b[x,y-1,z]) not in ids or (avoid and avoid(x,z)): continue
            if w.r.random()<den*(.35+1.3*vnoise(x,z,6,31)):
                t,_,s=items[int(w.r.choice(len(items),p=P))]; plant(w,x,y,z,t,s)
def plant(w,x,y,z,t,s=1.): j=w.r.uniform(-.18,.18,2); k=w.r.uniform(.86,1.1); w.plants.append([x+.5+j[0],y,z+.5+j[1],s*k,*(w.r.uniform(.9,1.08)*np.ones(3)),L[t],1.,w.r.uniform(-.35,.35)])
def stair(w,x,y,z,d,tex,flip=False):
    """d: side of the tall half (+x -x +z -z)"""
    lo,hi=((0,.5,0),(1,1,1)) if flip else ((0,0,0),(1,.5,1)); w.boxes.append(box(np.add((x,y,z),lo),np.add((x,y,z),hi),tex)); a=[0,0 if flip else .5,0]; b=[1,.5 if flip else 1,1]; i=0 if "x" in d else 2
    if d[0]=="+": a[i]=.5
    else: b[i]=.5
    w.boxes.append(box(np.add((x,y,z),a),np.add((x,y,z),b),tex))
def slab(w,x,y,z,tex,top=False): w.boxes.append(box((x,y+(.5 if top else 0),z),(x+1,y+(1 if top else .5),z+1),tex))
def fence(w,x,y,z,tex="oak",link=""):
    w.boxes.append(box((x+.375,y,z+.375),(x+.625,y+1,z+.625),tex))
    for d in link.split():
        for a in(.375,.75):
            lo=[x+.4375,y+a,z+.4375]; hi=[x+.5625,y+a+.1875,z+.5625]; i=0 if d[1]=="x" else 2
            if d[0]=="+": lo[i]+=.1875; hi[i]=(x if i==0 else z)+1
            else: hi[i]-=.1875; lo[i]=(x if i==0 else z)
            w.boxes.append(box(lo,hi,tex))
def fenceline(w,pts,tex="oak",y=None):
    S=set(pts)
    for x,z in pts: fence(w,x,y if y is not None else w.top(x,z),z,tex," ".join(d for d,q in(("+x",(x+1,z)),("-x",(x-1,z)),("+z",(x,z+1)),("-z",(x,z-1))) if q in S))
def lantern(w,x,y,z,hang=False):
    o=.32 if hang else 0; w.boxes.append(np.where(np.arange(15)==11,1.9,box((x+.3125,y+o,z+.3125),(x+.6875,y+o+.45,z+.6875),"lantern")).astype(np.float32)); w.boxes.append(box((x+.36,y+o+.45,z+.36),(x+.64,y+o+.56,z+.64),"ironbar")); w.lights.append((x,y,z,14))
    if hang: w.boxes.append(box((x+.46,y+o+.56,z+.46),(x+.54,y+1,z+.54),"ironbar"))
def lamppost(w,x,z,h=3,tex="spruce",d="+x"):
    y=w.top(x,z); w.set(x,y,z,"cobble"); 
    for i in range(1,h+1): fence(w,x,y+i,z,tex,d if i==h else "")
    dx=1 if d=="+x" else -1 if d=="-x" else 0; dz=1 if d=="+z" else -1 if d=="-z" else 0; fence(w,x+dx,y+h,z+dz,tex,{"+x":"-x","-x":"+x","+z":"-z","-z":"+z"}[d]); lantern(w,x+dx,y+h-1,z+dz,True)
def window(w,x,y,z,axis,shut=None):
    a=[x,y,z]; b=[x+1,y+1,z+1]; i=2 if axis=="x" else 0; a[i]+=.44; b[i]-=.44; w.boxes.append(box(a,b,"glass"))
def house(w,x0,y,z0,W=7,D=6,H=4,wall="oak",post="oak_log",roof="spruce",base="cobble",door=None,chim=True,front="+z",flower=True):
    """ridge along x; front door on front side; hollow, lit inside."""
    r=w.r; x1,z1=x0+W-1,z0+D-1; door=door if door is not None else W//2; w.fill((x0,y,z0),(x1,y+H+D//2+1,z1),None); w.fill((x0,y-1,z0),(x1,y-1,z1),"oak")
    for x in range(x0,x1+1):
        for z in range(z0,z1+1):
            e=(x in(x0,x1))+(z in(z0,z1))
            for i in range(H):
                if e==2: w.set(x,y+i,z,post)
                elif e: w.set(x,y+i,z,(base if r.random()>.22 or base!="cobble" else "mossy") if i==0 else wall)
    zf=z1 if front=="+z" else z0; zb=z0 if front=="+z" else z1; dx=x0+door; o=1 if front=="+z" else -1
    for i,t in((0,"door_bot"),(1,"door_top")):
        w.set(dx,y+i,zf,None); f=.80 if o==1 else .02; w.boxes.append(box((dx,y+i,zf+f),(dx+1,y+i+1,zf+f+.18),t))
    stair(w,dx,y-0,zf+o,"-z" if o==1 else "+z","cobble") if False else slab(w,dx,y-.5 if False else y,zf+o,"stonebrick") if False else None
    for x in [q for q in range(x0+1,x1) if abs(q-dx)>1 and (q-dx)%2==0]:
        w.set(x,y+1,zf,None); window(w,x,y+1,zf,"x")
        if H>4: w.set(x,y+2,zf,None); window(w,x,y+2,zf,"x")
        for s in(-.24,1.02): w.boxes.append(box((x+s,y+1,zf+(1.0 if o==1 else -.1)),(x+s+.22,y+2,zf+(1.1 if o==1 else 0)),roof))
        if flower:
            w.boxes.append(box((x,y+.62,zf+(1. if o==1 else -.32)),(x+1,y+.95,zf+(1.32 if o==1 else 0)),"spruce")); 
            for q in(.25,.72): w.plants.append([x+q,y+.9,zf+(1.16 if o==1 else -.16),.55,1,1,1,L[str(r.choice(["poppy","daisy","cornflower","dandelion"]))],1.,q])
    for z in range(z0+2,z1-1,2):
        for xx in(x0,x1): w.set(xx,y+1,z,None); window(w,xx,y+1,z,"z")
    for x in(x0+2,): w.set(x,y+1,zb,None); window(w,x,y+1,zb,"x")
    for k in range(D//2+1):                      # stair roof with one block overhang
        a,b=z0-1+k,z1+1-k
        if a>b: break
        for x in range(x0-1,x1+2):
            if a==b: slab(w,x,y+H+k-0,a,roof)
            else: stair(w,x,y+H+k-1 if False else y+H+k,a,"+z",roof); stair(w,x,y+H+k,b,"-z",roof)
        for x in(x0,x1):
            for z in range(a+1,b): w.set(x,y+H+k,z,wall if (z,k)!=((z0+z1)//2,1) else "glass")
        if k: 
            for x in(x0-1,x1+1):
                for z in(a,b): stair(w,x,y+H+k-1,z,"+z" if z==b else "-z",roof,flip=True) if a<b else None
    if D%2==0:
        k=D//2+1
        for x in range(x0-1,x1+2): slab(w,x,y+H+k,z0-1+k-0,roof); slab(w,x,y+H+k,z0-2+k,roof)
    if chim:
        cx,cz=x1-1,zb+(1 if o==1 else -1)
        for i in range(H,H+D//2+4): w.set(cx,y+i,cz,"brick" if i>H else "cobble")
        w.boxes.append(box((cx-.08,y+H+D//2+4,cz-.08),(cx+1.08,y+H+D//2+4.2,cz+1.08),"stonebrick")); w.smoke=getattr(w,"smoke",[])+[(cx+.5,y+H+D//2+4.4,cz+.5)]
    w.lights.append((x0+W//2,y+2,z0+D//2,15)); lantern(w,dx-1 if dx-1>x0 else dx+1,y+2,zf+o); w.boxes.append(box((dx-.6 if dx-1>x0 else dx+1.4,y+1.86,zf+(1 if o==1 else -.68)),(dx-.4 if dx-1>x0 else dx+1.6,y+2,zf+(1.68 if o==1 else 0)),"ironbar"))
def barrel(w,x,y,z): w.boxes+=[box((x+.03,y,z+.03),(x+.97,y+1,z+.97),["spruce","spruce","oak_top","oak_top","spruce","spruce"])]+[box((x,y+h,z),(x+1,y+h+.1,z+1),"ironbar") for h in(.16,.74)]
def chest(w,x,y,z): w.boxes+=[box((x+.06,y,z+.06),(x+.94,y+.62,z+.94),"oak"),box((x+.06,y+.64,z+.06),(x+.94,y+.90,z+.94),"oak"),box((x+.09,y+.60,z+.09),(x+.91,y+.66,z+.91),"dark"),box((x+.42,y+.46,z+.94),(x+.58,y+.72,z+1.0),"iron")]
def boat(m,sky=1.):
    o=[]; b=lambda a,c,t:o.append(box(a,c,t,m,None,sky)); b((-.62,0,-1.15),(.62,.14,1.15),"oak"); [b((s*.62-.07,.05,-1.15),(s*.62+.07,.56,1.15),"oak") for s in(1,-1)]; [b((-.55,.05,s*1.15-.07),(.55,.56,s*1.15+.07),"oak") for s in(1,-1)]; b((-.55,.30,-.25),(.55,.38,.10),"spruce")
    for s in(1,-1): q=m@T(s*.68,.55,.1)@RZ(-s*.55); o.append(box((0 if s>0 else -1.25,-.04,-.04),(1.25 if s>0 else 0,.04,.04),"spruce",q)); o.append(box((1.0 if s>0 else -1.5,-.05,-.14),(1.5 if s>0 else -1.0,.05,.14),"oak",q))
    return np.concatenate(o)
def campfire(w,x,y,z,t=0):
    for a in(.1,.65): w.boxes.append(box((x,y,z+a),(x+1,y+.25,z+a+.25),["oak_top","oak_top"]+["oak_log"]*4)); w.boxes.append(box((x+a,y+.25,z),(x+a+.25,y+.5,z+1),["oak_log"]*4+["oak_top"]*2))
    w.fires=getattr(w,"fires",[])+[(x+.5,y+.2,z+.5,1.05)]; w.lights.append((x,y,z,15))
# water surfaces: vertices p3 n3 sky1
def wquad(a,b,c,d,n=(0,1,0),s=1.): return np.array([[*k,*n,s] for k in(a,b,c,a,c,d)],np.float32)
def sea(y,R=1500): return wquad((-R,y,-R),(R,y,-R),(R,y,R),(-R,y,R))
def pool(cells,y): return np.concatenate([wquad((x,y,z),(x+1,y,z),(x+1,y,z+1),(x,y,z+1)) for x,z in cells])
def fall(x,z,y0,y1,d,wd=1):
    """falling water sheet on side d of column x,z (thick block with faces)"""
    a,b=(x,z); o=[]; e=.06; X0,X1,Z0,Z1=a+e,a+wd-e,b+e,b+1-e
    if "x" in d: X0,X1,Z0,Z1=a+e,a+1-e,b+e,b+wd-e
    for p,q,n in(((X0,Z1),(X1,Z1),(0,0,1)),((X1,Z0),(X0,Z0),(0,0,-1)),((X1,Z1),(X1,Z0),(1,0,0)),((X0,Z0),(X0,Z1),(-1,0,0))): o.append(wquad((p[0],y1,p[1]),(q[0],y1,q[1]),(q[0],y0,q[1]),(p[0],y0,p[1]),n))
    return np.concatenate(o)
def fires(w,t):
    o=[]; f=f"fire{int(t*12)%8}"
    for x,y,z,s in getattr(w,"fires",[]):
        for a in(.785,-.785): q=box((-.5*s,0,-.001),(.5*s,s,.001),f,T(x,y,z)@RY(a),[(16,16)]*6); q[:,11]=2.; o.append(q)
    return o
def puffs(pts,t,seed=1,n=16,col=(.55,.56,.58),rise=1.1,size=.34,life=3.2):
    r=np.random.default_rng(seed); o=[]
    for x,y,z in pts:
        for i in range(n):
            u=((t/life+i/n)%1); a=r.uniform(-1,1,3); o.append([x+a[0]*.12+u*u*1.3*(.6+.3*a[2]),y+u*life*rise,z+a[1]*.12+u*.4*a[1],size*(.45+1.1*u),*(np.array(col)*(1+.14*a[2])),.75*(1-u)**1.2])
    return np.array(o,np.float32).reshape(-1,8)
