"""Voxel world: block ids -> mesh with smooth corner shading (AO), sky light and block light baked per corner."""
import numpy as np
from .materials import L
OP,CUT=1,2
SPEC={}; NAMES=["air"]; TEX=[(0,0,0)]; KIND=[0]; GLOW=[0]; TINT=[0]
def reg(n,side,top=None,bot=None,kind=OP,glow=0,tint=0): SPEC[n]=len(NAMES); NAMES.append(n); s=L[side]; t=L[top] if top else s; TEX.append((s,t,L[bot] if bot else t)); KIND.append(kind); GLOW.append(glow); TINT.append(tint)
reg("grass","grass_side","grass_top","dirt",tint=1); reg("path","path_side","path_top","dirt"); reg("farmland","dirt","farmland","dirt"); reg("ovenbrick","brick")
for n in "dirt stone andesite cobble mossy stonebrick brick sand sandstone gravel clay oak spruce birch dark iron gold diamond obsidian coal_ore iron_ore gold_ore diamond_ore".split(): reg(n,n)
for n in "oak spruce dark palm birch".split(): reg(n+"_log",n+"_log",n+"_top")
for n in "oak birch spruce dark palm".split(): reg(n+"_leaves",n+"_leaves",kind=CUT,tint=2)
reg("tnt","tnt_side","tnt_top"); reg("slime","slime"); reg("char","char"); reg("bush","bush",kind=CUT,tint=2); reg("glass","glass",kind=CUT); reg("lava","lava",kind=OP,glow=15); reg("hay","hay","hay_top"); reg("lanternblk","lantern",glow=15)
for n in "red white blue yellow teal green brown orange".split(): reg("w_"+n,"w_"+n)
TEX=np.array(TEX); KIND=np.array(KIND); GLOW=np.array(GLOW); TINT=np.array(TINT)
#        normal      top-left   right      down       texture slot
FACES=[((1,0,0),(1,1,1),(0,0,-1),(0,-1,0),0),((-1,0,0),(0,1,0),(0,0,1),(0,-1,0),0),((0,1,0),(0,1,0),(1,0,0),(0,0,1),1),((0,-1,0),(0,0,1),(1,0,0),(0,0,-1),2),((0,0,1),(0,1,1),(1,0,0),(0,-1,0),0),((0,0,-1),(1,1,0),(-1,0,0),(0,-1,0),0)]
STRIDE=15 # pos3 uv2 layer1 normal3 ao1 sky1 block1 tint3
def vnoise(x,z,s,seed=0):
    x=np.asarray(x,float)/s; z=np.asarray(z,float)/s; i=np.floor(x).astype(np.int64); j=np.floor(z).astype(np.int64); u=x-i; v=z-j; u=u*u*(3-2*u); v=v*v*(3-2*v)
    def h(a,b): n=(a*374761393+b*668265263+seed*982451653)&0xffffffff; n=((n^(n>>13))*1274126177)&0xffffffff; return ((n^(n>>16))&0xffff)/65535.
    return h(i,j)*(1-u)*(1-v)+h(i+1,j)*u*(1-v)+h(i,j+1)*(1-u)*v+h(i+1,j+1)*u*v
def fbm(x,z,s,seed=0,o=4): return sum(vnoise(x,z,s/2**k,seed+k*17)/2**k for k in range(o))/sum(1/2**k for k in range(o))
class World:
    def __init__(s,nx,ny,nz,seed=1): s.b=np.zeros((nx,ny,nz),np.uint8); s.n=(nx,ny,nz); s.r=np.random.default_rng(seed); s.boxes=[]; s.plants=[]; s.lights=[]; s.water=np.zeros((nx,ny,nz),bool); s.sea=None
    def ok(s,x,y,z): return 0<=x<s.n[0] and 0<=y<s.n[1] and 0<=z<s.n[2]
    def set(s,x,y,z,n,over=True):
        if s.ok(x,y,z) and (over or s.b[x,y,z]==0): s.b[x,y,z]=SPEC[n] if n else 0
    def get(s,x,y,z): return NAMES[s.b[x,y,z]] if s.ok(x,y,z) else "air"
    def fill(s,a,b,n): s.b[a[0]:b[0]+1,a[1]:b[1]+1,a[2]:b[2]+1]=SPEC[n] if n else 0
    def top(s,x,z):
        k=np.nonzero(KIND[s.b[x,:,z]]==OP)[0]; return int(k[-1])+1 if len(k) else 0
    def light(s):
        op=KIND[s.b]==OP; cut=KIND[s.b]==CUT; open_=np.cumprod((~op)[:,::-1],1)[:,::-1].astype(bool); leaf=np.cumsum(cut[:,::-1],1)[:,::-1]
        sky=np.where(open_,np.clip(15-leaf*1.6,5,15),0).astype(np.float32); blk=GLOW[s.b].astype(np.float32)
        for x,y,z,v in s.lights:
            if s.ok(int(x),int(y),int(z)): blk[int(x),int(y),int(z)]=v
        for a,n in((sky,13),(blk,14)):
            for _ in range(n):
                m=a.copy()
                for ax in range(3):
                    for d in(1,-1):
                        q=np.roll(a,d,ax); i=[slice(None)]*3; i[ax]=0 if d==1 else -1; q[tuple(i)]=0; np.maximum(m,q-1.,out=m)
                a[:]=np.where(op&(GLOW[s.b]==0),a*0,m)
        s.sky,s.blk=sky/15,blk/15; return op
    def at(s,p):
        x,y,z=(int(np.floor(v)) for v in p); return (float(s.sky[x,y,z]),float(s.blk[x,y,z])) if s.ok(x,y,z) else (1.,0.)
    def mesh(s,tint=(1,1,1)):
        op=s.light(); P=lambda a,v:np.pad(a,1,constant_values=v); O=P(op,False); K=P(s.sky,1.); B=P(s.blk,0.); ID=P(s.b,0); out=[]
        for n,o,U,D,slot in FACES:
            n,o,U,D=(np.array(v) for v in(n,o,U,D)); c=np.argwhere(s.b>0); q=c+1+n; k=KIND[s.b[tuple(c.T)]]; nb=O[tuple(q.T)]; same=(ID[tuple(q.T)]==s.b[tuple(c.T)])&(k==CUT)&np.isin(s.b[tuple(c.T)],[SPEC["glass"]])
            m=~nb&~same
            if s.sea is not None: m&=~((c[:,1]==0)&(n[1]==-1))
            c=c[m]; q=q[m]; ids=s.b[tuple(c.T)]; N=len(c)
            if not N: continue
            V=np.zeros((N,4,STRIDE),np.float32); ao=np.zeros((N,4))
            for j,(a,b) in enumerate(((0,0),(1,0),(1,1),(0,1))):
                su,sd=(2*a-1)*U,(2*b-1)*D; i1,i2,i3=(tuple((q+w).T) for w in(su,sd,su+sd)); f=tuple(q.T); s1,s2,s3=O[i1],O[i2],O[i3]
                h=np.where(s1&s2,0,3-(s1.astype(int)+s2+s3)); ao[:,j]=np.array([.42,.62,.82,1.])[h]
                w1,w2,w3=~s1,~s2,~s3&~(s1&s2); tot=1+w1+w2+w3
                V[:,j,10]=(K[f]+K[i1]*w1+K[i2]*w2+K[i3]*w3)/tot; V[:,j,11]=(B[f]+B[i1]*w1+B[i2]*w2+B[i3]*w3)/tot
                V[:,j,:3]=c+o+a*U+b*D; V[:,j,3:5]=(a,b)
            V[:,:,9]=ao; V[:,:,5]=TEX[ids,slot][:,None]; V[:,:,6:9]=n; g=np.where(GLOW[ids]>0)[0]; V[g,:,11]=2.
            low=np.isin(ids,[SPEC["path"],SPEC["farmland"]])
            t=TINT[ids]; vx=V[:,:,0]; vz=V[:,:,2]; h=fbm(vx,vz,26,5,2)-.5; h2=vnoise(c[:,0],c[:,2],7,9)[:,None]-.5
            V[:,:,12:15]=1
            for ch,(ga,la) in enumerate(((.42,.34),(.10,.18),(.12,.10))): V[:,:,12+ch]=np.where((t==1)[:,None]&(slot==1),1+ga*h,np.where((t==2)[:,None],1+la*h2*1.3,1))
            flip=ao[:,0]+ao[:,2]<ao[:,1]+ao[:,3]; I=np.where(flip[:,None],[[1,2,3,1,3,0]],[[0,1,2,0,2,3]]); out.append(np.take_along_axis(V,I[...,None],1).reshape(-1,STRIDE))
        if s.boxes:
            for b in s.boxes: k=s.at(b[:,:3].mean(0)+b[0,6:9]*0); b[:,10]=max(k[0],.35); b[:,11]=np.maximum(b[:,11],k[1])
            out+=s.boxes
        return np.concatenate(out) if out else np.zeros((0,STRIDE),np.float32)      # an island can be completely gone
I4=np.eye(4)
def T(x,y,z): m=np.eye(4); m[:3,3]=x,y,z; return m
def RX(a): c,s=np.cos(a),np.sin(a); m=np.eye(4); m[1:3,1:3]=[[c,-s],[s,c]]; return m
def RY(a): c,s=np.cos(a),np.sin(a); m=np.eye(4); m[0,0]=m[2,2]=c; m[0,2]=s; m[2,0]=-s; return m
def RZ(a): c,s=np.cos(a),np.sin(a); m=np.eye(4); m[:2,:2]=[[c,-s],[s,c]]; return m
def box(lo,hi,tex,m=None,uv=None,sky=1.,blk=0.,tint=(1,1,1)):
    """Any cuboid. tex: name or 6 names (+x,-x,+y,-y,+z,-z). uv None = texture cropped by the box's place inside its block (no stretching); uv 'fit' = pixel size taken from uv sizes."""
    lo=np.array(lo,float); hi=np.array(hi,float); o=[]; tex=[tex]*6 if isinstance(tex,str) else tex
    for i,(n,c,U,D,_) in enumerate(FACES):
        c,U,D,n=(np.array(v,float) for v in(c,U,D,n)); sz=hi-lo; p0=lo+c*sz; w=abs(U)@sz; h=abs(D)@sz; q=[]
        if uv is None:
            u0=(p0@U)%1; v0=(p0@D)%1
            if u0+w>1.0001: u0=0
            if v0+h>1.0001: v0=0
            r=(u0,v0,u0+min(w,1),v0+min(h,1))
        else: r=(0,0,uv[i][0]/16,uv[i][1]/16)
        for a,b in((0,0),(1,0),(1,1),(0,0),(1,1),(0,1)): q.append([*(p0+a*U*w+b*D*h),r[0]+(r[2]-r[0])*a,r[1]+(r[3]-r[1])*b,L[tex[i]],*n,1,sky,blk,*tint])
        o.append(q)
    v=np.array(o,np.float32).reshape(-1,STRIDE)
    if m is not None: v[:,:3]=(v[:,:3]@m[:3,:3].T+m[:3,3]); v[:,6:9]=v[:,6:9]@m[:3,:3].T
    return v
