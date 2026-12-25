"""Material library: original 16x16 pixel textures in a texture array (no bleeding, correct mip-maps)."""
import numpy as np
L={}; ARR=[]
def add(n,im):
    im=np.asarray(im); h,w=im.shape[:2]
    if im.shape[2]==3: im=np.dstack([im,np.full((h,w),255)])
    o=np.zeros((16,16,4)); o[:h,:w]=im
    if w<16: o[:h,w:]=im[:,-1:]
    if h<16: o[h:]=o[h-1:h]
    if (o[...,3]<128).any() and (o[...,3]>=128).any(): o[o[...,3]<128,:3]=o[o[...,3]>=128,:3].mean(0)
    L[n]=len(ARR); ARR.append(np.clip(o,0,255).astype(np.uint8))
def nz(r,s,p=16):
    """tiling value noise with cell size s, 0..1"""
    k=max(1,p//s); g=r.random((k,k)); y,x=np.mgrid[0:p,0:p]/s; a=y.astype(int)%k; b=x.astype(int)%k; fy=y%1; fx=x%1
    return g[a,b]*(1-fy)*(1-fx)+g[(a+1)%k,b]*fy*(1-fx)+g[a,(b+1)%k]*(1-fy)*fx+g[(a+1)%k,(b+1)%k]*fy*fx
def ramp(v,cols):
    v=(v.argsort(axis=None).argsort()/v.size).reshape(v.shape); return np.array(cols,float)[np.clip((v*len(cols)).astype(int),0,len(cols)-1)]
def rows(s,p): return np.array([[(*p[c],255) if c in p else (0,0,0,0) for c in l] for l in s],float)
def build():
    r=np.random.default_rng(7); R=lambda:r.random((16,16)); mix=lambda *a:sum(w*(nz(r,s) if s>1 else R()) for s,w in a)
    G=[(86,138,48),(96,150,56),(105,161,62),(114,171,69),(126,182,78)]; g=ramp(mix((1,1),(4,.7),(2,.4)),G); add("grass_top",g)
    D=[(92,66,46),(108,78,54),(122,89,62),(134,98,69),(148,110,79)]; d=ramp(mix((1,1),(2,.8)),D); d[r.random((16,16))>.965]=(150,142,132); add("dirt",d)
    s=ramp(mix((1,1),(2,.8)),D); e=ramp(R(),G)
    for x in range(16):
        k=int(r.choice([2,3,3,4,4,5,6])); s[:k,x]=e[:k,x]; s[k,x]*=.72
    add("grass_side",s)
    p=ramp(mix((1,1),(4,.6)),[(148,122,70),(158,132,78),(168,142,86),(178,152,94)]); add("path_top",p); q=ramp(mix((1,1),(2,.8)),D); q[:2]=p[:2]; q[2]*=.75; add("path_side",q)
    fs=ramp(mix((1,1),(2,.5)),[(70,46,30),(82,55,36),(94,64,42)]); fs[::4]*=.72; fs[1::4]*=1.12; add("farmland",fs)
    S=[(108,108,110),(117,117,119),(125,125,127),(133,133,135)]
    def streak(c,k=3): v=R()*.5; w=r.random((16,16)); w=sum(np.roll(w,i,1) for i in range(k))/k; return ramp(v+w*2,c)
    st=streak(S,4); add("stone",st); add("andesite",ramp(mix((2,1),(1,.7)),[(118,120,120),(130,132,132),(142,144,143),(154,156,154)]))
    def cob(c,dark,seed,n=11):
        q=np.random.default_rng(seed); yy,xx=np.mgrid[0:16,0:16]; P=[]
        while len(P)<n:
            a=q.uniform(0,16,2)
            if all(np.hypot((a[0]-b[0]+8)%16-8,(a[1]-b[1]+8)%16-8)>3.6 for b in P): P.append(a)
            elif q.random()<.002: n-=1
        dd=np.stack([np.hypot((yy-a+8)%16-8,((xx-b+8)%16-8)*.85) for a,b in P]); o=np.sort(dd,0); i=dd.argmin(0); ed=(o[1]-o[0])<1.05
        v=q.uniform(-.13,.13,len(P))[i]+q.uniform(-.05,.05,(16,16)); hi=np.roll(ed,1,0)&~ed; lo=np.roll(ed,-1,0)&~ed; v=v+hi*.14-lo*.1; im=np.array(c)*(1+v[...,None]); im[ed]=dark; return im
    c=cob((128,128,129),(74,74,77),3); add("cobble",c); m=c.copy(); w=nz(r,4)+.4*R()>.82; m[w]=ramp(R(),[(74,104,48),(88,120,56),(100,134,62)])[w]; add("mossy",m)
    b=streak([(118,118,120),(126,126,128),(134,134,136)]); b[[7,15]]=(84,84,87); b[:7,15]=b[8:15,7]=(84,84,87); b[[0,8]]*=1.1; add("stonebrick",b)
    br=ramp(R(),[(142,78,62),(154,86,68),(164,95,76)])
    for y in range(16):
        if y%4==3: br[y]=(168,158,148)
        else: br[y,[7,15] if (y//4)%2 else [3,11]]=(168,158,148)
    add("brick",br); add("sand",ramp(mix((1,1),(2,.5)),[(214,202,156),(220,209,165),(226,216,174),(231,222,184)])); 
    ss=ramp(R(),[(212,198,148),(220,207,160),(226,215,170)]); ss[[4,10,15]]*=.86; ss[[0,5,11]]*=1.05; add("sandstone",ss)
    add("gravel",cob((136,130,127),(98,92,91),9,22)); add("clay",ramp(mix((2,1),(1,.5)),[(150,156,168),(160,166,178),(168,174,186)]))
    def planks(n,c,lnk):
        o=np.zeros((16,16,3)); J=[6,13,2,10]
        for k in range(4):
            w=r.random((3,16)); w=sum(np.roll(w,i,1) for i in range(5)); o[k*4:k*4+3]=ramp(w+r.random((3,16))*.4,c); o[k*4+3]=lnk; o[k*4:k*4+3,J[k]]=lnk; o[k*4]*=1.05
        add(n,o)
    planks("oak",[(152,122,72),(164,133,80),(174,143,88),(184,153,96)],(116,90,50)); planks("spruce",[(96,70,40),(106,78,46),(116,87,52),(125,95,58)],(70,50,28)); planks("birch",[(188,174,120),(196,182,128),(204,190,138),(212,199,148)],(152,136,88)); planks("dark",[(58,38,20),(66,44,24),(74,50,28),(82,57,33)],(38,24,12))
    def log(n,c,top):
        o=np.zeros((16,16,3)); w=r.random((16,16)); w=sum(np.roll(w,i,0) for i in range(6))+np.tile(r.random(16)*3,(16,1)); add(n+"_log",ramp(w,c))
        y,x=np.mgrid[0:16,0:16]; k=np.maximum(abs(x-7.5),abs(y-7.5)).astype(int); t=np.array([top[0] if i%2 else top[1] for i in range(8)],float)[k]*(1+r.uniform(-.04,.04,(16,16,1))); t[k==7]=c[1]; add(n+"_top",t)
    log("oak",[(78,60,36),(92,72,43),(106,84,51),(120,96,60)],[(176,142,86),(152,120,72)]); log("spruce",[(44,29,15),(54,36,19),(64,43,23),(74,51,28)],[(120,90,54),(100,74,44)]); log("dark",[(42,32,20),(52,40,25),(62,48,31),(72,57,38)],[(84,58,34),(68,46,26)]); log("palm",[(118,94,58),(132,106,66),(146,119,76),(158,130,86)],[(180,150,96),(160,130,82)])
    bl=ramp(R(),[(206,208,202),(216,218,212),(226,228,222),(234,235,230)])
    for y,x,n in [(1,2,5),(3,10,4),(5,0,3),(6,6,6),(9,12,4),(10,3,4),(12,8,5),(14,0,4),(14,13,3)]: bl[y,[(x+i)%16 for i in range(n)]]=(48,46,42); bl[(y+1)%16,(x+1)%16]=(98,94,86)
    add("birch_log",bl); y,x=np.mgrid[0:16,0:16]; k=np.maximum(abs(x-7.5),abs(y-7.5)).astype(int); t=np.array([(196,180,128) if i%2 else (180,164,112) for i in range(8)],float)[k]; t[k==7]=(214,216,210); add("birch_top",t)
    def leaves(n,c,h=.2): v=mix((1,1),(2,.9)); a=R()+.35*nz(r,2)>h+.17; add(n,np.dstack([ramp(v,c),a*255]))
    leaves("oak_leaves",[(40,84,20),(52,102,27),(64,120,34),(78,138,42),(94,154,52)]); leaves("birch_leaves",[(76,112,42),(92,130,50),(108,148,60),(126,164,72)]); leaves("spruce_leaves",[(28,58,34),(36,72,42),(46,86,50),(58,100,60)],.14); leaves("dark_leaves",[(30,70,18),(40,86,24),(50,102,30),(62,118,38)],.13); leaves("palm_leaves",[(52,112,30),(66,132,38),(82,152,46),(100,170,58)],.1); leaves("bush",[(52,98,28),(66,118,36),(82,136,46),(98,154,56)],.12)
    gl=np.zeros((16,16,4)); gl[0]=gl[-1]=gl[:,0]=gl[:,-1]=(196,222,230,255)
    for i,j in [(3,4),(4,3),(5,2),(3,5),(10,12),(11,11),(12,10)]: gl[i,j]=(232,246,250,255)
    add("glass",gl)
    def met(n,c): o=ramp(np.tile(r.random((16,1)),(1,16))+R()*.4,c); o[0]=o[:,0]=np.array(c[-1])*1.06; o[-1]=o[:,-1]=np.array(c[0])*.82; add(n,o)
    met("iron",[(206,206,206),(214,214,214),(222,222,222),(230,230,230)]); met("gold",[(232,184,44),(242,200,58),(250,214,76),(255,230,104)]); met("diamond",[(78,206,202),(96,220,214),(116,232,226),(146,242,236)])
    add("obsidian",ramp(mix((2,1),(1,.8)),[(14,10,22),(22,15,34),(32,22,50),(52,36,78)]))
    def ore(n,c1,c2):
        o=streak(S,4)
        for y,x in [(2,3),(3,4),(2,4),(3,3),(4,10),(5,11),(5,10),(4,11),(9,5),(10,6),(9,6),(12,12),(13,11),(12,11),(13,12),(7,13),(13,3),(14,4),(13,4)]: o[y,x]=c1 if (x+y)%3 else c2; o[(y+1)%16,x]=o[(y+1)%16,x]*.86
        add(n,o)
    ore("coal_ore",(44,44,46),(66,66,68)); ore("iron_ore",(212,172,144),(232,200,176)); ore("gold_ore",(246,208,70),(255,238,150)); ore("diamond_ore",(88,214,208),(178,244,240))
    y,x=np.mgrid[0:16,0:16]/16*2*np.pi; v=np.sin(x+y)+.8*np.sin(2*x-y+1)+.6*np.sin(x+2*y+2)+.3*np.sin(3*x+y); add("lava",ramp(v+R()*.3,[(206,74,12),(218,92,16),(230,112,24),(240,140,38),(250,176,66),(255,214,112)]))
    h=np.zeros((16,16,3)); h[:]=ramp(np.tile(r.random((1,16)),(16,1))+R()*.6,[(176,144,28),(196,164,38),(212,180,50),(224,194,66)]); h[[3,12]]=(150,58,34); add("hay",h); y,x=np.mgrid[0:16,0:16]; k=np.maximum(abs(x-7.5),abs(y-7.5)).astype(int); add("hay_top",ramp(R()+k%2*.6,[(180,148,30),(200,168,42),(218,186,56),(230,200,76)]))
    def wool(n,c): c=np.array(c); v=mix((2,.7),(1,1)); add(n,ramp(v,[c*.88,c*.94,c,c*1.05]))
    for n,c in dict(red=(172,42,36),white=(232,234,234),blue=(58,82,166),yellow=(240,188,48),teal=(36,132,134),green=(92,128,34),brown=(122,80,48),orange=(236,120,26)).items(): wool("w_"+n,c)
    # door halves, lantern, trims
    dr=np.zeros((16,16,3)); dr[:]=ramp(R(),[(150,118,68),(162,130,78),(172,140,86)]); dr[:,[0,15]]=(112,86,48); dr[0]=(112,86,48); dl=dr.copy(); dl[-1]=(112,86,48); dl[0]=dr[5]
    dr[3:8,3:7]=dr[3:8,9:13]=(120,170,196); dr[3:8,3]=dr[3:8,9]=(176,212,226); dr[10:14,3:13]=np.array((140,110,62)); dl[3:12,3:7]=dl[3:12,9:13]=(136,106,60); dl[3,3:7]=dl[3,9:13]=(112,86,48); dl[1,12:14]=(70,70,74); add("door_top",dr); add("door_bot",dl)
    ln=np.zeros((16,16,3)); ln[:]=(58,62,74); ln[3:13,3:13]=ramp(R()[:10,:10],[(255,196,92),(255,214,122),(255,232,164)]); ln[3:13,7:9]=(74,78,92); add("lantern",ln); add("ironbar",ramp(R(),[(58,62,74),(66,70,84),(76,80,94)]))
    # bouncy jelly block: violet with bubbles (own design)
    sl=ramp(mix((4,1),(1,.35)),[(150,86,208),(164,98,220),(178,112,230),(192,128,238)]); sl[0]=sl[:,0]=(214,164,250); sl[-1]=sl[:,-1]=(118,62,176)
    for y,x,k in((3,4,3),(8,10,4),(11,4,2),(4,11,2)): sl[y:y+k,x:x+k]=(206,154,248); sl[y,x]=(244,226,255); sl[y+k-1,x+k-1]=(150,92,206)
    add("slime",sl)
    # blast crate: slate box, hazard band, glowing core (own design)
    t=ramp(mix((1,1),(2,.6)),[(52,58,70),(60,66,80),(68,75,90)]); t[[0,-1]]=(34,38,48); t[:,[0,-1]]=(34,38,48)
    for y in range(5,11):
        for x in range(1,15): t[y,x]=(250,196,40) if ((x+y)//3)%2 else (28,28,32)
    t[[4,11],1:15]=(92,100,118); add("tnt_side",t); tt=ramp(R(),[(52,58,70),(60,66,80),(68,75,90)]); tt[[0,-1]]=tt[:,[0,-1]]=(34,38,48); tt[4:12,4:12]=(28,28,32); tt[5:11,5:11]=(255,120,36); tt[6:10,6:10]=(255,206,96); add("tnt_top",tt)
    ch=ramp(mix((1,1),(2,.8)),[(24,20,18),(34,29,26),(46,39,35),(58,50,45)]); e=R()>.93; ch[e]=ramp(R(),[(214,84,18),(244,140,40)])[e]; add("char",ch)
    q=np.random.default_rng(3); cr=np.zeros((16,16),bool); P0=[(8,8)]
    for k in range(4):
        for _ in range(2):
            y,x=P0[q.integers(len(P0))]; dy,dx=[(1,1),(-1,1),(1,-1),(-1,-1),(0,1),(1,0),(0,-1),(-1,0)][q.integers(8)]
            for _ in range(int(q.integers(3,7))):
                y+=dy if q.random()<.8 else 0; x+=dx if q.random()<.8 else 0
                if 0<=y<16 and 0<=x<16: cr[y,x]=True; P0.append((y,x))
        im=np.zeros((16,16,4)); im[cr]=(58,50,44,255); add(f"crack{k}",im)
    def plant(n,f): im=np.zeros((16,16,4)); f(im); add(n,im)
    def tg(seed,hh,C):
        def f(im):
            q=np.random.default_rng(seed)
            for x in range(1,15):
                if q.random()<.86:
                    n=int(q.integers(hh//2,hh)); s=q.choice([-1,1]); c=np.array(C[q.integers(len(C))])
                    for k in range(n): im[15-k,np.clip(x+(s if k>n*.62 else 0)+(s if k>n*.88 else 0),0,15)]=(*c*(.72+.36*k/n),255)
        return f
    TG=[(92,150,46),(108,168,56),(82,136,40),(122,182,66)]; plant("tg1",tg(1,14,TG)); plant("tg2",tg(5,11,TG)); plant("tg3",tg(9,8,TG)); plant("fern",tg(14,15,[(66,122,38),(78,138,46),(56,108,32)])); plant("wheat",tg(3,15,[(196,164,52),(214,184,70),(178,150,44),(154,150,48)])); plant("dry",tg(8,9,[(132,98,52),(150,114,62)])); plant("reed",tg(12,16,[(128,182,82),(146,200,98),(112,166,70)]))
    def fl(c,m,dy=0):
        def f(im):
            im[7+dy:16,7]=(62,118,36,255); im[7+dy:16,8]=(78,138,46,255); im[12,9:11]=im[11,10]=im[13,5:7]=im[12,5]=(84,146,50,255); C=np.array(c)
            for y,l in enumerate([".##.##",".#####","######","##oo##",".#oo#.","..##.."]):
                for x,ch in enumerate(l):
                    if ch!=".": im[2+dy+y,5+x]=(*(C*(1.08-.06*y) if ch=="#" else m),255)
        return f
    for n,c,m,dy in [("poppy",(214,38,32),(50,24,22),0),("dandelion",(252,216,46),(236,164,28),4),("cornflower",(88,128,236),(48,66,172),1),("daisy",(244,246,246),(246,206,54),2),("allium",(184,112,220),(150,76,190),0),("tulip",(240,128,50),(250,180,80),1)]: plant(n,fl(c,m,dy))
    F=[]; q=np.random.default_rng(11); bb=np.zeros((22,16)); C=[(0,0,0,0),(176,44,8,255),(212,72,10,255),(232,104,18,255),(244,144,32,255),(252,184,58,255),(255,220,110,255),(255,244,190,255)]
    for f in range(48):
        bb[-1]=7
        for y_ in range(21): i=np.clip(np.arange(16)+q.integers(-1,2,16),0,15); bb[y_]=np.maximum(0,bb[y_+1,i]-q.choice([0,0,0,1,1],16))
        if f>=40: F.append(np.array(C,float)[bb[-17:-1].astype(int)])
    for i,f in enumerate(F): add(f"fire{i}",f)
def png(path):
    from PIL import Image
    n=len(ARR); w=16; h=-(-n//w); o=np.full((h*18,w*18,4),255,np.uint8)
    for i,a in enumerate(ARR): y,x=divmod(i,w); o[y*18+1:y*18+17,x*18+1:x*18+17]=a
    Image.fromarray(o).resize((w*18*4,h*18*4),0).save(path)
build()
