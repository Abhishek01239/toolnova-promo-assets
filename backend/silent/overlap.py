"""Nothing may stick into anything else, as in the real game. Finds overlaps between Munch, hands, held things, blocks, house parts and plants over the whole film.
python3 backend/silent/overlap.py story.json [step seconds]"""
import sys,os,json
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
def boxes(v):
    """every cuboid is 36 vertices -> centre, 3 axes, half sizes"""
    v=np.asarray(v)[:,:3].reshape(-1,36,3); o=[]
    for q in v:
        c=(q.min(0)+q.max(0))/2; c=q.mean(0); f=q.reshape(6,6,3).mean(1)-c; A=[];h=[]
        for i in(0,2,4): l=np.linalg.norm(f[i]); A.append(f[i]/max(l,1e-9)); h.append(l)
        o.append((c,np.array(A),np.array(h)))
    return o
def pts(b,n=5,sh=.999): c,A,h=b; g=np.linspace(-sh,sh,n); G=np.stack(np.meshgrid(g,g,g,indexing="ij"),-1).reshape(-1,3); return c+(G*h)@A
def depth(P,b): c,A,h=b; q=h-np.abs((P-c)@A.T); return float(np.max(q.min(1)))              # how deep the deepest point sits inside box b
def pair(Xs,Ys):
    m=0.
    for x in Xs:
        rx=np.linalg.norm(x[2])
        for y in Ys:
            if np.linalg.norm(x[0]-y[0])<rx+np.linalg.norm(y[2]): m=max(m,depth(pts(x),y),depth(pts(y),x))
    return m
def solid(f,Xs,t):
    """Xs against full blocks: ground, trees, and the part of the house that still stands"""
    m=0.; w,h=f.w.b,f.h.b; 
    for x in Xs:
        P=pts(x,7); d=np.minimum(P-np.floor(P),1-(P-np.floor(P))).min(1); I=np.floor(P).astype(int); J=I-f.o.astype(int); inh=((J>=0)&(J<np.array(f.h.n))).all(1)
        a=np.zeros(len(P),bool); k=inh; a[k]=h[tuple(J[k].T)]>0; gone={tuple(c) for c,o in zip(f.C,f.Co) if o<=t}; a[k]&=np.array([tuple(j) not in gone for j in J[k]],bool) if k.any() else True
        q=~inh&((I>=0)&(I<np.array(w.shape))).all(1); a[q]=w[tuple(I[q].T)]>0
        if a.any(): m=max(m,float(d[a].max()))
    return m
def scan(f,step=.1,lim=.03):
    R={}
    if hasattr(f,"clash"):
        for t in np.arange(0,f.dur,step):
            for k,v in f.clash(float(t)).items():
                if v>lim: R.setdefault(k,[]).append((round(float(t),2),round(v,2)))
        return R
    if hasattr(f,"groups") and not any(f.groups(float(t)) for t in np.linspace(0,f.dur*.95,9)): return {"no_check_written":[(0.,1.)]}      # a film must say what may not touch
    if hasattr(f,"groups"):                                            # films that describe their own pairs
        for t in np.arange(0,f.dur,step):
            for k,(X,Y) in f.groups(float(t)).items():
                v=pair(X,Y)
                if v>lim: R.setdefault(k,[]).append((round(float(t),2),round(v,2)))
        return R
    f.r is None and f.setup(90,120,1)
    S=[b for v in f.w.boxes for b in boxes(v)]
    for t in np.arange(0,f.dur,step):
        f.frame(t); M=sum((boxes(v) for v in f.parts["munch"]),[]); A=sum((boxes(v) for v in f.parts["arm"]),[]); I=sum((boxes(v) for v in f.parts["item"]),[]); H=[boxes(v+np.r_[f.o,np.zeros(v.shape[1]-3)])[0] for v,o in zip(f.BX,f.Bo) if o>t]; near=lambda Q:[b for b in Q if np.linalg.norm(b[0]-M[0][0])<9]
        L=dict(munch_block=solid(f,M,t),munch_house=pair(M,near(H+S)),arm_munch=pair(A,M),arm_block=solid(f,A,t),item_munch=pair(I,M),arm_item=pair(A,[b for b in I]) if not any(a<=t<b and it=='pickaxe' for a,b,it,_ in f.item) else 0,arm_arm=pair(A[:2],A[2:]) if len(A)>2 else 0)
        for k,v in L.items():
            if v>lim: R.setdefault(k,[]).append((round(float(t),2),round(v,2)))
    return R
if __name__=="__main__":
    from silent.film import kind; st=json.load(open(sys.argv[1])); f=kind(st)(st); R=scan(f,float(sys.argv[2]) if len(sys.argv)>2 else .1)
    for k,v in R.items(): print(k,len(v),v[:60])
    print("no overlaps" if not R else "OVERLAPS"); sys.exit(bool(R))
