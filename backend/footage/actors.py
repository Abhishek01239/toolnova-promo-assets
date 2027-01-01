"""Characters: jointed block bodies with original pixel skins. Every limb is its own part; poses are blends of joint angles."""
import numpy as np
from .materials import add,rows,L as L_
from .world import box,T,RX,RY,RZ
PX=.9375/16
def _skins():
    r=np.random.default_rng(5)
    def shade(im,k=.05): im=im.copy(); m=im[...,3]>0; im[m,:3]*=(1+r.uniform(-k,k,im.shape[:2]))[m][:,None]; return im
    def flat(n,h,w,c,k=.05,edge=0,trim=None,rowsat=()):
        im=np.zeros((h,w,4)); im[...,:3]=c; im[...,3]=255
        if edge: im[-1,:,:3]*=1-edge; im[:,[0,-1],:3]*=1-edge*.5
        for y,cc in rowsat: im[y,:,:3]=cc
        add(n,shade(im,k))
    # hero: brown messy hair, green eyes, orange hoodie, navy trousers
    P=dict(h=(78,50,29),H=(98,64,38),j=(62,39,22),s=(226,174,134),S=(210,156,116),t=(196,142,104),w=(250,250,250),g=(56,128,78),n=(200,140,102),m=(146,84,68),o=(232,118,28),O=(210,100,20),d=(178,80,14),c=(242,238,230),b=(48,80,156),B=(39,66,134),e=(33,55,114),k=(64,64,72),K=(46,46,54),v=(232,232,232))
    A=lambda n,l,k=.035:add(n,shade(rows(l,P),k)); f=["hHhhHhhj","jhHhhHhh","hhjsshHh","hsssssjh","swgssgws","sttnntts","ssSmmSss","tSsssstS"]
    A("h_face",f); A("h_side",["hHhhHhhj","HhhHhhhh","hhhhHhhj","jhhhhHhs","hhHhhsss","hhhjsSss","jhSsssss","tStssssS"]); A("h_back",["hHhhHhhj","jhHhhHhh","hhhHhhjh","HhhhhHhh","hhjHhhhH","hHhhhhhh","jhhHhjhh","tjhhhhjt"]); A("h_top",["hHhhHhhj","HhhHhhhh","hhHhhHhh","hHhhhhHj","hhhHhhhh","HhhhHhhh","hhHhhhHh","hHhhHhhh"]); A("h_chin",["tttttttt"]*8)
    A("h_body",["dcOssOcd","OocddcoO","ooccccoo","oOcoocOo","oocoocoo","oOoooooo","ooOooOoo","oddddddo","odoooodo","oddddddo","OoOooOoO","dddddddd"]); A("h_bback",["dddddddd","OddddddO","oOddddOo","ooOddOoo","oooooooo","oOooooOo","oooOoooo","oooooooo","oOooooOo","ooooOooo","OooooooO","dddddddd"]); A("h_bside",["OooO","oooo","oOoo","oooo","ooOo","oooo","Oooo","oooo","ooOo","oooo","OooO","dddd"]); A("h_btop",["OooooooO"]*4)
    A("h_arm",["oOoo","oooo","ooOo","oooo","Oooo","oooo","oooO","OooO","dddd","sSss","ssss","SssS"]); A("h_armt",["oOoo"]*4); A("h_hand",["Ssss"]*4); A("h_leg",["bbBb","bBbb","bbbb","eBbb","bbbB","bbbb","bBbb","ebbe","BeBB","vvvv","kKkk","KKKK"]); A("h_shoe",["KKKK"]*4)
    for i,(n,sk,hat,sh,ve,le,be) in enumerate([("fisher",(204,152,112),(222,190,104),(232,228,212),(40,118,126),(92,74,54),(196,190,182)),("farmer",(236,188,150),(206,170,84),(198,60,48),(74,98,150),(74,98,150),(150,88,44)),("smith",(168,114,80),(86,60,44),(224,218,204),(96,62,40),(62,60,66),(42,34,30)),("mayor",(232,182,142),(44,52,84),(238,236,230),(122,40,52),(48,50,62),(228,226,220)),("baker",(214,160,122),(244,242,236),(176,206,222),(244,240,230),(112,92,74),(94,60,36))]):
        sk,hat,sh,ve,le,be=(np.array(q,float) for q in(sk,hat,sh,ve,le,be)); p={"s":sk,"S":sk*.92,"t":sk*.84,"w":(250,250,250),"g":[(40,86,150),(88,60,36),(46,40,36),(70,110,70),(90,60,40)][i],"b":be,"B":be*.86,"h":hat,"H":hat*.9,"e":be*.72,"m":sk*.62}
        W=lambda k,l:add(f"{n}_{k}",shade(rows(l,p),.035)); beard=i in(0,2,3)
        W("face",["ssssssss","sSssssSs","seesseeS","swgssgws","ssStsSss"]+(["sBbbbbBs","bbbmmbbb","Bbbbbbbb"] if beard else ["ssssssss","ssmmmmss","tSssssSt"])); W("side",["bBbbBsss","BbbbbSss","bbbBbsss","bBbssSss","bbssssss"]+(["bbbsssSb","Bbbbbbbb","bBbbbbbB"] if beard else ["tsssssss","ssssssSs","tSsssssS"])); W("back",["bBbbBbbb","BbbbbbBb","bbbBbbbb","bBbbbbbB","bbbbBbbb","sbbbbbbs","ssssssss","tSssssSt"]); W("skin",["ssSsssss"]*8)
        flat(n+"_hat",8,8,hat,.06,.1); flat(n+"_band",4,8,hat*.7,.05); vb=np.zeros((12,8,4)); vb[...,3]=255; vb[...,:3]=ve; vb[:,3:5,:3]=sh; vb[0:2,2:6,:3]=sh; vb[0,3:5,:3]=sk*.9; vb[7,:,:3]=ve*.62; vb[7,3:5,:3]=(222,190,92); vb[-1,:,:3]*=.86; vb[3:6:2,2,:3]=(236,214,130); add(n+"_body",shade(vb)); flat(n+"_bback",12,8,ve,.05,.1,rowsat=[(7,ve*.62)]); flat(n+"_bside",12,4,ve*.94,.05,.1,rowsat=[(7,ve*.62)]); flat(n+"_btop",4,8,ve*.9)
        a=np.zeros((12,4,4)); a[...,3]=255; a[...,:3]=sh; a[6]=[*(sh*.86),255]; a[7:,:,:3]=sk; add(n+"_arm",shade(a)); flat(n+"_armt",4,4,sh); flat(n+"_hand",4,4,sk*.95); g=np.zeros((12,4,4)); g[...,3]=255; g[...,:3]=le; g[9:,:,:3]=(70,48,32); g[9,:,:3]=(88,62,42); add(n+"_leg",shade(g)); flat(n+"_shoe",4,4,(52,36,24))
    # animals (own patterns)
    def spots(n,h,w,a,b,k,s): q=np.random.default_rng(s); g=q.random((h//2+2,w//2+2)).repeat(2,0).repeat(2,1)[:h,:w]; im=np.zeros((h,w,4)); im[...,3]=255; im[...,:3]=np.where((g>k)[...,None],b,a); add(n,shade(im,.05))
    spots("cow",16,16,(96,64,44),(238,234,226),.62,3); spots("sheep",16,16,(238,236,230),(222,220,214),.6,4); spots("pig",16,16,(240,164,158),(228,148,144),.7,5); spots("horse",16,16,(150,98,58),(136,86,50),.6,6); flat("mane",16,16,(58,38,26),.08); flat("hoof",16,16,(70,58,50),.05); flat("horn",8,8,(214,206,190)); flat("chick",16,16,(246,246,244),.03); flat("beak",8,8,(244,176,50)); flat("comb",8,8,(214,44,40)); flat("sheepskin",16,16,(222,186,160),.04)
    def fc(n,base,snout,eye=(30,24,22)):
        im=np.zeros((8,8,4)); im[...,3]=255; im[...,:3]=base; im[3,[1,6],:3]=(250,250,250); im[3,[0,7],:3]=eye; im[4,[0,7],:3]=np.array(base)*.8; im[5:,1:7,:3]=snout; im[6,[2,5],:3]=np.array(snout)*.55; add(n,shade(im,.03))
    # Munch, our own monster: plum hide with teal scales, raw mouth, moon-yellow eyes
    def hide(n,h,w,sd):
        q=np.random.default_rng(sd); im=np.zeros((h,w,4)); im[...,3]=255; im[...,:3]=(74,40,104); g=q.random((h//2,w//2)).repeat(2,0).repeat(2,1); im[g>.72,:3]=(92,52,128); im[g<.16,:3]=(54,28,80)
        for _ in range(7): y,x=q.integers(0,h-1),q.integers(0,w-2); im[y,x:x+2,:3]=(46,168,160); im[y+1,x:x+1,:3]=(30,120,122)
        add(n,shade(im,.05))
    hide("munch",16,16,8); flat("munch_d",16,16,(50,26,74),.07); flat("munch_in",16,16,(150,26,48),.10); flat("munch_t",16,16,(226,92,118),.05); flat("tooth",8,8,(250,244,224),.03); flat("meye",8,8,(255,216,64),.02); flat("mpup",8,8,(20,10,30),.02); flat("mspike",8,8,(70,226,208),.05); flat("mhorn",8,8,(236,222,188),.06)
    fc("cow_f",(96,64,44),(226,186,170)); fc("sheep_f",(224,190,164),(206,168,142)); fc("pig_f",(240,164,158),(222,124,122)); fc("horse_f",(150,98,58),(96,66,48))
_skins()
def _bx(o,m,sz,of,tx,sky,blk):
    lo=[(of[i]-sz[i]/2)*PX for i in range(3)]; hi=[(of[i]+sz[i]/2)*PX for i in range(3)]; a,b,c=sz; o.append(box(lo,hi,tx,m,[(c,b),(c,b),(a,c),(a,c),(a,b),(a,b)],sky,blk))
# joint angles: hx hy head, lx rx arms swing, lz rz arms out, lk rk legs, bend body, y lift, pitch whole body
def pose(kind,t,k=1.):
    s=np.sin; p=dict(hx=.03*s(t*1.3),hy=.10*s(t*.7),la=.04*s(t*1.5),ra=-.04*s(t*1.5),lz=.05+.02*s(t*1.5),rz=.05+.02*s(t*1.5),ll=0.,rl=0.,bend=0.,y=0.,pitch=0.)
    g=lambda **q:p.update(q)
    if kind=="walk": w=t*7.5; g(ll=.62*s(w),rl=-.62*s(w),la=-.55*s(w),ra=.55*s(w),y=.02*abs(s(w)))
    elif kind in("run","sprint"): w=t*(11 if kind=="run" else 13.5); a=.95 if kind=="run" else 1.15; g(ll=a*s(w),rl=-a*s(w),la=-a*s(w),ra=a*s(w),bend=.14 if kind=="run" else .26,y=.07*abs(s(w)),hx=.08)
    elif kind=="jump": u=(t%1.); g(y=1.25*4*u*(1-u),ll=.5,rl=-.35,la=-.6,ra=-.8,lz=.35,rz=.35)
    elif kind=="fall": g(la=-2.6+.3*s(t*14),ra=-2.6-.3*s(t*14),lz=-.35,rz=-.35,ll=.4*s(t*9),rl=-.4*s(t*9),hx=-.3)
    elif kind=="land": u=np.clip(1-t*2.5,0,1); g(bend=.55*u,y=-.16*u,ll=-.5*u,rl=-.5*u,la=-.5*u,ra=-.5*u,hx=.2*u)
    elif kind=="mine": w=(t*2.6)%1; g(ra=-1.55+.75*s(w*np.pi*2),rz=0,bend=.12,hx=.42)
    elif kind=="attack": w=min(t*3%1.4,1); g(ra=-2.3+2.0*w,bend=.10+.1*w,ll=.35,rl=-.35)
    elif kind=="hold": g(ra=-.62+.03*s(t*1.6))
    elif kind=="use": g(ra=-1.45,hx=.15)
    elif kind=="wave": g(ra=-2.75,rz=-.30-.22*s(t*7),hy=.12)
    elif kind=="point": g(ra=-1.5,rz=.05,hy=-.08)
    elif kind=="swim": g(pitch=1.25,la=-2.2+1.0*s(t*4),ra=-2.2-1.0*s(t*4),lz=.4,rz=.4,ll=.5*s(t*8),rl=-.5*s(t*8),hx=-.7)
    elif kind=="climb": g(la=-2.2+.5*s(t*6),ra=-2.2-.5*s(t*6),ll=-.5+.4*s(t*6),rl=-.5-.4*s(t*6),hx=-.35)
    elif kind=="hurt": g(pitch=-.25,la=-.9,ra=-.9,lz=.6,rz=.6,hx=-.3)
    elif kind=="sit": g(ll=-1.45,rl=-1.45,la=-.4,ra=-.4,y=-.55)
    return p
def human(pos,yaw=0,kind="idle",t=0.,skin="h",sky=1.,blk=0.,item=None,head=(0,0),**over):
    p=pose(kind,t); p.update(over); o=[]; X=lambda m,sz,of,tx:_bx(o,m,sz,of,tx,sky,blk); n=lambda k:f"{skin}_{k}"
    r=T(pos[0],pos[1]+p["y"],pos[2])@RY(yaw)
    if p["pitch"]: r=r@T(0,.9,0)@RX(p["pitch"])@T(0,-.9,0)
    for s_,a in((1,p["ll"]),(-1,p["rl"])): X(r@T(s_*1.98*PX,12*PX,0)@RX(a),(3.96,12,4),(0,-6,0),[n("leg")]*2+[n("leg"),n("shoe")]+[n("leg")]*2)
    b=r@T(0,12*PX,0)@RX(p["bend"]); X(b,(8,12,4),(0,6,0),[n("bside")]*2+[n("btop")]*2+[n("body"),n("bback")])
    for s_,a,z in((1,p["la"],p["lz"]),(-1,p["ra"],p["rz"])):
        m=b@T(s_*6*PX,10*PX,0)@RZ(z*s_)@RX(a); X(m,(4,12,4),(0,-4,0),[n("arm")]*2+[n("armt"),n("hand")]+[n("arm")]*2)
        if s_==-1 and item: item(o,m@T(0,-9*PX,1.5*PX),sky,blk)
    h=b@T(0,12*PX,0)@RY(p["hy"]+head[0])@RX(p["hx"]+head[1])
    if skin=="h":
        X(h,(8,8,8),(0,4,0),["h_side","h_side","h_top","h_chin","h_face","h_back"])
        X(h,(8.9,2.2,8.9),(0,7.5,-.1),["h_top"]*6); X(h,(8.8,5,3.4),(0,5.2,-2.8),["h_back"]*6)    # hair has volume
        X(b,(8.5,3.2,4.7),(0,10.9,-.35),["h_btop"]*6)                                               # hood
    else:
        X(h,(8,8,8),(0,4,0),[n("side"),n("side"),n("side"),n("skin"),n("face"),n("back")]); X(h,(1.6,1.8,1.2),(0,3.6,4.3),[n("skin")]*6)
        if skin=="mayor": X(h,(10.6,.9,10.6),(0,8.1,0),[n("hat")]*6); X(h,(7.4,5.4,7.4),(0,11,0),[n("hat")]*6); X(h,(7.6,1.2,7.6),(0,9,0),["w_yellow"]*6)
        elif skin=="smith": X(h,(8.6,1.6,8.6),(0,7.2,0),[n("hat")]*6)
        elif skin=="baker": X(h,(8.8,1.8,8.8),(0,8,0),[n("hat")]*6); X(h,(9.6,2.8,9.6),(0,10,0),[n("hat")]*6)
        else: X(h,(13,.9,13),(0,7.6,0),[n("hat")]*6); X(h,(8.4,2.6,8.4),(0,9.2,0),[n("hat")]*6); X(h,(8.6,.9,8.6),(0,8.5,0),[n("band")]*6)
        if skin in("smith","baker"): X(b,(8.3,10,.5),(0,3,2.25),["w_brown" if skin=="smith" else "w_white"]*6)
    return np.concatenate(o)
def pick(o,m,sky,blk,head="iron"):
    m=m@T(0,0,-1*PX)@RX(-.75)
    B=lambda sz,of,t:_bx(o,m,sz,of,[t]*6,sky,blk); B((1.1,1.1,13),(0,0,4),"spruce")
    for y,z in((0,10.4),(1.6,10.6),(-1.6,10.6),(3.1,9.9),(-3.1,9.9),(4.4,8.8),(-4.4,8.8)): B((1.3,1.7,1.7),(0,y,z),head)
def rod(o,m,sky,blk):
    m=m@RX(.55)
    for i in range(9): _bx(o,m,(.7,.7,2.2),(0,i*.22,i*2.1),["spruce"]*6,sky,blk)
def lamp(o,m,sky,blk): _bx(o,m,(4,5,4),(0,-4,0),["lantern"]*6,sky,1.); _bx(o,m,(2.4,1,2.4),(0,-1,0),["ironbar"]*6,sky,1.)
def munch(pos,yaw,t,mouth=.2,sky=1.,blk=0.,size=1.45,blink=0.,look=0.,hurt=0.,cute=0.,looky=0.,squash=0.,glow=0.,roll=0.,lean=0.):
    """mouth: 0 shut .. 1 wide open. The head is a lid on a hinge at the back, so the mouth is as wide as he is."""
    o=[]; q_=1-.5*cute; r=T(*pos)@RY(yaw)@RX(lean)@RZ(.05*np.sin(t*2.1)*(1-cute)+roll)@np.diag([size*(1+squash*.5),size*(1+.02*np.sin(t*3)-squash),size*(1+squash*.5),1.]); X=lambda m,sz,of,tx,b=None:_bx(o,m,sz,of,tx if isinstance(tx,list) else [tx]*6,sky,blk if b is None else b); H="munch"; M="munch_in"
    X(r,(28,20,20),(0,10,-4),H); X(r,(32,9,26),(0,21.5,0),[H,H,M,"munch_d",H,H]); X(r,(11,1.6,20),(1.5*np.sin(t*3),26.5,1+3*mouth),"munch_t")
    for i,x in enumerate((-13,-6.6,0,6.6,13)): X(r,(3.0*q_,(6-1.4*(i%2))*q_,3*q_),(x,25+3*q_,11.4),"tooth")
    for s in(1,-1):
        for z in(-4,3): X(r,(3*q_,4.4*q_,3.2*q_),(s*14.4,25.4+2.2*q_,z),"tooth")
        a=r@T(s*17.5*PX,20*PX,2*PX)@RX(.10*np.sin(t*2.6+s)); X(a,(7,8,18),(0,-1,8),H); X(a,(8.6,7,8),(0,-2,18),"munch_d"); [X(a,(1.9,2.6,5),(k*2.9,-3.6,23.5),"tooth") for k in(-1,0,1)]
    h=r@T(0,26*PX,-12*PX)@RX(-.95*mouth); X(h,(32,15,26),(0,8.5,12),[H,H,H,M,H,H]); X(h,(33,3,27),(0,1.6,12),"munch_d")
    for i,x in enumerate((-10,-3.4,3.4,10)): X(h,(3.0*q_,(6-1.2*(i%2))*q_,3*q_),(x,.4-3*q_,23.4),"tooth")
    for s in(1,-1): X(h,(3*q_,4*q_,3.0*q_),(s*14.4,.4-2*q_,11.5),"tooth"); m=h@T(s*12.5*PX,15*PX,9*PX)@RZ(-.5*s); X(m,(5,9*q_,5),(0,4*q_,0),"mhorn"); X(m@T(0,8*PX*q_,0)@RZ(.9*s),(3.6,7*q_,3.6),(0,3*q_,0),"mhorn") if cute<.8 else None
    e=1-blink
    for x,y,w in((-7,9.5-1.*cute,12+1*cute),(8+.3*cute,9-.5*cute,8+4*cute)): X(h,(w,w*max(.12,e),2),(x,y,25.3),"meye",1.6); X(h,(w*(.36+.22*cute),w*(.58+.1*cute)*max(.12,e),1),(x+look*w*.22+(.6 if x<0 else -.6),y-.4+looky*w*.16,26.6),"mpup",0.); X(h,(w+2.5,2.4,3.2),(x,y+w*.5*e+.6,25.6),"munch_d")
    if cute>.3 and e>.5:
        for x,w in((-7,13),(8.3,12)): X(h,(w*.17,w*.17,1),(x+look*w*.22+w*.14,y_:=8.5+looky*w*.16+w*.2,27.2),"w_white",1.6)
    for i,z in enumerate((2,9,16)): X(h,(4,5.5-i*.6,4),(0,18.6,z),"mspike",1.1)
    for y,z in((18,-14),(11,-15)): X(r,(4,4,5),(0,y,z-.5),"mspike",1.1)
    v=np.concatenate(o)
    if hurt: v[:,12:15]*=(1+.9*hurt,1-.5*hurt,1-.5*hurt)
    if glow: k=np.isin(v[:,5],[L_["munch_in"],L_["munch_t"]]); v[k,11]=2.; v[k,12:15]=(1+2.2*glow,1+1.2*glow,1.)
    return v
ANIM=dict(cow=((12,10,18),12,(8,8,6),(4,12,4)),sheep=((12,12,17),12,(7,7,8),(4,12,4)),pig=((10,8,16),6,(8,8,8),(4,6,4)),horse=((10,10,22),16,(6,6,12),(3.4,16,3.4)))
def animal(kind,pos,yaw=0,t=0.,walk=0.,sky=1.,blk=0.,graze=0.):
    o=[]; r=T(*pos)@RY(yaw); X=lambda m,sz,of,tx:_bx(o,m,sz,of,tx if isinstance(tx,list) else [tx]*6,sky,blk)
    if kind=="chicken":
        for s in(1,-1): X(r@T(s*1.5*PX,5*PX,0)@RX(.7*walk*np.sin(t*12)*s),(1,5,1),(0,-2.5,0),"beak"); X(r,(1,4,6),(s*3.6,8.2,0),"chick")
        X(r,(6,6,8),(0,8,0),"chick"); h=r@T(0,11*PX,3.5*PX)@RY(.4*np.sin(t*1.7)); X(h,(4,6,3),(0,3,0),"chick"); X(h,(4,2,2),(0,3,2.4),"beak"); X(h,(2,2,2),(0,1,1.8),"comb"); X(h,(1.2,1.6,3),(0,6.6,0),"comb"); [X(h,(.5,1,1),(s*2.05,4.4,.6),"mane") for s in(1,-1)]; return np.concatenate(o)
    B,l,H,G=ANIM[kind]; 
    for i,(sx,sz) in enumerate(((1,1),(-1,1),(1,-1),(-1,-1))): m=r@T(sx*(B[0]/2-G[0]/2)*PX,l*PX,sz*(B[2]/2-G[2]/2-1)*PX)@RX(.6*walk*np.sin(t*7+(0 if sx*sz>0 else np.pi))); X(m,(G[0],l-2,G[2]),(0,-(l-2)/2,0),"sheepskin" if kind=="sheep" else kind); X(m,(G[0]+.2,2,G[2]+.2),(0,-l+1,0),"hoof")
    X(r,B,(0,l+B[1]/2,0),kind); a=.05*np.sin(t*1.3)+.75*graze
    if kind=="horse":
        n=r@T(0,(l+7)*PX,9*PX)@RX(.55+a); X(n,(5,14,6),(0,6,0),kind); X(n,(1.6,15,2.4),(0,7,-3.6),"mane"); h=n@T(0,12*PX,0)@RX(-.4); X(h,(6,6,6),(0,1,1),[kind]*4+["horse_f",kind]); X(h,(4.4,4.4,6),(0,0,6),kind); [X(h,(1.4,3,1),(s*2,5,-1),kind) for s in(1,-1)]; X(r@T(0,(l+9)*PX,-11*PX)@RX(-.5),(3,13,3),(0,-5.5,-1),"mane"); return np.concatenate(o)
    h=r@T(0,(l+B[1]*.72)*PX,(B[2]/2+1)*PX)@RX(a)@RY(.18*np.sin(t*.8)); X(h,H,(0,0,H[2]/2-1),[kind if kind!="sheep" else "sheepskin"]*4+[kind+"_f",kind])
    if kind=="cow": [X(h,(1.4,3,1.4),(s*4.6,4.4,1),"horn") for s in(1,-1)]
    if kind=="sheep": X(h,(8,5,6),(0,2.8,1),kind)
    if kind=="pig": X(h,(4,3,1.2),(0,-1.4,7.4),"pig")
    return np.concatenate(o)
