"""Block-game look: original 16x16 pixel textures, flat per-face block shading,
block light from lava/fire, animated lava/fire/water tiles, real block shapes."""
import os,sys
os.environ["MC_STYLE"]="classic"
import numpy as np
from engine import textures as tx, renderer as R
from engine.geometry import box_vertices,translate,rot_x,rot_y,rot_z,VERT
PX=1/16; T=16
def pal(rows,p):
    a=np.zeros((len(rows),len(rows[0]),4),np.uint8)
    for y,r in enumerate(rows):
        for x,c in enumerate(r): a[y,x]=(*p[c],255) if c in p else (0,0,0,0)
    return a
def pick(r,cols,w,shape=(16,16)): return np.array(cols)[r.choice(len(cols),shape,p=np.array(w)/sum(w))].astype(np.uint8)
def runs(r,cols,w,lo=2,hi=5):
    a=np.zeros((16,16,3),np.uint8)
    for y in range(16):
        x=int(r.integers(-3,1))
        while x<16:
            n=int(r.integers(lo,hi+1)); a[y,max(0,x):max(0,x+n)]=cols[r.choice(len(cols),p=np.array(w)/sum(w))]; x+=n
    return a
def frames_lava(n=16):
    y,x=np.mgrid[0:16,0:16]/16*2*np.pi; out=[]
    r=np.random.default_rng(4); ph=r.uniform(0,6.28,(7,)); K=[(1,0),(0,1),(1,1),(2,1),(1,-2),(2,2),(-1,2)]
    P=np.array([(196,72,14),(207,88,18),(216,104,24),(224,124,36),(234,152,58),(246,190,96)])
    for f in range(n):
        t=f/n*2*np.pi; v=sum(np.sin(a*x+b*y+p+t*(1 if i%2 else -1))/(1+.25*i) for i,((a,b),p) in enumerate(zip(K,ph)))
        q=np.clip(((v+3.0)/6.2)*6,0,5.99).astype(int); out.append(P[q].astype(np.uint8))
    return out
def frames_water(n=16):
    y,x=np.mgrid[0:16,0:16]/16*2*np.pi; out=[]; P=np.array([(44,92,206),(52,104,218),(60,116,228),(82,138,238),(112,164,246)])
    for f in range(n):
        t=f/n*2*np.pi; v=np.sin(x+2*y+t)+.8*np.sin(2*x-y-t+1)+.6*np.sin(3*x+y+2+t)
        out.append(P[np.clip((v+2.2)/4.4*5,0,4.99).astype(int)].astype(np.uint8))
    return out
def frames_fire(n=16):
    r=np.random.default_rng(11); W=16;Hh=20; b=np.zeros((Hh,W)); out=[]
    C=[(0,0,0,0),(150,36,8,255),(190,62,10,255),(214,92,14,255),(228,126,24,255),(240,160,42,255),(250,196,78,255),(255,228,140,255),(255,248,214,255)]
    for f in range(60+n):
        b[-1]=8; b[-1,r.integers(0,W,3)]=5
        for y in range(Hh-1):
            s=np.clip(np.arange(W)+r.integers(-1,2,W),0,W-1); b[y]=np.maximum(0,b[y+1,s]-r.choice([0,0,1,1],W))
        if f>=60: out.append(np.array(C,np.uint8)[b[-17:-1].astype(int)])
    return out
LAVA,WATER,FIRE=frames_lava(),frames_water(),frames_fire()
def make():
    r=np.random.default_rng(21); A=tx.add
    G=[(104,158,58),(114,170,66),(124,181,74),(133,190,82),(94,146,52)]; D=[(134,96,67),(121,85,58),(150,108,74),(106,74,50),(140,132,122)]
    A("grass_top",pick(r,G,[3,5,5,2,2])); d=pick(r,D,[7,5,3,2,.4]); A("dirt",d); s=pick(r,D,[7,5,3,2,.4]); g=pick(r,G,[3,5,5,2,2])
    for x in range(16): k=int(r.choice([2,3,3,4,5])); s[:k,x]=g[:k,x]*.93
    A("grass_side",s)
    S=[(125,125,125),(116,116,116),(136,136,136),(104,104,104)]; st=runs(r,S,[6,4,3,1.3]); A("stone",st)
    yy,xx=np.mgrid[0:16,0:16]; pts=np.array([(1,2),(2,8),(1,13),(6,5),(6,11),(5,0),(10,2),(11,8),(9,14),(14,5),(14,12)])
    dd=np.stack([np.hypot((yy-a+8)%16-8,((xx-b+8)%16-8)*.85) for a,b in pts]); o_=np.sort(dd,0); idx=dd.argmin(0)
    v=np.array([126,140,116,134,122,146,130,118,138,124,132])[idx]+r.integers(-6,7,(16,16)); edge=(o_[1]-o_[0])<1.0; v=np.where(edge,82,v)
    up=np.roll(edge,1,0)&~edge; v=np.where(up,v+20,v); A("cobble",np.repeat(np.clip(v,0,255)[...,None],3,2).astype(np.uint8))
    o=runs(r,S,[6,4,3,1.3])
    for y,x in [(2,3),(3,4),(2,4),(4,10),(5,11),(5,10),(9,5),(10,6),(9,6),(12,12),(13,11),(12,11),(7,13),(13,3),(14,4)]: o[y,x]=(46,46,46)
    A("coal",o)
    p=np.zeros((16,16,3),np.uint8); J=[5,13,2,10]        # oak planks: four boards, one butt joint each
    for b in range(4):
        base=runs(r,[(162,130,78),(175,143,88),(150,119,70),(184,152,96)],[6,4,3,2],3,8)[:4]
        p[b*4:b*4+4]=base; p[b*4+3]=(104,82,48); p[b*4:b*4+4,J[b]]=(112,88,52); p[b*4,(J[b]+1)%16]=(190,158,102)
    A("planks",p); ch=(p*.0+np.array([38,32,30])).astype(int)+r.integers(-9,10,(16,16,1)); ch[3::4]=18; ch=np.clip(ch,0,255).astype(np.uint8)
    e=r.random((16,16))>.94; ch[e]=(214,92,20); A("char",ch)
    lg=np.zeros((16,16,3),np.uint8); cols=[(109,85,50),(94,73,43),(76,59,35),(121,97,60)]
    for x in range(16):
        y=0
        while y<16: n=int(r.integers(3,9)); lg[y:y+n,x]=cols[(x*3+int(r.integers(0,2)))%4]; y+=n
    A("log_side",lg); yy,xx=np.mgrid[0:16,0:16]; q=np.maximum(abs(xx-7.5),abs(yy-7.5)).astype(int); lt=np.array([(184,148,92),(150,118,70),(178,143,88),(160,127,77),(184,148,92),(150,118,70),(172,138,84),(98,76,45)],np.uint8)[q]; A("log_top",lt)
    lf=np.dstack([pick(r,[(58,104,30),(70,122,38),(46,84,24),(84,140,48)],[4,4,3,2]),np.where(r.random((16,16))<.17,0,255)]).astype(np.uint8); A("leaves",lf)
    for n in("lava","water","water_flow"): A(n,LAVA[0] if n=="lava" else WATER[0])
    A("fire",FIRE[0]); A("cloudw",np.full((16,16,3),255,np.uint8)); A("iron",np.clip(pick(r,[(118,118,124),(104,104,110),(134,134,140)],[5,3,2]),0,255).astype(np.uint8))
    ir=pick(r,[(118,118,124),(104,104,110)],[3,2]); ir[0]=ir[-1]=(158,158,164); ir[:,0]=ir[:,-1]=(82,82,88); A("cart",ir)
    ra=np.zeros((16,16,4),np.uint8)
    for y in(1,5,9,13): ra[y:y+2,1:15]=(*(124,98,60),255); ra[y+1,1:15]=(*(98,76,46),255)
    for x in(2,12): ra[:,x]=(170,170,170,255); ra[:,x+1]=(120,120,120,255)
    A("rail",ra)
    t=np.zeros((16,16,3),np.uint8)
    for x in range(16): t[:,x]=[(219,68,26),(200,52,20),(172,42,16),(219,68,26)][x%4]
    t[0]=(150,34,12); t[-1]=(140,30,10); t[5:11]=(226,222,216); F=["###.#..#.###",".#..##.#..#.",".#..#.##..#.",".#..#..#..#."]
    for y,l in enumerate(F):
        for x,ch_ in enumerate(l):
            if ch_=="#": t[6+y,2+x]=(34,34,34)
    A("tnt_side",t); tt=np.zeros((16,16,3),np.uint8)
    tt[:]=(196,52,20); tt[::4]=(140,32,12); tt[:,::4]=(140,32,12); tt[1::4,1::4]=(232,150,110); tt[6:10,6:10]=(90,90,90); A("tnt_top",tt)
    sh=np.zeros((16,16,4),np.uint8); sh[...,3]=(((xx-7.5)**2+(yy-7.5)**2)<56)*255; A("shadow",sh)
    # player skin (original): brown hair, green eyes, orange hoodie, blue trousers
    P=dict(h=(74,48,28),H=(92,61,36),s=(222,170,130),S=(206,152,113),w=(250,250,250),g=(52,120,74),n=(188,130,94),m=(150,84,66),o=(226,112,26),O=(204,96,20),d=(176,80,16),c=(240,236,226),b=(46,76,150),B=(38,64,130),k=(58,58,66),K=(44,44,52))
    A("p_face",pal(["hhHhhHhh","hHhhHhhH","hhsssshh","ssssssss","swgssgws","sssnnsss","sssmmsss","SssssssS"],P))
    A("p_side",pal(["hhHhhHhh","HhhHhhhh","hhhHhhhh","hhhhHhss","hhHhhsss","hhhhssss","hhSsssss","SSssssss"],P)); A("p_sidem",pal([l[::-1] for l in ["hhHhhHhh","HhhHhhhh","hhhHhhhh","hhhhHhss","hhHhhsss","hhhhssss","hhSsssss","SSssssss"]],P))
    A("p_back",pal(["hhHhhHhh","HhhHhhHh","hhHhhhhh","hhhhHhhh","HhhhhhHh","hhHhhhhh","hhhhhHhh","ShhhhhhS"],P)); A("p_top",pal(["hHhhHhhH","hhHhhhhh","HhhhHhhh","hhhhhhHh","hHhhHhhh","hhhHhhhh","Hhhhhhhh","hhHhhHhh"],P)); A("p_chin",pal(["SSSSSSSS"]*8,P))
    A("p_body",pal(["dcOssOcd","OocddcoO","oocoocoo","oOcoocOo","ooooooOo","oOoooooo","ooOooOoo","odddddDo".replace("D","d"),"odooooDo".replace("D","d"),"Oddddddo","OoooooOo","dddddddd"],P))
    A("p_bback",pal(["dddddddd","OddddddO","ooddddoo","oOoooooo","ooooOooo","oooooooo","oOooooOo","oooooooo","oooOoooo","ooooooOo","OooooooO","dddddddd"],P)); A("p_bside",pal(["oOoo","oooo","oooO","oooo","Oooo","oooo","ooOo","oooo","oooo","oOoo","oooo","dddd"],P))
    A("p_btop",pal(["oooooooo","odddddDo".replace("D","d"),"odddddDo".replace("D","d"),"oooooooo"],P))
    A("p_arm",pal(["oOoo","oooo","oooO","oooo","Oooo","oooo","ooOo","oooo","dddd","ssSs","ssss","Ssss"],P)); A("p_armt",pal(["oooo"]*4,P)); A("p_hand",pal(["sSss"]*4,P))
    A("p_leg",pal(["bbBb","bBbb","bbbb","Bbbb","bbbB","bbbb","bBbb","bbbb","bbBb","BBBB","kkkk","kKkk"],P)); A("p_shoe",pal(["KKKK"]*4,P))
    def ore(n,c1,c2):
        o=runs(r,S,[6,4,3,1.3])
        for y,x in [(2,3),(3,4),(2,4),(4,10),(5,11),(5,10),(9,5),(10,6),(9,6),(12,12),(13,11),(12,11),(7,13),(13,3),(14,4)]: o[y,x]=c1 if (x+y)%3 else c2
        A(n,o)
    ore("iron_ore",(216,175,147),(188,142,112)); ore("gold_ore",(250,214,74),(255,240,150)); ore("diamond_ore",(93,219,213),(180,244,240))
    A("sand",pick(r,[(219,207,163),(212,198,150),(227,217,176)],[5,3,2])); A("gravel",pick(r,[(132,126,124),(110,104,102),(152,146,144),(92,86,86)],[5,4,3,2])); A("obsidian",pick(r,[(20,14,32),(32,22,50),(48,34,74)],[6,4,1]))
    A("gold",pick(r,[(248,210,60),(255,226,96),(228,184,40)],[5,3,2])); A("iron_block",runs(r,[(220,220,220),(208,208,208),(232,232,232)],[4,3,2],6,14)); A("diamond",pick(r,[(98,226,220),(130,238,232),(70,204,200)],[5,3,2]))
    sl=pick(r,[(112,192,92),(124,204,104),(102,178,84)],[5,3,2]); sl[0]=sl[-1]=(84,158,70); sl[:,0]=sl[:,-1]=(84,158,70); sl[4:12,4:12]=pick(r,[(90,172,74),(80,160,66)],[1,1],(8,8)); A("slime",sl)
    def plant(n,f): im=np.zeros((16,16,4),np.uint8); f(im); A(n,im)
    def tg(im):
        for x,h,c in [(1,7,0),(3,11,1),(4,9,2),(6,13,0),(7,8,1),(9,12,2),(10,10,0),(12,13,1),(13,8,2),(14,6,0)]:
            for k in range(h): im[15-k,min(15,x+(k>h*.6)*(1 if x%2 else -1))]=(*[(92,150,52),(108,168,60),(78,130,44)][c],255)
    def fl(c,m):
        def f(im):
            im[8:16,7]=(70,124,42,255); im[12,8:10]=(84,142,50,255); im[11,5:7]=(84,142,50,255)
            for y,x in [(4,6),(4,7),(4,8),(5,5),(5,6),(5,8),(5,9),(6,5),(6,6),(6,8),(6,9),(7,6),(7,7),(7,8)]: im[y,x]=(*c,255)
            im[5:7,7]=(*m,255)
        return f
    plant("tallgrass",tg); plant("poppy",fl((206,34,30),(40,20,20))); plant("dandelion",fl((250,212,46),(232,160,30))); plant("cornflower",fl((84,124,226),(44,64,160)))
    A("cracked",np.clip(tx._tiles["dirt"][...,:3].astype(int)-34*((np.add.outer(np.arange(16)*3,np.arange(16)*5)%11)<3)[...,None],0,255).astype(np.uint8))
    B=dict(x=(52,52,56),i=(150,150,156),I=(206,206,212),w=(62,118,230),W=(110,160,246),d=(104,104,110))
    bk=["................","................","....xxxxxxxx....","...xIwWwwWwix...","..xIwwwWwwwwix..","..xiIwwwwwwidx..","..xIiIIiiiiddx..","...xIiiiiidx....","...xIiiiiidx....","...xIiiiiidx....","....xIiiidx.....","....xIiiidx.....","....xIiiidx.....",".....xxxxx......","................","................"]
    A("bucket_w",pal(bk,B)); A("bucket_e",pal([l.replace("w","d").replace("W","d") for l in bk],B))
_om=tx._make_blocks
def _mk(): _om(); make()
tx._make_blocks=_mk
for n in("lava","coal","char","iron_ore","gold_ore","diamond_ore","gravel","gold","iron_block","diamond","slime","cracked"): tx.BLOCKS[n]=(n,n,n,{})
FS="""
#version 330
uniform sampler2D atlas; uniform vec3 cam; uniform vec3 fog_col; uniform float fog_start; uniform float fog_end; uniform vec3 flash_col;
uniform vec3 sky_light; uniform sampler2DShadow shadow; uniform mat4 lvp; uniform vec3 sun; uniform float shade_on; uniform vec4 fire; uniform float lava_y;
in vec2 uv; in vec3 norm; in float ao; in float flash; in float alpha; in float emis; in vec3 wpos; out vec4 frag;
void main(){
  vec4 t=texture(atlas,uv); if(t.a<0.5||alpha<0.02) discard;
  vec3 n=normalize(norm); vec3 q=n*n;                       // block-game face shading
  float face=q.x*0.62+q.z*0.80+q.y*(n.y>0.0?1.0:0.52);
  float lv=clamp(1.0-(wpos.y-lava_y)/17.0,0.0,1.0)*step(wpos.y,40.99);
  float fl=clamp(1.0-distance(wpos,fire.xyz)/11.0,0.0,1.0)*fire.w;
  float depth=clamp((wpos.y-lava_y)/34.0,0.0,1.0);
  vec3 sky=sky_light*mix(0.50,1.0,depth);
  float sh=1.0;
  if(shade_on>0.5){ vec4 lp=lvp*vec4(wpos+n*0.05,1.0); vec3 s3=lp.xyz*0.5+0.5; float nl=dot(n,sun);
    if(nl<=0.02) sh=0.0; else if(s3.x>0.0&&s3.x<1.0&&s3.y>0.0&&s3.y<1.0&&s3.z<1.0){ float e=1.0/2048.0; sh=0.0; for(int i=0;i<4;i++) sh+=texture(shadow,vec3(s3.xy+vec2(float(i%2)-0.5,float(i/2)-0.5)*e,s3.z-0.0009)); sh*=0.25; }
    face=mix(face,1.0,0.12); sky*=mix(vec3(0.72,0.75,0.86),vec3(1.06,1.03,0.97),sh); }
  float b=max(lv*lv*0.9+lv*0.25,fl*0.75);
  vec3 light=max(sky,vec3(1.0,0.80,0.55)*b)+vec3(1.0,0.62,0.28)*b*0.22;
  vec3 col=t.rgb*min(light,vec3(1.25))*face*ao;
  col=mix(col,t.rgb*1.04,emis); col=mix(col,flash_col,clamp(flash,0.,1.));
  float d=length(wpos-cam); float f=clamp((d-fog_start)/max(fog_end-fog_start,1.),0.,1.);
  frag=vec4(mix(col,fog_col,f*f),alpha);
}"""
PF="""
#version 330
uniform vec3 cam; uniform vec3 fog_col; uniform float fog_start; uniform float fog_end;
in vec4 col; in vec3 wpos; in vec2 c; in float sz; out vec4 frag;
void main(){ if(sz>0.42){ vec2 q=(floor((c+0.5)*8.0)+0.5)/8.0-0.5; float r=length(q); if(r>0.47) discard; frag=vec4(col.rgb*(r>0.33?0.86:1.0),col.a);} else frag=col; }"""
PV=R.PART_VS.replace("out vec3 wpos;","out vec3 wpos; out vec2 c; out float sz;").replace("wpos = p;","wpos = p; c=in_corner; sz=i_size;")
DVS="""#version 330
uniform mat4 lvp; in vec3 in_pos; in vec2 in_uv; out vec2 uv; void main(){ uv=in_uv; gl_Position=lvp*vec4(in_pos,1.0); }"""
DFS="""#version 330
uniform sampler2D atlas; in vec2 uv; void main(){ if(texture(atlas,uv).a<0.5) discard; }"""
def ortho(r,n,f): m=np.eye(4,dtype=np.float32); m[0,0]=m[1,1]=1/r; m[2,2]=-2/(f-n); m[2,3]=-(f+n)/(f-n); return m
class BlockRenderer:
    """Voxel renderer: shadow-mapped sun, block light, animated tiles, pixel particles."""
    def __init__(s,w,h,samples=4,shadow=2048):
        import moderngl as M
        s.M=M; s.w,s.h=w,h; c=s.ctx=M.create_standalone_context(backend="egl"); a=tx.get_atlas()
        s.tex=c.texture((tx.ATLAS_PX,)*2,4,a.tobytes()); s._mip()
        s.prog=c.program(vertex_shader=R.MAIN_VS,fragment_shader=FS); s.dep=c.program(vertex_shader=DVS,fragment_shader=DFS)
        s.sky=c.program(vertex_shader=R.SKY_VS,fragment_shader=R.SKY_FS); s.part=c.program(vertex_shader=PV,fragment_shader=PF)
        s.sky_vao=c.vertex_array(s.sky,[(c.buffer(np.array([-1,-1,3,-1,-1,3],np.float32).tobytes()),"2f","in_pos")])
        s.corner=c.buffer(np.array([-.5,-.5,.5,-.5,.5,.5,-.5,-.5,.5,.5,-.5,.5],np.float32).tobytes())
        s.ms=c.framebuffer([c.renderbuffer((w,h),4,samples=samples)],c.depth_renderbuffer((w,h),samples=samples)); s.fbo=c.framebuffer([c.renderbuffer((w,h),4)])
        s.sd=c.depth_texture((shadow,shadow)); s.sd.compare_func="<="; s.sf=c.framebuffer(depth_attachment=s.sd); s.sr=shadow; s.static={}; s._t=-1
    def _mip(s): s.tex.build_mipmaps(0,2); s.tex.filter=(s.M.NEAREST_MIPMAP_LINEAR,s.M.NEAREST)
    def animate(s,t):
        k=int(t*20)
        if k==s._t: return
        s._t=k
        for n,F,sp in(("lava",LAVA,5),("water",WATER,2),("water_flow",[np.roll(f,k,0) for f in WATER],2),("fire",FIRE,1.4)):
            i=tx.TILE_INDEX[n]; s.tex.write(tx._rgba(np.asarray(F[int(k/sp)%16])).tobytes(),viewport=((i%16)*16,(i//16)*16,16,16))
        s._mip()
    def mesh(s,v):
        if v is None or len(v)==0: return None
        b=s.ctx.buffer(np.ascontiguousarray(v,np.float32).tobytes())
        return b,s.ctx.vertex_array(s.prog,[(b,"3f 2f 3f 1f 1f 1f 1f","in_pos","in_uv","in_norm","in_ao","in_flash","in_alpha","in_emis")]),s.ctx.vertex_array(s.dep,[(b,"3f 2f 28x","in_pos","in_uv")])
    def free(s,m):
        if m:
            for x in m[::-1]: x.release()
    def set_static(s,k,v):
        if k in s.static: s.free(s.static[k])
        s.static[k]=s.mesh(v)
    def set(s,p,k,v):
        if k in p: p[k].value=v
    def render(s,fs):
        M=s.M; c=s.ctx; s.animate(fs["t"]); cam=fs["camera"]; eye=np.array(cam["eye"],np.float32); sky=fs["sky"]; sun=np.array(sky["sun_dir"],np.float32); sun/=np.linalg.norm(sun)
        st=[s.static[k] for k in fs["static"] if s.static.get(k)]; dy=s.mesh(fs.get("dynamic")); tr=s.mesh(fs.get("trans")); fx=s.mesh(fs.get("fx"))
        f=np.asarray(fs["focus"],np.float32); lvp=ortho(fs.get("shadow_r",24),1,160)@R.look_at(f+sun*80,f)
        s.sf.use(); c.viewport=(0,0,s.sr,s.sr); c.disable(M.BLEND|M.CULL_FACE); c.enable(M.DEPTH_TEST); s.sf.clear(depth=1.); s.tex.use(0); s.dep["lvp"].write(lvp.T.astype(np.float32).tobytes())
        for m in st+([dy] if dy else []): m[2].render(M.TRIANGLES)
        s.ms.use(); c.viewport=(0,0,s.w,s.h); c.clear(*sky["horizon"],1.); c.disable(M.DEPTH_TEST); c.enable(M.BLEND); c.blend_func=M.SRC_ALPHA,M.ONE_MINUS_SRC_ALPHA
        view=R.look_at(eye,cam["target"],roll=cam.get("roll",0.)); vp=R.perspective(cam["fov"],s.w/s.h,.05,900)@view; w=lambda p,k,m:p[k].write(m.T.astype(np.float32).tobytes())
        w(s.sky,"inv_vp",np.linalg.inv(vp)); s.set(s.sky,"sun_dir",tuple(sun)); s.set(s.sky,"moon_dir",tuple(-sun))
        for k in("zenith","horizon","below","stars","sun_vis","moon_vis","sun_size","halo","halo_col","clouds"): s.set(s.sky,k,sky[k])
        s.sky_vao.render(M.TRIANGLES); c.enable(M.DEPTH_TEST); p=s.prog; w(p,"vp",vp); w(p,"lvp",lvp); s.sd.use(1); s.set(p,"shadow",1); s.set(p,"atlas",0); s.set(p,"shade_on",1. if sky["sun_vis"]>0 else 0.); s.set(p,"sun",tuple(sun))
        for q in(p,s.part): s.set(q,"cam",tuple(eye)); s.set(q,"fog_col",fs["fog"]["color"]); s.set(q,"fog_start",fs["fog"]["start"]); s.set(q,"fog_end",fs["fog"]["end"])
        s.set(p,"flash_col",tuple(fs.get("flash_col",(1,1,1)))); s.set(p,"sky_light",tuple(fs.get("sky_light",(1,1,1)))); s.set(p,"fire",tuple(map(float,fs.get("fire",(0,0,0,0))))); s.set(p,"lava_y",float(fs.get("lava_y",-900)))
        for m in st+[m for m in(dy,fx) if m]: m[1].render(M.TRIANGLES)
        s.ms.depth_mask=False; pa=fs.get("particles")
        if pa is not None and len(pa):
            w(s.part,"vp",vp); s.set(s.part,"cam_right",tuple(view[0,:3])); s.set(s.part,"cam_up",tuple(view[1,:3])); ib=c.buffer(np.ascontiguousarray(pa,np.float32).tobytes())
            va=c.vertex_array(s.part,[(s.corner,"2f","in_corner"),(ib,"3f 1f 4f/i","i_pos","i_size","i_col")]); va.render(M.TRIANGLES,instances=len(pa)); va.release(); ib.release()
        if tr: tr[1].render(M.TRIANGLES)
        for k in fs.get("static_trans",[]):
            if s.static.get(k): s.static[k][1].render(M.TRIANGLES)
        s.ms.depth_mask=True; [s.free(m) for m in(dy,tr,fx)]
        c.copy_framebuffer(s.fbo,s.ms); im=np.frombuffer(s.fbo.read(components=3),np.uint8).reshape(s.h,s.w,3)[::-1]; post=dict(fs["post"])
        if post.get("god_rays",0)>0:
            q=vp@np.array([*(eye+sun*500),1.],np.float32)
            if q[3]>0: post["_sun_px"]=((q[0]/q[3]*.5+.5)*s.w,(.5-q[1]/q[3]*.5)*s.h)
        return R.post_process(im,post)
def quad(a,b,c,d,tile,emis=1.,alpha=1.,n=(0,1,0)):
    u0,v0,u1,v1=tx.tile_uv(tile); C=[(a,(u0,v0)),(b,(u1,v0)),(c,(u1,v1)),(d,(u0,v1))]; o=np.zeros((6,VERT),np.float32)
    for k,i in enumerate((0,3,2,0,2,1)): o[k,:3]=C[i][0]; o[k,3:5]=C[i][1]; o[k,5:8]=n; o[k,8]=1; o[k,10]=alpha; o[k,11]=emis
    return o
def fire(x,y,z,h=1.35,s=1.):
    """Block fire: four edge planes plus two crossed planes, in the block at min corner (x,y,z)."""
    e=.02; o=[]
    for a,b in(((x,z+e),(x+s,z+e)),((x,z+s-e),(x+s,z+s-e)),((x+e,z),(x+e,z+s)),((x+s-e,z),(x+s-e,z+s)),((x,z),(x+s,z+s)),((x+s,z),(x,z+s))):
        o.append(quad((a[0],y+h,a[1]),(b[0],y+h,b[1]),(b[0],y,b[1]),(a[0],y,a[1]),"fire"))
    return np.concatenate(o)
def block(name,p,flash=0,s=1.): return box_vertices((s,s,s),tx.block_faces(name),offset=(p[0]+.5,p[1]+.5,p[2]+.5),flash=flash)
def fence(x,y,z,link=(1,1),tile="planks"):
    o=[box_vertices((.25,1,.25),tile,offset=(x+.5,y+.5,z+.5))]
    for yy in(.46875,.84375):
        for on,z0 in((link[0],z),(link[1],z+.625)):
            if on: o.append(box_vertices((.125,.1875,.375),tile,offset=(x+.5,y+yy,z0+.1875)))
    return np.concatenate(o)
def rail(x,y,z): yy=y+.0625; return quad((x,yy,z),(x+1,yy,z),(x+1,yy,z+1),(x,yy,z+1),"rail",emis=0)
def shadow(x,y,z,r=.5,a=.32):
    q=quad((x-r,y+.02,z-r),(x+r,y+.02,z-r),(x+r,y+.02,z+r),(x-r,y+.02,z+r),"shadow",emis=1,alpha=a); return q
def cart(pos,flash=0,swell=0):
    m=translate(*pos); o=[]; b=lambda sz,of,t,f=0:o.append(box_vertices(sz,t,matrix=m,offset=of,flash=f))
    b((1.0,.125,1.25),(0,.25,0),"iron")
    for sx in(-1,1): b((.125,.5,1.25),(sx*.4375,.5,0),"cart")
    for sz in(-1,1): b((.75,.5,.125),(0,.5,sz*.5625),"cart")
    k=.74*(1+.12*swell); o.append(box_vertices((k,k,k),["tnt_side","tnt_side","tnt_top","tnt_top","tnt_side","tnt_side"],matrix=m,offset=(0,.32+k/2+.1,0),flash=flash))
    return np.concatenate(o)
def player(pos,yaw=0,p=None,flash=0,item=None):
    """Player rig: 8x8x8 head, 8x12x4 torso, 4x12x4 limbs, rigid limbs only."""
    p=p or {}; S=.9375*PX; g=p.get
    root=translate(*pos)@rot_y(yaw)
    if g("pitch") or g("roll"): c=translate(0,.9,0); root=root@c@rot_x(g("pitch",0))@rot_z(g("roll",0))@np.linalg.inv(c)
    o=[]; B=lambda sz,t,m,of:o.append(box_vertices(tuple(a*S for a in sz),t,matrix=m,offset=tuple(a*S for a in of),flash=flash))
    w,ph=g("walk",0),g("phase",0); sw=np.sin(ph)*w; k=g("sneak",0)
    for s in(1,-1):
        a=sw*s*1.15+g("kick",0)*np.sin(g("kphase",0)+s*1.57)*.8; m=root@translate(s*1.95*S,12*S,-4*S*k)@rot_x(a); B((4,12,4),["p_leg","p_leg","p_leg","p_shoe","p_leg","p_leg"],m,(0,-6,0))
    bm=root@translate(0,12*S,-4*S*k)@rot_x(.5*k)
    B((8,12,4),["p_bside","p_bside","p_btop","p_btop","p_body","p_bback"],bm,(0,6,0))
    for s in(1,-1):
        a=-sw*s; z=.06*s
        up=g("up",0); a=a*(1-up)+up*(-2.75+.35*np.sin(g("fph",0)*1.0+s*1.3)); z=z+up*s*.35
        if s==-1:
            if item and not up: a=a*.6-.32
            if g("use"): a=a*(1-g("use"))-1.5*g("use")
        m=bm@translate(s*6*S,10*S,0)@rot_z(z)@rot_x(a); B((4,12,4),["p_arm","p_arm","p_armt","p_hand","p_arm","p_arm"],m,(0,-4,0))
        if s==-1 and item and item.startswith("b:"):
            o.append(box_vertices((.27,.27,.27),tx.block_faces(item[2:]),matrix=m@translate(0,-11*S,4*S)@rot_y(.6)))
        elif s==-1 and item:
            im=m@translate(0,-9.5*S,5*S)@rot_x(.9)@rot_y(1.0); h=.29
            for dx in(0.,):
                q=quad((dx,h,-h),(dx,h,h),(dx,-h,h),(dx,-h,-h),item,emis=0,n=(1,0,0)); q[:,:3]=(np.c_[q[:,:3],np.ones(6)]@im.T)[:,:3]; o.append(q)
    hm=bm@translate(0,12*S,0)@rot_x(-.5*k)@rot_y(g("hyaw",0))@rot_x(-g("hpitch",0))
    B((8,8,8),["p_side","p_sidem","p_top","p_chin","p_face","p_back"],hm,(0,4,0))
    return np.concatenate(o)
def cross(x,y,z,tile,h=.95,t=0.):
    """Two crossed planes (plants) with a small wind sway on the top edge."""
    sw=.07*np.sin(t*1.7+x*.8+z*1.1); o=[]
    for a,b in(((x+.12,z+.12),(x+.88,z+.88)),((x+.88,z+.12),(x+.12,z+.88))): o.append(quad((a[0]+sw,y+h,a[1]),(b[0]+sw,y+h,b[1]),(b[0],y,b[1]),(a[0],y,a[1]),tile,emis=0.))
    return np.concatenate(o)
DAY=dict(sky=dict(zenith=(.44,.63,1.),horizon=(.74,.86,1.),below=(.66,.80,1.),sun_dir=(.42,.74,.42),sun_vis=1.,moon_vis=0.,stars=0.,sun_size=.09,halo=.10,halo_col=(1.,.92,.7),clouds=0.),fog=dict(color=(.74,.86,1.),start=70,end=190),light=(1.,1.,1.))
SUNSET=dict(sky=dict(zenith=(.40,.50,.78),horizon=(1.,.68,.42),below=(.86,.56,.42),sun_dir=(.55,.46,.55),sun_vis=1.,moon_vis=0.,stars=0.,sun_size=.10,halo=.35,halo_col=(1.,.55,.22),clouds=0.),fog=dict(color=(.95,.66,.46),start=70,end=190),light=(1.,.93,.86))
NIGHT=dict(sky=dict(zenith=(.03,.05,.15),horizon=(.12,.17,.33),below=(.06,.09,.20),sun_dir=(-.42,.74,.30),sun_vis=.001,moon_vis=1.,stars=1.,sun_size=.001,halo=0.,halo_col=(1,1,1),clouds=0.),fog=dict(color=(.10,.14,.28),start=60,end=170),light=(.66,.72,.95))
TIMES=dict(day=DAY,sunset=SUNSET,night=NIGHT)
POST=dict(bloom=.06,vignette=0.,saturation=1.06,contrast=1.03,god_rays=.10)
