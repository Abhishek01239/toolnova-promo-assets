"""Footage renderer (OpenGL, works without a GPU): HDR light, stable sun shadows, depth-aware pixel water, block clouds, light shafts, SSAO, soft bloom."""
import numpy as np, moderngl as M
from .materials import ARR,L
from .world import STRIDE,vnoise
S=lambda *c:tuple((np.array(c)/255.)**2.2)
# sun direction, sun colour, sky (ambient) colour, zenith, mid, horizon, fog start/end, shafts, bloom, exposure
PRESETS=dict(
 day=dict(sun=(.48,.80,.36),sunc=(.98,.95,.87),amb=(.47,.52,.61),zen=S(84,138,242),mid=S(122,166,250),hor=S(196,218,252),fog=(110,620),shaft=.05,bloom=.05,exp=1.,cloud=(1.,1.,1.),disc=1.),
 cloudy=dict(sun=(.35,.88,.3),sunc=(.34,.35,.37),amb=(.66,.69,.74),zen=S(142,160,186),mid=S(166,180,200),hor=S(200,208,218),fog=(80,420),shaft=0.,bloom=.03,exp=1.,cloud=(.80,.82,.86),disc=0.),
 sunrise=dict(sun=(.86,.30,.40),sunc=(1.02,.72,.48),amb=(.44,.46,.58),zen=S(98,132,206),mid=S(168,176,214),hor=S(255,214,176),fog=(90,480),shaft=.07,bloom=.08,exp=1.,cloud=(1.,.90,.86),disc=1.),
 sunset=dict(sun=(-.84,.30,.44),sunc=(1.10,.66,.40),amb=(.42,.42,.56),zen=S(76,98,176),mid=S(158,142,186),hor=S(255,186,130),fog=(90,480),shaft=.08,bloom=.09,exp=1.,cloud=(1.,.82,.76),disc=1.),
 night=dict(sun=(-.4,.8,.34),sunc=(.13,.17,.27),amb=(.10,.13,.22),zen=S(10,14,34),mid=S(18,26,56),hor=S(38,52,92),fog=(80,420),shaft=0.,bloom=.16,exp=1.15,cloud=(.16,.19,.28),disc=.5),
 underground=dict(sun=(.3,.9,.3),sunc=(0,0,0),amb=(.09,.10,.13),zen=S(8,8,12),mid=S(10,10,14),hor=S(14,14,20),fog=(20,90),shaft=0.,bloom=.16,exp=1.2,cloud=(0,0,0),disc=0.),
 nether=dict(sun=(.3,.9,.3),sunc=(.10,.04,.02),amb=(.34,.17,.13),zen=S(48,12,10),mid=S(70,18,12),hor=S(110,34,20),fog=(24,150),shaft=0.,bloom=.16,exp=1.1,cloud=(0,0,0),disc=0.),
 dramatic=dict(sun=(.80,.42,-.42),sunc=(1.28,1.08,.84),amb=(.32,.37,.50),zen=S(56,98,190),mid=S(104,142,216),hor=S(208,214,232),fog=(90,480),shaft=.05,bloom=.08,exp=1.,cloud=(1.,.97,.94),disc=1.))
SKYF="""
uniform vec3 zen,mid,hor,sund,sunc; uniform float disc,stars;
vec3 skycol(vec3 d){ float h=max(d.y,0.0); vec3 c=mix(hor,mid,smoothstep(0.0,0.16,h)); c=mix(c,zen,smoothstep(0.12,0.62,h)); return c; }
"""
COMMON="""#version 330
uniform sampler2DArray tex; uniform vec3 cam; uniform sampler2DShadow shad; uniform mat4 lvp; uniform vec3 amb; uniform vec2 fog; uniform float time,lavay,lavak;
"""+SKYF+"""
float shadow(vec3 p,vec3 n){ vec3 s=(lvp*vec4(p+n*0.045,1.0)).xyz*0.5+0.5; if(any(lessThan(s,vec3(0.002)))||any(greaterThan(s,vec3(0.998)))) return 1.0;
  float e=1.0/float(textureSize(shad,0).x),r=0.0; for(int i=0;i<9;i++) r+=texture(shad,vec3(s.xy+vec2(float(i%3)-1.0,float(i/3)-1.0)*e*0.9,s.z-0.0006)); return r/9.0; }
vec3 fogged(vec3 c,vec3 p){ vec3 v=p-cam; float d=length(v); float f=clamp((d-fog.x)/(fog.y-fog.x),0.0,1.0); f=1.0-exp(-2.6*f*f-0.35*f); return mix(c,skycol(normalize(vec3(v.x,max(v.y,0.0)*0.4,v.z))),f); }
"""
VS="""#version 330
uniform mat4 vp; uniform mat4 lvp; uniform float depthonly;
in vec3 p; in vec2 uv; in float ly; in vec3 n; in vec3 li; in vec3 ti; out vec2 vuv; flat out float vl; out vec3 vn,vli,vt,wp;
void main(){ vuv=uv; vl=ly; vn=n; vli=li; vt=ti; wp=p; gl_Position=(depthonly>0.5?lvp:vp)*vec4(p,1.0); }"""
PVS="""#version 330
uniform mat4 vp; uniform mat4 lvp; uniform float depthonly; uniform float time;
in vec3 q; in vec2 uv; in vec4 ip; in vec4 it; in vec2 ig; out vec2 vuv; flat out float vl; out vec3 vn,vli,vt,wp;
void main(){ float a=ig.y; vec2 d=q.z<0.5?vec2(0.707,0.707):vec2(-0.707,0.707); d=mat2(cos(a),-sin(a),sin(a),cos(a))*d; vec3 w=ip.xyz+vec3(d.x*q.x*ip.w,q.y*ip.w,d.y*q.x*ip.w);
  float k=q.y*0.06*ip.w; w.x+=k*sin(time*1.6+ip.x*0.9+ip.z*0.7); w.z+=k*0.6*sin(time*1.2+ip.x*0.6);
  vuv=uv; vl=it.w; vn=vec3(0,1,0); vli=vec3(mix(0.62,1.0,q.y),ig.x,0.0); vt=it.xyz; wp=w; gl_Position=(depthonly>0.5?lvp:vp)*vec4(w,1.0); }"""
FS=COMMON+"""
in vec2 vuv; flat in float vl; in vec3 vn,vli,vt,wp; out vec4 o; uniform float cut,plast;
void main(){ vec4 t=texture(tex,vec3(vuv,vl)); if(t.a<cut) discard; vec3 al=pow(t.rgb,vec3(2.2))*vt; vec3 n=normalize(vn);
  if(vli.z>1.5){ o=vec4(fogged(al*1.55,wp),1.0); return; }
  vec3 q=n*n; float fa=q.y*(n.y>0.0?1.0:0.50)+q.x*0.72+q.z*0.86; float nl=max(dot(n,sund),0.0); float s=nl>0.0?shadow(wp,n):0.0;
  float sk=vli.y*vli.y*0.92+0.08; float bl=clamp(vli.z,0.0,1.0); bl=bl*bl*1.25;
  vec3 bounce=vec3(0.10,0.09,0.06)*(1.0-abs(n.y))*vli.y;
  vec3 L=(amb*sk*fa+bounce)*vli.x+sunc*(nl*0.80+0.20*step(0.001,nl))*s*mix(vli.x,1.0,0.55)+vec3(1.30,0.82,0.44)*bl*mix(vli.x,1.0,0.5)*mix(fa,1.0,0.5);
  float lg=exp(-max(wp.y-lavay,0.0)/4.5)*lavak; L+=vec3(1.35,0.52,0.14)*lg*(q.y*(n.y<0.0?1.3:0.10)+(q.x+q.z)*0.75); vec3 c=al*L; if(plast>0.5){ vec3 vd=normalize(cam-wp); c+=sunc*pow(max(dot(n,normalize(sund+vd)),0.0),60.0)*0.28*s; c+=al*amb*pow(1.0-max(dot(n,vd),0.0),3.0)*0.35; } if(wp.y<lavay) c=vec3(1.0,0.35,0.05); o=vec4(fogged(c,wp),1.0); }"""
DFS="""#version 330
uniform sampler2DArray tex; in vec2 vuv; flat in float vl; void main(){ if(texture(tex,vec3(vuv,vl)).a<0.4) discard; }"""
FUL="#version 330\nin vec2 p; out vec2 v; void main(){ v=p*0.5+0.5; gl_Position=vec4(p,1.0,1.0); }"
SKY="#version 330\n"+SKYF+"""
uniform mat4 ivp; uniform vec3 cam; uniform float soft,time; uniform vec3 cc; in vec2 v; out vec4 o; float h1(vec2 p){ p=mod(p,4096.0); vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float n1(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h1(i),h1(i+vec2(1,0)),f.x),mix(h1(i+vec2(0,1)),h1(i+vec2(1,1)),f.x),f.y); }
float fb(vec2 p){ float a=0.5,r=0.0; for(int i=0;i<5;i++){ r+=a*n1(p); p=p*2.03+17.0; a*=0.5; } return r; } float h(vec3 q){ return fract(sin(dot(q,vec3(12.9,78.2,37.7)))*43758.5); }
void main(){ vec4 a=ivp*vec4(v*2.0-1.0,1.0,1.0); vec3 d=normalize(a.xyz/a.w-cam); vec3 c=skycol(d); vec3 u=normalize(cross(vec3(0,1,0.01),sund)),w=cross(sund,u); float z=dot(d,sund);
  if(z>0.0){ vec2 q=vec2(dot(d,u),dot(d,w))/z; float m=max(abs(q.x),abs(q.y)); if(disc>0.0){ c+=(disc>0.8?sunc:vec3(0.5))*0.16*exp(-m*9.0); if(m<0.062) c=mix(c,disc>0.8?vec3(1.9,1.8,1.45):vec3(0.9,0.95,1.05)*(0.8+0.2*step(0.5,h(floor(vec3(q*130.0,1.0))))),step(0.0,d.y)); } }
  if(stars>0.0&&d.y>0.0){ vec3 g=floor(d*170.0); c+=stars*step(0.9972,h(g))*vec3(0.85,0.9,1.0)*smoothstep(0.0,0.3,d.y); }
  if(soft>0.0&&d.y>0.015){ vec2 q=d.xz/(d.y+0.14)*1.25+vec2(time*0.012,3.0); float a=fb(q),b=fb(q+sund.xz*0.16); float m=smoothstep(0.54,0.80,a)*smoothstep(0.015,0.16,d.y); float li=clamp(0.90+(a-b)*1.6,0.76,1.08); c=mix(c,cc*li,m*0.90*soft); } o=vec4(c,1.0); }"""
CVS="#version 330\nuniform mat4 vp; uniform vec3 off; in vec3 p; in float s; out vec3 wp; out float sh; void main(){ wp=p+off; sh=s; gl_Position=vp*vec4(wp,1.0); }"
CFS="#version 330\n"+SKYF+"uniform vec3 cam; uniform vec3 cc; in vec3 wp; in float sh; out vec4 o; void main(){ float d=length(wp.xz-cam.xz); vec3 v=normalize(wp-cam); float f=smoothstep(260.0,980.0,d); o=vec4(mix(cc*sh,skycol(v),f*0.9),0.93); }"
WVS="#version 330\nuniform mat4 vp; in vec3 p; in vec3 n; in float sk; out vec3 wp,vn; out float vs; void main(){ wp=p; vn=n; vs=sk; gl_Position=vp*vec4(p,1.0); }"
WFS=COMMON+"""
uniform sampler2D depth,scene; uniform mat4 ivp; uniform vec2 res; uniform vec3 deep,shallow; uniform float under,lava; in vec3 wp,vn; in float vs; out vec4 o;
float h2(vec2 p){ p=mod(p,4096.0); vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float vn2(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x),f.y); }
void main(){ if(lava>0.5){ float D=length(wp-cam); vec2 p=floor(wp.xz*16.0)/16.0; float tt=floor(time*8.0)/8.0; float a=vn2(p*0.85+vec2(tt*0.22,tt*0.10)),b=vn2(p*2.1-vec2(tt*0.18,-tt*0.24)+9.0),g=vn2(p*0.23+tt*0.05+30.0); float v=a*0.46+b*0.30+g*0.24+(h2(floor(wp.xz*16.0))-0.5)*0.07; v=mix(v,0.52+(g-0.5)*0.25,clamp(D/110.0,0.0,0.85)); v=floor(clamp((v-0.24)/0.50,0.0,0.999)*7.0)/6.0;
    vec3 k=mix(vec3(0.42,0.055,0.006),vec3(0.80,0.17,0.014),smoothstep(0.0,0.40,v)); k=mix(k,vec3(1.02,0.40,0.040),smoothstep(0.35,0.70,v)); k=mix(k,vec3(1.18,0.66,0.13),smoothstep(0.78,1.0,v)); o=vec4(fogged(k,wp),1.0); return; }
  vec3 n=normalize(vn); vec2 c=abs(n.y)>0.5?wp.xz:vec2(wp.x+wp.z,wp.y*0.9+time*2.6*1.0); float fall=abs(n.y)>0.5?0.0:1.0; float dist=length(wp-cam);
  vec2 px=floor(c*16.0)/16.0; float t=floor(time*7.0)/7.0; vec2 st=fall>0.5?vec2(5.0,0.8):vec2(0.75,3.6);
  float a=vn2(px*st+vec2(t*0.42,t*0.23)); float b=vn2(px*st*2.3-vec2(t*0.35,-t*0.31)+17.0); float w=a*0.6+b*0.4; float grain=h2(floor(c*16.0))-0.5; float blk=h2(floor(c+0.001)+3.0)-0.5;
  float lod=clamp(dist/60.0,0.0,1.0); float v=mix((w-0.5)*1.15+grain*0.10,0.0,lod*0.72)+blk*0.13*(1.0-lod*0.35)+(vn2(wp.xz*0.05+t*0.02)-0.5)*0.16*(1.0-fall);
  float spark=smoothstep(0.70,0.78,w+grain*0.16)*(1.0-lod*0.85);
  vec3 base=deep*(1.0+v*1.05); base=mix(base,shallow*1.25,spark*0.75+fall*0.22);
  vec2 uv=gl_FragCoord.xy/res; float z=texture(depth,uv).r; vec4 q=ivp*vec4(uv*2.0-1.0,z*2.0-1.0,1.0); vec3 g=q.xyz/q.w; float th=z>=0.99999?60.0:length(g-wp);
  vec3 vd=normalize(wp-cam); float fr=pow(1.0-abs(dot(vd,n)),5.0)*0.34*(1.0-fall); float s=mix(0.45,1.0,shadow(wp,n)); float day=clamp(dot(sunc,vec3(0.33))+dot(amb,vec3(0.33)),0.0,1.35)/1.35;
  vec3 col=mix(shallow*(1.0+v*0.8),base,clamp(1.0-exp(-th*0.85),0.0,1.0)); col=mix(col,shallow*1.35,spark*0.5); col*=day*mix(1.0,s,0.35)*mix(0.6,1.0,vs);
  vec3 refl=skycol(reflect(vd,vec3(0,1,0))); col=mix(col,refl*0.92,fr*(1.0-spark*0.4)); vec3 hv=normalize(sund-vd); col+=sunc*pow(max(dot(vec3(0,1,0),hv),0.0),220.0)*step(0.52,w)*0.55*s*disc;
  float al=clamp(0.62+0.37*(1.0-exp(-th*0.55)),0.0,1.0); if(fall>0.5){ al=0.93; float w2=vn2(vec2(floor((wp.x+wp.z)*8.0)*0.9,floor((wp.y+time*5.0)*4.0)*0.35)); col=mix(col,vec3(0.72,0.86,1.0)*day,smoothstep(0.55,0.75,w2)*0.6); } if(under>0.5) al=0.55; o=vec4(fogged(col,wp),al); }"""
BVS="#version 330\nuniform mat4 vp; uniform vec3 R,U; in vec2 q; in vec4 ip; in vec4 ic; out vec4 c; out vec3 wp; void main(){ wp=ip.xyz+(R*q.x+U*q.y)*ip.w; c=ic; gl_Position=vp*vec4(wp,1.0); }"
BFS=COMMON+"in vec4 c; in vec3 wp; out vec4 o; void main(){ o=vec4(fogged(c.rgb,wp),c.a); }"
POSTF="""#version 330
uniform sampler2D scene,depth; uniform sampler2DShadow shad; uniform mat4 ivp,lvp,vp; uniform vec3 cam,sund,sunc,undc; uniform float shaft,mode,under; uniform vec2 res; in vec2 v; out vec4 o;
vec3 W(vec2 u,float z){ vec4 q=ivp*vec4(u*2.0-1.0,z*2.0-1.0,1.0); return q.xyz/q.w; }
void main(){ float z=texture(depth,v).r; vec3 p=W(v,z); float ao=1.0;
  if(z<0.9999){ vec3 n=normalize(cross(dFdx(p),dFdy(p))); if(dot(n,cam-p)<0.0) n=-n; float d=length(p-cam); if(d<60.0){ float a=0.0; float r0=fract(sin(dot(gl_FragCoord.xy,vec2(12.98,78.23)))*43758.5)*6.283; for(int i=0;i<10;i++){ float t=r0+float(i)*2.399; float r=(float(i)+0.6)/10.0*0.55; vec3 sd=normalize(vec3(cos(t),fract(float(i)*0.618)*1.4-0.4,sin(t))+n*0.9)*r; vec4 c=vp*vec4(p+n*0.03+sd,1.0); vec3 u=c.xyz/c.w*0.5+0.5; float sz=texture(depth,u.xy).r; float dd=length(W(u.xy,sz)-cam)-length(p+sd-cam); a+=step(dd,-0.03)*smoothstep(-1.1,-0.35,dd);} ao=1.0-a/10.0*0.75*(1.0-d/60.0);} }
  float f=0.0; if(shaft>0.0){ vec3 r=p-cam; float D=min(length(r),70.0); r=normalize(r); float j=fract(sin(dot(gl_FragCoord.xy,vec2(39.3,11.1)))*43758.5); for(int i=0;i<18;i++){ vec3 q=cam+r*D*(float(i)+j)/18.0; vec3 s=(lvp*vec4(q,1.0)).xyz*0.5+0.5; f+=(all(greaterThan(s,vec3(0.0)))&&all(lessThan(s,vec3(1.0))))?texture(shad,vec3(s.xy,s.z-0.001)):1.0; } f=f/18.0*D/70.0*pow(max(dot(r,sund)*0.5+0.5,0.0),2.5)*shaft*3.2; }
  vec3 c=texture(scene,v).rgb; float b=max(max(c.r,c.g),c.b); o=vec4(ao,f,max(b-1.0,0.0),1.0); }"""
BLUR="#version 330\nuniform sampler2D im; uniform vec2 d; in vec2 v; out vec4 o; void main(){ vec4 a=vec4(0); float w=0.0; for(int i=-4;i<=4;i++){ float k=exp(-float(i*i)/9.0); a+=texture(im,v+d*float(i))*k; w+=k; } o=a/w; }"
FIN="""#version 330
uniform sampler2D scene,aux,blm; uniform vec3 sunc; uniform float expo,bloom,sat,con; in vec2 v; out vec4 o;
void main(){ vec3 c=texture(scene,v).rgb; vec4 a=texture(aux,v); c*=a.r; c+=sunc*a.g; c+=texture(blm,v).rgb*bloom; c*=expo;
  c=mix(c,vec3(0.82)+(1.0-exp(-(c-0.82)*3.2))*0.20,step(0.82,c)); c=pow(clamp(c,0.0,1.0),vec3(1.0/2.2)); float l=dot(c,vec3(0.3,0.59,0.11)); c=mix(vec3(l),c,sat); c=mix(c,c*c*(3.0-2.0*c),con); o=vec4(c,1.0); }"""
BRI="#version 330\nuniform sampler2D scene; in vec2 v; out vec4 o; void main(){ vec3 c=texture(scene,v).rgb; o=vec4(c*smoothstep(0.9,1.5,max(max(c.r,c.g),c.b)),1.0); }"
def persp(f,a,n,r): t=1/np.tan(np.radians(f)/2); m=np.zeros((4,4)); m[0,0]=t/a; m[1,1]=t; m[2,2]=-(r+n)/(r-n); m[2,3]=-2*r*n/(r-n); m[3,2]=-1; return m
def look(e,t,roll=0.):
    e=np.array(e,float); f=np.array(t,float)-e; f/=np.linalg.norm(f); s=np.cross(f,(0,1,0) if abs(f[1])<.999 else (0,0,-1)); s/=np.linalg.norm(s); u=np.cross(s,f); c,k=np.cos(roll),np.sin(roll); s,u=s*c+u*k,u*c-s*k
    m=np.eye(4); m[0,:3]=s; m[1,:3]=u; m[2,:3]=-f; m[:3,3]=-m[:3,:3]@e; return m
def clouds(seed=3,y=0,n=170,cell=12,th=4.,cover=.64):
    g=np.arange(n)-n//2; X,Z=np.meshgrid(g,g,indexing="ij"); v=.62*vnoise(X,Z,9,seed)+.38*vnoise(X*1.,Z*1.,3.2,seed+5); v=v>np.quantile(v,cover); o=[]
    P=np.pad(v,1); c=np.argwhere(v)
    def q(a,b,cc,d,s): o.append(np.stack([np.c_[k,np.full(len(k),s)] for k in(a,b,cc,a,cc,d)],1).reshape(-1,4))
    x0=(c[:,0]-n//2)*cell*1.; z0=(c[:,1]-n//2)*cell*1.; x1=x0+cell; z1=z0+cell; Y0=np.full(len(c),y*1.); Y1=Y0+th; V=lambda x,yy,z:np.c_[x,yy,z]
    q(V(x0,Y1,z0),V(x1,Y1,z0),V(x1,Y1,z1),V(x0,Y1,z1),1.); q(V(x0,Y0,z0),V(x1,Y0,z0),V(x1,Y0,z1),V(x0,Y0,z1),.80)
    for dx,dz,s,f in((1,0,.86,lambda i:(x1[i],z0[i],x1[i],z1[i])),(-1,0,.86,lambda i:(x0[i],z0[i],x0[i],z1[i])),(0,1,.80,lambda i:(x0[i],z1[i],x1[i],z1[i])),(0,-1,.80,lambda i:(x0[i],z0[i],x1[i],z0[i]))):
        i=np.nonzero(~P[c[:,0]+1+dx,c[:,1]+1+dz])[0]; a,b,cc,d=f(i); q(V(a,Y1[i],b),V(cc,Y1[i],d),V(cc,Y0[i],d),V(a,Y0[i],b),s)
    return np.concatenate(o).astype(np.float32)
class Renderer:
    def __init__(s,w=1080,h=1920,shadow=4096,samples=4,tiles=None):
        c=s.c=M.create_standalone_context(backend="egl"); s.w,s.h=w,h; s.samples=samples
        A_=np.stack(ARR if tiles is None else tiles); s.tex=c.texture_array((A_.shape[2],A_.shape[1],len(A_)),4,A_.tobytes()); s.tex.build_mipmaps(0,3 if tiles is None else 5); s.tex.filter=(M.NEAREST_MIPMAP_LINEAR,M.NEAREST) if tiles is None else (M.LINEAR_MIPMAP_LINEAR,M.LINEAR); s.tex.repeat_x=s.tex.repeat_y=False; s.plast=0. if tiles is None else 1.
        P=lambda v,f:c.program(vertex_shader=v,fragment_shader=f); s.p=P(VS,FS); s.d=P(VS,DFS); s.pp=P(PVS,FS); s.pd=P(PVS,DFS); s.sk=P(FUL,SKY); s.cl=P(CVS,CFS); s.wa=P(WVS,WFS); s.bb=P(BVS,BFS); s.po=P(FUL,POSTF); s.bl=P(FUL,BLUR); s.fi=P(FUL,FIN); s.br=P(FUL,BRI)
        f=c.buffer(np.array([-1,-1,3,-1,-1,3],"f4").tobytes()); s.full={k:c.vertex_array(k,[(f,"2f","p")]) for k in(s.sk,s.po,s.bl,s.fi,s.br)}
        s.ms=c.framebuffer([c.renderbuffer((w,h),4,samples=samples,dtype="f2")],c.depth_renderbuffer((w,h),samples=samples))
        def fb(W,H,dt="f2",dep=False):
            t=c.texture((W,H),4,dtype=dt); t.repeat_x=t.repeat_y=False; z=c.depth_texture((W,H)) if dep else None
            if z: z.compare_func=""; z.filter=(M.NEAREST,M.NEAREST); z.repeat_x=z.repeat_y=False
            return c.framebuffer([t],z),t,z
        s.f,s.ct,s.dt=fb(w,h,dep=True); s.f2,s.ct2,_=fb(w,h,dep=True); s.a,s.at,_=fb(w//2,h//2); s.a2,s.at2,_=fb(w//2,h//2); s.b,s.bt,_=fb(w//4,h//4); s.b2,s.bt2,_=fb(w//4,h//4); s.out,s.ot,_=fb(w,h,"f1")
        s.sd=c.depth_texture((shadow,shadow)); s.sd.compare_func="<="; s.sd.filter=(M.LINEAR,M.LINEAR); s.sf=c.framebuffer(depth_attachment=s.sd); s.sr=shadow
        v=[]
        for k in(0,1):
            for a,b in((0,0),(1,0),(1,1),(0,0),(1,1),(0,1)): v.append([a-.5,1-b,k,a,b])
        s.cross=c.buffer(np.array(v,"f4").tobytes()); s.corner=c.buffer(np.array([-.5,-.5,.5,-.5,.5,.5,-.5,-.5,.5,.5,-.5,.5],"f4").tobytes())
    def mesh(s,v): b=s.c.buffer(np.ascontiguousarray(v,"f4").tobytes()); F="3f 2f 1f 3f 3f 3f"; N=("p","uv","ly","n","li","ti"); return b,s.c.vertex_array(s.p,[(b,F,*N)]),s.c.vertex_array(s.d,[(b,"3f 2f 1f 36x","p","uv","ly")])
    def plants(s,a):
        b=s.c.buffer(np.ascontiguousarray(a,"f4").tobytes()); return b,s.c.vertex_array(s.pp,[(s.cross,"3f 2f","q","uv"),(b,"4f 4f 2f/i","ip","it","ig")]),s.c.vertex_array(s.pd,[(s.cross,"3f 2f","q","uv"),(b,"4f 4f 2f/i","ip","it","ig")]),len(a)
    def watermesh(s,v): b=s.c.buffer(np.ascontiguousarray(v,"f4").tobytes()); return b,s.c.vertex_array(s.wa,[(b,"3f 3f 1f","p","n","sk")])
    def cloudmesh(s,v): b=s.c.buffer(v.tobytes()); return b,s.c.vertex_array(s.cl,[(b,"3f 1f","p","s")])
    def u(s,p,**k):
        for n,v in k.items():
            if n in p:
                if isinstance(v,np.ndarray) and v.shape==(4,4): p[n].write(v.T.astype("f4").tobytes())
                elif isinstance(v,(tuple,list,np.ndarray)): p[n].value=tuple(float(x) for x in v)
                else: p[n].value=v
    def draw(s,sc,cam,t=0.,dyn=None,parts=None):
        """sc: static=mesh plants water clouds preset focus radius; cam: eye target fov roll"""
        c=s.c; pr=sc.get("preset","day"); pr=pr if isinstance(pr,dict) else PRESETS[pr]; sun=np.array(pr["sun"],float); sun/=np.linalg.norm(sun); eye=np.array(cam["eye"],float); D=s.mesh(dyn) if dyn is not None and len(dyn) else None
        r=sc.get("radius",44); fo=np.array(sc["focus"],float); lv=look(fo+sun*150,fo); g=2*r/s.sr; o=lv[:3,3]; lv[0,3]=np.round(o[0]/g)*g; lv[1,3]=np.round(o[1]/g)*g; om=np.eye(4); om[0,0]=om[1,1]=1/r; om[2,2]=-2/320.; om[2,3]=-1.0; lvp=om@lv
        s.sf.use(); s.sf.clear(depth=1.); c.enable_only(M.DEPTH_TEST); s.tex.use(0)
        for p in(s.d,s.pd): s.u(p,lvp=lvp,vp=lvp,depthonly=1.,tex=0,time=t)
        if sc.get("shade_key") is not None:                       # a world that never moves: its shadow map is drawn once and copied
            if getattr(s,"_sk",None)!=sc["shade_key"]:
                if not hasattr(s,"sf0"): s.sd0=c.depth_texture((s.sr,s.sr)); s.sf0=c.framebuffer(depth_attachment=s.sd0)
                s.sf0.use(); s.sf0.clear(depth=1.); sc["shade"][2].render(); s._sk=sc["shade_key"]
            c.copy_framebuffer(s.sf,s.sf0); s.sf.use()
            if D: D[2].render()
        else:
            for m in [sc["mesh"]]+([D] if D else []): m[2].render()
        if sc.get("ghost") is not None: gm=s.mesh(sc["ghost"]); gm[2].render(); [x.release() for x in gm[::-1]]
        if sc.get("plants"): sc["plants"][2].render(instances=sc["plants"][3])
        N_=s.mesh(sc["hands"]) if sc.get("hands") is not None and len(sc["hands"]) else None
        V=look(eye,cam["target"],cam.get("roll",0)); vp=persp(cam.get("fov",45),s.w/s.h,.08,1600)@V; iv=np.linalg.inv(vp); under=1. if sc.get("sea") is not None and eye[1]<sc["sea"] else 0.
        fog=pr["fog"] if not under else (0,34); K=dict(plast=s.plast,vp=vp,ivp=iv,lvp=lvp,cam=eye,time=float(t),sund=sun,sunc=pr["sunc"],amb=pr["amb"],zen=pr["zen"],mid=pr["mid"],hor=pr["hor"],fog=fog,disc=pr["disc"],stars=pr.get("stars",1. if sc.get("preset")=="night" else 0.),lavay=sc.get("lavay",-999.),lavak=sc.get("lavak",0.),tex=0,shad=1,cut=.4,depthonly=0.,res=(s.w,s.h),deep=sc.get("deep",(.030,.105,.50)),shallow=sc.get("shallow",(.085,.27,.70)),under=under,soft=sc.get("soft",0.),cc=pr["cloud"])
        if under: w=np.array(K["deep"])*1.0; K.update(zen=tuple(w*1.5),mid=tuple(w*1.25),hor=tuple(w*1.05),disc=0.,amb=(.30,.46,.72),sunc=(.42,.55,.62))
        for p in(s.p,s.pp,s.sk,s.cl,s.wa,s.bb,s.po): s.u(p,**K)
        s.ms.use(); s.ms.clear(0,0,0,1,depth=1.); s.sd.use(1); c.enable(M.DEPTH_TEST); soft=sc.get('soft',0.)>0 and not sc.get('clouds')
        if not soft: c.disable(M.DEPTH_TEST); s.full[s.sk].render(vertices=3); c.enable(M.DEPTH_TEST)
        if sc.get("clouds") and not under:
            s.ms.depth_mask=True; s.u(s.cl,off=(sc.get("cloudoff",0)+t*.9,sc.get("cloudy",70),0.),cc=pr["cloud"]); sc["clouds"][1].render()
            if sc.get("lowcloud"): l=sc["lowcloud"]; s.u(s.cl,off=(l[1]+t*.9,l[0],l[2])); sc["clouds"][1].render()
        for m in [sc["mesh"]]+([D] if D else [])+([N_] if N_ else [])+sc.get("more",[]): m[1].render()
        if sc.get("plants"): sc["plants"][1].render(instances=sc["plants"][3])
        if soft: c.depth_func='<='; s.full[s.sk].render(vertices=3); c.depth_func='<'          # the costly soft sky only where nothing covers it
        c.copy_framebuffer(s.f,s.ms); s.dt.use(2); s.ct.use(3); c.enable(M.BLEND); c.blend_func=M.SRC_ALPHA,M.ONE_MINUS_SRC_ALPHA; s.ms.use()
        if sc.get("water"): s.u(s.wa,depth=2,scene=3,lava=0.); sc["water"][1].render()
        if sc.get("lavamesh") and sc.get("lavak",0)>0: s.u(s.wa,depth=2,scene=3,lava=1.); sc["lavamesh"][1].render()
        if parts is not None and len(parts):
            s.ms.depth_mask=False; s.u(s.bb,R=V[0,:3],U=V[1,:3]); b=c.buffer(np.ascontiguousarray(parts,"f4").tobytes()); va=c.vertex_array(s.bb,[(s.corner,"2f","q"),(b,"4f 4f/i","ip","ic")]); va.render(instances=len(parts)); va.release(); b.release(); s.ms.depth_mask=True
        c.disable(M.BLEND|M.DEPTH_TEST); c.copy_framebuffer(s.f2,s.ms)
        s.a.use(); s.ct2.use(0); s.dt.use(2); s.u(s.po,scene=0,depth=2,shad=1,shaft=pr["shaft"]*sc.get("shaftk",1.) if not under else .12); s.full[s.po].render(vertices=3)
        for A,B,d in((s.at,s.a2,(1.2/s.w,0)),(s.at2,s.a,(0,1.2/s.h))): B.use(); A.use(0); s.u(s.bl,im=0,d=d); s.full[s.bl].render(vertices=3)
        s.b.use(); s.ct2.use(0); s.u(s.br,scene=0); s.full[s.br].render(vertices=3)
        for k in(1.,2.4):
            for A,B,d in((s.bt,s.b2,(4*k/s.w,0)),(s.bt2,s.b,(0,4*k/s.h))): B.use(); A.use(0); s.u(s.bl,im=0,d=d); s.full[s.bl].render(vertices=3)
        s.out.use(); s.ct2.use(0); s.at.use(1); s.bt.use(2); s.u(s.fi,scene=0,aux=1,blm=2,sunc=pr["sunc"],expo=pr["exp"],bloom=pr["bloom"]*4,sat=sc.get("sat",1.05),con=sc.get("con",0.)); s.full[s.fi].render(vertices=3); s.tex.use(0); s.sd.use(1)
        if N_: [x.release() for x in N_[::-1]]
        if D:
            for x in D[::-1]: x.release()
        return np.frombuffer(s.out.read(components=3),np.uint8).reshape(s.h,s.w,3)[::-1]
