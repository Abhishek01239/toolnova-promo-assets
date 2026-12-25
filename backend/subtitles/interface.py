"""HUD, countdown, advancement toast and word-by-word captions, all drawn on a 5x pixel grid."""
import os,re
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from engine import textures as tx,overlay as ov
FT=os.path.join(os.path.dirname(__file__),"..","assets","Silkscreen-Bold.ttf"); K=5; YEL=(255,255,85); SAFE_Y=(170,1660)
KEY={"BURNS":(255,170,0),"BURN":(255,170,0),"FIRE":(255,170,0),"SLIME":(85,255,85),"USELESS":(255,85,85),"PLANKS":(255,205,120),"BOING":(85,255,85),"MISS":(255,85,85),"FALLS":(255,85,85),"FALLING":(255,85,85),"EXPLODES":(255,85,85),"TNT":(255,85,85),"RUN":YEL,"JUMP":YEL,"GONE":(255,85,85),"ONE":YEL}
_f={}; 
def F(n):
    if n not in _f: _f[n]=ImageFont.truetype(FT,int(n*.95))
    return _f[n]
def text(l,s,c,size,fill=(255,255,255)):
    f=F(size); d=ImageDraw.Draw(l); d.fontmode="1"; b=f.getbbox(s); u=max(3,size//9); x=int(c[0]-(b[0]+b[2])/2); y=int(c[1]-(b[1]+b[3])/2)
    d.text((x,y),s,font=f,fill=(0,0,0,255),stroke_width=u,stroke_fill=(0,0,0,255)); d.text((x+u,y+u),s,font=f,fill=tuple(v//4 for v in fill)+(255,)); d.text((x,y),s,font=f,fill=tuple(fill)+(255,))
INK,CREAM,PANEL=(30,26,44),(255,244,220),(52,46,78)
def panel(d,x0,y0,x1,y1,fill,edge=INK,k=K):
    """chunky pixel panel with stepped corners"""
    for i,q in enumerate((2,1,0)): d.rectangle((x0+q*k,y0+i*k,x1-q*k,y1-i*k),fill=edge)
    for i,q in enumerate((2,1)): d.rectangle((x0+(q+0)*k,y0+(i+1)*k,x1-(q+0)*k,y1-(i+1)*k),fill=fill)
class Interface:
    def __init__(s,words): s.words=words; s.ch=ov.Subtitles(words,{},max_words=3,max_chars=14).chunks
    def draw(s,l,t,u):
        d=ImageDraw.Draw(l); d.fontmode="1"; hp=max(0.,min(10.,u["hearts"])); j=int(np.random.default_rng(int(t*20)).integers(-1,2))*K if u.get("low") else 0
        # energy bar: ten cells, mint -> amber -> coral
        x0,y0=190,1500+j; panel(d,x0,y0,x0+700,y0+50,PANEL+(235,)); c=(92,226,168) if hp>6 else (255,190,70) if hp>3 else (255,98,92); d.rectangle((x0+25,y0+20,x0+45,y0+30),fill=c); d.rectangle((x0+30,y0+15,x0+40,y0+35),fill=c)
        for i in range(10):
            a=x0+65+i*62; d.rectangle((a,y0+15,a+52,y0+35),fill=(34,30,52,255)); w=min(1,max(0,hp-i)); w>0 and (d.rectangle((a,y0+15,a+int(52*w),y0+35),fill=c),d.rectangle((a,y0+15,a+int(52*w),y0+19),fill=tuple(min(255,v+50) for v in c)))
        # bag: five round-cornered pockets
        for i in range(5):
            a=265+i*112; y=1572; panel(d,a,y,a+100,y+100,(70,62,104,225),CREAM if i==0 else INK)
            if i<len(u["items"]):
                n,q=u["items"][i]; ic=ov.iso_block_icon(n,70); l.alpha_composite(ic,(a+15,y+14))
                if q>1: text(l,str(q),(a+76,y+80),30,CREAM)
        if u.get("crosshair"): d.rectangle((540-22,957,540+22,962),fill=(235,235,235,220)); d.rectangle((537,960-22,542,960+22),fill=(235,235,235,220))
        if u["count"]:
            n,a=u["count"]; size=(324,279,252)[int(a*30)] if a<.1 else 225; size=size if isinstance(n,int) else min(size,int(size*.5),int(1500/max(4,len(n)))); text(l,str(n),(540,300),size,(255,85,85) if isinstance(n,int) and n<=3 else YEL)
        ic,a,b,t0=u["toast"]
        if t0<=t<t0+2.:
            e=lambda v:1-(1-min(1,max(0,v)))**3; v=min(e((t-t0)/.3),e((t0+2-t)/.3)); yy=int(-190+400*v); panel(d,150,yy,930,yy+150,CREAM+(255,)); d.rectangle((175,yy+25,275,yy+125),fill=(92,226,168,255)); star=[(225,yy+36),(237,yy+62),(264,yy+66),(244,yy+84),(249,yy+112),(225,yy+98),(201,yy+112),(206,yy+84),(186,yy+66),(213,yy+62)]; d.polygon(star,fill=INK+(255,)); d.text((300,yy+22),a.upper(),font=F(32),fill=(214,92,70,255)); d.text((300,yy+68),b,font=F(40),fill=INK+(255,))
        W=s.words
        for i,ch in enumerate(s.ch):
            t0=W[ch[0]]["start"]-.05; t1=W[ch[-1]]["end"]+.25
            if i+1<len(s.ch): t1=min(t1,W[s.ch[i+1][0]]["start"]-.05)
            if t0<=t<t1:
                it=[(re.sub(r"[^\w'!?]","",W[j]["word"]).upper(),W[j]) for j in ch]; z=81; wd=lambda z:sum(F(z).getlength(a) for a,_ in it)+z*.55*(len(it)-1)
                while wd(z)>930: z-=9
                x=540-wd(z)/2
                for a,w in it:
                    k=F(z).getlength(a); on=w["start"]-.03<=t<max(w["end"],w["start"]+.12); text(l,a,(x+k/2,1318-(9 if on and t-w["start"]<.09 else 0)),z,KEY.get(re.sub(r"[^A-Z]","",a),YEL if on else (255,255,255))); x+=k+z*.55
