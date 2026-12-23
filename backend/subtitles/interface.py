"""HUD, countdown, advancement toast and word-by-word captions, all drawn on a 5x pixel grid."""
import os,re
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from engine import textures as tx,overlay as ov
from graphics.blocks import pal
FT=os.path.join(os.path.dirname(__file__),"..","assets","Monocraft.ttf"); K=5; YEL=(255,255,85); SAFE_Y=(170,1660)
KEY={"BURNS":(255,170,0),"BURN":(255,170,0),"FIRE":(255,170,0),"SLIME":(85,255,85),"USELESS":(255,85,85),"PLANKS":(255,205,120),"BOING":(85,255,85),"MISS":(255,85,85),"FALLS":(255,85,85),"FALLING":(255,85,85),"EXPLODES":(255,85,85),"TNT":(255,85,85),"RUN":YEL,"JUMP":YEL,"GONE":(255,85,85),"ONE":YEL}
_f={}; F=lambda n:_f.setdefault(n,ImageFont.truetype(FT,n))
def text(l,s,c,size,fill=(255,255,255)):
    f=F(size); d=ImageDraw.Draw(l); d.fontmode="1"; b=f.getbbox(s); u=max(3,size//9); x=int(c[0]-(b[0]+b[2])/2); y=int(c[1]-(b[1]+b[3])/2)
    d.text((x,y),s,font=f,fill=(0,0,0,255),stroke_width=u,stroke_fill=(0,0,0,255)); d.text((x+u,y+u),s,font=f,fill=tuple(v//4 for v in fill)+(255,)); d.text((x,y),s,font=f,fill=tuple(fill)+(255,))
_h=[".kk...kk.","krrk.krrk","kRWrkrrrk","kRrrrrrrk","krrrrrrrk",".krrrrrk.","..krrrk..","...krk...","....k...."]; _d=["....kkk..","...kbBBk.","..kbbBBBk","..kbbbBBk","..kbbbbbk","..kkbbbk.",".kwkkkk..","kwwk.....",".kk......"]
P=dict(k=(0,0,0),r=(214,22,22),R=(255,82,82),W=(255,205,205),e=(58,58,58),b=(158,92,44),B=(196,124,66),w=(230,218,196))
spr=lambda rows:Image.fromarray(pal(rows,P)).resize((9*K,9*K),0)
class Interface:
    def __init__(s,words):
        e=lambda r:re.sub("[rRW]","e",r); s.he=dict(full=spr(_h),empty=spr([e(r) for r in _h]),half=spr([r[:5]+e(r[5:]) for r in _h])); s.fo=spr(_d); s.words=words; s.ch=ov.Subtitles(words,{},max_words=3,max_chars=14).chunks
        hb=s.hb=Image.new("RGBA",(182*K,22*K)); d=ImageDraw.Draw(hb); d.rectangle((0,0,182*K,22*K),fill=(0,0,0,255)); d.rectangle((K,K,181*K-1,21*K-1),fill=(66,66,66,185))
        for i in range(9): a=(1+20*i)*K; d.rectangle((a,K,a+20*K-1,21*K-1),outline=(140,140,140,255),width=K); d.rectangle((a+K,2*K,a+19*K-1,20*K-1),fill=(92,92,92,170))
    def draw(s,l,t,u):
        d=ImageDraw.Draw(l); d.fontmode="1"; x0=85; y=1545; l.alpha_composite(s.hb,(x0,y))
        for i,(n,c) in enumerate(u["items"][:9]):
            ic=ov.iso_block_icon(n,15*K); l.alpha_composite(ic,(x0+(3+20*i)*K+2,y+3*K+2))
            if c>1: q=str(c); xx=x0+20*(i+1)*K-int(F(36).getlength(q)); d.text((xx+4,y+14*K+4),q,font=F(36),fill=(62,62,62,255)); d.text((xx,y+14*K),q,font=F(36),fill=(255,255,255,255))
        d.rectangle((x0-K,y-K,x0+23*K-1,y+23*K-1),outline=(255,255,255,255),width=K); yb=y-7*K; d.rectangle((x0,yb,x0+182*K-1,yb+5*K-1),fill=(0,0,0,255)); d.rectangle((x0+K,yb+K,x0+181*K-1,yb+4*K-1),fill=(44,62,30,255)); d.rectangle((x0+K,yb+K,x0+70*K,yb+4*K-1),fill=(126,252,32,255))
        for i in range(10):
            j=int(np.random.default_rng(int(t*20)*10+i).integers(-1,2))*K if u.get("low") else 0; h=u["hearts"]; l.alpha_composite(s.he["full" if h>=i+1 else "half" if h>=i+.5 else "empty"],(x0+8*K*i,yb-11*K+j)); l.alpha_composite(s.fo,(x0+173*K-8*K*i,yb-11*K))
        if u.get("crosshair"): d.rectangle((540-22,957,540+22,962),fill=(235,235,235,220)); d.rectangle((537,960-22,542,960+22),fill=(235,235,235,220))
        if u["count"]:
            n,a=u["count"]; size=(324,279,252)[int(a*30)] if a<.1 else 225; size=size if isinstance(n,int) else min(size,int(size*.5),int(1500/max(4,len(n)))); text(l,str(n),(540,300),size,(255,85,85) if isinstance(n,int) and n<=3 else YEL)
        ic,a,b,t0=u["toast"]
        if t0<=t<t0+2.:
            e=lambda v:1-(1-min(1,max(0,v)))**3; v=min(e((t-t0)/.3),e((t0+2-t)/.3)); yy=int(-170+400*v); d.rectangle((140,yy,940,yy+160),fill=(0,0,0,255)); d.rectangle((145,yy+5,935,yy+155),fill=(85,85,85,255)); d.rectangle((155,yy+15,925,yy+145),fill=(33,33,33,255)); l.alpha_composite(ov.iso_block_icon(ic,80),(175,yy+40)); d.text((280,yy+28),a,font=F(45),fill=(255,255,0,255)); d.text((280,yy+84),b,font=F(45),fill=(255,255,255,255))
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
