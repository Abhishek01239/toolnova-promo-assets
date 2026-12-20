"""Roblox-style in-world UI drawn on the overlay: floating name tags and bubble chat."""
import textwrap

from PIL import Image, ImageDraw

from mcengine.overlay import font, FONT_BOLD


def name_tag(layer, text, head_xy, size=34):
    """White display name with a soft dark outline, floating above a character's head."""
    f = font(size, FONT_BOLD)
    d = ImageDraw.Draw(layer)
    x, y = head_xy
    st = max(2, int(size / 12))
    d.text((x + 2, y - size * 0.4 + 3), text, font=f, anchor="mm", fill=(0, 0, 0, 90))
    d.text((x, y - size * 0.4), text, font=f, anchor="mm", fill=(255, 255, 255, 255),
           stroke_width=st, stroke_fill=(30, 30, 40, 200))


def chat_bubble(layer, text, head_xy, scale=1.0, alpha=1.0, size=40):
    """White rounded speech bubble with a tail pointing at the speaker's head."""
    size = int(size * scale)
    f = font(size, FONT_BOLD)
    lines = textwrap.wrap(text, 18) or [text]
    tmp = ImageDraw.Draw(layer)
    lw = max(tmp.textbbox((0, 0), ln, font=f)[2] for ln in lines)
    lh = int(size * 1.18)
    pad = int(size * 0.55)
    bw, bh = lw + pad * 2, lh * len(lines) + pad * 2 - int(size * 0.18)
    tail = int(size * 0.55)
    im = Image.new("RGBA", (bw + 16, bh + tail + 16), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(size * 0.6)
    d.rounded_rectangle([8, 10, 8 + bw, 10 + bh], radius=r, fill=(0, 0, 0, 70))                 # shadow
    d.rounded_rectangle([6, 6, 6 + bw, 6 + bh], radius=r, fill=(255, 255, 255, 250))
    cx = 6 + bw // 2
    d.polygon([(cx - tail * 0.6, 6 + bh - 1), (cx + tail * 0.6, 6 + bh - 1), (cx, 6 + bh + tail)], fill=(255, 255, 255, 250))
    for i, ln in enumerate(lines):
        d.text((cx, 6 + pad + i * lh + lh * 0.42), ln, font=f, anchor="mm", fill=(30, 30, 38, 255))
    if alpha < 1:
        a = im.getchannel("A").point(lambda v: int(v * max(0.0, alpha)))
        im.putalpha(a)
    x = int(head_xy[0] - im.width / 2)
    y = int(head_xy[1] - im.height - 10)
    x = max(12, min(layer.width - im.width - 12, x))
    y = max(140, y)
    layer.alpha_composite(im, (x, y))


# ------------------------------------------------------------------ reference-style captions
import re as _re
from mcengine import overlay as _ov
from mcengine.anim import ease_out_back as _eob


class RefSubtitles(_ov.Subtitles):
    """Captions like the owner's reference: one word at a time, normal case as spoken, white with a dark
    outline, medium size, sitting just below the centre of the frame. Keywords may be coloured."""

    FILL = (255, 238, 88)          # the reference channels' pale-yellow word with a heavy black outline
    SMALL = {"a", "an", "the", "and", "but", "or", "so", "of", "to", "in", "on", "at", "for", "with", "it", "is",
             "was", "i", "my", "me", "we", "he", "she", "they", "his", "her", "its", "that", "this", "as", "be",
             "by", "if", "up", "out", "from", "had", "has", "have", "did", "do", "are", "were", "you", "your"}

    def __init__(self, words, keywords=None, y=1250, size=92):
        super().__init__(words, keywords=keywords, max_words=1, max_chars=14, y=y, size=size,
                         highlight=(255, 255, 255))

    @staticmethod
    def clean(w):
        return _re.sub(r"[^\w'?!\-]", "", w)

    def draw(self, layer, t):
        words = self.words
        for ci, ch in enumerate(self.chunks):
            w = words[ch[0]]
            t0 = w["start"] - 0.04
            t1 = words[ch[-1]]["end"] + 0.2
            if ci + 1 < len(self.chunks):
                t1 = min(t1, words[self.chunks[ci + 1][0]]["start"] - 0.04)
            if not (t0 <= t < t1):
                continue
            txt = self.clean(w["word"])
            if not txt:
                return
            key = _re.sub(r"[^A-Z]", "", txt.upper())
            col = self.kw.get(key, self.FILL)
            k = min(1.0, max(0.0, (t - t0) / 0.1))
            weight = 0.62 if txt.lower().strip("'!?-") in self.SMALL else (1.12 if len(txt) >= 6 or key in self.kw else 1.0)
            size = self.size * weight * (0.85 + 0.15 * _eob(k))
            _ov.draw_text(layer, txt, (540, self.y), size, fill=col, scale=1.0, alpha=1.0)
            return
