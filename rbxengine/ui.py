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
