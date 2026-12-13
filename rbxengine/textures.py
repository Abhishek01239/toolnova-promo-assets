"""Roblox-style procedural textures: smooth plastic colours, expressive face decals,
shirt/pants designs and set materials, packed into one 64-px-tile atlas.

Everything is drawn by code (no Roblox assets). Tiles are registered on demand
(`ensure(name)`) before the renderer is created; `tile_uv(name)` gives the UV rect.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TS = 64            # tile size (px)
GRID = 24          # atlas = 24 x 24 tiles = 1536 px
ATLAS_PX = TS * GRID
SS = 4             # supersampling for smooth drawn decals

_tiles = {}
_index = {}
_atlas = None

# ------------------------------------------------------------------ palette
PALETTE = {
    "white": (242, 243, 243), "light_gray": (199, 202, 209), "gray": (140, 145, 155), "dark_gray": (75, 80, 90),
    "black": (32, 33, 37), "red": (214, 50, 50), "dark_red": (130, 30, 35), "orange": (240, 130, 40),
    "yellow": (250, 205, 50), "lime": (120, 210, 70), "green": (60, 160, 80), "dark_green": (35, 95, 55),
    "teal": (40, 170, 170), "cyan": (90, 200, 240), "blue": (50, 110, 220), "navy": (30, 45, 110),
    "purple": (130, 75, 200), "violet": (175, 110, 230), "pink": (245, 130, 185), "hot_pink": (240, 60, 140),
    "brown": (120, 80, 50), "dark_brown": (70, 45, 30), "tan": (210, 175, 125), "beige": (232, 214, 180),
    "cream": (250, 240, 215), "mint": (170, 235, 200), "sky": (150, 205, 250), "lavender": (200, 180, 240),
    "peach": (250, 190, 150), "maroon": (110, 35, 60), "gold": (230, 180, 40), "blonde": (240, 205, 100), "coral": (250, 115, 95), "ginger": (215, 105, 40), "royal_blue": (45, 85, 230), "silver": (190, 195, 205),
    "asphalt": (62, 64, 70), "concrete": (170, 170, 168), "grass": (78, 186, 62), "dirt": (130, 95, 60),
    "sand": (236, 200, 128), "water": (60, 140, 220), "wood": (165, 112, 68), "dark_wood": (95, 62, 40),
    "brick": (170, 75, 60), "glass": (170, 220, 245), "neon_pink": (255, 80, 200), "neon_blue": (60, 200, 255),
    "neon_green": (90, 255, 120), "snow": (240, 246, 252), "ice": (180, 225, 245), "lava": (255, 110, 30),
    "leaf_a": (70, 152, 62), "leaf_b": (98, 178, 72), "leaf_c": (52, 124, 58), "pine": (38, 102, 66),
    "bark": (112, 76, 50), "birch": (236, 233, 224), "rock": (132, 132, 138), "rock_dark": (100, 101, 110),
    "hill": (104, 168, 86), "hill_far": (128, 182, 122), "palm_leaf": (82, 162, 70),
    "leaf_orange": (232, 130, 45), "leaf_red": (200, 60, 45), "leaf_yellow": (240, 195, 60),
    # alien worlds (rbxengine/worlds.py)
    "alien_violet": (126, 78, 190), "alien_lilac": (170, 120, 225), "crystal_cyan": (80, 232, 255),
    "crystal_pink": (255, 96, 222), "crystal_mint": (120, 255, 205), "moss_teal": (38, 176, 160),
    "moss_blue": (64, 120, 225), "shroom_pink": (255, 108, 182), "shroom_orange": (255, 146, 52),
    "shroom_stem": (238, 226, 255), "obsidian": (34, 26, 44), "lava_rock": (66, 44, 50), "magma": (255, 92, 22),
    "rust_sand": (214, 108, 62), "rust_rock": (166, 74, 48), "candy_pink": (255, 176, 214),
    "candy_mint": (160, 246, 214), "candy_lemon": (255, 240, 140), "candy_sky": (160, 210, 255),
    "ice_glow": (160, 238, 255), "aurora_green": (80, 255, 170), "aurora_violet": (182, 104, 255),
    "coral_red": (255, 92, 112), "coral_yellow": (255, 212, 72), "kelp": (44, 170, 120), "sea_sand": (232, 214, 160),
    "planet_ring": (240, 208, 255), "planet_a": (255, 152, 92), "planet_b": (110, 200, 255), "planet_c": (150, 255, 170),
    "neon_violet": (192, 92, 255), "neon_orange": (255, 150, 40), "chrome": (212, 218, 236), "alien_lime": (176, 255, 96),
}
SKINS = {"yellow": (245, 205, 48), "light": (250, 214, 180), "tan": (222, 170, 120),
         "brown": (160, 105, 70), "dark": (100, 65, 45), "pale": (235, 235, 230), "green": (120, 200, 110),
         "ghost": (150, 245, 205)}
EXPRESSIONS = ("smile", "happy", "grin", "sad", "cry", "shocked", "scared", "angry", "smirk",
               "worried", "sleep", "neutral", "love", "evil", "dead", "laugh")


def color(name):
    if isinstance(name, (tuple, list)):
        return tuple(int(c) for c in name[:3])
    return PALETTE.get(name) or SKINS[name]


def _rng(name):
    seed = 0
    for ch in name:
        seed = (seed * 131 + ord(ch)) % (2 ** 32)
    return np.random.default_rng(seed)


def _plastic(rgb, name, grad=0.07, noise=2.0):
    """Smooth plastic: very soft vertical gradient + faint noise (avoids flat banding)."""
    r = _rng(name)
    y = np.linspace(1 + grad, 1 - grad, TS)[:, None, None]
    img = np.array(rgb, np.float32)[None, None, :] * y
    img = img + r.normal(0, noise, (TS, TS, 1))
    img = np.repeat(img, 1, axis=1) * np.ones((TS, TS, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _canvas(bg):
    im = Image.new("RGBA", (TS * SS, TS * SS), tuple(bg) + (255,))
    return im, ImageDraw.Draw(im)


def _down(im):
    return np.array(im.resize((TS, TS), Image.LANCZOS).convert("RGBA"))


def _add(name, arr):
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, np.uint8)], 2)
    _tiles[name] = arr
    if _atlas is not None and name not in _index:
        raise RuntimeError(f"tile '{name}' requested after the atlas was built; call ensure() before Renderer()")


# ------------------------------------------------------------------ faces
TALKERS = ("smile", "happy", "grin", "sad", "cry", "scared", "angry", "smirk", "worried", "neutral", "love", "evil")


def _face(skin, expr):
    if expr.endswith("-talk"):
        base = expr[:-5]
        arr = _face(skin, base)
        im = Image.fromarray(arr).resize((TS * SS, TS * SS), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        k = TS * SS / 64.0
        d.rounded_rectangle([20 * k, 36 * k, 44 * k, 58 * k], radius=6 * k, fill=SKINS[skin] + (255,))
        if base in ("cry",):          # redraw tear streaks
            for cx in (22, 42):
                d.rounded_rectangle([(cx - 2) * k, 36 * k, (cx + 2) * k, 60 * k], radius=2 * k, fill=(110, 190, 255, 230))
        w = 7 if base in ("sad", "worried", "scared", "cry") else 9
        d.chord([(32 - w) * k, 40 * k, (32 + w) * k, 54 * k], 0, 360, fill=(25, 25, 30, 255))
        d.chord([(32 - w * 0.6) * k, 47 * k, (32 + w * 0.6) * k, 54 * k], 0, 180, fill=(230, 90, 100, 255))
        if base in ("happy", "grin", "smile", "love"):
            d.rectangle([(32 - w + 2) * k, 40 * k, (32 + w - 2) * k, 42.5 * k], fill=(255, 255, 255, 255))
        return np.array(im.resize((TS, TS), Image.LANCZOS))
    s = SS
    im, d = _canvas(SKINS[skin])
    W = TS * s
    k = W / 64.0
    blk = (25, 25, 30, 255)
    wht = (255, 255, 255, 255)

    def eye(cx, cy, rx=4.2, ry=6.0, shine=True):
        d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=blk)
        if shine:
            d.ellipse([(cx - rx * 0.15) * k, (cy - ry * 0.65) * k, (cx + rx * 0.55) * k, (cy - ry * 0.05) * k], fill=wht)

    def arc_mouth(cx, cy, w, h, up=True, width=3.2, fill_open=None):
        box = [(cx - w) * k, (cy - h) * k, (cx + w) * k, (cy + h) * k]
        if fill_open:
            d.chord(box, 0, 180, fill=fill_open)
            d.chord([box[0] + w * 0.5 * k, box[1] + h * 1.1 * k, box[2] - w * 0.5 * k, box[3]], 0, 180,
                    fill=(230, 90, 100, 255))
        elif up:
            d.arc(box, 20, 160, fill=blk, width=int(width * k))
        else:
            d.arc([box[0], box[1] + h * 1.2 * k, box[2], box[3] + h * 1.2 * k], 200, 340, fill=blk, width=int(width * k))

    def brows(angle, y=17):
        # angle > 0: angry (inner ends down); < 0: worried (inner ends up)
        for sx in (-1, 1):
            x0, x1 = 32 + sx * 6, 32 + sx * 17
            y0, y1 = y + angle, y - angle
            d.line([(x0 * k, y0 * k), (x1 * k, y1 * k)], fill=blk, width=int(3.2 * k))

    L, R, EY = 22, 42, 28
    if expr in ("smile", "neutral"):
        eye(L, EY); eye(R, EY)
        if expr == "smile":
            arc_mouth(32, 40, 10, 7)
        else:
            d.line([(25 * k, 46 * k), (39 * k, 46 * k)], fill=blk, width=int(3 * k))
    elif expr == "happy":
        for cx in (L, R):
            d.arc([(cx - 5) * k, (EY - 3) * k, (cx + 5) * k, (EY + 7) * k], 200, 340, fill=blk, width=int(3.4 * k))
        arc_mouth(32, 40, 11, 8, fill_open=blk)
        for cx in (14, 50):
            d.ellipse([(cx - 4) * k, 37 * k, (cx + 4) * k, 42 * k], fill=(250, 140, 140, 160))
    elif expr in ("grin", "laugh"):
        if expr == "laugh":
            for cx in (L, R):
                d.line([((cx - 5) * k, (EY - 3) * k), ((cx + 4) * k, EY * k), ((cx - 5) * k, (EY + 3) * k)],
                       fill=blk, width=int(3.2 * k)) if cx == L else \
                    d.line([((cx + 5) * k, (EY - 3) * k), ((cx - 4) * k, EY * k), ((cx + 5) * k, (EY + 3) * k)],
                           fill=blk, width=int(3.2 * k))
        else:
            eye(L, EY); eye(R, EY)
        d.chord([18 * k, 32 * k, 46 * k, 54 * k], 0, 180, fill=blk)
        d.rectangle([21 * k, 43 * k, 43 * k, 46 * k], fill=wht)
    elif expr in ("sad", "cry"):
        eye(L, EY + 1, 3.6, 5.2); eye(R, EY + 1, 3.6, 5.2)
        brows(-3, 18)
        arc_mouth(32, 44, 8, 5, up=False)
        if expr == "cry":
            for cx in (L, R):
                d.rounded_rectangle([(cx - 2) * k, (EY + 5) * k, (cx + 2) * k, 60 * k], radius=2 * k,
                                    fill=(110, 190, 255, 230))
    elif expr == "shocked":
        for cx in (L, R):
            d.ellipse([(cx - 6) * k, (EY - 7) * k, (cx + 6) * k, (EY + 7) * k], fill=wht, outline=blk, width=int(2 * k))
            d.ellipse([(cx - 2.5) * k, (EY - 2.5) * k, (cx + 2.5) * k, (EY + 2.5) * k], fill=blk)
        d.ellipse([26 * k, 42 * k, 38 * k, 56 * k], fill=blk)
    elif expr == "scared":
        for cx in (L, R):
            d.ellipse([(cx - 5.5) * k, (EY - 6) * k, (cx + 5.5) * k, (EY + 6) * k], fill=wht, outline=blk, width=int(2 * k))
            d.ellipse([(cx - 2) * k, (EY - 1) * k, (cx + 2) * k, (EY + 3) * k], fill=blk)
        brows(-3, 17)
        pts = [(x * k, (48 + (2.5 if i % 2 else -2.5)) * k) for i, x in enumerate(range(20, 46, 3))]
        d.line(pts, fill=blk, width=int(2.8 * k))
        d.ellipse([52 * k, 14 * k, 57 * k, 22 * k], fill=(120, 200, 255, 220))
    elif expr == "angry":
        eye(L, EY + 1, 4, 5); eye(R, EY + 1, 4, 5)
        brows(4, 19)
        arc_mouth(32, 46, 9, 4, up=False, width=3.6)
    elif expr == "smirk":
        eye(L, EY); eye(R, EY)
        d.arc([22 * k, 34 * k, 44 * k, 46 * k], 10, 80, fill=blk, width=int(3.4 * k))
        d.line([(24 * k, 44 * k), (40 * k, 45 * k)], fill=blk, width=int(3 * k))
    elif expr == "worried":
        eye(L, EY, 3.8, 5.4); eye(R, EY, 3.8, 5.4)
        brows(-3, 18)
        pts = [(x * k, (46 + (1.5 if i % 2 else -1.5)) * k) for i, x in enumerate(range(24, 42, 3))]
        d.line(pts, fill=blk, width=int(2.8 * k))
    elif expr == "sleep":
        for cx in (L, R):
            d.arc([(cx - 5) * k, (EY - 4) * k, (cx + 5) * k, (EY + 4) * k], 20, 160, fill=blk, width=int(3 * k))
        d.ellipse([29 * k, 42 * k, 35 * k, 48 * k], outline=blk, width=int(2.5 * k))
    elif expr == "love":
        for cx in (L, R):
            d.polygon([((cx - 6) * k, (EY - 2) * k), (cx * k, (EY + 6) * k), ((cx + 6) * k, (EY - 2) * k)],
                      fill=(235, 50, 80, 255))
            d.ellipse([(cx - 6) * k, (EY - 6) * k, cx * k, (EY) * k], fill=(235, 50, 80, 255))
            d.ellipse([cx * k, (EY - 6) * k, (cx + 6) * k, (EY) * k], fill=(235, 50, 80, 255))
        arc_mouth(32, 40, 10, 7)
    elif expr == "evil":
        eye(L, EY + 1, 4, 4.5, shine=False); eye(R, EY + 1, 4, 4.5, shine=False)
        brows(5, 20)
        d.chord([18 * k, 34 * k, 46 * k, 52 * k], 0, 180, fill=blk)
        for x in range(21, 44, 5):
            d.polygon([(x * k, 43 * k), ((x + 2.5) * k, 47 * k), ((x + 5) * k, 43 * k)], fill=wht)
    elif expr == "dead":
        for cx in (L, R):
            d.line([((cx - 5) * k, (EY - 5) * k), ((cx + 5) * k, (EY + 5) * k)], fill=blk, width=int(3.2 * k))
            d.line([((cx + 5) * k, (EY - 5) * k), ((cx - 5) * k, (EY + 5) * k)], fill=blk, width=int(3.2 * k))
        pts = [(x * k, (47 + (2 if i % 2 else -2)) * k) for i, x in enumerate(range(22, 44, 3))]
        d.line(pts, fill=blk, width=int(2.8 * k))
    else:
        raise KeyError(expr)
    return _down(im)


# ------------------------------------------------------------------ clothing
SHIRT_STYLES = ("plain", "hoodie", "stripes", "star", "heart", "jacket", "suit", "dress", "tank", "number",
                "overalls", "uniform", "lightning")


def _shirt_front(style, col, acc):
    im, d = _canvas(color(col))
    W = TS * SS
    a = color(acc) + (255,)
    k = W / 64.0
    if style == "hoodie":
        d.polygon([(20 * k, 0), (32 * k, 14 * k), (44 * k, 0)], fill=tuple(int(c * 0.8) for c in color(col)) + (255,))
        d.line([(28 * k, 12 * k), (27 * k, 26 * k)], fill=a, width=int(2 * k))
        d.line([(36 * k, 12 * k), (37 * k, 26 * k)], fill=a, width=int(2 * k))
        d.rounded_rectangle([14 * k, 40 * k, 50 * k, 56 * k], radius=4 * k,
                            fill=tuple(int(c * 0.85) for c in color(col)) + (255,))
    elif style == "stripes":
        for y in range(0, 64, 12):
            d.rectangle([0, y * k, W, (y + 5) * k], fill=a)
    elif style == "star":
        cx, cy, R, r = 32, 30, 16, 7
        pts = []
        for i in range(10):
            ang = -np.pi / 2 + i * np.pi / 5
            rad = R if i % 2 == 0 else r
            pts.append(((cx + rad * np.cos(ang)) * k, (cy + rad * np.sin(ang)) * k))
        d.polygon(pts, fill=a)
    elif style == "heart":
        d.ellipse([18 * k, 18 * k, 33 * k, 33 * k], fill=a)
        d.ellipse([31 * k, 18 * k, 46 * k, 33 * k], fill=a)
        d.polygon([(19 * k, 28 * k), (32 * k, 46 * k), (45 * k, 28 * k)], fill=a)
    elif style == "jacket":
        d.rectangle([28 * k, 0, 36 * k, W], fill=color("white") + (255,))
        d.polygon([(20 * k, 0), (28 * k, 22 * k), (28 * k, 0)], fill=a)
        d.polygon([(44 * k, 0), (36 * k, 22 * k), (36 * k, 0)], fill=a)
        d.line([(32 * k, 0), (32 * k, W)], fill=(40, 40, 40, 255), width=int(1.5 * k))
    elif style == "suit":
        d.polygon([(22 * k, 0), (32 * k, 30 * k), (42 * k, 0)], fill=color("white") + (255,))
        d.polygon([(29 * k, 4 * k), (32 * k, 28 * k), (35 * k, 4 * k)], fill=a)
        for y in (36, 46):
            d.ellipse([30.5 * k, y * k, 33.5 * k, (y + 3) * k], fill=(30, 30, 30, 255))
    elif style == "dress":
        d.rectangle([0, 0, W, 10 * k], fill=a)
        d.ellipse([28 * k, 22 * k, 36 * k, 30 * k], fill=a)
    elif style == "tank":
        d.rectangle([0, 0, 16 * k, 20 * k], fill=(0, 0, 0, 0))
        d.rectangle([48 * k, 0, W, 20 * k], fill=(0, 0, 0, 0))
        d.rectangle([20 * k, 30 * k, 44 * k, 34 * k], fill=a)
    elif style == "number":
        from mcengine.overlay import font
        f = font(34 * k)
        d.text((32 * k, 32 * k), "7", font=f, fill=a, anchor="mm")
    elif style == "overalls":
        d.rectangle([16 * k, 30 * k, 48 * k, W], fill=a)
        d.rectangle([18 * k, 0, 24 * k, 30 * k], fill=a)
        d.rectangle([40 * k, 0, 46 * k, 30 * k], fill=a)
        for x in (21, 43):
            d.ellipse([(x - 2) * k, 27 * k, (x + 2) * k, 31 * k], fill=color("gold") + (255,))
    elif style == "uniform":
        d.rectangle([0, 0, W, 6 * k], fill=color("white") + (255,))
        d.rectangle([40 * k, 16 * k, 52 * k, 26 * k], fill=a)
        d.line([(32 * k, 6 * k), (32 * k, W)], fill=tuple(int(c * 0.7) for c in color(col)) + (255,), width=int(1.5 * k))
    elif style == "lightning":
        d.polygon([(36 * k, 8 * k), (22 * k, 34 * k), (31 * k, 34 * k), (26 * k, 56 * k), (42 * k, 26 * k),
                   (33 * k, 26 * k)], fill=a)
    elif style == "varsity":                     # two-tone varsity jacket with a big letter
        from mcengine.overlay import font
        d.rectangle([27 * k, 0, 37 * k, W], fill=color("white") + (255,))
        d.rectangle([0, 56 * k, W, W], fill=a)
        d.rectangle([0, 0, W, 4 * k], fill=a)
        d.line([(32 * k, 0), (32 * k, W)], fill=(40, 40, 40, 255), width=int(1.5 * k))
        d.text((18 * k, 26 * k), "G", font=font(20 * k), fill=a, anchor="mm",
               stroke_width=int(1.8 * k), stroke_fill=tuple(int(c * 0.45) for c in color(col)) + (255,))
    elif style == "denim":                       # denim jacket open over a coloured tee
        d.rectangle([22 * k, 0, 42 * k, W], fill=a)
        for x0, x1 in ((0, 22), (42, 64)):
            d.rectangle([x0 * k, 0, x1 * k, W], fill=color(col) + (255,))
        for x in (10, 54):
            d.rounded_rectangle([(x - 6) * k, 18 * k, (x + 6) * k, 28 * k], radius=2 * k,
                                fill=tuple(int(c * 0.82) for c in color(col)) + (255,))
        d.line([(22 * k, 0), (22 * k, W)], fill=color("gold") + (255,), width=int(1 * k))
        d.line([(42 * k, 0), (42 * k, W)], fill=color("gold") + (255,), width=int(1 * k))
    elif style == "hoodie_star":                 # hoodie with a bold star graphic
        dk = tuple(int(c * 0.8) for c in color(col)) + (255,)
        d.polygon([(20 * k, 0), (32 * k, 12 * k), (44 * k, 0)], fill=dk)
        cx, cy, R, r = 32, 32, 13, 5.5
        pts = [((cx + (R if i % 2 == 0 else r) * np.cos(-np.pi / 2 + i * np.pi / 5)) * k,
                (cy + (R if i % 2 == 0 else r) * np.sin(-np.pi / 2 + i * np.pi / 5)) * k) for i in range(10)]
        d.polygon(pts, fill=a, outline=(255, 255, 255, 255))
        d.rounded_rectangle([16 * k, 48 * k, 48 * k, 60 * k], radius=4 * k, fill=dk)
    elif style == "flame":                       # flame graphic tee
        for i, x in enumerate(range(4, 64, 10)):
            hgt = (18, 30, 24, 34, 22, 28)[i % 6]
            d.polygon([(x * k, W), ((x + 5) * k, (64 - hgt) * k), ((x + 10) * k, W)], fill=a)
            d.polygon([((x + 2) * k, W), ((x + 5) * k, (64 - hgt * 0.55) * k), ((x + 8) * k, W)],
                      fill=color("yellow") + (255,))
    return _down(im)


def _pants(col, shoe):
    im, d = _canvas(color(col))
    k = TS * SS / 64.0
    d.rectangle([0, 52 * k, TS * SS, TS * SS], fill=color(shoe) + (255,))
    return _down(im)


# ------------------------------------------------------------------ materials
def _material(name):
    s = SS
    k = TS * s / 64.0
    if name == "m_wood_floor":
        im, d = _canvas(color("wood"))
        r = _rng(name)
        for i, y in enumerate(range(0, 64, 16)):
            sh = 0.88 + 0.2 * r.random()
            d.rectangle([0, y * k, 64 * k, (y + 15) * k], fill=tuple(int(c * sh) for c in color("wood")) + (255,))
            off = (i * 23) % 64
            d.line([(off * k, y * k), (off * k, (y + 15) * k)], fill=(90, 60, 35, 255), width=int(k))
        return _down(im)
    if name == "m_tiles":
        im, d = _canvas((235, 235, 232))
        for x in range(0, 64, 16):
            for y in range(0, 64, 16):
                if (x + y) // 16 % 2:
                    d.rectangle([x * k, y * k, (x + 16) * k, (y + 16) * k], fill=(205, 210, 215, 255))
        return _down(im)
    if name == "m_brick":
        im, d = _canvas((200, 190, 180))
        for row, y in enumerate(range(0, 64, 10)):
            off = 0 if row % 2 else 10
            for x in range(-20, 64, 20):
                d.rectangle([(x + off + 1) * k, (y + 1) * k, (x + off + 19) * k, (y + 9) * k], fill=color("brick") + (255,))
        return _down(im)
    if name == "m_road":
        im, d = _canvas(color("asphalt"))
        d.rectangle([30 * k, 4 * k, 34 * k, 28 * k], fill=(245, 215, 70, 255))
        d.rectangle([30 * k, 36 * k, 34 * k, 60 * k], fill=(245, 215, 70, 255))
        return _down(im)
    if name == "m_sidewalk":
        im, d = _canvas(color("concrete"))
        d.line([(0, 63 * k), (64 * k, 63 * k)], fill=(130, 130, 128, 255), width=int(1.5 * k))
        d.line([(63 * k, 0), (63 * k, 64 * k)], fill=(130, 130, 128, 255), width=int(1.5 * k))
        return _down(im)
    if name == "m_window":
        im, d = _canvas(color("white"))
        d.rectangle([6 * k, 6 * k, 58 * k, 58 * k], fill=(150, 205, 240, 255))
        d.polygon([(10 * k, 50 * k), (40 * k, 10 * k), (48 * k, 10 * k), (18 * k, 50 * k)], fill=(205, 235, 252, 255))
        d.line([(32 * k, 6 * k), (32 * k, 58 * k)], fill=color("white") + (255,), width=int(3 * k))
        d.line([(6 * k, 32 * k), (58 * k, 32 * k)], fill=color("white") + (255,), width=int(3 * k))
        return _down(im)
    if name == "m_window_night":
        im, d = _canvas(color("white"))
        d.rectangle([6 * k, 6 * k, 58 * k, 58 * k], fill=(25, 30, 70, 255))
        d.line([(32 * k, 6 * k), (32 * k, 58 * k)], fill=color("white") + (255,), width=int(3 * k))
        d.line([(6 * k, 32 * k), (58 * k, 32 * k)], fill=color("white") + (255,), width=int(3 * k))
        return _down(im)
    if name == "m_window_lit":
        im, d = _canvas((60, 55, 50))
        d.rectangle([6 * k, 6 * k, 58 * k, 58 * k], fill=(255, 220, 140, 255))
        d.line([(32 * k, 6 * k), (32 * k, 58 * k)], fill=(60, 55, 50, 255), width=int(3 * k))
        return _down(im)
    if name == "m_door":
        im, d = _canvas(color("dark_wood"))
        for r_ in ([10, 8, 54, 30], [10, 36, 54, 58]):
            d.rectangle([v * k for v in r_], outline=(60, 40, 25, 255), width=int(2 * k))
        d.ellipse([46 * k, 30 * k, 52 * k, 36 * k], fill=color("gold") + (255,))
        return _down(im)
    if name == "m_wallpaper":
        im, d = _canvas((232, 220, 245))
        for x in range(0, 64, 16):
            d.rectangle([x * k, 0, (x + 6) * k, 64 * k], fill=(218, 202, 238, 255))
        return _down(im)
    if name == "m_wall_blue":
        return _plastic((185, 210, 235), name, 0.03)
    if name == "m_chalkboard":
        im, d = _canvas((45, 85, 60))
        r = _rng(name)
        for i in range(5):
            y = 12 + i * 10
            d.line([(8 * k, y * k), ((14 + r.integers(10, 40)) * k, y * k)], fill=(225, 230, 225, 200), width=int(2 * k))
        return _down(im)
    if name == "m_bookshelf":
        im, d = _canvas(color("dark_wood"))
        r = _rng(name)
        for sy in (4, 34):
            x = 4
            while x < 58:
                w = int(r.integers(3, 7))
                h = int(r.integers(18, 26))
                c = list(PALETTE.values())[int(r.integers(0, 30))]
                d.rectangle([x * k, (sy + 26 - h) * k, (x + w) * k, (sy + 26) * k], fill=tuple(c) + (255,))
                x += w + 1
        return _down(im)
    if name == "m_tv":
        im, d = _canvas((20, 20, 25))
        d.rectangle([4 * k, 4 * k, 60 * k, 60 * k], fill=(70, 140, 230, 255))
        d.polygon([(10 * k, 54 * k), (36 * k, 10 * k), (44 * k, 10 * k), (18 * k, 54 * k)], fill=(120, 180, 245, 255))
        return _down(im)
    if name == "m_blanket":
        im, d = _canvas(color("sky"))
        for y in range(0, 64, 16):
            for x in range(0, 64, 16):
                if (x + y) // 16 % 2 == 0:
                    d.rectangle([x * k, y * k, (x + 16) * k, (y + 16) * k], fill=(120, 175, 235, 255))
        return _down(im)
    if name == "m_grass":
        r = _rng(name)
        base = _plastic(color("grass"), name, 0.0, 3)
        return base
    if name == "m_water":
        im, d = _canvas(color("water"))
        for y in range(6, 64, 14):
            d.arc([4 * k, y * k, 30 * k, (y + 8) * k], 200, 340, fill=(150, 200, 250, 255), width=int(2 * k))
            d.arc([34 * k, (y + 5) * k, 60 * k, (y + 13) * k], 200, 340, fill=(150, 200, 250, 255), width=int(2 * k))
        return _down(im)
    if name == "m_roof":
        im, d = _canvas((150, 60, 50))
        for row, y in enumerate(range(0, 64, 8)):
            d.line([(0, y * k), (64 * k, y * k)], fill=(110, 40, 35, 255), width=int(1.5 * k))
        return _down(im)
    if name == "m_fridge":
        im, d = _canvas(color("white"))
        d.line([(0, 22 * k), (64 * k, 22 * k)], fill=(170, 175, 180, 255), width=int(1.5 * k))
        d.rectangle([52 * k, 6 * k, 55 * k, 18 * k], fill=(150, 155, 160, 255))
        d.rectangle([52 * k, 28 * k, 55 * k, 48 * k], fill=(150, 155, 160, 255))
        return _down(im)
    if name == "m_locker":
        im, d = _canvas(color("blue"))
        for y in (8, 14, 20):
            d.line([(20 * k, y * k), (44 * k, y * k)], fill=(30, 70, 150, 255), width=int(1.5 * k))
        d.rectangle([48 * k, 30 * k, 52 * k, 38 * k], fill=color("silver") + (255,))
        return _down(im)
    if name == "m_sign_exit":
        from mcengine.overlay import font
        im, d = _canvas((30, 140, 60))
        d.text((32 * k, 32 * k), "EXIT", font=font(18 * k), fill=(255, 255, 255, 255), anchor="mm")
        return _down(im)
    if name == "m_stars":
        im, d = _canvas((15, 15, 40))
        r = _rng(name)
        for _ in range(30):
            x, y = r.integers(0, 64, 2)
            d.ellipse([x * k, y * k, (x + 1.2) * k, (y + 1.2) * k], fill=(255, 255, 255, 255))
        return _down(im)
    if name == "m_shadow":
        yy, xx = np.mgrid[0:TS, 0:TS]
        d = np.sqrt(((xx - TS / 2 + 0.5) / (TS / 2)) ** 2 + ((yy - TS / 2 + 0.5) / (TS / 2)) ** 2)
        a = np.clip(1 - d, 0, 1) ** 1.6
        img = np.zeros((TS, TS, 4), np.uint8)
        img[..., 3] = (a * 255).astype(np.uint8)
        return img
    if name == "m_baseplate":
        im, d = _canvas((163, 162, 165))
        d.rectangle([0, 0, 64 * k, 64 * k], outline=(140, 139, 142, 255), width=int(1.2 * k))
        d.line([(32 * k, 0), (32 * k, 64 * k)], fill=(150, 149, 152, 255), width=int(0.8 * k))
        d.line([(0, 32 * k), (64 * k, 32 * k)], fill=(150, 149, 152, 255), width=int(0.8 * k))
        return _down(im)
    if name == "m_snow":
        return _plastic(color("snow"), name, 0.02, 3)
    raise KeyError(name)


def _sign(text, bg):
    """Shop sign: bold text on a coloured board with a frame (64x64 tile stretched wide on the board)."""
    from mcengine.overlay import font
    W, H = TS * SS * 2, TS * SS // 2
    im = Image.new("RGBA", (W, H), color(bg) + (255,))
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, W - 5, H - 5], outline=(250, 235, 190, 255), width=10)
    f = font(int(H * 0.62))
    d.text((W / 2, H / 2 + 2), text, font=f, anchor="mm", fill=(255, 245, 210, 255), stroke_width=4,
           stroke_fill=(40, 30, 20, 255))
    return np.array(im.resize((TS, TS), Image.LANCZOS))


# ------------------------------------------------------------------ API
def ensure(name):
    """Register a tile by name. Names:
       c_<palette or skin>          flat plastic colour
       face_<skin>_<expr>           head front decal
       shirt|<style>|<col>|<acc>    torso front
       pants|<col>|<shoe>           leg front/side
       m_<material>                 set material
    """
    if name in _tiles:
        return name
    if name.startswith("c_"):
        _add(name, _plastic(color(name[2:]), name))
    elif name.startswith("face_"):
        _, skin, expr = name.split("_", 2)
        _add(name, _face(skin, expr))
    elif name.startswith("shirt|"):
        _, style, col, acc = name.split("|")
        _add(name, _shirt_front(style, col, acc))
    elif name.startswith("pants|"):
        _, col, shoe = name.split("|")
        _add(name, _pants(col, shoe))
    elif name.startswith("m_"):
        _add(name, _material(name))
    elif name.startswith("sign|"):
        _, text, bg = name.split("|")
        _add(name, _sign(text, bg))
    else:
        raise KeyError(name)
    return name


SIGNS = [("BAKERY", "maroon"), ("CAFE", "dark_green"), ("TOYS", "navy"), ("BOOKS", "dark_brown"),
         ("PIZZA", "red"), ("OPEN", "red")]


def ensure_all_basics():
    for text, bg in SIGNS:
        ensure(f"sign|{text}|{bg}")
    for c in list(PALETTE) + list(SKINS):
        ensure("c_" + c)
    for m in ("m_wood_floor", "m_tiles", "m_brick", "m_road", "m_sidewalk", "m_window", "m_window_night",
              "m_window_lit", "m_door", "m_wallpaper", "m_wall_blue", "m_chalkboard", "m_bookshelf", "m_tv",
              "m_blanket", "m_grass", "m_water", "m_roof", "m_fridge", "m_locker", "m_sign_exit", "m_stars", "m_snow", "m_shadow", "m_baseplate"):
        ensure(m)


def get_atlas():
    global _atlas
    if _atlas is None:
        ensure_all_basics()
        if len(_tiles) > GRID * GRID:
            raise RuntimeError("atlas full")
        atlas = np.zeros((ATLAS_PX, ATLAS_PX, 4), np.uint8)
        for i, (name, img) in enumerate(_tiles.items()):
            gx, gy = i % GRID, i // GRID
            atlas[gy * TS:(gy + 1) * TS, gx * TS:(gx + 1) * TS] = img
            _index[name] = i
        _atlas = atlas
    return _atlas


def tile_uv(name):
    if _atlas is None:
        ensure(name)
        get_atlas()
    if name not in _index:
        raise RuntimeError(f"tile '{name}' not in atlas; call textures.ensure('{name}') before creating the Renderer")
    i = _index[name]
    gx, gy = i % GRID, i // GRID
    e = 1.0 / ATLAS_PX
    return gx / GRID + e, gy / GRID + e, (gx + 1) / GRID - e, (gy + 1) / GRID - e
