"""Geometry helpers, the Roblox-style avatar, props and a renderer that uses the rbx atlas.

Units: 1 unit = 1 stud. An avatar is ~5.3 studs tall, stands on y=0 and faces +z at yaw 0.
"""
import numpy as np
import moderngl

from mcengine.geometry import FACE_CORNERS, FACE_NORMALS, TRI_ORDER, VERT, transform_vertices
from mcengine.geometry import translate, rot_x, rot_y, rot_z, scale  # noqa: F401  (re-export)
from mcengine.renderer import Renderer
from . import textures as tx


def box(size, tiles, matrix=None, offset=(0, 0, 0), alpha=1.0, emissive=0.0, flash=0.0, centered=True):
    """Box with one tile per face (+x,-x,+y,-y,+z,-z) or a single tile / colour name.
    A bare palette name like 'red' means the flat tile 'c_red'."""
    if isinstance(tiles, (str, tuple)) and not isinstance(tiles, list):
        tiles = [tiles] * 6
    tiles = [_tile(t) for t in tiles]
    s = np.array(size, np.float32)
    o = np.array(offset, np.float32)
    if centered:
        o = o - s / 2
    out = np.empty((36, VERT), np.float32)
    k = 0
    for f in range(6):
        corners = FACE_CORNERS[f] * s + o
        u0, v0, u1, v1 = tx.tile_uv(tiles[f])
        uv = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], np.float32)
        for ci in TRI_ORDER:
            out[k, 0:3] = corners[ci]
            out[k, 3:5] = uv[ci]
            out[k, 5:8] = FACE_NORMALS[f]
            out[k, 8] = 1.0
            out[k, 9] = flash
            out[k, 10] = alpha
            out[k, 11] = emissive
            k += 1
    if matrix is not None:
        transform_vertices(out, matrix)
    return out


_RB_CACHE = {}


def _rb_template(n):
    """Per-face grids of points in [0,1]^3 with per-face uv in [0,1]^2 (triangles, face order +x,-x,+y,-y,+z,-z)."""
    if n in _RB_CACHE:
        return _RB_CACHE[n]
    pts, uvs, faces = [], [], []
    g = np.linspace(0, 1, n + 1)
    for f in range(6):
        c = FACE_CORNERS[f]                       # TL, TR, BR, BL
        tl, tr, br, bl = c[0], c[1], c[2], c[3]
        for i in range(n):
            for j in range(n):
                quad = []
                for (a, b) in ((g[j], g[i]), (g[j], g[i + 1]), (g[j + 1], g[i + 1]), (g[j + 1], g[i])):
                    # a: along TL->TR (u), b: along TL->BL (v)
                    top = tl + (tr - tl) * a
                    bot = bl + (br - bl) * a
                    quad.append((top + (bot - top) * b, (a, b)))
                for ci in (0, 1, 2, 0, 2, 3):
                    pts.append(quad[ci][0]); uvs.append(quad[ci][1]); faces.append(f)
    t = (np.array(pts, np.float32), np.array(uvs, np.float32), np.array(faces, np.int32))
    _RB_CACHE[n] = t
    return t


def rbox(size, tiles, radius=0.1, matrix=None, offset=(0, 0, 0), alpha=1.0, emissive=0.0, flash=0.0, n=5):
    """Rounded box (smooth plastic Roblox look): same face/tile layout as box(), corners rounded by `radius`,
    smooth normals. Offset is the box centre."""
    if isinstance(tiles, (str, tuple)) and not isinstance(tiles, list):
        tiles = [tiles] * 6
    tiles = [_tile(t) for t in tiles]
    s = np.array(size, np.float32)
    r = float(min(radius, s.min() * 0.5 - 1e-4))
    pts, uv01, fidx = _rb_template(n)
    pos = (pts - 0.5) * s
    inner = s / 2 - r
    q = np.clip(pos, -inner, inner)
    d = pos - q
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.where(ln > 1e-6, d / np.maximum(ln, 1e-6), FACE_NORMALS[fidx])
    pos = q + nrm * r + np.array(offset, np.float32)
    rects = np.array([tx.tile_uv(t) for t in tiles], np.float32)[fidx]
    uv = np.stack([rects[:, 0] + (rects[:, 2] - rects[:, 0]) * uv01[:, 0],
                   rects[:, 1] + (rects[:, 3] - rects[:, 1]) * uv01[:, 1]], 1)
    out = np.empty((len(pos), VERT), np.float32)
    out[:, 0:3] = pos; out[:, 3:5] = uv; out[:, 5:8] = nrm
    out[:, 8] = 1.0; out[:, 9] = flash; out[:, 10] = alpha; out[:, 11] = emissive
    if matrix is not None:
        transform_vertices(out, matrix)
    return out


def shadow_blob(center, radius=1.6, strength=0.45):
    """Soft contact shadow on the floor under a character (draw in the translucent pass)."""
    c = np.array(center, np.float32)
    v = box((radius * 2, 0.001, radius * 1.6), "m_shadow", matrix=translate(c[0], c[1] + 0.03, c[2]), alpha=strength)
    return v[v[:, 6] > 0.5]                       # only the upward face


def _tile(t):
    if t.startswith(("c_", "face_", "shirt|", "pants|", "m_", "sign|")):
        return tx.ensure(t)
    return tx.ensure("c_" + t)


SOLIDS = []          # (min xyz, max xyz) boxes the camera must stay out of; filled while a set is built


def add_solid(lo, hi, kind="tree"):
    SOLIDS.append((np.array(lo, np.float32), np.array(hi, np.float32), kind))


def cat(parts):
    parts = [p for p in parts if p is not None and len(p)]
    return np.concatenate(parts) if parts else np.zeros((0, VERT), np.float32)


def part(center, size, tile, yaw=0.0, **kw):
    """A Roblox 'Part': box at world centre with optional yaw."""
    m = translate(*center) @ rot_y(yaw)
    return box(size, tile, matrix=m, **kw)


def ball(center, r, tile, steps=3, **kw):
    """Smooth Roblox-style ball (a fully rounded box)."""
    kw.pop("n", None)
    return rbox((r * 2, r * 1.8, r * 2), tile, r * 0.9, matrix=translate(*center), n=6, **kw)


# ================================================================== avatar
DEFAULT_LOOK = dict(skin="yellow", shirt=("plain", "blue", "white"), pants=("dark_gray", "black"),
                    hair=("short", "dark_brown"), arms=None, accessory=None, height=1.0)


def ensure_look(look):
    look = dict(look)
    if look.get("preset"):                       # ready-made attractive hero looks (rbxengine/heroes.py)
        from .heroes import hero_look
        base = hero_look(look.pop("preset"))
        look = dict(base, **look)
    lk = dict(DEFAULT_LOOK, **look)
    sk = lk["skin"]
    for e in tx.EXPRESSIONS:
        tx.ensure(f"face_{sk}_{e}")
    for e in tx.TALKERS:
        tx.ensure(f"face_{sk}_{e}-talk")
    st, sc, sa = lk["shirt"]
    tx.ensure(f"shirt|{st}|{sc}|{sa}")
    tx.ensure(f"pants|{lk['pants'][0]}|{lk['pants'][1]}")
    return lk


def avatar(look, pos, yaw=0.0, pose=None, expr="smile", alpha=1.0, flash=0.0):
    """Vertices for a blocky R6-style avatar.

    pose keys (all optional): walk (0..1), walk_phase, arms_up (0..1), wave (0..1), wave_phase,
    point (0..1), hug (0..1), shrug (0..1), facepalm (0..1), cross_arms (0..1), sit (0..1),
    lie (0..1, falls backwards), head_yaw, head_pitch, talk (0..1 head bob), talk_phase,
    shake (0..1 trembling), t (seconds, for idle breathing), bounce (0..1 happy hop), hold (prop name)
    """
    lk = dict(DEFAULT_LOOK, **look)
    p = pose or {}
    hgt = lk.get("height", 1.0)
    kw = dict(alpha=alpha, flash=flash)
    t = p.get("t", 0.0)
    shake = p.get("shake", 0.0)
    sx = np.sin(t * 47.0) * 0.035 * shake
    breathe = np.sin(t * 2.2) * 0.02
    bounce = abs(np.sin(t * 7.0)) * 0.35 * p.get("bounce", 0.0)
    sit = p.get("sit", 0.0)
    root = translate(pos[0] + sx, pos[1] + bounce - sit * 0.95, pos[2]) @ rot_y(yaw) @ scale(hgt)
    lie = p.get("lie", 0.0)
    if lie:
        root = root @ translate(0, 0.25 * lie, 0) @ rot_x(-1.5 * lie) @ translate(0, 0, 0)
    walk = p.get("walk", 0.0)
    ph = p.get("walk_phase", 0.0)
    swing = np.sin(ph) * 0.75 * walk
    sk = "c_" + lk["skin"] if not isinstance(lk["skin"], tuple) else lk["skin"]
    shirt_c = "c_" + lk["shirt"][1]
    pants_t = f"pants|{lk['pants'][0]}|{lk['pants'][1]}"
    pants_c = "c_" + lk["pants"][0]
    shoe_c = "c_" + lk["pants"][1]
    arm_t = lk.get("arms") or ("skin" if lk["shirt"][0] in ("tank",) else "sleeve")
    arm_tile = sk if arm_t == "skin" else shirt_c
    out = []

    # legs (2 x 1x2x1), pivot at hip y=2
    for side in (1, -1):
        a = swing * side - sit * 1.45
        m = root @ translate(side * 0.5, 2.0, 0) @ rot_x(a)
        out.append(rbox((0.98, 2.0, 1.0), [pants_t, pants_t, pants_c, shoe_c, pants_t, pants_t], 0.09,
                        matrix=m, offset=(0, -1.0, 0), n=3, **kw))
    # torso 2x2x1, centre at y=3
    torso_m = root @ translate(0, 2.0, 0) @ scale(1, 1 + breathe, 1) @ translate(0, -2.0, 0)
    st = lk["shirt"]
    out.append(rbox((2.0, 2.0, 1.0), [shirt_c, shirt_c, shirt_c, pants_c, f"shirt|{st[0]}|{st[1]}|{st[2]}", shirt_c],
                    0.1, matrix=torso_m, offset=(0, 3.0, 0), n=3, **kw))
    # arms 1x2x1, pivot at shoulder (x=±1.5, y=3.8)
    up = p.get("arms_up", 0.0)
    for side in (1, -1):              # +1 = character's left (+x)
        ax = -swing * side            # rot_x angle (negative = forward/up)
        az = side * 0.05
        if up:
            ax = ax * (1 - up) + (-2.9 + 0.25 * np.sin(t * 9 + side)) * up
            az += side * 0.35 * up
        if p.get("hug"):
            ax = ax * (1 - p["hug"]) - 1.45 * p["hug"]
            az -= side * 0.45 * p["hug"]
        if p.get("shrug"):
            ax = ax * (1 - p["shrug"]) - 0.5 * p["shrug"]
            az += side * 0.7 * p["shrug"]
        if p.get("cross_arms"):
            ax = ax * (1 - p["cross_arms"]) - 1.35 * p["cross_arms"]
            az -= side * 1.0 * p["cross_arms"]
        if sit:
            ax = ax * (1 - sit) - 0.5 * sit
        g = p.get("gesture", 0.0)
        if g:
            if side == -1:
                ax += -1.05 * g
                az += -0.25 * g
            else:
                ax += -0.35 * g
                az += 0.12 * g
        if side == -1:
            if p.get("wave"):
                w = p["wave"]
                ax = ax * (1 - w) + (-2.75) * w
                az += -0.45 * np.sin(p.get("wave_phase", t * 9)) * w - 0.2 * w
            if p.get("point"):
                ax = ax * (1 - p["point"]) - 1.55 * p["point"]
            if p.get("facepalm"):
                ax = ax * (1 - p["facepalm"]) - 2.3 * p["facepalm"]
                az += 0.55 * p["facepalm"]
            if p.get("hold"):
                ax = min(ax, -0.9)
        m = torso_m @ translate(side * 1.5, 3.85, 0) @ rot_z(az) @ rot_x(ax)
        if arm_t != "skin":
            out.append(rbox((0.98, 1.6, 1.0), [arm_tile, arm_tile, arm_tile, arm_tile, arm_tile, arm_tile], 0.09,
                            matrix=m, offset=(0, -0.65, 0), n=3, **kw))
            out.append(rbox((0.96, 0.5, 0.98), sk, 0.09, matrix=m, offset=(0, -1.6, 0), n=3, **kw))
        else:
            out.append(rbox((0.98, 2.0, 1.0), sk, 0.09, matrix=m, offset=(0, -0.85, 0), n=3, **kw))
        if side == -1 and p.get("hold"):
            hm = m @ translate(0, -1.95, 0.3)
            if p["hold"] == "umbrella":              # umbrellas stand upright from the hand, canopy over the head
                up = torso_m.copy()
                up[:3, 3] = hm[:3, 3]
                hm = up @ translate(0, 1.1, 0.3)
            out.append(prop_vertices(p["hold"], hm))
    # head (1.25 cube) pivot at neck y=4
    talk = p.get("talk", 0.0)
    hp = p.get("head_pitch", 0.0) + np.sin(p.get("talk_phase", t * 11)) * 0.06 * talk
    hm = torso_m @ translate(0, 4.0, 0) @ rot_y(p.get("head_yaw", 0.0)) @ rot_x(-hp)
    hs = 1.25
    face = f"face_{lk['skin']}_{expr}"
    out.append(rbox((hs * 1.08, hs, hs), [sk, sk, sk, sk, face, sk], 0.3, matrix=hm, offset=(0, hs / 2 + 0.02, 0),
                    n=6, **kw))
    out.append(rbox((0.7, 0.2, 0.7), sk, 0.08, matrix=hm, offset=(0, 0.02, 0), n=2, **kw))   # neck
    out.append(hair_vertices(lk.get("hair"), hm, hs, **kw))
    if lk.get("accessory"):
        out.append(accessory_vertices(lk["accessory"], hm, hs, **kw))
    return cat(out)


def hair_vertices(hair, hm, hs, **kw):
    """Smooth, rounded hair shells in the style of Roblox hair accessories."""
    if not hair or hair[0] == "bald":
        return None
    style, col = hair[0], "c_" + hair[1]
    w, h = hs * 1.08, hs / 2
    top = hs + 0.02
    out = []

    def rb(size, off, r=0.25, m=None, n=4):
        out.append(rbox(size, col, r, matrix=(hm if m is None else m), offset=off, n=n, **kw))

    if style != "cap":
        # shell over the crown and back of the head + a soft fringe
        rb((w + 0.16, hs * 0.42, hs + 0.16), (0, top - hs * 0.12, -0.02), 0.32, n=5)
        rb((w + 0.14, hs * 0.62, 0.3), (0, top - hs * 0.42, -h - 0.04), 0.14)
        for sx in (1, -1):
            rb((0.2, hs * 0.5, hs * 0.75), (sx * (w / 2 + 0.05), top - hs * 0.36, -0.12), 0.09)
        rb((w + 0.08, 0.26, 0.3), (0, top - 0.12, h + 0.02), 0.12)
    if style == "spiky":
        for x, z, az, ax in ((-0.38, 0.25, 0.45, 0.5), (0.0, 0.36, 0.0, 0.6), (0.38, 0.25, -0.45, 0.5),
                             (-0.22, -0.2, 0.3, -0.4), (0.24, -0.22, -0.3, -0.4), (0.0, 0.0, 0.0, 0.0)):
            m = hm @ translate(x, top + 0.12, z) @ rot_z(az) @ rot_x(ax)
            rb((0.34, 0.75, 0.34), (0, 0.32, 0), 0.15, m=m, n=3)
    elif style == "messy":
        for x, z, a in ((-0.35, 0.2, 0.4), (0.3, 0.3, -0.5), (0.1, -0.3, 0.2), (-0.15, 0.05, -0.2)):
            m = hm @ translate(x, top + 0.12, z) @ rot_y(a) @ rot_z(a * 0.6)
            rb((0.6, 0.32, 0.5), (0, 0.08, 0), 0.15, m=m, n=3)
    elif style == "long":
        rb((w + 0.2, hs * 1.75, 0.36), (0, top - hs * 0.95, -h - 0.08), 0.17)
        for sx in (1, -1):
            rb((0.24, hs * 1.45, 0.6), (sx * (w / 2 + 0.08), top - hs * 0.85, -0.25), 0.11)
    elif style == "ponytail":
        m = hm @ translate(0, top - 0.15, -h - 0.15) @ rot_x(0.35)
        rb((0.46, 1.3, 0.46), (0, -0.5, 0), 0.22, m=m, n=3)
        rb((0.3, 0.2, 0.3), (0, top - 0.15, -h - 0.12), 0.08, n=2)
    elif style == "bob":
        for sx in (1, -1):
            rb((0.26, hs * 0.95, hs + 0.1), (sx * (w / 2 + 0.07), top - hs * 0.45, -0.04), 0.12)
        rb((w + 0.24, hs * 0.95, 0.26), (0, top - hs * 0.45, -h - 0.06), 0.12)
    elif style == "bun":
        rb((0.62, 0.55, 0.62), (0, top + 0.32, -0.3), 0.27, n=4)
    elif style == "pigtails":
        for sx in (1, -1):
            m = hm @ translate(sx * (w / 2 + 0.25), top - 0.45, -0.2) @ rot_z(sx * 0.4)
            rb((0.42, 0.95, 0.42), (0, -0.3, 0), 0.2, m=m, n=3)
    elif style == "fringe":
        rb((w + 0.1, 0.42, 0.28), (0, top - 0.25, h + 0.04), 0.14)
    elif style == "swoop":                       # big side-swept hero hair with volume
        rb((w + 0.22, 0.5, hs + 0.2), (0, top + 0.12, -0.02), 0.24, n=5)
        for x, z, a, sz in ((-0.32, 0.38, 0.55, 0.8), (0.0, 0.42, 0.35, 0.85), (0.32, 0.36, 0.2, 0.75)):
            m = hm @ translate(x, top + 0.1, z) @ rot_z(a) @ rot_x(0.35)
            rb((0.62 * sz, 0.4, 0.62), (0.18, 0.12, 0), 0.18, m=m, n=3)
        m = hm @ translate(0.42, top - 0.08, h + 0.08) @ rot_z(-0.5)
        rb((0.5, 0.62, 0.26), (0, -0.1, 0), 0.12, m=m, n=3)
    elif style == "fluffy":                      # soft layered curls all over
        for x, y, z in ((-0.42, 0.18, 0.2), (0.0, 0.3, 0.3), (0.42, 0.18, 0.2), (-0.3, 0.32, -0.2),
                        (0.3, 0.32, -0.2), (0.0, 0.4, 0.0), (-0.5, -0.05, -0.1), (0.5, -0.05, -0.1), (0.0, 0.0, -0.5)):
            rb((0.58, 0.48, 0.58), (x, top + y, z), 0.24, n=4)
    elif style == "wavy_long":                   # long voluminous hair with a side part
        rb((w + 0.24, 0.46, hs + 0.2), (0, top + 0.08, -0.02), 0.24, n=5)
        rb((w + 0.3, hs * 1.85, 0.44), (0, top - hs * 0.95, -h - 0.1), 0.2)
        for sx in (1, -1):
            rb((0.3, hs * 1.55, 0.7), (sx * (w / 2 + 0.1), top - hs * 0.85, -0.18), 0.14)
            rb((0.36, 0.4, 0.5), (sx * (w / 2 + 0.12), top - hs * 1.7, 0.05), 0.17, n=3)
        m = hm @ translate(-0.3, top + 0.02, h + 0.06) @ rot_z(0.45)
        rb((0.62, 0.34, 0.24), (0, 0, 0), 0.12, m=m, n=3)
    elif style == "cap":
        rb((w + 0.16, 0.5, hs + 0.16), (0, top + 0.02, 0), 0.24, n=5)
        rb((w * 0.9, 0.09, 0.65), (0, top - 0.12, h + 0.32), 0.04, n=2)
        rb((0.16, 0.1, 0.16), (0, top + 0.28, 0), 0.05, n=2)
    return cat(out)


def accessory_vertices(acc, hm, hs, **kw):
    name = acc[0] if isinstance(acc, (tuple, list)) else acc
    col = "c_" + (acc[1] if isinstance(acc, (tuple, list)) and len(acc) > 1 else "black")
    h = hs / 2
    out = []
    if name == "glasses":
        for sx in (1, -1):
            for dy, hh in ((0.15, 0.05), (-0.15, 0.05)):
                out.append(box((0.42, hh, 0.06), col, matrix=hm, offset=(sx * 0.3, hs * 0.6 + dy, h + 0.05), **kw))
            for dx in (-0.21, 0.21):
                out.append(box((0.05, 0.34, 0.06), col, matrix=hm, offset=(sx * 0.3 + dx, hs * 0.6, h + 0.05), **kw))
        out.append(box((0.2, 0.06, 0.06), col, matrix=hm, offset=(0, hs * 0.62, h + 0.05), **kw))
    elif name == "crown":
        out.append(box((hs * 0.9, 0.3, hs * 0.9), "c_gold", matrix=hm, offset=(0, hs + 0.45, 0), emissive=0.2, **kw))
        for x in (-0.35, 0, 0.35):
            out.append(box((0.18, 0.3, 0.18), "c_gold", matrix=hm, offset=(x, hs + 0.7, h * 0.8), emissive=0.2, **kw))
    elif name == "headphones":
        out.append(box((hs + 0.3, 0.15, 0.3), col, matrix=hm, offset=(0, hs + 0.2, 0), **kw))
        for sx in (1, -1):
            out.append(box((0.2, 0.5, 0.5), col, matrix=hm, offset=(sx * (h + 0.12), hs * 0.5, 0), **kw))
    elif name == "halo":
        out.append(box((hs * 0.9, 0.08, hs * 0.9), "c_gold", matrix=hm, offset=(0, hs + 0.7, 0), emissive=0.8, **kw))
    elif name == "horns":
        for sx in (1, -1):
            m = hm @ translate(sx * 0.4, hs + 0.15, 0.1) @ rot_z(-sx * 0.4)
            out.append(box((0.2, 0.45, 0.2), "c_red", matrix=m, offset=(0, 0.2, 0), **kw))
    elif name == "mask":
        out.append(box((hs + 0.04, hs * 0.42, 0.06), col, matrix=hm, offset=(0, hs * 0.28, h + 0.03), **kw))
    elif name == "bow":
        out.append(box((0.6, 0.3, 0.2), col, matrix=hm, offset=(0.35, hs + 0.2, 0.2), **kw))
    return cat(out)


# ================================================================== props
def prop_vertices(name, m, **kw):
    """Small hand-held / table props placed with matrix m (origin at the prop's base)."""
    if name == "phone":
        return cat([box((0.5, 0.9, 0.1), "c_black", matrix=m, offset=(0, 0.45, 0), **kw),
                    box((0.42, 0.75, 0.02), "c_neon_blue", matrix=m, offset=(0, 0.45, 0.06), emissive=0.7, **kw)])
    if name == "coin":
        return box((0.7, 0.7, 0.12), "c_gold", matrix=m, offset=(0, 0.35, 0), emissive=0.3, **kw)
    if name == "pizza":
        return box((1.0, 0.1, 1.0), "c_orange", matrix=m, offset=(0, 0.05, 0), **kw)
    if name == "gift":
        return cat([box((0.9, 0.8, 0.9), "c_red", matrix=m, offset=(0, 0.4, 0), **kw),
                    box((0.95, 0.15, 0.2), "c_gold", matrix=m, offset=(0, 0.6, 0), **kw)])
    if name == "cake":
        return cat([box((1.4, 0.7, 1.4), "c_pink", matrix=m, offset=(0, 0.35, 0), **kw),
                    box((1.42, 0.15, 1.42), "c_white", matrix=m, offset=(0, 0.72, 0), **kw),
                    box((0.1, 0.4, 0.1), "c_yellow", matrix=m, offset=(0, 1.0, 0), emissive=0.8, **kw)])
    if name == "sandwich":                           # stacked bread, turkey, lettuce
        return cat([box((1.3, 0.22, 1.0), "c_tan", matrix=m, offset=(0, 0.15, 0), **kw),
                    box((1.36, 0.12, 1.06), "c_lime", matrix=m, offset=(0, 0.32, 0), **kw),
                    box((1.3, 0.16, 1.0), "c_pink", matrix=m, offset=(0, 0.46, 0), **kw),
                    box((1.3, 0.22, 1.0), "c_tan", matrix=m, offset=(0, 0.65, 0), **kw)])
    if name == "trophy":                             # gold cup on a dark base
        return cat([box((0.9, 0.3, 0.9), "c_dark_gray", matrix=m, offset=(0, 0.15, 0), **kw),
                    box((0.25, 0.6, 0.25), "c_gold", matrix=m, offset=(0, 0.6, 0), emissive=0.3, **kw),
                    box((1.0, 0.9, 1.0), "c_gold", matrix=m, offset=(0, 1.35, 0), emissive=0.35, **kw),
                    box((0.25, 0.5, 0.25), "c_gold", matrix=m, offset=(0.65, 1.4, 0), emissive=0.3, **kw),
                    box((0.25, 0.5, 0.25), "c_gold", matrix=m, offset=(-0.65, 1.4, 0), emissive=0.3, **kw)])
    if name == "sword":
        return cat([box((0.18, 1.8, 0.08), "c_silver", matrix=m, offset=(0, 1.2, 0), emissive=0.15, **kw),
                    box((0.6, 0.12, 0.2), "c_gold", matrix=m, offset=(0, 0.3, 0), **kw)])
    if name == "book":
        return box((0.8, 1.0, 0.25), "c_red", matrix=m, offset=(0, 0.5, 0), **kw)
    if name == "flower":
        return cat([box((0.08, 0.8, 0.08), "c_green", matrix=m, offset=(0, 0.4, 0), **kw),
                    box((0.4, 0.3, 0.4), "c_pink", matrix=m, offset=(0, 0.9, 0), **kw)])
    if name == "key":
        return box((0.3, 0.8, 0.08), "c_gold", matrix=m, offset=(0, 0.4, 0), emissive=0.3, **kw)
    if name == "potion":
        return cat([box((0.5, 0.6, 0.5), "c_neon_green", matrix=m, offset=(0, 0.3, 0), emissive=0.6, alpha=0.85, **kw),
                    box((0.2, 0.25, 0.2), "c_glass", matrix=m, offset=(0, 0.72, 0), **kw)])
    if name == "bag":
        return cat([box((0.9, 1.1, 0.6), "c_tan", matrix=m, offset=(0, 0.55, 0), **kw),
                    box((0.3, 0.35, 0.3), "c_red", matrix=m, offset=(-0.15, 1.2, 0), **kw),
                    box((0.25, 0.4, 0.25), "c_lime", matrix=m, offset=(0.2, 1.2, 0.05), **kw)])
    if name == "umbrella":                           # yellow canopy, stepped dome
        return cat([box((0.1, 3.4, 0.1), "c_dark_gray", matrix=m, offset=(0, 1.7, 0), **kw),
                    rbox((3.6, 0.35, 3.6), "c_yellow", 0.2, matrix=m, offset=(0, 3.35, 0), n=3, **kw),
                    rbox((2.4, 0.35, 2.4), "c_yellow", 0.2, matrix=m, offset=(0, 3.6, 0), n=3, **kw),
                    box((0.18, 0.3, 0.18), "c_dark_gray", matrix=m, offset=(0, 3.85, 0), **kw)])
    if name == "letter":
        return box((0.9, 0.6, 0.05), "c_cream", matrix=m, offset=(0, 0.3, 0), **kw)
    if name == "flashlight":
        return box((0.25, 0.25, 0.9), "c_dark_gray", matrix=m, offset=(0, 0.1, 0.3), **kw)
    raise KeyError(f"unknown prop '{name}'")


PROPS = ("bag", "umbrella", "phone", "coin", "pizza", "gift", "cake", "sword", "book", "flower", "key", "potion", "letter", "flashlight")


# ================================================================== renderer
from .shadows import ShadowRenderer as RbxRenderer  # noqa: E402,F401  (real sun shadows)
