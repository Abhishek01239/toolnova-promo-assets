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


def _tile(t):
    if t.startswith(("c_", "face_", "shirt|", "pants|", "m_")):
        return tx.ensure(t)
    return tx.ensure("c_" + t)


def cat(parts):
    parts = [p for p in parts if p is not None and len(p)]
    return np.concatenate(parts) if parts else np.zeros((0, VERT), np.float32)


def part(center, size, tile, yaw=0.0, **kw):
    """A Roblox 'Part': box at world centre with optional yaw."""
    m = translate(*center) @ rot_y(yaw)
    return box(size, tile, matrix=m, **kw)


def ball(center, r, tile, steps=3, **kw):
    """Chunky 'ball' made of three crossed boxes (reads as round at Roblox scale)."""
    m = translate(*center)
    out = []
    for i in range(steps):
        a = i * np.pi / (2 * steps)
        mm = m @ rot_y(a)
        out.append(box((r * 2, r * 1.5, r * 2), tile, matrix=mm, **kw))
        out.append(box((r * 1.6, r * 2, r * 1.6), tile, matrix=mm, **kw))
    return cat(out)


# ================================================================== avatar
DEFAULT_LOOK = dict(skin="yellow", shirt=("plain", "blue", "white"), pants=("dark_gray", "black"),
                    hair=("short", "dark_brown"), arms=None, accessory=None, height=1.0)


def ensure_look(look):
    lk = dict(DEFAULT_LOOK, **look)
    sk = lk["skin"]
    for e in tx.EXPRESSIONS:
        tx.ensure(f"face_{sk}_{e}")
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
        out.append(box((0.98, 2.0, 1.0), [pants_t, pants_t, pants_c, shoe_c, pants_t, pants_t],
                       matrix=m, offset=(0, -1.0, 0), **kw))
    # torso 2x2x1, centre at y=3
    torso_m = root @ translate(0, 2.0, 0) @ scale(1, 1 + breathe, 1) @ translate(0, -2.0, 0)
    st = lk["shirt"]
    out.append(box((2.0, 2.0, 1.0), [shirt_c, shirt_c, shirt_c, pants_c, f"shirt|{st[0]}|{st[1]}|{st[2]}", shirt_c],
                   matrix=torso_m, offset=(0, 3.0, 0), **kw))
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
        out.append(box((0.98, 2.0, 1.0), [arm_tile, arm_tile, arm_tile, sk, arm_tile, arm_tile],
                       matrix=m, offset=(0, -0.85, 0), **kw))
        # hand tip in skin colour when sleeves
        if arm_t != "skin":
            out.append(box((0.99, 0.35, 1.01), sk, matrix=m, offset=(0, -1.7, 0), **kw))
        if side == -1 and p.get("hold"):
            out.append(prop_vertices(p["hold"], m @ translate(0, -1.95, 0.3)))
    # head (1.25 cube) pivot at neck y=4
    talk = p.get("talk", 0.0)
    hp = p.get("head_pitch", 0.0) + np.sin(p.get("talk_phase", t * 11)) * 0.06 * talk
    hm = torso_m @ translate(0, 4.0, 0) @ rot_y(p.get("head_yaw", 0.0)) @ rot_x(-hp)
    hs = 1.25
    face = f"face_{lk['skin']}_{expr}"
    out.append(box((hs, hs, hs), [sk, sk, sk, sk, face, sk], matrix=hm, offset=(0, hs / 2 + 0.02, 0), **kw))
    out.append(hair_vertices(lk.get("hair"), hm, hs, **kw))
    if lk.get("accessory"):
        out.append(accessory_vertices(lk["accessory"], hm, hs, **kw))
    return cat(out)


def hair_vertices(hair, hm, hs, **kw):
    if not hair or hair[0] == "bald":
        return None
    style, col = hair[0], "c_" + hair[1]
    h = hs / 2
    out = []
    top = hs + 0.02
    if style in ("short", "spiky", "messy", "long", "bob", "ponytail", "bun", "pigtails", "fringe"):
        # cap over the top and back
        out.append(box((hs + 0.12, 0.32, hs + 0.12), col, matrix=hm, offset=(0, top + 0.1, 0), **kw))
        out.append(box((hs + 0.12, hs * 0.55, 0.16), col, matrix=hm, offset=(0, top - hs * 0.22, -h - 0.04), **kw))
        for sx in (1, -1):
            out.append(box((0.14, hs * 0.38, hs + 0.1), col, matrix=hm, offset=(sx * (h + 0.04), top - hs * 0.15, 0), **kw))
        # fringe
        out.append(box((hs + 0.1, 0.2, 0.16), col, matrix=hm, offset=(0, top - 0.06, h + 0.04), **kw))
    if style == "spiky":
        for i, (x, z, a) in enumerate(((-0.4, 0.3, 0.5), (0.0, 0.4, 0.0), (0.4, 0.3, -0.5), (-0.2, -0.2, 0.3), (0.25, -0.25, -0.3))):
            m = hm @ translate(x, top + 0.3, z) @ rot_z(a) @ rot_x(0.4 if z > 0 else -0.4)
            out.append(box((0.32, 0.6, 0.32), col, matrix=m, offset=(0, 0.2, 0), **kw))
    elif style == "messy":
        for x, z in ((-0.35, 0.2), (0.3, 0.35), (0.1, -0.3)):
            m = hm @ translate(x, top + 0.25, z) @ rot_y(x * 2) @ rot_z(z)
            out.append(box((0.5, 0.3, 0.5), col, matrix=m, **kw))
    elif style in ("long", "ponytail"):
        if style == "long":
            out.append(box((hs + 0.16, hs * 1.7, 0.3), col, matrix=hm, offset=(0, top - hs * 0.75, -h - 0.1), **kw))
            for sx in (1, -1):
                out.append(box((0.18, hs * 1.4, 0.5), col, matrix=hm, offset=(sx * (h + 0.07), top - hs * 0.65, -0.25), **kw))
        else:
            m = hm @ translate(0, top - 0.1, -h - 0.15) @ rot_x(0.35)
            out.append(box((0.4, 1.2, 0.4), col, matrix=m, offset=(0, -0.5, 0), **kw))
    elif style == "bob":
        for sx in (1, -1):
            out.append(box((0.2, hs * 0.85, hs + 0.14), col, matrix=hm, offset=(sx * (h + 0.06), top - hs * 0.4, -0.02), **kw))
        out.append(box((hs + 0.2, hs * 0.85, 0.2), col, matrix=hm, offset=(0, top - hs * 0.4, -h - 0.06), **kw))
    elif style == "bun":
        out.append(box((0.55, 0.5, 0.55), col, matrix=hm, offset=(0, top + 0.45, -0.25), **kw))
    elif style == "pigtails":
        for sx in (1, -1):
            m = hm @ translate(sx * (h + 0.25), top - 0.4, -0.2) @ rot_z(sx * 0.4)
            out.append(box((0.38, 0.9, 0.38), col, matrix=m, offset=(0, -0.3, 0), **kw))
    elif style == "cap":
        out.append(box((hs + 0.14, 0.42, hs + 0.14), col, matrix=hm, offset=(0, top + 0.12, 0), **kw))
        out.append(box((hs + 0.1, 0.1, 0.6), col, matrix=hm, offset=(0, top - 0.02, h + 0.3), **kw))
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
    if name == "letter":
        return box((0.9, 0.6, 0.05), "c_cream", matrix=m, offset=(0, 0.3, 0), **kw)
    if name == "flashlight":
        return box((0.25, 0.25, 0.9), "c_dark_gray", matrix=m, offset=(0, 0.1, 0.3), **kw)
    raise KeyError(f"unknown prop '{name}'")


PROPS = ("phone", "coin", "pizza", "gift", "cake", "sword", "book", "flower", "key", "potion", "letter", "flashlight")


# ================================================================== renderer
class RbxRenderer(Renderer):
    """The engine's renderer with the smooth Roblox atlas (linear filtering) instead of the voxel atlas."""

    def __init__(self, width, height, samples=4):
        super().__init__(width, height, samples)
        atlas = tx.get_atlas()
        self.tex.release()
        self.tex = self.ctx.texture((tx.ATLAS_PX, tx.ATLAS_PX), 4, atlas.tobytes())
        self.tex.build_mipmaps(0, 4)
        self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
