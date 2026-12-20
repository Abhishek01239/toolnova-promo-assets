"""Locations built from Roblox-style parts. Each builder returns a Set:

    verts        opaque mesh (cached as a static)
    trans        translucent mesh (glass, water) or None
    env          sky / light / fog for the chosen time of day
    marks        named spots {name: (x, y, z)} actors can stand on (y = floor height)
    cam_yaw      (min, max) allowed camera azimuth in degrees, 0 = camera on +z looking -z.
                 Interiors have their open 4th wall on +z, so cameras stay on that side.

Time of day: "day", "sunset", "night".
"""
import numpy as np
from .core import part, ball, cat, box, translate, rot_y, rbox
from . import nature as N

TIMES = {
    "day": dict(zenith=(0.14, 0.45, 1.0), horizon=(0.55, 0.8, 1.0), below=(0.6, 0.72, 0.85),
                sun_dir=(0.45, 0.75, 0.35), sun_vis=1.0, moon_vis=0.0, stars=0.0, clouds=0.55,
                cloud_lit=(1.0, 1.0, 1.0), cloud_dark=(0.85, 0.9, 0.98),
                sun=(1.0, 0.95, 0.84), ambient=(0.80, 0.80, 0.86), fog=(0.62, 0.8, 1.0), exposure=1.04),
    "sunset": dict(zenith=(0.3, 0.2, 0.66), horizon=(1.0, 0.52, 0.25), below=(0.6, 0.42, 0.45),
                   sun_dir=(0.8, 0.2, 0.4), sun_vis=1.0, moon_vis=0.0, stars=0.05, clouds=0.5,
                   cloud_lit=(1.0, 0.75, 0.55), cloud_dark=(0.6, 0.45, 0.6),
                   sun=(1.0, 0.75, 0.55), ambient=(0.66, 0.6, 0.7), fog=(0.95, 0.68, 0.55), exposure=1.05),
    "night": dict(zenith=(0.02, 0.03, 0.12), horizon=(0.10, 0.12, 0.30), below=(0.05, 0.06, 0.15),
                  sun_dir=(-0.3, 0.6, 0.4), sun_vis=0.0, moon_vis=1.0, stars=1.0, clouds=0.0,
                  cloud_lit=(0.4, 0.4, 0.6), cloud_dark=(0.1, 0.1, 0.2),
                  sun=(0.45, 0.5, 0.8), ambient=(0.42, 0.45, 0.66), fog=(0.06, 0.07, 0.16), exposure=1.25),
}
INDOOR_LIGHT = {"day": dict(sun=(0.95, 0.92, 0.86), ambient=(0.86, 0.86, 0.9), exposure=1.0),
                "sunset": dict(sun=(1.0, 0.78, 0.6), ambient=(0.78, 0.72, 0.78), exposure=1.0),
                "night": dict(sun=(0.65, 0.62, 0.8), ambient=(0.55, 0.55, 0.72), exposure=1.15)}


def env_for(time, indoor=False, fog=(70.0, 260.0)):
    e = dict(TIMES[time])
    if indoor:
        e.update(INDOOR_LIGHT[time])
        e["sun_dir"] = (0.35, 0.8, 0.45)
    sky = {k: e[k] for k in ("zenith", "horizon", "below", "sun_dir", "sun_vis", "moon_vis", "stars", "clouds",
                             "cloud_lit", "cloud_dark")}
    sky["sun_size"] = 0.05
    light = dict(dir=e["sun_dir"], sun=e["sun"], ambient=e["ambient"], exposure=e["exposure"], sun_power=0.5)
    return dict(sky=sky, light=light, fog=dict(color=e["fog"], start=fog[0], end=fog[1]))


class Set:
    def __init__(self, name, verts, trans, env, marks, cam_yaw=(-180, 180), indoor=False, paths=None):
        self.name, self.verts, self.trans, self.env, self.marks = name, verts, trans, env, marks
        self.cam_yaw, self.indoor = cam_yaw, indoor
        self.paths = paths or []          # background walkers: list of ((x,y,z) start, (x,y,z) end)
        self.furniture = []               # (x0, z0, x1, z1) floor footprints characters must not stand inside


# ------------------------------------------------------------------ helpers
def tiled(x0, z0, x1, z1, y, tile, step=4.0, th=0.4):
    out = []
    x = x0
    while x < x1 - 1e-6:
        z = z0
        w = min(step, x1 - x)
        while z < z1 - 1e-6:
            d = min(step, z1 - z)
            out.append(part((x + w / 2, y - th / 2, z + d / 2), (w, th, d), tile))
            z += step
        x += step
    return cat(out)


def wall_strip(x0, x1, z, h, tile, step=4.0, th=0.6, y0=0.0, axis="x"):
    out = []
    a = x0
    while a < x1 - 1e-6:
        w = min(step, x1 - a)
        c = a + w / 2
        if axis == "x":
            out.append(part((c, y0 + h / 2, z), (w, h, th), tile))
        else:
            out.append(part((z, y0 + h / 2, c), (th, h, w), tile))
        a += step
    return cat(out)


def room_shell(w=26, d=22, h=11, floor="m_wood_floor", wall="m_wallpaper", window="m_window", door=True):
    x0, x1, z0, z1 = -w / 2, w / 2, -d / 2, d / 2
    v = [tiled(x0, z0, x1, z1 + 18, 0.0, floor),            # floor runs past the open 4th wall (no void on camera)
         wall_strip(z1, z1 + 18, x0, h, wall, step=6, axis="z"),
         wall_strip(z1, z1 + 18, x1, h, wall, step=6, axis="z"),
         part((0, h + 0.3, z1 + 9), (w, 0.6, 18), "white"),
         wall_strip(x0, x1, z0, h, wall, step=w / 6),
         wall_strip(z0, z1, x0, h, wall, step=d / 5, axis="z"),
         wall_strip(z0, z1, x1, h, wall, step=d / 5, axis="z"),
         part((0, h + 0.3, 0), (w, 0.6, d), "white"),
         part((0, 0.4, z0 + 0.4), (w, 0.8, 0.3), "white")]           # skirting
    v.append(part((-w * 0.22, h * 0.55, z0 + 0.33), (5, 4.5, 0.2), window))
    if door:
        v.append(part((w * 0.3, 3.6, z0 + 0.33), (3.6, 7.2, 0.25), "m_door"))
    return v


def tree(x, z, h=6, leaf="green", s=1.0):
    from .core import rbox
    return cat([rbox((1.3 * s, h, 1.3 * s), "brown", 0.6 * s, matrix=translate(x, h / 2, z), n=3),
                ball((x, h + 1.6 * s, z), 2.8 * s, leaf),
                ball((x + 1.6 * s, h + 0.6 * s, z + 0.6 * s), 1.8 * s, leaf),
                ball((x - 1.4 * s, h + 0.8 * s, z - 0.8 * s), 1.9 * s, leaf)])


def house(x, z, w=14, d=12, h=9, wall="m_brick", roof="m_roof", yaw=0.0, lit=False, night=False):
    from .core import add_solid
    hw, hd = (w / 2 + 0.8, d / 2 + 0.8) if abs(np.sin(yaw)) < 0.5 else (d / 2 + 0.8, w / 2 + 0.8)
    add_solid((x - hw, 0, z - hd), (x + hw, h + 3, z + hd), "house")
    m = translate(x, 0, z) @ rot_y(yaw)
    win = "m_window_lit" if lit else ("m_window_night" if night else "m_window")
    parts = [box((w, h, d), wall, matrix=m, offset=(0, h / 2, 0)),
             box((w + 1.2, 1.2, d + 1.2), roof, matrix=m, offset=(0, h + 0.6, 0)),
             box((w * 0.7, 1.6, d * 0.7), roof, matrix=m, offset=(0, h + 2.0, 0)),
             box((3.2, 6.4, 0.3), "m_door", matrix=m, offset=(0, 3.2, d / 2 + 0.1))]
    for sx in (-1, 1):
        parts.append(box((3.6, 3.2, 0.3), win, matrix=m, offset=(sx * w * 0.3, h * 0.55, d / 2 + 0.1)))
    return cat(parts)


BUNTING = ("red", "yellow", "blue", "green", "orange", "violet", "teal", "hot_pink")


def bunting(p0, p1, sag=1.2, n=None, seed=0):
    """A string of triangular party flags between two points (the town-square look)."""
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    L = float(np.linalg.norm(p1 - p0))
    n = n or max(4, int(L / 1.4))
    yaw = np.arctan2(p1[0] - p0[0], p1[2] - p0[2])
    out = []
    for i in range(n + 1):
        f = i / n
        q = p0 + (p1 - p0) * f
        q[1] -= sag * 4 * f * (1 - f)
        if i < n:
            f2 = (i + 0.5) / n
            q2 = p0 + (p1 - p0) * f2
            q2[1] -= sag * 4 * f2 * (1 - f2)
            out.append(box((0.06, 0.06, L / n), "dark_gray", matrix=translate(*((q + q2) / 2)) @ rot_y(yaw)))
            m = translate(q2[0], q2[1] - 0.45, q2[2]) @ rot_y(yaw + np.pi / 2) @ rot_z_(np.pi / 4)
            out.append(box((0.6, 0.6, 0.04), BUNTING[(i + seed) % len(BUNTING)], matrix=m))
    return cat(out)


def rot_z_(a):
    from .core import rot_z
    return rot_z(a)


def shop_sign(x, y, z, text, bg="dark_green", yaw=0.0, w=5.0):
    m = translate(x, y, z) @ rot_y(yaw)
    return cat([box((w, w / 4, 0.25), f"sign|{text}|{bg}", matrix=m),
                box((0.12, 0.12, 0.6), "dark_gray", matrix=m @ translate(-w * 0.35, w / 8 + 0.1, -0.3)),
                box((0.12, 0.12, 0.6), "dark_gray", matrix=m @ translate(w * 0.35, w / 8 + 0.1, -0.3))])


def lamp(x, z, night=False):
    return cat([part((x, 4, z), (0.5, 8, 0.5), "dark_gray"),
                part((x, 8.3, z), (1.4, 0.8, 1.4), "yellow" if night else "light_gray", emissive=0.9 if night else 0.0)])


def car(x, z, col="red", yaw=0.0):
    m = translate(x, 0, z) @ rot_y(yaw)
    out = [box((4.2, 1.6, 8.0), col, matrix=m, offset=(0, 1.5, 0)),
           box((3.8, 1.5, 4.2), "m_window", matrix=m, offset=(0, 3.0, -0.4))]
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(box((0.8, 1.4, 1.4), "black", matrix=m, offset=(sx * 2.0, 0.7, sz * 2.6)))
    return cat(out)


# ------------------------------------------------------------------ interiors
def bedroom(time="day"):
    night = time == "night"
    v = room_shell(wall="m_wall_blue", window="m_window_night" if night else "m_window")
    v += [part((-8, 1.0, -6), (7, 2.0, 10), "white"),                    # bed
          part((-8, 2.1, -4.5), (7.1, 0.4, 7.2), "m_blanket"),
          part((-8, 2.4, -9.6), (6, 0.9, 1.6), "white"),                  # pillow
          part((-8, 2.6, -10.6), (7.2, 5.2, 0.8), "dark_wood"),           # headboard
          part((9.5, 2.0, -9.6), (5, 4, 2), "wood"),                      # desk
          part((9.5, 4.7, -10.2), (3.2, 2.2, 0.3), "m_tv", emissive=0.35),
          part((-1, 3.2, -10.5), (4, 6.4, 1.4), "m_bookshelf"),
          part((2, 0.05, 1), (9, 0.1, 6), "lavender")]                    # rug
    return Set("bedroom", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 0), a=(-2.5, 0, 1.5), b=(2.5, 0, 1.5), bed=(-8, 2.3, -5), desk=(9.5, 0, -6.5),
        door=(6.4, 0, -6.8), window=(-3.1, 0, -7.4)), cam_yaw=(-70, 70), indoor=True)


def kitchen(time="day"):
    v = room_shell(floor="m_tiles", wall="white", window="m_window_night" if time == "night" else "m_window")
    v += [part((-4, 2.0, -9.5), (14, 4, 2.6), "wood"), part((-4, 4.1, -9.5), (14.2, 0.3, 2.8), "light_gray"),
          part((7.5, 4.5, -9.6), (4, 9, 2.6), "m_fridge"),
          part((0, 2.4, 1.5), (8, 0.4, 5), "wood"),                       # table
          *[part((sx * 3.4, 1.1, 1.5 + sz * 2.0), (0.4, 2.2, 0.4), "dark_wood") for sx in (-1, 1) for sz in (-1, 1)],
          part((-6, 1.5, 1.5), (2.2, 0.4, 2.2), "red"), part((6, 1.5, 1.5), (2.2, 0.4, 2.2), "red")]
    return Set("kitchen", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 6.2), a=(-3, 0, 6.2), b=(3, 0, 6.2), table=(0, 2.6, 1.5), fridge=(7.5, 0, -6.8),
        seat_l=(-6, 0, 1.5), seat_r=(6, 0, 1.5), door=(7.8, 0, -6.8)), cam_yaw=(-70, 70), indoor=True)


def living_room(time="day"):
    v = room_shell(wall="m_wallpaper", window="m_window_night" if time == "night" else "m_window")
    v += [part((0, 1.0, -7), (12, 2, 4), "navy"), part((0, 2.8, -8.6), (12, 3.6, 1), "navy"),     # sofa
          part((-6.5, 1.8, -7), (1, 3.6, 4), "navy"), part((6.5, 1.8, -7), (1, 3.6, 4), "navy"),
          part((0, 1.1, -1.5), (6, 0.3, 3), "dark_wood"),
          part((9.5, 4.5, -2), (0.4, 4.2, 7), "m_tv", emissive=0.4),
          part((9.8, 1.5, -2), (1.4, 3, 6), "dark_wood"),
          part((-10, 0.05, 0), (5, 0.1, 5), "beige"),
          ball((-10.5, 2.5, -8.5), 1.6, "green"), part((-10.5, 0.9, -8.5), (1.6, 1.8, 1.6), "brick")]
    return Set("living_room", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 2), a=(-3, 0, 3), b=(3, 0, 3), sofa=(0, 0, -6.2), sofa_l=(-3, 0, -6.2), sofa_r=(3, 0, -6.2),
        tv=(8, 0, -2), door=(7.8, 0, -8.5)), cam_yaw=(-70, 70), indoor=True)


def classroom(time="day"):
    v = room_shell(w=30, d=26, floor="m_tiles", wall="beige", window="m_window")
    v += [part((0, 5.5, -12.6), (14, 5, 0.3), "m_chalkboard"), part((0, 2.2, -9), (6, 0.4, 3), "dark_wood"),
          part((0, 1.0, -9), (5.6, 2.0, 2.6), "wood")]
    for row in range(3):
        for col in range(4):
            x, z = -9 + col * 6, -3 + row * 5
            v += [part((x, 2.0, z), (3.4, 0.3, 2.4), "wood"), part((x, 1.0, z), (0.4, 2.0, 0.4), "gray"),
                  part((x, 0.9, z + 1.9), (2, 0.3, 1.6), "blue")]
    v.append(bunting((-14, 9.6, -12.4), (14, 9.6, -12.4), sag=0.8, n=18))
    return Set("classroom", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 11), a=(-2.5, 0, 11), b=(2.5, 0, 11), teacher=(0, 0, -6.2), desk1=(-3, 0, 4.9),
        desk2=(3, 0, 4.9), board=(-5.5, 0, -11), aisle=(0, 0, 3), door=(9, 0, -10.5)), cam_yaw=(-70, 70), indoor=True)


def hallway(time="day"):
    v = [tiled(-6, -30, 6, 10, 0, "m_tiles"), part((0, 10.3, -10), (12, 0.6, 40), "white")]
    for side in (-1, 1):
        v.append(wall_strip(-30, 10, side * 6, 10, "beige", step=5, axis="z"))
        for i in range(10):
            v.append(part((side * 5.5, 3.5, -28 + i * 3.6), (0.8, 7, 3.2), "m_locker"))
    v.append(part((0, 5, -30), (12, 10, 0.6), "beige"))
    v.append(part((0, 8.5, -29.6), (3, 1.2, 0.2), "m_sign_exit", emissive=0.6))
    return Set("hallway", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 0), a=(-2, 0, 0), b=(2, 0, 0), far=(0, 0, -22), mid=(0, 0, -10)), cam_yaw=(-35, 35), indoor=True)


def hospital(time="day"):
    v = room_shell(floor="m_tiles", wall="mint", window="m_window_night" if time == "night" else "m_window")
    v += [part((-6, 1.6, -5), (5, 1.2, 10), "white"), part((-6, 2.3, -4), (5.1, 0.3, 7), "sky"),
          part((-6, 2.6, -9.2), (4, 0.8, 1.4), "white"),
          part((1, 4.5, -9.8), (2.6, 3, 1), "dark_gray"), part((1, 4.5, -9.25), (2.2, 2.4, 0.1), "neon_green", emissive=0.7),
          part((1, 1.5, -9.8), (0.3, 3, 0.3), "silver")]
    return Set("hospital", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 2), a=(-2, 0, 3), b=(3, 0, 3), bed=(-6, 2.4, -5), bedside=(-2.5, 0, -4), door=(7.8, 0, -8.5)),
        cam_yaw=(-70, 70), indoor=True)


def store(time="day"):
    v = room_shell(w=32, d=26, floor="m_tiles", wall="white", window="m_window")
    for i, x in enumerate((-10, -3, 4)):
        v.append(part((x, 2.8, -4), (2.2, 5.6, 14), "light_gray"))
        for yy in (1.2, 2.8, 4.4):
            for j in range(6):
                c = ("red", "yellow", "blue", "green", "orange", "pink")[(i + j) % 6]
                v.append(part((x + 1.25, yy + 0.4, -10 + j * 2.3), (0.4, 0.8, 1.6), c))
    v += [part((11, 2.0, 4), (4, 4, 8), "dark_gray"), part((11, 4.2, 4), (4.2, 0.3, 8.2), "light_gray")]
    v.append(bunting((-15, 9.6, -12.4), (15, 9.6, -12.4), sag=0.8, n=18))
    v.append(shop_sign(11, 8.0, -12.2, "OPEN", "red", w=4.0))
    return Set("store", cat(v), None, env_for(time, indoor=True), dict(
        center=(0, 0, 6), a=(-3, 0, 7), b=(3, 0, 7), register=(7.8, 0, 4), aisle=(0.5, 0, -2)), cam_yaw=(-70, 70), indoor=True)


# ------------------------------------------------------------------ exteriors
def street(time="day"):
    night = time == "night"
    v = [tiled(-60, -60, 60, 60, -0.01, "m_grass", step=12, th=0.3),
         tiled(-60, -4, 60, 4, 0.05, "m_road", step=8),
         tiled(-60, -9, 60, -4, 0.35, "m_sidewalk", step=5), tiled(-60, 4, 60, 9, 0.35, "m_sidewalk", step=5)]
    cols = ("m_brick", "cream", "sky", "peach", "mint", "lavender")
    for i, x in enumerate(range(-44, 45, 22)):
        v.append(house(x, -18, wall=cols[i % len(cols)], lit=night and i % 2 == 0, night=night))
        v.append(house(x + 11, 34, wall=cols[(i + 3) % len(cols)], yaw=np.pi, lit=night and i % 2 == 1, night=night))
        v.append(lamp(x + 6, -8.2, night))
        v.append(N.oak(x - 9, -11.0, 1.0, seed=i) if i % 2 else N.birch(x - 9, -11.0, 0.9, seed=i))
        v.append(N.bush(x + 5.5, -11.2, 0.9, seed=i + 10))
        v.append(N.bush(x - 4.5, -11.2, 0.8, seed=i + 20))
        v.append(N.flowers(x + 2.5, -10.6, 7, 1.0, seed=i + 30))
        v.append(N.fence(x - 7, x + 7, -10.0))
        v.append(N.bush(x + 5, 26.0, 0.9, seed=i + 40))
        v.append(N.oak(x + 20, 27.5, 0.9, seed=i + 50))
        v.append(N.flowers(x + 14, 25.5, 7, 1.0, seed=i + 60))
        v.append(N.planter(x - 6.5, 11.0, seed=i + 70))
        v.append(N.planter(x + 9.5, 11.0, seed=i + 80))
        v.append(N.flower_bed(x + 4, 13.5, 5.0, 2.2, seed=i + 90))
    signs = [("BAKERY", "maroon"), ("CAFE", "dark_green"), ("TOYS", "navy"), ("BOOKS", "dark_brown"), ("PIZZA", "red")]
    for i, x in enumerate(range(-44, 45, 22)):
        txt, bg = signs[i % len(signs)]
        v.append(shop_sign(x, 7.6, -11.6, txt, bg))
    for x in (-33, -11, 11, 33):
        v.append(bunting((x - 9, 10.6, -10.5), (x + 9, 10.6, 15.0), sag=1.4, seed=x))
    v.append(bunting((-30, 11.0, -10.5), (30, 11.0, -10.5), sag=0.8, n=34))
    v.append(car(14, -1.8, "red", np.pi / 2))
    v.append(car(-20, 2.0, "blue", -np.pi / 2))
    v.append(N.scatter((-70, -70, 70, -30), [], 28, seed=5, kinds=("oak", "pine", "birch", "bush"), min_gap=7))
    v.append(N.scatter((-70, 44, 70, 75), [], 24, seed=6, kinds=("oak", "pine", "birch", "bush"), min_gap=7))
    v.append(N.grass_tufts(-50, 10, 50, 22, 160, seed=9))
    v.append(N.hills(160, 14, seed=2))
    return Set("street", cat(v), None, env_for(time, fog=(80, 300)), dict(
        center=(0, 0.35, 6.5), a=(-2.5, 0.35, 6.5), b=(2.5, 0.35, 6.5), road=(0, 0.1, 0), house=(0, 0.35, -10.2),
        far=(-30, 0.35, 6.5), corner=(25, 0.35, 6.5)),
        paths=[((-45, 0.35, -6.5), (45, 0.35, -6.5)), ((45, 0.35, -6.0), (-45, 0.35, -6.0))])


def park(time="day"):
    autumn = time == "sunset"
    v = [tiled(-90, -90, 90, 90, -0.01, "m_grass", step=15, th=0.3)]
    v += [part((0, 1.4, -4), (7, 0.3, 2), "wood"), part((0, 2.4, -5), (7, 1.6, 0.3), "wood"),
          part((-3, 0.7, -4), (0.4, 1.4, 1.8), "dark_gray"), part((3, 0.7, -4), (0.4, 1.4, 1.8), "dark_gray"),
          tiled(-1.6, -60, 1.6, 60, 0.06, "sand", step=6, th=0.12), tiled(-60, -9.5, 60, -7.0, 0.06, "sand", step=6, th=0.12)]
    v.append(part((16, 0.06, 4), (12, 0.12, 9), "m_water"))
    for k in range(10):                                        # pond rim stones
        ang = k / 10 * 2 * np.pi
        v.append(N.rock(16 + np.cos(ang) * 7.0, 4 + np.sin(ang) * 5.4, 0.45, seed=k))
    v += [lamp(-5, -6, time == "night"), lamp(6, 9, time == "night")]
    v += [part((-9, 4, -8), (0.4, 8, 0.4), "white"), part((9, -0 + 4, -8), (0.4, 8, 0.4), "white"),
          bunting((-9, 7.8, -8), (9, 7.8, -8), sag=1.0), bunting((-9, 7.8, -8), (-5, 7.8, -6), sag=0.4, seed=3)]
    v.append(N.scatter((-70, -70, 70, 70), [(-4, -12, 4, 12), (-60, -11, 60, -6), (9, -2, 23, 10), (-8, -8, 8, 14)],
                       70, seed=11, kinds=("oak", "pine", "birch", "bush", "rock", "flowers"),
                       weights=(3, 2, 2, 3, 1, 3), min_gap=5.5, autumn=autumn))
    v.append(N.grass_tufts(-30, -30, 30, 30, 260, seed=3))
    v.append(N.flowers(-6, 3, 12, 1.8, seed=7))
    v.append(N.flowers(7, -2, 10, 1.6, seed=8))
    v += [N.flower_bed(-8, 9, 6.0, 2.6, seed=12), N.flower_bed(6.5, 13, 5.0, 2.2, seed=13),
          N.flower_bed(-13, -1, 2.4, 5.0, seed=14), N.flower_bed(26, 12, 5.0, 2.2, seed=15)]
    v.append(N.hills(170, 16, seed=4))
    return Set("park", cat(v), None, env_for(time, fog=(80, 320)), dict(
        center=(0, 0, 3), a=(-2.5, 0, 3), b=(2.5, 0, 3), bench=(0, 0, -3.3), bench_l=(-1.8, 0, -3.3),
        bench_r=(1.8, 0, -3.3), tree=(-14, 0, -9), pond=(16, 0, -1.5)),
        paths=[((-40, 0.06, -8.3), (40, 0.06, -8.3)), ((0, 0.06, -45), (0, 0.06, -12))])


def baseplate(time="day"):
    """The classic gray Roblox baseplate with a spawn pad: good for 'game' / meta stories."""
    v = [tiled(-80, -80, 80, 80, 0, "m_baseplate", step=8, th=0.6)]
    v += [part((0, 0.15, -6), (6, 0.3, 6), "light_gray"), part((0, 0.35, -6), (4, 0.2, 4), "blue", emissive=0.2)]
    for i, (x, z, c) in enumerate(((-18, -20, "red"), (16, -24, "yellow"), (26, 4, "green"), (-28, 6, "blue"))):
        v.append(part((x, 2, z), (4, 4, 4), c))
    return Set("baseplate", cat(v), None, env_for(time, fog=(90, 320)), dict(
        center=(0, 0, 2), a=(-2.5, 0, 2), b=(2.5, 0, 2), spawn=(0, 0.45, -6)))


def obby(time="day"):
    """Floating obstacle-course platforms over a void: falling = danger."""
    v = []
    plats = [((0, 0, 0), (10, 1, 10), "lime"), ((0, 1, -14), (5, 1, 5), "yellow"), ((-6, 2.5, -24), (4, 1, 4), "orange"),
             ((2, 4, -33), (4, 1, 4), "red"), ((8, 5.5, -42), (6, 1, 6), "hot_pink"), ((0, 7, -56), (10, 1, 10), "gold")]
    for c, s, col in plats:
        v.append(part((c[0], c[1] - 0.5, c[2]), s, col))
    v.append(part((-6, 3.6, -24), (4, 0.3, 4), "lava", emissive=0.9))
    v.append(part((0, 9.5, -59), (3, 5, 0.6), "white"))
    env = env_for(time, fog=(60, 240))
    env["sky"]["below"] = (0.35, 0.55, 0.95) if time == "day" else env["sky"]["below"]
    return Set("obby", cat(v), None, env, dict(
        center=(0, 0, 2), a=(-2, 0, 2), b=(2, 0, 2), start=(0, 0, 0), p1=(0, 1, -14), p2=(-6, 2.5, -24),
        p3=(2, 4, -33), p4=(8, 5.5, -42), finish=(0, 7, -56)))


def beach(time="day"):
    v = [tiled(-70, -60, 70, 6, 0, "sand", step=14, th=0.6)]
    v.append(part((0, -0.2, 40), (160, 0.4, 70), "m_water"))
    v += [part((-10, 3, -6), (0.5, 6, 0.5), "white"), part((-10, 6.2, -6), (6, 0.4, 6), "red"),
          part((-10, 0.1, -3), (3, 0.2, 6), "cyan")]
    v.append(N.scatter((-70, -60, 70, -9), [(-14, -10, -6, 0)], 22, seed=21, kinds=("palm", "bush", "rock"),
                       weights=(5, 2, 2), min_gap=8))
    v += [N.palm(14, -6, 1.1, seed=3), N.rock(20, 3, 1.2, seed=4), N.rock(-24, 2, 0.9, seed=5)]
    for k, (ux, uz, uc, tc) in enumerate(((-22, -8, "yellow", "pink"), (24, -10, "cyan", "orange"), (34, -4, "pink", "lime"))):
        v += [part((ux, 2.4, uz), (0.25, 4.8, 0.25), "white"), rbox((5.4, 1.1, 5.4), uc, 0.55, matrix=translate(ux, 5.0, uz), n=4),
              part((ux + 2.2, 0.1, uz + 1), (2.6, 0.2, 5), tc)]
    v.append(N.flower_bed(-4, -14, 6.0, 2.0, seed=16))
    v.append(N.hills(170, 10, seed=6, cols=("leaf_a", "hill")))
    return Set("beach", cat(v), None, env_for(time, fog=(90, 320)), dict(
        center=(0, 0, 0), a=(-2.5, 0, 0), b=(2.5, 0, 0), towel=(-10, 0.2, -3), water=(0, 0, 8)),
        paths=[((-50, 0, -14), (50, 0, -14))])


def snow_town(time="day"):
    night = time == "night"
    v = [tiled(-60, -60, 60, 60, 0, "m_snow", step=12, th=0.6)]
    for i, x in enumerate(range(-36, 37, 18)):
        v.append(house(x, -18, wall=("m_brick", "cream", "sky", "peach", "mint")[i % 5], lit=night or i % 2 == 0, night=night))
        v.append(part((x, 10.3, -18), (15, 0.6, 13), "snow"))
        v.append(N.pine(x + 9, -7, 1.0, seed=i, snow=True))
    v += [ball((6, 1.4, 0), 1.6, "snow"), ball((6, 3.6, 0), 1.1, "snow"), ball((6, 5.2, 0), 0.8, "snow"),
          part((6, 5.2, 0.85), (0.2, 0.2, 0.6), "orange")]
    for x in (-27, -9, 9, 27):
        v.append(bunting((x - 8, 8.0, -11.5), (x + 8, 8.0, -11.5), sag=1.0, seed=x))
    v.append(N.scatter((-70, -70, 70, 70), [(-45, -26, 45, 12)], 40, seed=31, kinds=("pine", "rock"),
                       weights=(6, 1), min_gap=7, snow=True))
    v.append(N.hills(160, 14, seed=7, snow=True))
    return Set("snow_town", cat(v), None, env_for(time, fog=(70, 280)), dict(
        center=(0, 0, 4), a=(-2.5, 0, 4), b=(2.5, 0, 4), snowman=(3.4, 0, 0.6), house=(0, 0, -10.2)),
        paths=[((-45, 0, -9.5), (45, 0, -9.5))])


def spooky_forest(time="night"):
    v = [tiled(-70, -70, 70, 70, 0, "dark_green", step=14, th=0.6)]
    r = np.random.default_rng(7)
    for _ in range(46):
        x, z = r.uniform(-60, 60, 2)
        if abs(x) < 7 and -10 < z < 14:
            continue
        v.append(N.dead_tree(x, z, r.uniform(0.8, 1.3), seed=int(r.integers(0, 1 << 30))) if r.random() < 0.6
                 else N.pine(x, z, r.uniform(0.9, 1.4), seed=int(r.integers(0, 1 << 30))))
    v.append(N.scatter((-30, -30, 30, 30), [(-7, -16, 7, 14)], 14, seed=41, kinds=("rock", "bush"), min_gap=5))
    v += [part((0, 0.6, -14), (8, 1.2, 4), "dark_gray"), part((0, 3, -15.5), (2.4, 4.8, 1), "gray")]
    env = env_for("night" if time != "sunset" else "sunset", fog=(14, 70))
    env["fog"]["color"] = (0.05, 0.06, 0.1)
    return Set("spooky_forest", cat(v), None, env, dict(
        center=(0, 0, 3), a=(-2.5, 0, 3), b=(2.5, 0, 3), grave=(0, 0, -11), deep=(0, 0, -30)))


def rooftop(time="sunset"):
    v = [tiled(-14, -14, 14, 14, 0, "concrete", step=7, th=1.0), part((0, -30, 0), (28, 59, 28), "m_brick")]
    for s in (-1, 1):
        v.append(part((s * 14, 0.8, 0), (0.6, 1.6, 28), "dark_gray"))
        v.append(part((0, 0.8, s * 14), (28, 1.6, 0.6), "dark_gray"))
    r = np.random.default_rng(3)
    for i in range(26):
        ang = i / 26 * 2 * np.pi
        d = r.uniform(45, 85)
        hgt = r.uniform(25, 70)
        v.append(part((np.cos(ang) * d, hgt / 2 - 30, np.sin(ang) * d), (12, hgt, 12),
                      "m_window_lit" if time == "night" else ("navy", "gray", "dark_gray", "light_gray")[i % 4]))
    v.append(part((-8, 2.5, -8), (4, 5, 4), "gray"))
    return Set("rooftop", cat(v), None, env_for(time, fog=(60, 240)), dict(
        center=(0, 0, 2), a=(-2.5, 0, 2), b=(2.5, 0, 2), edge=(0, 0, 12.5)))


def studio(time="day", color="white"):
    """Seamless empty space: flashbacks, dream scenes, 'the void', title moments."""
    v = [part((0, -0.3, 0), (300, 0.6, 300), color)]
    env = env_for("day", indoor=True, fog=(30, 140))
    c = {"white": (0.96, 0.96, 0.98), "black": (0.04, 0.04, 0.06), "pink": (1.0, 0.75, 0.86),
         "sky": (0.7, 0.85, 1.0), "lavender": (0.82, 0.76, 0.96)}.get(color, (0.95, 0.95, 0.95))
    env["sky"].update(zenith=c, horizon=c, below=c, sun_vis=0.0, clouds=0.0, stars=0.0)
    env["fog"]["color"] = c
    if color == "black":
        env["light"].update(ambient=(0.5, 0.5, 0.62), sun=(0.9, 0.9, 1.0))
    return Set("studio", cat(v), None, env, dict(center=(0, 0, 0), a=(-2.5, 0, 0), b=(2.5, 0, 0)))


def newsroom(time="day"):
    """TV news studio: big glowing screen wall, anchor desk, studio lights, colourful backdrop panels."""
    v = room_shell(w=30, d=26, floor="m_tiles", wall="navy", window="m_window", door=False)
    v += [part((0, 6.0, -12.6), (16, 8, 0.4), "m_tv", emissive=0.55),               # screen wall
          part((0, 1.6, -12.4), (17, 0.5, 0.6), "dark_gray"), part((0, 10.3, -12.4), (17, 0.5, 0.6), "dark_gray"),
          *[part((sx * 11.5, 6.0, -12.6), (5, 9, 0.3), c, emissive=0.15) for sx, c in ((-1, "red"), (1, "royal_blue"))],
          part((0, 1.5, -6.5), (10, 3.0, 2.2), "royal_blue"), part((0, 3.1, -6.5), (10.4, 0.3, 2.6), "white"),
          part((0, 1.5, -5.35), (10, 0.6, 0.1), "red", emissive=0.25)]
    for sx in (-1, 1):                                                             # studio lights on stands
        v += [part((sx * 12, 2.6, 4), (0.25, 5.2, 0.25), "dark_gray"),
              part((sx * 12, 5.6, 4), (1.6, 1.2, 1.2), "dark_gray"), part((sx * 12, 5.6, 3.35), (1.3, 0.9, 0.1), "white", emissive=0.9)]
    v.append(bunting((-14, 10.4, -12.2), (14, 10.4, -12.2), sag=0.7, n=18))
    return Set("newsroom", cat(v), None, env_for("day", indoor=True), dict(
        center=(0, 0, 5), a=(-3, 0, 5.5), b=(3, 0, 5.5), anchor=(0, 0, -8.3), anchor_l=(-3, 0, -8.3),
        screen=(0, 0, -10), side=(-8, 0, 1)), cam_yaw=(-70, 70), indoor=True)


SETS = {"bedroom": bedroom, "kitchen": kitchen, "living_room": living_room, "classroom": classroom,
        "hallway": hallway, "hospital": hospital, "store": store, "street": street, "park": park,
        "baseplate": baseplate, "obby": obby, "beach": beach, "snow_town": snow_town,
        "spooky_forest": spooky_forest, "rooftop": rooftop, "studio": studio,
        "newsroom": newsroom}


def build(name, time="day", **kw):
    from . import core
    core.SOLIDS.clear()
    kw2 = {k: v for k, v in kw.items() if k not in ('clouds', 'skirt')}
    st = SETS[name](time, **kw2) if name != "spooky_forest" else SETS[name](time)
    st.solids = list(core.SOLIDS) if not st.indoor else []      # (lo, hi, kind)
    core.SOLIDS.clear()
    st.furniture = list(FURNITURE.get(name, []))
    sky = st.env["sky"]
    skirt = getattr(st, "skirt", SKIRT.get(name))
    if not st.indoor and skirt and kw.get("skirt", True):
        # the land goes on to the horizon: a huge ground under the set plus woods, so wide/aerial shots never
        # show the edge of the world
        from . import nature as _N
        extra = [tiled(-700, -700, 700, 700, -0.32, skirt, step=25 if skirt == "m_water" else 50, th=0.3)]
        if skirt in ("m_grass", "grass", "m_snow", "snow", "leaf_a", "leaf_b", "hill") and getattr(st, "woods", True):
            extra.append(_N.forest_ring(seed=sum(map(ord, name)), snow=skirt == "m_snow"))
        st.verts = cat([st.verts] + extra)
    if (not st.indoor and kw.get("clouds", getattr(st, "cumulus", True)) and sky.get("sun_vis", 1) >= 0.5
            and st.env["fog"]["end"] > 150):
        sky["clouds"] = 0.0                   # the procedural sky streaks look blocky next to real clouds
        from .nature import cloud_bank        # big puffy clouds on every day/sunset outdoor set
        cb = cloud_bank(seed=sum(map(ord, name)), col=getattr(st, "cloud_col", "white"))
        st.verts = cat([st.verts, cb]) if st.verts is not None else cb
    if not st.indoor:                 # houses and tree trunks count as obstacles for feet too
        for lo, hi, kind in st.solids:
            if kind == "house":
                st.furniture.append((float(lo[0]), float(lo[2]), float(hi[0]), float(hi[2])))
            else:                     # trees/rocks: trunk only
                cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
                st.furniture.append((float(cx - 0.8), float(cz - 0.8), float(cx + 0.8), float(cz + 0.8)))
    return st


SKIRT = {"street": "m_grass", "park": "m_grass", "beach": "m_water", "snow_town": "m_snow", "rooftop": "m_grass",
         "spooky_forest": "m_grass"}

FURNITURE = {'bedroom': [(-11.5, -11, -4.5, -1), (7, -10.6, 12, -8.6), (-3, -11.2, 1, -9.8)], 'kitchen': [(-11, -10.8, 3, -8.2), (5.5, -10.9, 9.5, -8.3), (-4, -1, 4, 4), (-7.1, 0.4, -4.9, 2.6), (4.9, 0.4, 7.1, 2.6)], 'living_room': [(-7, -9.1, 7, -5), (-3, -3, 3, 0), (9.1, -5, 10.6, 1), (-11.4, -9.4, -9.6, -7.6)], 'classroom': [(-3, -10.5, 3, -7.5), (-10.7, -4.2, -7.3, -0.2999999999999998), (-4.7, -4.2, -1.3, -0.2999999999999998), (1.3, -4.2, 4.7, -0.2999999999999998), (7.3, -4.2, 10.7, -0.2999999999999998), (-10.7, 0.8, -7.3, 4.7), (-4.7, 0.8, -1.3, 4.7), (1.3, 0.8, 4.7, 4.7), (7.3, 0.8, 10.7, 4.7), (-10.7, 5.8, -7.3, 9.7), (-4.7, 5.8, -1.3, 9.7), (1.3, 5.8, 4.7, 9.7), (7.3, 5.8, 10.7, 9.7)], 'hospital': [(-8.5, -10, -3.5, 0), (-0.3, -10.3, 2.3, -9.3)], 'store': [(-11.1, -11, -8.3, 3), (-4.1, -11, -1.3, 3), (2.9, -11, 5.7, 3), (9, 0, 13, 8)], 'street': [(10, -3.9, 18, 0.3), (-24, -0.1, -16, 4.1)], 'park': [(-3.6, -5.3, 3.6, -3.0), (10, -0.5, 22, 8.5)], 'beach': [(-11.6, -6, -8.4, 0)]}

FURNITURE.update({
    "newsroom": [(-5.2, -7.8, 5.2, -5.2), (-14, -13, 14, -12.2), (-12.4, 3.4, -11.6, 4.6), (11.6, 3.4, 12.4, 4.6)],
    "snow_town": [(4.2, -1.8, 7.8, 1.8)],                                     # snowman
    "baseplate": [(-20.5, -22.5, -15.5, -17.5), (13.5, -26.5, 18.5, -21.5), (23.5, 1.5, 28.5, 6.5),
                  (-30.5, 3.5, -25.5, 8.5)],                                  # coloured blocks
})


# Alien worlds (rbxengine/worlds.py): places that look nothing like Earth.
from . import worlds as _worlds  # noqa: E402
SETS.update(_worlds.SETS)
FURNITURE.update(_worlds.FURNITURE)
