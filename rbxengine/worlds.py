"""Alien worlds: places that look nothing like Earth, for 'In this world...' story Shorts.

Every world has its own sky colours, a giant planet / moons / suns hanging in the sky, ground that is not
grass, and landmark scenery (crystals, giant mushrooms, floating islands, lava rivers, candy trees, ice
spikes + aurora, an alien neon city, a twin-sun desert, a coral reef). Each one keeps a clear plaza in the
middle for staging with the usual marks: center, a, b (+ a few world-specific marks), and background-walker
paths, so shots work exactly like the Earth sets: dict(set="crystal_planet", time="day", ...).

Times: "day", "sunset", "night" — each world tints its own palette for them (they never become Earth-blue).
"""
import numpy as np

from .core import part, ball, cat, box, rbox, translate, rot_y, rot_x, rot_z, add_solid
from .sets import Set, tiled, bunting


# ------------------------------------------------------------------ sky + light
def alien_env(time, zenith, horizon, below, sun=(1.0, 0.95, 0.9), ambient=(0.8, 0.78, 0.86), fog=None,
              fog_range=(150.0, 900.0), stars=0.25, clouds=0.0, cloud_lit=(1, 1, 1), cloud_dark=(0.8, 0.8, 0.9),
              sun_dir=(0.45, 0.75, 0.35), sun_vis=0.0, exposure=1.05):
    z, h, b = np.array(zenith), np.array(horizon), np.array(below)
    sun, amb = np.array(sun), np.array(ambient)
    if time == "sunset":
        warm = np.array((1.0, 0.45, 0.35))
        h = h * 0.55 + warm * 0.45
        z = z * 0.7
        sun = sun * 0.6 + np.array((1.0, 0.6, 0.45)) * 0.4
        amb = amb * 0.85
        stars = max(stars, 0.3)
        sun_dir = (0.8, 0.22, 0.4)
    elif time == "night":
        z, h, b = z * 0.22, h * 0.32, b * 0.3
        sun = sun * 0.55 + np.array((0.4, 0.45, 0.9)) * 0.2
        amb = amb * 0.62
        stars = 1.0
        exposure = exposure * 1.2
    fog_col = np.array(fog) if fog is not None else h * 0.85 + z * 0.15
    if time == "night":
        fog_col = fog_col * 0.35 if fog is not None else fog_col
    sky = dict(zenith=tuple(z), horizon=tuple(h), below=tuple(b), sun_dir=sun_dir, sun_vis=sun_vis, moon_vis=0.0,
               stars=stars, clouds=clouds, cloud_lit=cloud_lit, cloud_dark=cloud_dark, sun_size=0.05)
    light = dict(dir=sun_dir, sun=tuple(sun), ambient=tuple(amb), exposure=exposure, sun_power=0.5)
    return dict(sky=sky, light=light, fog=dict(color=tuple(fog_col), start=fog_range[0], end=fog_range[1]))


def planet(center, r, col, ring=None, glow=0.55, tilt=0.35, spin=0.4, bands=None):
    """A giant planet in the sky (optionally with a ring and coloured bands)."""
    cx, cy, cz = center
    out = [ball(center, r, col, emissive=glow)]
    for i, bc in enumerate(bands or []):                  # flat stripes slightly outside the surface
        yy = cy + r * (0.45 - i * 0.35)
        w = 2 * np.sqrt(max(r * r - (yy - cy) ** 2, 1.0)) * 1.0
        out.append(rbox((w, r * 0.16, w), bc, r * 0.07, matrix=translate(cx, yy * 0.9 + cy * 0.1, cz), emissive=glow, n=4))
    if ring:
        n = 64
        R = r * 1.75
        for i in range(n):
            a = i / n * 2 * np.pi
            m = translate(cx, cy, cz) @ rot_y(spin) @ rot_x(tilt) @ rot_y(a) @ translate(R, 0, 0)
            out.append(box((r * 0.55, r * 0.03, 2 * np.pi * R / n * 1.15), ring, matrix=m, emissive=glow * 0.9))
    return cat(out)


def sky_ball(center, r, col, glow=0.9):
    return ball(center, r, col, emissive=glow)


def at_sky(az_deg, elev_deg, dist):
    a, e = np.radians(az_deg), np.radians(elev_deg)
    return (np.sin(a) * np.cos(e) * dist, np.sin(e) * dist, -np.cos(a) * np.cos(e) * dist)


# ------------------------------------------------------------------ scenery pieces
def crystal(x, z, h=6.0, w=1.4, col="crystal_cyan", tilt=0.0, yaw=0.0, y=0.0, glow=0.55, solid=True):
    if solid:
        add_solid((x - w, y, z - w), (x + w, y + h, z + w), "tree")
    m = translate(x, y, z) @ rot_y(yaw) @ rot_z(tilt)
    body = rbox((w, h, w), col, w * 0.35, matrix=m @ translate(0, h / 2, 0), emissive=glow, n=3)
    tip = box((w * 0.72, w * 0.72, w * 0.72), col, matrix=m @ translate(0, h, 0) @ rot_x(np.pi / 4) @ rot_z(np.pi / 4),
              emissive=glow + 0.15)
    return cat([body, tip])


def crystal_cluster(x, z, s=1.0, seed=0, cols=("crystal_cyan", "crystal_pink", "crystal_mint")):
    rg = np.random.default_rng(seed)
    out = []
    for i in range(int(rg.integers(3, 6))):
        h = rg.uniform(3, 9) * s
        out.append(crystal(x + rg.uniform(-1.6, 1.6) * s, z + rg.uniform(-1.6, 1.6) * s, h, rg.uniform(0.9, 1.6) * s,
                           cols[int(rg.integers(0, len(cols)))], tilt=rg.uniform(-0.35, 0.35), yaw=rg.uniform(0, 3),
                           solid=(i == 0)))
    return cat(out)


def mushroom(x, z, h=8.0, r=4.0, cap="shroom_pink", stem="shroom_stem", spots="candy_lemon", seed=0, glow=0.25):
    rg = np.random.default_rng(seed)
    add_solid((x - r * 0.3, 0, z - r * 0.3), (x + r * 0.3, h, z + r * 0.3), "tree")
    out = [rbox((r * 0.45, h, r * 0.45), stem, r * 0.2, matrix=translate(x, h / 2, z), n=4),
           rbox((r * 2.2, r * 0.9, r * 2.2), cap, r * 0.6, matrix=translate(x, h + r * 0.2, z), emissive=glow, n=6),
           rbox((r * 1.6, r * 0.25, r * 1.6), stem, r * 0.1, matrix=translate(x, h - r * 0.25, z), emissive=0.2, n=3)]
    for _ in range(7):
        a = rg.uniform(0, 2 * np.pi)
        d = rg.uniform(0.2, 0.85) * r
        out.append(ball((x + np.cos(a) * d, h + r * 0.62 - (d / r) * r * 0.25, z + np.sin(a) * d), r * 0.14, spots,
                        emissive=0.9))
    return cat(out)


def alien_tree(x, z, s=1.0, seed=0, trunk="shroom_stem", leaves=("crystal_pink", "candy_sky", "crystal_mint"), glow=0.3,
               solid=True):
    """Curly stalk with stacked glowing puff-balls (not an Earth tree)."""
    rg = np.random.default_rng(seed)
    h = rg.uniform(5, 8) * s
    if solid:
        add_solid((x - 0.6 * s, 0, z - 0.6 * s), (x + 0.6 * s, h, z + 0.6 * s), "tree")
    out = []
    px, pz = x, z
    for k in range(5):                                      # wiggly stalk
        nx, nz = x + np.sin(k * 1.3 + seed) * 0.5 * s, z + np.cos(k * 1.1 + seed) * 0.5 * s
        out.append(rbox((0.7 * s, h / 5 + 0.4, 0.7 * s), trunk, 0.3 * s,
                        matrix=translate((px + nx) / 2, h / 5 * (k + 0.5), (pz + nz) / 2), n=3))
        px, pz = nx, nz
    for k in range(3):
        rr = (1.9 - k * 0.45) * s
        out.append(ball((px + rg.uniform(-0.4, 0.4), h + k * 1.7 * s, pz + rg.uniform(-0.4, 0.4)), rr,
                        leaves[(k + seed) % len(leaves)], emissive=glow))
    return cat(out)


def glow_dots(rect, n, y_range, cols, seed=0, r=(0.12, 0.3), glow=1.0):
    """Floating glowing spores / embers / sparkles."""
    rg = np.random.default_rng(seed)
    x0, z0, x1, z1 = rect
    return cat([ball((rg.uniform(x0, x1), rg.uniform(*y_range), rg.uniform(z0, z1)), rg.uniform(*r),
                     cols[int(rg.integers(0, len(cols)))], emissive=glow) for _ in range(n)])


def blob_hills(radius, count, cols, seed=0, hmul=1.0, glow=0.0):
    rg = np.random.default_rng(seed)
    out = []
    for i in range(count):
        a = i / count * 2 * np.pi + rg.uniform(-0.15, 0.15)
        d = radius * rg.uniform(0.9, 1.15)
        w = rg.uniform(50, 90)
        h = rg.uniform(14, 34) * hmul
        out.append(rbox((w, h * 2, w * 0.8), cols[i % len(cols)], min(w, h) * 0.9,
                        matrix=translate(np.cos(a) * d, -h * 0.35, np.sin(a) * d) @ rot_y(a), emissive=glow, n=5))
    return cat(out)


def spire(x, z, h, w, col, band="neon_violet", y=0.0, glow=0.8, house=True):
    if house:
        add_solid((x - w / 2 - 0.5, y, z - w / 2 - 0.5), (x + w / 2 + 0.5, y + h, z + w / 2 + 0.5), "house")
    out = [rbox((w, h, w), col, w * 0.3, matrix=translate(x, y + h / 2, z), n=3),
           rbox((w * 0.55, h * 0.25, w * 0.55), col, w * 0.2, matrix=translate(x, y + h * 1.1, z), n=3),
           ball((x, y + h * 1.25 + 0.6, z), w * 0.3, band, emissive=1.0)]
    for k in range(1, 5):
        out.append(rbox((w * 1.06, 0.35, w * 1.06), band, 0.15, matrix=translate(x, y + h * k / 5, z), emissive=glow, n=2))
    return cat(out)


def dome(x, z, r, col="chrome", glass="dome_glass_c", ring="neon_violet"):
    add_solid((x - r, 0, z - r), (x + r, r, z + r), "house")
    return cat([ball((x, 0, z), r, col),
                rbox((r * 2.08, 0.5, r * 2.08), ring, r * 0.9, matrix=translate(x, r * 0.35, z), emissive=1.0, n=6),
                part((x, r * 0.25, z + r * 0.93), (r * 0.5, r * 0.55, 0.3), "crystal_cyan", emissive=0.6)])


def hover_car(x, y, z, col="neon_orange", yaw=0.0):
    m = translate(x, y, z) @ rot_y(yaw)
    return cat([rbox((3.6, 1.4, 7.0), col, 0.65, matrix=m, n=4),
                rbox((3.0, 1.2, 3.4), "crystal_cyan", 0.55, matrix=m @ translate(0, 1.0, -0.4), emissive=0.4, n=4),
                rbox((3.0, 0.25, 6.0), "crystal_cyan", 0.12, matrix=m @ translate(0, -0.8, 0), emissive=1.0, n=2)])


def lollipop(x, z, h=7.0, r=2.2, cols=("hot_pink", "candy_lemon", "candy_sky"), yaw=0.0):
    add_solid((x - 0.4, 0, z - 0.4), (x + 0.4, h, z + 0.4), "tree")
    m = translate(x, h, z) @ rot_y(yaw)
    out = [part((x, h / 2, z), (0.45, h, 0.45), "white")]
    for i, c in enumerate(cols):
        rr = r * (1 - i * 0.3)
        out.append(rbox((rr * 2, rr * 2, 0.6 + i * 0.12), c, rr * 0.95, matrix=m, n=5, emissive=0.12))
    return cat(out)


def arc_band(center, R, thick, cols, a0=0.15, a1=np.pi - 0.15, n=40, yaw=0.0, glow=0.7, alpha=1.0):
    """Rainbow / aurora style arc of coloured bands standing in a vertical plane."""
    cx, cy, cz = center
    out = []
    for bi, c in enumerate(cols):
        rr = R - bi * thick
        for i in range(n):
            a = a0 + (a1 - a0) * (i + 0.5) / n
            seg = (a1 - a0) / n * rr * 1.12
            m = translate(cx, cy, cz) @ rot_y(yaw) @ translate(np.cos(a) * rr, np.sin(a) * rr, 0) @ rot_z(a)
            out.append(box((thick, seg, 0.6), c, matrix=m, emissive=glow, alpha=alpha))
    return cat(out)


def aurora(z, y, width, cols=("aurora_green", "aurora_violet"), seed=0, alpha=0.55):
    rg = np.random.default_rng(seed)
    out = []
    for k, c in enumerate(cols):
        n = 40
        for i in range(n):
            x = -width / 2 + width * (i + 0.5) / n
            zz = z + np.sin(i * 0.35 + k * 1.7 + seed) * 18 + k * 10
            hh = rg.uniform(16, 30)
            out.append(box((width / n * 1.2, hh, 0.8), c, matrix=translate(x, y + np.sin(i * 0.5 + k) * 6 + hh / 2, zz),
                           emissive=1.0, alpha=alpha))
    return cat(out)


def kelp(x, z, h=12.0, seed=0):
    rg = np.random.default_rng(seed)
    add_solid((x - 0.5, 0, z - 0.5), (x + 0.5, h, z + 0.5), "tree")
    out = []
    n = 8
    for k in range(n):
        out.append(rbox((0.9, h / n + 0.3, 0.35), "kelp", 0.15,
                        matrix=translate(x + np.sin(k * 0.8 + seed) * 0.6, h / n * (k + 0.5), z) @ rot_z(np.sin(k + seed) * 0.25), n=2))
        if k % 2:
            out.append(rbox((1.6, 0.5, 0.3), "moss_teal", 0.2,
                            matrix=translate(x + np.sin(k * 0.8 + seed) * 0.6 + 0.8, h / n * (k + 0.5), z) @ rot_z(0.6), n=2))
    return cat(out)


def coral(x, z, s=1.0, seed=0, cols=("coral_red", "coral_yellow", "crystal_pink", "neon_violet", "shroom_orange")):
    rg = np.random.default_rng(seed)
    col = cols[int(rg.integers(0, len(cols)))]
    add_solid((x - 1.0 * s, 0, z - 1.0 * s), (x + 1.0 * s, 3 * s, z + 1.0 * s), "tree")
    out = [ball((x, 0.6 * s, z), 1.2 * s, col)]
    for _ in range(int(rg.integers(4, 7))):
        a = rg.uniform(0, 2 * np.pi)
        tl = rg.uniform(-0.6, 0.6)
        h = rg.uniform(2.0, 4.0) * s
        m = translate(x + np.cos(a) * 0.6 * s, 0.6 * s, z + np.sin(a) * 0.6 * s) @ rot_y(a) @ rot_z(tl)
        out.append(rbox((0.55 * s, h, 0.55 * s), col, 0.25 * s, matrix=m @ translate(0, h / 2, 0), emissive=0.2, n=3))
        out.append(ball(tuple((m @ np.array([0, h, 0, 1.0]))[:3]), 0.42 * s, col, emissive=0.35))
    return cat(out)


def rock_pillar(x, z, h, w, col="rust_rock", band="rust_sand", seed=0):
    rg = np.random.default_rng(seed)
    add_solid((x - w / 2, 0, z - w / 2), (x + w / 2, h, z + w / 2), "house")
    out = []
    y = 0.0
    k = 0
    while y < h:
        sh = rg.uniform(3, 6)
        ww = w * rg.uniform(0.8, 1.05)
        out.append(rbox((ww, sh, ww * rg.uniform(0.85, 1.1)), col if k % 2 == 0 else band, ww * 0.15,
                        matrix=translate(x + rg.uniform(-0.4, 0.4), y + sh / 2, z), n=3))
        y += sh
        k += 1
    out.append(rbox((w * 1.25, 1.2, w * 1.25), band, 0.5, matrix=translate(x, y + 0.6, z), n=3))
    return cat(out)


def scatter(rect, avoid, count, fn, seed=0, min_gap=6.0):
    rg = np.random.default_rng(seed)
    pts, out, tries = [], [], 0
    x0, z0, x1, z1 = rect
    while len(pts) < count and tries < count * 40:
        tries += 1
        x, z = rg.uniform(x0, x1), rg.uniform(z0, z1)
        if any(a[0] <= x <= a[2] and a[1] <= z <= a[3] for a in avoid):
            continue
        if any((x - px) ** 2 + (z - pz) ** 2 < min_gap ** 2 for px, pz in pts):
            continue
        pts.append((x, z))
        out.append(fn(x, z, int(rg.integers(0, 1 << 30))))
    return cat(out)


PLAZA = [(-12, -12, 12, 16)]          # keep the staging area clear
MARKS = dict(center=(0, 0, 3), a=(-2.5, 0, 3), b=(2.5, 0, 3), left=(-7, 0, 1), right=(7, 0, 1),
             back=(0, 0, -6), far=(0, 0, -20))
PATHS = [((-40, 0, -9), (40, 0, -9)), ((40, 0, -8.4), (-40, 0, -8.4))]


def _marks(**extra):
    m = dict(MARKS)
    m.update(extra)
    return m


# ------------------------------------------------------------------ the worlds
def crystal_planet(time="day"):
    """Violet ground, glowing crystal forests, a ringed planet + a little moon."""
    v = [tiled(-90, -90, 90, 90, 0, "alien_violet", step=15, th=0.6),
         tiled(-10, -10, 10, 14, 0.04, "alien_lilac", step=5, th=0.1)]
    v.append(scatter((-80, -80, 80, 80), PLAZA, 46, lambda x, z, s: crystal_cluster(x, z, np.random.default_rng(s).uniform(0.8, 1.7), s),
                     seed=1, min_gap=8))
    for k, (x, z) in enumerate(((-11, -6), (11, -7), (-13, 12), (13, 13))):
        v.append(crystal(x, z, 9 + k, 1.8, ("crystal_pink", "crystal_cyan", "crystal_mint", "crystal_cyan")[k], tilt=0.15 * (-1) ** k))
    trans = [part((16, 0.08, -2), (10, 0.1, 8), "crystal_cyan", alpha=0.75, emissive=0.7)]       # glowing pool
    v.append(glow_dots((-40, -40, 40, 40), 70, (1.5, 14), ("crystal_cyan", "crystal_pink", "white"), seed=2))
    v.append(blob_hills(190, 14, ("alien_lilac", "neon_violet"), seed=3, hmul=1.3))
    v.append(planet(at_sky(-20, 24, 380), 70, "planet_a", ring="planet_ring", bands=("shroom_orange", "coral_yellow"), tilt=0.45))
    v.append(sky_ball(at_sky(35, 38, 400), 14, "planet_b"))
    env = alien_env(time, (0.22, 0.08, 0.48), (0.95, 0.5, 0.82), (0.5, 0.3, 0.6), sun=(1.0, 0.88, 0.98),
                    ambient=(0.7, 0.62, 0.84), stars=0.45, exposure=0.98, fog=(0.62, 0.38, 0.78))
    return Set("crystal_planet", cat(v), cat(trans), env, _marks(pool=(10.5, 0, -2), crystal=(-9, 0, -4)), paths=PATHS)


def mushroom_planet(time="night"):
    """Teal moss, giant glowing mushrooms, floating spores, two moons in a green sky."""
    v = [tiled(-90, -90, 90, 90, 0, "moss_teal", step=15, th=0.6)]
    caps = (("shroom_pink", "candy_lemon"), ("shroom_orange", "white"), ("neon_violet", "crystal_mint"),
            ("crystal_cyan", "shroom_pink"))
    for k, (x, z, h, r) in enumerate(((-12, -8, 10, 4.5), (12, -10, 13, 5.5), (-15, 10, 7, 3.2), (15, 12, 8, 3.6))):
        c, s = caps[k % 4]
        v.append(mushroom(x, z, h, r, c, spots=s, seed=k))
    v.append(scatter((-85, -85, 85, 85), PLAZA + [(-20, -16, 20, 18)], 40,
                     lambda x, z, s: mushroom(x, z, *np.random.default_rng(s).uniform((5, 2.5), (16, 6.5)),
                                              *caps[s % 4], seed=s), seed=4, min_gap=11))
    v.append(scatter((-50, -50, 50, 50), PLAZA, 60, lambda x, z, s: mushroom(x, z, 1.2, 0.7, caps[s % 4][0], spots="white",
                                                                             seed=s, glow=0.5), seed=5, min_gap=4))
    v.append(glow_dots((-45, -45, 45, 45), 110, (1.0, 18), ("crystal_mint", "candy_lemon", "crystal_cyan"), seed=6))
    v.append(blob_hills(190, 14, ("moss_blue", "kelp"), seed=7))
    v.append(sky_ball(at_sky(-25, 30, 390), 36, "candy_pink", glow=0.8))
    v.append(sky_ball(at_sky(22, 46, 400), 20, "candy_lemon", glow=0.9))
    env = alien_env(time, (0.04, 0.32, 0.34), (0.45, 0.95, 0.78), (0.2, 0.45, 0.4), sun=(0.85, 1.0, 0.92),
                    ambient=(0.72, 0.86, 0.84), stars=0.5)
    return Set("mushroom_planet", cat(v), None, env, _marks(shroom=(-8, 0, -4), big_shroom=(8, 0, -5)), paths=PATHS)


def sky_islands(time="day"):
    """Floating islands over a pink cloud sea, waterfalls falling into nothing, a pale giant planet."""
    v, trans = [], []
    top = [tiled(-22, -22, 22, 24, 0, "candy_mint", step=11, th=0.6)]
    v += top
    for i, (w, y) in enumerate(((40, -4.4), (30, -10), (20, -17), (10, -24))):        # rock underside
        v.append(rbox((w + 4, 7, w + 6), ("rust_rock", "rock_dark")[i % 2], 2.5, matrix=translate(0, y, 1), n=4))
    v.append(scatter((-21, -21, 21, 23), PLAZA, 12, lambda x, z, s: alien_tree(x, z, 1.0, s), seed=8, min_gap=7))
    for x in (-21.5, 21.5):                                                            # waterfalls off the edges
        trans.append(part((x, -40, -8), (1.0, 80, 6), "crystal_cyan", alpha=0.6, emissive=0.5))
    rg = np.random.default_rng(9)
    for k in range(14):                                                                # other islands
        a = k / 14 * 2 * np.pi + rg.uniform(-0.2, 0.2)
        d = rg.uniform(55, 150)
        x, z, y = np.cos(a) * d, np.sin(a) * d, rg.uniform(-25, 30)
        w = rg.uniform(10, 26)
        v += [tiled(x - w / 2, z - w / 2, x + w / 2, z + w / 2, y, "candy_mint", step=w / 2, th=0.6),
              rbox((w * 0.8, w * 0.7, w * 0.8), "rust_rock", w * 0.2, matrix=translate(x, y - w * 0.4, z), n=4),
              translate_mesh(alien_tree(0, 0, 1.2, seed=k + 40, solid=False), x, y, z) if w > 14
              else ball((x, y + 1.5, z), 1.6, "crystal_pink", emissive=0.4)]
    for i in range(6):                                                                 # stepping stones / bridge
        v.append(rbox((3.2, 0.8, 3.2), "rust_sand", 0.4, matrix=translate(-26 - i * 4.5, -0.4 - i * 0.9, -4 + i), n=3))
    v.append(planet(at_sky(10, 30, 420), 85, "candy_sky", glow=0.5, bands=("white",)))
    v.append(sky_ball(at_sky(-40, 18, 400), 12, "candy_lemon", glow=1.0))
    env = alien_env(time, (0.32, 0.5, 1.0), (1.0, 0.78, 0.92), (0.98, 0.72, 0.88), sun=(0.9, 0.86, 0.86),
                    ambient=(0.62, 0.6, 0.72), exposure=0.9, stars=0.15, clouds=0.7, cloud_lit=(1.0, 0.92, 0.98),
                    cloud_dark=(0.95, 0.7, 0.88), fog=(0.98, 0.78, 0.9))
    return Set("sky_islands", cat(v), cat(trans), env, _marks(edge=(0, 0, 19), bridge=(-19, 0, -4)),
               paths=[((-18, 0, -12), (18, 0, -12)), ((18, 0, -11), (-18, 0, -11))])


def translate_mesh(mesh, x, y, z):
    out = mesh.copy()
    out[:, 0] += x
    out[:, 1] += y
    out[:, 2] += z
    return out


def lava_planet(time="night"):
    """Black glassy rock, glowing magma rivers, volcano cones, embers, a cracked red planet."""
    v = [tiled(-90, -90, 90, 90, 0, "obsidian", step=15, th=0.6),
         tiled(-10, -10, 10, 14, 0.04, "lava_rock", step=5, th=0.1)]
    v += [tiled(-90, -22, 90, -17, 0.06, "magma", step=6, th=0.08), tiled(18, -90, 23, 90, 0.07, "magma", step=6, th=0.08)]
    v = [cat(v[:2])] + [cat(v[2:])]
    v[1][:, 11] = 1.0                                                                  # rivers glow
    for k, (x, z, s) in enumerate(((-45, -50, 1.4), (40, -60, 1.0), (-70, 20, 0.9), (60, 40, 1.2))):
        for i in range(5):
            w = (34 - i * 6) * s
            v.append(rbox((w, 5 * s, w), "lava_rock" if i % 2 else "obsidian", w * 0.25,
                          matrix=translate(x, 2.5 * s + i * 4.6 * s, z), n=3))
        v.append(rbox((7 * s, 1, 7 * s), "magma", 3 * s, matrix=translate(x, 25 * s, z), emissive=1.0, n=3))
        v.append(glow_dots((x - 6, z - 6, x + 6, z + 6), 25, (25 * s, 45 * s), ("magma", "neon_orange"), seed=k, r=(0.4, 1.0)))
        add_solid((x - 17 * s, 0, z - 17 * s), (x + 17 * s, 25 * s, z + 17 * s), "house")
    v.append(scatter((-80, -80, 80, 80), PLAZA + [(-90, -24, 90, -15), (16, -90, 25, 90)], 30,
                     lambda x, z, s: crystal(x, z, np.random.default_rng(s).uniform(4, 10), 1.6, "obsidian",
                                             tilt=np.random.default_rng(s).uniform(-0.3, 0.3), glow=0.0), seed=11, min_gap=9))
    v.append(scatter((-60, -60, 60, 60), PLAZA, 26, lambda x, z, s: crystal(x, z, 2.5, 0.9, "magma", glow=0.9, solid=False),
                     seed=12, min_gap=7))
    v.append(glow_dots((-40, -40, 40, 40), 120, (0.5, 20), ("magma", "neon_orange", "candy_lemon"), seed=13, r=(0.08, 0.22)))
    v.append(blob_hills(190, 14, ("lava_rock", "obsidian"), seed=14, hmul=1.4))
    v.append(planet(at_sky(-15, 26, 390), 60, "dark_red", glow=0.4, bands=("magma", "neon_orange")))
    env = alien_env(time, (0.28, 0.04, 0.08), (1.0, 0.36, 0.12), (0.4, 0.1, 0.08), sun=(1.0, 0.62, 0.42),
                    ambient=(0.86, 0.6, 0.56), fog=(0.6, 0.16, 0.08), stars=0.3, fog_range=(90, 700))
    return Set("lava_planet", cat(v), None, env, _marks(river=(0, 0, -14), bank=(-5, 0, -13)), paths=PATHS)


def candy_planet(time="day"):
    """Pink frosting ground, cotton-candy trees, giant lollipops, gumdrop hills, a rainbow in a lilac sky."""
    v = [tiled(-90, -90, 90, 90, 0, "candy_pink", step=15, th=0.6),
         tiled(-10, -10, 10, 14, 0.04, "candy_lemon", step=5, th=0.1)]
    for k, (x, z) in enumerate(((-12, -8), (12, -9), (-14, 11), (14, 12))):
        v.append(lollipop(x, z, 7 + k % 2 * 2, 2.4, (("hot_pink", "candy_lemon", "candy_sky"),
                                                   ("candy_mint", "white", "shroom_pink"))[k % 2], yaw=k * 0.7))
    v.append(scatter((-80, -80, 80, 80), PLAZA + [(-17, -12, 17, 15)], 44,
                     lambda x, z, s: alien_tree(x, z, 1.3, s, trunk="white", leaves=("candy_pink", "candy_sky", "candy_mint",
                                                                                     "candy_lemon"), glow=0.12),
                     seed=15, min_gap=9))
    gum = ("hot_pink", "candy_mint", "candy_lemon", "neon_violet", "shroom_orange", "candy_sky")
    v.append(scatter((-60, -60, 60, 60), PLAZA, 40, lambda x, z, s: rbox((2.2, 1.8, 2.2), gum[s % 6], 0.9,
                                                                         matrix=translate(x, 0.9, z), n=4), seed=16, min_gap=5))
    v.append(blob_hills(190, 14, ("candy_mint", "candy_sky", "candy_lemon"), seed=17))
    v.append(arc_band((0, -20, -260), 170, 9, ("red", "orange", "yellow", "lime", "cyan", "violet"), glow=0.6))
    v.append(sky_ball(at_sky(30, 40, 400), 26, "white", glow=0.6))
    v.append(bunting((-10, 7.5, -10), (10, 7.5, -10), sag=1.0))
    env = alien_env(time, (0.72, 0.62, 1.0), (1.0, 0.84, 0.92), (0.95, 0.75, 0.85), sun=(0.92, 0.88, 0.9),
                    ambient=(0.64, 0.58, 0.68), exposure=0.9, stars=0.0, clouds=0.6, cloud_lit=(1, 1, 1), cloud_dark=(1.0, 0.82, 0.92))
    return Set("candy_planet", cat(v), None, env, _marks(lollipop=(-8.5, 0, -6)), paths=PATHS)


def ice_planet(time="night"):
    """Glowing ice plains, crystal ice spikes, frozen arches, green-violet aurora, a huge blue planet."""
    v = [tiled(-90, -90, 90, 90, 0, "ice", step=15, th=0.6),
         tiled(-10, -10, 10, 14, 0.04, "planet_b", step=5, th=0.1)]
    v.append(scatter((-80, -80, 80, 80), PLAZA, 50, lambda x, z, s: crystal_cluster(
        x, z, np.random.default_rng(s).uniform(0.8, 1.8), s, cols=("ice_glow", "crystal_cyan", "white")), seed=18, min_gap=8))
    trans = []
    for k, (x, z, yaw) in enumerate(((-16, -14, 0.3), (18, -18, -0.4))):                     # frozen arches
        trans.append(arc_band((x, 0, z), 9, 2.4, ("crystal_cyan",), a0=0.0, a1=np.pi, n=22, yaw=yaw, glow=0.5, alpha=0.75))
        add_solid((x - 10, 0, z - 2), (x - 6, 6, z + 2), "tree")
        add_solid((x + 6, 0, z - 2), (x + 10, 6, z + 2), "tree")
    trans.append(aurora(-300, 120, 640))
    v.append(glow_dots((-40, -40, 40, 40), 80, (2, 25), ("white", "ice_glow"), seed=19, r=(0.08, 0.2)))
    v.append(blob_hills(190, 14, ("ice_glow", "snow"), seed=20, hmul=1.5))
    v.append(planet(at_sky(42, 20, 390), 48, "planet_b", ring="ice_glow", bands=("royal_blue", "white"), tilt=-0.4, glow=0.4))
    env = alien_env(time, (0.06, 0.12, 0.42), (0.35, 0.75, 0.95), (0.4, 0.6, 0.8), sun=(0.75, 0.85, 1.0),
                    ambient=(0.55, 0.62, 0.8), exposure=0.92, stars=0.6)
    return Set("ice_planet", cat(v), cat(trans), env, _marks(arch=(-13, 0, -10)), paths=PATHS)


def alien_city(time="night"):
    """Chrome domes with neon rings, glowing spires, hover cars parked in the air, a ringed planet."""
    night = time == "night"
    v = [tiled(-90, -90, 90, 90, 0, "obsidian", step=15, th=0.6),
         tiled(-12, -12, 12, 16, 0.04, "navy", step=6, th=0.1)]
    lines = []
    for x in range(-60, 61, 12):
        lines.append(part((x, 0.06, 0), (0.25, 0.05, 180), "neon_violet", emissive=1.0))
    for z in range(-60, 61, 12):
        lines.append(part((0, 0.06, z), (180, 0.05, 0.25), "crystal_cyan", emissive=1.0))
    v.append(cat(lines))
    for k, (x, z, r) in enumerate(((-22, -18, 9), (24, -22, 11), (-30, 20, 7), (30, 24, 8), (0, -40, 13))):
        v.append(dome(x, z, r, ring=("neon_violet", "crystal_cyan", "neon_orange")[k % 3]))
    rg = np.random.default_rng(21)
    for k in range(18):
        a = k / 18 * 2 * np.pi + rg.uniform(-0.1, 0.1)
        d = rg.uniform(48, 95)
        v.append(spire(np.cos(a) * d, np.sin(a) * d, rg.uniform(25, 70), rg.uniform(5, 9),
                       ("chrome", "navy", "neon_violet")[k % 3] if k % 3 != 2 else "dark_gray",
                       band=("crystal_cyan", "neon_violet", "neon_orange")[k % 3]))
    for k, (x, y, z, c, yaw) in enumerate(((-10, 9, -8, "neon_orange", 0.4), (12, 13, -14, "hot_pink", -0.8),
                                          (-24, 18, -30, "crystal_cyan", 1.2), (20, 22, -40, "lime", 0.2))):
        v.append(hover_car(x, y, z, c, yaw))
    for x in (-11, 11):                                                    # glowing lamp posts
        v += [part((x, 3.5, -10), (0.5, 7, 0.5), "chrome"), ball((x, 7.6, -10), 0.9, "crystal_cyan", emissive=1.0)]
        add_solid((x - 0.4, 0, -10.4), (x + 0.4, 7, -9.6), "tree")
    v.append(glow_dots((-50, -50, 50, 50), 60, (8, 40), ("crystal_cyan", "neon_violet", "white"), seed=22, r=(0.1, 0.25)))
    v.append(planet(at_sky(-30, 30, 400), 75, "neon_violet", ring="crystal_cyan", glow=0.6, bands=("hot_pink",)))
    v.append(sky_ball(at_sky(30, 45, 410), 16, "planet_c"))
    env = alien_env(time, (0.18, 0.05, 0.36), (0.9, 0.35, 0.75), (0.25, 0.1, 0.3), sun=(0.92, 0.85, 1.0),
                    ambient=(0.82, 0.76, 0.95), stars=0.6)
    if night:
        env["light"]["ambient"] = (0.62, 0.58, 0.8)
    return Set("alien_city", cat(v), None, env, _marks(dome=(-14, 0, -12), lamp=(-9, 0, -8)), paths=PATHS)


def desert_planet(time="sunset"):
    """Rust-red dunes, tall striped rock pillars and a stone arch, alien cacti, TWO suns in a teal sky."""
    v = [tiled(-90, -90, 90, 90, 0, "rust_sand", step=15, th=0.6)]
    rg = np.random.default_rng(23)
    for k in range(16):
        a = k / 16 * 2 * np.pi + rg.uniform(-0.15, 0.15)
        d = rg.uniform(30, 90)
        v.append(rock_pillar(np.cos(a) * d, np.sin(a) * d, rg.uniform(14, 40), rg.uniform(6, 12), seed=k))
    v.append(arc_band((0, 0, -32), 18, 5, ("rust_rock",), a0=0.0, a1=np.pi, n=26, glow=0.0))
    add_solid((-20, 0, -35), (-14, 12, -29), "house")
    add_solid((14, 0, -35), (20, 12, -29), "house")

    def cactus(x, z, s):
        r = np.random.default_rng(s)
        h = r.uniform(3, 6)
        add_solid((x - 0.6, 0, z - 0.6), (x + 0.6, h, z + 0.6), "tree")
        out = [rbox((1.1, h, 1.1), "moss_teal", 0.5, matrix=translate(x, h / 2, z), n=3),
               rbox((2.2, 0.8, 0.8), "moss_teal", 0.35, matrix=translate(x + 1.1, h * 0.55, z), n=3),
               rbox((0.8, 1.8, 0.8), "moss_teal", 0.35, matrix=translate(x + 1.9, h * 0.55 + 0.9, z), n=3)]
        for yy in (h + 0.3, h * 0.55 + 2.0):
            out.append(ball((x + (0 if yy > h else 1.9), yy, z), 0.55, "shroom_pink", emissive=0.6))
        return cat(out)
    v.append(scatter((-70, -70, 70, 70), PLAZA, 40, cactus, seed=24, min_gap=7))
    v.append(blob_hills(190, 14, ("rust_rock", "rust_sand", "peach"), seed=25, hmul=1.2))
    v.append(sky_ball(at_sky(-18, 22, 400), 30, "candy_lemon", glow=1.0))          # big sun
    v.append(sky_ball(at_sky(14, 34, 410), 14, "candy_sky", glow=1.0))             # small blue sun
    v.append(sky_ball(at_sky(40, 50, 420), 8, "white", glow=0.7))
    env = alien_env(time, (0.12, 0.55, 0.62), (1.0, 0.68, 0.42), (0.7, 0.45, 0.35), sun=(1.0, 0.9, 0.78),
                    ambient=(0.86, 0.78, 0.76), stars=0.1, sun_dir=(-0.4, 0.6, -0.5))
    return Set("desert_planet", cat(v), None, env, _marks(arch=(0, 0, -26)), paths=PATHS)


def ocean_floor(time="day"):
    """An underwater world: coral forests, swaying kelp, bubbles, glowing jelly lights, a sunken stone ring."""
    v = [tiled(-90, -90, 90, 90, 0, "tan", step=15, th=0.6)]
    v.append(scatter((-70, -70, 70, 70), PLAZA, 60, lambda x, z, s: coral(x, z, np.random.default_rng(s).uniform(0.8, 1.6), s),
                     seed=26, min_gap=6))
    v.append(scatter((-70, -70, 70, 70), PLAZA + [(-16, -14, 16, 18)], 40,
                     lambda x, z, s: kelp(x, z, np.random.default_rng(s).uniform(8, 18), s), seed=27, min_gap=6))
    for k in range(10):                                                          # sunken stone ring
        a = k / 10 * 2 * np.pi
        x, z = np.cos(a) * 15, np.sin(a) * 13 - 22
        v.append(rbox((2.4, 7 + (k % 3) * 2, 2.4), "rock", 0.5, matrix=translate(x, 3.5, z) @ rot_z(0.1 * (-1) ** k), n=3))
        add_solid((x - 1.3, 0, z - 1.3), (x + 1.3, 8, z + 1.3), "tree")
    trans = [glow_dots((-30, -30, 30, 30), 110, (0.5, 26), ("white", "ice_glow"), seed=28, r=(0.12, 0.4), glow=0.5)]
    trans[0][:, 10] = 0.5                                                        # bubbles are see-through
    v.append(glow_dots((-60, -60, 60, 60), 30, (12, 40), ("crystal_pink", "neon_violet", "crystal_mint"), seed=29,
                       r=(0.7, 1.4), glow=1.0))                                  # floating jelly lights
    v.append(blob_hills(170, 14, ("moss_teal", "kelp"), seed=30, hmul=1.3))
    env = alien_env(time, (0.06, 0.48, 0.66), (0.08, 0.36, 0.5), (0.05, 0.25, 0.35), sun=(0.7, 0.9, 1.0),
                    ambient=(0.55, 0.72, 0.8), exposure=0.95, fog=(0.06, 0.34, 0.46), fog_range=(25, 160), stars=0.0)
    return Set("ocean_floor", cat(v), cat(trans), env, _marks(ring=(0, 0, -12)), paths=PATHS)


SETS = {"crystal_planet": crystal_planet, "mushroom_planet": mushroom_planet, "sky_islands": sky_islands,
        "lava_planet": lava_planet, "candy_planet": candy_planet, "ice_planet": ice_planet,
        "alien_city": alien_city, "desert_planet": desert_planet, "ocean_floor": ocean_floor}

FURNITURE = {"crystal_planet": [(10.8, -6.5, 21.2, 2.5)],          # pool
             "lava_planet": [(-90, -22.2, 90, -16.8), (17.8, -90, 23.2, 90)]}   # magma rivers

# One line per world, for story writers (the producer picks a world that the story needs).
WORLD_NOTES = {
    "crystal_planet": "violet ground, glowing crystal forests, glowing pool, ringed orange planet + small moon",
    "mushroom_planet": "teal moss, giant glowing mushrooms, floating spores, two moons (best at night)",
    "sky_islands": "floating island over pink clouds, waterfalls into nothing, other islands, pale giant planet",
    "lava_planet": "black glass rock, glowing magma rivers, volcanoes, embers, red planet (best at night)",
    "candy_planet": "pink frosting ground, giant lollipops, cotton-candy trees, gumdrops, rainbow",
    "ice_planet": "glowing ice plains, ice spikes, frozen arches, green-violet aurora, blue ringed planet (night)",
    "alien_city": "neon grid streets, chrome domes, glowing spires, hover cars in the air (best at night)",
    "desert_planet": "rust-red sand, striped rock pillars, stone arch, alien cacti, TWO suns",
    "ocean_floor": "underwater: coral forests, kelp, bubbles, jelly lights, sunken stone ring",
}


# ------------------------------------------------------------------ kit for story-made worlds
# Every Short builds its OWN world or town in its story.py from these helpers (and part/ball/box/rbox,
# sets.house/tree/lamp/bunting/shop_sign, nature.*), then registers it with
#   STORY = dict(..., sets={"my_world": my_world}, furniture={"my_world": [...]})
# and uses set="my_world" in SHOTS. See projects/roblox_story/samples/custom_world_example.py.
def new_colors(**rgb):
    """Add this Short's own colours to the palette, e.g. new_colors(moon_jade=(90, 220, 170))."""
    from . import textures as T
    for k, v in rgb.items():
        T.PALETTE[k] = tuple(int(c) for c in v)


def world_base(name, time, pieces, trans=None, ground="alien_violet", plaza=None, sky=None, marks=None,
               paths=None, size=90, plaza_rect=(-10, -10, 10, 14), skirt=True):
    """Ground + optional plaza + the story's own pieces + its sky, as a Set.
    sky: dict for alien_env (zenith, horizon, below required; sun, ambient, fog, stars, clouds, exposure …).
    Bright grounds blow out: keep ambient around 0.6–0.75 and exposure 0.9–1.0 for light colours."""
    v = [tiled(-size, -size, size, size, 0, ground, step=15, th=0.6)]
    if plaza:
        x0, z0, x1, z1 = plaza_rect
        v.append(tiled(x0, z0, x1, z1, 0.04, plaza, step=5, th=0.1))
    v += [p for p in pieces if p is not None and len(p)]
    sky = dict(sky or dict(zenith=(0.22, 0.08, 0.48), horizon=(0.95, 0.5, 0.82), below=(0.5, 0.3, 0.6)))
    z, h, b = sky.pop("zenith"), sky.pop("horizon"), sky.pop("below")
    env = alien_env(time, z, h, b, **sky)
    tr = [t for t in (trans or []) if t is not None and len(t)]
    st = Set(name, cat(v), cat(tr) if tr else None, env, _marks(**(marks or {})), paths=paths or PATHS)
    if skirt:                         # the ground runs on to the horizon (set skirt=False for floating worlds)
        st.skirt = ground if skirt is True else skirt
    return st
