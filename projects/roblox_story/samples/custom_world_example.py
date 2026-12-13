"""EXAMPLE of a story-made world: every Short builds its OWN town or world with NEW assets in story.py.

This one: "Tick Town", a town on a pale moon where every clock runs backwards. Its assets exist only in this
file (stilt houses with clock faces, a crooked clock tower, floating brass gears, orb lamps, a moon-sized
pocket watch in the sky). Copy the TECHNIQUE (new_colors + builder functions + world_base + STORY["sets"]),
never these assets, colours, names or premise.
"""
import numpy as np

from rbxengine.core import part, ball, cat, box, rbox, translate, rot_y, rot_z, rot_x, add_solid
from rbxengine.worlds import new_colors, world_base, planet, at_sky, glow_dots, blob_hills, scatter, sky_ball

new_colors(tick_brass=(222, 168, 70), tick_teal=(46, 150, 150), tick_cream=(250, 236, 205),
           tick_plum=(120, 60, 120), tick_moon=(206, 214, 236), tick_roof=(214, 80, 92))


def clock_face(x, y, z, r, yaw=0.0, glow=0.5):
    m = translate(x, y, z) @ rot_y(yaw)
    out = [rbox((r * 2, r * 2, 0.5), "tick_cream", r * 0.95, matrix=m, n=5, emissive=glow),
           rbox((r * 2.2, r * 2.2, 0.3), "tick_brass", r * 1.05, matrix=m @ translate(0, 0, -0.15), n=5)]
    out.append(box((0.22, r * 0.8, 0.12), "black", matrix=m @ translate(0, r * 0.35, 0.32)))            # hour hand
    out.append(box((0.16, r * 0.95, 0.12), "black", matrix=m @ rot_z(-2.2) @ translate(0, r * 0.45, 0.34)))
    return cat(out)


def stilt_house(x, z, s=1.0, wall="tick_teal", yaw=0.0):
    add_solid((x - 3 * s, 0, z - 3 * s), (x + 3 * s, 12 * s, z + 3 * s), "house")
    m = translate(x, 0, z) @ rot_y(yaw)
    out = []
    for dx in (-2.2, 2.2):
        for dz in (-2.2, 2.2):
            out.append(part(tuple((m @ np.array([dx * s, 2.0 * s, dz * s, 1]))[:3]), (0.5 * s, 4 * s, 0.5 * s), "tick_brass"))
    out.append(rbox((6 * s, 5 * s, 6 * s), wall, 0.6 * s, matrix=m @ translate(0, 6.5 * s, 0), n=3))
    out.append(rbox((7 * s, 1.6 * s, 7 * s), "tick_roof", 0.7 * s, matrix=m @ translate(0, 9.6 * s, 0), n=3))
    out.append(rbox((4 * s, 1.4 * s, 4 * s), "tick_roof", 0.6 * s, matrix=m @ translate(0, 11 * s, 0), n=3))
    p = m @ np.array([0, 6.8 * s, 3.05 * s, 1])
    out.append(clock_face(p[0], p[1], p[2], 1.3 * s, yaw=yaw))
    return cat(out)


def gear(x, y, z, r, teeth=12, yaw=0.0, tilt=0.4, col="tick_brass", glow=0.25):
    m = translate(x, y, z) @ rot_y(yaw) @ rot_x(tilt)
    out = [rbox((r * 1.6, 0.6, r * 1.6), col, r * 0.78, matrix=m, n=5, emissive=glow),
           rbox((r * 0.5, 0.8, r * 0.5), "tick_plum", r * 0.24, matrix=m, n=3)]
    for i in range(teeth):
        a = i / teeth * 2 * np.pi
        out.append(box((r * 0.32, 0.6, r * 0.28), col, matrix=m @ rot_y(a) @ translate(r * 0.86, 0, 0), emissive=glow))
    return cat(out)


def clock_tower(x, z):
    add_solid((x - 3, 0, z - 3), (x + 3, 30, z + 3), "house")
    out = [rbox((5, 22, 5), "tick_plum", 0.8, matrix=translate(x, 11, z) @ rot_z(0.05), n=3),
           rbox((6.4, 6, 6.4), "tick_teal", 1.0, matrix=translate(x + 0.6, 24, z) @ rot_z(0.08), n=3),
           rbox((3, 5, 3), "tick_roof", 1.2, matrix=translate(x + 0.9, 29, z) @ rot_z(0.1), n=3)]
    out.append(clock_face(x + 0.6, 24, z + 3.3, 2.4, glow=0.7))
    return cat(out)


def orb_lamp(x, z):
    add_solid((x - 0.4, 0, z - 0.4), (x + 0.4, 6, z + 0.4), "tree")
    return cat([part((x, 2.8, z), (0.35, 5.6, 0.35), "tick_brass"), ball((x, 6.1, z), 0.8, "tick_cream", emissive=1.0)])


def tick_town(time="night"):
    pieces = [stilt_house(-13, -9, 1.0, "tick_teal", 0.3), stilt_house(13, -10, 1.1, "tick_plum", -0.3),
              stilt_house(-15, 11, 0.9, "tick_teal", 1.2), stilt_house(15, 12, 0.95, "tick_plum", -1.2),
              clock_tower(0, -24), orb_lamp(-8, -4), orb_lamp(8, -4),
              scatter((-80, -80, 80, 80), [(-22, -30, 22, 22)], 22,
                      lambda x, z, s: stilt_house(x, z, np.random.default_rng(s).uniform(0.8, 1.3),
                                                  ("tick_teal", "tick_plum")[s % 2], s % 6), seed=3, min_gap=13),
              cat([gear(np.random.default_rng(i).uniform(-30, 30), np.random.default_rng(i).uniform(9, 24),
                        np.random.default_rng(i).uniform(-40, -5), np.random.default_rng(i).uniform(1.2, 3.0),
                        yaw=i, tilt=0.3 + i * 0.2) for i in range(9)]),
              glow_dots((-40, -40, 40, 40), 60, (1, 18), ("tick_cream", "tick_brass"), seed=4, r=(0.1, 0.25)),
              blob_hills(190, 14, ("tick_moon", "tick_plum"), seed=5),
              planet(at_sky(-15, 26, 400), 60, "tick_cream", ring="tick_brass", glow=0.7, tilt=0.2),
              sky_ball(at_sky(30, 44, 410), 12, "tick_roof")]
    return world_base("tick_town", time, pieces, ground="tick_moon", plaza="tick_cream",
                      sky=dict(zenith=(0.1, 0.08, 0.3), horizon=(0.55, 0.45, 0.8), below=(0.3, 0.25, 0.4),
                               ambient=(0.7, 0.68, 0.8), exposure=0.95, stars=0.8),
                      marks=dict(tower=(0, 0, -12), lamp=(-7, 0, -2)))


META = {"title": "In This Town, Clocks Run BACKWARDS", "slug": "custom_world_example"}
CAST = {"me": {"preset": "auto:tick-town-hero", "name": "Example"}}
LINES = ["In this town, every clock runs backwards, except mine.",
         "Mine just runs late."]
SHOTS = [dict(line=0, set="tick_town", time="night", crowd=3,
              actors={"me": dict(mark="center", yaw="cam", expr="smirk")},
              cam=dict(shot="low", on="me", yaw=10, move="static")),
         dict(line=1, set="tick_town", time="night", crowd=3,
              actors={"me": dict(mark="tower", yaw="cam", expr="smile")},
              cam=dict(shot="player", on="me", yaw=-20, move="glide"))]
KEYWORDS = {"backwards": (255, 214, 40)}
STORY = dict(lines=LINES, cast=CAST, shots=SHOTS, keywords=KEYWORDS, captions="town",
             sets={"tick_town": tick_town}, furniture={"tick_town": []})
