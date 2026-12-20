"""Natural scenery in a polished Roblox style: varied trees (oak, pine, birch, palm, dead), bushes,
flower patches, grass tufts, rocks, fences and distant hills. Everything is deterministic per seed."""
import numpy as np

from .core import rbox, cat, translate, rot_y, rot_x, rot_z, add_solid


def _rb(size, col, r, m, n=3):
    return rbox(size, col, r, matrix=m, n=n)


def oak(x, z, s=1.0, seed=0, autumn=False):
    add_solid((x - 3.6 * s, 0, z - 3.6 * s), (x + 3.6 * s, 10.5 * s, z + 3.6 * s))
    rg = np.random.default_rng(seed)
    h = 5.5 * s
    tones = ("leaf_orange", "leaf_red", "leaf_yellow") if autumn else ("leaf_a", "leaf_b", "leaf_c")
    out = [_rb((1.1 * s, h, 1.1 * s), "bark", 0.5 * s, translate(x, h / 2, z)),
           _rb((0.5 * s, 2.2 * s, 0.5 * s), "bark", 0.22 * s, translate(x + 0.6 * s, h * 0.75, z) @ rot_z(-0.7)),
           _rb((0.5 * s, 2.0 * s, 0.5 * s), "bark", 0.22 * s, translate(x - 0.5 * s, h * 0.8, z + 0.2) @ rot_z(0.6))]
    for i in range(7):
        a = rg.uniform(0, 2 * np.pi)
        d = rg.uniform(0.3, 1.9) * s
        cy = h + rg.uniform(0.3, 2.2) * s
        r = rg.uniform(1.4, 2.2) * s
        out.append(rbox((r * 2, r * 1.7, r * 2), tones[i % 3], r * 0.85,
                        matrix=translate(x + np.cos(a) * d, cy, z + np.sin(a) * d) @ rot_y(a), n=5))
    return cat(out)


def pine(x, z, s=1.0, seed=0, snow=False):
    add_solid((x - 2.4 * s, 0, z - 2.4 * s), (x + 2.4 * s, 9.5 * s, z + 2.4 * s))
    out = [_rb((0.8 * s, 3.0 * s, 0.8 * s), "bark", 0.35 * s, translate(x, 1.5 * s, z))]
    y = 2.0 * s
    for i, w in enumerate((4.6, 3.7, 2.8, 1.9, 1.1)):
        ww = w * s
        m = translate(x, y, z) @ rot_y(0.45 * i)
        out.append(rbox((ww, 1.7 * s, ww), "pine", 0.45 * s, matrix=m, n=3))
        if snow:
            out.append(rbox((ww * 0.82, 0.35 * s, ww * 0.82), "snow", 0.17 * s, matrix=m @ translate(0, 0.85 * s, 0), n=2))
        y += 1.35 * s
    return cat(out)


def birch(x, z, s=1.0, seed=0):
    add_solid((x - 2.4 * s, 0, z - 2.4 * s), (x + 2.4 * s, 10.0 * s, z + 2.4 * s))
    rg = np.random.default_rng(seed)
    h = 7.0 * s
    out = [_rb((0.7 * s, h, 0.7 * s), "birch", 0.32 * s, translate(x, h / 2, z))]
    for k in range(4):
        out.append(_rb((0.72 * s, 0.18 * s, 0.4 * s), "black", 0.05, translate(x, h * (0.25 + 0.17 * k), z + 0.18 * s)))
    for i in range(4):
        a = rg.uniform(0, 2 * np.pi)
        r = rg.uniform(1.0, 1.5) * s
        out.append(rbox((r * 2, r * 2.2, r * 2), ("leaf_b", "lime")[i % 2], r * 0.9,
                        matrix=translate(x + np.cos(a) * 0.8 * s, h + rg.uniform(-0.5, 1.5) * s, z + np.sin(a) * 0.8 * s), n=5))
    return cat(out)


def palm(x, z, s=1.0, seed=0):
    add_solid((x - 0.6 * s, 0, z - 0.6 * s), (x + 0.6 * s, 8.0 * s, z + 0.6 * s))
    rg = np.random.default_rng(seed)
    out = []
    lean = rg.uniform(-0.25, 0.25)
    px, py = x, 0.0
    for i in range(7):
        m = translate(px, py + 0.6 * s, z) @ rot_z(lean * i / 6)
        out.append(rbox((0.8 * s - i * 0.04 * s, 1.3 * s, 0.8 * s - i * 0.04 * s), ("bark", "tan")[i % 2], 0.3 * s,
                        matrix=m, n=3))
        px += np.sin(lean * i / 6) * -1.2 * s
        py += 1.15 * s
    top = (px, py + 0.4 * s, z)
    for k in range(7):
        a = k * 2 * np.pi / 7 + rg.uniform(-0.2, 0.2)
        m = translate(*top) @ rot_y(a) @ rot_x(0.55) @ translate(0, 0, 1.6 * s)
        out.append(rbox((0.9 * s, 0.14 * s, 3.4 * s), "palm_leaf", 0.07 * s, matrix=m, n=2))
    out.append(rbox((0.5 * s, 0.5 * s, 0.5 * s), "dark_brown", 0.24 * s, matrix=translate(top[0] + 0.3 * s, top[1] - 0.4 * s, z), n=3))
    return cat(out)


def dead_tree(x, z, s=1.0, seed=0):
    rg = np.random.default_rng(seed)
    h = rg.uniform(7, 12) * s
    out = [_rb((1.0 * s, h, 1.0 * s), "dark_brown", 0.4 * s, translate(x, h / 2, z))]
    for k in range(4):
        y = h * rg.uniform(0.45, 0.95)
        a = rg.uniform(0, 2 * np.pi)
        m = translate(x, y, z) @ rot_y(a) @ rot_z(rg.uniform(0.6, 1.1))
        out.append(rbox((0.35 * s, 2.6 * s, 0.35 * s), "dark_brown", 0.15 * s, matrix=m @ translate(0, 1.2 * s, 0), n=2))
    return cat(out)


def bush(x, z, s=1.0, seed=0, col=None):
    rg = np.random.default_rng(seed)
    tones = [col] * 3 if col else ["leaf_a", "leaf_b", "leaf_c"]
    out = []
    for i in range(3):
        r = rg.uniform(0.7, 1.1) * s
        out.append(rbox((r * 2, r * 1.6, r * 2), tones[i], r * 0.8,
                        matrix=translate(x + rg.uniform(-0.8, 0.8) * s, r * 0.7, z + rg.uniform(-0.6, 0.6) * s), n=4))
    if col is None and rg.random() < 0.8:                      # most bushes are in bloom
        for _ in range(7):
            out.append(rbox((0.22, 0.22, 0.22), ("pink", "white", "yellow", "red", "violet", "orange")[int(rg.integers(0, 6))], 0.1,
                            matrix=translate(x + rg.uniform(-1, 1) * s, rg.uniform(1.0, 1.5) * s, z + rg.uniform(-0.8, 0.8) * s), n=2))
    return cat(out)


def flowers(x, z, n=9, spread=1.6, seed=0):
    rg = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        fx, fz = x + rg.uniform(-spread, spread), z + rg.uniform(-spread, spread)
        h = rg.uniform(0.4, 0.8)
        col = ("pink", "yellow", "red", "white", "violet", "orange")[int(rg.integers(0, 6))]
        out.append(rbox((0.07, h, 0.07), "leaf_c", 0.03, matrix=translate(fx, h / 2, fz), n=1))
        out.append(rbox((0.32, 0.18, 0.32), col, 0.09, matrix=translate(fx, h + 0.05, fz), n=2))
        out.append(rbox((0.12, 0.12, 0.12), "yellow", 0.05, matrix=translate(fx, h + 0.15, fz), n=1))
    return cat(out)


def grass_tufts(x0, z0, x1, z1, n=60, seed=0, col="leaf_b"):
    rg = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, z = rg.uniform(x0, x1), rg.uniform(z0, z1)
        for k in range(3):
            m = translate(x + (k - 1) * 0.12, 0.25, z) @ rot_y(rg.uniform(0, 3)) @ rot_z((k - 1) * 0.35)
            out.append(rbox((0.1, 0.55, 0.06), col, 0.03, matrix=m, n=1))
    return cat(out)


def rock(x, z, s=1.0, seed=0):
    add_solid((x - 1.2 * s, 0, z - 1.2 * s), (x + 1.6 * s, 1.0 * s, z + 1.2 * s))
    rg = np.random.default_rng(seed)
    out = [rbox((1.8 * s, 1.1 * s, 1.4 * s), "rock", 0.4 * s,
                matrix=translate(x, 0.45 * s, z) @ rot_y(rg.uniform(0, 3)) @ rot_z(rg.uniform(-0.15, 0.15)), n=3),
           rbox((1.0 * s, 0.8 * s, 0.9 * s), "rock_dark", 0.3 * s,
                matrix=translate(x + 0.8 * s, 0.35 * s, z + 0.3 * s) @ rot_y(rg.uniform(0, 3)), n=3)]
    return cat(out)


def fence(x0, x1, z, col="white", yaw=0.0):
    out = []
    m0 = rot_y(yaw)
    n = max(2, int(abs(x1 - x0) / 2.0) + 1)
    for i in range(n):
        x = x0 + (x1 - x0) * i / (n - 1)
        out.append(rbox((0.35, 1.8, 0.35), col, 0.1, matrix=m0 @ translate(x, 0.9, z), n=2))
    for y in (0.7, 1.4):
        out.append(rbox((abs(x1 - x0), 0.2, 0.15), col, 0.06, matrix=m0 @ translate((x0 + x1) / 2, y, z), n=2))
    return cat(out)


def hills(radius=150.0, count=14, seed=0, snow=False, cols=("hill", "hill_far")):
    """A ring of big soft hills on the horizon so the world never ends in empty space."""
    rg = np.random.default_rng(seed)
    out = []
    for i in range(count):
        a = i / count * 2 * np.pi + rg.uniform(-0.15, 0.15)
        d = radius * rg.uniform(0.9, 1.15)
        w = rg.uniform(50, 90)
        h = rg.uniform(14, 32)
        col = "snow" if snow else cols[i % 2]
        out.append(rbox((w, h * 2, w * 0.8), col, min(w, h) * 0.9,
                        matrix=translate(np.cos(a) * d, -h * 0.35, np.sin(a) * d) @ rot_y(a), n=5))
    return cat(out)


def scatter(rect, avoid, count, seed=0, kinds=("oak", "pine", "birch", "bush", "rock", "flowers"),
            weights=None, min_gap=5.0, snow=False, autumn=False):
    """Place `count` nature pieces in rect=(x0,z0,x1,z1), keeping out of every avoid rect."""
    rg = np.random.default_rng(seed)
    x0, z0, x1, z1 = rect
    placed, out = [], []
    w = np.array(weights or [1.0] * len(kinds), float)
    w /= w.sum()
    tries = 0
    while len(placed) < count and tries < count * 40:
        tries += 1
        x, z = rg.uniform(x0, x1), rg.uniform(z0, z1)
        if any(a[0] <= x <= a[2] and a[1] <= z <= a[3] for a in avoid):
            continue
        if any((x - px) ** 2 + (z - pz) ** 2 < min_gap ** 2 for px, pz in placed):
            continue
        placed.append((x, z))
        k = kinds[int(rg.choice(len(kinds), p=w))]
        s = rg.uniform(0.8, 1.3)
        sd = int(rg.integers(0, 1 << 30))
        if k == "oak":
            out.append(oak(x, z, s, sd, autumn=autumn))
        elif k == "pine":
            out.append(pine(x, z, s, sd, snow=snow))
        elif k == "birch":
            out.append(birch(x, z, s, sd))
        elif k == "palm":
            out.append(palm(x, z, s, sd))
        elif k == "dead":
            out.append(dead_tree(x, z, s, sd))
        elif k == "bush":
            out.append(bush(x, z, s * 0.9, sd))
        elif k == "rock":
            out.append(rock(x, z, s * 0.8, sd))
        elif k == "flowers":
            out.append(flowers(x, z, 10, 1.5, sd))
    return cat(out)


def flower_bed(x, z, w=5.0, d=2.2, seed=0):
    """A dense, colourful flower bed with a low wooden border."""
    rg = np.random.default_rng(seed)
    out = [rbox((w, 0.3, d), "dirt", 0.1, matrix=translate(x, 0.15, z), n=1)]
    for sx in (-1, 1):
        out.append(rbox((0.25, 0.45, d + 0.25), "wood", 0.08, matrix=translate(x + sx * w / 2, 0.22, z), n=1))
    for sz in (-1, 1):
        out.append(rbox((w + 0.25, 0.45, 0.25), "wood", 0.08, matrix=translate(x, 0.22, z + sz * d / 2), n=1))
    rows = max(2, int(d / 0.55))
    cols = max(3, int(w / 0.5))
    palette = ("pink", "yellow", "red", "violet", "orange", "white")
    band = [palette[int(rg.integers(0, 6))] for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            fx = x - w / 2 + (c + 0.5) * w / cols + rg.uniform(-0.12, 0.12)
            fz = z - d / 2 + (r + 0.5) * d / rows + rg.uniform(-0.1, 0.1)
            h = rg.uniform(0.45, 0.75)
            out.append(rbox((0.42, 0.3, 0.42), "leaf_b", 0.14, matrix=translate(fx, 0.35, fz), n=1))
            out.append(rbox((0.34, 0.2, 0.34), band[r] if rg.random() < 0.8 else palette[int(rg.integers(0, 6))], 0.1,
                            matrix=translate(fx, h + 0.1, fz), n=2))
    return cat(out)


def planter(x, z, seed=0):
    """A street planter box overflowing with flowers."""
    rg = np.random.default_rng(seed)
    col = ("white", "orange", "dark_gray")[int(rg.integers(0, 3))]
    add_solid((x - 0.9, 0, z - 0.9), (x + 0.9, 2.0, z + 0.9), kind="tree")
    out = [rbox((1.8, 1.0, 1.8), col, 0.18, matrix=translate(x, 0.85, z), n=2),
           rbox((1.6, 0.5, 1.6), "leaf_a", 0.4, matrix=translate(x, 1.5, z), n=3)]
    for _ in range(9):
        out.append(rbox((0.3, 0.2, 0.3), ("pink", "yellow", "red", "violet", "orange")[int(rg.integers(0, 5))], 0.1,
                        matrix=translate(x + rg.uniform(-0.7, 0.7), rg.uniform(1.7, 1.95), z + rg.uniform(-0.7, 0.7)), n=2))
    return cat(out)


def cumulus(x, y, z, s=1.0, seed=0, col="white", glow=0.72):
    """One big puffy cartoon cloud: a flat-bottomed heap of soft balls (the reference channels' sky)."""
    rg = np.random.default_rng(seed)
    out = []
    n = int(rg.integers(6, 10))
    for i in range(n):
        f = i / max(n - 1, 1) - 0.5
        r = s * rg.uniform(4.5, 8.0) * (1.0 - abs(f) * 0.9)
        cx = x + f * s * 26 + rg.uniform(-2, 2) * s
        cz = z + rg.uniform(-5, 5) * s
        cy = y + r * 0.55 + rg.uniform(0, 2) * s * (1 - abs(f))
        out.append(rbox((r * 2.1, r * 1.7, r * 2.0), col, r * 0.95, matrix=translate(cx, cy, cz), n=5, emissive=glow))
    out.append(rbox((s * 30, s * 3.0, s * 11), col, s * 1.5, matrix=translate(x, y + s * 1.2, z), n=3, emissive=glow))
    return cat(out)


def cloud_bank(count=18, r0=170.0, r1=260.0, h0=55.0, h1=95.0, seed=0, col="white", glow=0.72):
    """A ring of big cumulus clouds around the world so every outdoor shot has a living sky."""
    rg = np.random.default_rng(seed + 77)
    out = []
    for i in range(count):
        a = i / count * 2 * np.pi + rg.uniform(-0.2, 0.2)
        d = rg.uniform(r0, r1)
        out.append(cumulus(np.cos(a) * d, rg.uniform(h0, h1), np.sin(a) * d, s=rg.uniform(1.0, 1.8),
                           seed=seed * 31 + i, col=col, glow=glow))
    return cat(out)


def forest_ring(r0=95.0, r1=170.0, count=110, seed=0, snow=False, kinds=("pine", "oak")):
    """Dense woods out to the horizon (big distant trees) so aerial shots show a whole land, not a floating slab."""
    rg = np.random.default_rng(seed + 991)
    out = []
    for i in range(count):
        a = rg.uniform(0, 2 * np.pi)
        d = np.sqrt(rg.uniform(r0 * r0, r1 * r1))
        x, z = np.cos(a) * d, np.sin(a) * d
        k = kinds[int(rg.integers(len(kinds)))]
        sc = rg.uniform(1.8, 3.0)
        out.append(pine(x, z, sc, seed=i, snow=snow) if k == "pine" else oak(x, z, sc, seed=i))
    return cat(out)
