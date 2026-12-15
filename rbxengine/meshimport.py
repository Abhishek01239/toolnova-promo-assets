"""Load detailed 3D models (OBJ) into the Roblox engine — e.g. assets modelled with Sculta.

Sculta (https://github.com/wrong-nebula/sculta, GPL-3.0, run as a separate program, not bundled) builds
watertight models from one-line recipes (`box(4,2,0.4) | cut(cyl(0.5,1))`, bevels, real gear teeth, arches,
text) and exports OBJ. This module turns such a file into engine triangles:

    from rbxengine.meshimport import load_obj
    tower = load_obj("assets/tower.obj", colors={"body": "plum", "roof": "tick_roof"}, at=(0, 0, -24),
                     yaw=0.0, scale=1.0, emissive={"face": 0.6})

Axes: Sculta is Z-up with the model's FRONT toward -Y; the engine is Y-up with the front toward +Z, so
(x, y, z) -> (x, z, -y). 1 Sculta unit = 1 stud unless `scale` says otherwise. Each `o <name>` object gets
the palette colour named in `colors` (fallback `default`); flat-shaded where edges are sharp, smooth where
the angle between faces is under `smooth_deg`. A camera/people blocker (add_solid) is added from the
model's footprint unless solid=None.
"""
import numpy as np

from mcengine.geometry import VERT
from .core import _tile, add_solid, translate, rot_y
from . import textures as tx


def _parse(path):
    verts, objs, cur = [], {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("o ") or line.startswith("g "):
            cur = line.split(maxsplit=1)[1].strip()
            objs.setdefault(cur, [])
        elif line.startswith("f "):
            idx = [int(p.split("/")[0]) for p in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):                    # fan-triangulate polygons
                objs.setdefault(cur or "mesh", []).append((idx[0], idx[k], idx[k + 1]))
    return np.array(verts, np.float32), {k: np.array(v, np.int64) for k, v in objs.items() if v}


def load_obj(path, colors=None, default="light_gray", at=(0, 0, 0), yaw=0.0, scale=1.0, emissive=None,
             alpha=None, smooth_deg=35.0, solid="tree"):
    colors, emissive, alpha = colors or {}, emissive or {}, alpha or {}
    V, objs = _parse(path)
    V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1) * scale          # Z-up/-Y front -> Y-up/+Z front
    m = translate(*at) @ rot_y(yaw)
    Vh = np.concatenate([V, np.ones((len(V), 1), np.float32)], axis=1) @ np.asarray(m, np.float32).T
    W = Vh[:, :3]
    cos_lim = np.cos(np.radians(smooth_deg))
    out = []
    for name, F in objs.items():
        tile = _tile(colors.get(name, default))
        u0, v0, u1, v1 = tx.tile_uv(tile)
        uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
        a, b, c = W[F[:, 0]], W[F[:, 1]], W[F[:, 2]]
        fn = np.cross(b - a, c - a)
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        keep = ln[:, 0] > 1e-12
        F, fn, ln = F[keep], fn[keep], ln[keep]
        fn = fn / ln
        acc = np.zeros((len(W), 3), np.float32)                         # area-weighted vertex normals
        for k in range(3):
            np.add.at(acc, F[:, k], fn * ln)
        vn = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
        mesh = np.zeros((len(F) * 3, VERT), np.float32)
        for k in range(3):
            n = vn[F[:, k]]
            sharp = (n * fn).sum(1) < cos_lim                         # keep hard edges flat
            n[sharp] = fn[sharp]
            mesh[k::3, 0:3] = W[F[:, k]]
            mesh[k::3, 5:8] = n
        mesh[:, 3], mesh[:, 4] = uc, vc
        mesh[:, 8] = 1.0
        mesh[:, 10] = alpha.get(name, 1.0)
        mesh[:, 11] = emissive.get(name, 0.0)
        out.append(mesh)
    mesh = np.concatenate(out) if out else np.zeros((0, VERT), np.float32)
    if solid and len(mesh):
        lo, hi = mesh[:, 0:3].min(0), mesh[:, 0:3].max(0)
        add_solid((lo[0], 0, lo[2]), (hi[0], hi[1], hi[2]), solid)
    return mesh
