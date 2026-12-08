"""Shot-list director: turns a STORY dict into frames, captions, music sections and SFX.

STORY = {
  "lines": ["[suspenseful] In this world, ...", ...],     # narration; [tags] steer delivery only
  "cast":  {"me": {look}, "mom": {look}},                   # see core.DEFAULT_LOOK
  "shots": [ {shot}, ... ],
  "keywords": {"WORD": (r, g, b)},                          # optional caption colours
}
shot = {
  "line": 0,                 # starts at the first word of this narration line (0-based) ...
  "word": "door",            # ... or at this word (first match at/after the line start), optional
  "set": "bedroom", "time": "night",          # see sets.SETS / sets.TIMES
  "actors": {"me": {"mark": "a" | [x, y, z], "yaw": 0 | "cam" | "face:mom",
                    "expr": "shocked", "pose": {"arms_up": 1},
                    "walk_to": "b" | [x, y, z], "walk_at": "word",        # optional walk
                    "expr_at": [["word", "happy"]], "pose_at": [["word", {"wave": 1}]],
                    "hold": "phone", "talk": true, "hidden_until": "word", "alpha": 1.0,
                    "tag": "Mia", "tag_at": [["word", "Mia 2,000"]]}},   # name tag text (default: cast name)
  "props": [{"name": "cake", "mark": "table" | [x, y, z], "yaw": 0, "scale": 1.0}],
  "cam": {"shot": "close|medium|wide|two|ots|low|high|top|pov", "on": "me", "other": "mom",
          "yaw": 15, "move": "static|push|pull|orbit|pan|crane|shake|whip", "fov": 50},
  "fx": {"flash": "word", "shake": 0.0-1.0, "tint": [r, g, b], "sat": 1.0, "zoom_word": "word"},
  "title": {"text": "DAY 1", "emoji": "😱", "word": "word", "dur": 1.4},
  "sfx": [["pop", "word"], ["whoosh", 0.0]],    # name + word cue or seconds after shot start
  "mood": "adventure|build|suspense|panic|freefall|silence|resolve|sad|funny|spooky|epic|wholesome",
  "say": [{"who": "sis", "text": "I'm RICH!", "at": "word", "dur": 1.6}],   # Roblox bubble chat (speaker talks)
  "tags": true,              # Roblox name tags over heads (cast look "name"); default on except close/pov/low
  "crowd": 3,                # background walkers on outdoor sets (default 3 where the set has paths, 0 to disable)
  "weather": "rain|snow",    # optional particles + overcast light for rain
  "transition": "whip"       # whip-pan blur into this shot (automatic when the location or time of day changes)
SFX names: pop, ding, whoosh, impact, shimmer, riser, heartbeat, hurt, splash, footstep, door, gasp, boing,
buzz, chime, thud, sting, pop_up, sparkle. Footsteps are added automatically while actors walk.
}
"""
import re

import numpy as np

from mcengine.anim import seg, smooth, ease_in_out, noise1, ease_out
from mcengine import overlay as ov
from . import sets as S
from . import core as C

HEAD_Y = 4.7
WALK_SPEED = 7.0


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


class Director:
    def __init__(self, story, words, renderer=None):
        self.story = story
        self.words = words
        self.lines = story["lines"]
        self.cast = {k: C.ensure_look(v) for k, v in story["cast"].items()}
        # background walkers (a small reusable pool of original extras)
        rg = np.random.default_rng(42)
        skins = ["light", "tan", "brown", "dark", "yellow", "pale"]
        shirts = ["plain", "stripes", "jacket", "hoodie", "star", "overalls", "tank"]
        cols = ["red", "blue", "green", "orange", "teal", "pink", "yellow", "navy", "violet", "maroon"]
        hairs = ["short", "messy", "long", "bob", "cap", "ponytail", "bun", "spiky"]
        hcols = ["black", "dark_brown", "brown", "yellow", "orange", "dark_gray"]
        self.extras = []
        for i in range(story.get("extras_pool", 5)):
            look = dict(skin=skins[i % len(skins)], shirt=(shirts[int(rg.integers(0, 7))], cols[int(rg.integers(0, 10))], "white"),
                        pants=(("navy", "black", "dark_gray", "blue", "brown")[int(rg.integers(0, 5))], "white"),
                        hair=(hairs[int(rg.integers(0, 8))], hcols[int(rg.integers(0, 6))]),
                        height=float(rg.uniform(0.82, 1.05)))
            self.extras.append(C.ensure_look(look))
        last = max(w["end"] for w in words)
        self.duration = round(last + 0.9, 2)
        self._sets = {}
        self.shots = []
        line_start = {}
        for w in words:
            line_start.setdefault(w["line"], w["start"])
        for i, sh in enumerate(story["shots"]):
            sh = dict(sh)
            if i == 0:
                t0 = 0.0
            else:
                t0 = line_start.get(sh.get("line", 0), 0.0) - 0.08
                if sh.get("word"):
                    t0 = self.cue(sh["word"], after=t0) - 0.08
            sh["t0"] = max(0.0, t0)
            self.shots.append(sh)
        self.shots.sort(key=lambda s: s["t0"])
        for i, sh in enumerate(self.shots):
            sh["t1"] = self.shots[i + 1]["t0"] if i + 1 < len(self.shots) else self.duration
        for sh in self.shots:          # build sets up-front (registers tiles before the atlas)
            self.get_set(sh)
        for sh in self.shots:
            for p in sh.get("props", []):
                C.prop_vertices(p["name"], np.eye(4, dtype=np.float32))
        kws = {k.upper() for k in story.get("keywords", {})}
        self.emph = [w["start"] for w in words
                     if re.sub(r"[^A-Za-z]", "", w["word"]).upper() in kws or w["word"].rstrip(".,").endswith(("!", "?"))
                     or (len(re.sub(r"[^A-Z]", "", w["word"])) >= 2 and w["word"].isupper())]
        self._labels = []
        self.subs = ov.Subtitles(words, keywords=story.get("keywords"), max_words=1, max_chars=14,
                                 y=1290, size=128, highlight=(255, 255, 255))
        self.r = renderer

    # ------------------------------------------------------------ timing
    def cue(self, token, after=0.0, at="start"):
        tok = _norm(token)
        for w in self.words:
            if w["start"] >= after - 1e-3 and _norm(w["word"]) == tok:
                return w[at]
        for w in self.words:                    # partial match fallback
            if w["start"] >= after - 1e-3 and tok and tok in _norm(w["word"]):
                return w[at]
        return after

    def when(self, sh, ref):
        """A cue inside a shot: a word (string) or seconds after the shot start (number)."""
        if ref is None:
            return sh["t0"]
        if isinstance(ref, (int, float)):
            return sh["t0"] + float(ref)
        return self.cue(ref, after=sh["t0"])

    def shot_at(self, t):
        for sh in self.shots:
            if sh["t0"] <= t < sh["t1"]:
                return sh
        return self.shots[-1]

    def cuts(self):
        return [sh["t0"] for sh in self.shots[1:]]

    # ------------------------------------------------------------ sets
    def get_set(self, sh):
        kw = {}
        if sh["set"] == "studio" and sh.get("color"):
            kw["color"] = sh["color"]
        key = f"{sh['set']}:{sh.get('time', 'day')}:{kw.get('color', '')}"
        if key not in self._sets:
            self._sets[key] = S.build(sh["set"], sh.get("time", "day"), **kw)
        return key, self._sets[key]

    def build_static(self, r):
        self.r = r
        for key, st in self._sets.items():
            r.set_static(key, st.verts)
            if st.trans is not None:
                r.set_static(key + ":t", st.trans)

    def mark(self, st, m):
        if isinstance(m, (list, tuple)):
            return np.array(m, np.float32)
        return np.array(st.marks.get(m, st.marks["center"]), np.float32)

    # ------------------------------------------------------------ actors
    def actor_state(self, sh, st, name, a, t, cam_eye=None, positions=None):
        p0 = self.mark(st, a.get("mark", "center"))
        pos = p0.copy()
        walking = 0.0
        phase = 0.0
        if a.get("walk_to") is not None:
            p1 = self.mark(st, a["walk_to"])
            tw = self.when(sh, a.get("walk_at", 0.15))
            dist = float(np.linalg.norm(p1 - p0))
            dur = max(0.5, dist / a.get("speed", WALK_SPEED))
            k = seg(t, tw, tw + dur)
            pos = p0 + (p1 - p0) * ease_in_out(k) if k < 1 else p1
            walking = 1.0 if (0 < k < 1 and not a.get("float")) else 0.0
            phase = (t - tw) * 9.0
            heading = np.degrees(np.arctan2(p1[0] - p0[0], p1[2] - p0[2]))
        yaw_spec = a.get("yaw", "cam")
        if walking:
            yaw = np.radians(heading)
        elif a.get("float") and isinstance(yaw_spec, (int, float)):
            yaw = np.radians(float(yaw_spec))
        elif isinstance(yaw_spec, str) and yaw_spec.startswith("face:") and positions is not None:
            other = positions.get(yaw_spec[5:])
            yaw = np.arctan2(other[0] - pos[0], other[2] - pos[2]) if other is not None else 0.0
        elif yaw_spec == "cam" and cam_eye is not None:
            yaw = np.arctan2(cam_eye[0] - pos[0], cam_eye[2] - pos[2])
        else:
            yaw = np.radians(float(yaw_spec) if not isinstance(yaw_spec, str) else 0.0)
        pose = dict(a.get("pose", {}))
        for word, pz in a.get("pose_at", []):
            tp = self.when(sh, word)
            k = smooth(seg(t, tp, tp + 0.25))
            for key, val in pz.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    pose[key] = pose.get(key, 0.0) * (1 - k) + val * k
                elif k > 0.5:
                    pose[key] = val
        pose.update(walk=max(pose.get("walk", 0.0), walking), walk_phase=phase, t=t)
        if a.get("hold"):
            pose["hold"] = a["hold"]
        expr = a.get("expr", "smile")
        for word, e in a.get("expr_at", []):
            if t >= self.when(sh, word):
                expr = e
        speaking, open_mouth = False, False
        if a.get("talk"):
            for w in self.words:
                if w["start"] <= t <= w["end"]:
                    speaking = True
                    open_mouth = ((t - w["start"]) * 8.5) % 1.0 < 0.55
                    break
        for b in sh.get("say", []):                     # chat-bubble lines make the speaker talk too
            if b.get("who") == name:
                tb = self.when(sh, b.get("at", 0.0))
                if tb <= t < tb + min(b.get("dur", 1.8), 1.2):
                    speaking, open_mouth = True, (t * 8.5) % 1.0 < 0.55
        if speaking:
            pose["talk"] = 1.0
            g = max([np.exp(-((t - te - 0.25) / 0.3) ** 2) for te in self.emph] + [0.0])
            pose["gesture"] = max(pose.get("gesture", 0.0), 0.85 * g + 0.15 * (0.5 + 0.5 * np.sin(t * 2.7)))
        from .textures import TALKERS
        if open_mouth and expr in TALKERS:
            expr = expr + "-talk"
        elif expr in ("smile", "neutral", "worried", "angry", "smirk") and \
                (t * 0.37 + sum(map(ord, name)) % 7 * 0.13) % 1.0 < 0.035:
            expr = "sleep"                              # blink
        alpha = a.get("alpha", 1.0)
        if a.get("hidden_until") is not None:
            th = self.when(sh, a["hidden_until"])
            alpha *= smooth(seg(t, th, th + 0.2))
        return pos, yaw, pose, expr, alpha

    # ------------------------------------------------------------ camera
    def camera(self, sh, st, t, positions):
        c = dict(sh.get("cam", {}))
        kind = c.get("shot", "medium")
        on = positions.get(c.get("on")) if c.get("on") else None
        if on is None:
            on = next(iter(positions.values())) if positions else self.mark(st, "center")
        other = positions.get(c.get("other")) if c.get("other") else None
        k = seg(t, sh["t0"], sh["t1"])
        ke = ease_in_out(k)
        yaw = float(c.get("yaw", 0.0))
        move = c.get("move", "static")
        if move == "orbit":
            yaw += -22 + 44 * ke
        elif move == "pan":
            yaw += 14 * (ke - 0.5)
        lo, hi = st.cam_yaw
        yaw = float(np.clip(yaw, lo, hi))
        dist = {"close": 6.4, "medium": 8.5, "wide": 19.0, "two": 9.0, "ots": 7.0, "low": 6.5,
                "high": 10.0, "top": 0.01, "pov": 0.0}.get(kind, 8.5)
        if st.indoor:
            dist = min(dist, 15.0)
        if move == "push":
            dist *= 1.18 - 0.36 * ke
        elif move == "pull":
            dist *= 0.82 + 0.4 * ke
        elif move == "whip":
            dist *= 0.7 + 0.3 * ease_out(seg(t, sh["t0"], sh["t0"] + 0.35))
        target = on + np.array([0, HEAD_Y if kind in ("close", "low") else 3.4, 0], np.float32)
        eye_h = {"close": HEAD_Y + 0.15, "medium": 4.6, "wide": 8.0, "two": 4.8, "ots": 5.0,
                 "low": 1.0, "high": 13.0, "top": 26.0, "pov": HEAD_Y}.get(kind, 4.6)
        if kind == "two" and other is not None:
            mid = (on + other) / 2
            sep = float(np.linalg.norm(other - on))
            target = mid + np.array([0, 3.5, 0], np.float32)
            dist = max(10.5, sep * 1.6 + 6.0) * (1.18 - 0.36 * ke if move == "push" else 1.0)
        if kind == "ots" and other is not None:
            d = on - other
            d[1] = 0
            d /= (np.linalg.norm(d) + 1e-6)
            right = np.array([d[2], 0, -d[0]], np.float32)
            eye = other - d * 3.2 + right * 1.6 + np.array([0, 5.2, 0], np.float32)
            target = on + np.array([0, HEAD_Y - 0.3, 0], np.float32)
            return self._finish(c, eye, target, t, sh, fov=c.get("fov", 46))
        if kind == "pov" and other is not None:
            eye = on + np.array([0, HEAD_Y, 0], np.float32)
            target = other + np.array([0, HEAD_Y - 0.4, 0], np.float32)
            return self._finish(c, eye, target, t, sh, fov=c.get("fov", 60))
        if move == "crane":
            eye_h += -3 + 9 * ke
        a = np.radians(yaw)
        eye = target + np.array([np.sin(a) * dist, 0, np.cos(a) * dist], np.float32)
        eye[1] = (on[1] if kind != "two" else target[1] - 3.5) + eye_h
        if kind == "top":
            eye = target + np.array([0.01, 24.0, 0.6], np.float32)
        if kind == "high":
            eye = target + np.array([np.sin(a) * dist, 11.0, np.cos(a) * dist], np.float32)
        fov = c.get("fov", {"close": 44, "low": 55, "wide": 50, "top": 45}.get(kind, 48))
        return self._finish(c, eye, target, t, sh, fov=fov)

    def _unblock(self, st, eye, target):
        """Keep the camera out of houses/trees and in front of anything between it and the subject."""
        sol = getattr(st, "solids", [])
        if not sol:
            return eye
        eye = np.asarray(eye, np.float32)
        target = np.asarray(target, np.float32)
        d = eye - target
        L = float(np.linalg.norm(d))
        if L < 1e-3:
            return eye
        u = d / L
        steps = max(8, int(L / 0.4))
        for i in range(1, steps + 1):
            p = target + u * (L * i / steps)
            for lo, hi in sol:
                if np.all(p >= lo - 0.3) and np.all(p <= hi + 0.3):
                    return target + u * max(2.6, L * (i - 1) / steps - 0.4)
        return eye

    def _finish(self, c, eye, target, t, sh, fov):
        eye = self._unblock(self.get_set(sh)[1], eye, target)
        amp = 0.05 + c.get("handheld", 0.0)
        fx = sh.get("fx", {})
        shake = fx.get("shake", 0.0) + (0.6 if c.get("move") == "shake" else 0.0)
        if shake:
            amp += 0.35 * shake * (1 - 0.6 * seg(t, sh["t0"], sh["t1"]))
        off = np.array([noise1(t * 0.7, 1), noise1(t * 0.6, 2), noise1(t * 0.65, 3)], np.float32) * amp
        if shake:
            off += np.array([noise1(t * 9, 4), noise1(t * 9.5, 5), 0], np.float32) * 0.12 * shake
        roll = noise1(t * 0.4, 6) * 0.01 + (noise1(t * 8, 7) * 0.03 * shake if shake else 0.0)
        return dict(eye=eye + off, target=np.asarray(target, np.float32) + off * 0.4, fov=fov, roll=roll,
                    near=0.1, far=500)

    # ------------------------------------------------------------ frame
    def frame_spec(self, t):
        sh = self.shot_at(t)
        key, st = self.get_set(sh)
        actors = sh.get("actors", {})
        # two passes: positions first (for camera + facing), then full state with camera eye
        pos0 = {n: self.actor_state(sh, st, n, a, t)[0] for n, a in actors.items()}
        cam = self.camera(sh, st, t, pos0)
        verts, shadows, labels = [], [], []
        for n, a in actors.items():
            pos, yaw, pose, expr, alpha = self.actor_state(sh, st, n, a, t, cam["eye"], pos0)
            if alpha <= 0.01:
                continue
            verts.append(C.avatar(self.cast[n], pos, yaw, pose, expr, alpha=alpha))
            hgt = self.cast[n].get("height", 1.0)
            labels.append((n, np.array([pos[0], pos[1] + 6.15 * hgt - 0.95 * pose.get("sit", 0.0), pos[2]], np.float32)))
            ground = float(a.get("ground", self.mark(st, a.get("mark", "center"))[1]))
            lift = max(0.0, float(pos[1]) - ground)
            if lift < 12:
                k = 1.0 / (1.0 + lift * 0.25)
                shadows.append(C.shadow_blob((pos[0], ground, pos[2]), 1.7 * (1.2 - 0.2 * k),
                                             0.32 * k * alpha * (0.5 if st.env["sky"].get("sun_vis", 1) < 0.5 else 1.0)))
        # background walkers on this set's paths
        n_crowd = sh.get("crowd", 3 if st.paths else 0)
        for i in range(min(n_crowd, len(self.extras) * 2)):
            if not st.paths:
                break
            p0, p1 = (np.array(v, np.float32) for v in st.paths[i % len(st.paths)])
            L = float(np.linalg.norm(p1 - p0))
            spd = 2.6 + 0.5 * (i % 3)
            f = (t * spd / L + i * 0.37) % 1.0
            pos = p0 + (p1 - p0) * f
            yaw = np.arctan2(p1[0] - p0[0], p1[2] - p0[2])
            look = self.extras[i % len(self.extras)]
            verts.append(C.avatar(look, pos, yaw, dict(walk=1.0, walk_phase=t * 8.5 + i, t=t), "smile"))
            shadows.append(C.shadow_blob((pos[0], pos[1], pos[2]), 1.5, 0.25))
        for p in sh.get("props", []):
            m = C.translate(*self.mark(st, p.get("mark", "center"))) @ C.rot_y(np.radians(p.get("yaw", 0))) \
                @ C.scale(p.get("scale", 1.0))
            if p.get("spin"):
                m = m @ C.rot_y(t * p["spin"])
            verts.append(C.prop_vertices(p["name"], m))
        self._labels = self._project(cam, labels)
        env = st.env
        fx = sh.get("fx", {})
        post = dict(bloom=0.22, bloom_threshold=0.82, saturation=fx.get("sat", 1.18), contrast=1.06, vignette=0.22)
        if fx.get("tint"):
            post["tint"] = fx["tint"]
        if fx.get("flash") is not None:
            tf = self.when(sh, fx["flash"])
            post["white_flash"] = 0.85 * max(0.0, 1 - abs(t - tf) / 0.18) if t >= tf - 0.05 else 0.0
        sky, light, fog = env["sky"], env["light"], env["fog"]
        parts = None
        weather = sh.get("weather")
        if weather in ("rain", "snow"):
            parts = self._weather(weather, t, cam)
            if weather == "rain":
                sky = dict(sky, zenith=(0.42, 0.46, 0.55), horizon=(0.62, 0.65, 0.7), clouds=0.0, sun_vis=0.0)
                light = dict(light, sun_power=light.get("sun_power", 0.5) * 0.35)
                fog = dict(fog, color=(0.6, 0.63, 0.68), start=25.0, end=150.0)
        return dict(camera=cam, sky=sky, light=light, fog=fog, particles=parts,
                    static=[key], static_trans=[key + ":t"] if st.trans is not None else [],
                    dynamic=C.cat(verts), dynamic_trans=C.cat(shadows), post=post,
                    shadow_static=not st.indoor,
                    dof=sh.get("cam", {}).get("dof", {"close": 0.95, "medium": 0.6, "two": 0.55, "ots": 0.7,
                                                       "low": 0.5}.get(sh.get("cam", {}).get("shot", "medium"), 0.0)),
                    shadow_strength=fx.get("shadows", 0.45 if st.env["sky"].get("sun_vis", 1) < 0.5 else
                                         (0.55 if st.indoor else 0.8)))

    def _weather(self, kind, t, cam):
        rg = np.random.default_rng(9)
        n = 900 if kind == "rain" else 520
        tgt = np.asarray(cam["target"], np.float32)
        box = np.array([36, 26, 36], np.float32)
        base = rg.uniform(-0.5, 0.5, (n, 3)).astype(np.float32) * box
        if kind == "rain":
            fall = (t * 30.0 + rg.uniform(0, 26, n)) % 26
            out = []
            for k in range(3):                       # 3 dots per drop -> streaks
                p = tgt + base
                p[:, 1] = tgt[1] + 13 - (fall - k * 0.22)
                out.append(np.column_stack([p, np.full(n, 0.045), np.tile([0.78, 0.86, 1.0, 0.55 - 0.12 * k], (n, 1))]))
            return np.concatenate(out).astype(np.float32)
        fall = (t * 2.2 + rg.uniform(0, 26, n)) % 26
        p = tgt + base
        p[:, 1] = tgt[1] + 13 - fall
        p[:, 0] += np.sin(t * 0.8 + base[:, 2]) * 0.6
        return np.column_stack([p, rg.uniform(0.08, 0.16, n), np.tile([1.0, 1.0, 1.0, 0.9], (n, 1))]).astype(np.float32)

    def _project(self, cam, labels):
        from mcengine.geometry import perspective, look_at
        W, H = (self.r.w, self.r.h) if self.r is not None else (1080, 1920)
        vp = perspective(cam["fov"], W / H, cam.get("near", 0.1), cam.get("far", 500)) @ \
            look_at(cam["eye"], cam["target"], roll=cam.get("roll", 0.0))
        out = {}
        for n, p in labels:
            c = vp @ np.array([*p, 1.0], np.float32)
            if c[3] <= 0.5:
                continue
            x, y = (c[0] / c[3] * 0.5 + 0.5) * W, (0.5 - c[1] / c[3] * 0.5) * H
            out[n] = (x * 1080 / W, y * 1920 / H, float(c[3]))
        return out

    def transition(self, t):
        """Whip-pan blur across cuts that change location (or time of day); returns signed strength -1..1."""
        for i, sh in enumerate(self.shots[1:], 1):
            prev = self.shots[i - 1]
            c = sh["t0"]
            if abs(t - c) < 0.14 and (prev["set"] != sh["set"] or prev.get("time") != sh.get("time")
                                      or sh.get("transition") == "whip"):
                k = 1 - abs(t - c) / 0.14
                return k if t < c else -k
        return 0.0

    def zoom(self, t):
        z = 1.0
        for c in self.cuts():
            if c <= t < c + 0.18:
                z = 1 + 0.06 * (1 - seg(t, c, c + 0.18)) ** 2
        sh = self.shot_at(t)
        zw = sh.get("fx", {}).get("zoom_word")
        if zw:
            tz = self.when(sh, zw)
            if t >= tz:
                z *= 1 + 0.14 * ease_out(seg(t, tz, tz + 0.18))
        return z

    def draw_overlay(self, t, layer):
        sh = self.shot_at(t)
        ti = sh.get("title")
        if ti:
            t0 = self.when(sh, ti.get("word", 0.0))
            ov.title_pop(layer, ti["text"], t, t0, t0 + ti.get("dur", 1.4), (540, 430), ti.get("size", 120),
                         fill=tuple(ti.get("color", (255, 230, 60))), emoji=ti.get("emoji"))
        self._draw_tags_and_bubbles(t, sh, layer)
        self.subs.draw(layer, t)

    def _draw_tags_and_bubbles(self, t, sh, layer):
        from .ui import name_tag, chat_bubble
        kind = sh.get("cam", {}).get("shot", "medium")
        show_tags = sh.get("tags", kind not in ("close", "pov", "low"))
        tagged = set()
        for n, (x, y, depth) in self._labels.items():
            look = self.cast[n]
            a = sh.get("actors", {}).get(n, {})
            text = a.get("tag", look.get("name"))
            if a.get("tag_at"):
                for word, txt in a["tag_at"]:
                    if t >= self.when(sh, word):
                        text = txt
            if show_tags and text and 380 / depth >= 24 and 40 < x < 1040 and 120 < y < 1700:
                name_tag(layer, text, (x, y), size=min(46, 380 / depth))
                tagged.add(n)
        for b in sh.get("say", []):
            tb = self.when(sh, b.get("at", 0.0))
            dur = b.get("dur", 1.8)
            if tb <= t < tb + dur and b.get("who") in self._labels:
                x, y, depth = self._labels[b["who"]]
                k = min(1.0, (t - tb) / 0.15)
                chat_bubble(layer, b["text"], (x, y - (75 if b["who"] in tagged else 5)), scale=0.75 + 0.25 * k,
                            alpha=min(1.0, (tb + dur - t) / 0.2))

    # ------------------------------------------------------------ audio plan
    def music_sections(self):
        out = []
        cur = None
        for sh in self.shots:
            m = sh.get("mood", cur[0] if cur else "adventure")
            if cur and cur[0] == m:
                cur[2] = sh["t1"]
            else:
                if cur:
                    out.append(tuple(cur))
                cur = [m, sh["t0"], sh["t1"]]
        out.append(tuple(cur))
        return out

    def sfx_events(self):
        ev = []
        for i, sh in enumerate(self.shots):
            if i:
                ev.append((sh["t0"], "whoosh", -16.0, dict(dur=0.35, seed=i)))
            for item in sh.get("sfx", []):
                name, ref = item[0], item[1] if len(item) > 1 else 0.0
                gain = item[2] if len(item) > 2 else -8.0
                ev.append((self.when(sh, ref), name, gain, dict(seed=i)))
            fx = sh.get("fx", {})
            if fx.get("flash") is not None:
                ev.append((self.when(sh, fx["flash"]), "impact", -6.0, dict(seed=i)))
            for b in sh.get("say", []):                                  # bubble pop
                ev.append((self.when(sh, b.get("at", 0.0)), "pop_up", -14.0, dict(seed=i)))
            st = self._sets[self.get_set(sh)[0]]
            for n, a in sh.get("actors", {}).items():                    # footsteps while walking
                if a.get("walk_to") is None or a.get("float"):
                    continue
                p0, p1 = self.mark(st, a.get("mark", "center")), self.mark(st, a["walk_to"])
                tw = self.when(sh, a.get("walk_at", 0.15))
                dur = max(0.5, float(np.linalg.norm(p1 - p0)) / a.get("speed", WALK_SPEED))
                k = 0
                while k * 0.35 < dur and tw + k * 0.35 < sh["t1"]:
                    ev.append((tw + k * 0.35, "footstep", -15.0, dict(seed=i * 50 + k)))
                    k += 1
        return ev
