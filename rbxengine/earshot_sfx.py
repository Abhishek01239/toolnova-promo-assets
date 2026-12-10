"""Pro sound effects from Earshot (https://github.com/Leonxlnx/earshot, MIT; rendered sounds are ours, free for any use).

Earshot's bank of 252 sound effects is stored as code and renders on CPU in about a second, no models, no network.
`install()` replaces the engine's built-in synth SFX with bank sounds wherever a good match exists; anything Earshot
does not cover (footsteps, gasp, buzz, boing ...) keeps the built-in sound. If Earshot is not installed, nothing
changes, so a run never fails because of it.

Story SHOTS can also name any bank id directly:  "sfx": [["es:riser/tension", "word"], ["es:pro_sub_drop/low", 0.4]]
"""
import hashlib
import os

import numpy as np

CACHE = os.path.expanduser(os.environ.get("RBX_EARSHOT_CACHE", "~/.cache/rbx_earshot"))

# engine name -> (bank ids to rotate through, fixed dur or None, apex or None)
MAP = {
    "whoosh":   (["whoosh_fast/tight", "whoosh_fast/crisp", "swish/soft", "whoosh_fast/sleeve"], 0.55, 0.16),
    "impact":   (["pro_impact/short", "pro_impact/air", "cut_hit/punch"], None, None),
    "sting":    (["pro_logo_sting/swell_sting", "pro_logo_sting/sweep_hit", "logo_sting/spark"], None, None),
    "sparkle":  (["pro_shimmer/m3", "pro_shimmer/m1", "shimmer/m0"], None, None),
    "shimmer":  (["pro_shimmer/m0", "pro_shimmer/m2", "shimmer/m4"], None, None),
    "pop_up":   (["pro_pop_in/round", "pro_pop_in/airy", "ui_pop/soft"], None, None),
    "pop":      (["pro_pop_in/round", "pop/0", "ui_pop/blip"], None, None),
    "riser":    (["pro_riser/roll", "riser/tension", "riser/swell"], None, None),
    "chime":    (["notify/m2", "notify/m4", "mallet/celesta"], None, None),
    "ding":     (["notify/mid_tine", "notify/m1"], None, None),
    "thud":     (["cut_hit/kick", "pro_sub_drop/quick"], None, None),
    "door":     (["knock/double", "knock/desk"], None, None),
    "drop":     (["pro_sub_drop/low", "sub_drop/punch"], None, None),
    "swell":    (["reverse_swell/short", "reverse_swell/breath"], None, None),
    "magic":    (["mallet/up4", "mallet/flourish", "logo_sting/soft_bloom"], None, None),
    "glitch":   (["pro_glitch/0", "glitch/mid"], None, None),
    "footstep": (["fit/land.light/finger_wood", "knock/wood", "fit/land.light/finger_phone", "knock/plastic"], None, None),
    "heartbeat": (["cut_hit/kick"], None, None),
    "gasp":     (["reverse_swell/breath", "reverse_swell/short"], None, None),
    "boing":    (["pluck/kalimba_soft"], None, None),
    "buzz":     (["pro_glitch/0"], None, None),
}
TAKES = 3          # distinct takes per id (seed % TAKES) so repeated cues vary but caching stays cheap


def available():
    try:
        from earshot.forge import sfx  # noqa: F401
        return True
    except Exception:
        return False


def render(sound_id, seed=0, dur=None, apex=None, sr=44100):
    """Render (cached) one bank sound as a stereo float array (n, 2) at `sr`."""
    from earshot.forge import sfx
    import soundfile as sf
    take = int(seed) % TAKES
    key = hashlib.md5(f"{sound_id}|{take}|{dur}|{apex}".encode()).hexdigest()[:16]
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{sound_id.replace('/', '_')}_{key}.wav")
    if not os.path.exists(path):
        kw = dict(sound=sound_id, out=path, seed=None if take == 0 else 1000 + take, peak_db=-1.0)
        if dur:
            kw["dur"] = dur
        if apex:
            kw["apex"] = apex
        sfx.sfx_render(**kw)
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        from scipy.signal import resample_poly
        g = np.gcd(int(fs), int(sr))
        x = resample_poly(x, sr // g, fs // g).astype(np.float32)
    return np.stack([x, x], axis=1)          # the mixer works in stereo


def source_for(name, seed=0):
    """Which bank id an engine sound name resolves to (for the sound list)."""
    if isinstance(name, str) and name.startswith("es:"):
        return "earshot:" + name[3:]
    if name in MAP:
        ids = MAP[name][0]
        return "earshot:" + ids[int(seed) % len(ids)]
    return None


def _make(name, builtin):
    ids, dur, apex = MAP[name]

    def fn(seed=0, **kw):
        try:
            return render(ids[int(seed) % len(ids)], seed=seed // len(ids), dur=kw.get("dur", dur), apex=apex)
        except Exception:
            return builtin(seed=seed, **kw) if builtin else np.zeros((100, 2), np.float32)
    fn.__name__ = f"earshot_{name}"
    return fn


class _Direct(dict):
    """SFX dict wrapper: 'es:<bank id>' names render that bank sound directly."""
    def __missing__(self, key):
        if isinstance(key, str) and key.startswith("es:"):
            sid = key[3:]
            return lambda seed=0, **kw: render(sid, seed=seed, dur=kw.get("dur"))
        raise KeyError(key)


def install(audio_module):
    """Swap in Earshot sounds in mcengine.audio.SFX (keeps built-ins as fallback). Returns True if active."""
    if os.environ.get("RBX_NO_EARSHOT") or not available():
        return False
    old = audio_module.SFX
    new = _Direct(old)
    for name in MAP:
        new[name] = _make(name, old.get(name))
    audio_module.SFX = new
    return True
