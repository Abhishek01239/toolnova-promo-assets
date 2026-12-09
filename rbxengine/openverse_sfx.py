"""Real recorded sound effects from Openverse (api.openverse.org), FREESOUND + CC0 ONLY.

Openverse indexes millions of openly licensed audio files from several sources; only Freesound is mainly sound
effects, and only CC0 needs no credit, so every query is source=freesound&license=cc0. Files are cached with their
licence record (creator, landing page) next to them, and every use is written to the episode's sound list.

Used only for sounds the Earshot bank does not cover (footsteps, gasps, crowds, laughs, doors ...). If Openverse is
unreachable (blocked network, API down) everything falls back to the built-in sounds, so a run never fails on it.
Turn off with RBX_NO_OPENVERSE=1.
"""
import hashlib
import json
import os
import subprocess
import urllib.parse
import urllib.request

import numpy as np

CACHE = os.path.expanduser(os.environ.get("RBX_OPENVERSE_CACHE", "~/.cache/rbx_openverse"))
API = "https://api.openverse.org/v1/audio/"
UA = {"User-Agent": "rbxengine/1.0 (Galaxy Of Games AR story shorts)"}

# engine name -> search query (short one-shot sounds)
QUERIES = {
    "footstep": "footstep sneaker single",
    "gasp": "gasp surprised",
    "door": "door open close",
    "crowd": "crowd cheer kids",
    "laugh": "kids laughing",
    "boing": "boing cartoon",
    "applause": "applause small",
    "bell": "school bell",
}
_ok = None


def reachable():
    global _ok
    if _ok is None:
        if os.environ.get("RBX_NO_OPENVERSE"):
            _ok = False
        else:
            try:
                urllib.request.urlopen(urllib.request.Request(API + "?q=pop&page_size=1", headers=UA), timeout=8)
                _ok = True
            except Exception:
                _ok = False
    return _ok


def _search(query, n=8):
    q = urllib.parse.urlencode(dict(q=query, source="freesound", license="cc0", page_size=n))
    with urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers=UA), timeout=20) as r:
        res = json.load(r).get("results", [])
    res = [x for x in res if x.get("license") == "cc0" and x.get("url") and (x.get("duration") or 0) <= 4000]
    return sorted(res, key=lambda x: x.get("duration") or 9e9)


def fetch(name, seed=0, sr=44100):
    """Stereo float array for engine sound `name`, plus its licence record. Raises if unavailable."""
    os.makedirs(CACHE, exist_ok=True)
    query = QUERIES[name]
    index_path = os.path.join(CACHE, hashlib.md5(query.encode()).hexdigest()[:12] + ".json")
    if os.path.exists(index_path):
        hits = json.load(open(index_path))
    else:
        hits = _search(query)
        json.dump(hits, open(index_path, "w"))
    if not hits:
        raise RuntimeError(f"no Freesound CC0 result for {query!r}")
    hit = hits[int(seed) % min(3, len(hits))]
    wav = os.path.join(CACHE, f"{hit['id']}.wav")
    if not os.path.exists(wav):
        raw = wav + ".src"
        with urllib.request.urlopen(urllib.request.Request(hit["url"], headers=UA), timeout=30) as r, \
                open(raw, "wb") as f:
            f.write(r.read())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-ac", "2", "-ar", str(sr), "-t", "4", wav],
                       check=True)
        os.remove(raw)
    import soundfile as sf
    x, fs = sf.read(wav, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    lic = dict(source="openverse/freesound", license="CC0", id=hit["id"], title=hit.get("title"),
               creator=hit.get("creator"), page=hit.get("foreign_landing_url"), url=hit["url"])
    return x[:, :2], lic


def install(audio_module, sources):
    """Use Freesound CC0 recordings for QUERIES names (built-in fallback). `sources` collects licence records."""
    if not reachable():
        return False
    for name in QUERIES:
        builtin = audio_module.SFX.get(name)

        def fn(seed=0, _n=name, _b=builtin, **kw):
            try:
                x, lic = fetch(_n, seed)
                sources[(_n, int(seed) % 3)] = lic
                return x
            except Exception:
                return _b(seed=seed, **kw) if _b else np.zeros((100, 2), np.float32)
        audio_module.SFX[name] = fn
    return True
