"""Natural narration with Kokoro voice blends: each line in ONE Kokoro call, no pitch shifting.

Emotion tags like [excited] only change speed (max ±7%), loudness and the pause after the line.
Presets:
  fenrir_michael  am_fenrir 0.6 + am_michael 0.4   (Galaxy Of Games Minecraft voice, owner-approved 2026-11-30)
  rbx_storyteller am_puck 0.6 + am_liam 0.4        (young, casual first-person storyteller for Roblox stories)
  rbx_bright      am_eric 0.5 + am_puck 0.5        (brighter, more energetic alternative)
  rbx_female      af_heart 0.6 + af_bella 0.4      (female storyteller alternative)
"""
import os
import re
import subprocess

import numpy as np

from .voice import strip_tags, speakable

MODEL_DIR = os.environ.get("KOKORO_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))
PRESETS = {
    "fenrir_michael": {"am_fenrir": 0.6, "am_michael": 0.4},
    "rbx_storyteller": {"am_puck": 0.6, "am_liam": 0.4},
    "rbx_bright": {"am_eric": 0.5, "am_puck": 0.5},
    "rbx_female": {"af_heart": 0.6, "af_bella": 0.4},
}
BLEND = PRESETS["fenrir_michael"]
STYLE = {"shouting": (1.07, .25, 1.5), "panicked": (1.07, .25, 1.0), "excited": (1.04, .30, 1.0),
         "intense": (1.03, .30, 0.5), "determined": (1.0, .32, 0.5), "curious": (0.98, .35, 0.0),
         "relieved": (0.97, .38, 0.0), "laughing": (1.0, .35, 0.5), "sad": (0.94, .45, -1.0),
         "suspenseful": (0.94, .45, -1.5), "quieter": (0.95, .45, -2.0), "whispering": (0.93, .45, -3.0)}
DEFAULT = (1.0, .32, 0.0)
_K = None


def _kokoro():
    global _K
    if _K is None:
        from kokoro_onnx import Kokoro
        _K = Kokoro(os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"), os.path.join(MODEL_DIR, "voices-v1.0.bin"))
    return _K


def _style(line):
    for grp in re.findall(r"\[([^\]]*)\]", line):
        for t in grp.lower().split(","):
            for k, v in STYLE.items():
                if k in t:
                    return v
    return DEFAULT


def _trim(a, sr, th=0.004):
    i = np.where(np.abs(a) > th)[0]
    return a if len(i) == 0 else a[max(0, i[0] - int(.03 * sr)): min(len(a), i[-1] + int(.12 * sr))]


def _master(a, sr):
    f = ("highpass=f=70,equalizer=f=250:t=q:w=1:g=-1.5,equalizer=f=4500:t=q:w=1.5:g=1.5,"
         "deesser=i=0.4,acompressor=threshold=-18dB:ratio=2:attack=8:release=150:makeup=2,"
         "aecho=0.8:0.85:28|47:0.10|0.06,alimiter=limit=0.93")
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                        "-af", f, "-f", "f32le", "-ar", str(sr), "-ac", "1", "-"],
                       input=np.ascontiguousarray(a, np.float32).tobytes(), capture_output=True, check=True)
    out = np.frombuffer(p.stdout, np.float32)
    return out[: len(a)] if len(out) > len(a) else out


def synthesize(lines, voice=None, speed=None, lang="en-us", lead_in=0.12, **_ignored):
    """voice: a preset name, a {voice_name: weight} dict, or None (module BLEND)."""
    k = _kokoro()
    blend = PRESETS.get(voice, None) if isinstance(voice, str) else voice
    blend = blend or BLEND
    vs = sum(w * k.get_voice_style(n) for n, w in blend.items()).astype(np.float32)
    sr = 24000
    parts, words, t = [np.zeros(int(sr * lead_in), np.float32)], [], lead_in
    for li, line in enumerate(lines):
        text = strip_tags(line)
        if not text:
            continue
        sp, pause, gain = _style(line)
        if speed:
            sp *= speed
        a, sr = k.create(speakable(text), voice=vs, speed=sp, lang=lang)
        a = _trim(a, sr) * (10 ** (gain / 20))
        dur = len(a) / sr
        ws = text.split()
        weights = np.array([len(re.sub(r"\W", "", w)) + 2 for w in ws], float)
        edges = np.concatenate([[0], np.cumsum(weights)]) / weights.sum() * dur
        for i, w in enumerate(ws):
            words.append({"word": w, "line": li, "start": float(t + edges[i]), "end": float(t + edges[i + 1] * 0.98)})
        parts += [a.astype(np.float32), np.zeros(int(sr * pause), np.float32)]
        t += dur + pause
    return _master(np.concatenate(parts), sr), sr, words
