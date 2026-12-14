"""Voice A+ : the free Kokoro fallback narrator, tuned toward the ElevenLabs VALF delivery (owner 2026-12-14).

Option 2 of the owner's samples (am_puck 0.6 + am_liam 0.4, sped up like a tape x1.30, short pauses) plus EMOTION:
every line gets its own pitch, energy (speed), loudness and pause from its mood, so the narration rises and falls
like VALF instead of staying flat. Moods come from [tags] in the line or are guessed from the text:
  [excited] / "!"         higher, faster, louder         [shouting] [panicked]  highest, fastest, loudest
  [deadpan] / short flat  lower, slower, drier ("Great.") [curious] / "?"       slightly higher
  [sad] [quieter]         lower, slower, softer           [whispering]           soft, close
  [suspenseful]           low, slow, longer pause after   [relieved] [laughing]  warm, a little higher

usage:  python -m mcengine.voice_a_plus story.py out.wav      (reads LINES from story.py)
Then in story.py: META["voice_file"] = "assets/voice_a_plus.wav" (no voice_speedup / voice_tempo: already applied).
"""
import os
import re
import subprocess
import sys

import numpy as np

BLEND = {"am_puck": 0.6, "am_liam": 0.4}
BASE_RATE = 1.30                    # tape speed-up (pitch and tempo), as in option 2
SR = 24000
# mood: (pitch x on top of BASE_RATE, kokoro speed, gain dB, pause after line in s)
MOODS = {
    "shouting": (1.09, 1.12, 3.0, 0.10), "panicked": (1.08, 1.14, 2.5, 0.08),
    "excited": (1.06, 1.09, 2.0, 0.12), "laughing": (1.05, 1.04, 1.5, 0.14),
    "relieved": (1.02, 0.98, 0.5, 0.20), "determined": (1.02, 1.04, 1.5, 0.12),
    "curious": (1.04, 1.00, 0.0, 0.16), "intense": (1.00, 1.05, 1.5, 0.12),
    "deadpan": (0.95, 0.95, -1.0, 0.22), "sad": (0.93, 0.90, -2.5, 0.30),
    "quieter": (0.96, 0.94, -3.5, 0.22), "whispering": (0.97, 0.93, -6.0, 0.22),
    "suspenseful": (0.94, 0.90, -1.5, 0.34), "normal": (1.00, 1.02, 0.0, 0.15),
}
TAG_ALIASES = {"sighs": "deadpan", "flat": "deadpan", "dry": "deadpan", "laughs": "laughing",
               "laughs softly": "laughing", "happy": "excited", "angry": "shouting", "scared": "panicked",
               "worried": "suspenseful", "mysterious": "suspenseful", "whisper": "whispering"}
FLAT_WORDS = {"great", "cool", "nice", "perfect", "sure", "okay", "ok", "fine", "awesome", "wonderful", "amazing"}


def mood_of(line):
    for grp in re.findall(r"\[([^\]]*)\]", line):
        for t in grp.lower().split(","):
            t = t.strip()
            t = TAG_ALIASES.get(t, t)
            for k in MOODS:
                if k in t:
                    return k
    text = re.sub(r"\[[^\]]*\]", "", line).strip()
    words = re.findall(r"[A-Za-z']+", text)
    if text.endswith("!"):
        return "excited"
    if text.endswith("?"):
        return "curious"
    if len(words) <= 4 and words and words[0].lower() in FLAT_WORDS:
        return "deadpan"              # "Great.", "Cool. Cool cool cool."
    if len(words) <= 3:
        return "deadpan"
    return "normal"


# How much bigger the rises and falls INSIDE a line get (1.0 = as Kokoro says it). VALF swings ~18 semitones,
# Kokoro ~10–12, so the free voice's own melody is stretched around the line's middle pitch, per mood.
SWING = {"shouting": 1.7, "panicked": 1.6, "excited": 1.7, "laughing": 1.6, "curious": 1.6, "relieved": 1.4,
         "determined": 1.5, "intense": 1.5, "normal": 1.55, "deadpan": 1.15, "sad": 1.3, "quieter": 1.2,
         "whispering": 1.15, "suspenseful": 1.35}


def _swing(a, sr, k, end_rise=False):
    """Stretch the line's own pitch melody by k (WORLD vocoder; timbre kept). Falls back to the input."""
    try:
        import pyworld as pw
    except Exception:
        return a
    x = a.astype(np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=60, f0_ceil=500, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    v = f0 > 0
    if v.sum() < 10:
        return a
    lf = np.log(f0[v])
    mid = np.median(lf)
    new = np.exp(mid + (lf - mid) * k)
    f1 = f0.copy()
    f1[v] = new
    if end_rise:                                   # questions go up at the end
        idx = np.where(v)[0]
        tail = idx[int(len(idx) * 0.8):]
        f1[tail] *= np.linspace(1.0, 1.12, len(tail))
    y = pw.synthesize(f1, sp, ap, sr, frame_period=5.0)
    y = y[: len(a)] if len(y) >= len(a) else np.pad(y, (0, len(a) - len(y)))
    return (y * (np.abs(a).max() / max(np.abs(y).max(), 1e-6))).astype(np.float32)


def _ff(a, sr_in, af, sr_out=None):
    cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr_in), "-ac", "1", "-i", "-", "-af", af,
           "-f", "f32le", "-ac", "1"] + (["-ar", str(sr_out)] if sr_out else []) + ["-"]
    p = subprocess.run(cmd, input=np.ascontiguousarray(a, np.float32).tobytes(), capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32)


def synth_lines(lines, blend=None, seed=0):
    from .tts_natural import _kokoro, _trim, strip_tags, speakable
    k = _kokoro()
    blend = blend or BLEND
    vs = sum(w * k.get_voice_style(n) for n, w in blend.items()).astype(np.float32)
    rg = np.random.default_rng(seed)
    out, sr_out = [np.zeros(int(44100 * 0.08), np.float32)], 44100
    prev = None
    for line in lines:
        text = strip_tags(line)
        if not text:
            continue
        mood = mood_of(line)
        pitch, speed, gain, pause = MOODS[mood]
        pitch *= 1.0 + rg.uniform(-0.015, 0.015)              # small natural variation between lines
        if mood == prev == "normal":
            pitch *= 1.0 + rg.choice((-0.02, 0.025))             # avoid two identical-sounding lines in a row
        a, sr = k.create(speakable(text) if callable(speakable) else text, voice=vs, speed=speed, lang="en-us")
        a = _trim(np.asarray(a, np.float32), sr)
        a = _swing(a, sr, SWING[mood], end_rise=text.rstrip().endswith("?"))
        rate = BASE_RATE * pitch
        # tape-style speed-up (pitch + tempo), loudness per mood, brighter top like VALF
        af = (f"aresample=44100,asetrate={int(44100 * rate)},aresample=44100,"
              f"volume={gain:.1f}dB,equalizer=f=3200:t=q:w=1.2:g=2")
        seg = _ff(a, sr, af, sr_out)
        out.append(seg)
        out.append(np.zeros(int(sr_out * pause), np.float32))
        prev = mood
    audio = np.concatenate(out)
    # gentle glue: compression + light room + loudness like the VALF reference
    audio = _ff(audio, sr_out, "acompressor=threshold=-20dB:ratio=2.5:attack=6:release=120:makeup=2,"
                               "aecho=0.8:0.85:22|38:0.07|0.04,loudnorm=I=-16:TP=-1.5:LRA=9", sr_out)
    return audio, sr_out


def main():
    import importlib.util
    import soundfile as sf
    story, out = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("story_for_voice", story)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(story)))
    spec.loader.exec_module(mod)
    audio, sr = synth_lines(mod.LINES, seed=len(mod.LINES))
    sf.write(out, audio, sr)
    print(f"voice A+: {len(audio) / sr:.1f}s, {len(mod.LINES)} lines -> {out}")


if __name__ == "__main__":
    main()
