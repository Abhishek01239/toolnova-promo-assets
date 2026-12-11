"""Extra music moods and cartoon sound effects for Roblox story Shorts (all synthesized, original).

Moods: everything mcengine.audio.compose has (adventure, build, suspense, panic, freefall, silence, resolve)
plus sad (soft piano), funny (bouncy), spooky (eerie music box), epic (big drums), wholesome (warm ukulele-ish).
SFX added to mcengine.audio.SFX: footstep, door, gasp, boing, buzz, chime, thud, sting, pop_up, sparkle.
"""
import numpy as np
from scipy import signal

from mcengine import audio as A
from mcengine.audio import SR, Score, hz, inst_bass, inst_pad, inst_pluck, inst_bell, inst_stab, reverb, stereo
from mcengine.audio import drum_kick, drum_snare, drum_hat, drum_tom, lowpass, highpass, bandpass

NEW_MOODS = ("sad", "funny", "spooky", "epic", "wholesome", "groove")
CH = {"C": [60, 64, 67], "G": [55, 59, 62], "Am": [57, 60, 64], "F": [53, 57, 60], "Em": [52, 55, 59],
      "Dm": [50, 53, 57], "E": [52, 56, 59], "D": [50, 54, 57], "Bb": [58, 62, 65], "Cm": [60, 63, 67],
      "Ab": [56, 60, 63], "Fm": [53, 56, 60], "G7": [55, 59, 65]}


def _t(d):
    return np.arange(int(d * SR)) / SR


def piano(f, dur, vel=1.0):
    t = _t(dur)
    x = sum(np.sin(2 * np.pi * f * m * t) * np.exp(-t * (1.6 + m * 1.1)) * a
            for m, a in ((1, 1.0), (2, 0.45), (3, 0.18), (4, 0.08)))
    att = np.minimum(1, t / 0.004)
    return x * att * 0.32 * vel


def uke(f, dur):
    t = _t(dur)
    x = signal.sawtooth(2 * np.pi * f * t, 0.5) * 0.4 + np.sin(2 * np.pi * f * t)
    return lowpass(x * np.exp(-t * 5.5), 2600) * 0.3


def music_box(f, dur):
    t = _t(dur)
    x = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-t * 4)
    return x * np.exp(-t * 3.2) * 0.22


def _section(name, t0, t1, total, bpm):
    beat = 60.0 / bpm
    sc = Score(total)
    nb = int(np.ceil((t1 - t0) / beat))
    if name == "sad":
        prog = ["Am", "F", "C", "G"]
        b2 = beat * 1.25
        nb = int(np.ceil((t1 - t0) / b2))
        for b in range(nb):
            tb = t0 + b * b2
            ch = CH[prog[(b // 4) % 4]]
            if b % 4 == 0:
                sc.add(tb, piano(hz(ch[0] - 12), b2 * 4, 0.9), 0.9)
                for n in ch:
                    sc.add(tb, inst_pad(hz(n), b2 * 4.2), 0.35)
            sc.add(tb, piano(hz(ch[(b * 2) % 3] + 12), b2 * 2, 0.6 + 0.2 * (b % 2)), 0.8, pan=0.2 * (-1) ** b)
    elif name == "funny":
        prog = ["C", "F", "G7", "C"]
        for b in range(nb):
            tb = t0 + b * beat
            ch = CH[prog[(b // 2) % 4]]
            sc.add(tb, inst_bass(hz(ch[0] - 24), beat * 0.4), 1.0)                  # oom
            sc.add(tb + beat / 2, uke(hz(ch[1]), beat * 0.35), 0.8, pan=0.3)       # pah
            sc.add(tb + beat / 2, uke(hz(ch[2]), beat * 0.35), 0.6, pan=-0.3)
            if b % 2 == 1:
                sc.add(tb + beat * 0.75, inst_pluck(hz(ch[2] + 12), beat * 0.25), 0.6)
            sc.add(tb, drum_hat(b), 0.5)
            if b % 4 == 3:
                sc.add(tb + beat / 2, drum_snare(b), 0.4)
    elif name == "spooky":
        for b in range(0, nb, 4):
            tb = t0 + b * beat
            sc.add(tb, inst_pad(hz(45), beat * 4.3), 0.9)
            sc.add(tb, inst_pad(hz(51), beat * 4.3), 0.5)                           # tritone unease
        mel = [76, 75, 72, 71, 72, 75, 79, 78]
        for b in range(nb):
            tb = t0 + b * beat
            sc.add(tb, music_box(hz(mel[b % len(mel)]), beat * 1.5), 0.7, pan=0.3 * np.sin(b))
            if b % 8 == 7:
                sc.add(tb, drum_tom(70), 0.5)
    elif name == "epic":
        prog = ["Am", "F", "C", "G"]
        for b in range(nb):
            tb = t0 + b * beat
            ch = CH[prog[(b // 4) % 4]]
            sc.add(tb, drum_kick(b, 1.4), 1.1)
            if b % 2 == 1:
                sc.add(tb, drum_snare(b), 0.9)
                sc.add(tb, drum_tom(90), 0.6)
            for k in range(4):
                sc.add(tb + k * beat / 4, inst_bass(hz(ch[0] - 24), beat / 4), 0.7)
            if b % 4 == 0:
                for n in ch:
                    sc.add(tb, inst_stab(hz(n), beat * 2), 0.8)
                    sc.add(tb, inst_pad(hz(n + 12), beat * 4), 0.6)
    elif name == "wholesome":
        prog = ["C", "G", "Am", "F"]
        for b in range(nb):
            tb = t0 + b * beat
            ch = CH[prog[(b // 4) % 4]]
            for k in range(2):
                sc.add(tb + k * beat / 2, uke(hz(ch[(b * 2 + k) % 3] + 12), beat * 0.6), 0.7, pan=0.25 * (-1) ** k)
            if b % 4 == 0:
                sc.add(tb, inst_bass(hz(ch[0] - 24), beat * 3.5), 0.7)
                sc.add(tb, inst_bell(hz(ch[2] + 24), beat * 2), 0.4)
            if b % 2 == 0:
                sc.add(tb, drum_kick(b, 0.6), 0.4)
            sc.add(tb + beat / 2, drum_hat(b), 0.35)
    elif name == "groove":
        # original dark trap/phonk loop: ~96 bpm feel, Bb minor, 808 sub, rolling hats, sparse bell hook
        beat = 60.0 / 96
        nb = int(np.ceil((t1 - t0) / beat))
        prog = [46, 42, 44, 41]                      # Bb, Gb, Ab, F roots
        hook = [70, 73, 77, 75, 73, 70, 68, 70]      # Bb minor pentatonic-ish
        for b in range(nb):
            tb = t0 + b * beat
            bar, pos = b // 4, b % 4
            root = prog[(bar // 2) % 4]
            build = min(1.0, 0.55 + 0.45 * (tb - t0) / max(1.0, (t1 - t0) * 0.4))
            if pos in (0, 2) or (pos == 3 and bar % 2):
                sc.add(tb + (beat * 0.5 if pos == 3 else 0), drum_kick(b, 1.3), 1.0 * build)
            if pos == 0:
                tt = _t(beat * 2.2)
                sub = np.sin(2 * np.pi * hz(root - 12) * tt + 0.8 * np.sin(2 * np.pi * hz(root - 12) * tt)) * np.exp(-tt * 0.9)
                sc.add(tb, np.tanh(sub * 1.6) * 0.6, 0.9 * build)
            if pos == 2:
                sc.add(tb, drum_snare(b), 0.75 * build)
            for k in range(2 if bar % 4 != 3 or pos < 2 else 4):
                sub_n = 2 if bar % 4 != 3 or pos < 2 else 4
                sc.add(tb + k * beat / sub_n, drum_hat(b * 4 + k), 0.45, pan=0.15 * (-1) ** k)
            if bar % 2 == 0 or pos % 2 == 0:
                sc.add(tb, inst_bell(hz(hook[(b) % len(hook)]), beat * 0.9), 0.32 * build, pan=0.25 * np.sin(b * 0.7))
            if pos == 0 and bar % 2 == 0:
                for n in (root + 24, root + 27, root + 31):
                    sc.add(tb, inst_pad(hz(n), beat * 8.2), 0.18)
    a, b_ = int(t0 * SR), int(t1 * SR)
    mask = np.zeros(len(sc.buf))
    mask[a:b_] = 1
    fade = int(0.08 * SR)
    mask[a:a + fade] = np.linspace(0, 1, len(mask[a:a + fade]))
    tail = min(len(mask), b_ + int(0.9 * SR))
    mask[b_:tail] = np.linspace(1, 0, tail - b_)
    return sc.buf * mask[:, None]


def compose(sections, total_dur, bpm=104):
    old = [s for s in sections if s[0] not in NEW_MOODS]
    out = A.compose(old, total_dur, bpm) if old else np.zeros((int(total_dur * SR), 2))
    new = np.zeros((len(Score(total_dur).buf), 2))
    for name, t0, t1 in sections:
        if name in NEW_MOODS:
            new += _section(name, t0, t1, total_dur, bpm)
    if np.abs(new).max() > 0:
        new = reverb(new, decay=1.8, wet=0.22)[: len(new)]
        n = min(len(out), len(new))
        po, pn = np.abs(out).max(), np.abs(new).max()
        out = (out[:n] / po if po > 0 else 0) + new[:n] / pn
    return out[: int(total_dur * SR)]


# ------------------------------------------------------------------ SFX
def sfx_footstep(seed=0):
    rg = np.random.default_rng(seed)
    t = _t(0.12)
    x = lowpass(rg.normal(size=len(t)), 900) * np.exp(-t * 45) + np.sin(2 * np.pi * 90 * t) * np.exp(-t * 60) * 0.6
    return stereo(x * 0.6, pan=rg.uniform(-0.2, 0.2))


def sfx_door(seed=0):
    t = _t(0.9)
    creak = signal.sawtooth(2 * np.pi * np.cumsum(260 + 60 * np.sin(t * 9)) / SR) * np.exp(-t * 3) * 0.15
    thud = np.sin(2 * np.pi * 70 * np.clip(t - 0.6, 0, None)) * np.exp(-np.clip(t - 0.6, 0, None) * 18) * (t > 0.6)
    return reverb(stereo(lowpass(creak, 1800) + thud * 0.9), 1.0, 0.25)


def sfx_gasp(seed=0):
    rg = np.random.default_rng(seed)
    t = _t(0.55)
    env = np.minimum(1, t / 0.18) * np.exp(-np.clip(t - 0.18, 0, None) * 9)
    x = bandpass(rg.normal(size=len(t)), 700, 3200) * env
    return reverb(stereo(x * 0.7), 0.8, 0.2)


def sfx_boing(seed=0):
    t = _t(0.6)
    f = 140 + 360 * np.exp(-t * 6) * (1 + 0.15 * np.sin(2 * np.pi * 14 * t))
    return stereo(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4) * 0.6)


def sfx_buzz(seed=0):
    t = _t(0.8)
    on = (np.sin(2 * np.pi * 2.5 * t) > 0).astype(float)
    return stereo(lowpass(signal.square(2 * np.pi * 120 * t), 400) * on * 0.3)


def sfx_chime(seed=0):
    t = _t(1.4)
    x = sum(np.sin(2 * np.pi * f * np.clip(t - d, 0, None)) * np.exp(-np.clip(t - d, 0, None) * 3) * (t > d)
            for f, d in ((1318.5, 0.0), (1568, 0.09), (2093, 0.18)))
    return reverb(stereo(x * 0.3), 1.6, 0.35)


def sfx_thud(seed=0):
    t = _t(0.5)
    x = np.sin(2 * np.pi * np.cumsum(80 * np.exp(-t * 8) + 40) / SR) * np.exp(-t * 10)
    return stereo(np.tanh(x * 2) * 0.8)


def sfx_sting(seed=0):
    """Dramatic orchestral-style hit for the twist."""
    t = _t(2.0)
    x = sum(signal.sawtooth(2 * np.pi * hz(n) * t * d) for n in (45, 52, 57, 60, 64) for d in (0.997, 1.003)) / 10
    x = lowpass(x, 2200) * np.exp(-t * 1.6)
    x += np.sin(2 * np.pi * np.cumsum(60 * np.exp(-t * 3) + 30) / SR) * np.exp(-t * 3) * 0.8
    return reverb(stereo(np.tanh(x * 1.5)), 2.2, 0.35)


def sfx_pop_up(seed=0):
    t = _t(0.18)
    f = 500 + 1400 * t / 0.18
    return stereo(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14) * 0.5)


def sfx_sparkle(seed=0):
    rg = np.random.default_rng(seed)
    t = _t(1.0)
    x = np.zeros(len(t))
    for i in range(9):
        s = int(rg.uniform(0, 0.6) * SR)
        f = rg.uniform(2000, 4200)
        tt = t[: len(t) - s]
        x[s:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt * 12) * 0.2
    return reverb(stereo(x, width=0.7), 1.4, 0.4)


def _huss(dur_s=0.17, seed=0, vel=1.0):
    """One whispered 'huss': breathy 'h' onset (no lip pop) + 'uh' through two formants + 'ss' hiss."""
    rg = np.random.default_rng(seed)
    t = _t(dur_s)
    n = rg.normal(size=len(t))
    h = bandpass(n, 350, 3200) * np.minimum(1, t / 0.022) * np.exp(-((t - 0.02) / 0.03) ** 2)
    uh = (bandpass(n, 520, 760) * 1.4 + bandpass(n, 1050, 1400)) * np.exp(-((t - 0.05) / 0.025) ** 2)
    st = np.clip(t - 0.065, 0, None)
    ss = bandpass(rg.normal(size=len(t)), 4500, 10000) * (1 - np.exp(-st * 90)) * np.exp(-st * (8 if dur_s > 0.22 else 20)) * (t > 0.065)
    return (h * 0.8 + uh * 0.9 + ss * 1.25) * vel


def sfx_huss(seed=0, n=6, bpm=96):
    """Original rhythmic whispered 'huss huss huss… HUSS!' vocal-chop effect (synthesised; ~1.4 s)."""
    step = 60.0 / bpm / 4
    out = np.zeros(int((step * n + 0.55) * SR))
    for i in range(n):
        last = i == n - 1
        x = _huss(0.34 if last else 0.16, seed * 10 + i, 0.55 + 0.45 * i / max(1, n - 1) + (0.25 if last else 0))
        a = int(i * step * SR)
        out[a:a + len(x)] += x[: len(out) - a]
    out = highpass(out, 180)
    return reverb(stereo(out / (np.abs(out).max() + 1e-9) * 0.9, width=0.4), 0.6, 0.18)

def sfx_huss_valf(seed=0, **kw):
    """'huss huss huss… HUSS!' whispered by the channel's ElevenLabs VALF voice (sped up 1.15x like the narration).
    Falls back to the synthesised version if the file is missing."""
    import os
    path = os.path.join(os.path.dirname(__file__), "assets", "huss_valf.wav")
    if not os.path.exists(path):
        return sfx_huss(seed)
    x = A.load_audio(path)
    return x / (np.abs(x).max() + 1e-9) * 0.9


A.SFX.update({"huss": sfx_huss_valf, "huss_synth": sfx_huss, "footstep": sfx_footstep, "door": sfx_door, "gasp": sfx_gasp, "boing": sfx_boing, "buzz": sfx_buzz,
              "chime": sfx_chime, "thud": sfx_thud, "sting": sfx_sting, "pop_up": sfx_pop_up, "sparkle": sfx_sparkle})


# Pro sound effects from Earshot when it is installed (falls back to the built-in synth sounds above).
from . import earshot_sfx as _es  # noqa: E402
EARSHOT_ACTIVE = _es.install(A)

# Real CC0 recordings from Freesound (via Openverse) for what Earshot lacks, when the network allows it.
from . import openverse_sfx as _ov  # noqa: E402
OPENVERSE_SOURCES = {}
OPENVERSE_ACTIVE = _ov.install(A, OPENVERSE_SOURCES)


def sound_source(name, seed=0):
    """Where a sound came from, for the episode's sound list."""
    lic = OPENVERSE_SOURCES.get((name, int(seed) % 3))
    if lic:
        return lic
    es = _es.source_for(name, seed) if EARSHOT_ACTIVE else None
    if es:
        return dict(source=es, license="earshot render (MIT tool, output free for any use)")
    return dict(source="builtin synth", license="own")
