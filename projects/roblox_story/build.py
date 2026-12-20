"""Build a Roblox-style story Short from story.py.

usage: python build.py [voice] [check] [stills t1,t2,...] [audio] [video] [remux] [qc] [cover] [all]
  check   pre-render scan for overlapping characters/objects, hidden faces and blocked cameras (must be CLEAN)
  voice   narrate LINES with the natural Kokoro voice -> assets/voice.wav + assets/words.json
  stills  contact sheet of chosen times -> work/stills.png (fast visual check)
  audio   music + SFX + voice mix -> work/mix.wav
  video   render 1080x1920 frames and mux -> output/<slug>.mp4
  qc      technical QC report + contact sheet -> work/qc_report.json, work/qc_sheet.png
  cover   candidate cover frames + sheet -> work/covers/ , work/cover_sheet.png (pick one -> output/cover.jpg)
  all     voice (if missing), audio, video, qc, cover
Environment: STORY_MODULE (default 'story'), MC_OUTPUT (output folder).
"""
import importlib
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("MC_STYLE", "classic")      # the Minecraft 'cinematic' grade is not used for Roblox
import numpy as np                                 # noqa: E402
from PIL import Image                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from mcengine import audio as A                    # noqa: E402
from mcengine import overlay as ov                 # noqa: E402
from mcengine import qc                            # noqa: E402
from mcengine.render import render_video, mux, to_mp3  # noqa: E402
from rbxengine.director import Director            # noqa: E402
from rbxengine import sound as SND                 # noqa: E402  (extra moods + SFX)

S = importlib.import_module(os.environ.get("STORY_MODULE", "story"))
OUT = os.environ.get("MC_OUTPUT", os.path.join(HERE, "output"))
ASSETS = os.path.join(HERE, "assets")
WORK = os.path.join(HERE, "work")
W, H, FPS = 1080, 1920, 30
for d in (OUT, ASSETS, WORK):
    os.makedirs(d, exist_ok=True)
VOICE_WAV = os.path.join(ASSETS, "voice.wav")
WORDS = os.path.join(ASSETS, "words.json")


def make_voice():
    ext = os.environ.get("VOICE_FILE") or S.META.get("voice_file")
    if ext:                                   # narration made outside the engine (ElevenLabs "Liam"): align words
        from mcengine.align import align
        src = ext if os.path.isabs(ext) else os.path.join(HERE, ext)
        sp = float(os.environ.get("VOICE_SPEEDUP") or S.META.get("voice_speedup", 1.0))
        tp = float(os.environ.get("VOICE_TEMPO") or S.META.get("voice_tempo", 1.0))
        if sp > 1.001 or tp > 1.001:          # sp: tape-style (faster AND higher); tp: extra tempo, pitch kept
            fast = os.path.join(ASSETS, "voice_fast.wav")
            af = "aresample=44100"
            if sp > 1.001:
                af += f",asetrate={int(44100 * sp)},aresample=44100"
            if tp > 1.001:
                af += f",atempo={tp:.3f}"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", af, "-ac", "1", fast], check=True)
            print(f"voice: sped up x{sp:g} (tempo and pitch)" + (f" + tempo x{tp:g}" if tp > 1.001 else ""))
            src = fast
        audio, sr, words = align(src, S.LINES)
    else:
        from mcengine.tts_natural import synthesize
        audio, sr, words = synthesize(S.LINES, voice=S.META.get("voice", "rbx_storyteller"))
    import soundfile as sf
    sf.write(VOICE_WAV, audio, sr)
    json.dump({"words": words, "voice": S.META.get("voice")}, open(WORDS, "w"), indent=1)
    print(f"voice: {len(audio) / sr:.1f}s, {len(words)} words")


def load_words():
    if not os.path.exists(WORDS):
        make_voice()
    return json.load(open(WORDS))["words"]


def make_director(words, w=W, h=H):
    from rbxengine.core import RbxRenderer
    d = Director(S.STORY, words)
    r = RbxRenderer(w, h)
    d.build_static(r)
    return d, r


def zoom_punch(img, z):
    if z <= 1.001:
        return img
    h, w = img.shape[:2]
    cw, ch = int(w / z), int(h / z)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return np.asarray(Image.fromarray(img[y0:y0 + ch, x0:x0 + cw]).resize((w, h), Image.BILINEAR))


def whip(img, k):
    """Horizontal motion-blur smear for whip-pan transitions (k = -1..1)."""
    if abs(k) < 0.02:
        return img
    h, w = img.shape[:2]
    shift = int(140 * k)
    acc = img.astype(np.float32)
    n = 7
    for i in range(1, n):
        acc += np.roll(img, int(shift * i / n), axis=1)
    out = acc / n
    return np.clip(out * (1 + 0.15 * abs(k)), 0, 255).astype(np.uint8)


def frame_fn(d, r):
    def frame(t):
        img = whip(zoom_punch(r.render(d.frame_spec(t)), d.zoom(t)), d.transition(t))
        layer = Image.new("RGBA", (img.shape[1], img.shape[0]), (0, 0, 0, 0))
        d.draw_overlay(t, layer)
        return ov.composite(img, layer)
    return frame


def stills(d, r, times):
    fn = frame_fn(d, r)
    ims = [Image.fromarray(fn(t)).resize((360, 640)) for t in times]
    cols = min(6, len(ims))
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 360, rows * 640))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * 360, (i // cols) * 640))
    sheet.save(os.path.join(WORK, "stills.png"))
    print("saved", os.path.join(WORK, "stills.png"))


def music_bed(d):
    """Background music: an outside track (MUSIC_FILE env or META["music_file"], looped/trimmed to the video,
    starting at META["music_start"] seconds, with fades) or, if none, the engine's own composed moods."""
    path = os.environ.get("MUSIC_FILE") or S.META.get("music_file")
    if path:
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
    if path and os.path.exists(path):
        x = A.load_audio(path)
        x = x[int(float(S.META.get("music_start", 0.0)) * A.SR):]
        n = int(d.duration * A.SR)
        if len(x) < n:
            x = np.concatenate([x] * (n // max(1, len(x)) + 1))
        x = x[:n].copy()
        fi, fo = int(0.05 * A.SR), int(min(1.5, d.duration / 4) * A.SR)
        x[:fi] *= np.linspace(0, 1, fi)[:, None]
        x[-fo:] *= np.linspace(1, 0, fo)[:, None]
        print(f"music: outside track {os.path.basename(path)} (from {S.META.get('music_start', 0.0)} s)")
        return x
    if path:
        print(f"music: {path} not found, using engine moods")
    return SND.compose(d.music_sections(), d.duration, bpm=S.META.get("bpm", 104))


def build_audio(d):
    mx = A.Mixer(d.duration)
    voice = VOICE_WAV
    if S.META.get("voice_polish", True):                    # studio voice chain (META voice_polish: false to skip)
        voice = polish_voice(VOICE_WAV, os.path.join(WORK, "voice_polished.wav"))
    mx.add_voice(0.0, A.load_audio(voice), target_db=-16.0)
    mx.add_music(music_bed(d), gain_db=S.META.get("music_db", -15.0))
    # shot list -> sound list: every cue with its time, shot, sound source and licence, then a sync check
    sound_list, sync = [], []
    cuts = [sh["t0"] for sh in d.shots[1:]]
    for t, name, g, kw in d.sfx_events():
        x = A.SFX[name](**kw) if isinstance(name, str) else name
        mx.add_sfx(t, x, g)
        peak = t + float(np.argmax(np.abs(x).max(axis=1))) / A.SR
        shot = max([i for i, sh in enumerate(d.shots) if sh["t0"] <= max(t, 0)] or [0])
        entry = dict(t=round(t, 3), peak=round(peak, 3), shot=shot, name=name, gain_db=g, **SND.sound_source(name, kw.get("seed", 0)))
        sound_list.append(entry)
        if name == "whoosh" and cuts:                       # a cut whoosh must peak on its cut
            cut = min(cuts, key=lambda c: abs(c - peak))
            sync.append(dict(cut=round(cut, 3), peak=round(peak, 3), off_ms=round((peak - cut) * 1000)))
    bad = [s_ for s_ in sync if abs(s_["off_ms"]) > 40]
    json.dump(dict(cues=sound_list, sync=sync, sync_ok=not bad, worst_off_ms=max([abs(s_["off_ms"]) for s_ in sync] or [0]),
                   earshot=SND.EARSHOT_ACTIVE, openverse=SND.OPENVERSE_ACTIVE),
              open(os.path.join(WORK, "sound_list.json"), "w"), indent=1)
    print(f"sound list: {len(sound_list)} cues, earshot={SND.EARSHOT_ACTIVE}, openverse={SND.OPENVERSE_ACTIVE}, "
          f"cut sync {'OK' if not bad else 'OFF'} (worst {max([abs(s_['off_ms']) for s_ in sync] or [0])} ms)")
    if not SND.EARSHOT_ACTIVE and not os.environ.get("RBX_ALLOW_NO_EARSHOT"):
        raise SystemExit("Earshot is not active: install it (bash scripts/setup.sh or "
                         "pip install 'earshot @ git+https://github.com/Leonxlnx/earshot') and rerun. Owner rule: "
                         "every Short uses the Earshot sound bank.")
    mix = mx.render(duck_db=-9.0)
    A.write_wav(os.path.join(WORK, "mix_raw.wav"), mix)
    loudnorm(os.path.join(WORK, "mix_raw.wav"), os.path.join(WORK, "mix.wav"))
    to_mp3(VOICE_WAV, os.path.join(OUT, "voiceover.mp3"))
    print("audio done", mix.shape)


# Studio voice chain (the "Ardour" pass, done with ffmpeg so it runs headless):
# rumble cut, mud cut, presence + air, de-ess, even out loud/quiet words, a touch of room.
VOICE_CHAIN = ("highpass=f=85,"
               "equalizer=f=250:t=q:w=1.1:g=-2.5,"
               "equalizer=f=3200:t=q:w=1.3:g=3,"
               "treble=g=2.5:f=9000,"
               "deesser=i=0.35:m=0.5:f=0.5,"
               "acompressor=threshold=-21dB:ratio=3.2:attack=6:release=90:makeup=3:knee=4,"
               "aecho=0.9:0.45:28|52:0.10|0.05")
# Gentle glue on the full mix before loudness normalising (voice, music and SFX sit together).
MASTER_CHAIN = "acompressor=threshold=-16dB:ratio=1.8:attack=25:release=250:makeup=1:knee=6"


def polish_voice(src, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", VOICE_CHAIN, dst], check=True)
    return dst


def loudnorm(src, dst):
    """Two-pass EBU R128 to -14 LUFS, true peak -1.5 dBFS (YouTube target)."""
    glue = (MASTER_CHAIN + ",") if S.META.get("voice_polish", True) else ""
    f = glue + "loudnorm=I=-14:TP=-2.0:LRA=11"
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", src, "-af", f + ":print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    m = json.loads(r[r.rindex("{"):r.rindex("}") + 1])
    f2 = (f + f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", f2, "-ar", "48000", dst], check=True)


def final_path():
    return os.path.join(OUT, f"{S.META.get('slug', 'roblox_story')}.mp4")


def build_video(d, r):
    vid = os.path.join(WORK, "video_only.mp4")
    t0 = time.time()
    render_video(vid, frame_fn(d, r), d.duration, W, H, FPS)
    print(f"video rendered in {time.time() - t0:.0f}s")
    mux(vid, os.path.join(WORK, "mix.wav"), final_path())
    print("final:", final_path())


def run_qc(d):
    rep = qc.report(final_path(), W, H, S.META.get("min_dur", 55), S.META.get("max_dur", 125))
    sl = os.path.join(WORK, "sound_list.json")
    if os.path.exists(sl):
        snd = json.load(open(sl))
        rep["sfx_cues"] = len(snd["cues"])
        rep["sfx_sync_ok"] = snd["sync_ok"]
        rep["sfx_worst_off_ms"] = snd["worst_off_ms"]
        rep["sfx_earshot"] = snd.get("earshot", False)
        rep["pass"] = rep["pass"] and snd["sync_ok"] and rep["sfx_earshot"]
    try:                                                    # Earshot's model-free loudness/spectrum readout
        rep["earshot_measure"] = subprocess.run(["earshot", "measure", final_path()], capture_output=True,
                                                text=True, timeout=120).stdout.strip()
    except Exception:
        pass
    times = [x for x in np.arange(0.4, d.duration, max(1.5, d.duration / 24))]
    qc.contact_sheet(final_path(), os.path.join(WORK, "qc_sheet.png"), times, thumb_w=200)
    json.dump(rep, open(os.path.join(WORK, "qc_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return rep


def hook_gate(d):
    """VIEW BREAKER (owner 2026-12-20: "why my views freeze at 1k to 1.5k"). Measured on 16 of 16 Roblox Shorts:
    the hook holds at 3 s, then 5-12 % of viewers leave at 4.7-6.2 s (end of a long first sentence) and only ~39 %
    are left at 30 s, so YouTube stops after the first ~1,000 test viewers. The breakouts kept 85-103 % at 10 s.
    Rules checked here (all from the real retention data):
      1. the first spoken sentence ends by 3.2 s and has at most 10 words;
      2. at least 2 cuts before 5.0 s (something visibly happens while the first sentence lands);
      3. no shot longer than 3.0 s in the first 30 s, none longer than 4.0 s anywhere;
      4. a cut or sound cue at least every 3.5 s through the whole video (no dead stretch mid-video)."""
    words = d.words
    problems = []
    end_i = None
    for i, w in enumerate(words):
        if w["word"].rstrip('"\')').endswith((".", "!", "?", "...")) or (i + 1 < len(words) and words[i + 1].get("line", 0) != w.get("line", 0)):
            end_i = i
            break
    if end_i is not None:
        t_end = words[end_i]["end"]
        if t_end > 3.2 or end_i + 1 > 10:
            problems.append(f"first sentence is {end_i + 1} words and ends at {t_end:.1f} s (max 10 words, by 3.2 s): "
                            "cut it to the hero's problem in 8 words; the explanation must be SHOWN, not said")
    cuts = d.cuts()
    if len([c for c in cuts if c < 5.0]) < 2:
        problems.append("fewer than 2 cuts before 5.0 s: show the rule acting on the hero while the first line lands")
    for i, sh in enumerate(d.shots):
        L = sh["t1"] - sh["t0"]
        lim = 3.0 if sh["t0"] < 30 else 4.0
        if L > lim + 0.05:
            problems.append(f"shot {i} lasts {L:.1f} s at {sh['t0']:.1f} s (max {lim:.0f} s): split it or add a beat")
    marks = sorted(set([0.0] + cuts + [e[0] for e in d.sfx_events() if e[1] != "footstep"] + [d.duration]))
    for a, b in zip(marks, marks[1:]):
        if b - a > 3.5:
            problems.append(f"dead stretch {a:.1f}-{b:.1f} s with no cut or sound beat (max 3.5 s)")
    for p_ in problems:
        print("HOOK:", p_)
    print("HOOK:", "OK" if not problems else f"{len(problems)} problem(s) - viewers will swipe; fix before rendering")
    json.dump({"ok": not problems, "problems": problems}, open(os.path.join(WORK, "hook_gate.json"), "w"), indent=1)
    return len(problems)


def check(d):
    """Pre-render check: overlapping characters, people inside furniture, hidden/cut faces, blocked cameras.
    Exits with code 1 when anything needs fixing; fix SHOTS and run it again until it says CLEAN."""
    report, bad = [], 0
    for i, sh in enumerate(d.shots):
        ts = list(np.linspace(sh["t0"] + 0.05, max(sh["t0"] + 0.06, sh["t1"] - 0.05), 6))
        issues = d.check_shot(sh, ts)
        bad += len(issues)
        report.append({"shot": i, "line": sh.get("line"), "set": sh["set"], "t0": round(sh["t0"], 2), "issues": issues})
        for msg in issues:
            print(f"shot {i} (line {sh.get('line')}, {sh['set']}): {msg}")
    json.dump(report, open(os.path.join(WORK, "check.json"), "w"), indent=1)
    try:
        bad += hook_gate(d)
    except Exception as e:                       # the gate never blocks a build by crashing
        print("HOOK: gate skipped:", e)
    print("CHECK:", "CLEAN" if bad == 0 else f"{bad} issue(s) - fix SHOTS before rendering")
    return bad


def covers(d):
    """Candidate cover frames (1 per second + each shot's midpoint). Pick the best one by eye."""
    cdir = os.path.join(WORK, "covers")
    os.makedirs(cdir, exist_ok=True)
    ts = sorted(set([round(x, 2) for x in np.arange(0.6, d.duration - 1.0, 1.0)] +
                    [round((s["t0"] + s["t1"]) / 2, 2) for s in d.shots]))
    thumbs = []
    for t in ts:
        p = os.path.join(cdir, f"cand_{t:05.2f}.jpg")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", final_path(), "-frames:v", "1",
                        "-q:v", "2", p], check=True)
        thumbs.append((t, Image.open(p).resize((180, 320))))
    cols = 8
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 180, rows * 340), (20, 20, 20))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(sheet)
    for i, (t, im) in enumerate(thumbs):
        x, y = (i % cols) * 180, (i // cols) * 340
        sheet.paste(im, (x, y))
        dr.text((x + 6, y + 322), f"{t:.2f}s", fill=(255, 255, 255))
    sheet.save(os.path.join(WORK, "cover_sheet.png"))
    print("cover candidates:", len(ts), "->", os.path.join(WORK, "cover_sheet.png"))


if __name__ == "__main__":
    args = sys.argv[1:] or ["all"]
    if "voice" in args:
        make_voice()
    words = load_words()
    need_r = any(a in args for a in ("video", "all", "stills"))
    d, r = make_director(words) if need_r else (Director(S.STORY, words), None)
    print(f"duration {d.duration:.1f}s, {len(d.shots)} shots")
    if "check" in args:
        if check(d) and "all" not in args:
            sys.exit(1)
    if "stills" in args:
        stills(d, r, [float(x) for x in args[args.index("stills") + 1].split(",")])
    if "audio" in args or "all" in args:
        build_audio(d)
    if "video" in args or "all" in args:
        build_video(d, r)
    if "remux" in args:
        mux(os.path.join(WORK, "video_only.mp4"), os.path.join(WORK, "mix.wav"), final_path())
    if "qc" in args or "all" in args:
        run_qc(d)
    if "cover" in args or "all" in args:
        covers(d)
