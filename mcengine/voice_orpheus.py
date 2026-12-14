"""Orpheus "Leo" narrator: the free, emotional fallback for the ElevenLabs VALF voice (owner 2026-12-14:
picked sample "Orpheus Leo - sped up like VALF").

Orpheus 3B (Canopy Labs, Apache-2.0, Q4 GGUF via llama.cpp) is trained on real human speech, so it ACTS the lines
(real sighs, gasps, chuckles, rises and falls) instead of reading them flat. Its SNAC audio codes are decoded with
the ONNX SNAC decoder (no PyTorch). The result is then sped up exactly like VALF in the Shorts (tape x1.15 + tempo
x1.13, short pauses), so it needs NO voice_speedup / voice_tempo afterwards.

setup (once per run, ~10–15 min):  bash scripts/setup_orpheus.sh
usage:  python -m mcengine.voice_orpheus path/to/story.py path/to/assets/voice_orpheus.wav
then:   META["voice_file"] = "assets/voice_orpheus.wav"   (no voice_speedup / voice_tempo), python build.py voice

Script tags become Orpheus sounds: [sighs] -> <sigh>, [laughs]/[laughs softly]/[chuckles] -> <chuckle>,
[gasps] -> <gasp>, [groans] -> <groan>; other [mood] tags are dropped (Orpheus reads mood from the words and
punctuation: "!" excited, "?" asking, "..." hesitant). Speed: about 14 s of work per 1 s of speech on 2 CPU cores.
"""
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("ORPHEUS_GGUF", os.path.join(ROOT, "models", "orpheus-3b-0.1-ft-q4_k_m.gguf"))
SNAC = os.environ.get("ORPHEUS_SNAC", os.path.join(ROOT, "models", "snac_24khz_decoder.onnx"))
VOICE = "leo"
SR = 24000
SOUND_TAGS = {"sigh": "<sigh>", "sighs": "<sigh>", "laugh": "<chuckle>", "laughs": "<chuckle>",
              "laughs softly": "<chuckle>", "chuckle": "<chuckle>", "chuckles": "<chuckle>", "gasp": "<gasp>",
              "gasps": "<gasp>", "groan": "<groan>", "groans": "<groan>", "yawn": "<yawn>", "yawns": "<yawn>"}
# the same speed-up as VALF in the Shorts: tape x1.15 (pitch+tempo) then tempo x1.13, pauses kept short
POST = ("silenceremove=stop_periods=-1:stop_duration=0.25:stop_threshold=-42dB:stop_silence=0.18,"
        "aresample=44100,asetrate=50715,aresample=44100,atempo=1.13,loudnorm=I=-16:TP=-1.5")

_llm = _snac = None


def to_orpheus_text(line):
    """[tags] -> Orpheus sound tags (kept where they were) or dropped; CAPS words read normally."""
    def tag(m):
        parts = [p.strip().lower() for p in m.group(1).split(",")]
        out = [SOUND_TAGS[p] for p in parts if p in SOUND_TAGS]
        return (" ".join(out) + " ") if out else ""
    t = re.sub(r"\[([^\]]*)\]\s*", tag, line).strip()
    t = re.sub(r"\b([A-Z]{2,})\b", lambda m: m.group(1).capitalize() if m.group(1) not in ("OK", "TV") else m.group(1), t)
    return re.sub(r"\s+", " ", t)


def _load():
    global _llm, _snac
    if _llm is None:
        from llama_cpp import Llama
        _llm = Llama(model_path=MODEL, n_ctx=4096, n_threads=max(1, os.cpu_count() or 2), verbose=False)
    if _snac is None:
        import onnxruntime as ort
        _snac = ort.InferenceSession(SNAC, providers=["CPUExecutionProvider"])


def _codes(text, temperature=0.6, seed=None):
    prompt = f"<|audio|>{VOICE}: {text}<|eot_id|>"
    kw = dict(max_tokens=2400, temperature=temperature, top_p=0.9, repeat_penalty=1.1, stream=False)
    if seed is not None:
        kw["seed"] = seed
    out = _llm(prompt, **kw)["choices"][0]["text"]
    codes = []
    for n in (int(x) for x in re.findall(r"<custom_token_(\d+)>", out)):
        c = n - 10 - ((len(codes) % 7) * 4096)
        if 0 <= c < 4096:
            codes.append(c)
    return codes[: len(codes) // 7 * 7]


def _decode(codes):
    f = np.array(codes, dtype=np.int64).reshape(-1, 7)
    feeds = {"audio_codes.0": f[:, 0][None, :],
             "audio_codes.1": f[:, [1, 4]].reshape(-1)[None, :],
             "audio_codes.2": f[:, [2, 3, 5, 6]].reshape(-1)[None, :]}
    return _snac.run(None, feeds)[0].reshape(-1).astype(np.float32)


def say(text, seed=None):
    """One line -> 24 kHz audio. Retries once (new seed) when the take is empty or far too long/short."""
    words = max(1, len(re.findall(r"[A-Za-z']+", re.sub(r"<[^>]+>", "", text))))
    best = None
    for attempt in range(3):
        codes = _codes(text, seed=None if seed is None else seed + attempt * 101)
        if len(codes) < 14:
            continue
        a = _decode(codes)
        if 0.18 * words <= len(a) / SR <= 1.0 * words + 2.5:          # sane: ~0.18–1.0 s per word
            return a
        best = a if best is None else best
    return best if best is not None else np.zeros(int(SR * 0.3), np.float32)


def narrate(lines, out_path, pause=0.14):
    _load()
    t0 = time.time()
    parts = [np.zeros(int(SR * 0.05), np.float32)]
    for i, line in enumerate(lines):
        text = to_orpheus_text(line)
        if not re.search(r"[A-Za-z]", text):
            continue
        a = say(text, seed=1000 + i)
        parts += [a, np.zeros(int(SR * pause), np.float32)]
        print(f"  orpheus line {i + 1}/{len(lines)}: {len(a) / SR:.1f}s ({time.time() - t0:.0f}s so far)", flush=True)
    raw = np.concatenate(parts)
    raw = raw / max(np.abs(raw).max(), 1e-6) * 0.9
    tmp = out_path + ".raw.wav"
    import soundfile as sf
    sf.write(tmp, raw, SR)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-af", POST, "-ac", "1", out_path], check=True)
    os.remove(tmp)
    info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out_path],
                          capture_output=True, text=True).stdout.strip()
    print(f"voice orpheus-leo: {float(info):.1f}s, {len(lines)} lines -> {out_path} (made in {time.time() - t0:.0f}s)")


def main():
    import importlib.util
    story, out = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("story_for_voice", story)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(story)))
    sys.path.insert(0, ROOT)
    spec.loader.exec_module(mod)
    narrate(mod.LINES, out)


if __name__ == "__main__":
    main()
