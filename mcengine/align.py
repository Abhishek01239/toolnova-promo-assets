"""Word timings for narration made outside the engine (e.g. ElevenLabs "Liam").

align(audio_path, lines) -> (audio, sr, words) in the same format as tts_natural.synthesize, so captions,
mouth movement and shot cues stay in sync. Uses faster-whisper (base.en, CPU, model from huggingface.co) for word
timestamps and matches them to the script words; words whisper missed are placed between their neighbours.
If faster-whisper is unavailable, timings are spread over the audio by word length (less exact).
"""
import difflib
import re

import numpy as np

SR = 24000


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _load(path):
    import subprocess
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def align(path, lines):
    from .tts_natural import strip_tags
    audio = _load(path)
    script = []                                   # (word, line index)
    for li, line in enumerate(lines):
        for w in strip_tags(line).split():
            script.append((w, li))
    times = [None] * len(script)
    try:
        from faster_whisper import WhisperModel
        import librosa
        m = WhisperModel("base.en", device="cpu", compute_type="int8")
        a16 = librosa.resample(audio, orig_sr=SR, target_sr=16000)
        segs, _ = m.transcribe(a16, word_timestamps=True, language="en")
        heard = [(w.word, w.start, w.end) for s in segs for w in s.words]
        sm = difflib.SequenceMatcher(a=[_norm(w) for w, _ in script], b=[_norm(w) for w, _, _ in heard], autojunk=False)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                _, st, en = heard[blk.b + k]
                times[blk.a + k] = (float(st), float(en))
        method = f"whisper ({sum(t is not None for t in times)}/{len(script)} words matched)"
    except Exception as e:  # noqa: BLE001
        method = f"estimated ({e.__class__.__name__})"
    total = len(audio) / SR
    if all(t is None for t in times):              # spread by word length
        wts = np.array([len(_norm(w)) + 2 for w, _ in script], float)
        edges = np.concatenate([[0], np.cumsum(wts)]) / wts.sum() * total
        times = [(edges[i], edges[i + 1] * 0.98) for i in range(len(script))]
    else:                                         # fill gaps between known neighbours
        for i in range(len(times)):
            if times[i] is None:
                j = i
                while j < len(times) and times[j] is None:
                    j += 1
                t0 = times[i - 1][1] if i > 0 else 0.0
                t1 = times[j][0] if j < len(times) else total
                n = j - i
                for k in range(n):
                    a = t0 + (t1 - t0) * k / n
                    times[i + k] = (a, a + (t1 - t0) / n * 0.95)
    words = [{"word": w, "line": li, "start": float(s), "end": float(max(e, s + 0.05))}
             for (w, li), (s, e) in zip(script, times)]
    print(f"align: {method}")
    return audio, SR, words
