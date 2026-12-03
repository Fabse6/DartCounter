"""Ansage der Aufnahme-Summe ("sechzig", "hundertachtzig", "überworfen").

Offline-Sprachausgabe mit Piper (piper-tts). Die Stimme wird beim ersten Start nach
data/voice/ geladen (~110 MB), die Ansagen werden einmal erzeugt und als WAV zwischengespeichert.
Ohne piper-tts oder ohne Internet beim ersten Start gibt es einfach keine Ansage.
"""

from __future__ import annotations

import logging
import threading
import urllib.request
import wave
from pathlib import Path

log = logging.getLogger("voice")

VOICE = "de_DE-thorsten-high"
VOICE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/high/"
DATA = Path(__file__).resolve().parent / "data" / "voice"
CLIPS = DATA / "clips" / VOICE

TEXTS = {str(n): str(n) for n in range(181)}
TEXTS.update({"0": "Kein Score.", "180": "Hundertachtzig!", "bust": "Überworfen."})

_lock = threading.Lock()
_voice = None
_failed = False


def _load():
    global _voice, _failed
    if _voice is not None or _failed:
        return _voice
    try:
        from piper import PiperVoice
        DATA.mkdir(parents=True, exist_ok=True)
        model = DATA / f"{VOICE}.onnx"
        for name in (f"{VOICE}.onnx.json", f"{VOICE}.onnx"):
            target = DATA / name
            if not target.exists():
                log.info("Lade Stimme %s ...", name)
                tmp = target.with_suffix(target.suffix + ".part")
                urllib.request.urlretrieve(VOICE_URL + name, tmp)
                tmp.replace(target)
        _voice = PiperVoice.load(str(model))
    except Exception as exc:  # kein piper, kein Netz, ...: dann eben ohne Ansage
        log.warning("Sprachausgabe nicht verfügbar: %s", exc)
        _failed = True
    return _voice


def clip(key: str) -> Path | None:
    """WAV-Datei für eine Ansage ("0".."180" oder "bust"); erzeugt sie bei Bedarf."""
    if key not in TEXTS:
        return None
    path = CLIPS / f"{key}.wav"
    if path.exists():
        return path
    with _lock:
        if path.exists():
            return path
        voice = _load()
        if voice is None:
            return None
        CLIPS.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as out:
            voice.synthesize_wav(TEXTS[key], out)
        tmp.replace(path)
    return path


def prepare_in_background():
    """Alle Ansagen vorab erzeugen, damit die erste Ansage nicht wartet."""
    def work():
        for key in ("bust", *TEXTS):
            if clip(key) is None:
                return
    threading.Thread(target=work, name="voice-prepare", daemon=True).start()
