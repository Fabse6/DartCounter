"""Ansage der Aufnahme-Summe ("sechzig", "hundertachtzig", "überworfen").

Offline-Sprachausgabe mit Piper (piper-tts). Die Stimme wird beim ersten Start nach
data/voice/ geladen (~110 MB), die Ansagen werden einmal erzeugt und als WAV zwischengespeichert.
Ohne piper-tts oder ohne Internet beim ersten Start gibt es einfach keine Ansage.
"""

from __future__ import annotations

import io
import logging
import threading
import urllib.request
import wave
from pathlib import Path

log = logging.getLogger("voice")

VOICE = "de_DE-thorsten-high"
VOICE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/high/"
DATA = Path(__file__).resolve().parent / "data" / "voice"
SPEED = 1.3          # length_scale: > 1 = langsamer
LEAD_SILENCE_S = 0.4  # Stille vorweg, sonst verschluckt die Soundkarte beim Aufwachen den Anfang
CLIPS = DATA / "clips" / f"{VOICE}-v2"  # neue Version = neue Clips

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
        from piper import SynthesisConfig
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as speech:
            voice.synthesize_wav(TEXTS[key], speech, syn_config=SynthesisConfig(length_scale=SPEED))
        buffer.seek(0)
        with wave.open(buffer, "rb") as speech, wave.open(str(tmp), "wb") as out:
            out.setparams(speech.getparams())
            silence = int(speech.getframerate() * LEAD_SILENCE_S)
            out.writeframes(b"\0" * silence * speech.getsampwidth() * speech.getnchannels())
            out.writeframes(speech.readframes(speech.getnframes()))
        tmp.replace(path)
    return path


def prepare_in_background():
    """Alle Ansagen vorab erzeugen, damit die erste Ansage nicht wartet."""
    def work():
        for key in ("bust", *TEXTS):
            if clip(key) is None:
                return
    threading.Thread(target=work, name="voice-prepare", daemon=True).start()
