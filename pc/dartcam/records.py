"""Aufzeichnung der Würfe zum Nachtrainieren (ohne OpenCV, auch von camera_bridge nutzbar).

Pro erkanntem Pfeil legt der Kamera-Dienst in RECORD_DIR ab:
  <stamp>_ref.jpg / <stamp>_cur.jpg   Bild vor und nach dem Wurf
  <stamp>.json                        was die Erkennung gefunden hat (Spitze, Feld, Kalibrierung)
Wird die Aufnahme im Spiel eingetragen, schreibt camera_bridge dazu:
  <stamp>.label.json                  {"detected": "T20", "truth": "S20", "status": ...}
     status: "bestätigt" (unverändert eingetragen), "korrigiert" (Feld geändert),
             "kein Pfeil" (gelöscht, Fehlerkennung)
  labels.jsonl                        alle Labels nacheinander, plus "verpasst" für Pfeile,
                                      die von Hand ergänzt wurden (kein Bild vorhanden)
Gelabelte Würfe werden beim Aufräumen nie gelöscht.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

_record_env = os.getenv("DARTCAM_RECORD_DIR", str(Path(__file__).with_name("records")))
RECORD_DIR = Path(_record_env) if _record_env else None
RECORD_KEEP = int(os.getenv("DARTCAM_RECORD_KEEP", "1500"))  # ungelabelte Würfe (~0,2 MB pro Wurf)


def new_stamp() -> str:
    now = time.time()
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + f"-{int(now * 1000) % 1000:03d}"


def cleanup(keep: int = RECORD_KEEP):
    """Älteste ungelabelte Würfe löschen, gelabelte bleiben."""
    if not RECORD_DIR or not RECORD_DIR.exists():
        return
    unlabeled = [f for f in sorted(RECORD_DIR.glob("*.json"))
                 if not f.name.endswith(".label.json") and not f.with_name(f.stem + ".label.json").exists()]
    for old in unlabeled[:-keep] if keep > 0 else unlabeled:
        for suffix in (".json", "_ref.jpg", "_cur.jpg"):
            old.with_name(old.stem + suffix).unlink(missing_ok=True)


def write_label(record: str | None, detected: str | None, truth: str, status: str, mode: str | None = None):
    """Label zu einem Wurf speichern (record = Stempel oder None bei verpassten Pfeilen)."""
    if not RECORD_DIR:
        return
    entry = {"time": time.time(), "record": record, "detected": detected, "truth": truth,
             "status": status, "mode": mode}
    try:
        RECORD_DIR.mkdir(parents=True, exist_ok=True)
        if record and (RECORD_DIR / f"{record}.json").exists():
            (RECORD_DIR / f"{record}.label.json").write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        with open(RECORD_DIR / "labels.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"[dartcam] Label nicht gespeichert: {exc}")


def load_labels() -> dict:
    """{stamp: label} aller gelabelten Würfe mit Bild."""
    result = {}
    if RECORD_DIR and RECORD_DIR.exists():
        for f in RECORD_DIR.glob("*.label.json"):
            try:
                result[f.name[:-len(".label.json")]] = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    return result
