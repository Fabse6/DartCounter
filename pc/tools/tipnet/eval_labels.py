"""Erkennung an echten, im Spiel gelabelten Würfen messen (dartcam/records/labels.jsonl).

    python tools/tipnet/eval_labels.py [--model pfad.onnx] [--set tip_offset_mm=2] [--show fehler.jpg]

Jeder gelabelte Wurf wird mit dem aktuellen Detektor neu ausgewertet (Referenzbild -> Bild mit
Pfeil) und mit dem richtigen Feld verglichen. "verpasst"-Labels haben kein Bild und zählen nicht.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dartcam import geometry, tipnet  # noqa: E402
from dartcam.config import DEFAULTS  # noqa: E402
from dartcam.detector import DartDetector, draw_board_overlay  # noqa: E402

RECORDS = ROOT / "dartcam" / "records"


def load_config(overrides):
    cfg = dict(DEFAULTS)
    path = ROOT / "dartcam" / "config.json"
    if path.exists():
        cfg.update({k: v for k, v in json.loads(path.read_text()).items() if k in DEFAULTS})
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = json.loads(value)
    cfg["calm_frames"] = 2
    return cfg


def evaluate(records_dir, model, cfg):
    net = tipnet.TipNet(Path(model)) if model else tipnet.TipNet()
    rows = []
    labels_path = Path(records_dir) / "labels.jsonl"
    for line in labels_path.read_text().splitlines():
        label = json.loads(line)
        stamp = label.get("record")
        if not stamp:
            continue
        meta_path = Path(records_dir) / f"{stamp}.json"
        cur = cv2.imread(str(Path(records_dir) / f"{stamp}_cur.jpg"))
        ref = cv2.imread(str(Path(records_dir) / f"{stamp}_ref.jpg"))
        if cur is None or ref is None or not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        h = geometry.homography_from_calibration(meta["calibration_points"])
        detector = DartDetector(cfg, h, tipnet=net if net.available else None)
        detector.process(ref)
        for _ in range(4):
            detector.process(cur)
        found = detector.last_detection or {}
        result = (found.get("result") or "")
        got = result.split(":", 1)[1].strip() if result.startswith("Pfeil:") else "-"
        rows.append({"record": stamp, "truth": label["truth"], "old": label["detected"], "new": got,
                     "darts_before": meta.get("darts_in_board"), "tip_px": found.get("tip_px"),
                     "source": found.get("tip_source", ""), "h": h, "cur": cur})
    return rows


def contact_sheet(rows, path):
    tiles = []
    for i, r in enumerate(rows):
        vis = r["cur"].copy()
        draw_board_overlay(vis, np.linalg.inv(r["h"]), thin=True)
        c = r["tip_px"] or [vis.shape[1] / 2, vis.shape[0] / 2]
        cv2.circle(vis, (int(c[0]), int(c[1])), 8, (255, 0, 255), 2)
        x0 = int(np.clip(c[0] - 200, 0, vis.shape[1] - 400))
        y0 = int(np.clip(c[1] - 150, 0, vis.shape[0] - 300))
        tile = vis[y0:y0 + 300, x0:x0 + 400].copy()
        cv2.putText(tile, f"{i} {r['new']} -> {r['truth']}", (5, 25), 0, 0.7, (0, 255, 255), 2)
        cv2.putText(tile, r["source"][:32], (5, 290), 0, 0.5, (255, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", default=str(RECORDS))
    parser.add_argument("--model")
    parser.add_argument("--set", action="append", default=[], help="Einstellung überschreiben, z. B. tip_offset_mm=2")
    parser.add_argument("--show", help="Fehlerbilder als Übersicht speichern")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rows = evaluate(args.records, args.model, load_config(args.set))
    right = sum(r["new"] == r["truth"] for r in rows)
    before = sum(r["old"] == r["truth"] for r in rows)
    print(f"Würfe: {len(rows)}  richtig jetzt: {right} ({right / max(1, len(rows)):.1%})  "
          f"damals im Spiel: {before} ({before / max(1, len(rows)):.1%})")
    wrong = [r for r in rows if r["new"] != r["truth"]]
    print("Fehler nach Pfeilen davor:", dict(Counter(r["darts_before"] for r in wrong)))
    if args.verbose:
        for r in rows:
            flag = "OK " if r["new"] == r["truth"] else "-- "
            print(flag, r["record"], f"{r['new']:>5} (richtig {r['truth']}, damals {r['old']})", r["source"])
    if args.show:
        contact_sheet(wrong, args.show)


if __name__ == "__main__":
    main()
