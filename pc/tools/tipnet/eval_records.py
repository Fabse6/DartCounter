"""TipNet an echten, aufgezeichneten Würfen prüfen (dartcam/records vom Raspi).

    python3 tools/tipnet/eval_records.py RECORDS_DIR --out uebersicht.jpg [--calibration '[[x,y],...]']

Für jeden Wurf: klassische Spitze (magenta), Netz-Spitze (cyan), Felder beider Verfahren.
Optional --truth "S20,S20,D20,..." (in zeitlicher Reihenfolge) zum Auszählen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dartcam import geometry, tipnet  # noqa: E402
from dartcam.config import DEFAULTS  # noqa: E402
from dartcam.detector import DartDetector  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records")
    parser.add_argument("--out", default="records_eval.jpg")
    parser.add_argument("--calibration")
    parser.add_argument("--model", default=str(tipnet.MODEL_PATH))
    parser.add_argument("--truth")
    args = parser.parse_args()

    net = tipnet.TipNet(Path(args.model))
    if not net.available:
        raise SystemExit(net.error)
    truth = [t.strip().upper() for t in args.truth.split(",")] if args.truth else None
    tiles, rows = [], []
    for i, meta_path in enumerate(sorted(Path(args.records).glob("*.json"))):
        meta = json.loads(meta_path.read_text())
        points = json.loads(args.calibration) if args.calibration else meta.get("calibration_points")
        ref = cv2.imread(str(meta_path.with_name(meta_path.stem + "_ref.jpg")))
        cur = cv2.imread(str(meta_path.with_name(meta_path.stem + "_cur.jpg")))
        if ref is None or cur is None or not points:
            continue
        h = geometry.homography_from_calibration(points)
        detector = DartDetector({**DEFAULTS}, h)
        detector.frame_size = (cur.shape[1], cur.shape[0])
        gray_ref, gray_cur = detector._prepare(ref), detector._prepare(cur)
        mask = detector._mask_for(gray_cur.shape)
        found = detector.locate(cur, gray_cur, gray_ref, ref, mask)  # ref ist schon weichgezeichnet
        tip = found["tip"]
        if tip is None:
            continue
        anchor = np.array(tip["tip_px"], float)
        classic_direction = anchor - np.array(tip["tail_px"], float)
        point, conf, extra = net.refine(cur, ref, h, anchor, (cur.shape[1], cur.shape[0]), classic_direction)
        direction, crop_px = tipnet.crop_params(h, anchor, (cur.shape[1], cur.shape[0]), classic_direction,
                                                tipnet.COARSE_MM)
        net_mm = geometry.apply_homography(h, point)
        net_label = geometry.score_from_mm(*net_mm)["label"]
        classic_label = tip["segment"]["label"]
        expected = truth[len(rows)] if truth and len(rows) < len(truth) else None
        rows.append((meta_path.stem, classic_label, net_label, round(conf, 2), expected))

        m = tipnet.crop_matrix(anchor, direction, crop_px)
        crop = cv2.warpAffine(cur, m * 2, (tipnet.INPUT_PX * 2, tipnet.INPUT_PX * 2), flags=cv2.INTER_CUBIC)
        for p, color in ((anchor, (255, 0, 255)), (point, (255, 255, 0))):
            q = (m[:, :2] @ p + m[:, 2]) * 2
            cv2.circle(crop, (int(q[0]), int(q[1])), 6, color, 2)
        text = f"K {classic_label}  N {net_label} {conf:.2f}" + (f"  ({expected})" if expected else "")
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(crop, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)

    for r in rows:
        print(*r)
    if truth:
        n = sum(1 for r in rows if r[4])
        print(f"klassisch richtig: {sum(r[1] == r[4] for r in rows if r[4])}/{n}   "
              f"Netz richtig: {sum(r[2] == r[4] for r in rows if r[4])}/{n}")
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(args.out, sheet)
        print("Übersicht:", args.out)


if __name__ == "__main__":
    main()
