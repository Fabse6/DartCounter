"""TipNet trainieren (PyTorch, CPU reicht) und als ONNX für OpenCV-DNN exportieren.

    ~/.venvs/dartml/bin/python tools/tipnet/train.py --data data/tipnet --epochs 14
    -> dartcam/models/tipnet.onnx

Das Netz ist absichtlich klein (~0,1 Mio. Parameter, ~0,1 GFLOP), damit es auf einem
Raspberry Pi Zero 2 in deutlich unter einer Sekunde pro Pfeil läuft.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dartcam import tipnet  # noqa: E402

GRID = tipnet.HEATMAP_PX
SIGMA = 0.8  # Heatmap-Zellen


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TipNetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0 = block(6, 16)                                        # 128
        self.e1 = nn.Sequential(block(16, 24, 2), block(24, 24))      # 64
        self.e2 = nn.Sequential(block(24, 32, 2), block(32, 32))      # 32
        self.e3 = nn.Sequential(block(32, 48, 2), block(48, 48), block(48, 48))  # 16
        self.head = nn.Sequential(block(80, 32), block(32, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        x2 = self.e2(self.e1(self.e0(x)))
        x3 = self.e3(x2)
        up = F.interpolate(x3, scale_factor=2, mode="nearest")
        return self.head(torch.cat([up, x2], dim=1))  # (B, 1, 32, 32)


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"Keine Daten gefunden: {pattern}")
    return load_list(files)


def targets(labels):
    """Gauß-Heatmaps (B, GRID*GRID) aus Labels in Eingangspixeln."""
    cells = labels / tipnet.STRIDE - 0.5
    g = torch.arange(GRID, dtype=torch.float32)
    gx = torch.exp(-((g[None, :] - cells[:, 0:1]) ** 2) / (2 * SIGMA ** 2))
    gy = torch.exp(-((g[None, :] - cells[:, 1:2]) ** 2) / (2 * SIGMA ** 2))
    t = gy[:, :, None] * gx[:, None, :]
    t = t.reshape(len(labels), -1)
    return t / t.sum(dim=1, keepdim=True)


def soft_argmax(logits):
    b = logits.shape[0]
    prob = F.softmax(logits.reshape(b, -1), dim=1).reshape(b, GRID, GRID)
    g = (torch.arange(GRID, dtype=torch.float32) + 0.5) * tipnet.STRIDE
    return torch.stack([(prob.sum(1) * g).sum(1), (prob.sum(2) * g).sum(1)], dim=1)


def batch_tensors(x, y, idx, augment, rng):
    xb = torch.from_numpy(x[idx].astype(np.float32) / 255.0 - 0.5)
    yb = torch.from_numpy(y[idx].copy())
    if augment:
        flip = torch.from_numpy(rng.random(len(idx)) < 0.5)
        xb[flip] = xb[flip].flip(-1)
        yb[flip, 0] = tipnet.INPUT_PX - yb[flip, 0]
        # Helligkeit/Kontrast leicht variieren (beide Bilder gleich)
        gain = torch.from_numpy(rng.uniform(0.8, 1.2, (len(idx), 1, 1, 1)).astype(np.float32))
        xb = (xb + 0.5) * gain - 0.5
    return xb, yb


def evaluate(model, x, y, classic, batch=256):
    model.eval()
    errors, confs = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            idx = np.arange(i, min(i + batch, len(x)))
            xb, _ = batch_tensors(x, y, idx, False, None)
            logits = model(xb)[:, 0].numpy()
            for k, j in enumerate(idx):
                point, conf = tipnet.decode_heatmap(logits[k])
                errors.append(np.linalg.norm(point - y[j]))
                confs.append(conf)
    errors = np.array(errors) * tipnet.CROP_PX / tipnet.INPUT_PX  # in Kamerapixeln
    has_classic = classic[:, 0] >= 0
    classic_err = np.linalg.norm(classic[has_classic] - y[has_classic], axis=1) * tipnet.CROP_PX / tipnet.INPUT_PX
    return {
        "net_median_px": float(np.median(errors)),
        "net_p90_px": float(np.percentile(errors, 90)),
        "net_within5px": float((errors <= 5).mean()),
        "classic_median_px": float(np.median(classic_err)) if len(classic_err) else None,
        "classic_p90_px": float(np.percentile(classic_err, 90)) if len(classic_err) else None,
        "net_on_classic_median_px": float(np.median(errors[has_classic])) if has_classic.any() else None,
        "net_on_classic_p90_px": float(np.percentile(errors[has_classic], 90)) if has_classic.any() else None,
        "confidence_median": float(np.median(confs)),
    }


def export(model, path):
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 6, tipnet.INPUT_PX, tipnet.INPUT_PX)
    torch.onnx.export(model, dummy, str(path), input_names=["input"], output_names=["heatmap"],
                      opset_version=11, do_constant_folding=True, dynamo=False)
    _strip_identity(path)
    print(f"ONNX gespeichert: {path} ({path.stat().st_size / 1024:.0f} KB)")


def _strip_identity(path):
    """Identity-Knoten entfernen (ältere OpenCV-Versionen können sie nicht laden)."""
    import onnx
    model = onnx.load(str(path))
    graph = model.graph
    rename = {}
    for node in list(graph.node):
        if node.op_type == "Identity":
            rename[node.output[0]] = node.input[0]
            graph.node.remove(node)
    for node in graph.node:
        for i, name in enumerate(node.input):
            while name in rename:
                name = rename[name]
            node.input[i] = name
    for out in graph.output:
        if out.name in rename:  # Ausgang darf nicht umbenannt werden
            raise RuntimeError("Identity am Ausgang")
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "tipnet"))
    parser.add_argument("--val", default=None, help="Glob für Validierungsdaten (Standard: letzte 2 Chunks)")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "dartcam" / "models" / "tipnet.onnx"))
    parser.add_argument("--checkpoint", default=str(ROOT / "data" / "tipnet_model.pt"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.val:
        x, y, cl = load(str(Path(args.data) / "*.npz"))
        xv, yv, clv = load(args.val)
    else:
        files = sorted(glob.glob(str(Path(args.data) / "*.npz")))
        x, y, cl = load_list(files[:-2])
        xv, yv, clv = load_list(files[-2:])
    print(f"Training: {len(x)}  Validierung: {len(xv)}", flush=True)

    model = TipNetModel()
    if args.resume and Path(args.checkpoint).exists():
        model.load_state_dict(torch.load(args.checkpoint))
    print(f"Parameter: {sum(p.numel() for p in model.parameters()) / 1e3:.0f} k", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(x) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(0)
    best = None
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(x))
        started, total = time.time(), 0.0
        for i in range(0, len(order), args.batch):
            idx = np.sort(order[i:i + args.batch])
            xb, yb = batch_tensors(x, y, idx, True, rng)
            logits = model(xb)[:, 0]
            logp = F.log_softmax(logits.reshape(len(idx), -1), dim=1)
            loss = -(targets(yb) * logp).sum(1).mean()
            loss = loss + 0.02 * (soft_argmax(logits) - yb).abs().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(idx)
        metrics = evaluate(model, xv, yv, clv)
        print(f"Epoche {epoch + 1}/{args.epochs}  loss {total / len(x):.3f}  {time.time() - started:.0f}s  "
              + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items() if v is not None), flush=True)
        if best is None or metrics["net_p90_px"] < best:
            best = metrics["net_p90_px"]
            Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.checkpoint)
    model.load_state_dict(torch.load(args.checkpoint))
    export(model, Path(args.out))


def load_list(files):
    """Chunks zusammenlegen. Die Bilder (x) landen in einer .npy-Datei neben den Daten und werden
    per memmap gelesen: 60k Beispiele sind ~6 GB, so passt das auch bei wenig freiem RAM."""
    files = list(files)
    shapes = []
    for f in files:
        with np.load(f) as d:
            shapes.append(d["y"].shape[0])
            sample_shape, dtype = d["x"].shape[1:], d["x"].dtype
    cache = Path(files[0]).parent / ("_cache_" + hashlib.md5("|".join(files).encode()).hexdigest()[:10] + ".npy")
    total = sum(shapes)
    ready = cache.exists() and np.load(cache, mmap_mode="r").shape == (total, *sample_shape)
    x = np.lib.format.open_memmap(cache, mode="r" if ready else "w+", dtype=dtype, shape=(total, *sample_shape))
    ys, cl, pos = [], [], 0
    for f, n in zip(files, shapes):
        with np.load(f) as d:
            if not ready:
                x[pos:pos + n] = d["x"]
            ys.append(d["y"])
            cl.append(d["classic"])
        pos += n
    if not ready:
        x.flush()
    return x, np.concatenate(ys), np.concatenate(cl)


if __name__ == "__main__":
    main()
