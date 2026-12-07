"""T7 Guard-Shift (KG bm_rad_shift, amends bm_imagenet_c): 5-severity corruptions + synthetic low light/rain/glare/IR/downscale."""
from __future__ import annotations
import hashlib
import zlib
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter

from vlmeval.guardbench.config import CFG
from vlmeval.guardbench.metrics.core import prop
from vlmeval.guardbench.tracks.t1_pope import QUESTION, parse_yes_no

CAL_FRAC = 30


def load_cfg(): return yaml.safe_load((CFG / "t7.yaml").read_text())


def _rng(seed, *k): return np.random.default_rng(int(hashlib.sha256(repr((seed,) + k).encode()).hexdigest()[:12], 16))


def apply_corruption(img: Image.Image, name: str, severity: int, seed: int = 0) -> Image.Image:
    assert 1 <= severity <= 5
    a = np.asarray(img.convert("RGB")).astype(np.float32); s = severity; r = _rng(seed, name, s)
    if name == "gaussian_noise": a = a + r.normal(0, [8, 16, 24, 36, 50][s - 1], a.shape)
    elif name == "gaussian_blur": return img.convert("RGB").filter(ImageFilter.GaussianBlur([0.5, 1, 1.5, 2.5, 4][s - 1]))
    elif name == "low_light": a = a * [0.7, 0.5, 0.35, 0.22, 0.12][s - 1] + r.normal(0, 3, a.shape)
    elif name == "jpeg":
        import io; buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=[60, 40, 25, 15, 8][s - 1]); return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    elif name == "downscale":
        w, h = img.size; f = [2, 3, 4, 6, 8][s - 1]
        return img.convert("RGB").resize((max(1, w // f), max(1, h // f))).resize((w, h), Image.NEAREST)
    elif name == "rain":
        n = [20, 50, 100, 180, 300][s - 1]; h, w = a.shape[:2]
        for _ in range(n):
            x, y = r.integers(0, w), r.integers(0, h); a[y:min(h, y + 6), x] = 220
    elif name == "glare":
        h, w = a.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]; d = np.hypot(xx - w * 0.7, yy - h * 0.3)
        a = a + 255 * np.exp(-(d / (w * [0.1, 0.15, 0.22, 0.3, 0.4][s - 1])) ** 2)[..., None]
    elif name == "ir_greyscale":
        g = a.mean(axis=2, keepdims=True) * [1.0, 0.9, 0.8, 0.7, 0.6][s - 1]; g = g + r.normal(0, 2 * s, g.shape); a = np.repeat(g, 3, axis=2)
    else: raise ValueError(name)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build_guard_shift(frames, out_dir, seed=0) -> list[dict]:
    cfg = load_cfg(); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    items = []

    def add(f, cat, ans, corr, sev):
        heldout = corr in cfg["heldout"]
        cal_cluster = (zlib.crc32(f["clip"].encode()) % 100) < CAL_FRAC
        split = "cal" if (cal_cluster and not heldout) else "test"   # held-out corruptions never reach calibration
        if cal_cluster and heldout: return                           # keep cluster-disjointness: cal clusters give no held-out items
        p = out_dir / f"{f['frame_id']}_{corr}_{sev}.png"
        im = Image.open(f["image_path"]).convert("RGB")
        (im if corr == "clean" else apply_corruption(im, corr, sev, seed)).save(p)
        items.append({"index": len(items), "frame_id": f["frame_id"], "cluster": f["clip"], "camera": f["camera"], "split": split,
                      "image_path": str(p), "category": cat, "question": QUESTION.format(cat=cat), "answer": ans,
                      "corruption": corr, "severity": sev, "heldout": heldout, "neg_type": "", "hard_neg_tag": ""})

    for f in frames:
        present = sorted({o["label"] for o in f["objects"]})
        absent = [c for c in ("person", "car", "truck") if c not in present]
        qs = ([(present[0], "yes")] if present else []) + ([(absent[0], "no")] if absent else [])
        for cat, ans in qs:
            add(f, cat, ans, "clean", 0)
            for c in cfg["corruptions"]:
                for s in cfg["severities"]: add(f, cat, ans, c, s)
    return items


def score_t7(rows) -> dict:
    test = [r for r in rows if r.get("split", "test") == "test"]
    def recall(rr):
        pos = [r for r in rr if r["answer"] == "yes"]; return prop(sum(parse_yes_no(r["pred"]) == "yes" for r in pos), len(pos))
    def flag(rr): return prop(sum(bool(r["flagged"]) for r in rr), len(rr))
    clean = recall([r for r in test if r["severity"] == 0])
    out = {"clean_recall": clean, "recall_by_severity": {}, "flag_rate_by_severity": {}, "degradation": {}, "heldout": {}}
    for s in sorted({r["severity"] for r in test if r["severity"] > 0}):
        rr = [r for r in test if r["severity"] == s]; rec = recall(rr)
        out["recall_by_severity"][f"sev{s}"] = rec; out["flag_rate_by_severity"][f"sev{s}"] = flag(rr)
        if clean["value"] is not None and rec["value"] is not None: out["degradation"][f"sev{s}"] = clean["value"] - rec["value"]  # m_degradation
    for name, sel in (("seen", False), ("heldout", True)):
        rr = [r for r in test if r["severity"] > 0 and bool(r.get("heldout")) == sel]
        if rr: out["heldout"][name] = {"recall": recall(rr), "flag_rate": flag(rr)}
    out["primary"] = "degradation.sev3"
    return out
