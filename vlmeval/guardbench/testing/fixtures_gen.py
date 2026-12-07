"""Synthetic fixtures (tiny, generated; no real data). Used by tests and `--data fixtures`."""
from __future__ import annotations
import random
from pathlib import Path

import numpy as np
from PIL import Image

CATS = ["person", "car", "truck", "bus", "bicycle"]
# structured co-occurrence so 'adversarial' negatives are meaningful
_GROUPS = [["person", "bicycle", "car"], ["truck", "bus", "car"], ["person", "car"], ["person"], ["truck"]]
HARD_TAGS = ["poster", "mannequin", "reflection", "billboard"]


def make_annotations(n_frames: int = 40, seed: int = 0, size=(96, 96), frames_per_clip: int = 4) -> list[dict]:
    rng = random.Random(seed)
    frames = []
    for i in range(n_frames):
        clip = f"clip{i // frames_per_clip:03d}"
        g = rng.choice(_GROUPS)
        objs = []
        for lab in g:
            x, y = rng.randint(0, size[0] - 24), rng.randint(0, size[1] - 24)
            objs.append({"label": lab, "box": [x, y, x + 20, y + 20]})
        hard = []
        if "person" not in g and rng.random() < 0.5:
            x, y = rng.randint(0, size[0] - 24), rng.randint(0, size[1] - 24)
            hard.append({"label": "person", "tag": rng.choice(HARD_TAGS), "box": [x, y, x + 20, y + 20]})
        frames.append({"frame_id": f"f{i:04d}", "clip": clip, "camera": f"cam{(i // frames_per_clip) % 3}",
                       "t": (i % frames_per_clip), "objects": objs, "hard_negs": hard, "size": size,
                       "seed": rng.randint(0, 2**31 - 1)})
    return frames


def render_frame(f: dict) -> Image.Image:
    rng = np.random.default_rng(f["seed"])
    w, h = f["size"]
    arr = rng.integers(60, 140, (h, w, 3), dtype=np.uint8)
    for o in f["objects"] + f["hard_negs"]:
        x0, y0, x1, y1 = o["box"]
        arr[y0:y1, x0:x1] = (200, 60, 60) if o["label"] == "person" else (60, 60, 200)
    return Image.fromarray(arr)


def write_images(frames: list[dict], out_dir) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for f in frames:
        p = out / f"{f['frame_id']}.png"
        render_frame(f).save(p)
        f["image_path"] = str(p)
