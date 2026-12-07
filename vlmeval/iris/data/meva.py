"""MEVA (KPF YAML) -> normalised frames.

Format (KPF spec v4 + real files in gitlab.kitware.com/meva/meva-data-repo; checked 2026-12-07,
see docs/DATASETS.md):
  <clip>.geom.yml   - {'geom': {'g0': 'x1 y1 x2 y2', 'id0': det, 'id1': track, 'keyframe': bool, 'ts0': frame}}
  <clip>.types.yml  - {'types': {'cset3': {'person': 1.0}, 'id1': track}}
  `meta:` records may appear in either file and are skipped.
Clip id = date.start.end.site.camera; video = clip + '.r13.avi' (inferred from naming, UNVERIFIED).
ts0 treated as a 0-based video frame index: UNVERIFIED (ts0 = 0 occurs in real files).
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path

import yaml

from . import common

LABEL_MAP = {"person": "person", "vehicle": "vehicle", "bicycle": "bicycle"}  # bag, other, receptacle skipped
VOCAB = ["person", "vehicle", "bicycle"]
VIDEO_SUFFIX = ".r13.avi"


def _records(path):
    data = yaml.safe_load(Path(path).read_text()) or []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a YAML list of KPF records")
    return data


def parse_clip(geom_path, types_path) -> tuple[dict[int, list], dict]:
    meta = 0
    types: dict[int, str] = {}
    for r in _records(types_path):
        if "meta" in r:
            meta += 1; continue
        t = r["types"]
        cset = t.get("cset3") or {}
        types[int(t["id1"])] = max(cset, key=cset.get).lower() if cset else "<untyped>"
    boxes: dict[int, list] = {}
    skipped = Counter()
    seen_skip = set()
    for r in _records(geom_path):
        if "meta" in r:
            meta += 1; continue
        g = r["geom"]
        tid = int(g["id1"])
        label = LABEL_MAP.get(types.get(tid, "<untyped>"))
        if label is None:
            if tid not in seen_skip:  # count skipped tracks, not boxes
                skipped[types.get(tid, "<untyped>")] += 1; seen_skip.add(tid)
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in str(g["g0"]).split())
        boxes.setdefault(int(g["ts0"]), []).append({"label": label, "box": [x1, y1, x2, y2], "track": str(tid)})
    return boxes, {"skipped_by_type": dict(skipped), "meta_records": meta,
                   "boxes_kept": sum(len(v) for v in boxes.values())}


def camera_of(clip: str) -> str:
    parts = clip.split(".")
    return parts[-1] if len(parts) >= 5 else clip


def convert(annotations_dir, *, stride: int, min_box_area: int = 0, ext: str = "jpg") -> dict:
    geoms = sorted(Path(annotations_dir).rglob("*.geom.yml"))
    if not geoms:
        raise FileNotFoundError(f"no *.geom.yml files under {annotations_dir}")
    doc = common.new_doc("meva", VOCAB, "MEVA KPF geom.yml + types.yml",
                         {"stride": stride, "min_box_area": min_box_area, "frame_base": "0 (UNVERIFIED)"})
    for g in geoms:
        clip = g.name[: -len(".geom.yml")]
        t = g.with_name(clip + ".types.yml")
        if not t.exists():
            raise FileNotFoundError(f"{t} missing (needed to know which tracks are people or vehicles)")
        boxes, stats = parse_clip(g, t)
        common.merge_stats(doc, stats)
        common.add_clip(doc, clip=clip, camera=camera_of(clip), video=clip + VIDEO_SUFFIX, boxes_by_frame=boxes,
                        stride=stride, min_box_area=min_box_area, ext=ext)
    return doc
