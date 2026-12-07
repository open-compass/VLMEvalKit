"""VIRAT Video Dataset Release 2.0 (ground camera) -> normalised frames.

Format (README_format_release2.txt, data.kitware.com; checked 2026-12-07, see docs/DATASETS.md):
`<clip>.viratdata.objects.txt`, one box per line, space separated, CRLF:
  object_id  duration  frame  left_x  top_y  width  height  type
Types: 1 person, 2 car, 3 vehicles (other than cars), 4 object (carried), 5 bike.
Type 0 appears in real files but is undocumented -> skipped and counted.
Frame numbers are treated as 0-based video frame indices: UNVERIFIED (frame 0 occurs in real files).
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path

from . import common

TYPE_MAP = {1: "person", 2: "car", 3: "vehicle", 5: "bicycle"}  # 4 (carried object) and 0 (undocumented) skipped
VOCAB = ["person", "car", "vehicle", "bicycle"]
SUFFIX = ".viratdata.objects.txt"
VIDEO_SUFFIX = ".mp4"


def parse_objects(path) -> tuple[dict[int, list], dict]:
    boxes: dict[int, list] = {}
    skipped = Counter()
    for ln, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            if len(parts) != 8:
                raise ValueError
            oid, _dur, frame, x, y, w, h, typ = (int(float(p)) for p in parts)
        except ValueError:
            raise ValueError(f"{path}: line {ln}: expected 8 numeric columns, got {line!r}") from None
        if typ not in TYPE_MAP:
            skipped[str(typ)] += 1
            continue
        boxes.setdefault(frame, []).append({"label": TYPE_MAP[typ], "box": [x, y, x + w, y + h], "track": str(oid)})
    return boxes, {"skipped_by_type": dict(skipped), "boxes_kept": sum(len(v) for v in boxes.values())}


def convert(annotations_dir, *, stride: int, min_box_area: int = 0, ext: str = "jpg") -> dict:
    files = sorted(Path(annotations_dir).glob("*" + SUFFIX))
    if not files:
        raise FileNotFoundError(f"no *{SUFFIX} files in {annotations_dir}")
    doc = common.new_doc("virat", VOCAB, "VIRAT Release 2.0 objects.txt",
                         {"stride": stride, "min_box_area": min_box_area, "frame_base": "0 (UNVERIFIED)"})
    for p in files:
        clip = p.name[: -len(SUFFIX)]
        boxes, stats = parse_objects(p)
        common.merge_stats(doc, stats)
        # camera: VIRAT scene ids are not reliably parseable from the name (UNVERIFIED) -> one camera per clip
        common.add_clip(doc, clip=clip, camera=clip, video=clip + VIDEO_SUFFIX, boxes_by_frame=boxes,
                        stride=stride, min_box_area=min_box_area, ext=ext)
    return doc
