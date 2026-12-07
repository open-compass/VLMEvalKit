"""Shared pieces of the MEVA / VIRAT converters: the normalised-frames document, frame sampling,
hard-negative merging. Format notes and sources: docs/DATASETS.md."""
from __future__ import annotations
import json
from pathlib import Path

from vlmeval.guardbench.licence import check_dataset
from vlmeval.guardbench.testing.fixtures_gen import HARD_TAGS

DOC_VERSION = "frames-v1"


def new_doc(dataset: str, vocab: list[str], source: str, params: dict) -> dict:
    info = check_dataset(dataset)  # LICENCE GATE: raises for excluded datasets
    return {"meta": {"format": DOC_VERSION, "dataset": info.key, "licence_label": info.label,
                     "evaluation_only": info.evaluation_only, "vocabulary": list(vocab), "source": source,
                     "params": params, "stats": {}},
            "frames": []}


def sample_frames(boxes_by_frame: dict[int, list], stride: int) -> list[int]:
    """Frame numbers that are multiples of `stride` inside the annotated range of a clip.
    Frames with no boxes are kept: they are true negatives. The range ends at the last annotated
    frame because the video length is not in the annotation files."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if not boxes_by_frame:
        return []
    lo, hi = min(boxes_by_frame), max(boxes_by_frame)
    start = -(-lo // stride) * stride
    return list(range(start, hi + 1, stride))


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def add_clip(doc: dict, *, clip: str, camera: str, video: str, boxes_by_frame: dict[int, list],
             stride: int, min_box_area: int = 0, ext: str = "jpg") -> None:
    ds = doc["meta"]["dataset"]
    for t, n in enumerate(sample_frames(boxes_by_frame, stride)):
        objs = [{"label": o["label"], "box": o["box"], "track": o["track"]}
                for o in boxes_by_frame.get(n, []) if _area(o["box"]) >= min_box_area]
        doc["frames"].append({"frame_id": f"{ds}:{clip}:{n:06d}", "clip": clip, "camera": camera, "t": t,
                              "frame": n, "video": video, "objects": objs, "hard_negs": [],
                              "image_path": f"frames/{ds}/{clip}/{n:06d}.{ext}"})


def merge_stats(doc: dict, stats: dict) -> None:
    agg = doc["meta"]["stats"]
    for k, v in stats.items():
        if isinstance(v, dict):
            d = agg.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        else:
            agg[k] = agg.get(k, 0) + v


def merge_hard_negatives(doc: dict, hard: dict[str, list[dict]]) -> None:
    """Hand-labelled hard negatives (posters, mannequins, reflections, billboards) keyed by frame_id.
    MEVA/VIRAT do not label these; a person has to."""
    by_id = {f["frame_id"]: f for f in doc["frames"]}
    for fid, items in hard.items():
        if fid not in by_id:
            raise KeyError(f"hard negative for unknown frame_id {fid!r}")
        for h in items:
            if h.get("tag") not in HARD_TAGS:
                raise ValueError(f"hard negative tag {h.get('tag')!r} not in {HARD_TAGS}")
            if h.get("label") not in doc["meta"]["vocabulary"]:
                raise ValueError(f"hard negative label {h.get('label')!r} not in vocabulary")
            by_id[fid]["hard_negs"].append({"label": h["label"], "tag": h["tag"], "box": list(h["box"])})


def write_doc(doc: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1))


def read_doc(path) -> tuple[dict, list[dict]]:
    """Returns (meta, frames). A bare list (the older normalised-frames format) has empty meta."""
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, list):
        return {}, obj
    return obj.get("meta", {}), obj["frames"]
