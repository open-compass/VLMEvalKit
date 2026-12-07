"""Build the VLMEvalKit TSV ($LMUData/<DATASET_NAME>.tsv) for a guardrail dataset from a track builder."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

from vlmeval.guardbench.data.frames import load_frames
from vlmeval.guardbench.paths import lmu_root
from vlmeval.guardbench.tracks import TRACKS
from vlmeval.guardbench.tracks.t2_signs import split_of


def _rel(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)   # outside $LMUData (e.g. real frames under $GUARD_DATA_ROOT): keep absolute


def build_tsv(track: str, data: str, dataset_name: str, seed: int = 0, annotations: str | None = None,
              n_fixture_frames: int = 24) -> Path:
    root = lmu_root()
    work = root / "images" / dataset_name
    frames, info = load_frames(data, work / "frames", seed, annotations, n_fixture_frames)
    items = TRACKS[track].build(frames, work / "items", seed)
    for it in items:
        it.setdefault("split", split_of(it["cluster"]))
        it["guard_dataset"], it["guard_track"] = info.key, track
        it["image_path"] = _rel(it["image_path"], root)
        for k, v in list(it.items()):
            if isinstance(v, (list, dict)):
                it[k] = json.dumps(v)
    df = pd.DataFrame(items)
    out = root / f"{dataset_name}.tsv"
    df.to_csv(out, sep="\t", index=False)
    return out
