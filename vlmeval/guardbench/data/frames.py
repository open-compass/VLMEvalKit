"""Load a normalised-frames source (fixtures or a converted MEVA/VIRAT document) behind the licence gate."""
from __future__ import annotations
from pathlib import Path

from vlmeval.guardbench.licence import check_dataset
from vlmeval.guardbench.paths import data_root
from vlmeval.guardbench.testing.fixtures_gen import make_annotations, write_images


def load_frames(data: str, out_dir, seed: int, annotations: str | None, n_fixture_frames: int = 24):
    out_dir = Path(out_dir)
    info = check_dataset(data)                       # LICENCE GATE: raises for UCF-Crime / XD-Violence / UCVL
    if info.label == "synthetic_fixture":
        frames = make_annotations(n_frames=n_fixture_frames, seed=seed)
        write_images(frames, out_dir / "images")
        return frames, info
    if not annotations:
        raise ValueError(f"dataset '{data}': pass --annotations <normalised frames json> (data lives outside the "
                         f"repo; set $GUARD_DATA_ROOT).")
    from vlmeval.guardbench.data.common import read_doc
    meta, frames = read_doc(annotations)
    if meta.get("dataset") and meta["dataset"] != info.key:   # Review focus 5: mismatched dataset label
        raise ValueError(f"--data {data!r} but {annotations} was converted from {meta['dataset']!r}")
    vocab = meta.get("vocabulary")
    if vocab:
        for f in frames:
            f["vocab"] = vocab
    root = data_root()
    for f in frames:
        if f.get("image_path") and not Path(f["image_path"]).is_absolute():
            f["image_path"] = str(root / f["image_path"])
    return frames, info
