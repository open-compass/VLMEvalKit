"""RAD data tooling: MEVA/VIRAT converters, ffmpeg frame extraction, TSV builder (new file; RAD).

  python scripts/iris/convert.py convert virat --annotations-dir ... --out frames.json --stride 30
  python scripts/iris/convert.py extract --annotations frames.json --videos-dir ... --data-root ...
  python scripts/iris/convert.py build-tsv --track t1 --data virat --annotations frames.json --dataset-name RAD_POPE_VIRAT
"""
from __future__ import annotations
import argparse, json, sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="iris-convert")
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("convert", help="MEVA / VIRAT annotations -> normalised frames JSON (docs/iris/DATASETS.md)")
    c.add_argument("dataset", choices=["virat", "meva"])
    c.add_argument("--annotations-dir", required=True); c.add_argument("--out", required=True)
    c.add_argument("--stride", type=int, required=True, help="keep every Nth video frame (fps unverified: choose explicitly)")
    c.add_argument("--min-box-area", type=int, default=0)
    c.add_argument("--hard-negatives", help="JSON {frame_id: [{label, tag, box}]}")
    c.add_argument("--ext", default="jpg")
    e = sp.add_parser("extract", help="extract sampled frames from videos with ffmpeg")
    e.add_argument("--annotations", required=True); e.add_argument("--videos-dir", required=True)
    e.add_argument("--data-root", required=True, help="outside the repo; same as $IRIS_DATA_ROOT at run time")
    b = sp.add_parser("build-tsv", help="run a track builder and write $LMUData/<DATASET_NAME>.tsv")
    b.add_argument("--track", required=True, choices=["t1", "t2", "t5", "t6", "t7", "t8"])
    b.add_argument("--data", required=True, help="fixtures | meva | virat | ...")
    b.add_argument("--dataset-name", required=True, help="e.g. RAD_POPE_VIRAT")
    b.add_argument("--annotations"); b.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        from vlmeval.iris.data import common, virat, meva
        mod = {"virat": virat, "meva": meva}[a.dataset]
        doc = mod.convert(a.annotations_dir, stride=a.stride, min_box_area=a.min_box_area, ext=a.ext)
        if a.hard_negatives:
            common.merge_hard_negatives(doc, json.loads(open(a.hard_negatives).read()))
        common.write_doc(doc, a.out)
        print(f"wrote {a.out}: {len(doc['frames'])} frames; stats {doc['meta']['stats']}")
        return 0
    if a.cmd == "extract":
        from vlmeval.iris.data import common, extract
        meta, frames = common.read_doc(a.annotations)
        n = extract.extract_doc({"meta": meta, "frames": frames}, videos_dir=a.videos_dir, data_root=a.data_root)
        print(f"extracted {n} frames under {a.data_root}")
        return 0
    from vlmeval.iris.data.tsv import build_tsv
    out = build_tsv(a.track, a.data, a.dataset_name, seed=a.seed, annotations=a.annotations)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
