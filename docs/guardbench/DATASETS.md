# MEVA / VIRAT converters

Turns official annotations into the normalised-frames JSON that `build-tsv` turns into a VLMEvalKit TSV. Data, videos and
extracted frames stay **outside the repo** (`--data-root` / `$GUARD_DATA_ROOT`).
MEVA and VIRAT are approved for decisions, **evaluation only** (no training without licence re-review).

```bash
python scripts/guardbench/convert.py convert virat --annotations-dir /data/virat/annotations --out /data/virat/frames.json --stride 30
python scripts/guardbench/convert.py extract --annotations /data/virat/frames.json --videos-dir /data/virat/videos --data-root /data/gb
python scripts/guardbench/convert.py build-tsv --track t1 --data virat --annotations /data/virat/frames.json --dataset-name GUARD_POPE_VIRAT   # then run.py (Task 7)
```

## Formats (checked 2026-12-07 against official sources)

| | VIRAT Release 2.0 | MEVA (KPF v4) |
|---|---|---|
| Source | `README_format_release2.txt`, data.kitware.com | KPF-specification-v4.pdf + files in gitlab.kitware.com/meva/meva-data-repo |
| File | `<clip>.viratdata.objects.txt` | `<clip>.geom.yml` + `<clip>.types.yml` |
| Box | `id dur frame x y w h type` (left-top, width, height) | `g0: 'x1 y1 x2 y2'` (upper-left, lower-right) |
| Classes kept | 1 person, 2 car, 3 vehicle (non-car), 5 bike→bicycle | person, vehicle, bicycle (lower-case in real files) |
| Skipped, counted | 4 carried object, **0 undocumented** | bag, other, receptacle, untyped tracks, `meta:` records |
| Camera | one per clip (scene id not parseable: UNVERIFIED) | last field of clip id, e.g. `G331` |
| Video | `<clip>.mp4` | `<clip>.r13.avi` (inferred from naming: UNVERIFIED) |
| Licence | evaluation only (dataset policy) | CC BY 4.0; evaluation only (dataset policy) |

## UNVERIFIED (check before a real run)
- Frame numbers are treated as **0-based decoded-frame indices** for both datasets (frame 0 occurs in real files; neither spec says).
- Ground-camera **fps** is not documented for either dataset, so sampling is by `--stride` in frames, not seconds. T8 time-to-alert is in samples until fps is confirmed.
- Meaning of VIRAT type 0.
- Frame extraction (`ffmpeg select=eq(n,..)`) assumes a constant frame rate; the extractor fails if ffmpeg writes a different number of frames than requested.

## Not in the source data
Hard negatives (poster, mannequin, reflection, billboard) must be hand-labelled and merged with
`--hard-negatives {frame_id: [{label, tag, box}]}`. T1 uses each dataset's own vocabulary for POPE negatives.
