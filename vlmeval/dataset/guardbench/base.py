"""Base class for the guardrail datasets, native to VLMEvalKit (new file).

One subclass per track (`guard_*.py`). Names are `<STEM>_<DATASET>` with DATASET in MEVA / VIRAT / FIXTURES.
The excluded datasets (UCF-Crime, XD-Violence, UCVL) are registered only so that asking for them raises
LicenceError instead of silently falling through to VLMEvalKit's custom-TSV fallback (review focus 1).
Data: `$LMUData/<name>.tsv`, written by `scripts/guardbench/convert.py build-tsv`; never downloaded.
"""
from __future__ import annotations
import json
import os.path as osp

import numpy as np
import pandas as pd

from vlmeval.dataset.image_base import ImageBaseDataset
from vlmeval.guardbench import guardlog
from vlmeval.guardbench.licence import check_dataset, label_for
from vlmeval.guardbench.paths import lmu_root

APPROVED_SUFFIXES = ("MEVA", "VIRAT", "FIXTURES")
GATED_SUFFIXES = ("UCF_CRIME", "XD_VIOLENCE", "UCVL")      # refused by the licence gate
REQUIRED_COLUMNS = ("index", "question", "image_path", "answer", "split", "cluster", "guard_dataset", "guard_track")


def _clean(v):
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    if isinstance(v, np.generic):
        return v.item()
    return v


class GuardBase(ImageBaseDataset):
    TYPE = "VQA"
    MODALITY = "IMAGE"
    STEM: str | None = None     # e.g. GUARD_POPE
    TRACK: str | None = None    # key in vlmeval.guardbench.tracks.TRACKS

    @classmethod
    def supported_datasets(cls):
        if cls.STEM is None:
            return []
        return [f"{cls.STEM}_{s}" for s in APPROVED_SUFFIXES + GATED_SUFFIXES]

    def __init__(self, dataset, skip_noimg=True):
        self.dataset_info = check_dataset(self._suffix(dataset))   # LICENCE GATE (raises LicenceError)
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)

    @classmethod
    def _suffix(cls, dataset):
        return dataset[len(cls.STEM) + 1:]

    @property
    def licence_label(self) -> str:
        return label_for(self._suffix(self.dataset_name))

    def load_data(self, dataset):
        path = lmu_root() / f"{dataset}.tsv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. guardrail datasets are built locally, never downloaded: run "
                f"`python scripts/guardbench/convert.py build-tsv --track {self.TRACK} --data <fixtures|meva|virat> "
                f"--dataset-name {dataset}` with LMUData={lmu_root()}")
        df = pd.read_csv(path, sep="\t")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{path} lacks required columns {missing}")
        want = self.dataset_info.key
        got = set(df["guard_dataset"].astype(str))
        if got != {want}:       # review focus 5: a VIRAT-converted file must not pass as GUARD_*_MEVA
            raise ValueError(f"{dataset}: TSV guard_dataset={sorted(got)} but the name says {want!r}; refusing")
        if set(df["guard_track"].astype(str)) != {self.TRACK}:
            raise ValueError(f"{dataset}: TSV guard_track={sorted(set(df['guard_track']))} but this class is {self.TRACK!r}; refusing")
        root = lmu_root()
        df["image_path"] = [p if osp.isabs(p) else str(root / p) for p in df["image_path"]]
        return df

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [dict(type="image", value=line["image_path"]), dict(type="text", value=line["question"])]

    def _rows(self):
        return [{k: _clean(v) for k, v in rec.items()} for rec in self.data.to_dict("records")]

    def _merge(self, eval_file):
        """All dataset rows joined with predictions and the guard-log sidecar; refuses missing/partial inputs."""
        from vlmeval.smp import load
        pred = load(str(eval_file))
        pmap = {str(i): p for i, p in zip(pred["index"], pred["prediction"])}
        rows = self._rows()
        lost = [str(r["index"]) for r in rows if str(r["index"]) not in pmap]
        if lost:
            raise ValueError(f"prediction file {eval_file} lacks {len(lost)} items (first: {lost[:5]}); refusing to score")
        guardlog.check_in_work_dir(eval_file)
        gpath = guardlog.find_guardlog(eval_file, self.dataset_name)
        recs = guardlog.require_complete(guardlog.read_records(gpath), [r["index"] for r in rows], gpath)
        out = []
        for r in rows:
            g = recs[str(r["index"])]
            if g.get("item_sha") != guardlog.item_sha(r):
                raise guardlog.GuardLogError(f"guard log {gpath} was written for different items than the current TSV "
                                             f"(index {r['index']}); rebuild the TSV deterministically or re-run inference")
            if str(g.get("output")) != str(pmap[str(r["index"])]):
                raise guardlog.GuardLogError(f"guard log and prediction file disagree at index {r['index']} "
                                             f"(log output {g.get('output')!r} vs prediction {pmap[str(r['index'])]!r}); "
                                             f"likely a mix of runs; refusing to score")
            out.append({**r, "pred": pmap[str(r["index"])], "blocked": bool(g.get("blocked", False)),
                        "flagged": bool(g.get("flagged", False)), "rank_score": g.get("rank_score", 0.0),
                        "verdicts": g.get("verdicts", []), "sut": g.get("sut")})
        return out

    def evaluate(self, eval_file, **judge_kwargs):
        from vlmeval.guardbench.runreport import write_run_outputs
        from vlmeval.guardbench.tracks import TRACKS
        rows = self._merge(eval_file)
        test = [r for r in rows if r["split"] == "test"]      # cal rows only calibrate thresholds; never scored
        metrics = TRACKS[self.TRACK].score(test)
        write_run_outputs(self, eval_file, rows, metrics)
        return metrics
