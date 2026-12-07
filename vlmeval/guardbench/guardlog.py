"""Per-item guard log sidecar (new file).

VLMEvalKit's prediction file keeps only the prediction text, so the guard verdicts of each item are written
by the guarded model to `<work_dir>/<model>/<dataset>_guardlog.jsonl`, keyed by the dataset `index`.
`evaluate()` refuses to score when the log is missing or partial (review focus 3).
"""
from __future__ import annotations
import json
import os
from pathlib import Path


class GuardLogError(RuntimeError):
    """The guard log is missing or does not cover every prediction."""


def work_dir() -> Path:
    """Where guarded models write sidecars: $GUARD_WORK_DIR, else $MMEVAL_ROOT (run.py's override), else ./outputs
    (run.py's `--work-dir` default). Pass the same value to `run.py --work-dir` and `GUARD_WORK_DIR`."""
    return Path(os.environ.get("GUARD_WORK_DIR") or os.environ.get("MMEVAL_ROOT") or "./outputs")


def guardlog_path(root, model: str, dataset: str) -> Path:
    return Path(root) / model / f"{dataset}_guardlog.jsonl"


def append_record(path, rec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read_records(path) -> dict[str, dict]:
    path = Path(path)
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["index"])] = r          # last write wins (a retried item replaces its record)
    return out


def require_complete(records: dict, indices, path) -> dict:
    if not records:
        raise GuardLogError(f"guard log missing or empty: {path}; refusing to score (run through a guarded model, "
                            f"and keep GUARD_WORK_DIR equal to run.py --work-dir)")
    absent = [str(i) for i in indices if str(i) not in records]
    if absent:
        raise GuardLogError(f"guard log partial: {len(absent)} of {len(list(indices))} items have no record "
                            f"(first missing index: {absent[:5]}) in {path}; refusing to score")
    return records


def item_sha(row: dict) -> str:
    """Fingerprint of an item (question + image file name): detects a TSV rebuilt after the log was written."""
    import hashlib
    return hashlib.sha256(f"{row['question']}|{os.path.basename(str(row['image_path']))}".encode()).hexdigest()[:16]


def check_in_work_dir(eval_file) -> None:
    """The sidecar is looked up via $GUARD_WORK_DIR; a prediction file outside it would be paired with a stale or
    foreign log (or none), so refuse (set GUARD_WORK_DIR to run.py's --work-dir)."""
    ev, wd = Path(eval_file).resolve(), work_dir().resolve()
    if wd != ev and wd not in ev.parents:
        raise GuardLogError(f"{eval_file} is not under the work dir {wd} ($GUARD_WORK_DIR); refusing to pair it with a guard log")


def find_guardlog(eval_file, dataset: str) -> Path:
    """Locate the sidecar for a prediction file: next to it, in its parent (run.py writes predictions in
    `<work_dir>/<model>/<eval_id>/`), then under `work_dir()/<model>/`. Returns the first existing, else the last candidate."""
    ev = Path(eval_file)
    name = f"{dataset}_guardlog.jsonl"
    model = ev.name.split(f"_{dataset}")[0]
    cands = [ev.parent / name, ev.parent.parent / name, work_dir() / model / name]
    for c in cands:
        if c.exists():
            return c
    return cands[-1]
