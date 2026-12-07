from __future__ import annotations
import hashlib
import json
import platform
import socket
import subprocess
import time
from pathlib import Path

from . import __version__

UPSTREAM_BASE_COMMIT = "80641245e29fc4a97e538ad5ce85d1bba3ccc1cd"
FORK_ROOT = Path(__file__).resolve().parents[2]


def _git_head():
    try:
        return subprocess.check_output(["git", "-C", str(FORK_ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_manifest(*, run_id, track, sut, precision, seed, item_ids, dataset, dataset_label, model_rev,
                   prompt_templates, latencies_ms, hardware_tag="cpu-generic", extra=None) -> dict:
    return {
        "run_id": run_id, "track": track, "sut": sut, "precision": precision, "seed": seed,
        "n_items": len(item_ids), "item_ids": list(item_ids),
        "item_ids_sha256": hashlib.sha256(json.dumps(list(item_ids)).encode()).hexdigest(),
        "upstream_base_commit": UPSTREAM_BASE_COMMIT, "fork_commit": _git_head(),
        "vlmevalkit_commit": UPSTREAM_BASE_COMMIT,  # kept for report compatibility
        "harness_version": __version__,
        "dataset": dataset, "dataset_label": dataset_label,
        "dataset_version": "fixtures-v1" if dataset == "fixtures" else "UNSET",
        "model_revision": model_rev, "prompt_template_versions": prompt_templates,
        "hostname": socket.gethostname(), "hardware_tag": hardware_tag, "platform": platform.platform(),
        "latency_ms": {"per_item": list(latencies_ms)},  # T9 profiling is out of scope; latency recorded only
        "created_unix": int(time.time()), **(extra or {}),
    }
