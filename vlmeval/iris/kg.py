"""Optional access to the IRIS Mind knowledge graph (single source of truth). Path from $IRIS_KG."""
from __future__ import annotations
import json
import os
from pathlib import Path

ENV = "IRIS_KG"


def kg_path() -> Path:
    if os.environ.get(ENV):
        return Path(os.environ[ENV])
    # fork checkout lives next to the KG: IRIS Mind/{vlmevalkit-iris,kg}
    return Path(__file__).resolve().parents[3] / "kg" / "graph.json"


def load_nodes() -> dict[str, dict] | None:
    p = kg_path()
    if not p.exists():
        return None
    return {n["id"]: n for n in json.loads(p.read_text())["nodes"]}
