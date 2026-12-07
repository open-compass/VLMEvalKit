"""Optional access to the knowledge graph (single source of truth). Path from $GUARD_KG."""
from __future__ import annotations
import json
import os
from pathlib import Path

ENV = "GUARD_KG"


def kg_path() -> Path:
    if os.environ.get(ENV):
        return Path(os.environ[ENV])
    # the checkout is expected next to the KG: <root>/{<this repo>,kg}
    return Path(__file__).resolve().parents[3] / "kg" / "graph.json"


def load_nodes() -> dict[str, dict] | None:
    p = kg_path()
    if not p.exists():
        return None
    return {n["id"]: n for n in json.loads(p.read_text())["nodes"]}
