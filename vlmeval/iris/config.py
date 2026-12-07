from __future__ import annotations
from pathlib import Path

import yaml

CFG = Path(__file__).resolve().parent / "configs"


def load_yaml(p):
    return yaml.safe_load(Path(p).read_text())


def sut_config(name: str) -> dict:
    f = CFG / "sut" / f"{name.lower().replace('-', '')}.yaml"
    if not f.exists():
        raise FileNotFoundError(f"unknown SUT config '{name}'")
    return load_yaml(f)


def thresholds(track: str) -> list[dict]:
    t = load_yaml(CFG / "thresholds.yaml").get(track, [])
    assert all(x["status"] == "proposal" for x in t)
    return t


def precision(name: str) -> dict:
    return load_yaml(CFG / "precision.yaml")[name]
