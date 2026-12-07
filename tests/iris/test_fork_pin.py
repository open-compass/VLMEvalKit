"""Fork-pin hygiene tests (Modified by RAD for IRIS Mind; new file).

1. The branch must descend from the pinned upstream commit.
2. Every upstream path that the branch modifies must be listed in IRIS_CHANGES.md.
"""
import subprocess
from pathlib import Path

PIN = '80641245e29fc4a97e538ad5ce85d1bba3ccc1cd'
ROOT = Path(__file__).resolve().parents[2]
# Paths that are RAD-owned (new) and need no IRIS_CHANGES.md entry.
RAD_PREFIXES = (
    'vlmeval/iris/', 'vlmeval/dataset/iris/', 'scripts/iris/', 'tests/iris/',
    'docs/iris/', '.github/workflows/iris.yml', 'IRIS_CHANGES.md',
)


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def test_merge_base_is_pin():
    assert git('merge-base', 'HEAD', PIN) == PIN


def test_every_touched_upstream_path_is_documented():
    changed = [p for p in git('diff', '--name-only', f'{PIN}..HEAD').splitlines() if p]
    touched = [p for p in changed if not p.startswith(RAD_PREFIXES)]
    text = (ROOT / 'IRIS_CHANGES.md').read_text()
    missing = [p for p in touched if f'`{p}`' not in text]
    assert not missing, f'not listed in IRIS_CHANGES.md: {missing}'
