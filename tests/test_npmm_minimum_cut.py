"""Regression tests for the NPMM balanced minimum cut validator."""

import runpy
from pathlib import Path

import pytest

# Load the standalone validator without importing the model registry.
validator = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/NPMM/minimum_cut.py'
validate = runpy.run_path(str(validator))['validation']
GRAPH = {str(i): {str(j): 1 for j in range(4) if i != j} for i in range(4)}


def test_balanced_cut_counts_all_crossing_edges():
    invalid, weight, _ = validate(GRAPH, 'Answer: [[0, 1], [2, 3]]')
    assert not invalid
    assert weight == 4


@pytest.mark.parametrize('partition', [
    '[[0, 1], [2.0, 3]]',
    '[[0, 1], [2.0, 3.0]]',
    '[[2, 3], [False, True]]',
    '[[0, 1, True], [2, 3]]',
])
def test_reject_non_integer_node_ids(partition):
    invalid, penalty, _ = validate(GRAPH, 'Answer: ' + partition)
    assert invalid
    assert penalty == 6
