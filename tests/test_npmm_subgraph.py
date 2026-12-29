from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone validators without importing the model and dataset registries.
NPMM = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/utils/NPMM'
validate_clique = run_path(str(NPMM / 'mcp.py'))['validation']
validate_independent_set = run_path(str(NPMM / 'maximum_set.py'))['validation']

EDGE = {'0': ['1'], '1': ['0']}
ISOLATED = {'0': [], '1': []}
SUBGRAPH_TASKS = [
    pytest.param(validate_clique, EDGE, id='clique'),
    pytest.param(validate_independent_set, ISOLATED, id='independent-set'),
]


@pytest.mark.parametrize('validate,graph', SUBGRAPH_TASKS)
@pytest.mark.parametrize('vertices', ['[0, "0", 1]', '[0, 0, 1]'])
def test_reject_duplicate_vertices(validate, graph, vertices):
    invalid, size, _ = validate(graph, f'Answer: {vertices}')
    assert (invalid, size) == (True, -1)


@pytest.mark.parametrize('validate,graph', SUBGRAPH_TASKS)
def test_accept_distinct_vertices_with_mixed_id_types(validate, graph):
    invalid, size, _ = validate(graph, 'Answer: [0, "1"]')
    assert (invalid, size) == (False, 2)


def test_clique_compares_numeric_ids_after_integer_conversion():
    invalid, size, _ = validate_clique({'1': []}, 'Answer: ["1", "01"]')
    assert (invalid, size) == (True, -1)
