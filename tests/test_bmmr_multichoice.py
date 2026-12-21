import pytest

from vlmeval.dataset.utils.bmmr import multichoice_verify


@pytest.mark.parametrize(
    'reference,response,expected',
    [
        (['A', 'B'], r'\boxed{A,A}', False),
        (["['B', 'D', 'E']"], r'\boxed{B,D,D}', False),
        (['A', 'C'], r'\boxed{A,C}', True),
        (["['B', 'D', 'E']"], r'\boxed{E, B, D}', True),
        (['B'], r'\boxed{B}', True),
        (['B', 'D'], r'\boxed{B}', False),
        (['B', 'D'], r'\boxed{B,D,E}', False),
        (['B', 'D'], r'\boxed{B,E}', False),
    ],
)
def test_bmmr_multichoice_matches_all_reference_choices(reference, response, expected):
    score = multichoice_verify(reference, response)['acc']
    assert score == expected
