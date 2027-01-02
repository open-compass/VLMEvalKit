"""Regression tests for video MCQ extract_option fallback across 6 benchmarks."""

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest


class _StubJudge:
    """Minimal LLM judge stub that records prompts and returns a fixed reply."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def _load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def extract_option_funcs(monkeypatch):
    """Load real multiple_choice + all 5 video extract_option modules with minimal stubs."""
    repo = Path(__file__).resolve().parents[1]

    vlmeval_pkg = types.ModuleType('vlmeval')
    vlmeval_pkg.__path__ = [str(repo / 'vlmeval')]
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval_pkg)

    smp_pkg = types.ModuleType('vlmeval.smp')
    smp_pkg.__path__ = [str(repo / 'vlmeval/smp')]
    smp_pkg.cn_string = lambda s: any('\u4e00' <= ch <= '\u9fff' for ch in str(s))
    smp_pkg.d2df = lambda d: d
    smp_pkg.dump = lambda *a, **k: None
    smp_pkg.get_logger = lambda name='vlmeval': logging.getLogger(name)
    smp_pkg.get_pred_file_format = lambda: 'tsv'
    smp_pkg.istype = lambda x, t: isinstance(x, t)
    smp_pkg.load = lambda *a, **k: None
    smp_pkg.timestr = lambda: '0'
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp_pkg)

    smp_log = types.ModuleType('vlmeval.smp.log')
    smp_log.get_logger = smp_pkg.get_logger
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.log', smp_log)

    smp_file = types.ModuleType('vlmeval.smp.file')
    smp_file.load = smp_pkg.load
    monkeypatch.setitem(sys.modules, 'vlmeval.smp.file', smp_file)

    _load_module(monkeypatch, 'vlmeval.smp.vlm', repo / 'vlmeval/smp/vlm.py')

    utils_pkg = types.ModuleType('vlmeval.utils')
    utils_pkg.__path__ = [str(repo / 'vlmeval/utils')]
    monkeypatch.setitem(sys.modules, 'vlmeval.utils', utils_pkg)
    matching_mod = _load_module(
        monkeypatch,
        'vlmeval.utils.matching_util',
        repo / 'vlmeval/utils/matching_util.py',
    )
    utils_pkg.can_infer = matching_mod.can_infer
    utils_pkg.can_infer_lego = matching_mod.can_infer_lego
    utils_pkg.track_progress_rich = lambda *a, **k: []

    # EgoExoBench/utils.py imports torch/torchvision at module scope for video transforms.
    if 'torch' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))
    if 'torchvision' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'torchvision', types.ModuleType('torchvision'))

    ds_pkg = types.ModuleType('vlmeval.dataset')
    ds_pkg.__path__ = [str(repo / 'vlmeval/dataset')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset', ds_pkg)

    ds_utils = types.ModuleType('vlmeval.dataset.utils')
    ds_utils.__path__ = [str(repo / 'vlmeval/dataset/utils')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.utils', ds_utils)

    egoexo_pkg = types.ModuleType('vlmeval.dataset.EgoExoBench')
    egoexo_pkg.__path__ = [str(repo / 'vlmeval/dataset/EgoExoBench')]
    monkeypatch.setitem(sys.modules, 'vlmeval.dataset.EgoExoBench', egoexo_pkg)

    _load_module(
        monkeypatch,
        'vlmeval.dataset.utils.multiple_choice',
        repo / 'vlmeval/dataset/utils/multiple_choice.py',
    )

    videomme_mod = _load_module(
        monkeypatch,
        'vlmeval.dataset.utils.videomme',
        repo / 'vlmeval/dataset/utils/videomme.py',
    )
    lvb_mod = _load_module(
        monkeypatch,
        'vlmeval.dataset.utils.longvideobench',
        repo / 'vlmeval/dataset/utils/longvideobench.py',
    )
    worldsense_mod = _load_module(
        monkeypatch,
        'vlmeval.dataset.utils.worldsense',
        repo / 'vlmeval/dataset/utils/worldsense.py',
    )
    egoexo_mod = _load_module(
        monkeypatch,
        'vlmeval.dataset.EgoExoBench.utils',
        repo / 'vlmeval/dataset/EgoExoBench/utils.py',
    )
    videott_mod = _load_module(
        monkeypatch,
        'vlmeval.dataset.utils.videott',
        repo / 'vlmeval/dataset/utils/videott.py',
    )

    return {
        'Video-MME': videomme_mod.extract_option,
        'Video-MME-v2': videomme_mod.extract_option,
        'LongVideoBench': lvb_mod.extract_option,
        'WorldSense': worldsense_mod.extract_option,
        'EgoExoBench_MCQ': egoexo_mod.extract_option,
        'Video-TT': videott_mod.extract_option,
    }


VIDEOMME_CANDIDATES = ("['A. Apples.', 'B. Candles.', 'C. Berries.', "
                       "'D. The three kinds are of the same number.']")
VIDEOMMEV2_OPTIONS = ('A. Malaysian.\nB. British.\nC. Singaporean.\nD. German.\n'
                      'E. Canadian.\nF. Chinese.\nG. American.\nH. Cannot be determined.')
WORLDSENSE_CANDIDATES = ("['A. To the left of the woman.', 'B. To the right of the woman.', "
                         "'C. In front of the woman.', 'D. Behind the woman.']")
VIDEOTT_QUESTION = ('What causes the sphere and background pattern to appear to move?\n'
                    'A. Optical illusion\nB. Mechanical rotation\n'
                    'C. CG animation\nD. Actual motion')
VIDEOTT_PROMPT_E = ('E. None of the above\n'
                    'Select one best answer to the above multiple-choice question '
                    'based on the video. '
                    'Respond with only the letter (A, B, C, D or E) of the correct option.')
VIDEOTT_PROMPT_ALL = ('What did the person turn into at the end of the video?\n'
                      'A. A pile of table tennis balls\n'
                      'B. Low-resolution, pixelated 3D model\n'
                      'C. A miniature version of himself\n'
                      'D. A T-posing character\n'
                      'E. None of the above\n'
                      'Select one best answer to the above multiple-choice question '
                      'based on the video.')

BENCHMARK_CASES = [
    pytest.param(
        'Video-MME',
        'Video-MME',
        {
            'index': 0,
            'question': 'Which decoration has the largest number on the tree?',
            'candidates': VIDEOMME_CANDIDATES,
            'answer': 'C',
        },
        'berries',
        'small red fruit ornaments',
        'C',
        ['A. Apples', 'B. Candles', 'C. Berries', 'D. The three kinds are of the same number'],
        id='video-mme',
    ),
    pytest.param(
        'Video-MME-v2',
        'Video-MME',
        {
            'index': 1,
            'question': "What is the ethnicity of the protagonist's mother?",
            'options': VIDEOMMEV2_OPTIONS,
            'answer': 'H',
        },
        'cannot be determined',
        'the video never reveals this information',
        'H',
        [
            'A. Malaysian',
            'B. British',
            'C. Singaporean',
            'D. German',
            'E. Canadian',
            'F. Chinese',
            'G. American',
            'H. Cannot be determined',
        ],
        id='video-mme-v2-8-options',
    ),
    pytest.param(
        'LongVideoBench',
        'LongVideoBench',
        {
            'index': 2,
            'question': 'Which vehicle crosses the bridge first?',
            'candidates': "['red car', 'blue truck', 'green bike', 'yellow bus', 'white van']",
            'correct_choice': 4,
        },
        'the white van crosses first',
        'the pale cargo vehicle leads the line',
        'E',
        ['A. red car', 'B. blue truck', 'C. green bike', 'D. yellow bus', 'E. white van'],
        id='longvideobench',
    ),
    pytest.param(
        'WorldSense',
        'WorldSense',
        {
            'index': 3,
            'question': 'What is the position of the metal roller door relative to the woman?',
            'candidates': WORLDSENSE_CANDIDATES,
            'answer': 'B',
        },
        'to the right of the woman',
        'located on her right-hand side',
        'B',
        [
            'A. To the left of the woman',
            'B. To the right of the woman',
            'C. In front of the woman',
            'D. Behind the woman',
        ],
        id='worldsense',
    ),
    pytest.param(
        'EgoExoBench_MCQ',
        'EgoExoBench_MCQ',
        {
            'index': 4,
            'question': 'Which hand picks up the measuring cup in the egocentric clip?',
            'options': 'A. Left hand.\nB. Right hand.\nC. Both hands.\nD. Neither hand.',
            'response_format': 'Respond with only the letter.',
            'answer': 'B',
        },
        'right hand',
        'the person grabs it using the hand on the right side',
        'B',
        ['A. Left hand', 'B. Right hand', 'C. Both hands', 'D. Neither hand'],
        id='egoexobench-mcq',
    ),
    pytest.param(
        'Video-TT',
        'Video-MME',
        {
            'index': 5,
            'question': VIDEOTT_QUESTION,
            'question_prompt': VIDEOTT_PROMPT_E,
            'answer': 'E',
        },
        'none of the above',
        'neither of the listed explanations fits the clip',
        'E',
        [
            'A. Optical illusion',
            'B. Mechanical rotation',
            'C. CG animation',
            'D. Actual motion',
            'E. None of the above',
        ],
        id='video-tt-real-hf-schema',
    ),
    pytest.param(
        'Video-TT',
        'Video-MME',
        {
            'index': 6,
            'question': 'What did the person turn into at the end of the video?',
            'question_prompt': VIDEOTT_PROMPT_ALL,
            'answer': 'C',
        },
        'a miniature version of himself',
        'he shrank into a tiny duplicate of himself',
        'C',
        [
            'A. A pile of table tennis balls',
            'B. Low-resolution, pixelated 3D model',
            'C. A miniature version of himself',
            'D. A T-posing character',
            'E. None of the above',
        ],
        id='video-tt-prompt-only-options',
    ),
]


@pytest.mark.parametrize(
    'benchmark,dataset_name,base_row,exact_pred,judge_pred,expected_opt,expected_options',
    BENCHMARK_CASES,
)
def test_extract_option_exact_matching(
    extract_option_funcs,
    benchmark,
    dataset_name,
    base_row,
    exact_pred,
    judge_pred,
    expected_opt,
    expected_options,
):
    """exact_matching (model=None) matches verbatim option text without mutating input_item."""
    fn = extract_option_funcs[benchmark]
    exact_item = dict(base_row, prediction=exact_pred)
    snapshot = dict(exact_item)
    assert fn(None, exact_item, dataset_name) == expected_opt
    assert exact_item == snapshot


@pytest.mark.parametrize(
    'benchmark,dataset_name,base_row,exact_pred,judge_pred,expected_opt,expected_options',
    BENCHMARK_CASES,
)
def test_extract_option_with_llm_judge(
    extract_option_funcs,
    benchmark,
    dataset_name,
    base_row,
    exact_pred,
    judge_pred,
    expected_opt,
    expected_options,
):
    """LLM judge receives populated options in its prompt and succeeds in a single call."""
    fn = extract_option_funcs[benchmark]
    judge = _StubJudge(expected_opt)
    judge_item = dict(base_row, prediction=judge_pred)
    snapshot = dict(judge_item)
    assert fn(judge, judge_item, dataset_name) == expected_opt
    assert judge_item == snapshot
    assert len(judge.prompts) == 1
    for expected_option in expected_options:
        assert expected_option in judge.prompts[0]


@pytest.mark.parametrize(
    'benchmark',
    ['Video-MME', 'LongVideoBench', 'WorldSense', 'EgoExoBench_MCQ', 'Video-TT'],
)
def test_extract_option_backward_compatible_with_embedded_question_options(
    extract_option_funcs,
    benchmark,
):
    """Callers that embed options in input_item['question'] continue to work identically."""
    fn = extract_option_funcs[benchmark]
    embedded_question = ('What animal appears first?\n'
                         'A. Golden retriever.\n'
                         'B. Siamese cat.\n'
                         'C. Red fox.\n'
                         'D. Snowy owl.')
    item = {'question': embedded_question, 'prediction': 'snowy owl', 'answer': 'D'}
    assert fn(None, item, benchmark) == 'D'


def test_extract_option_edge_cases(extract_option_funcs):
    """Handles multiline questions, abbreviations, list inputs, and NaN/missing columns."""
    videomme_fn = extract_option_funcs['Video-MME']
    lvb_fn = extract_option_funcs['LongVideoBench']
    egoexo_fn = extract_option_funcs['EgoExoBench_MCQ']

    # Multiline question ending with "vitamin C." must not produce a bogus C='' option.
    multiline_q = ('What is the correct order in which the following events '
                   'are told in the video?\n'
                   '(a) Desserts in restaurants.\n'
                   '(b) Pinguin frozen vegetables.\n'
                   '(c) Lab test for vitamin C.')
    multiline_item = {
        'question': multiline_q,
        'candidates': ['A. (a)(b)(c).', 'B. (b)(a)(c).', 'C. (c)(b)(a).', 'D. (a)(c)(b).'],
        'prediction': '(b)(a)(c)',
        'answer': 'B',
    }
    assert videomme_fn(None, multiline_item, 'Video-MME') == 'B'

    # LongVideoBench unprefixed candidate beginning with an abbreviation like "A.M." stays intact.
    abbrev_item = {
        'question': 'Which radio band is shown?',
        'candidates': ['A.M. news', 'F.M. music', 'satellite radio', 'podcast stream'],
        'prediction': 'a.m. news',
        'correct_choice': 0,
    }
    assert lvb_fn(None, abbrev_item, 'LongVideoBench') == 'A'

    # Parenthesized/bracketed option prefixes in EgoExoBench options string.
    paren_item = {
        'question': 'Where does the person place the bowl?',
        'options': 'A) On the counter\nB) In the sink\nC) Inside the oven\nD) Under the table',
        'prediction': 'inside the oven',
        'answer': 'C',
    }
    assert egoexo_fn(None, paren_item, 'EgoExoBench_MCQ') == 'C'

    # Missing or NaN option columns must not crash.
    for missing_val in (None, float('nan'), ''):
        nan_item = {
            'question': 'Single line question without options?',
            'candidates': missing_val,
            'options': missing_val,
            'prediction': 'some answer',
        }
        assert videomme_fn(None, nan_item, 'Video-MME') == 'Z'
