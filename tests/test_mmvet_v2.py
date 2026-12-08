"""Regression tests for the MM-Vet v2 adapter.

The judge prompt has to stay byte-identical to the official MM-Vet v2 evaluator
(v2/mm-vet-v2_evaluator.py), so the official text is spelled out here rather than
imported from the adapter.
"""
import pandas as pd

from vlmeval.dataset.image_vqa import MMVet
from vlmeval.dataset.mmvet_v2 import MMVetV2
from vlmeval.dataset.utils.mmvet import MMVetV2_auxeval, build_mmvet_v2_gpt4_prompt

OFFICIAL_PROMPT = """Compare the ground truth and prediction from AI models, to give a correctness score for the prediction. <image> in the question indicates where an image is. <AND> in the ground truth means it is totally right only when all elements in the ground truth are present in the prediction, and <OR> means it is totally right when any one element in the ground truth is present in the prediction. The correctness score is 0.0 (totally wrong), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, or 1.0 (totally right). Just complete the last space of the correctness score.

| Question | Ground truth | Prediction | Correctness |
| --- | --- | --- | --- |
| What is x in the equation?<image> | -1 <AND> -5 | x = 3 | 0.0 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -1 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -5 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -5 or 5 | 0.5 |
| What is x in the equation?<image> | -1 <AND> -5 | x = -1 or x = -5 | 1.0 |
| Can you explain this meme?<image> | This meme is poking fun at the fact that the names of the countries Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes, while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues because the names of these countries do not accurately represent their landscapes. | The meme talks about Iceland and Greenland. It's pointing out that despite their names, Iceland is not very icy and Greenland isn't very green. | 0.4 |
| Can you explain this meme?<image> | This meme is poking fun at the fact that the names of the countries Iceland and Greenland are misleading. Despite its name, Iceland is known for its beautiful green landscapes, while Greenland is mostly covered in ice and snow. The meme is saying that the person has trust issues because the names of these countries do not accurately represent their landscapes. | The meme is using humor to point out the misleading nature of Iceland's and Greenland's names. Iceland, despite its name, has lush green landscapes while Greenland is mostly covered in ice and snow. The text 'This is why I have trust issues' is a playful way to suggest that these contradictions can lead to distrust or confusion. The humor in this meme is derived from the unexpected contrast between the names of the countries and their actual physical characteristics. | 1.0 |
"""
DIGIT_HINT = '\n\nPredict the correctness of the answer (digit): '

LINE = pd.Series({
    'index': 1,
    'question': 'First line\nsecond line <image> tail ',
    'answer': 'a<AND>b\nmore',
    'prediction': 'a\nb',
})


class FakeJudge:

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, prompt, temperature=0.0):
        self.calls.append((prompt, temperature))
        return self.replies.pop(0) if self.replies else ''


def test_judge_prompt_matches_official_template():
    prompt = build_mmvet_v2_gpt4_prompt(LINE)
    expected = OFFICIAL_PROMPT + '| ' + ' | '.join([
        'First line<br>second line <image> tail ',
        'a <AND> b<br>more',
        'a<br>b',
        '',
    ])
    assert prompt == expected


def test_judge_prompt_treats_missing_answer_as_empty():
    line = LINE.copy()
    line['answer'] = float('nan')
    expected = OFFICIAL_PROMPT + '| ' + ' | '.join([
        'First line<br>second line <image> tail ',
        '',
        'a<br>b',
        '',
    ])
    assert build_mmvet_v2_gpt4_prompt(line) == expected


def test_auxeval_reads_first_token_of_reply():
    judge = FakeJudge(['0.5 (partially right)'])
    result = MMVetV2_auxeval(judge, LINE)
    assert result['score'] == 0.5
    assert judge.calls == [(build_mmvet_v2_gpt4_prompt(LINE), 0.0)]


def test_auxeval_retries_with_digit_hint():
    judge = FakeJudge(['cannot say', '0.7'])
    result = MMVetV2_auxeval(judge, LINE)
    assert result['score'] == 0.7
    assert judge.calls[1] == (build_mmvet_v2_gpt4_prompt(LINE) + DIGIT_HINT, 0.0)


def test_auxeval_scores_zero_after_five_failures():
    judge = FakeJudge(['cannot say'] * 5)
    result = MMVetV2_auxeval(judge, LINE)
    assert result['score'] == 0.0
    assert [temperature for _, temperature in judge.calls] == [0.0, 0.0, 0.5, 1.0, 1.5]
    assert all(prompt.endswith(DIGIT_HINT) for prompt, _ in judge.calls[1:])


def test_auxeval_rejects_out_of_range_score():
    judge = FakeJudge(['1.5'])
    assert MMVetV2_auxeval(judge, LINE)['score'] == 0.0


def test_v2_grades_with_v2_prompt_and_v1_is_untouched():
    assert MMVetV2.AUXEVAL is MMVetV2_auxeval
    assert not hasattr(MMVet, 'AUXEVAL')


def test_build_prompt_strips_every_text_segment():
    dataset = MMVetV2.__new__(MMVetV2)
    dataset.dump_image = lambda line: ['/tmp/v2_129_0.png', '/tmp/v2_129_1.png']
    line = pd.Series({'index': 129, 'question': 'What is this? <image> and this? <image> '})
    assert dataset.build_prompt(line) == [
        dict(type='text', value='What is this?'),
        dict(type='image', value='/tmp/v2_129_0.png'),
        dict(type='text', value='and this?'),
        dict(type='image', value='/tmp/v2_129_1.png'),
    ]
