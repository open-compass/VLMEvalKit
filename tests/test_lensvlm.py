"""Exercise the LensVLM registry and SlideVQA protocol without downloading weights or data."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import torch
from PIL import Image

from vlmeval.config import supported_VLM
from vlmeval.dataset import SlideVQA, build_dataset
from vlmeval.smp import encode_image_to_base64
from vlmeval.vlm import LensVLM

READ_SECOND = '<tool_call>{"name":"read_page","arguments":{"page":2}}</tool_call>'


@pytest.fixture
def model(tmp_path, monkeypatch):
    # Like the actual checkout, only the prompt module should be imported.
    package = tmp_path / 'lensvlm'
    package.mkdir()
    (package / '__init__.py').write_text("raise AssertionError('Unexpected package import')")
    (package / 'prompts.py').write_text(
        "SYSTEM_PROMPT_IMAGE_ZOOM = 'Zoom'\n"
        "def build_user_prompt(question, n): return '<image>' * n + question\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    transformers = MagicMock()
    processor = transformers.AutoProcessor.from_pretrained.return_value
    processor.tokenizer.convert_tokens_to_ids.return_value = 99
    processor.apply_chat_template.return_value.to.return_value = dict(input_ids=torch.tensor([[1, 2]]))
    backend = transformers.Qwen3_5ForConditionalGeneration.from_pretrained.return_value.eval.return_value
    backend.generation_config.eos_token_id = [50, 51]
    backend.device = 'cpu'
    backend.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'transformers', transformers)
        return supported_VLM['LensVLM-9B'](device_map='cpu', compression=4, max_turns=2)


@pytest.fixture
def document(tmp_path, monkeypatch):
    monkeypatch.setenv('LMUData', str(tmp_path))
    pages = [Image.new('RGB', (400, 200), 'red'), Image.new('RGB', (200, 300), 'blue')]
    paths = ['slide_1.png', 'slide_2.png']
    images = [encode_image_to_base64(page, fmt='PNG') for page in pages]
    row = dict(index=0, image=str(images), image_path=str(paths), question='Which color is on slide two?')
    monkeypatch.setattr(SlideVQA, 'load_data', lambda self, dataset: pd.DataFrame([row]))
    dataset = build_dataset('SLIDEVQA_MINI', model='LensVLM-9B')
    prompt = dataset.build_prompt(0)
    assert [Path(part['value']).name for part in prompt[:-1]] == paths
    return prompt


def test_expand_second_original(model, document):
    model.processor.decode.side_effect = [f'scan</think>{READ_SECOND}', 'done</think><answer>blue</answer>']
    assert model.generate(document, dataset='SLIDEVQA_MINI') == 'blue'
    assert model.model.generate.call_count == 2
    assert model.model.generate.call_args.kwargs['eos_token_id'] == [50, 51, 99]
    assert model.processor.decode.call_args.args[0].tolist() == [3, 4]

    system, question, request, reply = model.processor.apply_chat_template.call_args.args[0]
    assert system == dict(role='system', content='Zoom')
    assert [part['image'].size for part in question['content'][:-1]] == [(200, 100), (100, 150)]
    assert question['content'][-1]['text'] == document[-1]['value']
    assert request == dict(role='assistant', content=f'scan</think>{READ_SECOND}')
    assert reply['role'] == 'user'
    assert 'Page 2' in reply['content'][0]['text']
    original = reply['content'][1]['image']
    assert original.size == (200, 300)
    assert original.getpixel((0, 0)) == (0, 0, 255)


def test_direct_answer_skips_tools_in_reasoning(model, document):
    model.processor.decode.return_value = f'<think>{READ_SECOND}</think> blue'
    assert model.generate(document) == 'blue'
    model.model.generate.assert_called_once()


@pytest.mark.parametrize('bad', ['0', '-1', '3', 'true', '1.5', '"2"', 'null', 'invalid'])
def test_invalid_page_stops_without_expanding(model, document, bad):
    model.processor.decode.return_value = 'scan</think>' + READ_SECOND.replace('"page":2', f'"page":{bad}')
    assert model.generate(document) == ''
    model.model.generate.assert_called_once()


@pytest.mark.parametrize('action', [READ_SECOND.replace('read_page', 'other'), READ_SECOND[:-1], READ_SECOND * 2])
def test_reject_invalid_call(model, document, action):
    model.processor.decode.return_value = 'scan</think>' + action
    assert model.generate(document) == ''
    model.model.generate.assert_called_once()


def test_turn_limit(model, document):
    model.processor.decode.return_value = 'scan</think>' + READ_SECOND
    assert model.generate(document) == ''
    assert model.model.generate.call_count == 2


def test_truncated_reasoning(model, document):
    model.max_new_tokens = 2
    model.processor.decode.return_value = 'unfinished'
    assert model.generate(document) == ''


def test_invalid_input(model):
    with pytest.raises(ValueError, match='document'):
        model.generate('Which color?')
    with pytest.raises(ValueError, match='compression'):
        LensVLM(compression=0)
    with pytest.raises(ValueError, match='max_turns'):
        LensVLM(max_turns=0)
