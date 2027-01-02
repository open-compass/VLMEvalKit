"""LensVLM document QA with on-demand page expansion."""

import json
import math
import re
from importlib.machinery import PathFinder
from importlib.util import module_from_spec

import torch
from PIL import Image

from .base import BaseModel


def _load_prompts():
    # Import just the official prompts. The package initializer imports the
    # standalone evaluator, which patches Transformers process-wide.
    package = PathFinder.find_spec('lensvlm')
    paths = package.submodule_search_locations if package else None
    spec = PathFinder.find_spec('lensvlm.prompts', paths) if paths else None
    if spec is None or spec.loader is None:
        raise ImportError('Add a checkout of https://github.com/apple-aiml-research/ml-lensvlm to PYTHONPATH.')
    prompts = module_from_spec(spec)
    spec.loader.exec_module(prompts)
    return prompts


def _read_page(action, page_count):
    """Accept a single complete call with a one-based integer page number."""
    match = re.fullmatch(r'<tool_call>(.*?)</tool_call>', action, flags=re.DOTALL)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or call.get('name') != 'read_page':
        return None
    args = call.get('arguments')
    page = args.get('page') if isinstance(args, dict) else None
    # Reject JSON booleans, which are also instances of int in Python.
    return page if type(page) is int and 1 <= page <= page_count else None


class LensVLM(BaseModel):
    """Scan ordered document thumbnails and expand requested pages as images."""

    INSTALL_REQ = True
    INTERLEAVE = True
    allowed_types = ['image', 'text']

    def __init__(self,
                 model_path='apple/LensVLM-9B',
                 device_map='auto',
                 compression=10,
                 max_pixels=4194304,
                 max_turns=6,
                 max_new_tokens=2048):
        super().__init__()
        if not math.isfinite(compression) or compression < 1:
            raise ValueError('compression must be a finite pixel-area ratio >= 1')
        if any(type(n) is not int or n < 1 for n in (max_pixels, max_turns, max_new_tokens)):
            raise ValueError('max_pixels, max_turns and max_new_tokens must be positive integers')
        self.scale = 1 / math.sqrt(compression)
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.prompts = _load_prompts()

        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=1, max_pixels=max_pixels)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype='auto', device_map=device_map).eval()
        # Preserve the checkpoint's end tokens and stop before the model can
        # generate a tool response on its own.
        eos = self.model.generation_config.eos_token_id
        tool_end = self.processor.tokenizer.convert_tokens_to_ids('</tool_call>')
        self.stop_ids = [*(eos if isinstance(eos, list) else [eos]), tool_end]

    def _thumbnail(self, path):
        with Image.open(path) as image:
            size = tuple(max(1, round(n * self.scale)) for n in image.size)
            return image.convert('RGB').resize(size, Image.Resampling.LANCZOS)

    @torch.inference_mode()
    def generate_inner(self, message, dataset=None):
        paths = [part['value'] for part in message if part['type'] == 'image']
        question = '\n'.join(part['value'] for part in message if part['type'] == 'text').strip()
        if not paths or not question:
            raise ValueError('LensVLM requires document images and a nonempty question')

        # Structured image parts replace the prompt builder's <image> tags.
        content = [dict(type='image', image=self._thumbnail(path)) for path in paths]
        content.append(dict(type='text', text=self.prompts.build_user_prompt(question, 0).strip()))
        messages = [
            dict(role='system', content=self.prompts.SYSTEM_PROMPT_IMAGE_ZOOM),
            dict(role='user', content=content),
        ]
        for turn in range(self.max_turns):
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt'
            ).to(self.model.device)
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=self.stop_ids,
            )
            tokens = output[0, inputs['input_ids'].shape[-1]:]
            response = self.processor.decode(tokens, skip_special_tokens=True).strip()
            # The checkpoint's chat template opens <think> in the prompt.
            if '</think>' not in response and len(tokens) >= self.max_new_tokens:
                return ''
            action = response.rsplit('</think>', 1)[-1].partition('<think>')[0].strip()
            if '<tool_call>' not in action:
                answers = re.findall(r'<answer>(.*?)</answer>', action, flags=re.DOTALL)
                return answers[-1].strip() if answers else action

            number = _read_page(action, len(paths))
            if number is None or turn + 1 == self.max_turns:
                return ''
            with Image.open(paths[number - 1]) as page:
                original = page.convert('RGB')
            messages.append(dict(role='assistant', content=response))
            messages.append(dict(role='user', content=[
                dict(type='text', text=f'<tool_response>\nHigh-resolution image of Page {number}:\n'),
                dict(type='image', image=original),
                dict(type='text', text='\n</tool_response>'),
            ]))
        return ''
