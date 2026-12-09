import os
import os.path as osp
import threading
import time

import numpy as np
from openai import OpenAI

from vlmeval.api.base import BaseAPI
from vlmeval.dataset import img_root_map
from vlmeval.smp import (LMUDataRoot, decode_base64_to_image_file, encode_image_to_base64,
                         get_logger, read_ok, toliststr)

logger = get_logger(__name__)

REMOTE_VIDEO_PREFIXES = ('http://', 'https://', 'tos://')


def _get_attr(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_response_text(response):
    """Extract text content from a Volcano Ark Responses API result."""
    output_text = _get_attr(response, 'output_text')
    if output_text:
        return str(output_text).strip()

    chunks = []
    for item in _get_attr(response, 'output', []) or []:
        for part in _get_attr(item, 'content', []) or []:
            part_type = _get_attr(part, 'type')
            if part_type in ('output_text', 'text', None):
                text = _get_attr(part, 'text', '')
                if text:
                    chunks.append(str(text))
    return ''.join(chunks).strip()


class DoubaoVLWrapper(BaseAPI):
    """Wrapper for ByteDance Volcano Ark Doubao multimodal models.

    Supports both the legacy Chat Completions API (text and image inputs) and
    Volcano Ark's native Files API + Responses API for direct video evaluation
    when ``video_llm=True``, ``use_responses_api=True``, or any input item has
    ``type == 'video'``.
    """

    is_api: bool = True
    DEFAULT_UPLOAD_TIMEOUT: float = 300.0
    DEFAULT_UPLOAD_POLL_INTERVAL: float = 2.0

    def __init__(self,
                 model: str = '',
                 retry: int = 5,
                 verbose: bool = True,
                 system_prompt: str = None,
                 temperature: float = 0,
                 timeout: int = 60,
                 max_tokens: int = 4096,
                 api_base: str = 'https://ark.cn-beijing.volces.com/api/v3',
                 key: str = None,
                 video_llm: bool = False,
                 use_responses_api: bool = False,
                 fps: float = 1.0,
                 upload_timeout: float = DEFAULT_UPLOAD_TIMEOUT,
                 upload_poll_interval: float = DEFAULT_UPLOAD_POLL_INTERVAL,
                 **kwargs):

        self.model = model
        self.cur_idx = 0
        self.fail_msg = 'Failed to obtain answer via API. '
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.VIDEO_LLM = bool(video_llm)
        self.use_responses_api = bool(use_responses_api)
        self.fps = float(fps)
        self.upload_timeout = float(upload_timeout)
        self.upload_poll_interval = float(upload_poll_interval)
        self._video_file_cache = {}
        self._video_cache_lock = threading.Lock()

        if key is None:
            key = os.environ.get('DOUBAO_VL_KEY') or os.environ.get('ARK_API_KEY')
        assert key is not None, ('Please set the environment variable DOUBAO_VL_KEY or ARK_API_KEY.')
        self.key = key

        assert api_base is not None, 'Please set the variable API_BASE. '
        self.api_base = api_base
        self.timeout = timeout

        super().__init__(retry=retry, system_prompt=system_prompt, verbose=verbose, **kwargs)

        # Models that require an EP
        EP_KEY = 'DOUBAO_VL_ENDPOINT' + '_' + self.model.replace('.', '_').replace('-', '_').upper()
        endpoint = os.getenv(EP_KEY, None)

        if endpoint is not None:
            self.endpoint = endpoint
        else:
            logger.warning(f'Endpoint for model {model} is not set (can be set w. environment var {EP_KEY}. '
                           f'By default, we will use the model name {model} as the EP if not set. ')
            self.endpoint = model

        self.client = OpenAI(api_key=self.key, base_url=self.api_base, timeout=self.timeout)

        logger.info(f'Using API Base: {self.api_base}; End Point: {self.endpoint}; '
                    f'VIDEO_LLM: {self.VIDEO_LLM}')

    def dump_image(self, line, dataset):
        """Dump the image(s) of the input line to the corresponding dataset folder.

        Args:
            line (line of pd.DataFrame): The raw input line.
            dataset (str): The name of the dataset.

        Returns:
            str | list[str]: The paths of the dumped images.
        """
        ROOT = LMUDataRoot()
        assert isinstance(dataset, str)

        img_root = os.path.join(ROOT, 'images', img_root_map(dataset) if dataset in img_root_map(dataset) else dataset)
        os.makedirs(img_root, exist_ok=True)
        if 'image' in line:
            if isinstance(line['image'], list):
                tgt_path = []
                assert 'image_path' in line
                for img, im_name in zip(line['image'], line['image_path']):
                    path = osp.join(img_root, im_name)
                    if not read_ok(path):
                        decode_base64_to_image_file(img, path)
                    tgt_path.append(path)
            else:
                tgt_path = osp.join(img_root, f"{line['index']}.jpg")
                if not read_ok(tgt_path):
                    decode_base64_to_image_file(line['image'], tgt_path)
                tgt_path = [tgt_path]
        else:
            assert 'image_path' in line
            tgt_path = toliststr(line['image_path'])

        return tgt_path

    def use_custom_prompt(self, dataset_name):
        if dataset_name == 'MathVerse_MINI_Vision_Only':
            return True
        else:
            return False

    def build_prompt(self, line, dataset: str) -> list[dict[str, str]]:

        if dataset in {'MathVerse_MINI_Vision_Only'}:
            return self._build_mathVerse_mini_vision_only_prompt(line, dataset)
        raise ValueError(f'Unsupported dataset: {dataset}')

    def _build_mathVerse_mini_vision_only_prompt(self, line, dataset=None):
        assert self.use_custom_prompt(dataset)
        assert dataset is None or isinstance(dataset, str)

        tgt_path = self.dump_image(line, dataset)

        question = line['question']

        # remove 'directly' from the prompt, so the model will answer the question in Chain-of-Thought (CoT) manner
        prompt = question.replace('directly', '', 1)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    # inputs can be a lvl-2 nested list: [content1, content2, content3, ...]
    # content can be a string or a list of image & text
    def prepare_itlist(self, inputs):
        assert np.all([isinstance(x, dict) for x in inputs])
        has_images = np.sum([x['type'] == 'image' for x in inputs])
        if has_images:
            content_list = []
            for msg in inputs:
                if msg['type'] == 'text':
                    content_list.append(dict(type='text', text=msg['value']))
                elif msg['type'] == 'image':
                    from PIL import Image

                    img = Image.open(msg['value'])
                    b64 = encode_image_to_base64(img)
                    img_struct = dict(url=f'data:image/jpeg;base64,{b64}')
                    content_list.append(dict(type='image_url', image_url=img_struct))
        else:
            assert all([x['type'] == 'text' for x in inputs])
            text = '\n'.join([x['value'] for x in inputs])
            content_list = [dict(type='text', text=text)]
        return content_list

    def prepare_inputs(self, inputs, system_prompt=None):
        input_msgs = []
        if system_prompt is not None:
            input_msgs.append(dict(role='system', content=system_prompt))
        assert isinstance(inputs, list) and isinstance(inputs[0], dict)
        assert np.all(['type' in x for x in inputs]) or np.all(['role' in x for x in inputs]), inputs
        if 'role' in inputs[0]:
            assert inputs[-1]['role'] == 'user', inputs[-1]
            for item in inputs:
                input_msgs.append(dict(role=item['role'], content=self.prepare_itlist(item['content'])))
        else:
            input_msgs.append(dict(role='user', content=self.prepare_itlist(inputs)))
        return input_msgs

    @staticmethod
    def _has_video(inputs):
        """Return True if any single-turn or multi-turn input item is a video."""
        if not isinstance(inputs, list) or not inputs:
            return False
        if isinstance(inputs[0], dict) and 'role' in inputs[0]:
            return any(item.get('type') == 'video' for turn in inputs for item in turn.get('content', []))
        return any(isinstance(item, dict) and item.get('type') == 'video' for item in inputs)

    def _upload_video_ark(self, video_path: str) -> str:
        """Upload a local video via Volcano Ark Files API and wait until active.

        Args:
            video_path (str): Path to a local video file.

        Returns:
            str: The active Volcano Ark ``file_id``.

        Raises:
            FileNotFoundError: If ``video_path`` does not exist.
            RuntimeError: If Ark file processing fails or returns no file ID.
            TimeoutError: If the uploaded file does not become active in time.
        """
        abs_path = osp.abspath(video_path)
        if not osp.exists(abs_path):
            raise FileNotFoundError(f'Video file not found: {video_path}')

        cache_key = (abs_path, self.fps)
        with self._video_cache_lock:
            cached = self._video_file_cache.get(cache_key)
            if cached is not None:
                return cached

        with open(abs_path, 'rb') as fh:
            uploaded = self.client.files.create(
                file=fh,
                purpose='user_data',
                extra_body={'preprocess_configs': {
                    'video': {
                        'fps': self.fps
                    }
                }},
            )

        file_id = _get_attr(uploaded, 'id')
        if not file_id:
            raise RuntimeError(f'Volcano Ark file upload returned no file ID for {video_path!r}.')

        deadline = time.monotonic() + self.upload_timeout
        status = str(_get_attr(uploaded, 'status', '') or '').lower()
        while status not in ('active', 'processed', 'succeeded', ''):
            if status in ('failed', 'error', 'cancelled', 'expired', 'deleted'):
                raise RuntimeError(f'Volcano Ark video upload failed for {file_id!r} (status={status}).')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Timed out waiting {self.upload_timeout:g}s for '
                                   f'Volcano Ark file {file_id!r} to become active.')
            if self.upload_poll_interval > 0:
                time.sleep(min(self.upload_poll_interval, remaining))
            info = self.client.files.retrieve(file_id)
            status = str(_get_attr(info, 'status', '') or '').lower()

        with self._video_cache_lock:
            self._video_file_cache[cache_key] = file_id
        return file_id

    def prepare_responses_content(self, inputs):
        """Convert VLMEvalKit items into Volcano Ark Responses API content blocks."""
        assert np.all([isinstance(x, dict) for x in inputs])
        content_list = []
        for msg in inputs:
            msg_type = msg['type']
            if msg_type == 'text':
                content_list.append(dict(type='input_text', text=msg['value']))
            elif msg_type == 'image':
                from PIL import Image

                img = Image.open(msg['value'])
                b64 = encode_image_to_base64(img)
                content_list.append(dict(type='input_image', image_url=f'data:image/jpeg;base64,{b64}'))
            elif msg_type == 'video':
                video_val = str(msg['value'])
                if video_val.startswith(REMOTE_VIDEO_PREFIXES):
                    content_list.append(dict(type='input_video', video_url=video_val))
                else:
                    file_id = self._upload_video_ark(video_val)
                    content_list.append(dict(type='input_video', file_id=file_id))
            else:
                raise ValueError(f'Unsupported input type for DoubaoVL Responses API: {msg_type!r}')
        return content_list

    def prepare_responses_input(self, inputs, system_prompt=None):
        """Build Responses API ``input`` list for single-turn or multi-turn messages."""
        input_msgs = []
        if system_prompt is not None:
            input_msgs.append(dict(role='system', content=[dict(type='input_text', text=system_prompt)]))
        assert isinstance(inputs, list) and isinstance(inputs[0], dict)
        assert (np.all(['type' in x for x in inputs]) or np.all(['role' in x for x in inputs])), inputs
        if 'role' in inputs[0]:
            assert inputs[-1]['role'] == 'user', inputs[-1]
            for item in inputs:
                input_msgs.append(dict(
                    role=item['role'],
                    content=self.prepare_responses_content(item['content']),
                ))
        else:
            input_msgs.append(dict(role='user', content=self.prepare_responses_content(inputs)))
        return input_msgs

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)

        ret_code = -1
        answer = self.fail_msg
        response = None

        if self.use_responses_api or self._has_video(inputs):
            try:
                input_msgs = self.prepare_responses_input(inputs, system_prompt)
                payload = dict(
                    model=self.endpoint,
                    input=input_msgs,
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                payload.update(kwargs)
                response = self.client.responses.create(**payload)
                extracted = _extract_response_text(response)
                if extracted:
                    answer = extracted
                    ret_code = 0
                else:
                    logger.error('DoubaoVL Responses API returned empty output text.')
            except Exception as err:
                logger.error(f'{type(err)}: {err}')
                if response is not None:
                    logger.error(response.text if hasattr(response, 'text') else response)
            return ret_code, answer, response

        input_msgs = self.prepare_inputs(inputs, system_prompt)
        payload = dict(
            model=self.endpoint,
            messages=input_msgs,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        try:
            response = self.client.chat.completions.create(**payload)
            answer = response.choices[0].message.content.strip()
            ret_code = 0
        except Exception as err:
            logger.error(f'{type(err)}: {err}')
            logger.error(response.text if hasattr(response, 'text') else response)

        return ret_code, answer, response


class DoubaoVL(DoubaoVLWrapper):

    def generate(self, message, dataset=None):
        return super(DoubaoVL, self).generate(message)


if __name__ == '__main__':
    # export DOUBAO_VL_KEY=''
    # export DOUBAO_VL_ENDPOINT=''
    model = DoubaoVLWrapper(verbose=True)
    inputs = [
        {
            'type': 'image',
            'value': './assets/apple.jpg'
        },
        {
            'type': 'text',
            'value': '请详细描述一下这张图片。'
        },
    ]
    code, answer, resp = model.generate_inner(inputs)
    print(code, answer, resp)
