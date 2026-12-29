import base64
import inspect
import io
import mimetypes
import os
import os.path as osp
import re
import threading
import time
from urllib.parse import urlsplit

import numpy as np
import validators
from openai import OpenAI
from PIL import Image

from vlmeval.api.base import BaseAPI
from vlmeval.dataset import img_root_map
from vlmeval.smp import (LMUDataRoot, decode_base64_to_image_file, encode_image_to_base64,
                         get_logger, read_ok, toliststr)

logger = get_logger(__name__)

DEFAULT_ARK_API_BASE = 'https://ark.cn-beijing.volces.com/api/v3'
REMOTE_PREFIXES = {
    'image': ('http://', 'https://', 'tos://', 'data:image/'),
    'video': ('http://', 'https://', 'tos://', 'data:video/'),
}
MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_VIDEO_UPLOAD_SIZE = 512 * 1024 * 1024
SUPPORTED_IMAGE_MIMES = (
    'image/jpeg',
    'image/jpg',
    'image/png',
    'image/gif',
    'image/webp',
    'image/bmp',
    'image/x-ms-bmp',
    'image/tiff',
)
UNSUPPORTED_CLI_ARGS = ('local_media', 'stream', 'custom_prompt')


def _normalize_ark_base_url(api_base: str) -> str:
    """Normalize an Ark base URL, stripping endpoint suffixes added by CLI helpers."""
    normalized = api_base.strip().rstrip('/')
    for suffix in ('/responses', '/chat/completions', '/completions'):
        if normalized.endswith(suffix):
            return normalized[:-len(suffix)]
    return normalized


def _is_remote(msg_type, value) -> bool:
    """Whether an image/video value is a remote reference rather than a local file path."""
    return isinstance(value, str) and value.lower().startswith(REMOTE_PREFIXES.get(msg_type, ()))


def _is_data_image(value) -> bool:
    """Whether a value is an inline image data URL."""
    return isinstance(value, str) and value.lower().startswith('data:image/')


def _guess_remote_mime(value: str) -> str:
    """Guess the MIME type of a data URL or an http(s)/tos URL, or return '' if not visible."""
    if value.lower().startswith('data:'):
        header = value[5:].split(',', 1)[0]
        return header.split(';', 1)[0].strip().lower()
    try:
        path = urlsplit(value).path
    except ValueError:
        return ''
    return (mimetypes.guess_type(path, strict=False)[0] or '').lower()


def _infer_remote_type(value: str):
    """Return 'image' or 'video' if a bare string is a remote media reference, else None."""
    if not value.isascii() or re.search(r'\s', value):
        return None
    if value.lower().startswith(('http://', 'https://', 'tos://')):
        msg_type = _guess_remote_mime(value).split('/')[0]
        return msg_type if msg_type in REMOTE_PREFIXES else None
    return next((t for t in REMOTE_PREFIXES if _is_remote(t, value)), None)


def _pillow_extensions():
    Image.init()
    return Image.EXTENSION


def _can_localize_remote_image(value: str) -> bool:
    """Whether a remote image can be decoded locally by BaseAPI/parse_file and Pillow."""
    if _is_data_image(value):
        header, sep, _ = value.partition(',')
        mime = _guess_remote_mime(value)
        return bool(sep and ';base64' in header.lower() and mime != 'image/svg+xml')
    if not validators.url(value):
        return False
    suffix = osp.splitext(urlsplit(value).path)[1].lower()
    parse_mime = 'image/webp' if suffix == '.webp' else mimetypes.types_map.get(suffix)
    return bool(parse_mime and parse_mime.startswith('image/') and suffix in _pillow_extensions())


def _has_unfinished_think(content: str) -> bool:
    """Whether an inline <think> reply ran out of tokens before producing any answer text."""
    stripped = content.lstrip()
    if not stripped.startswith('<think>'):
        return False
    if '</think>' not in stripped:
        return True
    return not stripped.split('</think>', 1)[1].strip()


def _split_sdk_kwargs(method, kwargs: dict) -> dict:
    """Route kwargs accepted by an OpenAI SDK method directly and pack vendor fields into extra_body."""
    extra_body = dict(kwargs.pop('extra_body', None) or {})
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    direct = {}
    for k, v in kwargs.items():
        if v is None:
            continue
        if not params or k in params:
            direct[k] = v
        elif accepts_var_kw:
            # Mock methods in tests accept **kwargs; still keep vendor fields such as `thinking` in extra_body
            # only when explicitly passed via extra_body, or pass through for assertions.
            direct[k] = v
        else:
            extra_body[k] = v
    if extra_body:
        direct['extra_body'] = extra_body
    return direct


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


def _extract_response_incomplete_reason(response):
    """Return an incomplete reason string if a Responses API reply did not finish normally."""
    status = str(_get_attr(response, 'status', '') or '').lower()
    details = _get_attr(response, 'incomplete_details')
    reason = _get_attr(details, 'reason') if details else None
    if reason:
        return str(reason)
    if status == 'incomplete':
        return 'incomplete'
    return None


class DoubaoVLWrapper(BaseAPI):
    """Wrapper for ByteDance Volcano Ark Doubao multimodal models.

    Supports both the Chat Completions API (text and image inputs) and Volcano
    Ark's native Files API + Responses API for direct video evaluation when
    ``video_llm=True``, ``use_responses_api=True``, or any input item has
    ``type == 'video'``.

    ``convert_rgb=False`` preserves image mode and transparency using PNG
    (JPEG for CMYK), including resized or converted ``data:image/`` inputs.
    Set it to ``True`` for RGB/JPEG encoding.

    Vendor-specific fields not in the OpenAI Python SDK signature (such as
    Volcano Ark's ``thinking={'type': 'disabled'}``) are automatically packed
    into ``extra_body``.

    Limitations:
    - Remote ``http(s)://`` and ``tos://`` URLs are fetched directly by Volcano
      Ark servers with no client download fallback. Local video uploads via
      ``/api/v3/files`` support up to 512 MB.
    - ``fps`` comes from the model configuration (default ``1.0``) rather than
      dataset ``fps`` or ``nframe`` settings.
    - Using ``Doubao*`` / ``Seed*`` with ``--judge`` requires
      ``--judge-model-class DoubaoVL``.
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
                 api_base: str = None,
                 key: str = None,
                 img_size: int = -1,
                 max_file_size: int = MAX_IMAGE_SIZE,
                 convert_rgb: bool = False,
                 video_llm: bool = False,
                 use_responses_api: bool = False,
                 fps: float = 1.0,
                 upload_timeout: float = DEFAULT_UPLOAD_TIMEOUT,
                 upload_poll_interval: float = DEFAULT_UPLOAD_POLL_INTERVAL,
                 **kwargs):
        for unsupported in UNSUPPORTED_CLI_ARGS:
            if kwargs.pop(unsupported, False):
                logger.warning(f'DoubaoVLWrapper ignores unsupported argument `{unsupported}`.')
        if fps is not None and float(fps) <= 0:
            raise ValueError(f'fps must be positive when set, got {fps!r}')
        assert img_size > 0 or img_size == -1

        self.model = model
        self.cur_idx = 0
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.img_size = img_size
        self.max_file_size = max_file_size
        self.convert_rgb = convert_rgb
        self.VIDEO_LLM = bool(video_llm)
        self.use_responses_api = bool(use_responses_api)
        self.fps = float(fps) if fps is not None else None
        self.upload_timeout = float(upload_timeout)
        self.upload_poll_interval = float(upload_poll_interval)
        self._video_file_cache = {}
        self._video_cache_lock = threading.Lock()
        self._video_key_locks = {}

        if key is None:
            key = os.environ.get('DOUBAO_VL_KEY') or os.environ.get('ARK_API_KEY')
        assert key is not None, ('Please set the environment variable DOUBAO_VL_KEY or ARK_API_KEY.')
        self.key = key

        raw_base = (api_base or os.environ.get('DOUBAO_VL_API_BASE') or os.environ.get('ARK_API_BASE')
                    or DEFAULT_ARK_API_BASE)
        self.api_base = _normalize_ark_base_url(raw_base)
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

    def _needs_local_copy(self, msg_type, value) -> bool:
        """Whether a remote image has to be resized, or converted from an unsupported format."""
        mime = _guess_remote_mime(value) if msg_type == 'image' else ''
        if not mime:
            return False
        if not (self.img_size > 0 or mime not in SUPPORTED_IMAGE_MIMES):
            return False
        return _can_localize_remote_image(value)

    def preproc_content(self, inputs):
        """Keep remote image/video references unchanged and delegate the rest to BaseAPI.

        BaseAPI downloads http(s) media, converts data:image/ inputs to RGB via
        decode_base64_to_image, and rejects tos:// and data:video values.
        """
        content_type = self.check_content(inputs)
        if content_type == 'dict' and _is_remote(inputs.get('type'), inputs.get('value')):
            inputs = [inputs]
        elif content_type not in ('liststr', 'listdict'):
            return super().preproc_content(inputs)

        result = []
        for item in inputs:
            if isinstance(item, str):
                msg_type, value = _infer_remote_type(item), item
            else:
                msg_type, value = item.get('type'), item.get('value')
            if _is_remote(msg_type, value) and (
                _is_data_image(value) or not self._needs_local_copy(msg_type, value)
            ):
                result.append(dict(type=msg_type, value=value))
            else:
                result.extend(super().preproc_content([item]))
        return result

    def _encode_pil_image(self, img: Image.Image) -> str:
        """Encode an opened PIL image as a base64 data URL within max_file_size."""
        fmt = 'JPEG' if self.convert_rgb or img.mode == 'CMYK' else 'PNG'
        if fmt == 'JPEG' and img.mode not in ('RGB', 'L', '1', 'CMYK', 'YCbCr'):
            img = img.convert('RGB')
        header = f'data:{Image.MIME[fmt]};base64,'
        b64 = encode_image_to_base64(
            img,
            target_size=self.img_size,
            fmt=fmt,
            max_file_size=max(1, int(self.max_file_size) - len(header)),
            convert_rgb=self.convert_rgb,
        )
        return f'{header}{b64}'

    def _encode_image(self, image_path: str) -> str:
        """Encode a local image file as a base64 data URL."""
        with Image.open(image_path) as img:
            return self._encode_pil_image(img)

    def _encode_data_image(self, data_url: str) -> str:
        """Re-encode a base64 image data URL in memory without losing transparency."""
        _, _, encoded = data_url.partition(',')
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
            return self._encode_pil_image(img)

    def _resolve_image_url(self, value: str) -> str:
        if _is_data_image(value):
            return self._encode_data_image(value) if self._needs_local_copy('image', value) else value
        if _is_remote('image', value):
            return value
        return self._encode_image(value)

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
        if isinstance(inputs, str):
            return [dict(type='text', text=inputs)]
        assert np.all([isinstance(x, dict) for x in inputs])
        has_images = np.sum([x['type'] == 'image' for x in inputs])
        if has_images:
            content_list = []
            for msg in inputs:
                if msg['type'] == 'text':
                    content_list.append(dict(type='text', text=msg['value']))
                elif msg['type'] == 'image':
                    img_struct = dict(url=self._resolve_image_url(msg['value']))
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
            return any(
                isinstance(item, dict) and item.get('type') == 'video'
                for turn in inputs
                if isinstance(turn.get('content'), list)
                for item in turn.get('content', [])
            )
        return any(isinstance(item, dict) and item.get('type') == 'video' for item in inputs)

    def _upload_video_ark(self, video_path: str) -> str:
        """Upload a local video via Volcano Ark Files API and wait until active.

        Concurrent calls for the same ``(path, fps)`` share one upload; different
        videos upload in parallel.
        """
        abs_path = osp.abspath(video_path)
        if not osp.isfile(abs_path):
            raise FileNotFoundError(f'Video file not found: {video_path}')
        size = osp.getsize(abs_path)
        if size > MAX_VIDEO_UPLOAD_SIZE:
            raise ValueError(
                f'Video file {video_path!r} ({size} bytes) exceeds Volcano Ark 512 MB upload limit.'
            )

        cache_key = (abs_path, self.fps)
        with self._video_cache_lock:
            key_lock = self._video_key_locks.setdefault(cache_key, threading.Lock())
        with key_lock:
            if cache_key not in self._video_file_cache:
                self._video_file_cache[cache_key] = self._post_and_poll_video_ark(abs_path, video_path)
            return self._video_file_cache[cache_key]

    def _post_and_poll_video_ark(self, abs_path: str, display_path: str) -> str:
        """Upload one video file to Volcano Ark Files API and poll until active."""
        create_kwargs = {}
        if self.fps is not None:
            create_kwargs['extra_body'] = {'preprocess_configs': {'video': {'fps': self.fps}}}
        with open(abs_path, 'rb') as fh:
            uploaded = self.client.files.create(
                file=fh,
                purpose='user_data',
                **create_kwargs,
            )

        file_id = _get_attr(uploaded, 'id')
        if not file_id:
            raise RuntimeError(f'Volcano Ark file upload returned no file ID for {display_path!r}.')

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

        return file_id

    def prepare_responses_content(self, inputs, role: str = 'user'):
        """Convert VLMEvalKit items into Volcano Ark Responses API content blocks."""
        text_type = 'output_text' if role == 'assistant' else 'input_text'
        if isinstance(inputs, str):
            return [dict(type=text_type, text=inputs)] if inputs else []

        assert np.all([isinstance(x, dict) for x in inputs])
        content_list = []
        for msg in inputs:
            msg_type = msg['type']
            if msg_type == 'text':
                if role == 'assistant' and not msg['value']:
                    continue
                content_list.append(dict(type=text_type, text=msg['value']))
            elif msg_type == 'image':
                content_list.append(dict(type='input_image', image_url=self._resolve_image_url(msg['value'])))
            elif msg_type == 'video':
                video_val = str(msg['value'])
                if _is_remote('video', video_val):
                    video_block = dict(type='input_video', video_url=video_val)
                    if self.fps is not None:
                        video_block['fps'] = self.fps
                    content_list.append(video_block)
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
                role = item['role']
                parts = self.prepare_responses_content(item['content'], role=role)
                if role == 'assistant' and not parts:
                    continue
                input_msgs.append(dict(role=role, content=parts))
        else:
            input_msgs.append(dict(role='user', content=self.prepare_responses_content(inputs, role='user')))
        return input_msgs

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        kwargs.pop('dataset', None)
        for unsupported in UNSUPPORTED_CLI_ARGS:
            if kwargs.pop(unsupported, False):
                logger.warning(f'DoubaoVLWrapper ignores unsupported argument `{unsupported}`.')

        if system_prompt is None and self.system_prompt:
            has_system_turn = (
                isinstance(inputs, list)
                and inputs
                and isinstance(inputs[0], dict)
                and inputs[0].get('role') == 'system'
            )
            if not has_system_turn:
                system_prompt = self.system_prompt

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
                )
                if temperature is not None:
                    payload['temperature'] = temperature
                payload.update(_split_sdk_kwargs(self.client.responses.create, kwargs))
                response = self.client.responses.create(**payload)
                err_obj = _get_attr(response, 'error')
                status = str(_get_attr(response, 'status', '') or '').lower()
                if err_obj or status in ('failed', 'cancelled'):
                    logger.error(f'DoubaoVL Responses API failed (status={status!r}, error={err_obj!r}).')
                    return ret_code, answer, response

                incomplete_reason = _extract_response_incomplete_reason(response)
                extracted = _extract_response_text(response)
                if extracted:
                    if incomplete_reason and _has_unfinished_think(extracted):
                        logger.error(
                            f'DoubaoVL Responses API hit max_output_tokens={max_tokens} '
                            f'before finishing <think> (reason={incomplete_reason}).'
                        )
                    else:
                        answer = extracted
                        ret_code = 0
                        if incomplete_reason and self.verbose:
                            logger.warning(
                                f'DoubaoVL Responses API finished incomplete '
                                f'(reason={incomplete_reason}, max_output_tokens={max_tokens}); '
                                'output may be truncated.'
                            )
                else:
                    logger.error('DoubaoVL Responses API returned empty output text.')
            except Exception as err:
                logger.error(f'{type(err)}: {err}')
                if response is not None:
                    logger.error(response.text if hasattr(response, 'text') else response)
            return ret_code, answer, response

        try:
            input_msgs = self.prepare_inputs(inputs, system_prompt)
        except Exception as err:
            logger.error(f'{type(err)}: {err}')
            return ret_code, answer, str(err)

        payload = dict(
            model=self.endpoint,
            messages=input_msgs,
            max_tokens=max_tokens,
        )
        if temperature is not None:
            payload['temperature'] = temperature
        payload.update(_split_sdk_kwargs(self.client.chat.completions.create, kwargs))
        try:
            response = self.client.chat.completions.create(**payload)
            choices = _get_attr(response, 'choices') or []
            if not choices:
                logger.error('DoubaoVL Chat Completions API returned no choices.')
                return ret_code, answer, response
            choice = choices[0]
            finish_reason = _get_attr(choice, 'finish_reason')
            content = _get_attr(_get_attr(choice, 'message'), 'content')
            if isinstance(content, str) and content.strip():
                if finish_reason == 'length' and _has_unfinished_think(content):
                    logger.error(
                        f'DoubaoVL Chat Completions hit max_tokens={max_tokens} before finishing <think>.'
                    )
                else:
                    answer = content.strip()
                    ret_code = 0
                    if finish_reason == 'length' and self.verbose:
                        logger.warning(
                            f'DoubaoVL Chat Completions hit max_tokens={max_tokens} '
                            '(finish_reason="length"); output may be truncated.'
                        )
            else:
                logger.error('DoubaoVL Chat Completions API returned empty content.')
        except Exception as err:
            logger.error(f'{type(err)}: {err}')
            if response is not None:
                logger.error(response.text if hasattr(response, 'text') else response)

        return ret_code, answer, response


class DoubaoVL(DoubaoVLWrapper):

    def generate(self, message, dataset=None, **kwargs):
        return super(DoubaoVL, self).generate(message, dataset=dataset, **kwargs)


if __name__ == '__main__':
    # export DOUBAO_VL_KEY='' (or ARK_API_KEY='')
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
