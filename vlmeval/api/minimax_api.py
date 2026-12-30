"""
MiniMax API support for text and multimodal (image/video) evaluation.
OpenAI-compatible chat completions endpoint with native video upload via
MiniMax Files API (/v1/files/upload -> mm_file://{file_id}).

Set MINIMAX_API_KEY (and optionally MINIMAX_API_BASE / MINIMAX_BASE_URL) or pass key=...
Global platform default: https://api.minimax.io/v1
China platform keys: set MINIMAX_API_BASE=https://api.minimax.cn/v1 (or https://api.minimaxi.com/v1)
Models: MiniMax-M4, MiniMax-M3, MiniMax-M2.7
API docs: https://platform.minimaxi.com/document/guides/chat-model/text-generation
"""
import base64
import io
import json
import mimetypes
import os
import re
import threading
from urllib.parse import urlsplit

import requests
import validators
from PIL import Image

from vlmeval.smp import encode_image_to_base64, get_logger
from .base import BaseAPI

MINIMAX_API_BASE = 'https://api.minimax.io/v1/chat/completions'
MIN_TEMPERATURE = 0.01
MAX_TEMPERATURE = 1.0
# References that MiniMax fetches or resolves itself, so they are sent as is.
REMOTE_PREFIXES = {
    'image': ('http://', 'https://', 'data:image/'),
    'video': ('http://', 'https://', 'mm_file://', 'data:video/'),
}
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # MiniMax rejects larger URL or base64 images
SUPPORTED_IMAGE_MIMES = ('image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/webp')
UNSUPPORTED_CLI_ARGS = ('local_media', 'stream', 'custom_prompt')
logger = get_logger(__name__)


def _resolve_endpoints(api_base: str):
    """Resolve chat completions URL and file upload URL from an API base."""
    normalized = api_base.strip().rstrip('/')
    if normalized.endswith('/chat/completions'):
        root = normalized[:-len('/chat/completions')]
        return normalized, f'{root}/files/upload'
    if normalized.endswith('/v1'):
        return f'{normalized}/chat/completions', f'{normalized}/files/upload'
    if not urlsplit(normalized).path:
        return f'{normalized}/v1/chat/completions', f'{normalized}/v1/files/upload'
    return normalized, f'{normalized}/files/upload'


def _clamp_temperature(temperature):
    """Clamp temperature into MiniMax's valid (0.0, 1.0] range."""
    if temperature is None:
        return None
    if temperature <= 0:
        return MIN_TEMPERATURE
    if temperature > MAX_TEMPERATURE:
        return MAX_TEMPERATURE
    return temperature


def _is_remote(msg_type, value) -> bool:
    """Whether an image/video value is a remote reference rather than a local path."""
    return isinstance(value, str) and value.lower().startswith(REMOTE_PREFIXES.get(msg_type, ()))


def _is_data_image(value) -> bool:
    """Whether a value is an inline image data URL."""
    return isinstance(value, str) and value.lower().startswith('data:image/')


def _guess_remote_mime(value: str) -> str:
    """Guess the MIME type of a data URL or an http(s) URL, or return '' if it is not visible."""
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
    if value.lower().startswith(('http://', 'https://')):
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
    suffix = os.path.splitext(urlsplit(value).path)[1].lower()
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


class MiniMaxAPI(BaseAPI):
    """MiniMax API wrapper supporting text, image, and native video inputs.

    ``convert_rgb=False`` preserves image mode and transparency using PNG
    (JPEG for CMYK), including resized or converted ``data:image/`` inputs.
    Set it to ``True`` for RGB/JPEG encoding.

    ``reasoning_split`` (optional ``bool``) controls whether MiniMax separates
    chain-of-thought into ``reasoning_details``/``reasoning_content`` instead
    of inline ``<think>`` tags. Extra generation parameters (e.g. ``top_p`` or
    ``--extra-body``) are forwarded to the chat completions payload.

    Limitations:
    - Remote ``http(s)://`` URLs are fetched by MiniMax servers directly (10 MB
      per image, 50 MB per video) with no client download fallback. Local video
      uploads support up to 512 MB and 30 minutes.
    - ``fps`` comes from the model configuration rather than dataset ``fps`` or
      ``nframe`` settings.
    - Using ``MiniMax-*`` with ``--judge`` requires ``--judge-model-class MiniMaxAPI``.
    """

    is_api: bool = True

    def __init__(
        self,
        model: str = 'MiniMax-M3',
        key: str = None,
        api_base: str = None,
        retry: int = 10,
        wait: int = 1,
        system_prompt: str = None,
        verbose: bool = True,
        temperature: float = 0,
        max_tokens: int = 2048,
        timeout: int = 300,
        img_size: int = -1,
        max_file_size: int = MAX_IMAGE_SIZE,
        convert_rgb: bool = False,
        video_llm: bool = False,
        fps: float = None,
        video_detail: str = None,
        upload_timeout: int = 600,
        reasoning_split: bool = None,
        **kwargs,
    ):
        for unsupported in UNSUPPORTED_CLI_ARGS:
            if kwargs.pop(unsupported, False):
                logger.warning(f'MiniMaxAPI ignores unsupported argument `{unsupported}`.')
        if fps is not None and fps <= 0:
            raise ValueError(f'fps must be positive when set, got {fps!r}')

        self.model = model
        self.key = key or os.environ.get('MINIMAX_API_KEY')
        raw_base = (api_base or os.environ.get('MINIMAX_API_BASE') or os.environ.get('MINIMAX_BASE_URL')
                    or MINIMAX_API_BASE)
        self.api_base, self.upload_url = _resolve_endpoints(raw_base)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        assert img_size > 0 or img_size == -1
        self.img_size = img_size
        self.max_file_size = max_file_size
        self.convert_rgb = convert_rgb
        self.VIDEO_LLM = bool(video_llm)
        self.fps = fps
        self.video_detail = video_detail
        self.upload_timeout = upload_timeout
        self.reasoning_split = reasoning_split
        self._upload_lock = threading.Lock()
        self._uploaded_files = {}
        self._path_locks = {}

        if not self.key:
            raise ValueError('MiniMax API key is required. Set MINIMAX_API_KEY or pass key=...')

        super().__init__(
            retry=retry,
            wait=wait,
            system_prompt=system_prompt,
            verbose=verbose,
            **kwargs,
        )

        logger.info(f'MiniMaxAPI: model={self.model}, api_base={self.api_base}, '
                    f'VIDEO_LLM={self.VIDEO_LLM}')

    def _needs_local_copy(self, msg_type, value) -> bool:
        """Whether a remote image has to be resized, or converted from a format MiniMax rejects.

        URLs whose type is not visible or that BaseAPI/Pillow cannot decode locally are sent as is.
        """
        mime = _guess_remote_mime(value) if msg_type == 'image' else ''
        if not mime:
            return False
        if not (self.img_size > 0 or mime not in SUPPORTED_IMAGE_MIMES):
            return False
        return _can_localize_remote_image(value)

    def preproc_content(self, inputs):
        """Keep remote image/video references unchanged and delegate the rest to BaseAPI.

        BaseAPI downloads http(s) media, converts data:image/ inputs to RGB via
        decode_base64_to_image, and rejects mm_file:// and data:video values.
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

    def _upload_video_minimax(self, video_path: str) -> str:
        """Upload a local video to MiniMax Files API and return an mm_file:// URI.

        Concurrent calls for the same path share one upload; different paths upload in parallel.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f'Video file not found: {video_path}')

        abs_path = os.path.abspath(video_path)
        with self._upload_lock:
            path_lock = self._path_locks.setdefault(abs_path, threading.Lock())
        with path_lock:
            if abs_path not in self._uploaded_files:
                self._uploaded_files[abs_path] = self._post_video(abs_path)
            return self._uploaded_files[abs_path]

    def _post_video(self, abs_path: str) -> str:
        """Send one upload request and return the resulting mm_file:// URI."""
        mime_type = mimetypes.guess_type(abs_path)[0] or 'video/mp4'
        with open(abs_path, 'rb') as fh:
            resp = requests.post(
                self.upload_url,
                headers={'Authorization': f'Bearer {self.key}'},
                data={'purpose': 'video_understanding'},
                files={'file': (os.path.basename(abs_path), fh, mime_type)},
                timeout=self.upload_timeout,
            )

        if not (200 <= resp.status_code < 300):
            raise RuntimeError(f'MiniMax file upload failed ({resp.status_code}): {resp.text[:300]}')

        try:
            payload = resp.json()
        except ValueError as err:
            raise RuntimeError(f'MiniMax file upload returned invalid JSON: {resp.text[:300]}') from err
        base_resp = payload.get('base_resp') or {}
        if base_resp.get('status_code') not in (None, 0):
            raise RuntimeError(f"MiniMax file upload error ({base_resp.get('status_code')}): "
                               f"{base_resp.get('status_msg', '')}")

        file_id = (payload.get('file') or {}).get('file_id') or payload.get('id') or payload.get('file_id')
        if not file_id:
            raise RuntimeError(f'MiniMax file upload returned no file_id: {payload}')

        return f'mm_file://{file_id}'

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

    def _prepare_content(self, items):
        """Convert VLMEvalKit message items into text or multimodal content blocks."""
        if isinstance(items, str):
            return items

        has_media = any(x.get('type') in ('image', 'video') for x in items)
        if not has_media:
            return '\n'.join(x['value'] for x in items if x.get('type') == 'text')

        content = []
        for item in items:
            msg_type = item.get('type')
            value = item.get('value')
            if msg_type == 'text':
                content.append({'type': 'text', 'text': value})
            elif msg_type == 'image':
                if _is_data_image(value):
                    image_url = self._encode_data_image(value) if self._needs_local_copy('image', value) else value
                elif _is_remote('image', value):
                    image_url = value
                else:
                    image_url = self._encode_image(value)
                content.append({'type': 'image_url', 'image_url': {'url': image_url}})
            elif msg_type == 'video':
                if _is_remote('video', value):
                    video_url = value
                else:
                    video_url = self._upload_video_minimax(value)
                video_block = {'url': video_url}
                if self.video_detail:
                    video_block['detail'] = self.video_detail
                if self.fps is not None:
                    video_block['fps'] = self.fps
                content.append({'type': 'video_url', 'video_url': video_block})
            else:
                raise ValueError(f'Unsupported input type for MiniMaxAPI: {msg_type!r}')

        return content

    def _prepare_messages(self, inputs, system_prompt=None):
        """Build OpenAI-style messages from VLMEvalKit input format."""
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})

        # Handle multi-turn chat format
        if inputs and isinstance(inputs[0], dict) and 'role' in inputs[0]:
            for item in inputs:
                content_parts = item.get('content', [])
                content = self._prepare_content(content_parts)
                messages.append({'role': item['role'], 'content': content or ''})
        else:
            content = self._prepare_content(inputs)
            messages.append({'role': 'user', 'content': content or ''})

        return messages

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        kwargs.pop('dataset', None)
        extra_body = kwargs.pop('extra_body', None)
        if isinstance(extra_body, dict):
            kwargs = {**extra_body, **kwargs}
        for unsupported in UNSUPPORTED_CLI_ARGS:
            if kwargs.pop(unsupported, False):
                logger.warning(f'MiniMaxAPI ignores unsupported argument `{unsupported}`.')

        temperature = _clamp_temperature(kwargs.pop('temperature', self.temperature))
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        reasoning_split = kwargs.pop('reasoning_split', self.reasoning_split)

        try:
            messages = self._prepare_messages(inputs, system_prompt)
        except Exception as err:
            if self.verbose:
                logger.error(f'{type(err).__name__}: {err}')
            return -1, self.fail_msg, str(err)

        payload = {k: v for k, v in kwargs.items() if v is not None}
        payload.update({
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
        })
        if temperature is not None:
            payload['temperature'] = temperature
        if reasoning_split is not None:
            payload['reasoning_split'] = bool(reasoning_split)

        try:
            response = requests.post(
                self.api_base,
                headers={
                    'Authorization': f'Bearer {self.key}',
                    'Content-Type': 'application/json',
                },
                data=json.dumps(payload),
                timeout=self.timeout * 1.1,
            )
        except Exception as err:
            if self.verbose:
                logger.error(f'{type(err).__name__}: {err}')
            return -1, self.fail_msg, str(err)

        ret_code = response.status_code
        ret_code = 0 if (200 <= ret_code < 300) else ret_code
        answer = self.fail_msg

        try:
            data = response.json()
            base_resp = data.get('base_resp') or {}
            ret_code = ret_code or base_resp.get('status_code') or 0
            if ret_code != 0:
                if self.verbose:
                    logger.error(f'MiniMaxAPI returned an error: {response.text}')
                return ret_code, answer, response

            choices = data.get('choices') or []
            if not choices:
                ret_code = -1
                if self.verbose:
                    logger.error(f'MiniMaxAPI returned no choices: {response.text}')
                return ret_code, answer, response

            choice = choices[0]
            finish_reason = choice.get('finish_reason')
            content = (choice.get('message') or {}).get('content')
            if isinstance(content, str) and content.strip():
                if finish_reason == 'length' and _has_unfinished_think(content):
                    ret_code = -1
                    if self.verbose:
                        logger.error(
                            f'MiniMaxAPI hit max_tokens={max_tokens} before finishing <think>: {response.text}'
                        )
                else:
                    answer = content.strip()
                    if finish_reason == 'length' and self.verbose:
                        logger.warning(
                            f'MiniMaxAPI response hit max_tokens={max_tokens} (finish_reason="length"); '
                            'output may be truncated.'
                        )
            else:
                ret_code = -1
                if self.verbose:
                    logger.error(f'MiniMaxAPI returned empty content: {response.text}')
        except Exception as err:
            if ret_code == 0:
                ret_code = -1
            if self.verbose:
                logger.error(f'{type(err).__name__}: {err}')
                logger.error(response.text)

        return ret_code, answer, response
