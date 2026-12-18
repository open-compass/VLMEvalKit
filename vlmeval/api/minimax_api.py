"""
MiniMax API support for text and multimodal (image/video) evaluation.
OpenAI-compatible chat completions endpoint with native video upload via
MiniMax Files API (/v1/files/upload -> mm_file://{file_id}).

Set MINIMAX_API_KEY (and optionally MINIMAX_API_BASE / MINIMAX_BASE_URL) or pass key=...
Models: MiniMax-M4, MiniMax-M3, MiniMax-M2.7
API docs: https://platform.minimaxi.com/document/guides/chat-model/text-generation
"""
import base64
import io
import json
import mimetypes
import os
import threading

import requests
from PIL import Image

from vlmeval.smp.log import get_logger
from .base import BaseAPI

MINIMAX_API_BASE = 'https://api.minimax.io/v1/chat/completions'
MIN_TEMPERATURE = 0.01
MAX_TEMPERATURE = 1.0
logger = get_logger(__name__)


def _resolve_endpoints(api_base: str):
    """Resolve chat completions URL and file upload URL from an API base."""
    normalized = api_base.rstrip('/')
    if normalized.endswith('/chat/completions'):
        root = normalized[:-len('/chat/completions')]
        return normalized, f'{root}/files/upload'
    if normalized.endswith('/v1'):
        return f'{normalized}/chat/completions', f'{normalized}/files/upload'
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


def _encode_image_data_url(image_path: str, img_size: int = -1) -> str:
    """Encode a local image file as a base64 JPEG data URL."""
    with Image.open(image_path) as img:
        if img.mode in ('RGBA', 'P', 'LA'):
            img = img.convert('RGB')
        if img_size and img_size > 0:
            img.thumbnail((img_size, img_size))
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f'data:image/jpeg;base64,{b64}'


class MiniMaxAPI(BaseAPI):
    """MiniMax API wrapper supporting text, image, and native video inputs."""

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
        video_llm: bool = False,
        fps: float = None,
        video_detail: str = None,
        upload_timeout: int = 600,
        **kwargs,
    ):
        self.model = model
        self.key = key or os.environ.get('MINIMAX_API_KEY')
        raw_base = (api_base or os.environ.get('MINIMAX_API_BASE') or os.environ.get('MINIMAX_BASE_URL')
                    or MINIMAX_API_BASE)
        self.api_base, self.upload_url = _resolve_endpoints(raw_base)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.img_size = img_size
        self.VIDEO_LLM = bool(video_llm)
        self.fps = fps
        self.video_detail = video_detail
        self.upload_timeout = upload_timeout
        self._upload_lock = threading.Lock()
        self._uploaded_files = {}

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

    def _upload_video_minimax(self, video_path: str) -> str:
        """Upload a local video to MiniMax Files API and return an mm_file:// URI."""
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f'Video file not found: {video_path}')

        abs_path = os.path.abspath(video_path)
        with self._upload_lock:
            if abs_path in self._uploaded_files:
                return self._uploaded_files[abs_path]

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

        payload = resp.json()
        base_resp = payload.get('base_resp') or {}
        if base_resp.get('status_code') not in (None, 0):
            raise RuntimeError(f"MiniMax file upload error ({base_resp.get('status_code')}): "
                               f"{base_resp.get('status_msg', '')}")

        file_id = (payload.get('file') or {}).get('file_id') or payload.get('id') or payload.get('file_id')
        if not file_id:
            raise RuntimeError(f'MiniMax file upload returned no file_id: {payload}')

        uri = f'mm_file://{file_id}'
        with self._upload_lock:
            self._uploaded_files[abs_path] = uri
        return uri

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
                if isinstance(value, str) and value.startswith(('http://', 'https://', 'data:')):
                    image_url = value
                else:
                    image_url = _encode_image_data_url(value, img_size=self.img_size)
                content.append({'type': 'image_url', 'image_url': {'url': image_url}})
            elif msg_type == 'video':
                if isinstance(value, str) and value.startswith(('http://', 'https://', 'mm_file://', 'data:')):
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
        temperature = _clamp_temperature(kwargs.pop('temperature', self.temperature))
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)

        try:
            messages = self._prepare_messages(inputs, system_prompt)
        except Exception as err:
            if self.verbose:
                logger.error(f'{type(err).__name__}: {err}')
            return -1, self.fail_msg, str(err)

        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
        }
        if temperature is not None:
            payload['temperature'] = temperature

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
            choices = data.get('choices') or []
            if not choices:
                if base_resp.get('status_code') not in (None, 0):
                    ret_code = base_resp['status_code']
                elif ret_code == 0:
                    ret_code = -1
                if self.verbose:
                    logger.error(f'MiniMaxAPI returned no choices: {response.text}')
                return ret_code, answer, response

            content = choices[0].get('message', {}).get('content')
            if isinstance(content, str) and content.strip():
                answer = content.strip()
            else:
                if ret_code == 0:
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
