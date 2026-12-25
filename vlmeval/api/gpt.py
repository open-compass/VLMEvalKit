import base64
import copy as cp
import json
import math
import os
import time

import numpy as np
import requests
from PIL import Image

from vlmeval.smp import (encode_image_to_base64, get_logger, normalize_audio, parse_file,
                         resolve_media_source)
from vlmeval.smp.audio import AudioDownloadError
from . import telemetry
from .base import BaseAPI
from .openai_sdk import _apply_response_charset

logger = get_logger(__name__)

APIBASES = {
    'OFFICIAL': 'https://api.openai.com/v1/chat/completions',
}


def _parse_stream_chunk(chunk: dict):
    choices = chunk.get('choices', [])
    if not choices:
        return ''
    delta = choices[0].get('delta', {})
    if not isinstance(delta, dict):
        return ''
    return delta.get('content') or ''


def _collect_streaming_content(response, verbose=False):
    answer_parts = []
    chunk_count = 0
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        line = line.strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            if verbose:
                logger.warning(f'Invalid streaming chunk: {data[:120]}')
            continue
        if isinstance(chunk.get('usage'), dict):
            telemetry.observe(usage_raw=chunk['usage'])
        choices = chunk.get('choices') or []
        if choices and choices[0].get('finish_reason'):
            telemetry.observe(finish_reason=choices[0]['finish_reason'])
        part = _parse_stream_chunk(chunk)
        if part:
            answer_parts.append(part)
            chunk_count += 1
    answer = ''.join(answer_parts).strip()
    telemetry.mark_body_done()
    if verbose:
        logger.info(
            f'Streaming finished: chunks={chunk_count}, chars={len(answer)}'
        )
    return answer


def GPT_context_window(model):
    length_map = {
        'gpt-4': 8192,
        'gpt-4-0613': 8192,
        'gpt-4-turbo-preview': 128000,
        'gpt-4-1106-preview': 128000,
        'gpt-4-0125-preview': 128000,
        'gpt-4-vision-preview': 128000,
        'gpt-4-turbo': 128000,
        'gpt-4-turbo-2024-04-09': 128000,
        'gpt-3.5-turbo': 16385,
        'gpt-3.5-turbo-0125': 16385,
        'gpt-3.5-turbo-1106': 16385,
        'gpt-3.5-turbo-instruct': 4096,
    }
    if model in length_map:
        return length_map[model]
    else:
        return 128000


class OpenAIWrapper(BaseAPI):

    is_api: bool = True

    def __init__(self,
                 model: str = 'gpt-3.5-turbo-0613',
                 retry: int = 5,
                 key: str = None,
                 verbose: bool = False,
                 system_prompt: str = None,
                 temperature: float = 0,
                 timeout: int = 300,
                 api_base: str = None,
                 max_tokens: int = 2048,
                 img_size: int = -1,
                 total_img_size: int = -1,
                 max_file_size: int = 1e9,
                 img_detail: str = 'low',
                 use_azure: bool = False,
                 stream: bool = False,
                 response_charset: str = 'utf-8',
                 convert_rgb: bool = False,
                 **kwargs):
        """
        Args:
            convert_rgb: Convert RGBA/LA/P to RGB and encode as JPEG. Defaults
                to False to preserve mode and transparency with PNG (JPEG for CMYK).
            response_charset: Charset used to decode HTTP responses that do
                not declare a charset in the Content-Type header. Defaults to
                ``utf-8``. Set to ``None`` to keep requests' inferred encoding.
        """

        self.model = model
        self.cur_idx = 0
        self.fail_msg = 'Failed to obtain answer via API. '
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_azure = use_azure

        if 'step' in model:
            env_key = os.environ.get('STEPAI_API_KEY', '')
            if key is None:
                key = env_key
        elif 'yi-vision' in model:
            env_key = os.environ.get('YI_API_KEY', '')
            if key is None:
                key = env_key
        elif 'internvl2-pro' in model:
            env_key = os.environ.get('InternVL2_PRO_KEY', '')
            if key is None:
                key = env_key
        elif 'abab' in model:
            env_key = os.environ.get('MiniMax_API_KEY', '')
            if key is None:
                key = env_key
        elif 'moonshot' in model:
            env_key = os.environ.get('MOONSHOT_API_KEY', '')
            if key is None:
                key = env_key
        elif 'grok' in model:
            env_key = os.environ.get('XAI_API_KEY', '')
            if key is None:
                key = env_key
        elif 'gemini' in model and 'preview' in model:
            # Will only handle preview models
            env_key = os.environ.get('GOOGLE_API_KEY', '')
            if key is None:
                key = env_key
            # api_base = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        elif 'ernie' in model:
            env_key = os.environ.get('BAIDU_API_KEY', '')
            if key is None:
                key = env_key
            api_base = 'https://qianfan.baidubce.com/v2/chat/completions'
            self.baidu_appid = os.environ.get('BAIDU_APP_ID', None)
        else:
            if use_azure:
                env_key = os.environ.get('AZURE_OPENAI_API_KEY', None)
                assert env_key is not None, 'Please set the environment variable AZURE_OPENAI_API_KEY. '

                if key is None:
                    key = env_key
                assert isinstance(key, str), (
                    'Please set the environment variable AZURE_OPENAI_API_KEY to your openai key. '
                )
            else:
                env_key = os.environ.get('OPENAI_API_KEY', '')
                if key is None:
                    key = env_key

        self.key = key
        assert img_size > 0 or img_size == -1
        self.img_size = img_size
        assert total_img_size > 0 or total_img_size == -1
        self.total_img_size = total_img_size
        self.max_file_size = max_file_size
        self.convert_rgb = convert_rgb
        assert img_detail in ['high', 'low']
        self.img_detail = img_detail
        self.timeout = timeout
        self.stream = stream
        self.response_charset = response_charset
        self.is_max_completion_tokens = ('o1' in model) or ('o3' in model) or ('o4' in model) or ('gpt-5' in model)
        self.is_o_model = ('o1' in model) or ('o3' in model) or ('o4' in model)
        super().__init__(retry=retry, system_prompt=system_prompt, verbose=verbose, **kwargs)

        if use_azure:
            api_base_template = (
                '{endpoint}openai/deployments/{deployment_name}/chat/completions?api-version={api_version}'
            )
            endpoint = os.getenv('AZURE_OPENAI_ENDPOINT', None)
            assert endpoint is not None, 'Please set the environment variable AZURE_OPENAI_ENDPOINT. '
            deployment_name = os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME', None)
            assert deployment_name is not None, 'Please set the environment variable AZURE_OPENAI_DEPLOYMENT_NAME. '
            api_version = os.getenv('OPENAI_API_VERSION', None)
            assert api_version is not None, 'Please set the environment variable OPENAI_API_VERSION. '

            self.api_base = api_base_template.format(
                endpoint=os.getenv('AZURE_OPENAI_ENDPOINT'),
                deployment_name=os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'),
                api_version=os.getenv('OPENAI_API_VERSION')
            )
        else:
            if api_base is None:
                if 'OPENAI_API_BASE' in os.environ and os.environ['OPENAI_API_BASE'] != '':
                    logger.info('Environment variable OPENAI_API_BASE is set. Will use it as api_base. ')
                    api_base = os.environ['OPENAI_API_BASE']
                else:
                    api_base = 'OFFICIAL'

            assert api_base is not None

            if api_base in APIBASES:
                self.api_base = APIBASES[api_base]
            elif api_base.startswith('http'):
                self.api_base = api_base
            else:
                logger.error('Unknown API Base. ')
                raise NotImplementedError
            if os.environ.get('BOYUE', None):
                self.api_base = os.environ.get('BOYUE_API_BASE')
                self.key = os.environ.get('BOYUE_API_KEY')

        logger.info(f'Using API Base: {self.api_base}')

    def _request_headers(self):
        # Will send request if use Azure, dk how to use openai client for it
        if self.use_azure:
            headers = {'Content-Type': 'application/json', 'api-key': self.key}
        elif 'internvl2-pro' in self.model:
            headers = {'Content-Type': 'application/json', 'Authorization': self.key}
        else:
            headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}
        if hasattr(self, 'baidu_appid'):
            headers['appid'] = self.baidu_appid
        return headers

    def trace_capabilities(self):
        caps = {telemetry.CAPABILITY_USAGE}
        if not self.stream:
            return frozenset(caps)
        try:
            ret_code, _, _ = self.generate_inner(
                [{'type': 'text', 'value': 'ping'}],
                max_tokens=1,
                stream=True,
                stream_options={'include_usage': True},
            )
        except Exception:
            logger.warning('Trace stream_options probe failed; stream_options will not be added')
            return frozenset(caps)
        if ret_code == 0:
            caps.add(telemetry.CAPABILITY_STREAM_OPTIONS)
        return frozenset(caps)

    # inputs can be a lvl-2 nested list: [content1, content2, content3, ...]
    # content can be a string or a list of image & text
    def prepare_itlist(self, inputs):
        assert np.all([isinstance(x, dict) for x in inputs])
        has_images = np.sum([x['type'] == 'image' for x in inputs])
        image_num = len([x['type'] == 'image' for x in inputs])
        if has_images:
            content_list = []
            for msg in inputs:
                if msg['type'] == 'text' and msg['value']:  # Skip empty string
                    content_list.append(dict(type='text', text=msg['value']))
                elif msg['type'] == 'image':
                    from PIL import Image
                    img = Image.open(msg['value'])
                    target_size = math.inf
                    if self.img_size > 0:
                        target_size = self.img_size
                    if self.total_img_size > 0:
                        target_size = min(target_size, max(1, int(self.total_img_size / (image_num**0.5))))
                    target_size = -1 if math.isinf(target_size) else target_size
                    fmt = 'JPEG' if self.convert_rgb or img.mode == 'CMYK' else 'PNG'
                    b64 = encode_image_to_base64(
                        img, target_size=target_size, fmt=fmt,
                        max_file_size=self.max_file_size, convert_rgb=self.convert_rgb)
                    img_struct = dict(url=f'data:{Image.MIME[fmt]};base64,{b64}', detail=self.img_detail)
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

    def generate_inner(self, inputs, system_prompt=None, **kwargs) -> str:
        input_msgs = self.prepare_inputs(inputs, system_prompt)
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)

        headers = self._request_headers()

        payload = dict(
            model=self.model,
            messages=input_msgs,
            n=1,
            temperature=temperature,
            **kwargs)
        stream = payload.pop('stream', self.stream)

        if self.is_max_completion_tokens:
            payload['max_completion_tokens'] = max_tokens
            payload.pop('temperature')
        else:
            payload['max_tokens'] = max_tokens

        if 'gemini' in self.model:
            payload.pop('max_tokens')
            payload.pop('n')
            payload['reasoning_effort'] = 'high'

        if 'openai.com' not in self.api_base and payload.get('n') == 1:
            payload.pop('n', None)
        if stream:
            payload['stream'] = True

        proxies = {}
        if os.getenv('http_proxy'):
            proxies['http'] = os.getenv('http_proxy')
        if os.getenv('https_proxy'):
            proxies['https'] = os.getenv('https_proxy')
        proxies = proxies or None

        response = telemetry.streaming_post(
            requests.post,
            self.api_base,
            payload,
            headers=headers,
            proxies=proxies,
            timeout=self.timeout * 1.1,
            stream=stream,
        )
        _apply_response_charset(response, self.response_charset)
        ret_code = response.status_code
        ret_code = 0 if (200 <= int(ret_code) < 300) else ret_code
        answer = self.fail_msg
        try:
            if stream and ret_code == 0:
                answer = _collect_streaming_content(response, verbose=self.verbose)
            else:
                resp_struct = json.loads(response.text)
                choices = resp_struct.get('choices') or []
                if choices and isinstance(choices[0], dict):
                    message = choices[0].get('message') or {}
                    answer = (message.get('content') or '').strip()
                    telemetry.observe(finish_reason=choices[0].get('finish_reason'))
                if isinstance(resp_struct.get('usage'), dict):
                    telemetry.observe(usage_raw=resp_struct['usage'])
                if ret_code != 0:
                    telemetry.observe(error_payload=resp_struct)
                telemetry.mark_body_done()
        except Exception as err:
            logger.error(f'{type(err)}: {err}')
            if self.verbose:
                logger.error(response.text if hasattr(response, 'text') else response)
            if ret_code != 0:
                try:
                    telemetry.observe(error_payload=json.loads(response.text))
                except Exception:
                    pass
        if ret_code != 0 and stream:
            try:
                telemetry.observe(error_payload=json.loads(response.text))
            except Exception:
                pass

        return ret_code, answer, response

    def get_image_token_len(self, img_path, detail='low'):
        import math
        if detail == 'low':
            return 85

        im = Image.open(img_path)
        height, width = im.size
        if width > 1024 or height > 1024:
            if width > height:
                height = int(height * 1024 / width)
                width = 1024
            else:
                width = int(width * 1024 / height)
                height = 1024

        h = math.ceil(height / 512)
        w = math.ceil(width / 512)
        total = 85 + 170 * h * w
        return total

    def get_token_len(self, inputs) -> int:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(self.model)
        except Exception as err:
            if 'gpt' in self.model.lower():
                if self.verbose:
                    logger.warning(f'{type(err)}: {err}')
                enc = tiktoken.encoding_for_model('gpt-4')
            else:
                return 0
        assert isinstance(inputs, list)
        tot = 0
        for item in inputs:
            if 'role' in item:
                tot += self.get_token_len(item['content'])
            elif item['type'] == 'text':
                tot += len(enc.encode(item['value']))
            elif item['type'] == 'image':
                tot += self.get_image_token_len(item['value'], detail=self.img_detail)
        return tot


class GPT4V(OpenAIWrapper):

    def generate(self, message, dataset=None):
        return super(GPT4V, self).generate(message)


class GPTAudio(OpenAIWrapper):
    """OpenAI Chat Completions wrapper for native text/audio models."""

    allowed_types = ['text', 'audio']
    _normalized_audio_key = '_gpt_audio_normalized_payload'

    def __init__(
        self,
        model='gpt-audio-1.5',
        audio_cache_dir=None,
        audio_sample_rate='auto',
        audio_channels='auto',
        audio_max_file_size=64 * 1024 ** 2,
        audio_max_payload_size=64 * 1024 ** 2,
        **kwargs,
    ):
        self.audio_cache_dir = audio_cache_dir
        self.audio_sample_rate = audio_sample_rate
        self.audio_channels = audio_channels
        self.audio_max_file_size = audio_max_file_size
        self.audio_max_payload_size = audio_max_payload_size
        super().__init__(model=model, **kwargs)
        logger.info(f'Using provider=OpenAI, model={self.model}, audio_mode=native')

    def preproc_content(self, inputs):
        """Resolve audio to local paths after this provider's capability is known."""
        content_type = self.check_content(inputs)
        if content_type == 'liststr':
            result = []
            for value in inputs:
                mime, localized = parse_file(
                    value,
                    audio_max_file_size=self.audio_max_file_size,
                    probe_remote_audio=True,
                )
                if mime is None or mime == 'unknown':
                    result.append(dict(type='text', value=value))
                else:
                    result.append(dict(type=mime.split('/')[0], value=localized))
            return result
        if content_type in ('dict', 'listdict'):
            items = [inputs] if content_type == 'dict' else inputs
            for item in items:
                assert 'type' in item and 'value' in item
                assert item['type'] in self.allowed_types, f'Invalid input type: {item["type"]}'
                if item['type'] == 'audio' and self._normalized_audio_key in item:
                    continue
                if item['type'] == 'audio':
                    item['value'] = resolve_media_source(
                        item['value'],
                        max_file_size=self.audio_max_file_size,
                    )
                    continue
                mime, localized = parse_file(item['value'])
                if mime is None:
                    assert item['type'] == 'text', item['value']
                else:
                    assert mime.split('/')[0] == item['type']
                    item['value'] = localized
            return items
        return super().preproc_content(inputs)

    def _normalize_audio_once(self, message):
        """Normalize local audio before entering ``BaseAPI``'s retry loop."""
        message = cp.deepcopy(message)
        # Preserve message roles for BaseAPI.generate to extract the request's
        # system prompt after audio normalization.
        assert self.check_content(message) in ['str', 'dict', 'liststr', 'listdict'], (
            f'Invalid input type: {message}'
        )
        message = self.preproc_content(message)
        assert message is not None and self.check_content(message) == 'listdict'
        for item in message:
            assert item['type'] in self.allowed_types, f'Invalid input type: {item["type"]}'
        if sum(item['type'] == 'audio' for item in message) > 1:
            raise ValueError('GPTAudio supports at most one audio item per user message.')

        normalized_message = []
        for item in message:
            item = dict(item)
            if item['type'] == 'audio':
                item[self._normalized_audio_key] = normalize_audio(
                    item.get('value'),
                    target_format='wav',
                    cache_dir=self.audio_cache_dir,
                    sample_rate=self.audio_sample_rate,
                    channels=self.audio_channels,
                    max_file_size=self.audio_max_file_size,
                    max_output_file_size=self.audio_max_payload_size,
                )
            normalized_message.append(item)
        return normalized_message

    def _normalize_audio_with_retries(self, message):
        for attempt in range(self.retry):
            try:
                return self._normalize_audio_once(message)
            except AudioDownloadError:
                if attempt + 1 >= self.retry:
                    raise
                time.sleep(self.wait)
        raise AssertionError('unreachable')

    @staticmethod
    def _serialize_audio_payload(audio):
        """Serialize a normalized payload into the OpenAI request schema."""
        return dict(
            type='input_audio',
            input_audio=dict(
                data=base64.b64encode(audio.data).decode('ascii'),
                format=audio.format,
            ),
        )

    def generate(self, message, dataset=None, **kwargs):
        # ``dataset`` is runner metadata, not part of the OpenAI request schema.
        message = self._normalize_audio_with_retries(message)
        return super().generate(message, **kwargs)

    def chat(self, messages, **kwargs):
        """Normalize each turn once without mutating the caller's history."""
        messages = cp.deepcopy(messages)
        for message in messages:
            assert isinstance(message, dict) and 'role' in message and 'content' in message
            message['content'] = self._normalize_audio_with_retries(message['content'])
        return super().chat(messages, **kwargs)

    def prepare_itlist(self, inputs):
        if not isinstance(inputs, list) or not all(isinstance(item, dict) for item in inputs):
            raise TypeError('GPTAudio inputs must be a list of content dictionaries.')

        audio_items = [item for item in inputs if item.get('type') == 'audio']
        if len(audio_items) > 1:
            raise ValueError('GPTAudio supports at most one audio item per user message.')

        text_content = []
        audio_content = []
        for item in inputs:
            item_type = item.get('type')
            if item_type == 'text':
                if item.get('value'):
                    text_content.append(dict(type='text', text=item['value']))
            elif item_type == 'audio':
                audio = item.get(self._normalized_audio_key)
                if audio is None:
                    raise RuntimeError(
                        'GPTAudio provider serialization requires a normalized '
                        'AudioPayload.'
                    )
                audio_content.append(self._serialize_audio_payload(audio))
            else:
                raise ValueError(f'GPTAudio does not support input type: {item_type!r}.')

        # GPT Audio on the Azure endpoint is
        # order-sensitive: text after input_audio may be treated as a metadata
        # query instead of an instruction. MMSU has one audio item per prompt,
        # so canonicalize that provider payload without changing dataset prompts.
        return text_content + audio_content
