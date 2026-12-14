"""Optional API usage tracing. Never collect prompts, response text or credentials."""
import json
import logging
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path

logger = logging.getLogger(__name__)
enabled = os.environ.get('VLME_TRACE_USAGE') == '1'
_local = threading.local()
# Normalized token counters for one API request. Values are as reported by the
# provider; null means not reported (except total_tokens, which may be derived).
# Detail counters are subsets of the main counters, not extra tokens: do not add
# them to prompt_tokens / completion_tokens / total_tokens.
TOKEN_FIELDS = (
    # All input tokens billed for the request (text, images, system prompt, history).
    # OpenAI: prompt_tokens / input_tokens. Claude: input_tokens, which excludes
    # cache reads and writes (see cached_input_tokens / cache_write_tokens).
    'prompt_tokens',
    # All output tokens, visible answer plus hidden reasoning/thinking.
    'completion_tokens',
    # Provider-reported total; when absent, prompt_tokens + completion_tokens.
    'total_tokens',
    # Hidden reasoning/thinking tokens; a subset of completion_tokens.
    'reasoning_tokens',
    # Input tokens served from the prompt cache. OpenAI: a subset of prompt_tokens.
    # Claude: cache_read_input_tokens, reported separately from input_tokens.
    'cached_input_tokens',
    # Input tokens written to the prompt cache (Claude/Bedrock cache creation);
    # reported separately from prompt_tokens.
    'cache_write_tokens',
)


def enable():
    global enabled
    enabled = True
    os.environ['VLME_TRACE_USAGE'] = '1'


def disable():
    """Turn tracing off, including for worker processes that read the environment."""
    global enabled
    enabled = False
    os.environ.pop('VLME_TRACE_USAGE', None)


def usage_dict(value):
    """Convert only a usage object, never an entire SDK response."""
    if isinstance(value, dict):
        return value
    if value is not None and hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if value is not None and hasattr(value, 'to_dict'):
        return value.to_dict()
    return None


def extract_trace_data(log):
    """Extract usage and finish reason from one API response log."""
    result = dict(usage_raw=None, finish_reason=None)
    if log is None or isinstance(log, dict):
        return result

    result['usage_raw'] = usage_dict(getattr(log, '_vlme_usage', None))
    finish_reason = getattr(log, '_vlme_finish_reason', None)
    if not finish_reason:
        finish_reason = getattr(log, 'finish_reason', None) or getattr(log, 'stop_reason', None)
    if finish_reason:
        result['finish_reason'] = str(finish_reason)

    usage = getattr(log, 'usage', None)
    if result['usage_raw'] is None and usage is not None:
        result['usage_raw'] = usage_dict(usage)

    if isinstance(log, str):
        try:
            payload = json.loads(log)
        except (ValueError, TypeError):
            return result
    elif hasattr(log, 'model_dump'):
        try:
            payload = log.model_dump(mode='json')
        except Exception:
            return result
    elif hasattr(log, 'json'):
        try:
            payload = log.json()
        except Exception:
            return result
    else:
        return result

    if not isinstance(payload, dict):
        return result

    if result['usage_raw'] is None:
        result['usage_raw'] = usage_dict(payload.get('usage'))
    if result['finish_reason'] is not None:
        return result

    for key in ('finish_reason', 'stop_reason'):
        finish_reason = payload.get(key)
        if finish_reason:
            result['finish_reason'] = str(finish_reason)
            return result

    incomplete_details = payload.get('incomplete_details') or {}
    finish_reason = incomplete_details.get('reason') if isinstance(incomplete_details, dict) else None
    if finish_reason:
        result['finish_reason'] = str(finish_reason)
        return result

    choices = payload.get('choices') or []
    if choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get('finish_reason')
        if finish_reason:
            result['finish_reason'] = str(finish_reason)
            return result

    for item in payload.get('output') or []:
        if isinstance(item, dict) and item.get('finish_reason'):
            result['finish_reason'] = str(item['finish_reason'])
            return result

    finish_reason = payload.get('status')
    if finish_reason:
        result['finish_reason'] = str(finish_reason)
    return result


def normalize_usage(raw):
    raw = raw or {}

    def first(*paths):
        for path in paths:
            value = raw
            for key in path.split('.'):
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return value
        return None

    prompt_tokens = first('prompt_tokens', 'input_tokens', 'promptTokenCount',
                          'prompt_token_count', 'inputTokens')
    completion_tokens = first('completion_tokens', 'output_tokens', 'candidatesTokenCount',
                              'candidates_token_count', 'outputTokens')
    total_tokens = first('total_tokens', 'totalTokenCount', 'total_token_count', 'totalTokens')
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        # Claude does not report a total.
        total_tokens = prompt_tokens + completion_tokens

    return dict(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=first('completion_tokens_details.reasoning_tokens',
                               'output_tokens_details.thinking_tokens',
                               'output_tokens_details.reasoning_tokens',
                               'thoughtsTokenCount', 'thoughts_token_count'),
        cached_input_tokens=first('prompt_tokens_details.cached_tokens',
                                  'input_tokens_details.cached_tokens', 'cache_read_input_tokens',
                                  'cachedContentTokenCount', 'cached_content_token_count',
                                  'cacheReadInputTokens'),
        cache_write_tokens=first('cache_creation_input_tokens', 'cacheWriteInputTokens'),
    )


@dataclass
class CallRecord:
    index: str | None
    dataset: str | None
    model: str
    stage: str
    attempt: int
    request_start: str
    latency_s: float
    status_code: int | None
    ok: bool
    request_id: str | None
    usage_raw: dict | None
    usage_norm: dict
    finish_reason: str | None = None
    error_type: str | None = None
    provider_error_code: str | None = None


class _Collector:
    def __init__(self):
        self._local = threading.local()

    def push(self, record):
        if not hasattr(self._local, 'records'):
            self._local.records = []
        self._local.records.append(record)

    def drain(self):
        records = getattr(self._local, 'records', [])
        self._local.records = []
        return records


collector = _Collector()
drain = collector.drain


def reset():
    drain()


@contextmanager
def context(**values):
    previous = getattr(_local, 'context', {})
    _local.context = {**previous, **values}
    try:
        yield
    finally:
        _local.context = previous


def chat_attempt():
    return getattr(_local, 'context', {}).get('attempt', 0)


def active():
    """Trace only API calls made inside an inference call; judge calls are never traced."""
    return enabled and bool(getattr(_local, 'context', {}).get('collect'))


class TraceWriter:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, records):
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open('a+b') as f:
                    # A process may have stopped partway through its last JSON line.
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    if size:
                        f.seek(size - 1)
                        if f.read(1) != b'\n':
                            f.write(b'\n')
                    for record in records:
                        if isinstance(record, CallRecord):
                            record = asdict(record)
                        f.write((json.dumps(record, ensure_ascii=False) + '\n').encode('utf-8'))
                    f.flush()
            return True
        except Exception:
            logger.warning('Unable to write API usage trace: %s', self.path)
            return False


def _start_request(frame):
    frame['request_start'] = datetime.now().astimezone().isoformat()
    frame['t0'] = time.perf_counter()


def _payload_from_log(log):
    """Read a structured error payload without retaining the response body."""
    if isinstance(log, dict):
        return None
    if isinstance(log, str):
        try:
            payload = json.loads(log)
        except (ValueError, TypeError):
            return None
        return payload if isinstance(payload, dict) else None
    if hasattr(log, 'json'):
        try:
            payload = log.json()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            return payload
    if hasattr(log, 'model_dump'):
        try:
            payload = log.model_dump(mode='json')
        except Exception:
            payload = None
        if isinstance(payload, dict):
            return payload
    return None


def _error_text(log, payload):
    if isinstance(log, str):
        return log.lower()
    text = getattr(log, 'text', None)
    if isinstance(text, str):
        return text.lower()
    if payload is not None:
        try:
            return json.dumps(payload, ensure_ascii=False, default=str).lower()
        except Exception:
            pass
    return ''


def _string_code(value, status):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    value = str(value).strip()
    if (not value or value == str(status)
            or re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value) is None):
        return None
    return value


def _structured_error_code(log, status):
    payload = _payload_from_log(log)
    if payload is not None:
        error = payload.get('error')
        if isinstance(error, dict):
            for key in ('code', 'type', 'status'):
                code = _string_code(error.get(key), status)
                if code:
                    return code
        for key in ('error_code', 'type', 'code'):
            code = _string_code(payload.get(key), status)
            if code:
                return code


def _message_error_code(log, payload=None, status=None):
    if payload is None:
        payload = _payload_from_log(log)
    text = _error_text(log, payload)
    if any(term in text for term in (
        'context length', 'maximum context', 'context_length_exceeded',
        'too many tokens', 'prompt is too long',
    )):
        return 'context_length_exceeded'
    if status == 429 or any(term in text for term in ('rate limit', 'rate_limit')):
        return 'rate_limit'
    if any(term in text for term in (
        'invalid request', 'invalid_request', 'invalid parameter',
        'unrecognized request argument', 'validation error',
        'cannot unmarshal', 'missing required',
    )):
        return 'invalid_request'
    return None


def _provider_error_code(log, status):
    payload = _payload_from_log(log)
    return (_structured_error_code(log, status)
            or _message_error_code(log, payload, status))


def _exception_error_type(error):
    if error is None:
        return None
    name = type(error).__name__.lower()
    module = type(error).__module__.lower()
    if 'timeout' in name or 'timeout' in module:
        return 'timeout'
    if any(term in name or term in module for term in (
        'connection', 'connect', 'network', 'socket', 'dns',
    )):
        return 'connection_error'
    return 'exception'


def _error_metadata(frame, log, ret_code, status, answer):
    error_type = _exception_error_type(frame.get('exception'))
    if error_type is None and isinstance(status, int):
        if status == 429:
            error_type = 'http_429'
        elif 400 <= status < 500:
            provider_code = _structured_error_code(log, status) or ''
            provider_code = provider_code.lower()
            message_code = _message_error_code(log, status=status)
            if 'context_length' in provider_code or message_code == 'context_length_exceeded':
                error_type = 'context_length_exceeded'
            elif any(term in provider_code for term in (
                'invalid_request', 'invalid_parameter', 'bad_request',
            )):
                error_type = 'invalid_request'
            else:
                error_type = message_code or 'http_4xx'
        elif 500 <= status < 600:
            error_type = 'http_5xx'
    if error_type is None and isinstance(ret_code, int) and ret_code != 0:
        error_type = _exception_error_type(log) or 'exception'
    if error_type is None and ret_code == 0 and (
        not answer or frame.get('model').fail_msg in answer
    ):
        error_type = 'empty_response'
    if error_type is None:
        return None, None
    return error_type, _provider_error_code(log, status)


def _finish_request(frame, log, ret_code, answer):
    latency = time.perf_counter() - frame['t0']
    model = frame['model']
    try:
        if isinstance(log, dict):
            logger.warning(
                'Unexpected dict API log; usage and finish_reason metadata will be skipped'
            )
        trace_data = model.extract_trace_data(log)
        raw = trace_data['usage_raw']
        status = getattr(log, 'status_code', frame.get('http_status'))
        if not isinstance(status, int):
            status = ret_code if isinstance(ret_code, int) and ret_code > 0 else None
        headers = getattr(log, 'headers', {}) or {}
        request_id = headers.get('x-request-id') or headers.get('request-id')
        if not request_id:
            request_id = getattr(log, '_request_id', None)
        if not request_id:
            request_id = frame.get('request_id')
        if not isinstance(request_id, str):
            request_id = None
        ctx = getattr(_local, 'context', {})
        error_type, provider_error_code = _error_metadata(
            frame, log, ret_code, status, answer)
        record = CallRecord(
            index=ctx.get('index'), dataset=ctx.get('dataset'),
            model=str(getattr(model, 'model', getattr(model, 'model_id', type(model).__name__))),
            stage=ctx.get('stage', 'infer'), attempt=frame['attempt'],
            request_start=frame['request_start'], latency_s=latency,
            status_code=status,
            finish_reason=trace_data['finish_reason'],
            ok=ret_code == 0 and bool(answer) and model.fail_msg not in answer,
            request_id=request_id, usage_raw=raw, usage_norm=normalize_usage(raw),
            error_type=error_type, provider_error_code=provider_error_code,
        )
        collector.push(record)
    except Exception:
        logger.warning('Unable to collect API usage trace')


def call(model, inputs, attempt, kwargs):
    """Time one generate_inner invocation; preserve its result and exception semantics."""
    previous = getattr(_local, 'request', None)
    frame = dict(model=model, attempt=attempt)
    _local.request = frame
    _start_request(frame)
    try:
        result = model.generate_inner(inputs, **kwargs)
    except BaseException as error:
        if frame.get('pending', True):
            frame['exception'] = error
            _finish_request(frame, None, None, None)
        raise
    else:
        ret_code, answer, log = result
        if frame.get('pending', True):
            _finish_request(frame, log, ret_code, answer)
        return result
    finally:
        _local.request = previous


def sdk_http_hooks():
    """Observe SDK transport retries without changing the SDK retry policy."""
    return {'request': [_sdk_request], 'response': [_sdk_response]}


def sdk_http_client(client):
    """Finish transport failures before the SDK sleeps and retries send()."""
    send = client.send

    @wraps(send)
    def traced_send(*args, **kwargs):
        if not enabled:
            return send(*args, **kwargs)
        try:
            return send(*args, **kwargs)
        except BaseException as error:
            frame = getattr(_local, 'request', None)
            if frame is not None and frame.get('pending'):
                frame['exception'] = error
                _finish_request(frame, None, None, None)
                frame['pending'] = False
            raise

    client.send = traced_send
    return client


def _sdk_request(request):
    frame = getattr(_local, 'request', None) if enabled else None
    if frame is None:
        return
    if frame.get('sdk_started'):
        if frame.get('pending'):
            # No response hook ran: the previous request failed in the transport.
            _finish_request(frame, None, None, None)
        frame['attempt'] += 1
    frame['sdk_started'] = True
    frame['pending'] = True
    frame['http_status'] = None
    frame['request_id'] = None
    frame['exception'] = None
    _start_request(frame)


def _sdk_response(response):
    frame = getattr(_local, 'request', None) if enabled else None
    if frame is not None:
        frame['http_status'] = response.status_code
        frame['request_id'] = response.headers.get('x-request-id') or response.headers.get('request-id')
        if response.status_code >= 400:
            _finish_request(frame, response, response.status_code, None)
            frame['pending'] = False


def _rejects_stream_options(response):
    """True only when a 4xx error body names the parameter added for usage tracing."""
    if not 400 <= response.status_code < 500:
        return False
    try:
        body = response.text
    except Exception:
        return False
    return isinstance(body, str) and any(
        name in body for name in ('stream_options', 'include_usage'))


def streaming_post(post, url, payload, **kwargs):
    """Request streaming usage, with one explicit fallback for incompatible gateways."""
    added = active() and payload.get('stream') and 'stream_options' not in payload
    if added:
        payload['stream_options'] = {'include_usage': True}
    response = post(url, data=json.dumps(payload), **kwargs)
    # Other client errors (bad parameters, context length, images) are returned unchanged.
    if added and _rejects_stream_options(response):
        frame = getattr(_local, 'request', None)
        if frame is not None:
            _finish_request(frame, response, response.status_code, None)
            frame['attempt'] += 1
        logger.warning('Gateway rejected streaming usage options; retrying without stream_options')
        response.close()
        payload.pop('stream_options')
        if frame is not None:
            _start_request(frame)
        response = post(url, data=json.dumps(payload), **kwargs)
    return response


def read_records(path):
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding='utf-8', errors='replace') as f:
        for line in f:
            try:
                yield json.loads(line)
            except (ValueError, TypeError):
                logger.warning('Ignoring incomplete API trace record in %s', path)


def summarize(path):
    """Rebuild from the append-only trace, so checkpoint reuse never bills twice."""
    try:
        per_case = {}
        totals = _empty_summary_counts()
        successful_calls = _empty_summary_counts()
        failed_calls = _empty_summary_counts()
        retry_attempts = _empty_summary_counts()
        latencies = []
        covered = successful_count = 0
        for rec in read_records(path):
            latency = rec['latency_s']
            latencies.append(latency)
            usage = rec.get('usage_norm') or {}
            token_values = {key: usage.get(key) for key in TOKEN_FIELDS}
            usage_reported = any(value is not None for value in token_values.values())
            counts = dict(
                calls=1,
                failed_calls=int(not rec['ok']),
                retries=int(rec['attempt'] > 0),
                usage_reported_calls=int(usage_reported),
                usage_missing_calls=int(not usage_reported),
                token_usage_calls={
                    key: int(value is not None)
                    for key, value in token_values.items()
                },
            )
            counts.update(token_values)
            successful_count += int(rec['ok'])
            covered += int(rec['ok'] and usage_reported)
            _add_summary_counts(totals, counts)
            _add_summary_counts(successful_calls if rec['ok'] else failed_calls, counts)
            if rec['attempt'] > 0:
                _add_summary_counts(retry_attempts, counts)
            if rec['index'] is not None:
                case = per_case.setdefault(str(rec['index']), {
                    **_empty_summary_counts(), '_start': float('inf'), '_end': 0,
                })
                _add_summary_counts(case, counts)
                start = datetime.fromisoformat(rec['request_start']).timestamp()
                case['_start'] = min(case['_start'], start)
                case['_end'] = max(case['_end'], start + latency)
        for case in per_case.values():
            case['wall_time_s'] = case.pop('_end') - case.pop('_start')
        totals['usage_coverage'] = covered / successful_count if successful_count else None
        successful_calls['usage_coverage'] = totals['usage_coverage']
        latencies.sort()

        def percentile(p):
            if not latencies:
                return None
            pos = (len(latencies) - 1) * p
            low = int(pos)
            high = min(low + 1, len(latencies) - 1)
            return latencies[low] + (latencies[high] - latencies[low]) * (pos - low)

        summary = dict(
            per_case=per_case,
            totals=totals,
            successful=successful_calls,
            failed=failed_calls,
            retry_attempts=retry_attempts,
            latency={
                'p50': percentile(.5), 'p90': percentile(.9),
                'max': max(latencies) if latencies else None,
                'mean': sum(latencies) / len(latencies) if latencies else None,
            },
        )
        summary_path = Path(str(path).removesuffix('_trace.jsonl') + '_usage_summary.json')
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = summary_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(summary_path)
        return summary
    except Exception:
        logger.warning('Unable to summarize API usage trace: %s', path)
        return None


def _empty_summary_counts():
    return dict(
        calls=0, failed_calls=0, retries=0,
        usage_reported_calls=0, usage_missing_calls=0,
        **dict.fromkeys(TOKEN_FIELDS),
        token_usage_calls=dict.fromkeys(TOKEN_FIELDS, 0),
    )


def _add_summary_counts(target, counts):
    for key, value in counts.items():
        if key == 'token_usage_calls':
            for token_field, calls in value.items():
                target[key][token_field] += calls
        elif key in TOKEN_FIELDS:
            if value is not None:
                target[key] = (target[key] or 0) + value
        else:
            target[key] += value


def reuse_traces(source_dir, work_dir, model, dataset):
    """Carry inference request history with reused predictions without replaying any records."""
    if not enabled:
        return
    source = Path(source_dir) / f'{model}_{dataset}_trace.jsonl'
    target = Path(work_dir) / source.name
    try:
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)
            summarize(target)
    except Exception:
        logger.warning('Unable to reuse API usage trace: %s', source)
