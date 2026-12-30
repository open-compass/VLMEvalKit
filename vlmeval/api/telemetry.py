"""Optional API usage tracing. Never collect prompts, response text or credentials."""
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
enabled = os.environ.get('VLME_TRACE_USAGE') == '1'
_local = threading.local()
SCHEMA_VERSION = 2
# Normalized token counters for one API request. Values are as reported by the
# provider; null means not reported (except total_tokens, which may be derived).
# Detail counters are normally subsets of the main counters, not extra tokens:
# do not add them to prompt_tokens / completion_tokens / total_tokens.
# Exception: Claude reports cache reads/writes separately from input_tokens, so
# they are added when total_tokens has to be derived.
TOKEN_FIELDS = (
    # All input tokens billed for the request (text, images, system prompt, history).
    # OpenAI: prompt_tokens / input_tokens. Claude: input_tokens, which excludes
    # cache reads and writes (see cached_input_tokens / cache_write_tokens).
    'prompt_tokens',
    # All output tokens, visible answer plus hidden reasoning/thinking.
    'completion_tokens',
    # Provider-reported total; when absent, prompt_tokens + completion_tokens
    # (plus Claude cache reads/writes, which are reported separately).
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
    cached_input_tokens = first('prompt_tokens_details.cached_tokens',
                                'input_tokens_details.cached_tokens', 'cache_read_input_tokens',
                                'cachedContentTokenCount', 'cached_content_token_count',
                                'cacheReadInputTokens')
    cache_write_tokens = first('cache_creation_input_tokens', 'cacheWriteInputTokens')
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
        # Claude reports cache reads/writes separately from input_tokens and does
        # not report a total. OpenAI's cached_tokens is a subset of prompt_tokens.
        if 'cache_read_input_tokens' in raw or 'cache_creation_input_tokens' in raw:
            total_tokens += (cached_input_tokens or 0) + (cache_write_tokens or 0)

    return dict(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=first('completion_tokens_details.reasoning_tokens',
                               'output_tokens_details.thinking_tokens',
                               'output_tokens_details.reasoning_tokens',
                               'thoughtsTokenCount', 'thoughts_token_count'),
        cached_input_tokens=cached_input_tokens,
        cache_write_tokens=cache_write_tokens,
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
    schema: int = SCHEMA_VERSION
    call_id: str | None = None
    seq: int | None = None
    wire: bool = True
    origin: str = 'outer'
    parent_seq: int | None = None
    outer_attempt: int = 0
    t_start: str | None = None
    t_body_done: str | None = None
    latency_source: str | None = None
    metadata_error: str | None = None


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
_capabilities = {}
CAPABILITY_USAGE = 'usage'
CAPABILITY_STREAM_OPTIONS = 'stream_options'


def _capability_key(model):
    return (type(model).__name__, getattr(model, 'api_base', None), getattr(model, 'model', None))


def model_capabilities(model):
    """Return the cached trace capabilities declared by the model wrapper.

    ``BaseAPI.trace_capabilities`` returns an empty set; wrappers that support
    usage tracing override it (and may send a probe request once).
    """
    key = _capability_key(model)
    if key not in _capabilities:
        previous = getattr(_local, 'request', None)
        _local.request = None
        try:
            capabilities = model.trace_capabilities()
        except Exception:
            logger.warning('Unable to determine trace capabilities for %s', key)
            capabilities = frozenset()
        finally:
            _local.request = previous
        _capabilities[key] = frozenset(capabilities or ())
        logger.info(f'Trace capabilities for {key}: {sorted(_capabilities[key])}')
    return _capabilities[key]


def probe_capabilities(model):
    """Compatibility entry point used by run.py to probe once before inference."""
    return model_capabilities(model)


def reset_capabilities():
    _capabilities.clear()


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


@contextmanager
def call_scope():
    """One generate()/chat() invocation: owns the per-call request sequence."""
    if not active():
        yield
        return
    previous = getattr(_local, 'call_state', None)
    if previous is None:
        _local.call_state = {'call_id': uuid.uuid4().hex, 'next_seq': 0}
    try:
        yield
    finally:
        _local.call_state = previous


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


def _iso_now():
    return datetime.now().astimezone().isoformat()


def _state():
    state = getattr(_local, 'call_state', None)
    if state is None:
        state = {'call_id': uuid.uuid4().hex, 'next_seq': 0}
        _local.call_state = state
    return state


def _new_request(model, attempt, origin='outer', parent_seq=None, wire=True):
    state = _state()
    seq = state['next_seq']
    state['next_seq'] = seq + 1
    ctx = getattr(_local, 'context', {})
    started = _iso_now()
    record = CallRecord(
        index=ctx.get('index'), dataset=ctx.get('dataset'),
        model=str(getattr(model, 'model', getattr(model, 'model_id', type(model).__name__))),
        stage=ctx.get('stage', 'infer'), attempt=attempt,
        outer_attempt=attempt, request_start=started, latency_s=0.0,
        status_code=None, ok=False, request_id=None,
        usage_raw=None, usage_norm=dict.fromkeys(TOKEN_FIELDS),
        call_id=state['call_id'], seq=seq, wire=wire, origin=origin,
        parent_seq=parent_seq, t_start=started,
    )
    collector.push(record)
    frame = {
        'model': model, 'record': record, 't0': time.perf_counter(),
        'capabilities': model_capabilities(model),
        'sealed': False, 'exact_latency': False, 'error_payload': None,
        'exception': None, 'ret_code': None, 'answer': None,
    }
    _local.request = frame
    return frame


def _seal(frame, status=None, request_id=None, retry=False):
    if frame is None:
        return
    record = frame['record']
    try:
        if not frame.get('sealed'):
            frame['sealed'] = True
            if isinstance(status, int):
                record.status_code = status
            if isinstance(request_id, str) and request_id:
                record.request_id = request_id
        elif isinstance(status, int) and record.status_code is None:
            record.status_code = status
        if request_id and not record.request_id:
            record.request_id = request_id
    except Exception:
        logger.warning('Unable to seal API usage trace record')


def _observe_payload_error(frame, payload, status):
    if payload is None:
        return
    frame['error_payload'] = payload
    record = frame['record']
    if isinstance(status, int):
        record.status_code = status
    error_type, code = _error_metadata(frame, payload, None, status, None)
    if error_type:
        record.error_type = error_type
    if code:
        record.provider_error_code = code


def _mark_body_done(frame):
    if frame is None:
        return
    record = frame['record']
    if record.t_body_done is not None:
        return
    record.t_body_done = _iso_now()
    frame['t_body_done'] = time.perf_counter()
    frame['exact_latency'] = True


def observe(usage_raw=None, finish_reason=None, status_code=None, request_id=None,
            error_payload=None, body_done=False, exception=None):
    """Push already-parsed metadata from the wrapper that owns the response.

    Never touches network responses; callers pass values they already parsed.
    """
    if not enabled:
        return
    frame = getattr(_local, 'request', None)
    if frame is None:
        return
    try:
        record = frame['record']
        if exception is not None:
            frame['exception'] = exception
            _observe_exception(frame, exception)
        if isinstance(usage_raw, dict):
            record.usage_raw = usage_raw
            record.usage_norm = normalize_usage(usage_raw)
        if finish_reason is not None and record.finish_reason is None:
            record.finish_reason = str(finish_reason)
        if isinstance(status_code, int) and record.status_code is None:
            record.status_code = status_code
        if isinstance(request_id, str) and request_id and record.request_id is None:
            record.request_id = request_id
        if error_payload is not None:
            _observe_payload_error(frame, error_payload, status_code or record.status_code)
        if body_done:
            _mark_body_done(frame)
    except Exception:
        try:
            frame['record'].metadata_error = 'observe_failed'
        except Exception:
            pass
        logger.warning('Unable to attach API usage trace metadata')


def _observe_exception(frame, error):
    record = frame['record']
    status_code = getattr(error, 'status_code', None)
    response = getattr(error, 'response', None)
    if not isinstance(status_code, int) and response is not None:
        status_code = getattr(response, 'status_code', None)
    if isinstance(status_code, int) and record.status_code is None:
        record.status_code = status_code
    request_id = getattr(error, 'request_id', None)
    if not request_id and response is not None:
        headers = getattr(response, 'headers', None) or {}
        try:
            request_id = headers.get('x-request-id') or headers.get('request-id')
        except Exception:
            request_id = None
    if isinstance(request_id, str) and request_id and record.request_id is None:
        record.request_id = request_id
    body = getattr(error, 'body', None)
    if body is None and response is not None and status_code is not None and status_code >= 400:
        # SDKs have already read the error body to build the exception. Only use
        # content that is already buffered; never trigger network reads.
        try:
            if getattr(response, 'is_stream_consumed', True) or hasattr(response, '_content'):
                body = response.text
        except Exception:
            body = None
    if body is not None:
        frame['error_payload'] = body


def mark_body_done():
    if not enabled:
        return
    _mark_body_done(getattr(_local, 'request', None))


def observe_exception(error):
    if not enabled:
        return
    frame = getattr(_local, 'request', None)
    if frame is None:
        return
    try:
        frame['exception'] = error
        _observe_exception(frame, error)
    except Exception:
        logger.warning('Unable to attach API exception metadata')


def _string_code(value, status):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    value = str(value).strip()
    if (not value or value == str(status)
            or re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value) is None):
        return None
    return value


def _payload_text(payload):
    if payload is None:
        return ''
    if isinstance(payload, str):
        return payload.lower()
    try:
        return json.dumps(payload, ensure_ascii=False, default=str).lower()
    except Exception:
        return ''


def _structured_error_code(payload, status):
    if not isinstance(payload, dict):
        return None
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
    return None


def _message_error_code(payload, status=None):
    text = _payload_text(payload)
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


def _provider_error_code(payload, status):
    return (_structured_error_code(payload, status)
            or _message_error_code(payload, status))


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


def _error_metadata(frame, payload, ret_code, status, answer):
    error_type = _exception_error_type(frame.get('exception'))
    if isinstance(status, int) and error_type in (None, 'exception'):
        error_type = None
    if error_type is None and isinstance(status, int):
        if status == 429:
            error_type = 'http_429'
        elif 400 <= status < 500:
            provider_code = _structured_error_code(payload, status) or ''
            provider_code = provider_code.lower()
            message_code = _message_error_code(payload, status=status)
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
        error_type = _exception_error_type(frame.get('exception')) or 'exception'
    if error_type is None and ret_code == 0 and (
        not answer or frame.get('model').fail_msg in answer
    ):
        error_type = 'empty_response'
    if error_type is None:
        return None, None
    return error_type, _provider_error_code(payload, status)


def _status_from_log(log):
    """Read transport status/request-id only; never touches the response body."""
    status = None
    request_id = None
    if log is not None:
        status = getattr(log, 'status_code', None)
        headers = getattr(log, 'headers', None) or {}
        try:
            request_id = headers.get('x-request-id') or headers.get('request-id')
        except Exception:
            request_id = None
        if not request_id:
            request_id = getattr(log, '_request_id', None)
    return status if isinstance(status, int) else None, request_id if isinstance(request_id, str) else None


def _finish_request(frame, log, ret_code, answer):
    record = frame['record']
    model = frame['model']
    frame['ret_code'] = ret_code
    frame['answer'] = answer
    try:
        if isinstance(log, dict):
            logger.warning(
                'Unexpected dict API log; usage and finish_reason metadata will be skipped'
            )
        status, request_id = _status_from_log(log)
        _seal(frame, status, request_id)
        if record.status_code is None and ret_code == 0 and not isinstance(log, dict):
            record.status_code = 200
        status = record.status_code
        if not isinstance(status, int):
            status = ret_code if isinstance(ret_code, int) and ret_code > 0 else None
            record.status_code = status
        if record.request_id is None and request_id:
            record.request_id = request_id
        payload = frame.get('error_payload')
        error_type, provider_error_code = _error_metadata(
            frame, payload, ret_code, status, answer)
        record.error_type = error_type
        record.provider_error_code = provider_error_code
        record.ok = bool(ret_code == 0 and answer and model.fail_msg not in answer)
        _close_latency(frame)
    except Exception:
        try:
            record.metadata_error = 'finish_failed'
        except Exception:
            pass
        logger.warning('Unable to collect API usage trace')


def _close_latency(frame):
    record = frame['record']
    end = frame.get('t_body_done') or time.perf_counter()
    t0 = frame['t0']
    record.latency_s = max(0.0, end - t0)
    if record.t_body_done is not None:
        record.latency_source = 'body_done'
    else:
        record.latency_source = 'call_close'
        record.t_body_done = _iso_now()


def call(model, inputs, attempt, kwargs):
    """Time one generate_inner invocation; preserve its result and exception semantics."""
    if not active():
        return model.generate_inner(inputs, **kwargs)
    previous = getattr(_local, 'request', None)
    frame = _new_request(model, attempt)
    try:
        result = model.generate_inner(inputs, **kwargs)
    except BaseException as error:
        frame = getattr(_local, 'request', None) or frame
        frame['exception'] = error
        _finish_request(frame, None, None, None)
        raise
    else:
        ret_code, answer, log = result
        frame = getattr(_local, 'request', None) or frame
        _finish_request(frame, log, ret_code, answer)
        return result
    finally:
        _local.request = previous


def streaming_post(post, url, payload, **kwargs):
    """Add streaming usage options only when the model wrapper supports them."""
    frame = getattr(_local, 'request', None)
    capabilities = frame.get('capabilities', ()) if frame else ()
    if (active() and CAPABILITY_STREAM_OPTIONS in capabilities
            and payload.get('stream') and 'stream_options' not in payload):
        payload['stream_options'] = {'include_usage': True}
    return post(url, data=json.dumps(payload), **kwargs)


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


def _record_attempt(rec):
    value = rec.get('outer_attempt', rec.get('attempt', 0))
    return value if isinstance(value, int) else 0


def _is_retry(rec):
    if rec.get('call_id') is not None and rec.get('seq') is not None:
        return int(rec['seq']) > 0
    return _record_attempt(rec) > 0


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
                retries=int(_is_retry(rec)),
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
            if _is_retry(rec):
                _add_summary_counts(retry_attempts, counts)
            if rec['index'] is not None:
                case = per_case.setdefault(str(rec['index']), {
                    **_empty_summary_counts(), '_start': float('inf'), '_end': 0,
                })
                _add_summary_counts(case, counts)
                start = datetime.fromisoformat(rec.get('request_start') or rec.get('t_start')).timestamp()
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
