"""Optional API usage tracing. Never collect prompts, response text or credentials."""
import json
import logging
import os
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


def _finish_request(frame, log, ret_code, answer):
    latency = time.perf_counter() - frame['t0']
    model = frame['model']
    try:
        raw = model.extract_usage(log)
        status = getattr(log, 'status_code', frame.get('http_status'))
        if not isinstance(status, int):
            status = ret_code if isinstance(ret_code, int) and ret_code > 0 else None
        if isinstance(log, dict):
            status = log.get('ResponseMetadata', {}).get('HTTPStatusCode', status)
        headers = getattr(log, 'headers', {}) or {}
        request_id = headers.get('x-request-id') or headers.get('request-id')
        if not request_id:
            request_id = getattr(log, '_request_id', None)
        if not request_id:
            request_id = frame.get('request_id')
        if not request_id and isinstance(log, dict):
            request_id = log.get('ResponseMetadata', {}).get('RequestId')
        if not isinstance(request_id, str):
            request_id = None
        ctx = getattr(_local, 'context', {})
        record = CallRecord(
            index=ctx.get('index'), dataset=ctx.get('dataset'),
            model=str(getattr(model, 'model', getattr(model, 'model_id', type(model).__name__))),
            stage=ctx.get('stage', 'infer'), attempt=frame['attempt'],
            request_start=frame['request_start'], latency_s=latency,
            status_code=status,
            ok=ret_code == 0 and bool(answer) and model.fail_msg not in answer,
            request_id=request_id, usage_raw=raw, usage_norm=normalize_usage(raw),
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
    except BaseException:
        if frame.get('pending', True):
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
        except BaseException:
            frame = getattr(_local, 'request', None)
            if frame is not None and frame.get('pending'):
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
        totals = dict(calls=0, failed_calls=0, retries=0, **dict.fromkeys(TOKEN_FIELDS, 0))
        latencies = []
        covered = successful = 0
        for rec in read_records(path):
            latency = rec['latency_s']
            latencies.append(latency)
            counts = dict(calls=1, failed_calls=int(not rec['ok']),
                          retries=int(rec['attempt'] > 0))
            counts.update({k: rec['usage_norm'].get(k) or 0 for k in TOKEN_FIELDS})
            successful += int(rec['ok'])
            covered += int(rec['ok'] and rec['usage_raw'] is not None)
            for key, value in counts.items():
                totals[key] += value
            if rec['index'] is not None:
                case = per_case.setdefault(str(rec['index']), {
                    **dict.fromkeys(counts, 0), '_start': float('inf'), '_end': 0,
                })
                for key, value in counts.items():
                    case[key] += value
                start = datetime.fromisoformat(rec['request_start']).timestamp()
                case['_start'] = min(case['_start'], start)
                case['_end'] = max(case['_end'], start + latency)
        for case in per_case.values():
            case['wall_time_s'] = case.pop('_end') - case.pop('_start')
        totals['usage_coverage'] = covered / successful if successful else None
        latencies.sort()

        def percentile(p):
            if not latencies:
                return None
            pos = (len(latencies) - 1) * p
            low = int(pos)
            high = min(low + 1, len(latencies) - 1)
            return latencies[low] + (latencies[high] - latencies[low]) * (pos - low)

        summary = dict(per_case=per_case, totals=totals, latency={
            'p50': percentile(.5), 'p90': percentile(.9),
            'max': max(latencies) if latencies else None,
            'mean': sum(latencies) / len(latencies) if latencies else None,
        })
        summary_path = Path(str(path).removesuffix('_trace.jsonl') + '_usage_summary.json')
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = summary_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(summary_path)
        return summary
    except Exception:
        logger.warning('Unable to summarize API usage trace: %s', path)
        return None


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
