# API Usage Tracing

Records every inference request made by the evaluated API model: token usage, finish reason, latency, status code and retries, with a per-dataset summary. It is off by default and does not change prediction files, checkpoints or evaluation results.

## 1. Enabling

```bash
PRED_FORMAT=tsv python run.py --api-mode --trace-usage \
  --data MMBench_DEV_EN --model my-model --model-class LMDeployAPI \
  --base-url "$BASE_URL" --key "$API_KEY" \
  --work-dir outputs --mode infer --reuse
```

- Use either `--trace-usage` or the environment variable `VLME_TRACE_USAGE=1`.
- **Only works with `--api-mode`.** In local mode (without `--api-mode`, including local GPU models) both switches are ignored: `run.py` logs a warning, turns tracing off and writes no trace files.
- **Only the evaluated model's inference requests are traced.** Requests made by the judge model during evaluation are not traced and are sent unchanged.
- **Multi-turn datasets (`TYPE == 'MT'`, e.g. MMDU) are not supported.** With tracing on, if `--data` contains any multi-turn dataset, `run.py` raises `NotImplementedError` listing those datasets before the pipeline starts and before any request is sent. See [§7](#7-known-limitations) for why.

## 2. Output files

Written into the same run directory as the predictions, e.g. `outputs/my-model/T20261201-120000/`:

| File | Content |
|---|---|
| `my-model_MMBench_DEV_EN_trace.jsonl` | One JSON record per request, including failed requests and retries |
| `my-model_MMBench_DEV_EN_usage_summary.json` | Summary rebuilt from the trace: totals, per-sample counts, latency percentiles |

The files contain request metadata and the usage reported by the API only — **no prompts, response text or credentials**. If writing the trace or the summary fails, a warning is logged and inference/evaluation continue.

### 2.1 Trace records

```json
{
  "index": "42",
  "dataset": "MMBench_DEV_EN",
  "model": "gpt-4o-mini",
  "stage": "infer",
  "attempt": 0,
  "request_start": "2026-12-01T12:00:03.512345+08:00",
  "latency_s": 1.84,
  "status_code": 200,
  "finish_reason": "stop",
  "error_type": null,
  "provider_error_code": null,
  "ok": true,
  "request_id": "req_abc123",
  "usage_raw": {"prompt_tokens": 812, "completion_tokens": 5, "total_tokens": 817},
  "usage_norm": {"prompt_tokens": 812, "completion_tokens": 5, "total_tokens": 817,
                 "reasoning_tokens": null, "cached_input_tokens": null, "cache_write_tokens": null}
}
```

| Field | Meaning |
|---|---|
| `index` / `dataset` | Sample index (as a string) and dataset alias |
| `model` | The model object's `model` (or `model_id`) attribute, otherwise its class name |
| `stage` | Currently always `infer` |
| `attempt` | Request number within the sample, starting at 0; `> 0` counts as a retry (see §4) |
| `request_start` | Local start time of the request (ISO 8601 with time zone) |
| `latency_s` | Duration of this single request, excluding waits between retries; for streaming requests it includes reading the whole stream |
| `status_code` | HTTP status code; falls back to a positive `ret_code`; `null` for transport errors (timeouts, dropped connections) |
| `finish_reason` | Provider finish/stop reason when returned, such as `stop`, `end_turn` or `completed`; `null` if unavailable |
| `error_type` | Normalized failure category: `timeout`, `connection_error`, `http_429`, `context_length_exceeded`, `invalid_request`, `http_4xx`, `http_5xx`, `exception` or `empty_response`; `null` for a successful request |
| `provider_error_code` | Provider error code/type; if the response has only an error message, a normalized `context_length_exceeded`, `rate_limit` or `invalid_request`; `null` if unavailable |
| `ok` | `ret_code == 0`, the answer is non-empty and does not contain `fail_msg` |
| `request_id` | The `x-request-id` / `request-id` response header or the request id returned by the SDK, otherwise `null` |
| `usage_raw` | The raw usage object returned by the server; `null` if none was returned |
| `usage_norm` | The six normalized token fields (see §3) |

### 2.2 Summary file

Each key under `per_case` (shown as `"42"`) is the sample's `index` value, converted to a string for use as a JSON key. It matches `index` in the trace records; it is not a request or token count. The entry aggregates all API requests for that sample, including retries.

```json
{
  "per_case": {
    "42": {"calls": 2, "failed_calls": 1, "retries": 1,
           "usage_reported_calls": 1, "usage_missing_calls": 1,
           "prompt_tokens": 812, "completion_tokens": 5, "total_tokens": 817,
           "reasoning_tokens": null, "cached_input_tokens": null, "cache_write_tokens": null,
           "token_usage_calls": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 1,
                                 "reasoning_tokens": 0, "cached_input_tokens": 0,
                                 "cache_write_tokens": 0},
           "wall_time_s": 9.3}
  },
  "totals": {"calls": 1003, "failed_calls": 3, "retries": 3,
             "usage_reported_calls": 1000, "usage_missing_calls": 3,
             "prompt_tokens": 812000, "completion_tokens": 5000, "total_tokens": 817000,
             "reasoning_tokens": null, "cached_input_tokens": null, "cache_write_tokens": null,
             "token_usage_calls": {"prompt_tokens": 1000, "completion_tokens": 1000,
                                   "total_tokens": 1000, "reasoning_tokens": 0,
                                   "cached_input_tokens": 0, "cache_write_tokens": 0},
             "usage_coverage": 1.0},
  "successful": {"calls": 1000, "prompt_tokens": 812000, "completion_tokens": 5000,
                 "total_tokens": 817000, "usage_coverage": 1.0},
  "failed": {"calls": 3, "failed_calls": 3, "prompt_tokens": null,
             "completion_tokens": null, "total_tokens": null},
  "retry_attempts": {"calls": 3, "retries": 3, "prompt_tokens": null,
                      "completion_tokens": null, "total_tokens": null},
  "latency": {"p50": 1.7, "p90": 3.2, "max": 12.4, "mean": 1.9}
}
```

- `calls`: number of requests; `failed_calls`: requests with `ok == false`; `retries`: requests with `attempt > 0`.
- `totals` includes all requests. `successful` and `failed` split them by `ok`; `retry_attempts` includes every request with `attempt > 0`, including retries that eventually succeed, so it overlaps the other two groups.
- Each group reports its own request counts and token fields. Token fields sum known values only; when a field has no reported value in that group, its sum is `null`. No missing usage is estimated as zero.
- `usage_reported_calls` / `usage_missing_calls` count requests with at least one normalized token field present and requests with all fields missing. `token_usage_calls` gives coverage for each token field; an inferred `total_tokens` counts as present.
- Usage returned for failed requests is included in `totals` and `failed`; retry usage is also shown in `retry_attempts`. These are overlapping views of the same requests, so do not add the groups together.
- `usage_coverage`: fraction of successful requests that reported usage; `null` when there are no successful requests.
- `wall_time_s`: time from the start of the sample's first request to the end of its last request, including waits between retries.
- `latency`: p50 / p90 (linear interpolation), max and mean of all requests' `latency_s`.
- Prices and costs are not computed.

The summary is written once all samples of the dataset have been inferred and the prediction file has been saved, and `[Usage <dataset>] {...totals...}` is logged. It is always **rebuilt from the full trace file** rather than updated incrementally, so resumed runs never double-count usage.

## 3. Token field normalization

`telemetry.normalize_usage()` maps provider-specific usage to six fields, taking the first numeric value found; a field is `null` when none exists:

| Field | Sources (in priority order) | Notes |
|---|---|---|
| `prompt_tokens` | `prompt_tokens`, `input_tokens`, `promptTokenCount`, `prompt_token_count`, `inputTokens` | All billed input. Claude's `input_tokens` excludes cache reads and writes |
| `completion_tokens` | `completion_tokens`, `output_tokens`, `candidatesTokenCount`, `candidates_token_count`, `outputTokens` | All output, including hidden reasoning/thinking tokens |
| `total_tokens` | `total_tokens`, `totalTokenCount`, `total_token_count`, `totalTokens` | `prompt_tokens + completion_tokens` when none is reported (Claude reports no total) |
| `reasoning_tokens` | `completion_tokens_details.reasoning_tokens`, `output_tokens_details.thinking_tokens`, `output_tokens_details.reasoning_tokens`, `thoughtsTokenCount`, `thoughts_token_count` | A subset of `completion_tokens` |
| `cached_input_tokens` | `prompt_tokens_details.cached_tokens`, `input_tokens_details.cached_tokens`, `cache_read_input_tokens`, `cachedContentTokenCount`, `cached_content_token_count`, `cacheReadInputTokens` | A subset of `prompt_tokens` for OpenAI; counted separately for Claude |
| `cache_write_tokens` | `cache_creation_input_tokens`, `cacheWriteInputTokens` | Input tokens written to the cache, counted separately |

The last three are detail fields. **Do not add them again** to `prompt_tokens` / `completion_tokens` / `total_tokens`.

## 4. How requests and retries are recorded

One request is one `generate_inner()` call, or one HTTP send inside an SDK. Each of the following produces a new record:

| Case | `attempt` |
|---|---|
| Outer retry in `BaseAPI.generate()` (`--retry`) | The outer loop number `i` |
| SDK-internal retry (OpenAI Responses uses the SDK default retries; Claude SDK sets `max_retries=0`) | Current number + 1 on each resend |
| Fallback request after a gateway rejects `stream_options` (see §5) | Current number + 1 |

SDK-internal retries are observed through httpx event hooks (`sdk_http_hooks()`) and a wrapped `client.send` (`sdk_http_client()`): responses with status ≥ 400 and transport errors are recorded as failures before the SDK resends. This only observes requests and does not change the SDK retry policy.

If a request raises (`generate_inner` throws), a record with `ok=false` and `status_code=null` is written and the exception is re-raised unchanged, so the original error handling is preserved.

## 5. Where usage comes from for each model class

| Model class | Request method | Usage source |
|---|---|---|
| `OpenAIWrapper` (`GPT4V`, etc.) | `requests.post` | Non-streaming: `usage` in the response JSON; streaming: the last chunk that carries `usage` |
| `OpenAISDKWrapper` / `LMDeployAPI` | `requests.post` | Same as above |
| `OpenAIResponsesWrapper` | OpenAI SDK + httpx | `usage` in the response JSON serialized into the string log |
| `ClaudeSDKWrapper` | Anthropic SDK + httpx | Same as above; the existing token log line now also uses `normalize_usage()` |
| Other `BaseAPI` subclasses | — | `BaseAPI.extract_trace_data()` reads usage and finish reason from structured logs; raw dict logs are reserved for agent `extra_records` and are not parsed as API metadata |

**`stream_options` for streaming requests.** When tracing is on, the payload has `stream=True` and the caller has not set `stream_options`, `telemetry.streaming_post()` adds `stream_options={"include_usage": true}` so the server returns usage in the last chunk. If the gateway returns a 4xx whose error body mentions `stream_options` or `include_usage`, the request is resent once without that option and both requests are recorded. Other 4xx errors (invalid parameters, context too long, image problems, etc.) are returned unchanged and are not resent. With tracing off the option is not added.

**Log types are unchanged.** `generate_inner` of Responses and Claude SDK still returns a string log. The shared `extract_trace_data()` parses usage and finish reason together from that string or from a response object. Raw dict logs remain reserved for the agent-evaluation `extra_records` return path in `BaseAPI.generate()` and are not inspected for trace metadata.

## 6. Resuming (`--reuse`)

- With tracing on and a previous run reused via `--reuse`, `prepare_reuse_files()` copies `*_trace.jsonl` from the previous run directory into the new one (an existing file with the same name is not overwritten) and immediately rebuilds the summary.
- The new run then appends only the requests it actually sends; reused predictions are not counted again. Without `--keep-failed`, failed predictions are inferred again and those new requests are appended as well.
- If the previous run has no trace (e.g. tracing was off), its historical usage is not estimated.
- If inference is interrupted, records already written stay in the trace. If the process is killed while writing a line, the next write adds the missing newline first, and reading skips incomplete lines with a warning. The summary is rebuilt the next time a run finishes inference for that dataset.
- `fetch_aux_files()` excludes `*_trace.jsonl` and `*_usage_summary.json`, so they are not reused or processed as evaluation auxiliary files.

## 7. Known limitations

- **Multi-turn datasets are not supported (an error is raised when tracing is on).** When a request raises, `BaseAPI.chat_inner()` drops the earliest conversation turn and retries. Those truncation retries reuse the `attempt` number of the outer `chat()` loop, so they are not counted in `retries`, and the counting differs between outer round 0 and later rounds. Until this is fixed, the combination is rejected instead of producing wrong statistics.
- **Only inference in `--api-mode` is traced.** Neither local mode nor judge requests are traced.
- **Costs are not computed**, and tokens not reported by the server are not estimated.
- **Coverage.** `OpenAIWrapper`, `OpenAISDKWrapper`/`LMDeployAPI`, `OpenAIResponsesWrapper` and `ClaudeSDKWrapper` are covered by regression tests. Other providers record latency and status codes, while trace metadata is filled in when `BaseAPI.extract_trace_data()` recognizes their response.

## 8. Implementation

| Location | Role |
|---|---|
| `vlmeval/api/telemetry.py` | Switch, thread-local context and collector, `CallRecord`, usage normalization, SDK hooks, `streaming_post`, `TraceWriter`, `summarize`, `reuse_traces` |
| `vlmeval/api/base.py` | `_generate_attempt()` wraps `generate_inner()` with `telemetry.call()` when tracing is on; shared `extract_trace_data()` |
| `vlmeval/api/gpt.py`, `openai_sdk.py` | Send requests through `streaming_post()`; keep usage from the stream chunk when streaming |
| `vlmeval/api/openai_responses.py`, `claude_sdk.py` | Attach SDK hooks to the httpx client |
| `vlmeval/inference_api.py` | One `TraceWriter` per dataset; set the `index`/`dataset`/`collect` context for each sample's inference, then append the records collected on that thread; call `summarize()` when the dataset is done |
| `vlmeval/smp/file.py` | Copy the previous trace when resuming; exclude trace files in `fetch_aux_files()` |
| `run.py` | `--trace-usage` flag; turn tracing off in local mode; multi-turn dataset check |

Data flow: `inference_call()` sets the context (`collect=True`) → `model.generate()` → `_generate_attempt()` → `telemetry.call()` times and calls `generate_inner()` → `_finish_request()` builds a `CallRecord` into the thread-local collector → at the end of the sample `drain()` and `TraceWriter` appends to the jsonl under a lock → when the dataset is done `summarize()` rebuilds the summary. `telemetry.active()` requires `collect` in the context; judge calls run outside that context and are therefore not traced.
