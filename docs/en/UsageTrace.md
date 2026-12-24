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
- **Not effective in `--mode eval`.** Regardless of `--trace-usage` or `VLME_TRACE_USAGE=1`, `run.py` turns tracing off with a warning before the pipeline starts; evaluation-only runs write no trace files and send no capability probe request.
- **Only the evaluated model's inference requests are traced.** Requests made by the judge model during evaluation are not traced and are sent unchanged.
- **Only wrappers that declare trace capabilities are traced.** See [§5](#5-where-usage-comes-from-for-each-model-class). `OpenAIWrapper`, `OpenAISDKWrapper` (including `LMDeployAPI`), `OpenAIResponsesWrapper` and `ClaudeSDKWrapper` are supported; other `BaseAPI` subclasses inherit an empty capability set and write no trace records.
- **Multi-turn datasets (`TYPE == 'MT'`, e.g. MMDU) are not supported.** With tracing on, if `--data` contains any multi-turn dataset, `run.py` raises `NotImplementedError` listing those datasets before the pipeline starts and before any request is sent. See [§7](#7-known-limitations) for why.

## 2. Output files

Written into the same run directory as the predictions, e.g. `outputs/my-model/T20261201-120000/`:

| File | Content |
|---|---|
| `my-model_MMBench_DEV_EN_trace.jsonl` | One JSON record per `generate_inner()` call, including failed requests and outer retries |
| `my-model_MMBench_DEV_EN_usage_summary.json` | Summary rebuilt from the trace: totals, per-sample counts, latency percentiles |

The files contain request metadata and the usage reported by the API only — **no prompts, response text or credentials**. If writing the trace or the summary fails, a warning is logged and inference/evaluation continue.

### 2.1 Trace records

Records use schema version 2:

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
  "ok": true,
  "request_id": "req_abc123",
  "usage_raw": {"prompt_tokens": 812, "completion_tokens": 5, "total_tokens": 817},
  "usage_norm": {"prompt_tokens": 812, "completion_tokens": 5, "total_tokens": 817,
                 "reasoning_tokens": null, "cached_input_tokens": null, "cache_write_tokens": null},
  "finish_reason": "stop",
  "error_type": null,
  "provider_error_code": null,
  "schema": 2,
  "call_id": "d0e6f6b0c1a24d2e9f7b3c1a5e8b9f00",
  "seq": 0,
  "wire": true,
  "origin": "outer",
  "parent_seq": null,
  "outer_attempt": 0,
  "t_start": "2026-12-01T12:00:03.512345+08:00",
  "t_body_done": "2026-12-01T12:00:05.352345+08:00",
  "latency_source": "body_done",
  "metadata_error": null
}
```

| Field | Meaning |
|---|---|
| `index` / `dataset` | Sample index (as a string) and dataset alias |
| `model` | The model object's `model` (or `model_id`) attribute, otherwise its class name |
| `stage` | Currently always `infer` |
| `usage_norm` | The six normalized token fields (see §3) |
| `finish_reason` | Provider finish/stop reason pushed by the wrapper, such as `stop`, `end_turn` or `completed`; `null` if unavailable |
| `error_type` | Normalized failure category: `timeout`, `connection_error`, `http_429`, `context_length_exceeded`, `invalid_request`, `http_4xx`, `http_5xx`, `exception` or `empty_response`; `null` for a successful request |
| `provider_error_code` | Provider error code/type from an error payload; if only an error message is available, a normalized `context_length_exceeded`, `rate_limit` or `invalid_request`; `null` if unavailable |
| `ok` | `ret_code == 0`, the answer is non-empty and does not contain `fail_msg` |
| `request_id` | The `x-request-id` / `request-id` response header or SDK-returned request id pushed by the wrapper, otherwise `null` |
| `usage_raw` | The raw usage object parsed by the wrapper; `null` if none was returned |
| `attempt` | Legacy alias of `outer_attempt`: index of the outer `BaseAPI.generate()` retry loop (starting at 0) |
| `outer_attempt` | Same value as `attempt`; retained as the explicit outer-loop field |
| `request_start` / `t_start` | Local start time of the request (ISO 8601 with time zone); both carry the same timestamp |
| `t_body_done` | Local time when the response body finished being consumed (`body_done`), or when the call closed (`call_close`) |
| `latency_s` | Elapsed time from the request start to `t_body_done`; for streaming requests it includes reading the whole stream, and for SDK wrappers it includes SDK-internal retry/backoff; waits between outer retries are excluded |
| `latency_source` | `body_done` if the wrapper marked the response body as consumed, otherwise `call_close` |
| `status_code` | HTTP status code; taken from the response/log or observed SDK exception; synthesized as `200` for a successful `ret_code == 0` when no status was observed; `null` for transport errors without a response status |
| `schema` | Record schema version (`2`) |
| `call_id` | Identifier shared by all requests in one `BaseAPI.generate()` / `chat()` call |
| `seq` | Request sequence number within that call, starting at `0`, unique and contiguous; `seq > 0` counts as a retry |
| `wire` | Whether the request was actually sent over the wire (currently `true`) |
| `origin` | Request origin; currently `outer` (the runtime `stream_options` fallback resend was removed) |
| `parent_seq` | Reserved for request causality; currently `null` |
| `metadata_error` | Non-null when attaching pushed metadata failed (`observe_failed`, `finish_failed`); the record is still written |

Old trace files that only contain `attempt` (without `call_id` / `seq`) remain readable: `summarize()` falls back to `attempt > 0` for retry counting.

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

- `calls`: number of records; `failed_calls`: records with `ok == false`; `retries`: records with `seq > 0` (for legacy records without `seq`, records with `attempt > 0`).
- `totals` includes all requests. `successful` and `failed` split them by `ok`; `retry_attempts` includes every request with `seq > 0`, including retries that eventually succeed, so it overlaps the other two groups.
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
| `total_tokens` | `total_tokens`, `totalTokenCount`, `total_token_count`, `totalTokens` | When none is reported: `prompt_tokens + completion_tokens`; for Claude usage containing `cache_read_input_tokens` / `cache_creation_input_tokens`, `cached_input_tokens + cache_write_tokens` are also added because Claude reports those separately from `input_tokens` |
| `reasoning_tokens` | `completion_tokens_details.reasoning_tokens`, `output_tokens_details.thinking_tokens`, `output_tokens_details.reasoning_tokens`, `thoughtsTokenCount`, `thoughts_token_count` | A subset of `completion_tokens` |
| `cached_input_tokens` | `prompt_tokens_details.cached_tokens`, `input_tokens_details.cached_tokens`, `cache_read_input_tokens`, `cachedContentTokenCount`, `cached_content_token_count`, `cacheReadInputTokens` | A subset of `prompt_tokens` for OpenAI; counted separately for Claude |
| `cache_write_tokens` | `cache_creation_input_tokens`, `cacheWriteInputTokens` | Input tokens written to the cache, counted separately for Claude |

The last three are detail fields. **Do not add them again** to `prompt_tokens` / `completion_tokens` / `total_tokens`; the only exception is deriving `total_tokens` for Claude usage as described above.

## 4. How requests and retries are recorded

One record is one `generate_inner()` invocation. SDK-internal retries and parameter fallback are not recorded as separate records:

| Case | Record behavior |
|---|---|
| Outer retry in `BaseAPI.generate()` (`--retry`) | A new record per attempt, sharing the same `call_id`; `seq` increments (`0, 1, 2, ...`) and `attempt` / `outer_attempt` equal the outer loop index |
| SDK-internal retry (e.g. OpenAI Responses SDK retries; Claude SDK uses `max_retries=0`) | Not recorded separately. One record reflects the final outcome; its `latency_s` includes SDK-internal retry and backoff wait; intermediate failures are not visible in the trace |
| Gateway rejects `stream_options` | No runtime fallback resend. Support is decided once by the capability probe (see §5); if unsupported, `stream_options` is never added |

`call_id` and `seq` are assigned by a per-`generate()` call scope, so request numbering is unique and contiguous across outer retries. If `generate_inner` raises, a record with `ok=false` is written (with status/exception metadata when observed) and the exception is re-raised unchanged, preserving the original error handling.

## 5. Where usage comes from for each model class

| Model class | Request method | Usage / metadata source | `trace_capabilities()` |
|---|---|---|---|
| `OpenAIWrapper` (`GPT4V`, `GPTAudio`, etc.) | `requests.post` | Non-streaming: parsed response JSON; streaming: chunks; pushed via `telemetry.observe()` | `{'usage'}`, plus `'stream_options'` if probe accepted (streaming only) |
| `OpenAISDKWrapper` / `LMDeployAPI` / `ARM_thinker` | `requests.post` | Same as above | Same as above |
| `OpenAIResponsesWrapper` | OpenAI SDK | Parsed terminal response (`usage`, finish reason, request id) pushed via `telemetry.observe()` | `{'usage'}` (no probe) |
| `ClaudeSDKWrapper` | Anthropic SDK | Parsed message response (`usage`, `stop_reason`, request id) pushed via `telemetry.observe()` | `{'usage'}` (no probe) |
| Other `BaseAPI` subclasses | — | Not traced: `BaseAPI.trace_capabilities()` returns an empty set | `frozenset()` |

**Trace capability flags.** `trace_capabilities()` returns a `frozenset` of string flags. Currently two flags exist:

| Flag | Meaning | What it controls |
|---|---|---|
| `usage` | The wrapper implements trace metadata push (`telemetry.observe()`), so this model can be traced. It does **not** mean "non-streaming only": `OpenAIWrapper` / `OpenAISDKWrapper` include it for both streaming and non-streaming models, and the SDK wrappers include it for their streaming and non-streaming paths. | Whether `BaseAPI._generate_attempt()` wraps `generate_inner()` with `telemetry.call()` at all. The check is "capability set is non-empty"; `usage` is the flag every supported wrapper includes. |
| `stream_options` | The startup probe confirmed that the endpoint accepts `stream_options={"include_usage": true}`. It does **not** mean "streaming works": streaming requests work without it, but the server may omit usage from the final SSE chunk. | `telemetry.streaming_post()` adds `stream_options={"include_usage": true}` to streaming Chat Completions requests only when this flag is present. It has no effect on non-streaming requests. |

The two flags are independent. The possible sets are:

| Capability set | Behavior |
|---|---|
| `frozenset()` | Not traceable. After the startup probe, `run.py` logs a warning and turns tracing off for the run, so no trace writers or summaries are created. |
| `{'usage'}` | Tracing is enabled. Streaming requests do not get `stream_options` (either the model is non-streaming, it is Claude/Responses which do not use this parameter, or the OpenAI streaming probe failed). The wrapper still records the request, `finish_reason`, and any usage the server returns. |
| `{'usage', 'stream_options'}` | Tracing is enabled and streaming Chat Completions requests add `stream_options={"include_usage": true}` so the server returns usage in the last chunk. |

**Capability probing.** Each wrapper declares its supported trace capabilities via `trace_capabilities()`. `BaseAPI` returns an empty set. When tracing is enabled, `run.py` calls `telemetry.probe_capabilities(model_builder())` once before the pipeline is created; results are cached per `(wrapper class, api_base, model)` for the run. If the returned set is empty, `run.py` disables tracing for the run with a warning. `OpenAIWrapper` / `OpenAISDKWrapper` only probe when `self.stream` is enabled: they call their own `generate_inner()` once with a minimal ping request, `max_tokens=1`, `stream=True`, and `stream_options={"include_usage": True}`. Because this reuses the wrapper's real request construction, model-specific parameter rules (e.g. `max_completion_tokens` and temperature handling for o-series/gpt-5, gemini adjustments, adapter payload processing) apply to the probe as well. `ret_code == 0` means the endpoint accepted `stream_options` and the capability is added; otherwise only `usage` is returned. Non-streaming models skip the probe. The probe request is not traced and is not written to the trace/summary, but it is a real API request (one small streaming request) and may be billed.

**`stream_options` for streaming requests.** `telemetry.streaming_post()` adds `stream_options={"include_usage": true}` only when the current model's capabilities include `stream_options`, the payload is streaming, and the caller did not set `stream_options`. There is no runtime retry or fallback if the gateway rejects it; the response is handled as a normal request error. With tracing off the option is not added.

**Metadata is pushed by wrappers.** Wrappers pass already-parsed metadata to `telemetry.observe()` / `telemetry.mark_body_done()` / `telemetry.observe_exception()`; telemetry never parses `log` values or reads response bodies. The return value and log type of `generate_inner()` are unchanged.

## 6. Resuming (`--reuse`)

- With tracing on and a previous run reused via `--reuse`, `prepare_reuse_files()` copies `*_trace.jsonl` from the previous run directory into the new one (an existing file with the same name is not overwritten) and immediately rebuilds the summary.
- The new run then appends only the requests it actually sends; reused predictions are not counted again. Without `--keep-failed`, failed predictions are inferred again and those new requests are appended as well.
- If the previous run has no trace (e.g. tracing was off), its historical usage is not estimated.
- If inference is interrupted, records already written stay in the trace. If the process is killed while writing a line, the next write adds the missing newline first, and reading skips incomplete lines with a warning. The summary is rebuilt the next time a run finishes inference for that dataset.
- `fetch_aux_files()` excludes `*_trace.jsonl` and `*_usage_summary.json`, so they are not reused or processed as evaluation auxiliary files.

## 7. Known limitations

- **Multi-turn datasets are not supported (an error is raised when tracing is on).** `run.py` rejects `--data` containing `TYPE == 'MT'` datasets when tracing is enabled. See §1.
- **Only inference in `--api-mode` is traced.** Local mode, `--mode eval` and judge requests are not traced.
- **Coverage is limited to wrappers that declare capabilities.** `OpenAIWrapper`, `OpenAISDKWrapper`/`LMDeployAPI`, `OpenAIResponsesWrapper` and `ClaudeSDKWrapper` are traced. Other `BaseAPI` subclasses return an empty `trace_capabilities()` set and produce no trace records.
- **SDK-internal retries are not individually recorded.** For SDK-based wrappers, intermediate failed attempts during SDK retries are invisible; only the final outcome is recorded and `latency_s` includes internal retry/backoff time.
- **Capability probe details.** The probe runs once at startup only when tracing is enabled and the wrapper streams; it sends a real minimal request via the wrapper's `generate_inner()`. If the probe fails or returns a non-success status (for example due to authentication or another parameter error), `stream_options` is not added for that model.
- **Costs are not computed**, and tokens not reported by the server are not estimated.

## 8. Implementation

| Location | Role |
|---|---|
| `vlmeval/api/telemetry.py` | Switch, thread-local context and collector, `call_scope`, `CallRecord` (schema v2), usage normalization, capability cache (`model_capabilities` / `probe_capabilities`), push API (`observe`, `mark_body_done`, `observe_exception`), `streaming_post`, `TraceWriter`, `summarize`, `reuse_traces` |
| `vlmeval/api/base.py` | `trace_capabilities()` default empty set; `_generate_attempt()` wraps `generate_inner()` with `telemetry.call()` only when tracing is active and capabilities are non-empty; `generate()`/`chat()` open `telemetry.call_scope()` |
| `vlmeval/api/gpt.py`, `openai_sdk.py` | Push usage/finish reason/error payload via `telemetry.observe()`; mark `body_done`; `trace_capabilities()` probes `stream_options` through one `generate_inner()` call when streaming |
| `vlmeval/api/openai_responses.py`, `claude_sdk.py` | Push metadata from parsed responses and exceptions via `telemetry.observe()` / `observe_exception()`; `trace_capabilities()` returns `{'usage'}`; no SDK HTTP hooks |
| `vlmeval/inference_api.py` | One `TraceWriter` per dataset; set the `index`/`dataset`/`collect` context for each sample's inference, then append the records collected on that thread; call `summarize()` when the dataset is done |
| `vlmeval/smp/file.py` | Copy the previous trace when resuming; exclude trace files in `fetch_aux_files()` |
| `run.py` | `--trace-usage` flag; turn tracing off in local mode and in `--mode eval`; probe capabilities once after building the model when tracing is enabled; multi-turn dataset check |

Data flow: `inference_call()` sets the context (`collect=True`) → `model.generate()` (opens `call_scope`) → `_generate_attempt()` checks `trace_capabilities()` and calls `telemetry.call()` → `generate_inner()` runs and pushes parsed metadata through `telemetry.observe()` / `mark_body_done()` / `observe_exception()` → `_finish_request()` closes the `CallRecord` in the thread-local collector → at the end of the sample `drain()` and `TraceWriter` appends to the jsonl under a lock → when the dataset is done `summarize()` rebuilds the summary. `telemetry.active()` requires `collect` in the context; judge calls run outside that context and are therefore not traced.
