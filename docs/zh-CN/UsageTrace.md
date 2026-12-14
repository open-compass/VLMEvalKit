# API 用量追踪（Usage Trace）

记录被评测 API 模型在推理阶段的每一次请求：token 用量、结束原因、耗时、状态码和重试情况，并按数据集汇总。默认关闭，不改变预测文件、checkpoint 和评测结果。

## 1. 开启方式

```bash
PRED_FORMAT=tsv python run.py --api-mode --trace-usage \
  --data MMBench_DEV_EN --model my-model --model-class LMDeployAPI \
  --base-url "$BASE_URL" --key "$API_KEY" \
  --work-dir outputs --mode infer --reuse
```

- `--trace-usage` 或环境变量 `VLME_TRACE_USAGE=1`，二者任一即可。
- **只在 `--api-mode` 下生效。** 本地模式（不带 `--api-mode`，包括本地 GPU 模型）下两种开关都会被忽略：`run.py` 打印 warning 并关闭追踪，不生成任何 trace 文件。
- **只追踪被评测模型的推理请求。** 评测阶段 judge 模型的请求不追踪，请求内容也不做任何修改。
- **不支持多轮数据集（`TYPE == 'MT'`，如 MMDU）。** 开启追踪时，只要 `--data` 中包含多轮数据集，`run.py` 会在启动 pipeline、发出任何请求之前抛出 `NotImplementedError` 并列出这些数据集。原因见 [§7](#7-已知限制)。

## 2. 输出文件

与预测文件放在同一个运行目录下，例如 `outputs/my-model/T20261201-120000/`：

| 文件 | 内容 |
|---|---|
| `my-model_MMBench_DEV_EN_trace.jsonl` | 逐请求记录，每行一个 JSON，包含失败请求和重试 |
| `my-model_MMBench_DEV_EN_usage_summary.json` | 从 trace 重建的汇总：总计、逐样本、延迟分位数 |

文件中只有请求元数据和 API 返回的 usage，**不包含 prompt、回答文本和凭证**。写 trace 或生成汇总失败时只打 warning，不影响推理和评测。

### 2.1 trace 记录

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

| 字段 | 含义 |
|---|---|
| `index` / `dataset` | 样本 index（字符串）和数据集别名 |
| `model` | 模型对象的 `model`（或 `model_id`）属性，否则为类名 |
| `stage` | 目前固定为 `infer` |
| `attempt` | 同一样本内的第几次请求，从 0 开始；`> 0` 计为一次重试（见 §4） |
| `request_start` | 请求开始的本地时间（带时区，ISO 8601） |
| `latency_s` | 单次请求耗时，不含重试之间的等待；流式请求包含读取完整个流的时间 |
| `status_code` | HTTP 状态码；取不到时用大于 0 的 `ret_code`；传输层异常（超时、断连）为 `null` |
| `finish_reason` | provider 返回的结束原因，例如 `stop`、`end_turn` 或 `completed`；无法获取时为 `null` |
| `error_type` | 归一化的失败类型：`timeout`、`connection_error`、`http_429`、`context_length_exceeded`、`invalid_request`、`http_4xx`、`http_5xx`、`exception` 或 `empty_response`；成功请求为 `null` |
| `provider_error_code` | provider 返回的错误 code/type；只有错误文本时，归一化为 `context_length_exceeded`、`rate_limit` 或 `invalid_request`；无法获取时为 `null` |
| `ok` | `ret_code == 0`，回答非空且不包含 `fail_msg` |
| `request_id` | 响应头 `x-request-id` / `request-id` 或 SDK 返回的 request id，没有则为 `null` |
| `usage_raw` | 服务端返回的原始 usage 对象；没有返回则为 `null` |
| `usage_norm` | 归一化后的 6 个 token 字段（见 §3） |

### 2.2 汇总文件

`per_case` 下的键（示例中的 `"42"`）是数据样本的 `index` 值，转成字符串后用作 JSON 键；它对应 trace 记录里的 `index`，不是请求数或 token 数。该项汇总这个样本的所有 API 请求，包括重试。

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

- `calls`：请求数；`failed_calls`：`ok == false` 的请求数；`retries`：`attempt > 0` 的请求数。
- `totals` 包含全部请求；`successful` 和 `failed` 按 `ok` 划分；`retry_attempts` 包含所有 `attempt > 0` 的请求，包括最终成功的重试，因此会与前两组重叠。
- `usage_reported_calls` / `usage_missing_calls`：至少有一个归一化 token 字段有数值的请求数，以及所有归一化字段都为 `null` 的请求数。缺失用量表示未知，不代表请求消耗了 0 个 token；例如中断请求可能已经产生消耗，但 provider 没有返回 usage。
- token 字段是已知数值的合计，不估算缺失用量。某字段在这一组请求中从未有数值时，合计为 `null`；provider 明确返回 `0` 时仍为 `0`。如果只有部分请求报告了该字段，合计只包含已知值，需结合 `token_usage_calls` 判断覆盖情况。
- `token_usage_calls`：每个 token 字段有数值的请求数。`total_tokens` 如果由已知的输入和输出 token 推导，也计为有值。
- 失败请求如果返回了 usage，会计入 `totals` 和 `failed`；重试请求的 usage 也会显示在 `retry_attempts` 中。分组互相重叠，不要把各组再相加。
- `usage_coverage`：成功请求中至少返回一个可识别 token 字段的比例；没有成功请求时为 `null`。值为 `0` 表示成功请求存在但都没有可识别的 usage。
- `wall_time_s`：该样本第一次请求开始到最后一次请求结束的时间跨度，包含重试之间的等待。
- `latency`：所有请求 `latency_s` 的 p50 / p90（线性插值）、最大值和均值。
- 不计算价格和费用。

数据集推理全部完成、预测文件写出后生成汇总，同时在日志中打印 `[Usage <dataset>] {...totals...}`。汇总每次都**从 trace 文件全量重建**，不做增量累加，因此续跑不会重复计费。

## 3. token 字段归一化

`telemetry.normalize_usage()` 把不同服务商的 usage 映射到 6 个字段，取第一个存在的数值，都不存在时为 `null`：

| 字段 | 来源（按优先级） | 说明 |
|---|---|---|
| `prompt_tokens` | `prompt_tokens`、`input_tokens`、`promptTokenCount`、`prompt_token_count`、`inputTokens` | 全部计费输入。Claude 的 `input_tokens` 不含缓存读写 |
| `completion_tokens` | `completion_tokens`、`output_tokens`、`candidatesTokenCount`、`candidates_token_count`、`outputTokens` | 全部输出，含隐藏的推理/思考 token |
| `total_tokens` | `total_tokens`、`totalTokenCount`、`total_token_count`、`totalTokens` | 都没有时为 `prompt_tokens + completion_tokens`（Claude 不返回 total） |
| `reasoning_tokens` | `completion_tokens_details.reasoning_tokens`、`output_tokens_details.thinking_tokens`、`output_tokens_details.reasoning_tokens`、`thoughtsTokenCount`、`thoughts_token_count` | `completion_tokens` 的子集 |
| `cached_input_tokens` | `prompt_tokens_details.cached_tokens`、`input_tokens_details.cached_tokens`、`cache_read_input_tokens`、`cachedContentTokenCount`、`cached_content_token_count`、`cacheReadInputTokens` | OpenAI 中是 `prompt_tokens` 的子集；Claude 中单独计数 |
| `cache_write_tokens` | `cache_creation_input_tokens`、`cacheWriteInputTokens` | 写入缓存的输入 token，单独计数 |

后三个是明细字段，**不要再加到** `prompt_tokens` / `completion_tokens` / `total_tokens` 上。

## 4. 请求与重试如何被记录

一次请求 = 一次 `generate_inner()` 调用，或 SDK 内部的一次 HTTP 发送。以下情况都会产生新记录：

| 情况 | `attempt` |
|---|---|
| `BaseAPI.generate()` 的外层重试（`--retry`） | 等于外层循环编号 `i` |
| SDK 内部重试（OpenAI Responses 使用 SDK 默认重试；Claude SDK 设置了 `max_retries=0`） | 每次重发在当前编号上 +1 |
| 网关拒绝 `stream_options` 后的回退请求（见 §5） | 在当前编号上 +1 |

SDK 内部重试通过 httpx 的 event hooks（`sdk_http_hooks()`）和包装后的 `client.send`（`sdk_http_client()`）观测：状态码 ≥ 400 的响应和传输层异常会在 SDK 重发前先落一条失败记录。只观测，不改变 SDK 的重试策略。

请求异常（`generate_inner` 抛出）也会记录一条 `ok=false`、`status_code=null` 的记录，然后原样抛出，不改变原有的异常语义。

## 5. 各模型类的 usage 来源

| 模型类 | 请求方式 | usage 来源 |
|---|---|---|
| `OpenAIWrapper`（`GPT4V` 等） | `requests.post` | 非流式：响应 JSON 的 `usage`；流式：最后一个带 `usage` 的 chunk |
| `OpenAISDKWrapper` / `LMDeployAPI` | `requests.post` | 同上 |
| `OpenAIResponsesWrapper` | OpenAI SDK + httpx | 字符串 log 中序列化的响应 JSON 的 `usage` |
| `ClaudeSDKWrapper` | Anthropic SDK + httpx | 同上；原有的 token 日志也改为复用 `normalize_usage()` |
| 其他 `BaseAPI` 子类 | — | `BaseAPI.extract_trace_data()`：从结构化响应中一起提取 usage 和 finish reason；原始 dict log 保留给 agent `extra_records`，不作为 API 元数据解析 |

**流式请求的 `stream_options`。** 追踪开启且 payload 为 `stream=True`、调用方没有自带 `stream_options` 时，`telemetry.streaming_post()` 会加上 `stream_options={"include_usage": true}`，让服务端在最后一个 chunk 返回 usage。如果网关返回 4xx 且错误正文里出现 `stream_options` 或 `include_usage`，会去掉该参数重发一次，两次请求都被记录。其他 4xx（参数错误、上下文超长、图片问题等）原样返回，不会重发。追踪关闭时不添加该参数。

**log 类型保持不变。** Responses 和 Claude SDK 的 `generate_inner` 仍返回字符串 log；共享的 `extract_trace_data()` 会从该字符串或响应对象中一起解析 usage 和 finish reason。原始 dict log 仍保留给 `BaseAPI.generate()` 中 agent 评测的 `extra_records` 返回路径，不从其中解析 trace 元数据。

## 6. 续跑（`--reuse`）

- 开启追踪且通过 `--reuse` 复用了旧运行时，`prepare_reuse_files()` 会把旧运行目录中的 `*_trace.jsonl` 复制到新运行目录（新目录中已有同名文件时不覆盖），然后立即重建汇总。
- 之后新运行只追加实际发出的请求，被复用的预测不会重新计数。未加 `--keep-failed` 时，失败预测会被重新推理，这些新请求同样追加记录。
- 旧运行没有 trace（例如当时没开追踪）时，历史用量不会被估算补齐。
- 推理中途中断时，trace 中已写入的记录保留；进程在写一行时被杀，下次写入会先补换行，读取时跳过不完整的行并打 warning。汇总会在之后某次运行完成该数据集推理时重建。
- `fetch_aux_files()` 会排除 `*_trace.jsonl` 和 `*_usage_summary.json`，避免它们被当作评测辅助文件复用或误处理。

## 7. 已知限制

- **多轮数据集不支持（开启追踪时直接报错）。** `BaseAPI.chat_inner()` 在请求抛异常时会截掉最早的一轮对话再重试，这些截断重试沿用外层 `chat()` 的 `attempt` 编号，不会计入 `retries`，且外层第 0 轮与后续轮次的计数规则不一致。修复前先拒绝这一组合，避免产出错误的统计。
- **只追踪 `--api-mode` 的推理阶段。** 本地模式和 judge 请求都不追踪。
- **不计算费用**，也不估算服务端没有返回的 token。
- **覆盖范围。** `OpenAIWrapper`、`OpenAISDKWrapper`/`LMDeployAPI`、`OpenAIResponsesWrapper`、`ClaudeSDKWrapper` 有回归测试覆盖。其他 provider 能记录耗时和状态码；当 `BaseAPI.extract_trace_data()` 能识别其响应时，也会填写相应 trace 元数据。

## 8. 实现位置

| 位置 | 作用 |
|---|---|
| `vlmeval/api/telemetry.py` | 开关、线程本地上下文与收集器、`CallRecord`、usage 归一化、SDK hooks、`streaming_post`、`TraceWriter`、`summarize`、`reuse_traces` |
| `vlmeval/api/base.py` | `_generate_attempt()` 在追踪开启时用 `telemetry.call()` 包住 `generate_inner()`；共享 `extract_trace_data()` |
| `vlmeval/api/gpt.py`、`openai_sdk.py` | 改用 `streaming_post()` 发请求；流式时从 chunk 中保存 usage |
| `vlmeval/api/openai_responses.py`、`claude_sdk.py` | 为 httpx client 挂上 SDK hooks |
| `vlmeval/inference_api.py` | 每个数据集一个 `TraceWriter`；每个样本推理时设置 `index`/`dataset`/`collect` 上下文，结束后把该线程收集到的记录追加写入；数据集完成后调用 `summarize()` |
| `vlmeval/smp/file.py` | 续跑时复制旧 trace；`fetch_aux_files()` 排除 trace 文件 |
| `run.py` | `--trace-usage` 参数；本地模式下关闭追踪；多轮数据集检查 |

数据流：`inference_call()` 设置上下文（`collect=True`）→ `model.generate()` → `_generate_attempt()` → `telemetry.call()` 计时并调用 `generate_inner()` → `_finish_request()` 生成 `CallRecord` 放入线程本地收集器 → 样本结束时 `drain()` 并由 `TraceWriter` 加锁追加到 jsonl → 数据集完成后 `summarize()` 重建汇总。`telemetry.active()` 要求上下文中有 `collect`，judge 调用不在该上下文中，因此不会被追踪。
