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
- **`--mode eval` 下不生效。** 无论是否设置 `--trace-usage` 或 `VLME_TRACE_USAGE=1`，`run.py` 都会在启动 pipeline 前打印 warning 并关闭追踪；只做评测时不生成 trace 文件，也不会发送能力探测请求。
- **只追踪被评测模型的推理请求。** 评测阶段 judge 模型的请求不追踪，请求内容也不做任何修改。
- **只有声明了追踪能力的 wrapper 会被追踪。** 见 [§5](#5-各模型类的-usage-来源)。支持 `OpenAIWrapper`、`OpenAISDKWrapper`（含 `LMDeployAPI`）、`OpenAIResponsesWrapper`、`ClaudeSDKWrapper`；其他 `BaseAPI` 子类继承空的能力集合，不会产生 trace 记录。
- **不支持多轮数据集（`TYPE == 'MT'`，如 MMDU）。** 开启追踪时，只要 `--data` 中包含多轮数据集，`run.py` 会在启动 pipeline、发出任何请求之前抛出 `NotImplementedError` 并列出这些数据集。原因见 [§7](#7-已知限制)。

## 2. 输出文件

与预测文件放在同一个运行目录下，例如 `outputs/my-model/T20261201-120000/`：

| 文件 | 内容 |
|---|---|
| `my-model_MMBench_DEV_EN_trace.jsonl` | 逐 `generate_inner()` 调用的记录，每行一个 JSON，包含失败请求和外层重试 |
| `my-model_MMBench_DEV_EN_usage_summary.json` | 从 trace 重建的汇总：总计、逐样本、延迟分位数 |

文件中只有请求元数据和 API 返回的 usage，**不包含 prompt、回答文本和凭证**。写 trace 或生成汇总失败时只打 warning，不影响推理和评测。

### 2.1 trace 记录

记录使用 schema 版本 2：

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

| 字段 | 含义 |
|---|---|
| `index` / `dataset` | 样本 index（字符串）和数据集别名 |
| `model` | 模型对象的 `model`（或 `model_id`）属性，否则为类名 |
| `stage` | 目前固定为 `infer` |
| `usage_norm` | 归一化后的 6 个 token 字段（见 §3） |
| `finish_reason` | wrapper 推送的 provider 结束原因，例如 `stop`、`end_turn` 或 `completed`；无法获取时为 `null` |
| `error_type` | 归一化的失败类型：`timeout`、`connection_error`、`http_429`、`context_length_exceeded`、`invalid_request`、`http_4xx`、`http_5xx`、`exception` 或 `empty_response`；成功请求为 `null` |
| `provider_error_code` | 错误 payload 中 provider 返回的错误 code/type；只有错误文本时归一化为 `context_length_exceeded`、`rate_limit` 或 `invalid_request`；无法获取时为 `null` |
| `ok` | `ret_code == 0`，回答非空且不包含 `fail_msg` |
| `request_id` | wrapper 推送的响应头 `x-request-id` / `request-id` 或 SDK 返回的 request id，没有则为 `null` |
| `usage_raw` | wrapper 解析出的原始 usage 对象；没有返回则为 `null` |
| `attempt` | `outer_attempt` 的兼容别名：外层 `BaseAPI.generate()` 重试循环编号（从 0 开始） |
| `outer_attempt` | 与 `attempt` 相同的值，作为显式的外层循环字段保留 |
| `request_start` / `t_start` | 请求开始的本地时间（带时区，ISO 8601）；两个字段值相同 |
| `t_body_done` | 响应正文消费完成的本地时间（`body_done`），或调用关闭时间（`call_close`） |
| `latency_s` | 从请求开始到 `t_body_done` 的耗时；流式请求包含读取完整个流的时间，SDK wrapper 还包含 SDK 内部重试/退避等待；不含外层重试之间的等待 |
| `latency_source` | wrapper 标记正文消费完时为 `body_done`，否则为 `call_close` |
| `status_code` | HTTP 状态码，取自响应/log 或观测到的 SDK 异常；`ret_code == 0` 且未观测到状态时补为 `200`；无响应状态的传输层异常为 `null` |
| `schema` | 记录 schema 版本（`2`） |
| `call_id` | 一次 `BaseAPI.generate()` / `chat()` 调用内所有请求共享的标识 |
| `seq` | 该调用内的请求序号，从 `0` 开始、唯一且连续；`seq > 0` 计为一次重试 |
| `wire` | 是否实际发出了网络请求（当前为 `true`） |
| `origin` | 请求来源；当前为 `outer`（运行时 `stream_options` 回退重发已移除） |
| `parent_seq` | 预留的请求因果关系字段，当前为 `null` |
| `metadata_error` | 推送元数据失败时记录（`observe_failed`、`finish_failed`），记录本身仍会写出 |

只有 `attempt`、没有 `call_id` / `seq` 的旧 trace 文件仍可读取：`summarize()` 会在缺少 `seq` 时回退到 `attempt > 0` 判断重试。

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

- `calls`：记录数；`failed_calls`：`ok == false` 的记录数；`retries`：`seq > 0` 的记录数（缺少 `seq` 的旧记录按 `attempt > 0` 判断）。
- `totals` 包含全部请求；`successful` 和 `failed` 按 `ok` 划分；`retry_attempts` 包含所有 `seq > 0` 的请求，包括最终成功的重试，因此会与前两组重叠。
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
| `total_tokens` | `total_tokens`、`totalTokenCount`、`total_token_count`、`totalTokens` | 都没有时为 `prompt_tokens + completion_tokens`；Claude 的 usage 含有 `cache_read_input_tokens` / `cache_creation_input_tokens` 时，还会加上 `cached_input_tokens + cache_write_tokens`（Claude 将它们与 `input_tokens` 分开上报） |
| `reasoning_tokens` | `completion_tokens_details.reasoning_tokens`、`output_tokens_details.thinking_tokens`、`output_tokens_details.reasoning_tokens`、`thoughtsTokenCount`、`thoughts_token_count` | `completion_tokens` 的子集 |
| `cached_input_tokens` | `prompt_tokens_details.cached_tokens`、`input_tokens_details.cached_tokens`、`cache_read_input_tokens`、`cachedContentTokenCount`、`cached_content_token_count`、`cacheReadInputTokens` | OpenAI 中是 `prompt_tokens` 的子集；Claude 中单独计数 |
| `cache_write_tokens` | `cache_creation_input_tokens`、`cacheWriteInputTokens` | 写入缓存的输入 token，Claude 中单独计数 |

后三个是明细字段，**不要再加到** `prompt_tokens` / `completion_tokens` / `total_tokens` 上；唯一的例外是按上文为 Claude 推导 `total_tokens`。

## 4. 请求与重试如何被记录

一次记录对应一次 `generate_inner()` 调用；SDK 内部重试和参数回退不会单独记录：

| 情况 | 记录行为 |
|---|---|
| `BaseAPI.generate()` 的外层重试（`--retry`） | 每次尝试产生一条新记录，共享同一个 `call_id`；`seq` 递增（`0, 1, 2, ...`），`attempt` / `outer_attempt` 等于外层循环编号 |
| SDK 内部重试（如 OpenAI Responses 使用 SDK 默认重试；Claude SDK 设置 `max_retries=0`） | 不单独记录。一条记录反映最终结果，`latency_s` 包含 SDK 内部重试和退避等待，中间失败在 trace 中不可见 |
| 网关拒绝 `stream_options` | 不做运行时回退重发。是否支持由启动时的能力探测决定（见 §5）；不支持时不会添加 `stream_options` |

`call_id` 和 `seq` 由一次 `generate()` 调用共享的 call scope 分配，因此跨外层重试的请求编号唯一且连续。`generate_inner` 抛出异常时，会记录一条 `ok=false` 的记录（观测到状态/异常时填入对应元数据），并原样重新抛出，不改变原有的错误处理。

## 5. 各模型类的 usage 来源

| 模型类 | 请求方式 | usage / 元数据来源 | `trace_capabilities()` |
|---|---|---|---|
| `OpenAIWrapper`（`GPT4V`、`GPTAudio` 等） | `requests.post` | 非流式：解析后的响应 JSON；流式：chunks；通过 `telemetry.observe()` 推送 | `{'usage'}`，探测接受时额外含 `'stream_options'`（仅流式） |
| `OpenAISDKWrapper` / `LMDeployAPI` / `ARM_thinker` | `requests.post` | 同上 | 同上 |
| `OpenAIResponsesWrapper` | OpenAI SDK | 解析后的终止响应（`usage`、finish reason、request id）通过 `telemetry.observe()` 推送 | `{'usage'}`（不探测） |
| `ClaudeSDKWrapper` | Anthropic SDK | 解析后的 message 响应（`usage`、`stop_reason`、request id）通过 `telemetry.observe()` 推送 | `{'usage'}`（不探测） |
| 其他 `BaseAPI` 子类 | — | 不追踪：`BaseAPI.trace_capabilities()` 返回空集合 | `frozenset()` |

**追踪能力标记。** `trace_capabilities()` 返回一个由字符串组成的 `frozenset`，目前有两个标记：

| 标记 | 含义 | 控制的行为 |
|---|---|---|
| `usage` | 该 wrapper 实现了追踪元数据推送（`telemetry.observe()`），因此这个模型可以被追踪。它**不表示“仅非流式可用”**：`OpenAIWrapper` / `OpenAISDKWrapper` 在流式和非流式模型上都会返回它，SDK wrapper 在流式和非流式路径上也都会返回它。 | 是否让 `BaseAPI._generate_attempt()` 用 `telemetry.call()` 包住 `generate_inner()`。判断条件是“能力集合非空”；`usage` 是所有支持追踪的 wrapper 都会带上的标记。 |
| `stream_options` | 启动探测确认端点接受 `stream_options={"include_usage": true}`。它**不表示“流式可以工作”**：不带它流式请求同样可以正常执行，只是服务端可能不在最后一个 SSE chunk 返回 usage。 | `telemetry.streaming_post()` 只在能力集合包含该标记时，给流式 Chat Completions 请求添加 `stream_options={"include_usage": true}`。对非流式请求没有影响。 |

两个标记互相独立，可能的组合为：

| 能力集合 | 行为 |
|---|---|
| `frozenset()` | 不可追踪。启动探测发现为空集合后，`run.py` 打印 warning 并在本次运行中关闭 tracing，不再创建 trace writer 和汇总。 |
| `{'usage'}` | 开启追踪。流式请求不会添加 `stream_options`（可能是非流式模型、Claude/Responses 不使用该参数，或 OpenAI 流式探测未通过）。wrapper 仍会记录请求、`finish_reason` 以及服务端返回的任何 usage。 |
| `{'usage', 'stream_options'}` | 开启追踪；流式 Chat Completions 请求会添加 `stream_options={"include_usage": true}`，让服务端在最后一个 chunk 返回 usage。 |

**能力探测。** 各 wrapper 通过 `trace_capabilities()` 声明支持的追踪能力，`BaseAPI` 默认返回空集合。追踪开启时，`run.py` 会在创建 pipeline 之前调用一次 `telemetry.probe_capabilities(model_builder())`，结果按 `(wrapper 类, api_base, model)` 在本次运行内缓存。如果返回的是空集合，`run.py` 会打印 warning 并在本次运行中关闭 tracing。`OpenAIWrapper` / `OpenAISDKWrapper` 仅在 `self.stream` 为真时探测：用最小 ping 请求调用自身的 `generate_inner()` 一次，参数为 `max_tokens=1`、`stream=True`、`stream_options={"include_usage": True}`。因为复用了 wrapper 的真实请求构造逻辑，模型专属的参数规则（例如 o 系列/gpt-5 使用 `max_completion_tokens` 并移除 `temperature`、gemini 特例、adapter 的 payload 处理）对探测同样生效。`ret_code == 0` 表示端点接受 `stream_options`，能力集合加入该能力；否则只保留 `usage`。非流式模型跳过探测。探测请求不会写入 trace 或汇总，但它是一次真实 API 请求（一次很小的流式请求），可能产生费用。

**流式请求的 `stream_options`。** 只有当前模型的能力集合包含 `stream_options`、payload 为流式且调用方没有设置 `stream_options` 时，`telemetry.streaming_post()` 才会加上 `stream_options={"include_usage": true}`。运行时没有重试或回退；如果网关拒绝该参数，响应按普通请求错误处理。追踪关闭时不添加该参数。

**元数据由 wrapper 主动推送。** wrapper 把已经解析好的元数据传给 `telemetry.observe()` / `telemetry.mark_body_done()` / `telemetry.observe_exception()`；telemetry 不解析 `log` 的值，也不读取响应正文。`generate_inner()` 的返回值和 log 类型保持不变。

## 6. 续跑（`--reuse`）

- 开启追踪且通过 `--reuse` 复用了旧运行时，`prepare_reuse_files()` 会把旧运行目录中的 `*_trace.jsonl` 复制到新运行目录（新目录中已有同名文件时不覆盖），然后立即重建汇总。
- 之后新运行只追加实际发出的请求，被复用的预测不会重新计数。未加 `--keep-failed` 时，失败预测会被重新推理，这些新请求同样追加记录。
- 旧运行没有 trace（例如当时没开追踪）时，历史用量不会被估算补齐。
- 推理中途中断时，trace 中已写入的记录保留；进程在写一行时被杀，下次写入会先补换行，读取时跳过不完整的行并打 warning。汇总会在之后某次运行完成该数据集推理时重建。
- `fetch_aux_files()` 会排除 `*_trace.jsonl` 和 `*_usage_summary.json`，避免它们被当作评测辅助文件复用或误处理。

## 7. 已知限制

- **多轮数据集不支持（开启追踪时直接报错）。** 开启追踪时 `run.py` 会拒绝包含 `TYPE == 'MT'` 数据集的 `--data`，见 §1。
- **只追踪 `--api-mode` 的推理阶段。** 本地模式、`--mode eval` 和 judge 请求都不追踪。
- **只有声明了能力的 wrapper 会被追踪。** `OpenAIWrapper`、`OpenAISDKWrapper`/`LMDeployAPI`、`OpenAIResponsesWrapper`、`ClaudeSDKWrapper` 会产生 trace 记录；其他 `BaseAPI` 子类的 `trace_capabilities()` 返回空集合，不产生 trace 记录。
- **SDK 内部重试不逐次记录。** SDK wrapper 内部重试的中间失败不可见，只记录最终结果，且 `latency_s` 包含内部重试/退避时间。
- **能力探测细节。** 探测仅在追踪开启且 wrapper 为流式时于启动阶段执行一次，通过 wrapper 自身的 `generate_inner()` 发出一次真实的最小请求。如果探测失败或返回非成功状态（例如鉴权失败或其他参数错误），该模型不会添加 `stream_options`。
- **不计算费用**，也不估算服务端没有返回的 token。

## 8. 实现位置

| 位置 | 作用 |
|---|---|
| `vlmeval/api/telemetry.py` | 开关、线程本地上下文与收集器、`call_scope`、`CallRecord`（schema v2）、usage 归一化、能力缓存（`model_capabilities` / `probe_capabilities`）、推送接口（`observe`、`mark_body_done`、`observe_exception`）、`streaming_post`、`TraceWriter`、`summarize`、`reuse_traces` |
| `vlmeval/api/base.py` | `trace_capabilities()` 默认返回空集合；`_generate_attempt()` 仅在追踪开启且能力集合非空时用 `telemetry.call()` 包住 `generate_inner()`；`generate()`/`chat()` 打开 `telemetry.call_scope()` |
| `vlmeval/api/gpt.py`、`openai_sdk.py` | 通过 `telemetry.observe()` 推送 usage/finish reason/错误 payload；标记 `body_done`；流式时 `trace_capabilities()` 通过一次 `generate_inner()` 调用探测 `stream_options` |
| `vlmeval/api/openai_responses.py`、`claude_sdk.py` | 从已解析的响应和异常通过 `telemetry.observe()` / `observe_exception()` 推送元数据；`trace_capabilities()` 返回 `{'usage'}`；不挂 SDK HTTP hook |
| `vlmeval/inference_api.py` | 每个数据集一个 `TraceWriter`；每个样本推理时设置 `index`/`dataset`/`collect` 上下文，结束后把该线程收集到的记录追加写入；数据集完成后调用 `summarize()` |
| `vlmeval/smp/file.py` | 续跑时复制旧 trace；`fetch_aux_files()` 排除 trace 文件 |
| `run.py` | `--trace-usage` 参数；本地模式和 `--mode eval` 下关闭追踪；追踪开启时在构造模型后探测一次能力；多轮数据集检查 |

数据流：`inference_call()` 设置上下文（`collect=True`）→ `model.generate()`（打开 `call_scope`）→ `_generate_attempt()` 检查 `trace_capabilities()` 并调用 `telemetry.call()` → `generate_inner()` 执行并通过 `telemetry.observe()` / `mark_body_done()` / `observe_exception()` 推送解析好的元数据 → `_finish_request()` 在本地收集器中收尾 `CallRecord` → 样本结束时 `drain()` 并由 `TraceWriter` 加锁追加到 jsonl → 数据集完成后 `summarize()` 重建汇总。`telemetry.active()` 要求上下文中有 `collect`，judge 调用不在该上下文中，因此不会被追踪。
