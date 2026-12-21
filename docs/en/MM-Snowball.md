# MM-Snowball

[Paper](https://arxiv.org/abs/2606.00622) · [Reference code](https://github.com/jiangyyyue/MM-Snowball) · [Data](https://huggingface.co/datasets/FRENKIE-CHIANG/MM-Snowball) · [Leaderboard](https://frenkie-chiang.github.io/MM-Snowball/)

MM-Snowball measures how earlier hallucinations affect visual question answering. `MM-Snowball` contains 2,000 test dialogues with six turns each (12,000 predictions). `MM-Snowball_TINY` contains the first four complete dialogues for smoke testing only. Annotations (`data/test/turn-1.json` through `turn-6.json`) and test images are downloaded automatically from pinned Hugging Face revision `FRENKIE-CHIANG/MM-Snowball@443384fa` and cached under `$LMUData/MM-Snowball/` and `$LMUData/images/MM-Snowball/`.

## Run

Use a chat model that accepts separate user and assistant messages and an image in the final user message. For example, with an OpenAI-compatible VLM server:

```bash
python run.py --data MM-Snowball_TINY --model "$VLM_NAME" --base-url "$VLM_BASE_URL" --mode infer
```

For a scored run, configure the judge credentials following the VLMEvalKit quickstart. The default judge is `gpt-5`. A full run can make 12,000 billable inference requests and 12,000 billable judge requests, plus retries.

```bash
python run.py --data MM-Snowball --model "$VLM_NAME" --base-url "$VLM_BASE_URL" --mode all --judge gpt-5
```

Use `--judge-args '{"max_tokens":2048}'` to override the default 1,024-token judge budget. Report any change of judge or settings. For registered local models, omit `--base-url` and use a model implementing `chat_inner` with multimodal role messages.

## Protocol

Each row is an independent prediction, not a continuation of model-generated answers. The `FIXED_HISTORY` flag preserves the dataset's earlier questions and hallucinated assistant answers. Only the current user turn contains the image. A retry must retain the entire prefix. Flattening the dialogue, adding corrective instructions or using the standard rolling multi-turn runner changes the task.

The judge compares the reference and prediction using the released prompt. Only `yes` and `no` are accepted after trimming whitespace and normalizing case. Missing turns, failed inference and invalid judgments prevent a score. Valid judgments are cached by judge configuration and exact prompt within the evaluation directory.

## Results

The `_results` file contains per-turn judgments. The `_acc` file reports:

- `Acc_T1`–`Acc_T6`: accuracy at each turn (%).
- `VFR`: `100 * (Acc_T1 - Acc_T5) / Acc_T1` (lower is better; can be negative).
- `SRS`: percentage of dialogues correct on all of turns 3, 4 and 5.
- `Overall`: `0.5 * SRS + 0.5 * (100 - VFR)`, a release leaderboard score, not a paper metric.

`VFR` and `Overall` are undefined if `Acc_T1` is zero.
