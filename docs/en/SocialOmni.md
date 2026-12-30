# SocialOmni

SocialOmni evaluates speaker attribution (Who), turn timing (When), and what a participant should say (How).
Use an audio-capable video adapter with custom prompting disabled. The provided
`Qwen2.5-Omni-7B-ForVideo` preset enables `use_audio_in_video`. A model accepting MP4 paths can
still discard audio; verify the adapter before reporting audiovisual results.

## Setup

Install VLMEvalKit, your model dependencies (including `qwen-omni-utils[decord]` and FlashAttention 2
for this example), FFmpeg and ffprobe. Use Python 3.12 with the official runner's `aiohttp>=3.14.3`.
For `qwen-omni-utils==0.0.9`, use `librosa==0.11.0` and `audioread<4`. This adapter passes
an `audioread` FFmpeg reader to `librosa.load` for embedded audio, which librosa 1.x no longer supports.

The adapter runs code from a trusted [SocialOmni checkout](https://github.com/MAC-AutoML/SocialOmni)
in separate Python processes. The reference version is `b6a0504463cf56e32b412807b57cb2faa416ca09`.
Keep both `evaluation/hosted-omni` and `reproducibility/arxiv-v3/final_source/data`.
Follow SocialOmni's data instructions and unpack the videos under
`level_1/videos/` and `level_2/videos/` in a local media directory.

```bash
export SOCIALOMNI_REPO=/path/to/SocialOmni
export SOCIALOMNI_MEDIA=/path/to/media
export SOCIALOMNI_JUDGES=/path/to/private/judges.json
SOCIALOMNI_LIMIT=1 python run.py --data SocialOmni --model Qwen2.5-Omni-7B-ForVideo --work-dir ./smoke
```

For inference only, add `--mode infer` and omit the judge configuration.
For evaluation, copy `evaluation/hosted-omni/judges.example.json` outside the checkout,
configure endpoints and credential environment variable names, and set those variables privately.
The standard panel uses Gemini 3.8 Flash, Qwen3.8 Omni Flash and GPT-5.6 Sol.
Judging sends observed dialogue context, target instruction, reference and generated text to those endpoints.
Keep the judge request cache and results private.

## Protocol and results

The adapter trims both audio and video at the official query cutoff and caches prefixes under
`LMUData/SocialOmni`. It uses the model preset's generation settings.
The optional limit selects the first N items **per task**. Limited runs report smoke metrics and
write individual judge scores in `*_judges/scores.json`. They do not report full-split quality scores.

Unset `SOCIALOMNI_LIMIT` and choose a fresh work directory for the full run.
The `*_score.json` file contains accuracy and macro F1 on 2,000 Who and 200 When items.
All 128 gold-positive items receive a How prompt regardless of the model's When decision.
The official scorer reports quality across gold positives (`qgold`), quality among covered
positives (`qens`), positive coverage (`cov_plus`) and joint quality (`qens_joint`).
Empty continuations receive no credit. Failed judge requests or invalid scores stop evaluation.
