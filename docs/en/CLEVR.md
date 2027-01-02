# CLEVR and CLEVR-CoGenT

Use the [official v1.0 releases](https://cs.stanford.edu/people/jcjohns/clevr/)
from Johnson et al., [CLEVR, CVPR 2017](https://arxiv.org/abs/1612.06890).
The data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Dataset name | Directory under `$LMUData` | Split | Questions |
| --- | --- | --- | ---: |
| `CLEVR_VAL` | `CLEVR_v1.0` | val | 149,991 |
| `CLEVR_CoGenT_VAL_A` | `CLEVR_CoGenT_v1.0` | valA | 150,000 |
| `CLEVR_CoGenT_VAL_B` | `CLEVR_CoGenT_v1.0` | valB | 149,991 |

Extract the archive **with images** under `$LMUData` (default `~/LMUData`).
Only the validation files are needed. Keep the original layout, for example

```text
CLEVR_CoGenT_v1.0/
  images/valB/CLEVR_valB_000000.png
  ...
  questions/CLEVR_valB_questions.json
```

Run any split independently. To compare conditions, use the same checkpoint
and decoding settings for both runs. Set `MODEL` to a model name registered
in VLMEvalKit.

```bash
python run.py --model "$MODEL" --data CLEVR_VAL
python run.py --model "$MODEL" --data CLEVR_CoGenT_VAL_A CLEVR_CoGenT_VAL_B
```

CoGenT swaps which colors are available for cubes and cylinders. A and B
have different questions and image sets. Their question IDs start at zero
independently, so do not join them by ID or pool them into one accuracy.
Report any adaptation between A and B.

The model sees only the scene and the question with a short answer instruction.
The evaluator compares the entire response to the canonical answer after
trimming surrounding whitespace, lowercasing, and removing at most one final
period. For example, `Yes.` matches `yes`, while `not yes` does not.
Counts use digits. Missing responses in a submitted row count as incorrect.

The final program operation gives the breakdown by count, existence, integer
comparison, attribute query and attribute comparison. Scores are percentages.
Overall accuracy weights each question equally. A partial prediction file
scores only the supplied IDs. Use the counts above to check completeness
before reporting a full validation result.
