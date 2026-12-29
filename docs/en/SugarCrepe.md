# SugarCrepe

[SugarCrepe](https://arxiv.org/abs/2306.14610) tests whether a model can distinguish a correct caption from a plausible distractor for the same image. This adapter uses the authors' [two-order generative protocol](https://github.com/RAIVNLab/sugar-crepe/tree/0047054b243992f0fad63d6f64f7544862daf846/gpt-4v-results). Each image-caption pair produces two prompts, with the correct caption first and then second. Both prompts ask for a numbered choice. The dataset supplies the prompt so model-specific VQA templates cannot append extra instructions to either order.

## Run

Extract [COCO 2017 validation images](https://cocodataset.org/#download) and point the image directory at the extracted JPEGs. For example, with a fresh data directory, run

```bash
export LMUData="$HOME/LMUData"
mkdir -p "$LMUData/images"
ln -s /path/to/val2017 "$LMUData/images/SugarCrepe"
python run.py --data SugarCrepe --model <model-name>
```

Replace `<model-name>` with a registered VLM. The loader downloads the seven small [annotation files](https://github.com/RAIVNLab/sugar-crepe/tree/0047054b243992f0fad63d6f64f7544862daf846/data) into `$LMUData/SugarCrepe/`. For offline use, copy those JSON files there beforehand. The images stay local.

## Read the scores

The pinned annotations have 7,511 pairs and 15,022 prompts. The published GPT-4V logs include an additional `swap_obj` record (ID 108). The adapter follows the annotations, with 245 pairs in this split. Match records by split and source ID when comparing to archived responses.

The evaluator accepts a single unambiguous `(1)` or `(2)` marker, or a bare numeric choice. Missing and ambiguous answers receive zero credit. Keep both orders of each pair when evaluating a subset. No judge model is needed.

The `_acc.csv` file gives percentages for each split and the entire set. `PositiveFirst` and `NegativeFirst` measure accuracy for each order. `Overall` is accuracy across individual prompts, weighted by the number of pairs in each split. `BothCorrect` is an additional diagnostic, the share of pairs answered correctly in both orders. A model that always selects the first caption gets 50% overall and 0% on this diagnostic. The `_results` file contains each prompt's prediction and hit flag.
