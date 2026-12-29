# TabMWP

[TabMWP](https://promptpg.github.io/) pairs math word problems with tables. This adapter evaluates the 7,686 test problems using the original PNGs. The adapter enforces the same short-answer prompt across model wrappers. It includes the question, unit and any answer options. The model must read the table from the image. Neither the text transcription nor the worked solution is included.

## Prepare the official data

Review the [dataset terms](https://github.com/lupantech/PromptPG#license) (CC BY-NC-SA 4.0). Point `$LMUData/images/TabMWP` at the authors' `data/tabmwp` directory. It should contain `problems_test.json` and `tables/<problem_id>.png`. To download just the test split, run these commands from the VLMEvalKit directory.

```bash
export LMUData="$HOME/LMUData"
mkdir -p "$LMUData/images"
git clone --filter=blob:none --no-checkout https://github.com/lupantech/PromptPG.git "$LMUData/PromptPG"
(
    cd "$LMUData/PromptPG"
    git sparse-checkout set --no-cone /data/tabmwp/problems_test.json
    git checkout 5a1a52214521590b075f545b76a4f5ce666345e3
    python -c 'import json; print("\n".join(f"/data/tabmwp/tables/{i}.png" for i in json.load(open("data/tabmwp/problems_test.json"))))' | git sparse-checkout add --stdin
)
ln -s "$LMUData/PromptPG/data/tabmwp" "$LMUData/images/TabMWP"
python run.py --data TabMWP --model <model-name>
```

## Scoring

The evaluator joins predictions to annotations using the original problem IDs. It expects short final answers. For the 5,694 numeric questions it handles signs, currency, thousands separators, fractions and units. Fractions and decimals are rounded to three decimal places following [PromptPG](https://github.com/lupantech/PromptPG/blob/5a1a52214521590b075f545b76a4f5ce666345e3/run_gpt3/run_gpt3.py#L53-L81). When the question asks for a percentage, include the percent sign (e.g. `19.4%`). The scorer preserves that sign following the reference. A percentage mentioned in the problem context alone does not change the requested answer format. For the 1,992 multiple-choice questions, return a letter or the option text. Invalid and ambiguous responses receive no credit. This adapter does not guess an option from free-form reasoning.

The `_results` file contains per-problem hit flags. The `_acc.csv` file reports percentages overall and by question type, answer type and grade band (1–6, 7–8), following the [official breakdown](https://github.com/lupantech/PromptPG/blob/5a1a52214521590b075f545b76a4f5ce666345e3/evaluate_acc.py). Scores from the paper use text-based table inputs. Specify the image-only setting when reporting results.

## Reproduce the scorer check

After preparing the data, run the following from the repository root. This checks the authors' extracted predictions against their per-problem verdicts. It needs no model, image decoding or paid judge.

```bash
git -C "$LMUData/PromptPG" sparse-checkout add /results/gpt3/exp1_test_TQ-A_0_seed_2.json
python - <<'PY'
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from vlmeval.dataset import build_dataset
from vlmeval.smp import get_intermediate_file_path, load

archive = Path(os.environ["LMUData"]) / "PromptPG/results/gpt3/exp1_test_TQ-A_0_seed_2.json"
records = json.loads(archive.read_text())["results"]
dataset = build_dataset("TabMWP")
assert set(dataset.data["index"]) == {int(pid) for pid in records}
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "predictions.tsv")
    rows = [(int(pid), row["prediction"]) for pid, row in records.items()]
    pd.DataFrame(rows, columns=["index", "prediction"]).to_csv(path, sep="\t", index=False)
    print(dataset.evaluate(path))
    detail = load(get_intermediate_file_path(path, "_results"))
    hits = detail.set_index("index")["hit"].to_dict()
    assert hits == {int(pid): row["true_false"] for pid, row in records.items()}
    assert sum(hits.values()) == 4428
PY
```
