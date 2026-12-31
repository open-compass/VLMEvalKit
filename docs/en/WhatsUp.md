# What's Up controlled images

[What's Up](https://aclanthology.org/2023.emnlp-main.568/) tests spatial reasoning by changing one relationship at a time while keeping the objects fixed. `WhatsUp` uses the [authors' Controlled A and B data](https://github.com/amitakamath/whatsup_vlms) for four-way generative caption selection. The paper ranks captions by image-text similarity. Report the prompting protocol when comparing scores.

## Prepare the data

Download `controlled_images_dataset.json`, `controlled_clevr_dataset.json`, `controlled_images.tar.gz` and `controlled_clevr.tar.gz` from the [official data folder](https://drive.google.com/drive/folders/164q6X9hrvP-QYpi3ioSnfMuyHpG5oRkZ). Extract both archives alongside the JSON files. Point `$LMUData/images/WhatsUp` at the directory containing the two JSONs and the `controlled_images/` and `controlled_clevr/` folders.

```bash
export LMUData="$HOME/LMUData"
mkdir -p "$LMUData/images"
ln -s /path/to/whatsup_vlms/data "$LMUData/images/WhatsUp"
python run.py --data WhatsUp --model <model-name>
```

The dataset supplies the prompt even when a model has its own generic multiple-choice template. The first source caption always matches the image. The adapter sorts the captions and shuffles them with a seed derived from the subset and object pair. This gives the four views identical choices with each letter correct once. Pass only image pixels and prompt text to the model. The source filenames encode the relationship.

Each prediction ID is derived from the subset, image filename and ordered choices. Reordering the annotation rows preserves the IDs. Regenerate any cached predictions that use legacy sequential row numbers before running evaluation.

## Read the scores

The scorer accepts one letter (e.g. `B` or `(B)`) or the exact caption, ignoring case. If a response copies a full option such as `B. A mug behind a cup`, the letter must match the displayed caption. Missing, incomplete and contradictory responses count as misses. For a partial run, keep all four views of each selected object pair.

| Subset | Images | Object pairs | Opposite relations |
| --- | ---: | ---: | --- |
| A | 412 | 103 | left/right and on/under |
| B | 408 | 102 | left/right and in front/behind |

The `_acc.csv` file reports percentages following the [reference grouping](https://github.com/amitakamath/whatsup_vlms/blob/7c1f2550eace32e7b8c77de5a792347c402960d1/dataset_zoo/aro_datasets.py#L478-L501). `Overall` measures individual images. `Pair` requires both opposite relations to be correct. `Set` requires all four. The final row averages the evaluated subsets with equal weight. A fixed letter yields 25%, 0%, and 0% respectively. Inspect `_results` for per-image predictions, relations and hit flags.
