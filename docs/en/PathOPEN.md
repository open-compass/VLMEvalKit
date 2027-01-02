# PathOPEN original-image evaluation

PathOPEN (Naeem et al., 20 November 2026, [arXiv:2611.27469](https://arxiv.org/abs/2611.27469)) is a pathologist-curated histopathology dataset. Cite the [dataset DOI](https://doi.org/10.5281/zenodo.24358341) and the [authors' Hugging Face release](https://huggingface.co/datasets/xuzhl/PathOPEN). The data license is CC BY 4.0. The adapter downloads the original-image parquet at revision `fd7e3158f0b81dd3bde0976ae4a8bfe1d130bd80`, verifies its SHA-256, and extracts unchanged original bytes locally; no benchmark data are redistributed by this PR.

## Supported datasets

- `PathOPEN_MCQ`: 229 image-question pairs, source-order five-choice options.
- `PathOPEN_MCQ_Shuffle1`: the same 229 items, independently permuted using a fixed image-ID/seed-1 key with the correct option remapped. This is a position-bias diagnostic, not an independent test set.
- `PathOPEN_YN`: 229 image-question pairs, with strict yes/no output required.

All images belong to 155 available cases. Cases 9 and 79 have no original image and are not included. Repeated image/question pairs from a case must not be considered independent patients; do not split them into train and test. The dataset is for research evaluation, not clinical use.

```bash
python run.py --data PathOPEN_MCQ PathOPEN_MCQ_Shuffle1 PathOPEN_YN --model YOUR_MODEL
```

The MCQ adapter accepts a single valid choice letter, a clear explicit single-letter answer, or a unique exact option string. It rejects ambiguous or unparsed predictions rather than dropping them. The original authors' code uses additional tolerant fuzzy rules; this adapter deliberately uses stricter deterministic parsing, so scores on free-form output need not exactly reproduce paper scores. Yes/no uses exact agreement after response-format normalization. The output reports micro-averaged accuracy, parse rate, MCQ accuracy above 20% chance, and organ, magnification and pathology-category accuracy. Group sizes vary and should be reported alongside subgroup scores.

The source MCQ correct-letter counts are A=86, B=40, C=38, D=32 and E=33. Shuffle1 counts are A=53, B=42, C=43, D=54 and E=37. An always-A source-order model would therefore obtain 37.55%, not the random-choice 20%; use the shuffle condition to inspect position sensitivity. No augmented images or open-ended scoring are included, and no clinician validation or model performance is claimed by this integration.

## Validation

The unit tests run on CPU with lightweight framework boundaries, no model or API. To enable the optional full-data test set `PATHOPEN_PARQUET` to the pinned `originals.parquet`, then run `pytest -q tests/test_pathopen.py`. The full-data check verifies all 229 originals/155 cases, the answer remapping across both MCQ conditions and oracle/wrong-answer scoring for all 687 image-question instances.
