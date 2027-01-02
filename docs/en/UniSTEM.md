# UniSTEM U2 (crystal-structure prediction)

[UniSTEM](https://arxiv.org/abs/2611.40639), released 30 November 2026, evaluates
atomic-scale electron microscopy understanding and generation. This adapter
implements the complete **U2 structure/chemistry prediction** subtask, not G1,
G2, U1, U3 or U4. The U2 test set has 4,392 simulated STEM micrographs, 777
unique structure IDs and four imaging modes (ABF, ADF, BF, HAADF; 1,098 per mode).

## Data and usage

The official [benchmark archive](https://huggingface.co/datasets/LeonardoKong/UniSTEM-bench/tree/c4acda869faeda92247be512ae5d9e36b175fd8a)
is revision- and SHA-256-pinned; the loader checks the archive and reads only
U2's full manifest and images, not the other tasks or quick-start sample.
Download size is about 2.32 GB; U2 image cache is about 246 MB. Original image
bytes are preserved, with neutral names. Image data are not bundled in this PR.
The UniSTEM research license permits academic/non-commercial evaluation; the
underlying acquisition and annotation licenses take precedence. Cite the
UniSTEM paper in publications and consult the authors for other uses.

```bash
python run.py --data UniSTEM_U2 --model YOUR_MODEL
```

The original prompt (including provided imaging conditions, zone axis, mode
and element identities) is preserved; its `<image>` marker is replaced by the
actual image message. No ground truth, sample ID, or metadata beyond the
published prompt is provided to the model. The task requests a JSON object
with `formula`, `a`, `b`, `c`, `alpha`, `beta`, `gamma`, and `z_orientation`.

## Evaluation

The adapter reports formula exact accuracy over all rows (primary `Overall`),
JSON-valid rate, exact element-set accuracy, and conditional lattice relative
errors and Miller-index orientation angle (with explicit coverage). It also
reports formula accuracy by mode and zone axis. Formula matching is literal,
not reduced-formula equivalence; the element-set metric is a separate weaker
criterion. The lattice metric uses absolute relative errors (fractional,
not percent), medians, and six per-parameter summaries. The angle is the
Euclidean index-vector angle used by the upstream validator, not a
metric-tensor-derived physical misorientation. Incompatible index dimensions
are not accepted for the angle metric and reduce its coverage.

The parser accepts a single complete JSON object (optionally fenced), rejects
conflicting objects and duplicate keys, non-finite values, invalid lattice
parameters, invalid orientation vectors, and malformed formula strings.
Unparseable predictions count as errors in all-row formula and element-set
accuracy, and do not enter the conditional lattice or orientation metrics.
This stricter parser and all-row denominators differ from the upstream
[validator](https://github.com/leonardokong486/UniSTEM/tree/c285794c16e144c3110ef3dc2dbc74058fe3e27d/code/eval),
which also reports scores on parsed outputs. Do not equate the adapter's
primary score with complete physical structural accuracy or with the full
published benchmark.

## Verification

CPU-only tests include the complete pinned archive when `UNISTEM_ARCHIVE` is
set; all U2 images are verified as PNGs and compared byte-for-byte against
their original archive members. Manifest JSON answers are checked against
separately supplied formula and orientation fields. Reference predictions
produce exact formula and element-set accuracy of 100%, zero lattice error,
and numerical-zero angle; invalid predictions have zero coverage and accuracy.
A separate local comparison against the pinned upstream scalar scoring functions
used deterministic perturbations of all 4,392 structures; the lattice-median
and orientation-angle results agreed within 1e-12. No VLM inference or full GPU-framework integration was performed. AI assistance
was used for implementation and testing.
