# What the measurements cover

These are **local measurements on sampled crops** for the first two programs, HL 1 KB v1 and HL 16 KB v1. See the [follow-up study](follow-up.md) for all four on new images. These studies are separate from official benchmark leaderboards and published paper scores. This repository ships inference code and original examples. It does not distribute the study images, annotations, training pipeline or evaluation harness. The checks here verify inference and byte counts. They cannot reproduce the benchmark from scratch.

## Matching the whole grid

**Exact** requires the row count, column count and complete set of merged rectangles. **Shape** requires only the two counts. **GriTS-Top** gives partial credit for aligned cell topology. **Structure TEDS** compares the edit distance of two empty HTML trees with spans and without header groups. **Merge F1** pools exact matches of the start row, start column, height and width of each spanning cell. All scores are on a 0–100 scale. Text, header roles and pixel positions are outside this comparison. Invalid predictions fail. When a decoded sequence leaves slots unclaimed, the evaluator can treat them as blank. Auto applies the larger program's quarter-turn correction to TableFormer on Docling. The other datasets use raw crops throughout.

| Sample | Predictor | Exact | Shape | GriTS-Top | Structure TEDS | Merge F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Docling validation · 1,310 | 997 B | 32.06 | 51.37 | 85.14 | 81.08 | 37.68 |
|  | 15,898 B | 54.43 | 71.83 | 93.24 | 91.77 | 53.06 |
|  | TableFormer Fast, auto | 42.90 | 74.05 | 93.91 | 92.40 | 44.56 |
|  | TableFormer Accurate, auto | 48.09 | 80.00 | 93.64 | 92.30 | 46.80 |
|  | TableFormer V2 preview, auto | 30.00 | 40.92 | 90.62 | 88.27 | 24.63 |
| SynthTabNet test · 720 | 997 B | 15.00 | 30.56 | 80.60 | 78.69 | 46.92 |
|  | 15,898 B | 26.81 | 56.94 | 90.98 | 89.61 | 56.21 |
|  | TableFormer Fast | 7.08 | 40.00 | 85.46 | 83.18 | 21.67 |
|  | TableFormer Accurate | 6.11 | 46.25 | 85.15 | 82.62 | 24.99 |
|  | TableFormer V2 preview | 1.25 | 9.17 | 78.15 | 74.94 | 1.99 |
| PubTabNet validation · 768 | 997 B | 23.96 | 40.23 | 81.37 | 75.24 | 6.08 |
|  | 15,898 B | 33.46 | 56.38 | 87.53 | 84.71 | 27.23 |
|  | TableFormer Fast | 59.64 | 84.24 | 95.28 | 93.78 | 46.83 |
|  | TableFormer Accurate | 61.07 | 81.90 | 93.94 | 92.31 | 49.54 |
|  | TableFormer V2 preview | 32.81 | 45.83 | 89.48 | 86.19 | 27.15 |

Without orientation assistance, Docling exact accuracy was 27.79 for Fast, 30.99 for Accurate and 18.93 for V2 preview. All tests use the released [V1 checkpoints](https://huggingface.co/docling-project/docling-models/tree/2199320848bb9a8a519d22e4b528185a4f9a6f64) and [V2 preview](https://huggingface.co/docling-project/TableFormerV2/tree/e41ba5da7ef69004f4b329168791c2987abf917c).

**Why the ranking changes.** On Docling, the larger program matched 713 complete grids. On the 768 tables containing merges it got 299 right against 175 for orientation-assisted Accurate. On the other 542 tables Accurate led 455 to 414. Accurate also recovered the dimensions more often overall. Requiring the compact program to recover orientation and interior cuts within tolerance as well as topology brings its 54.43% down to 45.19%.

The difference in Docling exact matches was +6.34 percentage points for the larger program versus Accurate auto, with a paired 95% bootstrap interval of +3.12 to +9.82. In an exploratory check, omitting one 173-image source reversed the difference to −2.46 points. On PubTabNet the larger program trailed Accurate by 27.60 points (95% interval −31.69 to −23.51). We used 3,000 paired resamples of document groups. These intervals do not capture shifts in the mix of publishers or table styles.

## Protocol

- We reserved the samples and fixed screening rules before locking the predictors, then scored them on 2,798 images. Docling contributed 1,288 groups, SynthTabNet 720 and PubTabNet 765. The SynthTabNet sample contains 332 sparse, 196 financial and 192 marketing tables.
- We checked available document identifiers, file and pixel matches, text signatures and visual fingerprints for overlap with earlier data. Screening excluded eight Docling images after comparing normalized 40 × 40 upright thumbnails with and without margins at a cosine similarity threshold of 0.99.
- Earlier experiments informed design choices. Training and development used separate Docling, SynthTabNet and financial material. Neither predictor used dedicated PubTabNet training data. Shared templates or republished documents can still cause overlap. Membership in the neural checkpoint's training data is unknown.
- All methods received the same decoded grayscale crops, replicated into three channels for TableFormer. Docling includes 425 quarter-turned crops. **Raw** uses the input as supplied. **Auto** gives TableFormer the larger predictor's pixel-based quarter turn only. No ground-truth orientation, deskewing, PDF text or OCR was supplied to TableFormer. Text matching was disabled.
- TableFormer can produce richer information than this common grid target. [The original paper](https://arxiv.org/abs/2203.01017) and [the GriTS definition](https://arxiv.org/abs/2203.12555) provide context. Published structure TEDS and the percentage of perfectly matched grids measure different things.

## Warm CPU latency

On one Intel Xeon Platinum 8468 core, we timed the standalone predictors on a separate set of 64 in-memory crops, half Docling and half SynthTabNet. Times include preprocessing and materializing predictions. They exclude loading, disk I/O and image decoding.

| Predictor | Median | 95th percentile |
| --- | ---: | ---: |
| 997 B | 2.44 ms | 9.26 ms |
| 15,898 B | 47.84 ms | 146.82 ms |
