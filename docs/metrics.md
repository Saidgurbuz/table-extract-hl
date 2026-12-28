# How much of the structure survives an error?

[Comparison and timing](comparison.md) · [Download the numerical table](comparison.csv) · [Example](../README.md#try-it)

All five measures are on a 0–100 scale. A missing span can make a perfect layout score zero while changing the two similarity scores only slightly.

* **Exact** requires both dimensions and every anchored spanning rectangle.
* **Shape** requires the two dimensions. The CSV also gives separate row and column accuracy.
* **[GriTS-Top](https://arxiv.org/abs/2203.12555)** rewards a well-aligned grid even when its dimensions or some spans are wrong. Only the cell topology variant is scored here.
* **[TEDS-S](https://arxiv.org/abs/1911.10683)** is structure-only tree edit similarity. We serialize empty cells with rowspan and colspan, stripping text, header roles and grouping tags. This common representation differs from some papers' HTML conventions.
* **Merge F1** pools exact matches of the start row, start column, height and width of spanning cells. The CSV also includes F1 for rowspans, colspans and all cells.

All predictors receive grayscale crops. For neural methods only, the Docling column uses a common pixel-based quarter-turn helper. Invalid grids stay in the denominator. The [protocol](comparison.md) gives raw Docling scores, caveats about data overlap and the effect of different box decoders. These are samples, separate from official leaderboard splits.

## Equal-weight mean over Docling, SynthTabNet and PubTabNet

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 40.09 | 63.09 | 91.87 | 89.88 | 52.43 |
| HL 1 KB | 28.39 | 47.04 | 85.57 | 82.23 | 32.81 |
| SLANet English mobile | 41.84 | 67.49 | 89.92 | 88.32 | 45.88 |
| SLANet Plus (ONNX) | 37.13 | 60.24 | 87.98 | 86.32 | 41.67 |
| SLANet Plus (Paddle) | 37.13 | 60.24 | 87.98 | 86.32 | 41.67 |
| SLANet (Paddle) | 37.17 | 58.35 | 85.92 | 84.26 | 40.63 |
| TinyLens Small | 22.75 | 49.69 | 85.59 | 82.85 | 27.68 |
| TinyLens Base | 27.64 | 62.95 | 87.19 | 84.68 | 41.73 |
| TATR v1.1-all | 30.96 | 65.91 | 87.83 | 85.18 | 38.31 |
| TableFormer Fast | 36.03 | 64.50 | 91.87 | 90.15 | 42.11 |
| TableFormer Accurate | 39.24 | 69.42 | 90.70 | 88.79 | 44.86 |
| TableFormer V2 preview | 21.29 | 32.71 | 86.37 | 83.40 | 16.72 |

## Docling · 1215 crops

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 53.66 | 70.86 | 93.67 | 92.02 | 59.94 |
| HL 1 KB | 33.50 | 51.60 | 85.01 | 81.08 | 42.13 |
| SLANet English mobile | 40.33 | 62.14 | 85.83 | 84.14 | 39.17 |
| SLANet Plus (ONNX) | 31.28 | 50.86 | 83.99 | 82.19 | 30.41 |
| SLANet Plus (Paddle) | 31.28 | 50.86 | 83.99 | 82.19 | 30.41 |
| SLANet (Paddle) | 33.74 | 50.86 | 81.65 | 79.80 | 30.54 |
| TinyLens Small | 28.89 | 45.02 | 88.42 | 85.57 | 31.84 |
| TinyLens Base | 38.35 | 57.70 | 90.65 | 88.46 | 51.55 |
| TATR v1.1-all | 44.69 | 61.65 | 94.04 | 92.03 | 48.03 |
| TableFormer Fast | 43.87 | 69.88 | 93.84 | 92.31 | 48.70 |
| TableFormer Accurate | 49.14 | 77.78 | 93.41 | 91.88 | 51.83 |
| TableFormer V2 preview | 30.21 | 43.37 | 90.08 | 87.76 | 21.96 |

## SynthTabNet · 731 crops

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 25.72 | 54.86 | 91.31 | 89.47 | 59.50 |
| HL 1 KB | 15.60 | 33.93 | 84.58 | 82.40 | 52.29 |
| SLANet English mobile | 6.29 | 47.74 | 86.66 | 84.13 | 20.72 |
| SLANet Plus (ONNX) | 6.29 | 38.71 | 83.27 | 80.82 | 20.36 |
| SLANet Plus (Paddle) | 6.29 | 38.71 | 83.27 | 80.82 | 20.36 |
| SLANet (Paddle) | 5.75 | 34.75 | 79.83 | 77.40 | 19.37 |
| TinyLens Small | 1.09 | 32.69 | 76.22 | 72.96 | 8.83 |
| TinyLens Base | 0.55 | 49.52 | 77.80 | 74.31 | 18.99 |
| TATR v1.1-all | 0.14 | 51.57 | 74.99 | 70.57 | 11.53 |
| TableFormer Fast | 6.29 | 38.71 | 86.37 | 84.09 | 23.84 |
| TableFormer Accurate | 7.39 | 45.96 | 84.49 | 81.81 | 24.85 |
| TableFormer V2 preview | 1.37 | 9.71 | 79.32 | 75.93 | 1.53 |

## PubTabNet · 768 crops

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 40.89 | 63.54 | 90.63 | 88.15 | 37.86 |
| HL 1 KB | 36.07 | 55.60 | 87.11 | 83.21 | 4.01 |
| SLANet English mobile | 78.91 | 92.58 | 97.26 | 96.68 | 77.75 |
| SLANet Plus (ONNX) | 73.83 | 91.15 | 96.68 | 95.94 | 74.24 |
| SLANet Plus (Paddle) | 73.83 | 91.15 | 96.68 | 95.94 | 74.24 |
| SLANet (Paddle) | 72.01 | 89.45 | 96.26 | 95.56 | 72.00 |
| TinyLens Small | 38.28 | 71.35 | 92.14 | 90.02 | 42.38 |
| TinyLens Base | 44.01 | 81.64 | 93.11 | 91.28 | 54.64 |
| TATR v1.1-all | 48.05 | 84.51 | 94.45 | 92.95 | 55.36 |
| TableFormer Fast | 57.94 | 84.90 | 95.41 | 94.04 | 53.80 |
| TableFormer Accurate | 61.20 | 84.51 | 94.20 | 92.68 | 57.92 |
| TableFormer V2 preview | 32.29 | 45.05 | 89.71 | 86.51 | 26.66 |

## cTDaR modern · 141 crops

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 23.40 | 33.33 | 83.70 | 78.08 | 51.43 |
| HL 1 KB | 19.86 | 24.11 | 74.39 | 68.73 | 31.51 |
| SLANet English mobile | 40.43 | 51.77 | 88.68 | 86.09 | 37.30 |
| SLANet Plus (ONNX) | 34.04 | 46.10 | 87.06 | 84.01 | 39.69 |
| SLANet Plus (Paddle) | 34.04 | 46.10 | 87.06 | 84.01 | 39.69 |
| SLANet (Paddle) | 31.21 | 43.26 | 83.67 | 80.34 | 41.58 |
| TinyLens Small | 20.57 | 31.21 | 84.75 | 80.94 | 19.12 |
| TinyLens Base | 24.82 | 37.59 | 84.73 | 81.33 | 30.18 |
| TATR v1.1-all | 40.43 | 73.76 | 93.01 | 91.47 | 44.64 |
| TableFormer Fast | 58.16 | 72.34 | 94.59 | 92.44 | 51.32 |
| TableFormer Accurate | 60.28 | 73.76 | 93.54 | 91.56 | 55.24 |
| TableFormer V2 preview | 35.46 | 41.84 | 88.34 | 84.56 | 28.38 |

## cTDaR historical · 202 crops

| Method | Exact | Shape | GriTS-Top | TEDS-S | Merge F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 4.95 | 5.45 | 55.56 | 47.03 | 0.89 |
| HL 1 KB | 0.00 | 0.99 | 32.51 | 26.46 | 0.26 |
| SLANet English mobile | 7.43 | 7.43 | 30.96 | 28.52 | 1.47 |
| SLANet Plus (ONNX) | 8.91 | 12.87 | 37.07 | 33.75 | 4.99 |
| SLANet Plus (Paddle) | 8.91 | 12.87 | 37.07 | 33.75 | 4.99 |
| SLANet (Paddle) | 8.91 | 11.88 | 48.52 | 44.62 | 3.49 |
| TinyLens Small | 0.50 | 4.46 | 59.14 | 50.22 | 9.54 |
| TinyLens Base | 1.98 | 3.47 | 36.03 | 30.29 | 10.43 |
| TATR v1.1-all | 8.42 | 11.88 | 60.58 | 54.75 | 6.28 |
| TableFormer Fast | 8.42 | 10.40 | 46.53 | 43.96 | 2.55 |
| TableFormer Accurate | 10.40 | 13.86 | 45.95 | 42.60 | 10.65 |
| TableFormer V2 preview | 9.41 | 10.40 | 46.42 | 48.30 | 0.00 |

The CSV repeats file bytes and median and p95 latency from a separate 64-image workload for each model. All latency values are milliseconds per call on one core. The mean row averages three source-level scores, including the three separately pooled F1 values. Transfer samples are excluded from this mean.
