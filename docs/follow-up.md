# What did the extra geometry buy us?

[Run the programs](../README.md) · [How the algorithms work](method.md) · [First study](results.md)

The largest improvement was on scientific tables. The 996-byte program recovered **102 more complete grids** than its 997-byte predecessor on 768 PubTabNet validation images. The larger update gained **68**. The larger update gained 70 on tables without merges and lost two on tables with merges. Most of the gain came from getting the dimensions right.

## Exact layouts

We compared seven image-only methods on the same inputs. The score is the percentage of crops with **both dimensions and all merged rectangles** correct. Empty unit cells count toward the grid. An invalid prediction fails. The first three samples form the main comparison. The other two come from [ICDAR 2019 cTDaR](https://github.com/cndplab-founder/ICDAR2019_cTDaR/tree/171934db38a9e230e23b87a5afe86f8c83edaa95). We supplied the crops for those pages and evaluated logical grids separately from the competition's localization and adjacency tasks.

| Method | Docling val · 1,215 | SynthTabNet test · 731 | PubTabNet val · 768 | Equal mean of first three | Historical scans · 202 | Modern pages · 141 |
|---|---:|---:|---:|---:|---:|---:|
| [HL 1 KB · 996 B](../table_extract_hl/hl1k.py) | 33.50 | 15.60 | 36.07 | 28.39 | 0.00 | 19.86 |
| [HL 16 KB · 15,904 B](../table_extract_hl/hl16k.py) | **53.66** | 25.72 | 40.89 | **40.09** | 4.95 | 23.40 |
| [HL 1 KB v1 · 997 B](../table_extract_hl/hl1k_v1.py) | 33.33 | 15.18 | 22.79 | 23.77 | 0.00 | 19.86 |
| [HL 16 KB v1 · 15,898 B](../table_extract_hl/hl16k_v1.py) | 53.09 | **26.54** | 32.03 | 37.22 | 5.94 | 28.37 |
| TableFormer V1 Fast | 43.87 | 6.29 | 57.94 | 36.03 | 8.42 | 58.16 |
| TableFormer V1 Accurate | 49.14 | 7.39 | **61.20** | 39.24 | **10.40** | **60.28** |
| TableFormer V2 preview | 30.21 | 1.37 | 32.29 | 21.29 | 9.41 | 35.46 |

**Rotation.** On Docling, 399 crops are quarter-turned. Each standalone program estimates orientation. For the TableFormer rows above, the first 15,898-byte program supplies its pixel-based quarter turn. Its deskewing, contrast correction and grid do not reach the neural model. Original, unrotated neural calls on the supplied Docling inputs scored 28.48%, 33.74% and 20.41% respectively. On the 816 naturally upright crops, HL 16 KB scored 51.72% and assisted Accurate 49.63%. The other four datasets use raw TableFormer predictions throughout.

### How much does the domain matter?

On Docling, HL 16 KB recovered 652 complete grids and Accurate recovered 597. On one source within Docling, SFT, HL 16 KB got 63/142 and Accurate got 0/142. Removing this source leaves **54.89% for HL 16 KB and 55.64% for Accurate**. On the 139 financial tables, the difference was even larger in the other direction, 49 correct for HL 16 KB and 104 for Accurate. A change in the source mix can reverse the ranking.

The intervals below use 3,000 paired bootstrap draws of entire document or content groups within each sample. Values are differences in percentage points with 95% intervals. The last column weights each primary dataset equally and draws from each one independently.

| Difference in exact layouts | Docling | SynthTabNet | PubTabNet | Equal source mean |
|---|---:|---:|---:|---:|
| HL 1 KB minus first small | +0.16 [−1.32, 1.66] | +0.41 [−0.55, 1.37] | +13.28 [10.68, 15.89] | +4.62 [3.55, 5.68] |
| HL 16 KB minus first large | +0.58 [−1.40, 2.54] | −0.82 [−2.74, 0.96] | +8.85 [5.73, 11.72] | +2.87 [1.51, 4.18] |
| HL 16 KB minus Accurate | +4.53 [1.07, 7.69] | +18.33 [14.91, 21.75] | −20.31 [−23.96, −16.67] | +0.85 [−1.15, 2.82] |

There is evidence of improvement over our previous versions on the three-source mean. The interval against Accurate includes a tie. These intervals do not account for a change in publishers, renderers or annotation policy.

## Partial credit

**Shape** requires both dimensions. [GriTS-Top](https://arxiv.org/abs/2203.12555) rewards partial topology after aligning the grids. **Structure TEDS** measures edit similarity between empty HTML tables with spans and no header wrappers. **Merge F1** pools exact anchored span matches. All four range from 0 to 100. Missing slots can be decoded as blank unit cells. Outputs with no valid rectangular interpretation get zero credit.

| Sample | Method | Shape | GriTS-Top | Structure TEDS | Merge F1 |
|---|---|---:|---:|---:|---:|
| Docling | HL 1 KB | 51.60 | 85.01 | 81.08 | 42.13 |
| | HL 16 KB | 70.86 | 93.67 | 92.02 | 59.94 |
| | Fast | 69.88 | 93.84 | 92.31 | 48.70 |
| | Accurate | 77.78 | 93.41 | 91.88 | 51.83 |
| | V2 | 43.37 | 90.08 | 87.76 | 21.96 |
| SynthTabNet | HL 1 KB | 33.93 | 84.58 | 82.40 | 52.29 |
| | HL 16 KB | 54.86 | 91.31 | 89.47 | 59.50 |
| | Fast | 38.71 | 86.37 | 84.09 | 23.84 |
| | Accurate | 45.96 | 84.49 | 81.81 | 24.85 |
| | V2 | 9.71 | 79.32 | 75.93 | 1.53 |
| PubTabNet | HL 1 KB | 55.60 | 87.11 | 83.21 | 4.01 |
| | HL 16 KB | 63.54 | 90.63 | 88.15 | 37.86 |
| | Fast | 84.90 | 95.41 | 94.04 | 53.80 |
| | Accurate | 84.51 | 94.20 | 92.68 | 57.92 |
| | V2 | 45.05 | 89.71 | 86.51 | 26.66 |
| Historical | HL 1 KB | 0.99 | 32.51 | 26.46 | 0.26 |
| | HL 16 KB | 5.45 | 55.56 | 47.03 | 0.89 |
| | Fast | 10.40 | 46.53 | 43.96 | 2.55 |
| | Accurate | 13.86 | 45.95 | 42.60 | 10.65 |
| | V2 | 10.40 | 46.42 | 48.30 | 0.00 |
| Modern | HL 1 KB | 24.11 | 74.39 | 68.73 | 31.51 |
| | HL 16 KB | 33.33 | 83.70 | 78.08 | 51.43 |
| | Fast | 72.34 | 94.59 | 92.44 | 51.32 |
| | Accurate | 73.76 | 93.54 | 91.56 | 55.24 |
| | V2 | 41.84 | 88.34 | 84.56 | 28.38 |

The [V1 Fast and Accurate checkpoints](https://huggingface.co/docling-project/docling-models/tree/2199320848bb9a8a519d22e4b528185a4f9a6f64) and [V2 preview](https://huggingface.co/docling-project/TableFormerV2/tree/e41ba5da7ef69004f4b329168791c2987abf917c) can return cell boxes and [structure tokens](https://arxiv.org/abs/2305.03393) with roles and occupancy. Docling can attach PDF text or OCR separately. HL returns grid boundaries and spans. We compare their shared logical output. The [original TableFormer paper](https://arxiv.org/abs/2203.01017) used a different split and scoring protocol.

## Speed on already decoded images

A separate sample of 64 earlier crops, half Docling and half SynthTabNet, was held in memory. The timings cover preprocessing, prediction and materializing the result, excluding file loading, page detection, rotation assistance for neural models and OCR. We measured warm calls on Intel Xeon Platinum 8468 CPUs and an NVIDIA H100.

| Method | Stored file | CPU one core p50 / p95 | One CPU core, tables/s | Eight CPU cores, tables/s | H100 B1 p50 | H100 B16 tables/s |
|---|---:|---:|---:|---:|---:|---:|
| HL 1 KB | 996 B | 2.46 / 9.45 ms | 288.32 | 1,801.57 | — | — |
| HL 16 KB | 15,904 B | 50.60 / 141.42 ms | 16.53 | 111.37 | — | — |
| Fast | 145,453,276 B | 2.30 / 8.62 s | 0.30 | 4.18 | 153 ms | 15.18 |
| Accurate | 212,758,388 B | 5.40 / 80.48 s | 0.08 | 2.83 | 293 ms | 7.04 |
| V2 preview | 209,735,468 B | 3.92 / 23.00 s | 0.14 | 6.03 | 356 ms | 21.96 |

The size column counts a complete standalone Python predictor for NumPy and the weight file alone for TableFormer. Neither includes its runtime. Singleton neural timings use released-model calls. In the eight-core throughput column, NumPy uses eight warm one-core processes and the neural models use experimental B8 tensors with completed items removed. H100 B16 uses the fixed-size tensor adapter with per-item stopping. These throughput modes differ in scheduling and response latency. The matched B16 token outputs agreed with the stock singleton path on this workload. V2 had one token-sequence difference in an experimental H100 B8 run. Boxes may vary even when topology agrees.

## What was held out?

We used the earlier results to design the new programs. We reserved **fresh** Docling validation, SynthTabNet test and PubTabNet validation images before selecting the follow-up programs. We fixed both programs before scoring the new samples. Development used other images, including a new split of PubTabNet training papers. Comparing the two generations measures the entire change in data and algorithms. This repository provides the four inference programs and illustrative drawings. Benchmark images, the training pipeline and the full evaluation harness are outside this distribution.

We screened for overlap by document, identifier, image bytes, pixels and substantial normalized text where available. A fixed 0.99 cosine threshold on upright 40 × 40 thumbnails, with and without margins, excluded seven Docling images. The 2,714 primary crops represent 1,184, 731 and 768 groups respectively. Shared templates and unknown training membership of third-party checkpoints remain possible.

All methods received the same grayscale inputs, replicated into three channels for TableFormer. No ground-truth angle, cell boxes, PDF text or OCR were provided. The scan comparison uses 202 historical tables from 150 pages and 141 modern tables from 97 pages. We excluded four overlapping modern annotations. We interpreted implicit blanks as unit cells, affecting 113 modern tables. On the other 28, HL 16 KB got 12 complete grids right and Accurate got 20. These are sampled local measurements.

**Image quality matters.** On the same Docling sample with tilt, noise, blur and JPEG compression added together, HL 1 KB recovered 3.13% of complete grids and HL 16 KB 30.86%. The stress test reuses the clean documents. Assess a fresh sample from the intended setting before relying on the predictions.
