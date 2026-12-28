# How does a small program compare with small neural models?

[Scores by dataset](metrics.md) · [Numerical table](comparison.csv) · [Comparison image](../demo/benchmark.png)

**The answer depends on the tables.** HL 16 KB recovered the most complete grids in this Docling sample. English mobile SLANet recovered 606 of 768 scientific layouts, nearly twice HL 16 KB's 314. On modern document scans TableFormer Accurate led by a wide margin. All numbers below are local measurements on sampled table crops.

## Full layout, including every merge

A success requires both dimensions and every merged rectangle in the correct position. One wrong span makes the entire grid wrong. Columns give percentages. The first three samples are Docling validation (1,215), SynthTabNet test (731) and PubTabNet validation (768). The mean weights those sources equally. The two transfer samples are 202 historical and 141 modern table crops from [ICDAR 2019 cTDaR](https://github.com/cndplab-founder/ICDAR2019_cTDaR). This crop-only test uses a different task and metric from the competition.

| Predictor | Docling | SynthTabNet | PubTabNet | Mean of three | Historic | Modern |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 53.66 | 25.72 | 40.89 | 40.09 | 4.95 | 23.40 |
| HL 1 KB | 33.50 | 15.60 | 36.07 | 28.39 | 0.00 | 19.86 |
| SLANet Plus · ONNX | 31.28 | 6.29 | 73.83 | 37.13 | 8.91 | 34.04 |
| SLANet English mobile | 40.33 | 6.29 | 78.91 | 41.84 | 7.43 | 40.43 |
| SLANet | 33.74 | 5.75 | 72.01 | 37.17 | 8.91 | 31.21 |
| SLANet Plus · Paddle | 31.28 | 6.29 | 73.83 | 37.13 | 8.91 | 34.04 |
| TinyLens Small | 28.89 | 1.09 | 38.28 | 22.75 | 0.50 | 20.57 |
| TinyLens Base | 38.35 | 0.55 | 44.01 | 27.64 | 1.98 | 24.82 |
| TATR v1.1-all | 44.69 | 0.14 | 48.05 | 30.96 | 8.42 | 40.43 |
| TableFormer Fast | 43.87 | 6.29 | 57.94 | 36.03 | 8.42 | 58.16 |
| TableFormer Accurate | 49.14 | 7.39 | 61.20 | 39.24 | 10.40 | 60.28 |
| TableFormer V2 preview | 30.21 | 1.37 | 32.29 | 21.29 | 9.41 | 35.46 |

**Protocol.** These are the exact same screened inputs as our previous TableFormer comparison. They were reserved before the compact programs were selected. We added the new neural comparisons after inspecting that earlier study. We fixed the additional model choices, decoding and measurements before scoring the new models. No checkpoint was fine-tuned. The compact programs used other training and development images, including PubTabNet training papers. Some models share data sources. A document may have occurred in third-party training data. A held-out crop for our programs does not establish a zero-shot test for every external model.

Every method starts from the same grayscale crop. Docling contains 399 sideways inputs. Neural methods in the table receive the first 15,898-byte predictor's estimated quarter turn on Docling only. The other four sources use unchanged crops. No model sees the true angle, dataset name, text, PDF tokens or answer boxes. The compact programs choose their own rotation.

**Uncertainty.** With 3,000 paired document-group resamples, HL 16 KB's three-source mean minus the English mobile model's was −1.75 percentage points, with a 95% interval from −3.70 to +0.25. Its difference against SLANet Plus ONNX was +2.96 points [1.02, 4.85]. Against TableFormer Accurate it was +0.85 [−1.15, 2.82]. The first and last comparisons are inconclusive. These intervals describe sampling within the observed source mixture. They do not address changes in publisher, renderer or labeling practice.

## Which borders are visible?

After the original evaluation we classified Docling inputs by a simple fixed image test. We asked whether long straight brightness changes cover at least 30% of an internal scanline on each axis. We ignored the outer 4% of each margin and required individual runs of at least 12 pixels or 3% of the line, whichever is longer. Shading can trigger the test and tilt can hide a border. These are approximate visual categories.

| Predictor | Neither · 127 | One axis · 632 | Both axes · 456 | Merge F1 on zero or one axis |
| --- | ---: | ---: | ---: | ---: |
| HL 16 KB | 45.67 | 45.57 | 67.11 | 49.54 |
| HL 1 KB | 16.54 | 24.21 | 51.10 | 10.13 |
| SLANet Plus · ONNX | 22.83 | 31.96 | 32.68 | 30.38 |
| SLANet English mobile | 24.41 | 38.61 | 47.15 | 37.84 |
| TinyLens Small | 15.75 | 26.90 | 35.31 | 29.82 |
| TinyLens Base | 17.32 | 35.44 | 48.25 | 44.44 |
| TATR v1.1-all | 37.80 | 44.46 | 46.93 | 49.76 |
| TableFormer Accurate | 37.80 | 46.52 | 55.92 | 39.19 |

The 996-byte program gets most of its merge evidence from missing segments of otherwise visible rules. When neither axis had sustained lines it recovered 21 of 127 complete grids and had zero merge F1. HL 16 KB recovered 58. With zero or one axis, HL 16 KB and TableFormer Accurate recovered 346 and 342 of the same 759 grids. Their four-table difference is too small to support a claim about general superiority.

## How close were the near misses?

This table gives Docling results with partial credit. Only the raw exact column removes the quarter-turn helper. For the two compact programs both columns describe the same run. **Shape** requires both counts. **GriTS-Top** compares aligned topology. **TEDS** scores the tree similarity of canonical empty tables carrying span attributes. **Merge F1** pools exact anchored span matches. Invalid is the number of unscorable grids among 1,215, kept in the denominator.

| Predictor | Raw exact | Assisted exact | Shape | GriTS-Top | TEDS | Merge F1 | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 53.66 | 53.66 | 70.86 | 93.67 | 92.02 | 59.94 | 0 |
| HL 1 KB | 33.50 | 33.50 | 51.60 | 85.01 | 81.08 | 42.13 | 0 |
| SLANet Plus · ONNX | 20.66 | 31.28 | 50.86 | 83.99 | 82.19 | 30.41 | 73 |
| SLANet English mobile | 26.58 | 40.33 | 62.14 | 85.83 | 84.14 | 39.17 | 87 |
| SLANet | 21.98 | 33.74 | 50.86 | 81.65 | 79.80 | 30.54 | 91 |
| SLANet Plus · Paddle | 20.66 | 31.28 | 50.86 | 83.99 | 82.19 | 30.41 | 73 |
| TinyLens Small | 17.86 | 28.89 | 45.02 | 88.42 | 85.57 | 31.84 | 15 |
| TinyLens Base | 24.94 | 38.35 | 57.70 | 90.65 | 88.46 | 51.55 | 6 |
| TATR v1.1-all | 29.30 | 44.69 | 61.65 | 94.04 | 92.03 | 48.03 | 0 |
| TableFormer Fast | 28.48 | 43.87 | 69.88 | 93.84 | 92.31 | 48.70 | 1 |
| TableFormer Accurate | 33.74 | 49.14 | 77.78 | 93.41 | 91.88 | 51.83 | 0 |
| TableFormer V2 preview | 20.41 | 30.21 | 43.37 | 90.08 | 87.76 | 21.96 | 0 |

TATR had higher average topology similarity on Docling than HL 16 KB, even with fewer perfect tables. TableFormer Accurate got the dimensions right more often. A downstream system that can tolerate a single misplaced merge might choose differently.

## One CPU core and eight CPU cores

We used 64 earlier in-memory grayscale crops, 32 Docling and 32 SynthTabNet, on Intel Xeon Platinum 8468 CPUs. Timings include preprocessing, inference and conversion to a logical partition. They exclude loading, image decoding, OCR, file access and the optional external quarter-turn helper. That helper alone had a 10.04 ms median when stopped at its orientation decision. All systems use original inputs for this timing test. Throughput counts attempted tables, including failures. For example, three SLANet Plus and twelve English mobile inputs did not decode into valid partitions on this workload.

| Predictor | File bytes | 1 core p50 ms | 1 core p95 ms | 8 threads p50 ms | 8 workers, tables/s | 8 threads B8, tables/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HL 16 KB | 15,904 | 51.64 | 150.37 | — | 107.68 | — |
| HL 1 KB | 996 | 2.54 | 9.90 | — | 1,769.18 | — |
| SLANet Plus · ONNX | 7,758,305 | 85.27 | 137.70 | 35.96 | 81.44 | 32.90 |
| SLANet English mobile | 7,704,409 | 238.30 | 242.80 | 125.39 | 32.44 | 20.86 |
| SLANet | 7,666,515 | 328.00 | 862.34 | 289.29 | 18.11 | 2.97 |
| SLANet Plus · Paddle | 7,666,515 | 353.52 | 632.31 | 303.22 | 19.01 | 3.26 |
| TinyLens Small | 18,285,002 | 378.90 | 392.16 | 70.77 | 26.62 | — |
| TinyLens Base | 45,651,766 | 889.72 | 968.93 | 130.69 | 11.99 | — |
| TATR v1.1-all | 115,437,156 | 789.33 | 1,319.43 | 142.87 | 9.22 | 2.39 |

**File sizes.** For NumPy we count the entire standalone Python file. For ONNX we count the graph and weights in that file. For Paddle we count the parameter file, with an additional 315,660-byte graph for each variant. For TATR we count the safetensors file. Library installations, vocabularies outside the model file, wrappers and runtime memory are separate. The 7,758,305-byte ONNX export of SLANet Plus occupies about 488 times the bytes of the 15,904-byte predictor.

**Parallel calls and tensor batches.** Eight workers means eight warm single-core processes handling one input at a time. B8 means a single model with eight CPU threads processing a tensor batch of eight. The published TinyLens ONNX graphs require a batch of one. The PyTorch releases processed B8 at 5.60 and 2.95 tables/s on eight cores. TATR's padded B8 batches changed 34 of 128 grid results compared with single-image inference. Accuracy always uses singleton predictions. All eight-worker runs reproduced their single-core grids, including equal failures.

**Same-core check.** In a second run, we alternated the order of four methods on every crop over four passes on one pinned physical core. Each of the 1,024 returned grids or failures matched the main run. The table gives throughput over total prediction time. The 95% intervals resample the 64 inputs in pairs across methods, keeping all four repeats together.

| Method | Median | p95 | Tables/s | HL 16 KB throughput divided by this method's |
|---|---:|---:|---:|---:|
| HL 1 KB | 3.20 ms | 11.01 ms | 237.08 | 0.069× [0.064, 0.076] |
| HL 16 KB | 51.36 ms | 139.74 ms | 16.43 | 1.00× |
| SLANet Plus ONNX | 76.73 ms | 143.85 ms | 11.42 | 1.44× [1.21, 1.74] |
| SLANet English mobile | 238.23 ms | 242.37 ms | 4.19 | 3.92× [3.33, 4.64] |

With eight threads working on **one image**, SLANet Plus ONNX was faster than one-core HL 16 KB in the main run. The throughput ratios in this table apply to one core on this particular workload.

## Accelerator check

We also measured the detector checkpoints in PyTorch on one NVIDIA H100 80 GB. Each batch included transfer, execution, synchronization and decoding. The last column counts logical partition differences relative to single-image inference on the same device, including both repetitions.

| Model | Singleton p50 | B1 tables/s | B4 tables/s | B8 tables/s | B16 tables/s | B16 changed out of 128 |
|---|---:|---:|---:|---:|---:|---:|
| TinyLens Small | 22.71 ms | 43.80 | 81.89 | 97.36 | 102.24 | 0 |
| TinyLens Base | 24.65 ms | 40.19 | 76.74 | 87.00 | 91.14 | 2 |
| TATR v1.1-all | 25.33 ms | 36.41 | 51.89 | 59.35 | 61.68 | 34 |

Padding and numerical differences can affect the detector outputs. In particular, TATR's mixed-size tensor batch should not be treated as interchangeable with its singleton calls. These GPU numbers apply only to these PyTorch implementations.

## What each model actually predicts

* [TinyLens Small](https://huggingface.co/tinylens/table-structure-detector-small/tree/ff738c2b8b7b129508b8bb902bdc214b7f683595) and [Base](https://huggingface.co/tinylens/table-structure-detector-base/tree/82e41789191c92ec9c707966929a8a12460f87c6) are December 2026 releases with D-FINE detectors. They output labeled boxes. The model cards report detection AP, which cannot be read as perfect-grid accuracy. We used their 960 × 960 RGB recipe, the FP32 ONNX files, a threshold of 0.5 and per-class suppression above IoU 0.5. One query may carry several labels.
* [Microsoft Table Transformer v1.1-all](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all/tree/7587a7ef111d9dcbf8ac695f1376ab7014340a0c) is a DETR-based detector. We used the [upstream 1,000-pixel transform](https://github.com/microsoft/table-transformer/blob/16d124f616109746b7785f03085100f1f6247575/src/inference.py), winning class per query, threshold 0.5 and the same common box decoder. Its authors discuss the [effects of annotation differences](https://arxiv.org/abs/2303.00716).
* **Our box decoder** orders row and column boxes by center. It gives a proposed span the consecutive bands covered by at least half of each band's extent. It accepts nonoverlapping rectangles in confidence order, including projected row headers. An independent replay through [Microsoft's geometry code](https://github.com/microsoft/table-transformer/blob/16d124f616109746b7785f03085100f1f6247575/src/postprocess.py) on the already thresholded boxes changed TATR's Docling exact rate from 44.69% to 46.75% and PubTabNet from 48.05% to 48.83%. This tests the adapter. It is not an official benchmark result.
* [SLANet](https://huggingface.co/PaddlePaddle/SLANet) and [SLANet Plus](https://huggingface.co/PaddlePaddle/SLANet_plus) emit HTML structure tokens and location arrays. We use a 488-pixel long side, aspect-preserving linear resize, normalization and padding, then greedy tokens up to the end marker. We allow implicit blanks in ragged tails and reject unparsable layouts or conflicting spans. The [RapidTable exports](https://github.com/RapidAI/RapidTable) run through ONNX Runtime. The Paddle 3.3.1 CPU run used its native backend with oneDNN disabled after an operator error. The Plus token sequences matched between Paddle and ONNX on all 3,057 scored inputs. English mobile is a different checkpoint.
* [TableFormer](https://arxiv.org/abs/2203.01017) emits layout tokens and cell boxes. The Docling pipeline can attach text from a PDF or OCR separately. Our compact programs predict edges and rectangular spans. Neither text nor roles contribute to these measurements.

## Additional precision and resize checks

| Predictor | Docling | SynthTabNet | PubTabNet | Mean of three | Historic | Modern |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLens Small QDQ | 27.90 | 1.09 | 38.54 | 22.51 | 0.50 | 21.99 |
| TinyLens Base QDQ | 37.70 | 0.68 | 43.62 | 27.33 | 5.45 | 26.95 |
| TATR at 800 pixels | 42.72 | 0.14 | 48.05 | 30.30 | 8.42 | 43.97 |
| TinyLens Small PyTorch | 28.89 | 1.09 | 38.28 | 22.75 | 0.50 | 20.57 |
| TinyLens Base PyTorch | 38.35 | 0.55 | 44.01 | 27.64 | 1.98 | 24.82 |

QDQ denotes the authors' quantized ONNX export. These files store many weights as integers. Execution can still involve floating point. The 800-pixel control follows the long-side size in the Hugging Face configuration. The FP32 PyTorch and FP32 ONNX TinyLens runs agreed on 3,057 of 3,057 logical outcomes for Small and 3,056 for Base, counting matching invalid outcomes.

## Related 2026 work

[FastTab](https://arxiv.org/abs/2605.22422) uses a global grid and directional encoders followed by span prediction. Its [code](https://github.com/hamdilaziz/FastTab) includes training and checkpoint conversion. We did not find ready-to-run benchmark weights in the repository reviewed. [PIX-TAB](https://openaccess.thecvf.com/content/CVPR2026/papers/Zaytsev_PIX-TAB_Efficient_PIXel-Precise_TABle_Structure_Recognition_Approach_with_Speculative_Decoding_CVPR_2026_paper.pdf) uses position tokens and speculative decoding. [DELTA](https://arxiv.org/abs/2609.17458) separates physical and logical structure. [TableSeq](https://arxiv.org/abs/2604.16070) predicts content as well as structure and coordinates. These are literature references. We did not time or score these four systems.

The results are sampled comparisons. The [visual comparisons](https://github.com/Saidgurbuz/table-extract-hl/tree/main/demo/cases) include six attributed SynthTabNet examples and two original illustrations with simulated degradation. They were selected after scoring. A real comparison for a deployment should use the intended crop quality, annotation policy and hardware.
