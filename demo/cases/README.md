# Six tables, ten predictions each

The diagrams show logical rows, columns and merged rectangles. Equal spacing makes two grids comparable even when one method returns HTML and another returns boxes. The crop shows what the models saw. Green rectangles match the annotation exactly. Orange rectangles are extra spans, including ones with a wrong size or starting cell. A missing merge leaves ordinary grid lines where a single cell should be.

The cases were **chosen after scoring** to show disagreements. For accuracy estimates, use the [full comparison](../../docs/metrics.md).

## Selected from the held-out SynthTabNet test sample

| Table | What to look for | More detail |
| --- | --- | --- |
| [Four rows by three columns](s76/comparison.png) | One large cell in the lower right. HL 16 KB and SLANet Plus recover it. TableFormer Accurate produces four horizontal spans there. HL 1 KB predicts 24 rows instead of seven. | [All ten](s76/all.png) · [Input](s76/input.png) · [Data](s76/predictions.json) |
| [Twelve merges in 996 bytes](s551/comparison.png) | Both compact programs recover all 100 cells. The layout includes a five-row label, a 2 × 2 block and two consecutive four-column spans. | [All ten](s551/all.png) · [Input](s551/input.png) · [Data](s551/predictions.json) |
| [99% similarity, one merge missing](s197/comparison.png) | HL 16 KB splits the first grouped heading. Its GriTS-Top rounds to 99%. TableFormer Fast and Accurate and English mobile SLANet recover both headings. | [All ten](s197/all.png) · [Input](s197/input.png) · [Data](s197/predictions.json) |

[![Comparison of a 7 by 7 table with a merged block in the lower right](s76/comparison.png)](s76/all.png)

The index on the image is the one-based position in our screened test sample. Each input is an adapted grayscale image from [IBM SynthTabNet](https://github.com/IBM/SynthTabNet) via the [IBM Research Deep Search team's OTSL conversion](https://huggingface.co/datasets/docling-project/SynthTabNet_OTSL/tree/3c8eeb05a11261fa6ed2864aa079ac62e6cd8333). The source data are provided under the [Community Data License Agreement – Permissive, Version 1.0](https://github.com/IBM/SynthTabNet/blob/main/LICENSE.md). The diagrams show the corresponding logical annotations, which discard text and cell roles, together with the predictions. Each graphic retains the attribution.

## Selected from the simulated scans

These drawings are separate from the benchmark. Each scan uses a small rotation, Gaussian blur, additive noise and JPEG compression. The same final grayscale image went to every predictor. The diagrams use the original drawing's logical layout.

| Table | What to look for | More detail |
| --- | --- | --- |
| [A single horizontal rule](sites-scan/comparison.png) | Three labels in the first column each cover two rows. HL 16 KB and both SLANet variants get all three. TableFormer Accurate gets the dimensions and misses all three spans. | [All ten](sites-scan/all.png) · [Input](sites-scan/input.png) · [Data](sites-scan/predictions.json) |
| [Two square merges](scan-07/comparison.png) | Two 2 × 2 cells sit next to a seven-column heading in a tilted, shaded table. HL 16 KB and English mobile SLANet recover the whole layout. | [All ten](scan-07/all.png) · [Input](scan-07/input.png) · [Data](scan-07/predictions.json) |
| [No rules](scan-14/comparison.png) | HL 16 KB loses a row and HL 1 KB sees only six of 15. TableFormer Accurate is the only one of the ten to recover the whole grid. | [All ten](scan-14/all.png) · [Input](scan-14/input.png) · [Data](scan-14/predictions.json) |

The [illustration results](illustrations.csv) include all 44 distinct images tried, including variants of the same drawings. One clean drawing appeared twice and is counted once. A one means exact, a zero means any error. The ten columns use the same adapters as the [benchmark](../../docs/comparison.md). These examples are useful for diagnosis and do not represent a random table population.

## Check an example

From the repository root, run

```bash
uv run --extra images table-extract-hl demo/cases/sites-scan/input.png --model hl16k --overlay labels.svg
uv run --extra demo python -m demo.cases
```

The second command checks each grayscale digest, reruns both compact predictors and validates the ten saved partitions and span counts before drawing the charts. It uses [the animation fonts](../README.md). In each JSON file, a structure contains the dimensions and a list of zero-based rectangles in row, column, height, width order. A null prediction is an invalid grid. TEDS-S and GriTS-Top are stored on a zero-to-one scale.
