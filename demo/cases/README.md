# Eight selected tables, ten predictions each

The crop shows what the models saw. The grids use equal row and column spacing to show logical structure. Green rectangles match the annotation. Filled orange rectangles are extra or misplaced merges. When the dimensions agree, an orange line marks an unnecessary divider through a missed merge that was split into ordinary cells.

We chose these examples **after scoring** to show where a small program gets close, including a case where the larger one loses. Use the [complete comparison](../../docs/metrics.md) to estimate accuracy.

[![Both compact methods find 16 rows and 15 columns. The larger one recovers 15 merges. The smaller one misses a single vertical merge in the first column.](s440/comparison.png)](s440/all.png)

## Six held-out SynthTabNet examples

| Table | What to look for | More detail |
| --- | --- | --- |
| [Fifteen merges](s440/comparison.png) | Both programs recover a 2 × 10 rectangle. HL 16 KB recovers all 15 merges. HL 1 KB misses the first-column span over rows 12 and 13, for 99.58% GriTS-Top. | [All ten](s440/all.png) · [Input](s440/input.png) · [Data](s440/predictions.json) |
| [One 6 × 5 block](s686/comparison.png) | The large block survives in both programs. A two-row label in the fifth column accounts for the only difference. | [All ten](s686/all.png) · [Input](s686/input.png) · [Data](s686/predictions.json) |
| [One 5 × 3 block](s599/comparison.png) | A dense 15 × 14 layout has 14 merges. HL 1 KB finds 13 and HL 16 KB recovers all of them. | [All ten](s599/all.png) · [Input](s599/input.png) · [Data](s599/predictions.json) |
| [No vertical rules](s464/comparison.png) | A two-column heading is the only merge. HL 16 KB and TableFormer Accurate recover it. HL 1 KB gets both counts but splits that heading. | [All ten](s464/all.png) · [Input](s464/input.png) · [Data](s464/predictions.json) |
| [Five rows](s521/comparison.png) | HL 1 KB finds the 2 × 2 cell and misses one vertical merge. HL 16 KB recovers both. | [All ten](s521/all.png) · [Input](s521/input.png) · [Data](s521/predictions.json) |
| [Twelve merges in 996 bytes](s551/comparison.png) | Both compact programs recover all 100 cells, including a five-row label and two consecutive four-column spans. | [All ten](s551/all.png) · [Input](s551/input.png) · [Data](s551/predictions.json) |

The index on each graphic is the one-based position in our screened test sample. Inputs are grayscale adaptations from [IBM SynthTabNet](https://github.com/IBM/SynthTabNet) via the [IBM Research Deep Search team's OTSL conversion](https://huggingface.co/datasets/docling-project/SynthTabNet_OTSL/tree/3c8eeb05a11261fa6ed2864aa079ac62e6cd8333). The [Community Data License Agreement – Permissive, Version 1.0](https://github.com/IBM/SynthTabNet/blob/main/LICENSE.md) applies to the source data. The diagrams show logical annotations without text or roles, together with the predictions. Attribution and source information are also embedded in the comparison PNGs. When a platform removes metadata, keep this credit with the figures.

> Grayscale example adapted from IBM SynthTabNet via IBM Research Deep Search, CDLA-Permissive-1.0. https://github.com/IBM/SynthTabNet

## Two original illustrations

These drawings are outside the benchmark. The scan uses a small rotation, Gaussian blur, additive noise and JPEG compression. The other example uses JPEG compression alone. Every predictor saw the same final image.

| Table | What to look for | More detail |
| --- | --- | --- |
| [Tilted scan](scan-15/comparison.png) | HL 16 KB and English mobile SLANet recover both column groups and both vertical spans. HL 1 KB joins the adjacent labels in the first column. | [All ten](scan-15/all.png) · [Input](scan-15/input.png) · [Data](scan-15/predictions.json) |
| [A win for 996 bytes](regions-jpeg/comparison.png) | The smaller program and TableFormer Accurate recover all eight merges. HL 16 KB gets the shape and recovers four. | [All ten](regions-jpeg/all.png) · [Input](regions-jpeg/input.png) · [Data](regions-jpeg/predictions.json) |

The [illustration results](illustrations.csv) include all 44 distinct images tried, including variants of the same drawings. One clean drawing appeared twice and is counted once. A one means exact, a zero means any error. The columns use the same adapters as the [benchmark](../../docs/comparison.md). These examples illustrate behavior and do not represent a random table population.

## Check an example

From the repository root, run

```bash
uv run --extra images table-extract-hl demo/cases/s440/input.png --model hl16k --overlay labels.svg
uv run --extra demo python -m demo.cases
```

The second command checks each grayscale digest, reruns both compact predictors and validates the ten saved partitions and span counts before drawing the charts. It uses [the animation fonts](../README.md). In each JSON file, a structure contains the dimensions and a list of zero-based rectangles in row, column, height, width order. A null prediction is an invalid grid. TEDS-S and GriTS-Top are stored on a zero-to-one scale.
