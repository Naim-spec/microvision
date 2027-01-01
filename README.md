# microvision

[![CI](https://github.com/Naim-spec/microvision/actions/workflows/ci.yml/badge.svg)](https://github.com/Naim-spec/microvision/actions/workflows/ci.yml)

Counting and outlining cell nuclei in fluorescence microscopy, on the BBBC039
benchmark — and measuring honestly what a convolutional network buys over
plain thresholding, which turns out to be less and also more than expected.

![Segmentation on a test field](docs/figures/segmentation.png)

## The question

Segmenting nuclei is the first step of almost every image-based screen: the
count and the per-nucleus measurements that come out of it are the data. The
task is usually presented as solved by deep learning. Working out whether that
is true for a given assay means answering three questions, and this project
answers each one with a number.

1. Does the usual metric even see the difference between two methods?
2. Where exactly does a learned model beat a classical pipeline, and where does
   it lose?
3. How many images does somebody have to annotate by hand before it is worth it?

## Results

All numbers below come from the benchmark's own held-out **test** split:
50 fields of view, **5,720 annotated nuclei**, never used for training or for
choosing any threshold.

| | Otsu + watershed | U-Net | empty mask |
|---|---:|---:|---:|
| pixel accuracy | 0.9822 | 0.9823 | 0.8101 |
| mean object F1 | **0.8104** | 0.8092 | 0.0000 |
| F1 @ IoU 0.5 | 0.8981 | **0.9107** | 0.0000 |
| F1 @ IoU 0.7 | 0.8502 | **0.8686** | 0.0000 |
| F1 @ IoU 0.9 | **0.6294** | 0.5507 | 0.0000 |
| precision @ 0.5 | **0.9358** | 0.9145 | 0.0000 |
| recall @ 0.5 | 0.8633 | **0.9070** | 0.0000 |
| mean count error per field | −8.86 | **−0.94** | −114.40 |

### 1. Pixel accuracy cannot tell these methods apart

The two methods score 0.9822 and 0.9823. The metric separates them by one part
in ten thousand, while their count errors differ by a factor of nine. Predicting
an entirely empty image already scores 0.81, because background covers about
87% of every field.

![Pixel accuracy against count error](docs/figures/metric_contrast.png)

This is not a subtlety. A pipeline reported at "98% accuracy" can be losing one
nucleus in twelve, and a reader has no way to tell from that number.

### 2. The network wins on finding nuclei and loses on drawing them

The mean F1 is a tie — 0.810 against 0.809 — and the tie hides two opposite
profiles.

![F1 against IoU threshold](docs/figures/thresholds.png)

The curves cross. While the question is *is there a nucleus here*, the network
is ahead: recall 0.907 against 0.863, because the watershed merges touching
nuclei that the network separates. Once the question becomes *is this exactly
its outline*, the classical pipeline is ahead: 0.629 against 0.551 at IoU 0.9,
because an Otsu threshold follows the true intensity edge, while the network is
trained to leave a boundary band between neighbours and only approximately
recovers it afterwards.

The practical consequence is in the last row of the table. The classical
pipeline **under-counts by 8.9 nuclei per field**, every field, in the same
direction — exactly the merges it cannot undo. The network is nearly unbiased
at −0.9. For a screen whose readout is a count, that bias is the whole story; a
study measuring nuclear morphology on well-separated cells should prefer the
cheaper classical pipeline.

### 3. Five annotated images already get you most of the way

Each point below is an independent run on the same fixed 300-step schedule,
with only the number of annotated training images changing.

![Annotation budget](docs/figures/annotation_budget.png)

| annotated images | mean F1 | F1 @ 0.5 | count error |
|---:|---:|---:|---:|
| 5 | 0.784 | 0.888 | 10.62 |
| 15 | 0.715 | 0.837 | 14.24 |
| 50 | 0.671 | 0.850 | 10.42 |
| 100 | 0.781 | 0.918 | **4.98** |

**The mean F1 column is not monotone, and that is the finding.** The scatter
between budgets (±0.11) is larger than any trend in it, so at this run length a
single seed per budget measures mostly noise. Reading "15 images is worse than
5" off this table would be wrong.

What does separate is detection and counting: going from 5 to 100 annotated
images lifts F1 @ 0.5 from 0.888 to 0.918 and **halves the count error**, from
10.6 to 5.0 nuclei per field. So the honest answer to "how much annotation do I
need" is: a handful of images gets a working segmenter, and the rest of the
annotation budget buys accuracy in the count rather than in the outlines.

Note also that the fixed step budget confounds this comparison — with 300 steps
held constant, a run with 100 images sees each of them twenty times less often
than a run with 5. A cleaner design holds passes over the data constant, or
trains every budget to convergence, and averages several seeds. That is the
first thing to fix.

## How it works

The network predicts **three classes**, not two: background, nucleus interior,
and the band where two nuclei touch. A binary foreground mask cannot be undone
into separate objects once two nuclei have merged into a blob; giving the model
a class for the join makes the separation learnable. At inference the interiors
become watershed seeds and are grown back over interior-plus-boundary, so the
nuclei recover their true extent.

```
image ──► U-Net (4.4 M parameters) ──► 3 class maps ──► seeds ──► watershed ──► labels
```

Training: 192×192 random crops, flips and quarter-turn rotations, inverse
frequency class weights (boundary pixels are about one in a thousand, and
unweighted cross-entropy simply never predicts them), Adam with a cosine
schedule, 900 steps on two CPU cores.

![Training history](docs/figures/training.png)

The three post-processing thresholds were swept on the **validation** split and
never on test. The sweep is not cosmetic: across the grid the same network
moves from 0.70 to 0.79 mean F1, so a model reported with arbitrary thresholds
is reported below its ability.

## Evaluation

Object-level, not pixel-level. Predicted and annotated nuclei are matched
one-to-one by solving an assignment problem on their intersection-over-union
table, and a match counts when the overlap clears a threshold. One-to-one
matching matters: letting each prediction take its best overlap independently
would allow one annotated nucleus to absorb several fragments, which flatters a
model that over-splits. Scores are pooled over objects across the split rather
than averaged per image, so a field with 3 nuclei does not weigh as much as one
with 200.

Everything is scored through the full inference path — thresholds and watershed
included — because a model chosen on its loss can easily be the worse one once
those steps run.

## Usage

```bash
pip install -e ".[dev]"
# then fetch the benchmark, see data/README.md

microvision baseline --split test            # score Otsu + watershed
microvision train --steps 900                # train the network, resumable
microvision evaluate --split test            # score the trained network

python scripts/compare.py test               # both methods side by side
python scripts/tune.py                       # sweep post-processing on validation
python scripts/run.py budget-15              # one point of the annotation curve
```

Training is resumable: `scripts/run.py <job> --budget 300` performs 300 steps
and checkpoints, so a full schedule can be spread over several sittings. That
is how these results were produced, on two cores and no GPU.

## Layout

```
src/microvision/
  data.py            loading, graph-colouring decode, three-class targets
  classical.py       Otsu + distance transform + watershed baseline
  unet.py            the network and its class weighting
  train.py           resumable training, full-field inference
  postprocess.py     class maps to labelled nuclei
  metrics.py         object-level matching and pooled scores
  plots.py           the figures in this README
  cli.py
scripts/             run.py, tune.py, compare.py
tests/               27 tests on synthetic fields, no download needed
```

The test suite builds its own images, so `pytest` passes on a fresh clone with
no data. The tests assert the project's claims rather than its implementation:
that an empty prediction keeps a high pixel accuracy, that merging two nuclei
costs a third of the object F1 while leaving pixel accuracy at 1.0, and that
over-splitting is charged as a false positive.

## What I would do next

- Average several seeds per annotation budget, and hold passes over the data
  constant instead of optimiser steps.
- Narrow the boundary band from 2 pixels to 1 and re-measure F1 at IoU 0.9;
  the band is the most likely cause of the network's weaker outlines.
- Try the classical pipeline's outlines as a refinement of the network's
  detections, which on these numbers should beat either method alone.

## Data and credit

BBBC039 comes from the Broad Bioimage Benchmark Collection (Ljosa, Sokolnicki
and Carpenter, *Nature Methods* 9(7):637, 2012). It is not redistributed here;
`data/README.md` has the download. The benchmark's own train/validation/test
partition is used unchanged.

MIT licensed.
