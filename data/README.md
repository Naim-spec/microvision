# Getting the data

This repository does not redistribute the benchmark. It is a few hundred
megabytes and it already has a permanent home, so the code reads it from
`data/raw/` and the download is one command.

## BBBC039: nuclei of U2OS cells

200 fields of view from a high-throughput chemical screen, imaged with a
Hoechst stain, with roughly 23,000 nuclei annotated by hand. The collection
ships with its own training / validation / test partition, which this project
uses unchanged so the numbers stay comparable with published work.

```bash
mkdir -p data/raw && cd data/raw
for part in images masks metadata; do
  curl -LO "https://data.broadinstitute.org/bbbc/BBBC039/$part.zip"
  unzip -q "$part.zip"
done
rm -rf __MACOSX
```

You should end up with `data/raw/images/` (200 TIFFs), `data/raw/masks/`
(200 PNGs) and `data/raw/metadata/` holding the three partition files.

## How the annotations are stored

The masks are **not** label images. The red channel of each PNG holds a graph
colouring: background is 0, and every nucleus gets a small integer chosen so
that two touching nuclei never share a value. Reading that channel directly
would merge every touching pair that happens to share a colour, which is
precisely the error the rest of this project is trying to measure.
`microvision.data.decode_mask` takes the connected components of each colour
separately and renumbers them.

## Licence and credit

BBBC039 comes from the Broad Bioimage Benchmark Collection. Please cite
Ljosa, Sokolnicki and Carpenter, *Annotated high-throughput microscopy image
sets for validation*, Nature Methods 9(7):637 (2012), and see the collection's
page at <https://bbbc.broadinstitute.org/BBBC039> for its own terms.
