# sleep-fertility-nhanes

Code and results of the article *Short Sleep and the Severity of Fertility Difficulty in U.S. Women: A Pre-Registered Survey-Weighted Ordinal Analysis with an End-to-End Explainable Machine Learning Pipeline*.

The repository holds the survey-weighted analyses and the nested cross-validation pipeline of the three studies in the paper.

## Contents

| Path | Content |
|---|---|
| `src/sleepinfert/` | NHANES download, cohort, features, models, survey statistics and the three studies (`run.py`, `round2.py`, `round3.py`) |
| `configs/main.yaml` | experiment plan |
| `docs/` | analysis plans of Studies 2 and 3 and the result trace |
| `scripts/` | figures and tables; `synth_*.py` make synthetic data for smoke tests only |
| `results/` | aggregated outputs; no participant-level rows |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- NHANES public-use files, CDC National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/), downloaded by the code

## Use

```
export PYTHONPATH=src
python -m sleepinfert.nhanes --raw data/raw --out data
for s in describe main temporal sensitivity final; do python -m sleepinfert.run --stage $s --data data --out out; done
for s in data assoc cv h4; do python -m sleepinfert.round2 --stage $s --out out; done
python -m sleepinfert.round3 --help
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25410991. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
