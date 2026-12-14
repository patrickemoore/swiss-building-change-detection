# Building Change Detection in Swiss Aerial Imagery

![Building Change Detection in Swiss Aerial Imagery showing detected new and demolished buildings at two flights](assets/hero.webp)

[![CI](https://github.com/patrickemoore/swiss-building-change-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/patrickemoore/swiss-building-change-detection/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)](#testing)
[![Licence](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Finds buildings that went up or came down between two SWISSIMAGE flights of the same place.
It is trained only on the differences between two releases of swisstopo's swissTLM3D building
footprints. No hand-drawn labels are needed.

Read the [report](report.pdf) or the [final presentation](presentation.pdf).

## Research question

Can differences between swissTLM3D releases train a model to detect new and demolished buildings between two
SWISSIMAGE flights, and how well does it work in held-out regions?

## Method

A Siamese U-Net learns building change from swissTLM3D release differences.

![Architecture](assets/architecture.svg)

| Stage | What it does |
|---|---|
| Data | SWISSIMAGE 10 cm tiles of 1 km, resampled to 0.5 m. Seven swissTLM3D releases, 2020-03 to 2026-02. GWR register points. LEVIR-CD for pretraining. |
| Pairs | Flights three years apart, each paired with the first release that fully shows it. 2018 and 2021 use releases 2020-03 and 2025-03. 2019 and 2022 use 2023-03 and 2025-03. |
| Labels | A footprint is new if the older release covers less than 20 % of it, demolished the other way round. Minimum area 30 m². Buildings under construction, roofs and doubtful source years are masked. |
| Tiles | 1,846 training tiles. Per pair 600 rich in change, up to 300 dense without change and 30 rural. |
| Folds | Three folds of 20 km blocks, with a 2 km buffer around the held-out tiles. |
| Model | Siamese U-Net with a ResNet34 encoder. Loss is cross entropy weighted 1, 10, 10 plus Dice. |
| Training | 20,000 steps on LEVIR-CD, then 6,000 steps per fold. Windows of 256 px, batch 8, AdamW at 3e-4 with a one cycle schedule. |
| Building filter | A building U-Net, 3,000 steps on 400 tiles. A new detection is kept if building probability is below 0.3 at the first flight and above 0.5 at the second. |
| Outlines | Detections of at least 30 m², snapped to right angles with edges of at least 2.5 m. |
| Evaluation | 40 held-out tiles per fold and pair. Pixel and object F1 against swissTLM3D, and against the same labels reconciled with the GWR. |

## Results

Out-of-fold scores against the swissTLM3D labels, mean over three folds and two flight pairs.

| | New | Demolished |
|---|---|---|
| Pixel F1 | 0.59 ± 0.05 | 0.42 ± 0.11 |
| Object F1 | 0.65 | 0.47 |
| Object F1 with the building filter | 0.74 | not used |

Outlines of confirmed changes reach a median IoU of 0.69 with their footprints. Of the 16 largest detections that
neither source confirmed, 10 were real changes, judged by eye. The verdicts are not published. The [report](report.pdf) has the figures and the full discussion.

## Limitations

- swissTLM3D lags the imagery and has errors, so some labels are wrong and the scores likely understate precision.
- Demolitions are rarer and harder, and their scores vary more between regions.
- The held-out tiles are the most changed ones, which flatters precision, so the net bias is unknown.
- Crop covers, greenhouses and roofs cause most false positives.
- Western Switzerland was neither trained nor scored, so results may not transfer there.

## Setup

Python 3.11 or newer. A CUDA GPU is strongly recommended: the reference run used a 6 GB laptop
RTX 4050 and took about four hours, most of it downloads and training.

```bash
conda env create -f environment.yml
conda activate changedet
```

Without conda:

```bash
uv venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -e ".[notebook]"
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Usage

1. Run [notebooks/analysis.py](notebooks/analysis.py) top to bottom in VS Code or Jupyter, or as
   a script. It downloads about 80 GB into `data/` and writes models and scores to `outputs/`.
   Everything is cached, so an interrupted run resumes.
2. Draw the report's figures into `report/fig/` and write every number the report quotes to
   `report/numbers.tex`:

   ```bash
   python scripts/make_figures.py
   ```

`CHANGEDET_DATA` and `CHANGEDET_OUTPUTS` move the data and output folders. Settings are in
[src/config.py](src/config.py).

## Development

| Path | Contents |
| --- | --- |
| `notebooks/analysis.py` | the whole pipeline as cells |
| `src/` | pipeline stages and their tests |
| `scripts/make_figures.py` | report figures and numbers |
| `report.pdf`, `presentation.pdf` | the report and talk |
| `assets/` | README images |

| Stage | Contents |
| --- | --- |
| `s1_sources` | listings, tiles, footprints, register |
| `s2_dataset` | labels, tile selection, sampling |
| `s3_training` | networks, losses, training, pretraining |
| `s4_inference` | prediction, outlines, scores, evaluation |
| `s5_viz` | training batch and loss plots |

Install the development tools and run the static checks:

```bash
uv pip install -e ".[dev,notebook]"
pre-commit install
ruff check && ruff format --check
mypy
vulture && deptry src scripts notebooks
```

CI runs all of these on every push. A final `checks` job passes only when every other job did.

## Testing

```bash
pytest --cov
```

The tests sit beside the code they test. They need no data and run on a CPU. CI runs them on
Linux, macOS and Windows. The coverage floor is `fail_under` in `pyproject.toml`. Tests fail
below it.

## Data and privacy

All data is public. SWISSIMAGE and swissTLM3D come from swisstopo, and the GWR extract from the
Federal Statistical Office. LEVIR-CD comes from its Hugging Face mirror. Imagery © swisstopo. Sources, dates and
licences are in [data/README.md](data/README.md).

Nothing needs an account, key or secret. Nothing is uploaded anywhere. The register is used only
as building points and dates, never as personal data.

## Disclaimer

This is an independent course project. It is not affiliated with or endorsed by swisstopo, the
Federal Statistical Office, the University of Zurich or the authors of LEVIR-CD.

It comes as is, with no warranty, as set out in the MIT licence. Use it at your own risk. You are
responsible for following the terms of the data it downloads. These are swisstopo's free geodata
terms with attribution, the GWR extract terms and the LEVIR-CD academic licence.

Its detections are model output with known errors. They are not official records of what was
built or demolished. Nothing here is legal, planning or professional advice. If you reuse any of
it for assessed work, the University of Zurich's academic rules apply. SWISSIMAGE, swissTLM3D and
other names belong to their owners and only describe the data.

## AI use

AI tools were used as an assistant for code, writing and review. Efforts have been taken to ensure the veracity of processes and results.

## Licence and citation

MIT, see [LICENSE](LICENSE). To cite this work, use [CITATION.cff](CITATION.cff). Patrick Moore, SDS320, University of Zurich, autumn 2026.
