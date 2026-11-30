# ProSelector

ProSelector scores protein edits using family alignments and assay measurements. This repository accompanies *ProSelector: Protein Variant Selection with Homolog Profiles and Assay-Conditioned Edit Flows* by Fiona Y. Wang and Markus J. Buehler.

[Manuscript](paper/main.pdf) · [Supplement](paper/supplement.pdf) · [Manuscript source](paper/manuscript_sources.zip) · [Reproduction and provenance](docs/reproduction.md)

| Component | Implementation | What it does |
|---|---|---|
| Evolutionary scorer | [Supervised heads](src/proselector/evolution/models.py) | Scores substitutions, insertions and deletions on an aligned protein family. Includes the original compact and contextual checkpoints. |
| IGPS assay correction | [Fitting objectives](src/proselector/igps.py) | Learns a correction to homolog preferences on two orthologs and evaluates the third. Includes all three rotations, coefficients and selected variants. |
| TrpB functional editor | [Network](src/proselector/trpb/model.py), [objectives](src/proselector/trpb/objectives.py), [sampler](src/proselector/trpb/sampling.py) | Compares substitution rate matching with autoregressive edit/stop on a four-site landscape. Includes final inference weights for both arms and all three seeds. |
| Supporting assays | [GB1](src/proselector/gb1), [IRED](src/proselector/ired) | Model and loss implementations for the binding and enrichment studies, with their saved evaluation summaries. |

## Data availability

The designated repository for the analysis code, model checkpoints and derived results is [lamm-mit/ProSelector](https://github.com/lamm-mit/ProSelector). Original assay and simulation data are credited in the manuscript’s Data availability statement.

## Install and verify

From the repository root, with Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/check_results.py
python examples/trpb_readout.py
```

The replay uses saved selections and group records and runs on CPU. The TrpB example loads seed 43 and a cached ESM-2 representation of parent AEAA to score its 76 legal first substitutions. Its scores describe the model's preferences under a qualifying growth request.

## Main retrospective results

IGPS homolog ranking selected 22 growth-positive substitutions in 30 slots across three orthologs. The assay-corrected rate model selected 20 and frozen ESM-2 selected 19. On TrpB, EditFlow exceeded matched AR by 1.4–1.7 percentage points among selected double mutants across the three seeds. Across ten available slots, group-weighted yield was 5.03–5.16 for EditFlow and 5.53 for direct pairwise ranking.

Counts and precision use different denominators. The replay prints both for every TrpB seed. The experimental endpoints are archived growth measurements. See the supplement for data allocation, uncertainty and limitations.
