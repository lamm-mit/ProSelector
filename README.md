# ProSelector

Code accompanying **Sequence Updating Improves Variant Selection with an Assay-Conditioned Protein Editor**, by Fiona Y. Wang and Markus J. Buehler.

The primary experiment tests whether updating sequence context improves an editor's selection from measured GB1 candidates. Dynamic scoring and frozen-parent scoring use the same checkpoint, paths and legal-action masks. Their mean difference is 0.419 log10 binding-to-display enrichment units across three training seeds at parent-to-candidate distance 50. Direct endpoint predictors selected higher observed means; the controlled update benefit is a within-editor finding.

## Install and check

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,features]'
python -m pytest -q
python scripts/check_gb1.py
python scripts/check_results.py
python examples/trpb_readout.py
```

The result checks run on CPU without downloading pretrained models. Model tests use a small random ESM architecture. Full GB1 retraining uses the pinned ESM-2 snapshot and the included 104,000 training edges.

## Essential experiments

| Experiment | Included materials | Instructions |
|---|---|---|
| GB1 sequence updating | Training runner, dynamic/frozen-parent/fixed-support scoring, categorical and direct endpoint controls, random-backbone controls, sparse ridge features, training edges and candidate pools | [GB1 reproduction](docs/gb1.md) |
| Primary and sensitivity analyses | Parent-level metrics and bootstrap replay; local, path-order and library-composition summaries; main-figure coordinates | [Results](results/gb1), [figure data](results/figures) |
| TrpB | Editor, losses, training and sampler, existing inference weights, group-level selections and attempt-budget results | [Reproduction](docs/reproduction.md) |
| Fluorescent protein | Thirteen-site editor, parity-ridge and evaluation kernels, frozen protocol, selected comparator identities and metrics | [Protocol](configs/fluorescent.json), [results](results/fluorescent) |
| Supporting studies | Existing evolutionary scorer, IGPS assay correction, IRED model and result summaries | [Reproduction](docs/reproduction.md) |

The export omits large embedding caches, optimizer states, per-attempt traces and internal run logs. It preserves the original experiments' numeric results; full retraining was not repeated for the export. Supporting experiments retain the input requirements documented in the reproduction guide. GB1 checkpoints are regenerated with the training command, not bundled.

## Data and citation

Essential code, experiment configurations and derived data are deposited in this repository. Original measurement files remain with the source studies; see [data and method credits](docs/data-sources.md) and [export provenance](results/export_provenance.json). Please cite the accompanying manuscript and the relevant original datasets. [CITATION.cff](CITATION.cff) provides the software author information.
