# ProSelector

![ProSelector — protein selection through sequence updating. An abstract protein ribbon and successive amino-acid edits.](assets/proselector-banner.svg)

Code and data for **Composing Local Mutation Preferences for Protein Selection through Sequence Updating**, by Fiona Y. Wang and Markus J. Buehler.

The primary GB1 experiment asks whether updating the sequence supplied to a locally trained editor improves selection across extensive sequence changes. Dynamic and frozen-parent scoring share the checkpoint, candidate paths and action masks. The mean updating gain at 50 substitutions is 0.419 log10 binding-to-display enrichment units. Direct neural endpoint predictors select higher enrichment on average. Updating is a within-editor result, not evidence of overall model superiority.

## Reproduce the results on CPU

No model downloads or GPU are needed for this route. From the checkout or extracted release:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py --report outputs/reproduction.json
```

The checker reconstructs all 4,536 full36 top-10% selections from the saved scores and measured outcomes, verifies 420 paired contrasts and intervals, checks 2,090 library omissions and candidate reuse, and reproduces the combined-seed distance results. It also checks the earlier primary model comparisons and supporting TrpB/IGPS results. Bootstrap intervals condition on the shared measured library and fitted models. Training seeds are not independent assays.

## Install the models and plot the central results

```bash
python -m pip install -e '.[test,features,plots]'
python -m pytest -q
python scripts/plot_results.py --output-dir outputs/figures
python examples/trpb_readout.py
```

The plotting command recreates the central distance and full36 sensitivity figures. Numeric data for the other main and supplementary result panels are in [results/figures](results/figures/README.md). Model tests use small random ESM architectures. GB1 training and scoring instructions are in [docs/gb1.md](docs/gb1.md).

## Included materials

| Material | Location |
|---|---|
| GB1 models, objectives, scoring interventions and statistics | [src/proselector/gb1](src/proselector/gb1), [protocol](docs/gb1.md) |
| Training edges, candidate pools, outcomes and compact full36 scores | [data/gb1](data/gb1) |
| Primary contrasts, distance, order and omission results | [results/gb1](results/gb1) |
| CPU reconstruction and central plotting | [reproduce.py](scripts/reproduce.py), [plot_results.py](scripts/plot_results.py) |
| TrpB, fluorescent-protein and secondary-study implementations | [Supporting-study guide](docs/reproduction.md) |
| Source credits, scope and provenance | [Data sources](docs/data-sources.md), [release scope](docs/release.md), [export provenance](results/export_provenance.json) |

The repository keeps the code, inputs and results needed for these claims. It excludes embedding caches, optimizer states, job logs, per-attempt traces, duplicate figure exports and manuscript files. Earlier repository snapshots remain in Git history. Raw source datasets and pretrained backbones retain their authors' terms.

## Versioned release

[v1.0.0](https://github.com/lamm-mit/ProSelector/releases/tag/v1.0.0) provides a code/data archive, SHA-256 checksums and an extracted-package verification report. The archive includes a manifest of every payload file. Its supported reproduction starts from saved scores and outcomes, not fresh model training or biological experiments. See [release details](docs/release.md) and [CITATION.cff](CITATION.cff).
