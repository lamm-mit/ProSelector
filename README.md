# ProSelector

![ProSelector — protein selection through sequence updating. An abstract protein ribbon and successive amino-acid edits.](assets/proselector-banner.svg)

Code and data for **Composing Local Mutation Preferences for Protein Selection through Sequence Updating**, by Fiona Y. Wang and Markus J. Buehler.

ProSelector tests whether updating the sequence after each edit improves protein selection. At 50 substitutions in ascending order, updating increased mean selected GB1 binding-to-display enrichment by 0.419 log10 units over frozen-parent scoring. The gain was positive for 25 of 36 parents after averaging across three seeds. Direct endpoint predictors achieved higher average enrichment.

## Reproduce the results on CPU

Run these commands from the repository root. The CPU replay uses saved scores and outcomes and requires no GPU or model downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python scripts/reproduce.py --report outputs/reproduction.json
```

The replay reconstructs 4,536 selection lists, verifies 420 paired intervals, checks 2,090 library omissions and candidate reuse, and reproduces the distance and TrpB summaries. Intervals are conditional on the measured library and fitted models.

## Install the models and plot the central results

```bash
python -m pip install -e '.[test,features,plots]'
python -m pytest -q
python scripts/plot_results.py --output-dir outputs/figures
python examples/trpb_readout.py
```

The plotting command recreates Figures 2 and 3. The [figure index](results/figures/README.md) maps the remaining panels to their data.

## Study materials

| Study | Code and data |
|---|---|
| GB1 | [Protocol](docs/gb1.md) · [Models](src/proselector/gb1) · [Data](data/gb1) · [Results](results/gb1) |
| GB1 Flow checkpoints | [Weights](weights/gb1) for seeds 43, 71 and 101 · [Git LFS instructions](docs/gb1.md#trained-flow-checkpoints) |
| TrpB | [Protocol](docs/reproduction.md#trpb) · [Models](src/proselector/trpb) · [Weights](weights/trpb) · [Results](results/trpb) |
| Fluorescent protein | [Protocol](docs/reproduction.md#fluorescent-protein) · [Models](src/proselector/fluorescent) · [Results](results/fluorescent) |

[Citation](CITATION.cff) · [Data sources and licenses](docs/reproduction.md#data-and-method-credits) · [Export provenance](results/export_provenance.json)

Use `main` for the revised manuscript. The [v1.0.0 archive](https://github.com/lamm-mit/ProSelector/releases/tag/v1.0.0) covers an earlier study scope and predates the GB1 checkpoint release.
