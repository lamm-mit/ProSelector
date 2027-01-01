# GB1 sequence updating

This is a portable implementation of the paper's primary experiment. Training uses
the included 104,000 single-to-double edges from Olson et al. All objectives use
the same binary improvement labels (`delta >= ln(1.2)`), three epochs, batch size
64, AdamW learning rate 1e-4, weight decay 0.01 and gradient clipping at 1. Seeds
are 43, 71 and 101. Expanded yeast-display outcomes are never training inputs.

The 36 scored parents form a coverage-based subset of the 1,904 designs. All designs were eligible at 50 substitutions. We selected parents to cover distance and site-mask combinations and included the first two designs in sequence-hash order at each observed distance from wild type. We chose 50 after inspecting distances 1–55 because it was the largest distance retaining the entire scoring cohort. The bootstrap conditions on this cohort and does not adjust for that choice.

## Trained Flow checkpoints

The current main branch includes the three epoch-three Flow checkpoints used for the manuscript. From a Git checkout with Git LFS installed, run

```bash
git lfs pull --include="weights/gb1/*.pt"
```

The files are `weights/gb1/flow_43.pt`, `flow_71.pt` and `flow_101.pt` (about 13 MB each). Each contains the original trainable parameters and reference buffers after 4,875 updates. The runner loads the frozen ESM-2 backbone separately. The [provenance file](../weights/gb1/provenance.json) gives SHA-256 hashes for the original training checkpoints and the inference exports. Optimizer and random generator states are omitted.

To use a trained model, skip the training command below and substitute the desired checkpoint for `outputs/flow43.pt` in the scoring commands. CPU replay of saved results does not require these weights.

## Check the reported results without training

```bash
python scripts/reproduce.py --report outputs/reproduction.json
python scripts/check_gb1.py
```

The first command reconstructs full36 selections from the compact score tensor,
then checks order, library omission, reuse and combined-seed distance results.
The second recomputes every released exact-distance-50, top-10% primary paired contrast,
including difference-of-differences, from parent-level selected means. It checks
point estimates and 95% intervals using 2,000 source-bootstrap draws with seed
101 for the 36-parent and fixed 23-parent cohorts. These intervals are conditional
on the measured library; training seeds are not independent biological replicates.
The mean dynamic-minus-frozen-parent gain is 0.419 log10 units in the primary
cohort and 0.485 in the fixed cohort. Direct endpoint predictors have higher
observed selected means; their comparisons do not isolate the training objective.

## Train and score

Install `python -m pip install -e '.[test,features]'`. The feature extra pins
Transformers 4.48.3 because the conditioning wrapper uses that ESM layer API.
The original ESM-2 t12 35M weights are retrieved from the pinned revision in
`configs/gb1.json`; `--model-path` can instead point to a local snapshot.

```bash
python -m proselector.gb1.runner train data/gb1/training_edges.npz outputs/flow43.pt --objective flow --seed 43 --device cuda
python scripts/prepare_gb1_jobs.py outputs/gb1_jobs.csv
python -m proselector.gb1.runner score outputs/flow43.pt outputs/gb1_jobs.csv outputs/dynamic.csv --mode dynamic --device cuda
python -m proselector.gb1.runner score outputs/flow43.pt outputs/gb1_jobs.csv outputs/frozen.csv --mode frozen_parent --device cuda
python -m proselector.gb1.runner score outputs/flow43.pt outputs/gb1_jobs.csv outputs/support.csv --mode fixed_support --device cuda
```

Repeat for the three seeds. `--objective ar` uses the matched categorical loss;
`pair` and `potential` use direct endpoint classification with neutral encoder
conditioning. `--backbone random` replaces the pretrained backbone and readout
for flow, ar and pair controls. The potential/random combination was not tested.
`--microbatch` reduces training memory while retaining logical batches of 64.
The runner saves final trainable tensors, not optimizer state. It does not resume
interrupted fits. Full fits require substantial compute and were not rerun for
this software export.

Dynamic and frozen-parent scoring use the same checkpoint, prescribed edits and
remaining-site masks; only the sequence supplied to the network changes. Fixed
support additionally removes visited-site depletion. The six `--order` choices
are in the configuration. Local single-to-double jobs may use `reference_context`.
Jobs contain only assay, source/candidate identities and their full 56-residue
sequences. Scores sum normalized qualifying/nonqualifying log-propensity ratios
at t=0.5; they are not binding-affinity predictions or free-generation trials.

## Evaluate against the source measurements

Obtain `designs_scores.csv` from the pinned
[RomeroLab release](https://github.com/RomeroLab/nn-extrapolation/tree/c0d553b7d3a42b9968c569c3d0ed48792b708cd4).
The released catalogue and candidate pools preserve the 1,904 eligible designs
and sequence-based parent selection used in the paper. Raw measurement files
remain with their authors.

```bash
python scripts/evaluate_gb1.py outputs/dynamic.csv local_data/designs_scores.csv outputs/dynamic_metrics.csv
python scripts/evaluate_gb1.py outputs/frozen.csv local_data/designs_scores.csv outputs/frozen_metrics.csv
```

Selection uses ceil(fraction × pool size), breaking score ties by sequence SHA256.
Candidate pools must have at least two members. Compare parents pairwise with
`proselector.gb1.statistics.bootstrap_groups`, as illustrated in `check_gb1.py`.
`ebind` is published binding-to-display enrichment, not affinity; `edisp` is
display enrichment. Both replicate columns and their means are retained.

The low-order feature construction and ridge solver are in `gb1/baselines.py`.
`gb1/evaluation.py` and `gb1/statistics.py` also provide local-panel selection,
group bootstrap, regression and supported-crossing calculations. The current
full36 order and library results are in `results/gb1/order`; local controls and
the central combined-seed summaries are indexed in `results/figures/README.md`.

`data/gb1/order_scores.npz` contains all primary full36 scores in a lossless
6-model × 3-intervention × 6-order × 3,074-pair tensor. The stored source and
candidate IDs define its last axis. The separate mean-score rule averages the
six order scores before ranking. `order_pools.csv.gz` and `order_parents.csv`
specify eligible pairs and the complete 36-parent set. The derived outcomes and
library-omission membership are included for CPU reconstruction. The checker
validates every selected identity before comparing means and intervals.

This compact export excludes GPU job scheduling, the local decision ledger,
embedding caches and GB1 control checkpoints. Training and fresh-inference parity
depend on hardware and numerical libraries. Saved-score reconstruction is
checked within floating-point tolerance and requires no external model assets.
