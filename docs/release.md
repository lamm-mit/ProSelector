# Versioned code/data release

Version **1.0.0** accompanies the December 22, 2026 paper revision. The GitHub release contains `ProSelector-v1.0.0-code-data.zip`, its SHA-256 checksum and a verification report produced by running the extracted package.

The archive contains the exact tagged repository plus `RELEASE_MANIFEST.json`, which records the commit and a SHA-256 for every included file. Extract the ZIP and follow the CPU commands in the README. `scripts/reproduce.py` checks the manifest before reconstructing results. Generated reports belong in `outputs/` or outside the package.

## What is reproduced

- Full36 top-10% GB1 selection at 50 substitutions under Flow and AR, three fixed seeds, three interventions, six fixed orders and their separate mean-score rule. The compact NPZ preserves all 331,992 score values from 3,888 sealed scoring jobs without lossy conversion. It contains numeric and string arrays, not pickled Python objects.
- Selected endpoint means, 15,120 parent contrasts, 420 conditional paired-parent intervals, seven seed-averaged order intervals, individual-parent gains and 126 endpoint-reuse summaries.
- All 2,090 family/component omissions under ascending Flow, recomputing support and top-10% selections from saved scores. The 12,540 seed/endpoint estimates include unfavorable omissions.
- Combined-seed distance curves, primary absolute and paired model comparisons, the fixed 23-parent range, simultaneous bands and the paired distance change, starting from saved parent outcomes.
- Earlier exact-50 model-comparison intervals and supporting TrpB/IGPS counts from their released experimental records.

The plotting command recreates Figures 2 and 3 from the verified numeric tables. Other retained result panels have numeric coordinates and documented provenance. Architecture schematics and manuscript typography are maintained with the manuscript rather than duplicated here.

## Boundaries

This package does not rerun neural training, fresh neural inference, biological assays or all secondary-study upstream processing. GB1 training/scoring code and training edges are included, but the six GB1 checkpoints and external ESM-2 backbone are not bundled. Existing compact TrpB and evolutionary checkpoints remain available for their documented examples. Supporting-study input requirements are described in [reproduction.md](reproduction.md).

The three training seeds remain paired within each parent bootstrap. Intervals are conditional on the measured library, including reused candidates. Library omissions are influence checks, not independent validation libraries. The full36 presentation does not divide parents into historical subgroups.

The earlier 1.49 GB research archive is a different, locally verified snapshot with historical manuscript files and extensive operational provenance. It is not required for this compact release. Its checksum is retained in export provenance to identify that lineage. No DOI or public repository visibility is implied by a GitHub version tag.

## Build the release

From a clean, committed checkout with the CPU dependencies installed:

```bash
python scripts/build_release.py --version 1.0.0 --output-dir dist
```

The builder packages tracked files, extracts into a temporary directory, runs
the complete CPU reproduction there and rechecks all payload hashes. It emits
the ZIP, checksum and verification report only after those checks pass. Existing
archives are never overwritten. The tagged commit should match the commit in
the archive manifest and verification report.
