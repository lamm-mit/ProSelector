# Reproduction and data provenance

For the primary GB1 sequence-update experiments, start with [the GB1 instructions](gb1.md). Dataset and method credits are consolidated in [data sources](data-sources.md). This page documents the supporting studies.

## Frozen results

Run `python scripts/check_results.py` from the checkout. For IGPS it checks all 24 top-ten panels against the published-run counts, including hits added to or displaced from raw profile selection. For TrpB it averages groups equally, verifies training-independent test and validation summary counts against the archive, and recomputes test double-mutant precision as the ratio of the group-averaged double hits to group-averaged double selections. Seeds are 43, 71 and 101. This is a replay of saved experimental records.

## IGPS

The source is the [three-ortholog growth study](https://doi.org/10.1038/ncomms14614) and its [pinned data repository](https://github.com/yvehchan/TIM_EMPIRIC/tree/273091a4a257ed51dfd529709138396a18fa49ac). The scoring inputs are background, position, parental and replacement residues, ESM-2 masked log odds, homolog log-frequency ratio and growth coefficient. The source and construct checks and fixed objective are described in [the protocol](igps-protocol.md). The archived input table has 4,478 eligible substitutions. The derived measurement table is held in the research workspace and is not included in this checkout. With that table available at local_data/igps_candidates.csv, run the full CPU refit with:

```bash
OPENBLAS_NUM_THREADS=1 python scripts/refit_igps.py local_data/igps_candidates.csv
```

The scorer fits with training labels only. Test fitness is removed before scoring. Frozen fitted coefficients, selected rows and the aggregate comparison are in results/igps.

## TrpB

The [four-site growth landscape](https://doi.org/10.1073/pnas.2400439121) supplies the assay measurements. The frozen ESM-2 35M encoder is facebook/esm2_t12_35M_UR50D at revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8. Each genotype has four final-layer site vectors plus the residue-mean vector, each of width 480. Positions are 183, 184, 227 and 228. Genotypes are encoded in base 20 using ACDEFGHIKLMNPQRSTVWY in that order. The included example uses the archived bfloat16 feature bits.

The matched models have 532,437 parameters each. The publication run used final epoch 10, after 44,460 updates on 2,276,329 pairs per epoch. The original intermediate-state draw, both losses, learning-rate schedule, optimizer update and final sampler are in src/proselector/trpb. The weights directory contains the final model tensors with experiment and export SHA-256 digests. The exports omit optimizer state. The complete 768 MB embedding cache, raw assays, per-attempt traces and GPU orchestration are external to this portable package. The CPU replay and the worked checkpoint example do not require them.

## Evolutionary scorer

The compact checkpoint and optional contextual checkpoint preserve their original serialized format. The Python namespace is proselector.evolution. The five proselector-* commands provide data preparation, reference training, evaluation, sampling and trajectory scoring. Run the commands with --help for their arguments. A synthetic single-event input is provided:

```bash
proselector-sample weights/evolution.pt examples/profile.json --seed 7
```

Each training JSONL row contains family, group, operation, source residue, 20-element msa_profile, time, event and target. Supply family-disjoint train, validation and test arrays in split.json. Use supervised event and replacement losses for these heads. The trained TrpB rate model is a separate component. [Frozen evolutionary estimates](../results/evolution/claims.json) preserve strict-profile and reconstructed-branch results. Rebuilding the evolutionary benchmark from trees requires the original PANDIT alignments and reconstructed inputs.

## Supporting analyses and licensing

GB1 includes a portable training/scoring runner and saved-score reconstruction; see [GB1](gb1.md). IRED retains its core model/loss code and the compact model summary in `results/ired/summary.csv`, including unfavorable results. Fluorescent-protein code includes the binary-site editor, parity ridge fitting and evaluation kernels, with the frozen configuration and metrics. Its full feature preparation, training orchestration and proposal ledger are not included in this compact export. Original vendor caches remain external. The MIT license applies to software; source publications and third-party model or data terms apply to their respective material.

## Optional full-size inputs

The original TrpB cache and training-pair ledger, and the prepared IGPS source files, are held in the research workspace and are not included in this checkout. Expected input hashes are in configs. With the IGPS input filenames listed in configs/igps_inputs.json and the pinned ESM-2 snapshot, rebuild features with:

```bash
python -m pip install -e '.[features]'
python scripts/prepare_igps.py local_data/igps_sources /path/to/esm2_t12_35M_UR50D/snapshot outputs/igps_candidates.csv
python scripts/refit_igps.py outputs/igps_candidates.csv
```

To rerun a single fixed TrpB fit on CUDA, use the archived inputs and an unused output path:

```bash
python scripts/train_trpb.py local_data/trpb/training_pairs.npz local_data/trpb/features.uint16.mmap outputs/flow_43.pt --arm flow --seed 43
```

The available arms are flow and ar; the three seeds are 43, 71 and 101. The CPU replay uses the original completed runs. A full GPU retraining is optional and hardware and software versions affect numerical reproducibility.
