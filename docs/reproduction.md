# Reproduction and data provenance

For the primary GB1 sequence-update experiments, start with [the GB1 instructions](gb1.md). Dataset and method credits are consolidated in [data sources](data-sources.md). This page documents the supporting studies.

## Frozen results

Run `python scripts/check_results.py` from the checkout. For TrpB it averages groups equally, verifies training-independent test and validation summary counts against the archive, and recomputes test double-mutant precision as the ratio of the group-averaged double hits to group-averaged double selections. Seeds are 43, 71 and 101. This is a replay of saved experimental records.

## TrpB

The [four-site growth landscape](https://doi.org/10.1073/pnas.2400439121) supplies the assay measurements. The frozen ESM-2 35M encoder is facebook/esm2_t12_35M_UR50D at revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8. Each genotype has four final-layer site vectors plus the residue-mean vector, each of width 480. Positions are 183, 184, 227 and 228. Genotypes are encoded in base 20 using ACDEFGHIKLMNPQRSTVWY in that order. The included example uses the archived bfloat16 feature bits.

The matched models have 532,437 parameters each. The publication run used final epoch 10, after 44,460 updates on 2,276,329 pairs per epoch. The original intermediate-state draw, both losses, learning-rate schedule, optimizer update and final sampler are in src/proselector/trpb. The weights directory contains the final model tensors with experiment and export SHA-256 digests. The exports omit optimizer state. The complete 768 MB embedding cache, raw assays, per-attempt traces and GPU orchestration are external to this portable package. The CPU replay and the worked checkpoint example do not require them.

## Fluorescent protein

[Figure 5D](../results/figures/figure_5/) summarizes the 13-site comparison. The [results](../results/fluorescent/) include validation choices and measured selection metrics. The [implementation](../src/proselector/fluorescent/) and [configuration](../configs/fluorescent.json) accompany these tables. Full feature preparation, training orchestration and proposal records are outside this package.

## Optional TrpB inputs

The original feature cache and training pairs are external. See [input hashes](../configs/trpb_inputs.json).

To rerun a single fixed TrpB fit on CUDA, use the archived inputs and an unused output path:

```bash
python scripts/train_trpb.py local_data/trpb/training_pairs.npz local_data/trpb/features.uint16.mmap outputs/flow_43.pt --arm flow --seed 43
```

The available arms are flow and ar; the three seeds are 43, 71 and 101. The CPU replay uses the original completed runs. A full GPU retraining is optional and hardware and software versions affect numerical reproducibility.
