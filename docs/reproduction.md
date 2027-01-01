# Reproduction and data provenance

See the [GB1 guide](gb1.md) for the primary study and [data credits](#data-and-method-credits) for sources and licenses.

## TrpB

Run `python scripts/check_results.py` from the checkout. For TrpB it averages groups equally, verifies training-independent test and validation summary counts against the archive, and recomputes test double-mutant precision as the ratio of the group-averaged double hits to group-averaged double selections. Seeds are 43, 71 and 101. This is a replay of saved experimental records.

The [four-site growth landscape](https://doi.org/10.1073/pnas.2400439121) supplies the assay measurements. The frozen ESM-2 35M encoder is facebook/esm2_t12_35M_UR50D at revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8. Each genotype has four final-layer site vectors plus the residue-mean vector, each of width 480. Positions are 183, 184, 227 and 228. Genotypes are encoded in base 20 using ACDEFGHIKLMNPQRSTVWY in that order. The included example uses the archived bfloat16 feature bits.

The matched models have 532,437 parameters each. The publication run used final epoch 10, after 44,460 updates on 2,276,329 pairs per epoch. The original intermediate-state draw, both losses, learning-rate schedule, optimizer update and final sampler are in src/proselector/trpb. The weights directory contains the final model tensors with experiment and export SHA-256 digests. The exports omit optimizer state. The complete 768 MB embedding cache, raw assays, per-attempt traces and GPU orchestration are external to this portable package. The CPU replay and the worked checkpoint example do not require them.

### Optional TrpB inputs

The original feature cache and training pairs are external. See [input hashes](../configs/trpb_inputs.json).

A CUDA rerun requires the archived inputs and an unused output path.

```bash
python scripts/train_trpb.py local_data/trpb/training_pairs.npz local_data/trpb/features.uint16.mmap outputs/flow_43.pt --arm flow --seed 43
```

The available arms are flow and ar. The three seeds are 43, 71 and 101. The CPU replay uses the original completed runs. A full GPU retraining is optional and hardware and software versions affect numerical reproducibility.

## Fluorescent protein

[Figure 5D](../results/figures/figure_5/) summarizes the 13-site comparison. The [results](../results/fluorescent/) include validation choices and measured selection metrics. The [implementation](../src/proselector/fluorescent/) and [configuration](../configs/fluorescent.json) accompany these tables. Full feature preparation, training orchestration and proposal records are outside this package.

## Data and method credits

The MIT license covers this repository's software. Source datasets and pretrained
models retain their authors' terms. Derived training labels, identities and result
tables are included only where needed for the released experiments.

| Material | Original source | Use here |
|---|---|---|
| Local GB1 binding measurements | [Olson et al., 2014](https://doi.org/10.1016/j.cub.2014.09.072) | Single-to-double training edges; local selection analyses |
| Expanded GB1 yeast-display designs | [Freschlin et al., 2024](https://doi.org/10.1038/s41467-024-50712-3); [pinned author repository](https://github.com/RomeroLab/nn-extrapolation/tree/c0d553b7d3a42b9968c569c3d0ed48792b708cd4) | Sequence catalogue, candidate pools and retrospective enrichment outcomes |
| TrpB four-site growth landscape | [Johnston et al., 2024](https://doi.org/10.1073/pnas.2400439121); [CaltechDATA](https://data.caltech.edu/records/h5rah-5z170) | Mutation-combination yield and precision |
| Thirteen-site fluorescent-protein landscape | [Poelwijk et al., 2019](https://doi.org/10.1038/s41467-019-12130-8), supplementary data | Binary-site editor, parity ridge baselines and archived selection results |

Assay-conditioned rate objectives follow [Edit Flows](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb43f46154e750746602faaffd65fbbb-Abstract-Conference.html).
The neural encoders use [ESM-2](https://github.com/facebookresearch/esm), with the
35M checkpoint pinned to revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`.
The implementations use PyTorch and Hugging Face Transformers; model weights
are obtained from their original provider rather than redistributed here.

The pinned RomeroLab source is distributed under GPL-3.0. Its license is retained
in `LICENSES/RomeroLab-nn-extrapolation-GPL-3.0.txt` alongside the separately
attributed derived measurements. The ESM MIT notice is retained in
`LICENSES/ESM-MIT.txt`; pretrained backbone assets are obtained from the original
provider. The project's MIT license does not replace third-party terms.
