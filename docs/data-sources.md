# Data and method credits

The MIT license covers this repository's software. Source datasets and pretrained
models retain their authors' terms. Derived training labels, identities and result
tables are included only where needed for the released experiments.

| Material | Original source | Use here |
|---|---|---|
| Local GB1 binding measurements | [Olson et al., 2014](https://doi.org/10.1016/j.cub.2014.09.072) | Single-to-double training edges; local selection analyses |
| Expanded GB1 yeast-display designs | [Freschlin et al., 2024](https://doi.org/10.1038/s41467-024-50712-3); [pinned author repository](https://github.com/RomeroLab/nn-extrapolation/tree/c0d553b7d3a42b9968c569c3d0ed48792b708cd4) | Sequence catalogue, candidate pools and retrospective enrichment outcomes |
| TrpB four-site growth landscape | [Johnston et al., 2024](https://doi.org/10.1073/pnas.2400439121); [CaltechDATA](https://data.caltech.edu/records/h5rah-5z170) | Mutation-combination yield and precision |
| Thirteen-site fluorescent-protein landscape | [Poelwijk et al., 2019](https://doi.org/10.1038/s41467-019-12130-8), supplementary data | Binary-site editor, parity ridge baselines and archived selection results |
| IRED enrichment measurements | [Gantz et al., 2024 preprint](https://doi.org/10.1101/2024.04.08.588565) | Auxiliary assay-conditioned prediction |
| IGPS ortholog growth measurements | [Chan et al., 2017](https://doi.org/10.1038/ncomms14614); [pinned author repository](https://github.com/yvehchan/TIM_EMPIRIC/tree/273091a4a257ed51dfd529709138396a18fa49ac) | Ortholog-held-out growth selection |
| Protein-family alignments and trees | [PANDIT; Whelan et al., 2006](https://doi.org/10.1093/nar/gkj087) | Supporting evolutionary scorer |

Assay-conditioned rate objectives follow [Edit Flows](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cb43f46154e750746602faaffd65fbbb-Abstract-Conference.html).
The neural encoders use [ESM-2](https://github.com/facebookresearch/esm), with the
35M checkpoint pinned to revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`.
The implementations use PyTorch and Hugging Face Transformers; model weights
are obtained from their original provider rather than redistributed here.

`results/export_provenance.json` records source and export hashes for copied
artifacts. Its source paths are provenance identifiers from the research workspace,
not runtime dependencies. `results/figures` indexes the current main and SI
numeric coordinates. These are plotted estimates, not independent biological
observations. `results/gb1/primary_parent_metrics.csv.gz` contains the parent-level
records for the earlier primary model comparisons. The compact full36 scores,
eligible pairs and derived outcomes support fresh selection and uncertainty
reconstruction without model inference.

The pinned RomeroLab source is distributed under GPL-3.0. Its license is retained
in `LICENSES/RomeroLab-nn-extrapolation-GPL-3.0.txt` alongside the separately
attributed derived measurements. The ESM MIT notice is retained in
`LICENSES/ESM-MIT.txt`; pretrained backbone assets are obtained from the original
provider. The project's MIT license does not replace third-party terms.
