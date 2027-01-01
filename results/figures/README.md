# Current figure data

These tables support the main and supplementary figures in the revised manuscript.

| Figure | Numeric data |
|---|---|
| 1B | `figure_1/update_gain.csv`: separate-seed primary updating contrasts |
| 2A–C | `figure_2/`: seed-averaged absolute/paired comparisons, distance curve and fixed-parent bands/change |
| 3A–C | `figure_3/`: full36 seed-averaged orders, individual-parent gains and all library omissions |
| 4A–C | `figure_4/`: local original/reference-input curves, observed bins, success and loss contrasts |
| 5A–D | `figure_5/`: TrpB yield/fill/precision and fluorescent-protein comparisons |
| S2 | `s2/`: distance/site-mask comparisons |
| S3 | `s3/`: both enrichment endpoints and input/action-set interventions |
| S4 | `s4/`: direct-predictor, training-objective and initialization comparisons |
| S5 | `s5/`: local comparison curves and position-pair support |
| S6 | `../gb1/order/contrasts.csv` and `parent_contrasts.csv.gz`: separate-seed full36 orders and gains |
| S7 | `figure_3/library_omissions.csv` and `s7/candidate_reuse.csv` |

S1 is an architecture diagram and has no numeric result table. The two supplementary tables report the [GB1 contrasts](../gb1/) and [TrpB attempt results](../trpb/).

Figure 2 intervals resample parents after averaging the three fixed seeds within each parent. The fixed-cohort band adjusts over ten distances, not across all endpoints or analyses. Figure 3A intervals use the same paired-seed convention. Figure 3C ranges, local-curve shading and other min/max summaries describe training-seed variation, not confidence intervals. Averages of selected outcomes are not an ensemble reranking rule.

Run `python scripts/plot_results.py` from the repository root to plot Figures 2 and 3. The software checks scientific coordinates rather than requiring byte-identical PDF rendering across font environments.
