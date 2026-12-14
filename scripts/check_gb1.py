"""Recompute all released primary contrasts and bootstrap intervals on CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from proselector.gb1.statistics import bootstrap_groups

ROOT = Path(__file__).resolve().parents[1]


def main():
    metrics = pd.read_csv(ROOT / "results/gb1/primary_parent_metrics.csv.gz", float_precision="round_trip")
    contrasts = pd.read_csv(ROOT / "results/gb1/primary_contrasts.csv.gz", float_precision="round_trip")
    config = json.loads((ROOT / "configs/gb1.json").read_text())
    assert not metrics.duplicated(["source_id", "method"]).any()
    assert metrics.groupby("method").size().eq(36).all()
    assert len(config["fixed_cohort"]) == 23
    verified = 0
    for row in contrasts.itertuples():
        cell = metrics if row.cohort == "varying_sources" else metrics[metrics.source_id.isin(config["fixed_cohort"])]
        wide = cell.pivot(index="source_id", columns="method", values=row.endpoint)
        def values(name):
            if name.startswith("(D-F)_"):
                model = name.removeprefix("(D-F)_") + f"_{row.seed}"
                return wide[model + "/dynamic/ascending"] - wide[model + "/frozen_parent/ascending"]
            return wide[name]
        delta = values(row.first) - values(row.second)
        result = bootstrap_groups(pd.DataFrame({"source_id": wide.index, "value": delta.to_numpy()}), "source_id")
        np.testing.assert_allclose([result[k] for k in ("estimate", "ci_low", "ci_high")],
                                   [row.estimate, row.ci_low, row.ci_high], atol=2e-12, rtol=0)
        assert result["groups"] == row.groups
        verified += 1
    for cohort in ("varying_sources", "fixed_exact_41_50"):
        selected = contrasts[(contrasts.cohort == cohort) &
                             (contrasts.endpoint == "selected_mean_ebind") &
                             contrasts["first"].str.match(r"flow_pretrained_\d+/dynamic/ascending") &
                             contrasts["second"].str.contains("frozen_parent")]
        assert len(selected) == 3 and (selected.ci_low > 0).all()
        print(cohort, "D-F:", selected[["seed", "estimate", "ci_low", "ci_high"]].to_dict("records"))
        print("Mean gain:", selected.estimate.mean())
    print(f"Verified {verified} primary contrasts and 95% intervals.")


if __name__ == "__main__":
    main()
