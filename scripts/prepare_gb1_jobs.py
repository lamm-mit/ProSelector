"""Make outcome-free exact-distance scoring jobs from the released pools."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output")
parser.add_argument("--distance", type=int, default=50)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
pools = pd.read_csv(root / "data/gb1/expanded_pools.csv.gz")
catalogue = pd.read_csv(root / "data/gb1/expanded_catalogue.csv.gz").set_index("sequence_id")
jobs = pools[pools.edit_count == args.distance].copy()
jobs["source_sequence"] = catalogue.loc[jobs.source_id, "sequence"].to_numpy()
jobs["target_sequence"] = catalogue.loc[jobs.candidate_id, "sequence"].to_numpy()
if jobs.empty:
    raise ValueError("No supported pools at this distance")
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
jobs.to_csv(args.output, index=False)
print(f"Wrote {len(jobs)} candidate paths from {jobs.source_id.nunique()} parents")
