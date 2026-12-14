"""Select top fractions from sealed score files, then join published measurements."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
from proselector.gb1.config import ENDPOINTS
from proselector.gb1.evaluation import select_top, pool_metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("scores", help="CSV produced by the score command")
parser.add_argument("outcomes", help="Author designs_scores.csv: seq_id and six ebind/edisp columns")
parser.add_argument("output")
parser.add_argument("--distance", type=int, default=50)
parser.add_argument("--fraction", type=float, default=.1)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
scores = pd.read_csv(args.scores)
pools = pd.read_csv(root / "data/gb1/expanded_pools.csv.gz")
pools = pools[pools.edit_count == args.distance]
joined = pools.merge(scores[["source_id", "candidate_id", "score"]],
                     on=["source_id", "candidate_id"], validate="one_to_one")
if len(joined) != len(pools) or len(joined) != len(scores):
    raise ValueError("Score coverage does not match the declared candidate pools")
catalogue = pd.read_csv(root / "data/gb1/expanded_catalogue.csv.gz").set_index("sequence_id")
# Read outcomes only after validating the completed score inventory.
outcomes = pd.read_csv(args.outcomes, usecols=["seq_id", *ENDPOINTS]).set_index("seq_id")
if not outcomes.index.is_unique:
    raise ValueError("Duplicate outcome identities")
for endpoint in ENDPOINTS:
    joined[endpoint] = outcomes.loc[joined.candidate_id, endpoint].to_numpy()
    joined["source_" + endpoint] = outcomes.loc[joined.source_id, endpoint].to_numpy()
rows = []
for pool_id, pool in joined.groupby("pool_id", sort=True):
    hashes = catalogue.loc[pool.candidate_id, "sequence_sha256"].to_numpy()
    selected = select_top(pool.score.to_numpy(), hashes, args.fraction)
    rows.append(dict(pool_id=pool_id, source_id=pool.source_id.iloc[0],
                     **pool_metrics(pool, pool.candidate_id.iloc[selected], "expanded")))
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(args.output, index=False)
print("Evaluated", len(rows), "parents; score SHA256:", hashlib.sha256(Path(args.scores).read_bytes()).hexdigest())
