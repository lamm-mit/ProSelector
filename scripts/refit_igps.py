"""Refit the frozen eight-rule comparison using the prepared candidate table."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from proselector.igps import score

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates', type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.candidates).sort_values(['bg', 'pos', 'aa'])
    archived = pd.read_csv(ROOT / 'results/igps/selected.csv')
    for bg, heldout in data.groupby('bg'):
        train = data.loc[data.bg != bg]
        predictions, _ = score(train, heldout.drop(columns='fitness'))
        for method, scores in predictions.items():
            selected = heldout.iloc[np.argsort(-scores, kind='stable')[:10]]
            expected = archived.query('bg == @bg and method == @method')
            assert set(zip(selected.pos, selected.aa)) == set(zip(expected.pos, expected.aa))
        print(f'{bg}: all eight top-ten panels reproduced ({len(heldout)} candidates)')


if __name__ == '__main__':
    main()
