"""Recompute manuscript hit counts and group-weighted endpoints from saved records."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'results'


def igps():
    selected = pd.read_csv(ROOT / 'igps/selected.csv')
    reference = pd.read_csv(ROOT / 'igps/summary.csv').set_index(['bg', 'method'])
    for (bg, method), rows in selected.groupby(['bg', 'method']):
        raw = selected.query('bg == @bg and method == "profile"')
        def hits(data):
            return set(data.loc[data.fitness > 0, ['pos', 'aa']].itertuples(index=False, name=None))
        chosen, baseline = hits(rows), hits(raw)
        assert len(rows.drop_duplicates(['pos', 'aa'])) == len(rows) == 10
        recorded = reference.loc[(bg, method)]
        assert (len(chosen), len(chosen - baseline), len(baseline - chosen)) == (
            recorded.hits, recorded.positive_added, recorded.positive_dropped)
    assert selected.groupby(['bg', 'method']).ngroups == len(reference) == 24
    print('IGPS positive-growth choices per 30 slots')
    print(reference.groupby('method').hits.sum().to_string())


def trpb():
    records = pd.read_csv(ROOT / 'trpb/groups.csv')
    key = ['role', 'method']
    assert not records.duplicated(key + ['group']).any()
    actual = records.groupby(key).agg(yield_per_ten=('successes', 'mean'),
                                     filled=('queries', 'mean'), groups=('group', 'size'),
                                     sources=('sources', 'sum')).sort_index()
    expected = pd.read_csv(ROOT / 'trpb/summary.csv').set_index(key).sort_index()
    assert actual.index.equals(expected.index)
    np.testing.assert_allclose(actual, expected[['group_mean_successes', 'group_mean_queries',
                                               'groups', 'sources']])
    distance = pd.read_csv(ROOT / 'trpb/distance_groups.csv')
    assert not distance.duplicated(['method','group']).any()
    assert distance.groupby('method').size().eq(53).all()
    grouped = distance.groupby('method').mean(numeric_only=True)
    precision = 100 * grouped['double_hits'] / grouped['double']
    archived = pd.read_json(ROOT / 'trpb/distance_metrics.json').T.sort_index()
    assert precision.index.equals(archived.index)
    np.testing.assert_allclose(precision, archived.precision)
    result = actual.loc['test'].loc[[('pair' if m == 'pair' else m + '_a1000')
                                     for m in grouped.index]].copy()
    result.index = grouped.index
    np.testing.assert_allclose(grouped['yield'], result.yield_per_ten)
    result['double_precision_pct'] = precision
    print('\nTrpB test, 1,000-attempt policy')
    print(result.to_string(float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    igps()
    trpb()
