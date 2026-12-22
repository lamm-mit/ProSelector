"""CPU reproduction from released scores, measurements and parent outcomes.

The bootstrap resamples parents. Fixed training seeds stay together and are
never treated as independent assays. No training or neural inference runs here.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (43, 71, 101)
ORDERS = ('ascending', 'descending', 'perm1729', 'perm1730', 'perm1731', 'perm1732',
          'arithmetic_mean_six_scores')
MODES = ('dynamic', 'frozen_parent', 'fixed_support')


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def paired_bootstrap(values, draws=2000, seed=101):
    """Parent axis first; all other axes remain paired within each resample."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite, nonempty parent outcomes are required')
    indices = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    samples = values[indices].mean(axis=1)
    interval = (np.quantile(samples, [.025, .975], axis=0) if len(values) > 1
                else np.full((2,) + values.shape[1:], np.nan))
    return values.mean(axis=0), interval, samples


def select(scores, hashes, fraction=.1):
    """Descending score, then ascending sequence hash, with upward rounding."""
    scores = np.asarray(scores, dtype=float)
    hashes = np.asarray(hashes, dtype=str)
    if scores.ndim != 1 or hashes.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Scores and tie hashes must align')
    if len(scores) < 2 or not 0 < fraction <= 1 or len(set(hashes)) != len(hashes):
        raise ValueError('Invalid candidate pool or fraction')
    return np.lexsort((hashes, -scores))[:int(np.ceil(fraction*len(scores)))]


def compare(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float),
                               rtol=0, atol=2e-12, equal_nan=True)


def reproduce_order(root):
    root = Path(root)
    data = root/'data/gb1'
    results = root/'results/gb1/order'
    catalogue = read(data/'expanded_catalogue.csv.gz').set_index('sequence_id')
    outcomes = read(data/'expanded_outcomes.csv.gz').set_index('sequence_id')
    assert len(outcomes) == len(catalogue) == 1904
    assert outcomes.index.is_unique and set(outcomes.index) == set(catalogue.index)
    compare(outcomes.ebind, (outcomes.ebind1+outcomes.ebind2)/2)
    compare(outcomes.edisp, (outcomes.edisp1+outcomes.edisp2)/2)
    with np.load(data/'order_scores.npz', allow_pickle=False) as z:
        scores = z['scores'].copy()
        model_names = z['models'].tolist()
        source_ids, candidate_ids = z['source_ids'].copy(), z['candidate_ids'].copy()
        assert z['interventions'].tolist() == list(MODES)
        assert z['orders'].tolist() == list(ORDERS[:6])
    assert scores.shape == (6, 3, 6, 3074) and np.isfinite(scores).all()
    assert model_names == [f'{arm}_pretrained_{seed}' for arm in ['flow', 'ar'] for seed in SEEDS]
    pools = read(data/'order_pools.csv.gz')
    assert np.array_equal(source_ids, pools.source_id) and np.array_equal(candidate_ids, pools.candidate_id)
    assert not pools.duplicated().any()
    parents = sorted(set(source_ids))
    assert len(parents) == 36
    hashes = catalogue.loc[candidate_ids, 'sequence_sha256'].to_numpy(str)
    measurements = outcomes.loc[candidate_ids, ['ebind', 'edisp']].to_numpy()
    assert all(sum(a != b for a, b in zip(catalogue.loc[s, 'sequence'], catalogue.loc[c, 'sequence'])) == 50
               for s, c in zip(source_ids, candidate_ids))
    expected = read(results/'selections.csv.gz').set_index(['model_id', 'intervention', 'order_id', 'source_id'])
    assert len(expected) == 4536 and expected.index.is_unique
    means = np.empty((6, 3, 7, 36, 2))
    selections = {}
    parent_indices = [np.flatnonzero(source_ids == parent) for parent in parents]
    for mi, model in enumerate(model_names):
        for vi, mode in enumerate(MODES):
            all_scores = np.concatenate([scores[mi, vi], scores[mi, vi].mean(axis=0, keepdims=True)])
            for oi, order in enumerate(ORDERS):
                for pi, (parent, indices) in enumerate(zip(parents, parent_indices)):
                    chosen = indices[select(all_scores[oi, indices], hashes[indices])]
                    ids = candidate_ids[chosen].tolist()
                    row = expected.loc[(model, mode, order, parent)]
                    assert ids == json.loads(row.selected_ids)
                    assert row.selected_count == len(chosen) and row.candidate_count == len(indices)
                    means[mi, vi, oi, pi] = measurements[chosen].mean(axis=0)
                    selections[model, mode, order, parent] = ids

    contrasts = read(results/'contrasts.csv')
    parent_contrasts = read(results/'parent_contrasts.csv.gz')
    keys = ['seed', 'objective', 'order_id', 'endpoint', 'contrast_kind']
    per_parent = {key: f.set_index('source_id').loc[parents, 'difference'].to_numpy()
                  for key, f in parent_contrasts.groupby(keys)}
    assert len(contrasts) == len(per_parent) == 420
    combined = {}
    for row in contrasts.itertuples():
        si = SEEDS.index(row.seed)
        oi = ORDERS.index(row.order_id)
        ei = ['ebind', 'edisp'].index(row.endpoint)
        fd, ff = means[si, :2, oi, :, ei]
        ad, af = means[si+3, :2, oi, :, ei]
        if row.objective == 'flow_minus_ar':
            values = fd-ad if row.contrast_kind == 'flow_vs_ar' else (fd-ff)-(ad-af)
        else:
            mi = si + (3 if row.objective == 'ar' else 0)
            d, f, a = means[mi, :, oi, :, ei]
            d0, f0 = means[mi, :2, 0, :, ei]
            values = {'context_updating': d-f, 'action_depletion': f-a,
                      'dynamic_order_vs_ascending': d-d0,
                      'updating_order_vs_ascending': (d-f)-(d0-f0)}[row.contrast_kind]
        key = tuple(getattr(row, k) for k in keys)
        compare(values, per_parent[key])
        estimate, interval, _ = paired_bootstrap(values)
        compare([estimate, *interval], [row.estimate, row.ci_low, row.ci_high])
        if row.objective == 'flow' and row.endpoint == 'ebind' and row.contrast_kind == 'context_updating':
            combined[row.seed, row.order_id] = values
    values = np.stack([np.stack([combined[s, o] for o in ORDERS], axis=1) for s in SEEDS]).mean(axis=0)
    estimate, interval, _ = paired_bootstrap(values)
    fig3 = root/'results/figures/figure_3'
    reference = read(fig3/'order_summary.csv').set_index('order_id').loc[list(ORDERS)]
    compare(estimate, reference.estimate)
    compare(interval, reference[['low', 'high']].to_numpy().T)
    gains = read(fig3/'parent_gains.csv').set_index('source_id').loc[parents]
    compare(values[:, 0], gains.difference)
    assert (values[:, 0] > 0).sum() == 25 and (values[:, 0] < 0).sum() == 11

    reuse = read(results/'candidate_reuse.csv')
    assert len(reuse) == 126
    for row in reuse.itertuples():
        counts = Counter(c for p in parents for c in selections[row.model_id, row.intervention, row.order_id, p])
        assert (sum(counts.values()), len(counts), max(counts.values())) == (
            row.selections, row.unique_endpoints, row.maximum_parent_reuse)
    omissions = reproduce_omissions(root, parents, parent_indices, candidate_ids, scores, hashes, measurements)
    return {'score_values': int(scores.size), 'score_jobs': 3888, 'selection_lists': len(selections),
            'parent_contrasts': len(parent_contrasts), 'paired_intervals': len(contrasts),
            'combined_seed_order_intervals': 7, 'reuse_checks': len(reuse),
            'positive_parent_gains': 25, 'negative_parent_gains': 11, **omissions}


def reproduce_omissions(root, parents, parent_indices, candidates, scores, hashes, measurements):
    membership = read(root/'data/gb1/library_membership.csv.gz')
    expected = read(root/'results/gb1/order/library_omissions.csv.gz')
    reference = expected.set_index(['scheme', 'omission_id', 'seed', 'endpoint'])
    assert len(reference) == 12540 and reference.index.is_unique
    prepared = []
    for ix in parent_indices:
        ranks = [[np.lexsort((hashes[ix], -scores[s, m, 0, ix])) for m in range(2)] for s in range(3)]
        prepared.append((ix, ranks, {}))
    estimates = []
    for (scheme, omission), members in membership.groupby(['scheme', 'omission_id']):
        excluded = set(members.sequence_id)
        parent_values = []
        for parent, (ix, ranks, cache) in zip(parents, prepared):
            if parent in excluded:
                continue
            keep = np.array([c not in excluded for c in candidates[ix]])
            n = int(keep.sum())
            if n < 2:
                continue
            cache_key = keep.tobytes()
            if cache_key not in cache:
                k = int(np.ceil(.1*n))
                cache[cache_key] = np.array([[measurements[ix[r[keep[r]][:k]]].mean(axis=0)
                                              for r in seed] for seed in ranks])
            parent_values.append(cache[cache_key])
        assert parent_values
        means = np.mean(parent_values, axis=0)
        gains = means[:, 0]-means[:, 1]
        for si, seed in enumerate(SEEDS):
            for ei, endpoint in enumerate(['ebind', 'edisp']):
                row = reference.loc[(scheme, omission, seed, endpoint)]
                compare(gains[si, ei], row.estimate)
                assert len(parent_values) == row.surviving_parents and len(excluded) == row.omitted_sequences
        estimates.append(dict(scheme=scheme, omission_id=omission, estimate=gains[:, 0].mean(),
                              seed_min=gains[:, 0].min(), seed_max=gains[:, 0].max(),
                              removed=len(excluded), n=len(parent_values)))
    actual = pd.DataFrame(estimates).set_index(['scheme', 'omission_id']).sort_index()
    saved = read(root/'results/figures/figure_3/library_omissions.csv').set_index(['scheme', 'omission_id']).sort_index()
    assert actual.index.equals(saved.index) and len(actual) == 2090
    compare(actual, saved[actual.columns])
    return {'library_omissions': len(actual), 'omission_seed_endpoint_estimates': len(reference)}


def reproduce_distance(root):
    root = Path(root)
    data = root/'results/gb1/distance'
    plots = root/'results/figures/figure_2'
    raw = read(data/'parent_differences.csv.gz').query("endpoint == 'ebind'")
    wide = raw.pivot(index=['source_id', 'distance'], columns='seed', values='difference')
    assert wide.columns.tolist() == list(SEEDS) and np.isfinite(wide).all().all()
    combined = wide.mean(axis=1).rename('difference').reset_index()
    summary = read(plots/'distance_summary.csv').set_index('distance')
    assert summary.index.tolist() == list(range(1, 56))
    for distance, frame in combined.groupby('distance'):
        values = frame.sort_values('source_id').difference.to_numpy()
        mean, ci, _ = paired_bootstrap(values)
        compare([mean, *ci], summary.loc[distance, ['estimate', 'low', 'high']])
        assert len(values) == summary.loc[distance, 'n']
    fixed = combined.pivot(index='source_id', columns='distance', values='difference').loc[:, list(range(41, 51))].dropna().sort_index()
    assert len(fixed) == 23
    mean, ci, draws = paired_bootstrap(fixed.to_numpy())
    se = draws.std(axis=0, ddof=1)
    critical = np.quantile(np.max(abs(draws-mean)/np.where(se > 1e-14, se, 1), axis=1), .95)
    saved = read(plots/'fixed41_50_summary.csv').sort_values('distance')
    compare(mean, saved.estimate)
    compare(ci, saved[['low', 'high']].to_numpy().T)
    compare([mean-critical*se, mean+critical*se], saved[['sim_low', 'sim_high']].to_numpy().T)
    mean, ci, _ = paired_bootstrap(fixed[50]-fixed[41])
    compare([mean, *ci], read(plots/'fixed41_50_change.csv').iloc[0][['estimate', 'low', 'high']])
    frames = [read(data/f'exact50_parents_{s}.csv').drop(columns=['seed', 'endpoint']).set_index('source_id').sort_index()
              for s in SEEDS]
    assert all(f.index.equals(frames[0].index) and f.columns.equals(frames[0].columns) for f in frames)
    values = np.mean([f.to_numpy() for f in frames], axis=0)
    flow = frames[0].columns.get_loc('Flow D')
    for name, observations in [('exact50_absolute', values), ('exact50_contrasts', values[:, flow, None]-values)]:
        mean, ci, _ = paired_bootstrap(observations)
        saved = read(plots/f'{name}.csv').set_index('method').loc[frames[0].columns]
        compare(mean, saved.estimate)
        compare(ci, saved[['low', 'high']].to_numpy().T)
    return {'distance_points': 55, 'fixed_parent_points': 10, 'fixed_parents': 23,
            'absolute_methods': len(frames[0].columns), 'paired_model_contrasts': len(frames[0].columns),
            'paired_distance_changes': 1}
