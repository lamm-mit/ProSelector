import numpy as np
import pytest
from proselector.reproduction import paired_bootstrap, select


def test_selection_ties_rounding_and_invalid_pool():
    assert select([3, 3, 1], ['z', 'a', 'b'], .5).tolist() == [1, 0]
    with pytest.raises(ValueError):
        select([1], ['a'])


def test_fixed_seeds_share_parent_draws():
    # Opposing seed effects cancel within each parent. Treating seeds as
    # independent observations would invent uncertainty around this contrast.
    seeds = np.array([[0., 10., 20.], [20., 10., 0.]])
    mean, interval, draws = paired_bootstrap(seeds.mean(axis=0))
    assert mean == 10
    np.testing.assert_array_equal(interval, [10, 10])
    np.testing.assert_array_equal(draws, np.full(2000, 10))


def test_single_parent_has_no_interval():
    mean, interval, _ = paired_bootstrap([2.5])
    assert mean == 2.5 and np.isnan(interval).all()
