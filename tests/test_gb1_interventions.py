"""Check that the intervention changes sequence input without changing legal paths."""
import numpy as np
import pandas as pd
import pytest
from proselector.gb1.config import WT, AA
from proselector.gb1.scoring import make_steps, normalized_ratio, ordered_changes, score_paths
from proselector.gb1.evaluation import select_top


def test_dynamic_frozen_same_path_and_masks(monkeypatch):
    source = WT
    target = WT[:2] + "AC" + WT[4:]
    positions = ordered_changes(source, target, "ascending")
    dynamic = make_steps(source, target, mode="dynamic", positions=positions, initial_legal_sites=range(1, 56))
    frozen = make_steps(source, target, mode="frozen_parent", positions=positions, initial_legal_sites=range(1, 56))
    assert len(dynamic) == 2
    assert dynamic[0] == frozen[0]
    assert dynamic[1]["network_sequence"] != frozen[1]["network_sequence"]
    for d, f in zip(dynamic, frozen):
        assert d["event"] == f["event"] and d["legal_sites"] == f["legal_sites"]
    # Positive propensities depend on sequence context; negative propensities do not.
    def fake(model, tokenizer, sequences):
        result = np.zeros((2, len(sequences), 1100))
        for i, sequence in enumerate(sequences):
            result[0, i, dynamic[1]["event"]] = 3. if sequence[2] == "A" else 0.
        return result
    monkeypatch.setattr("proselector.gb1.scoring.logh_for_sequences", fake)
    jobs = pd.DataFrame([dict(assay="expanded", source_id="x", candidate_id="y",
                              source_sequence=source, target_sequence=target)])
    d, dp = score_paths(None, jobs, mode="dynamic", order_id="ascending", tokenizer=object(), return_steps=True)
    f, fp = score_paths(None, jobs, mode="frozen_parent", order_id="ascending", tokenizer=object(), return_steps=True)
    assert dp.legal_mask_sha256.tolist() == fp.legal_mask_sha256.tolist()
    assert d.score.iloc[0] > f.score.iloc[0]


def test_normalization_removes_total_rate_and_rejects_illegal_event():
    h = np.array([[[1., 2., 3.]], [[-.2, .8, 1.8]]])
    legal = np.array([[True, True, False]])
    np.testing.assert_allclose(normalized_ratio(h, legal, np.array([1]))[0], 0, atol=1e-14)
    with pytest.raises(ValueError, match="Illegal selected event"):
        normalized_ratio(h, legal, np.array([2]))


def test_top_fraction_ceiling_and_identity_ties():
    np.testing.assert_array_equal(select_top([1., 1., 0.], ["b", "a", "c"], .1), [1])
    np.testing.assert_array_equal(select_top([1., 1., 0.], ["b", "a", "c"], .5), [1, 0])
