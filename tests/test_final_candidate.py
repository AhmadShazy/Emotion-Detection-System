import json

import numpy as np
import pytest

from training.crema import LABELS
from training.final_candidate import SAD, screen_v2, shift_sad
from training.final_evaluate import check_signature, evaluate
from training.regression_followup import summarize


def _metrics(truth, predicted):
    return summarize([[label] for label in truth], predicted)


def test_shift_sad_keeps_distribution_and_raises_sad():
    probabilities = np.array([[0.1, 0.1, 0.1, 0.1, 0.4, 0.2]])
    shifted = shift_sad(probabilities, 1.0)
    assert np.isclose(shifted.sum(), 1.0)
    assert shifted[0, SAD] > probabilities[0, SAD]
    assert np.allclose(shift_sad(probabilities, 0.0), probabilities)


def test_precision_guard_skips_one_prediction_reference():
    # Baseline predicts sad once (correctly): precision 1/1, the v1 failure case.
    truth = ["sad"] * 10 + ["neutral"] * 40 + ["angry"] * 10
    baseline = ["sad"] + ["neutral"] * 9 + ["neutral"] * 40 + ["angry"] * 10
    candidate = ["sad"] * 6 + ["neutral"] * 4 + ["neutral"] * 36 + ["sad"] * 4 + ["angry"] * 10
    result = screen_v2(_metrics(truth, candidate), _metrics(truth, baseline))
    assert {"class": "sad", "reference_predictions": 1} in result["precision_guard_skipped"]
    assert "sad_precision" not in result["shortfalls"]
    assert result["passes"]


def test_sad_recall_drop_beyond_allowance_fails():
    truth = ["sad"] * 20 + ["neutral"] * 40
    baseline = ["sad"] * 10 + ["neutral"] * 10 + ["neutral"] * 40
    candidate = ["sad"] * 5 + ["neutral"] * 15 + ["neutral"] * 40
    result = screen_v2(_metrics(truth, candidate), _metrics(truth, baseline))
    assert not result["passes"]
    assert result["shortfalls"]["sad_recall"] > 0


def test_signature_allows_only_manifest_and_device():
    frozen = {"feature_signature": {"manifest_sha256": "a", "device": "cuda", "extractor_sha256": "x",
                                    "face_rules_sha256": "r"}}
    assert check_signature(frozen, {"manifest_sha256": "b", "device": "cpu", "extractor_sha256": "x",
                                    "face_rules_sha256": "s"}) == ["device", "face_rules_sha256",
                                                                   "manifest_sha256"]
    with pytest.raises(ValueError):
        check_signature(frozen, {"manifest_sha256": "b", "device": "cpu", "extractor_sha256": "y"})


def test_evaluate_refuses_without_freeze_and_twice(tmp_path):
    output = tmp_path / "candidate"
    output.mkdir()
    with pytest.raises(RuntimeError, match="No frozen candidate"):
        evaluate(tmp_path / "root", output, tmp_path / "result.json")
    (output / "test_scored.lock").write_text(json.dumps({}))
    with pytest.raises(RuntimeError, match="already been scored"):
        evaluate(tmp_path / "root", output, tmp_path / "result.json")


def test_labels_order_unchanged():
    assert LABELS == ["angry", "disgust", "fear", "happy", "neutral", "sad"]
