"""Guard actor separation and prevent averages from hiding sadness regression."""
import copy
import json

import numpy as np
import pytest

from training import regression_followup as followup
from training.crema import LABELS
from training.fit import export_head, predict_exported


def test_sadness_regression_fails_screen_even_with_other_classes_correct():
    truth = LABELS * 10
    gold = [[label] for label in truth]
    baseline = followup.summarize(gold, truth)
    candidate = followup.summarize(gold, ["neutral" if label == "sad" else label for label in truth])
    result = followup.screen(candidate, baseline)
    assert not result["passes"]
    assert result["shortfalls"]["sad_recall"] == 1.0


def test_selection_prefers_passing_candidate_over_higher_aggregate_score():
    passing = {"screen": {"passes": True, "worst_shortfall": 0},
               "metrics": {"macro_f1_unique": 0.6}}
    failing = {"screen": {"passes": False, "worst_shortfall": 0.1},
               "metrics": {"macro_f1_unique": 0.7}}
    selected, policy = followup.choose_trial([failing, passing])
    assert selected is passing
    assert policy == "passing_macro_f1"
    selected, policy = followup.choose_trial([failing])
    assert selected is failing
    assert policy == "research_fallback_not_approved"


def test_grouped_selection_keeps_actors_separate_and_exports_correctly(tmp_path, monkeypatch):
    actors = np.repeat(["actor_a", "actor_b", "actor_c"], 6)
    labels = np.array(LABELS * 3)
    x = np.tile(np.eye(6), (3, 1))
    monkeypatch.setattr(followup, "CONFIGURATIONS", [{"C": 0.1, "weighting": "sqrt_balanced_sad_1.5"}])
    model, selection = followup.select_head(x, labels, actors, labels.tolist(), "voice", tmp_path)
    held = []
    for fold in selection["fold_actors"]:
        assert not set(fold["train"]) & set(fold["held_out"])
        held.extend(fold["held_out"])
    assert sorted(held) == sorted(set(actors))
    np.testing.assert_allclose(predict_exported(export_head(model), x), model.predict_proba(x), atol=1e-7)


def test_float32_export_keeps_all_class_decisions_and_rejects_bad_weights():
    random = np.random.default_rng(42)
    x = random.normal(size=(180, 32)).astype(np.float32)
    y = np.array(LABELS * 30)
    model = followup.estimator({"C": 0.1, "weighting": "balanced"}, y).fit(x, y)
    head = export_head(model)
    result = followup.verify_export(model, head, x)
    assert result["examples"] == 180
    assert result["class_disagreements"] == 0
    assert 0 < result["maximum_probability_difference"] < 1e-6
    broken = copy.deepcopy(head)
    broken["intercept"][0] += 0.1
    with pytest.raises(AssertionError):
        followup.verify_export(model, broken, x)


def test_resume_reuses_only_matching_actor_cv(tmp_path, monkeypatch):
    actors = np.repeat(["actor_a", "actor_b", "actor_c"], 6)
    labels = np.array(LABELS * 3)
    x = np.tile(np.eye(6), (3, 1))
    monkeypatch.setattr(followup, "CONFIGURATIONS", [{"C": 0.1, "weighting": "none"}])
    original, resumed = tmp_path / "original", tmp_path / "resumed"
    original.mkdir()
    resumed.mkdir()
    model, selection = followup.select_head(x, labels, actors, labels.tolist(), "voice", original)
    fitting_calls = []
    actual_estimator = followup.estimator

    def counted_estimator(config, y):
        fitting_calls.append(len(y))
        return actual_estimator(config, y)

    monkeypatch.setattr(followup, "estimator", counted_estimator)
    restored, details = followup.select_head(x, labels, actors, labels.tolist(), "voice", resumed, original)
    assert fitting_calls == [18]  # Refit the final head; do not repeat the three CV fits.
    assert details == selection
    np.testing.assert_array_equal(model.predict(x), restored.predict(x))
    with pytest.raises(ValueError, match="actor folds"):
        followup.select_head(x, labels, np.repeat(["a", "b", "c"], 6), labels.tolist(),
                             "voice", resumed, original)


def test_resume_rejects_changed_plan_or_already_evaluated_validation(tmp_path):
    plan = {"configurations": followup.CONFIGURATIONS, "screen": followup.SCREEN,
            "folds": 3, "groups": "actor", "manifest_sha256": "example",
            "outer_validation_used_for_selection": False, "test_evaluated": False,
            "source_sha256": "original"}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert followup.resume_plan(tmp_path, plan)["original_source_sha256"] == "original"
    with pytest.raises(ValueError, match="manifest_sha256"):
        followup.resume_plan(tmp_path, {**plan, "manifest_sha256": "changed"})
    (tmp_path / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="without validation"):
        followup.resume_plan(tmp_path, plan)
