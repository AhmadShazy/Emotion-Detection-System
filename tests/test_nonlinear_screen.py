"""Keep the nonlinear experiment inside training actors and preserve auditable OOF results."""
import io
import json
import zipfile

import numpy as np

from training import nonlinear_screen as nonlinear
from training.crema import LABELS


def test_training_loader_does_not_open_validation_or_test_features(tmp_path):
    rows = [{"id": split, "split": split, "actor": str(i),
             "voice_gold": ["sad"], "face_gold": ["sad"]}
            for i, split in enumerate(["train", "validation", "test"])]
    manifest = json.dumps({"rows": rows}).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    record = io.BytesIO()
    np.savez(record, voice=np.ones(768), face=np.ones(104), metadata=json.dumps({
        "id": "train", "voice_state": {"emotion": "Sad"}, "face_state": {"emotion": "Sad"}}))
    with zipfile.ZipFile(tmp_path / "original_colab_export.zip", "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("features/train.npz", record.getvalue())
        for name in ["split_report.json", "LICENSE.txt", "environment.json", "results/validation.json",
                     "results/candidate_heads.json", "features/signature.json", "features/face_feature_names.json"]:
            archive.writestr(name, "{}")
    # No validation/test NPZ exists: opening either would fail.
    parts = nonlinear.load_training(tmp_path)
    for part in parts.values():
        assert part["ids"] == ["train"]
        assert part["actors"].tolist() == ["0"]
        assert part["x"].dtype == np.float64


def test_oof_predictions_never_use_a_fitting_actor(tmp_path, monkeypatch):
    actors = np.repeat(np.arange(3), 6)
    labels = np.array(LABELS * 3)
    part = {"x": np.column_stack([actors, np.tile(np.arange(6), 3)]),
            "y": labels, "actors": actors.astype(str),
            "ids": [str(i) for i in range(18)], "baseline": labels.tolist()}

    class CheckedModel:
        n_iter_ = 1

        def __init__(self, x):
            self.fitting_actors = set(x[:, 0])

        def predict(self, x):
            assert not self.fitting_actors.intersection(x[:, 0])
            return np.array(LABELS)[x[:, 1].astype(int)]

        def __getitem__(self, index):
            return self

    monkeypatch.setattr(nonlinear, "CONFIGURATIONS", [{"alpha": 1, "weighting": "none"}])
    monkeypatch.setattr(nonlinear, "fit_model", lambda x, y, config: CheckedModel(x))
    result = nonlinear.evaluate_training(part, "voice", tmp_path)
    saved = json.loads((tmp_path / "voice_cv.json").read_text())
    assert saved["trials"][0]["predictions"] == labels.tolist()
    assert result["selected"]["metrics"]["accuracy_unique"] == 1
    assert result["selection_policy"] == "passing_macro_f1"


def test_installed_weighted_mlp_fits_training_only_scaler(monkeypatch):
    # The tiny fixture has one batch per epoch; use a looser training-loss
    # stopping tolerance for this API test, without altering experiment settings.
    monkeypatch.setattr(nonlinear, "ARCHITECTURE", {**nonlinear.ARCHITECTURE, "tol": 1e-3})
    x = np.tile(np.eye(6), (10, 1)).astype(np.float64)
    y = np.array(LABELS * 10)
    model = nonlinear.fit_model(x, y, {"alpha": 1, "weighting": "sqrt_balanced_sad_1.5"})
    np.testing.assert_allclose(model[0].mean_, x.mean(axis=0))
    np.testing.assert_array_equal(model.classes_, LABELS)
    assert not model[-1].early_stopping
    assert model.predict_proba(x).shape == (60, 6)
