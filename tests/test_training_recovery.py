"""Prevent training on missing, damaged or mismatched development features."""
import json

import numpy as np
import pytest

from training import recovery
from training.crema import digest, save_json


def write_feature(root, clip, **changes):
    values = {"voice": np.zeros(768), "face": np.zeros(104),
              "metadata": np.array(json.dumps({"id": clip, "voice_state": {},
                                                "face_state": None, "fusion_prediction": "neutral"}))}
    values.update(changes)
    np.savez_compressed(root / "features" / (clip + ".npz"), **values)


@pytest.fixture
def experiment(tmp_path):
    save_json(tmp_path / "manifest.json", {"per_actor": 0, "rows": [
        {"id": "clip1", "split": "train"}, {"id": "clip2", "split": "validation"},
        {"id": "locked", "split": "test"}]})
    save_json(tmp_path / "features/signature.json", {
        "manifest_sha256": digest(tmp_path / "manifest.json")})
    write_feature(tmp_path, "clip1")
    return tmp_path


def test_status_counts_expected_files_and_excludes_reserved_test(experiment):
    assert recovery.feature_status(experiment) == {
        "expected": 2, "ready": 1, "missing": ["clip2"], "invalid": []}
    with pytest.raises(RuntimeError, match="1/2 ready; 1 missing"):
        recovery.require_complete(experiment)


@pytest.mark.parametrize("damage", ["shape", "nan", "wrong_id", "truncated_archive"])
def test_invalid_feature_blocks_training_without_deleting_files(experiment, monkeypatch, damage):
    path = experiment / "features/clip1.npz"
    if damage == "shape":
        write_feature(experiment, "clip1", voice=np.zeros(10))
    elif damage == "nan":
        write_feature(experiment, "clip1", face=np.full(104, np.nan))
    elif damage == "wrong_id":
        write_feature(experiment, "clip1", metadata=np.array(json.dumps({"id": "wrong"})))
    else:
        path.write_bytes(b"broken archive")
    before = path.read_bytes()
    calls = []
    monkeypatch.setattr(recovery, "run_stage", lambda args, log: calls.append(args))
    with pytest.raises(RuntimeError, match="Invalid feature cache: clip1"):
        recovery.recover(experiment, fit=True)
    assert calls == []
    assert path.read_bytes() == before


def test_resume_preserves_existing_features_and_orders_stages(experiment, monkeypatch):
    before = (experiment / "features/clip1.npz").read_bytes()
    stages = []
    def stage(args, log):
        stages.append(args[3])
        if args[3] == "training.features":
            write_feature(experiment, "clip2")
    monkeypatch.setattr(recovery, "run_stage", stage)
    result = recovery.recover(experiment, fit=True)
    assert stages == ["training.crema", "training.features", "training.fit"]
    assert result["ready"] == 2
    assert (experiment / "features/clip1.npz").read_bytes() == before
    assert not (experiment / "features/locked.npz").exists()


@pytest.mark.parametrize("exit_error", [True, False])
def test_failed_or_incomplete_extraction_never_starts_fitting(experiment, monkeypatch, exit_error):
    stages = []
    def stage(args, log):
        stages.append(args[3])
        if args[3] == "training.features" and exit_error:
            raise RuntimeError("Extractor stopped with exit code 1")
    monkeypatch.setattr(recovery, "run_stage", stage)
    with pytest.raises(RuntimeError):
        recovery.recover(experiment, fit=True)
    assert stages == ["training.crema", "training.features"]


def test_complete_cache_skips_download_and_extraction(experiment, monkeypatch):
    write_feature(experiment, "clip2")
    stages = []
    monkeypatch.setattr(recovery, "run_stage", lambda args, log: stages.append(args[3]))
    recovery.recover(experiment, fit=True)
    assert stages == ["training.fit"]


def test_different_manifest_blocks_cache_reuse(experiment, monkeypatch):
    save_json(experiment / "features/signature.json", {"manifest_sha256": "wrong"})
    stages = []
    monkeypatch.setattr(recovery, "run_stage", lambda args, log: stages.append(args[3]))
    with pytest.raises(ValueError, match="manifest differ"):
        recovery.recover(experiment, fit=True)
    assert stages == []
